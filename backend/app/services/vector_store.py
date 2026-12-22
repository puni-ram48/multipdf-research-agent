import os
import shutil
from typing import List, Optional, Tuple
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.config import settings
from app.services.embedding import embedding_service
from app.services.keyword_search import KeywordIndex, reciprocal_rank_fusion


class VectorStoreService:
    def __init__(self, base_storage_path: str = settings.INDEX_STORAGE_PATH):
        self.base_storage_path = base_storage_path
        os.makedirs(self.base_storage_path, exist_ok=True)

    def _get_session_index_path(self, session_id: str) -> str:
        """Returns the local storage directory for a given session FAISS index."""
        return os.path.join(self.base_storage_path, f"faiss_{session_id}")

    def build_index(self, session_id: str, chunks: List[Document]) -> FAISS:
        """
        Builds a new FAISS vector store or appends new document chunks 
        to an existing session index.
        """
        index_path = self._get_session_index_path(session_id)
        embeddings = embedding_service.get_embeddings()

        # If an index already exists for this session, append new chunks
        if os.path.exists(os.path.join(index_path, "index.faiss")):
            existing_vector_store = FAISS.load_local(
                index_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
            existing_vector_store.add_documents(chunks)
            existing_vector_store.save_local(index_path)
            return existing_vector_store
        else:
            # Create a brand new index if none exists
            vector_store = FAISS.from_documents(chunks, embedding=embeddings)
            vector_store.save_local(index_path)
            return vector_store

    def load_index(self, session_id: str) -> Optional[FAISS]:
        """Loads an existing session FAISS vector store index if available."""
        index_path = self._get_session_index_path(session_id)
        if not os.path.exists(os.path.join(index_path, "index.faiss")):
            return None

        embeddings = embedding_service.get_embeddings()
        return FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )

    @staticmethod
    def wants_references(query: str) -> bool:
        """Bibliography chunks are only useful when the user asks about references."""
        q = query.lower()
        return any(w in q for w in ("reference", "cite", "citation", "bibliograph", "prior work by"))

    @staticmethod
    def all_chunks(db: FAISS) -> List[Document]:
        return list(db.docstore._dict.values())

    def paper_names(self, db: FAISS) -> List[str]:
        return sorted({d.metadata.get("source", "") for d in self.all_chunks(db)} - {""})

    @staticmethod
    def keyword_index(db: FAISS) -> KeywordIndex:
        """BM25 index over all chunks of a loaded FAISS store, built once per loaded store."""
        index = getattr(db, "_keyword_index", None)
        if index is None:
            index = KeywordIndex(VectorStoreService.all_chunks(db))
            db._keyword_index = index
        return index

    def retrieve(self, db: FAISS, query: str, k: int, broad: bool, mode: Optional[str] = None) -> List[Document]:
        """
        Retrieval used by the RAG engine.

        - Candidates come from dense search (embeddings), BM25 keyword search, or
          both merged with Reciprocal Rank Fusion (settings.RETRIEVAL_MODE).
        - References chunks are filtered out unless the question is about references.
          (On the SAM paper they were 14 of 49 chunks and crowded out real content.)
        - Broad questions ("what is this paper about?") have few content words, so
          the Abstract ranks poorly (30th of 49 on the SAM paper). For those, every
          paper's Abstract chunk(s) are always included first, and Abstract /
          Introduction / Methodology / Conclusion chunks are boosted in the rest.
        """
        mode = (mode or settings.RETRIEVAL_MODE).lower()
        keep_references = self.wants_references(query)

        def keep(md: dict) -> bool:
            return keep_references or md.get("section_group") != "References"

        n_candidates = max(4 * k, 40)
        dense: List[Document] = []
        if mode in ("dense", "hybrid"):
            dense = [d for d, _ in db.similarity_search_with_score(
                query, k=n_candidates, filter=keep, fetch_k=2 * n_candidates)]
        keyword: List[Document] = []
        if mode in ("bm25", "hybrid"):
            keyword = [d for d in self.keyword_index(db).search(query, 2 * n_candidates) if keep(d.metadata)]
            keyword = keyword[:n_candidates]

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            # A question sharing no words with any chunk returns nothing from BM25: fall back to dense
            ranked = keyword or [d for d, _ in db.similarity_search_with_score(query, k=k, filter=keep)]
        else:
            ranked = reciprocal_rank_fusion([dense, keyword], k=settings.RRF_K)

        top = ranked[:k]
        if not broad:
            return top

        priority_groups = {"Abstract", "Introduction", "Conclusion", "Methodology"}
        boosted = sorted(
            enumerate(top),
            key=lambda pair: (pair[0] + 1) / settings.SECTION_BOOST_WEIGHT
            if pair[1].metadata.get("section_group") in priority_groups else pair[0] + 1,
        )
        abstracts = [d for d in self.all_chunks(db) if d.metadata.get("section_group") == "Abstract"]
        abstracts.sort(key=lambda d: (d.metadata.get("source", ""), d.metadata.get("chunk_id", "")))
        selected, seen = [], set()
        for doc in abstracts + [d for _, d in boosted]:
            cid = doc.metadata.get("chunk_id")
            if cid in seen:
                continue
            seen.add(cid)
            selected.append(doc)
        return selected[:max(k, len(abstracts))]

    def delete_index(self, session_id: str) -> bool:
        """Deletes a session FAISS index folder."""
        index_path = self._get_session_index_path(session_id)
        if os.path.exists(index_path):
            shutil.rmtree(index_path)
            return True
        return False


# Global singleton instance
vector_store_service = VectorStoreService()