import os
import re
import shutil
import threading
from collections import OrderedDict
from typing import List, Optional, Tuple
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.core.config import settings
from app.schemas.chat import SESSION_ID_PATTERN
from app.services.embedding import embedding_service
from app.services.keyword_search import KeywordIndex, reciprocal_rank_fusion


class VectorStoreService:
    def __init__(self, base_storage_path: str = settings.INDEX_STORAGE_PATH):
        self.base_storage_path = base_storage_path
        os.makedirs(self.base_storage_path, exist_ok=True)
        # Recently used session indexes stay in RAM: loading from disk and rebuilding
        # the BM25 index on every question is wasted work. Least recently used go first.
        self._cache: "OrderedDict[str, FAISS]" = OrderedDict()
        self._cache_lock = threading.Lock()

    def _get_session_index_path(self, session_id: str) -> str:
        """Returns the local storage directory for a given session FAISS index."""
        # The API validates session ids already; checked again here because this is
        # where an unsafe id ("../x") would turn into a path outside the index folder.
        if not re.fullmatch(SESSION_ID_PATTERN, session_id or ""):
            raise ValueError(f"Invalid session id: {session_id!r}")
        return os.path.join(self.base_storage_path, f"faiss_{session_id}")

    def _remember(self, session_id: str, store: FAISS) -> None:
        with self._cache_lock:
            self._cache[session_id] = store
            self._cache.move_to_end(session_id)
            while len(self._cache) > max(0, settings.INDEX_CACHE_SIZE):
                self._cache.popitem(last=False)

    def _forget(self, session_id: str) -> None:
        with self._cache_lock:
            self._cache.pop(session_id, None)

    def build_index(self, session_id: str, chunks: List[Document]) -> FAISS:
        """
        Builds a new FAISS vector store or appends new document chunks 
        to an existing session index.

        Appending works on a fresh copy loaded from disk, never on the cached
        object, so a question being answered from the old index at the same
        time is not affected. The cache then switches to the new index.
        """
        index_path = self._get_session_index_path(session_id)
        embeddings = embedding_service.get_embeddings()

        # If an index already exists for this session, append new chunks
        if os.path.exists(os.path.join(index_path, "index.faiss")):
            vector_store = FAISS.load_local(
                index_path,
                embeddings,
                allow_dangerous_deserialization=True
            )
            vector_store.add_documents(chunks)
        else:
            # Create a brand new index if none exists
            vector_store = FAISS.from_documents(chunks, embedding=embeddings)
        vector_store.save_local(index_path)
        self._remember(session_id, vector_store)
        return vector_store

    def load_index(self, session_id: str) -> Optional[FAISS]:
        """Loads an existing session FAISS vector store index if available."""
        index_path = self._get_session_index_path(session_id)
        with self._cache_lock:
            cached = self._cache.get(session_id)
            if cached is not None:
                self._cache.move_to_end(session_id)
                return cached
        if not os.path.exists(os.path.join(index_path, "index.faiss")):
            return None

        embeddings = embedding_service.get_embeddings()
        store = FAISS.load_local(
            index_path,
            embeddings,
            allow_dangerous_deserialization=True
        )
        self._remember(session_id, store)
        return store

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
        self._forget(session_id)
        if os.path.exists(index_path):
            shutil.rmtree(index_path)
            return True
        return False


# Global singleton instance
vector_store_service = VectorStoreService()