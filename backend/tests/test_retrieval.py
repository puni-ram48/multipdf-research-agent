from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.services.rag_engine import RAGEngineService
from app.services.vector_store import VectorStoreService


def _chunk(i, group, text, source="sam.pdf"):
    return Document(page_content=text, metadata={
        "chunk_id": f"d:{i:04d}", "section_group": group, "section": group, "source": source, "pages": [1],
    })


def _db():
    docs = [_chunk(0, "Abstract", "We introduce the Segment Anything project.")]
    docs += [_chunk(i, "References", f"Reference entry {i} on foundation models.") for i in range(1, 15)]
    docs += [_chunk(i, "Results", f"Result paragraph {i}.") for i in range(15, 25)]
    return FAISS.from_documents(docs, DeterministicFakeEmbedding(size=32))


def test_references_are_filtered_unless_asked_for():
    store, db = VectorStoreService(), _db()
    hits = store.retrieve(db, "foundation models", k=10, broad=False)
    assert all(d.metadata["section_group"] != "References" for d in hits)
    hits = store.retrieve(db, "which references discuss foundation models?", k=30, broad=False)
    assert any(d.metadata["section_group"] == "References" for d in hits)


def test_broad_questions_always_include_the_abstract():
    store, db = VectorStoreService(), _db()
    hits = store.retrieve(db, "what is this paper about in 10 words", k=5, broad=True)
    assert hits[0].metadata["section_group"] == "Abstract"
    assert len(hits) == 5
    assert len({d.metadata["chunk_id"] for d in hits}) == 5


def test_broad_intent_detection():
    assert RAGEngineService.is_broad_summary_query("What is this paper about in 10 words")
    assert RAGEngineService.is_broad_summary_query("What are the main research questions?")
    assert not RAGEngineService.is_broad_summary_query("What about its results on COCO?")
