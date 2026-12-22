from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.services.keyword_search import KeywordIndex, reciprocal_rank_fusion, tokenize
from app.services.vector_store import VectorStoreService


def _doc(cid, text, group="Results"):
    return Document(page_content=text, metadata={"chunk_id": cid, "section_group": group, "source": "p.pdf"})


def test_tokenize_drops_stopwords_and_folds_plurals():
    assert tokenize("What are their baselines on the Datasets?") == ["baseline", "dataset"]
    assert tokenize("BLEU of 28.4 with 3s") == ["bleu", "28.4", "3s"]
    assert tokenize("class loss") == ["class", "loss"]  # words ending in "ss" are kept


def test_bm25_prefers_rare_exact_terms():
    docs = [
        _doc("a", "The model is trained on a large corpus of text."),
        _doc("b", "Our dataset contains 446 sets of parallel text."),
        _doc("c", "The model architecture uses attention and the model is deep."),
    ]
    index = KeywordIndex(docs)
    assert [d.metadata["chunk_id"] for d in index.search("How big is the dataset?", 3)] == ["b"]
    assert index.search("model", 3)[0].metadata["chunk_id"] == "c"  # higher term frequency wins


def test_rrf_rewards_agreement_between_rankings():
    a, b, c = _doc("a", "x"), _doc("b", "y"), _doc("c", "z")
    fused = reciprocal_rank_fusion([[a, b, c], [b, c, a]])
    assert fused[0].metadata["chunk_id"] == "b"  # ranked 2nd and 1st beats 1st and 3rd


def test_hybrid_retrieve_finds_keyword_match_and_still_filters_references():
    docs = [_doc(f"r{i}", f"Result paragraph number {i} about accuracy.") for i in range(30)]
    docs.append(_doc("target", "The test corpus includes 3084 real user requests."))
    docs.append(_doc("ref", "Smith 2019. A corpus of 3084 requests.", group="References"))
    db = FAISS.from_documents(docs, DeterministicFakeEmbedding(size=16))  # random vectors: dense is noise

    hits = VectorStoreService().retrieve(db, "How many user requests in the test corpus?", k=5, broad=False, mode="hybrid")
    ids = [d.metadata["chunk_id"] for d in hits]
    assert "target" in ids
    assert "ref" not in ids
