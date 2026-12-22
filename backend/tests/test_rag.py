from langchain_core.documents import Document

from app.services.rag_engine import RAGEngineService, normalize_citations


def _doc(text, source="sam.pdf", pages=(3,), section="3 Method", chunk_id="d:0001"):
    return Document(page_content=f"{section}\n\n{text}", metadata={
        "source": source, "pages": list(pages), "page": pages[0], "section": section,
        "section_group": "Methodology", "type": "text", "chunk_id": chunk_id,
    })


def test_faithfulness_score_calculation():
    """Tests overlap grounding math for the heuristic grounding score."""
    answer = "The Segment Anything Model uses an image encoder and mask decoder."
    context = "SAM consists of a heavy image encoder and a promptable mask decoder."

    score = RAGEngineService.compute_faithfulness_score(answer, context)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    assert score >= 0.5


def test_context_labels_name_paper_pages_and_section():
    engine = RAGEngineService()
    context = engine.format_context([
        _doc("Encoder details.", source="sam.pdf", pages=(3,)),
        _doc("BLEU results.", source="attention.pdf", pages=(8, 9), section="6.1 Machine Translation"),
    ])
    assert "[S1] (paper: sam.pdf, p.3, section: 3 Method)" in context
    assert "[S2] (paper: attention.pdf, pp.8-9, section: 6.1 Machine Translation)" in context


def test_citations_follow_retrieval_order_with_real_pages():
    docs = [_doc("a", chunk_id="d:0001", pages=(4,)), _doc("b", chunk_id="d:0002", pages=(4, 5))]
    citations = RAGEngineService.build_citations(docs)
    assert [c.chunk_id for c in citations] == ["d:0001", "d:0002"]
    assert [c.pages for c in citations] == [[4], [4, 5]]
    assert citations[1].snippet == "b"  # section heading line stripped


def test_rewrite_is_skipped_without_history():
    engine = RAGEngineService()
    # No memory -> no LLM call, question returned unchanged
    assert engine.rewrite_query("fresh-session", "What is SAM?") == "What is SAM?"


def test_rewrite_falls_back_to_question_on_llm_error(monkeypatch):
    engine = RAGEngineService()
    engine.add_to_memory("s1", "What is SAM?", "SAM is a segmentation model.")

    class Boom:
        def invoke(self, _):
            raise RuntimeError("groq down")

    engine._rewrite_llm = Boom()
    assert engine.rewrite_query("s1", "What about its results?") == "What about its results?"


def test_citation_markers_are_normalized():
    assert normalize_citations("Uses attention【S4】【S12】 and [ S2 ].") == "Uses attention[S4][S12] and [S2]."


def test_citation_markers_with_line_ranges_are_normalized():
    assert normalize_citations("French-English【S1†L1-L3】【S5†L5-L7】.") == "French-English[S1][S5]."
