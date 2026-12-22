import pymupdf as fitz
from docling_core.types.doc import (
    BoundingBox,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
)

from app.services.document_blocks import (
    HEADER,
    TEXT,
    SectionTracker,
    blocks_from_docling,
    blocks_from_pymupdf,
    compact_markdown_table,
    section_group,
)

PAGE_W, PAGE_H = 612.0, 792.0


def _prov(page: int, l: float, t: float, r: float, b: float, text: str) -> ProvenanceItem:
    """Docling-style provenance: bottom-left origin, so t > b."""
    return ProvenanceItem(
        page_no=page,
        bbox=BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.BOTTOMLEFT),
        charspan=(0, len(text)),
    )


def _doc() -> DoclingDocument:
    doc = DoclingDocument(name="sample")
    doc.add_page(page_no=1, size=Size(width=PAGE_W, height=PAGE_H))
    doc.add_page(page_no=2, size=Size(width=PAGE_W, height=PAGE_H))
    items = [
        ("h", 1, "Abstract", (100, 700, 200, 690)),
        ("t", 1, "We propose a new model for segmentation.", (100, 680, 500, 600)),
        ("h", 1, "3 Method", (100, 580, 200, 570)),
        ("t", 1, "Our encoder is a ViT.", (100, 560, 500, 500)),
        ("h", 2, "3.1 Decoder", (100, 700, 200, 690)),
        ("t", 2, "The decoder is lightweight.", (100, 680, 500, 640)),
    ]
    for kind, page, text, (l, t, r, b) in items:
        prov = _prov(page, l, t, r, b, text)
        if kind == "h":
            doc.add_heading(text=text, prov=prov)
        else:
            doc.add_text(label=DocItemLabel.TEXT, text=text, prov=prov)
    return doc


def test_docling_blocks_keep_pages_sections_and_top_left_boxes():
    parsed = blocks_from_docling(_doc())
    texts = [b for b in parsed.blocks if b.kind == TEXT]

    assert [b.page for b in texts] == [1, 1, 2]
    assert [b.section for b in texts] == ["Abstract", "3 Method", "3.1 Decoder"]
    assert [b.group for b in texts] == ["Abstract", "Methodology", "Methodology"]

    # bottom-left (t=680, b=600) -> top-left (t=792-680=112, b=792-600=192)
    assert texts[0].boxes[0].bbox == (100.0, 112.0, 500.0, 192.0)
    assert parsed.page_sizes == {1: (PAGE_W, PAGE_H), 2: (PAGE_W, PAGE_H)}


def test_section_group_mapping():
    assert section_group("Abstract") == "Abstract"
    assert section_group("I. INTRODUCTION") == "Introduction"
    assert section_group("4 Experiments") == "Results"
    assert section_group("7 Conclusion and Future Work") == "Conclusion"
    assert section_group("Acknowledgements") == "Other"


def test_subsections_inherit_parent_group():
    tracker = SectionTracker()
    tracker.on_heading("6 Results")
    tracker.on_heading("6.2 Model Variations")  # contains "model", but lives under Results
    assert tracker.group == "Results"
    tracker.on_heading("Ablation details")      # unnumbered, own group wins when recognisable
    assert tracker.group == "Results"
    tracker.on_heading("3 Model Architecture")
    tracker.on_heading("3.1 Encoder and Decoder Stacks")
    assert tracker.group == "Methodology"


def test_compact_markdown_table_removes_padding():
    table = "Table 1: Scores.\n\n| a      | b      |\n|--------|--------|\n| 1      | 2      |"
    assert compact_markdown_table(table) == "Table 1: Scores.\n\n| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_pymupdf_fallback_blocks_have_pages_and_boxes():
    pdf = fitz.open()
    for body in ("First page body text about transformers.", "Second page body text about results."):
        page = pdf.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_text((72, 72), "1 Introduction" if "First" in body else "2 Results", fontsize=12)
        page.insert_text((72, 120), body, fontsize=10)

    parsed = blocks_from_pymupdf(pdf)
    headers = [b for b in parsed.blocks if b.kind == HEADER]
    texts = [b for b in parsed.blocks if b.kind == TEXT]

    assert [h.text for h in headers] == ["1 Introduction", "2 Results"]
    assert [(t.page, t.group) for t in texts] == [(1, "Introduction"), (2, "Results")]
    l, t, r, b = texts[0].boxes[0].bbox
    assert 60 < l < 80 and 100 < t < b < 130  # top-left origin: text near y=120
