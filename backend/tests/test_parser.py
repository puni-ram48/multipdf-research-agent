import pymupdf as fitz

from app.services.pdf_parser import PDFParserService


def test_count_real_tables_ignores_small_and_metadata_grids():
    md = (
        "| Model | BLEU |\n| --- | --- |\n| Transformer | 28.4 |\n\n"
        "| only | two |\n| --- | --- |\n\n"
        "| Copyright 2024 | ACM |\n| --- | --- |\n| x | y |\n"
    )
    assert PDFParserService.count_real_tables(md) == 1


def test_scanned_detection_uses_text_layer():
    digital = fitz.open()
    digital.new_page().insert_text((72, 72), "A digital page with plenty of extractable text " * 3)
    blank = fitz.open()
    blank.new_page()
    assert PDFParserService.is_scanned_or_handwritten(digital) is False
    assert PDFParserService.is_scanned_or_handwritten(blank) is True


def test_abstract_fallback_finds_page_and_box():
    pdf = fitz.open()
    pdf.new_page()  # cover page
    page = pdf.new_page()
    page.insert_text((72, 72), "Abstract")
    page.insert_text((72, 90), "We study retrieval augmented generation for long scientific papers.")
    page.insert_text((72, 108), "1 Introduction")

    block = PDFParserService.extract_abstract_fallback(pdf)
    assert block is not None
    assert block.group == "Abstract"
    assert block.page == 2
    assert "retrieval augmented generation" in block.text
