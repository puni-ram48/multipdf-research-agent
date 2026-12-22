import hashlib
import os
import re
import time
from typing import Optional, Tuple

import pymupdf as fitz
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import AcceleratorOptions, PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from app.core.config import settings
from app.core.logging import logger
from app.schemas.ingest import DocumentSummary, PageLayoutInfo
from app.services.document_blocks import (
    TABLE,
    TEXT,
    Block,
    Box,
    ParsedDocument,
    blocks_from_docling,
    blocks_from_pymupdf,
)

# Assign CPU thread budget
os.environ["OMP_NUM_THREADS"] = str(settings.NUM_CPU_THREADS)


class PDFParserService:
    def __init__(self):
        # Speed-optimized pipeline for digital PDFs (has a text layer)
        self.digital_pipeline_options = PdfPipelineOptions()
        self.digital_pipeline_options.do_ocr = False
        self.digital_pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=settings.NUM_CPU_THREADS
        )

        # OCR-enabled pipeline for scanned/handwritten pages
        self.ocr_pipeline_options = PdfPipelineOptions()
        self.ocr_pipeline_options.do_ocr = True
        self.ocr_pipeline_options.accelerator_options = AcceleratorOptions(
            num_threads=settings.NUM_CPU_THREADS
        )

        self.digital_converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=self.digital_pipeline_options)
            }
        )
        # OCR converter is created on demand for scanned files
        self._ocr_converter: Optional[DocumentConverter] = None

    def warm_up(self) -> None:
        """
        Loads Docling's layout/table models into memory. DocumentConverter is lazy:
        constructing it does not load models, the first convert() does. Calling
        initialize_pipeline at startup moves that cost out of the first upload.
        """
        self.digital_converter.initialize_pipeline(InputFormat.PDF)

    @property
    def ocr_converter(self) -> DocumentConverter:
        if self._ocr_converter is None:
            self._ocr_converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=self.ocr_pipeline_options)
                }
            )
        return self._ocr_converter

    @staticmethod
    def is_scanned_or_handwritten(pdf: fitz.Document) -> bool:
        """Fast pre-check: True if the first pages have no digital text layer (needs OCR)."""
        try:
            pages = [pdf[i] for i in range(min(3, len(pdf)))]
            return not any(len(page.get_text().strip()) > 50 for page in pages)
        except Exception:
            return False

    @staticmethod
    def count_real_tables(markdown_text: str) -> int:
        """Counts distinct, valid Markdown tables while ignoring layout metadata grids."""
        if not markdown_text:
            return 0

        ignore_keywords = ["acm acknowledges", "copyright", "arxiv:", "department of", "permission block"]
        table_count = 0
        current_rows: list = []

        def close_table() -> int:
            if len(current_rows) >= 3:
                full = "\n".join(current_rows).lower()
                if not any(kw in full for kw in ignore_keywords):
                    return 1
            return 0

        for line in markdown_text.split("\n"):
            stripped = line.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                current_rows.append(stripped)
            elif current_rows:
                table_count += close_table()
                current_rows = []
        table_count += close_table()
        return table_count

    @staticmethod
    def extract_abstract_fallback(pdf: fitz.Document) -> Optional[Block]:
        """Regex fallback over the first 4 pages when layout parsing found no Abstract section."""
        for page_no in range(min(4, len(pdf))):
            raw_text = pdf[page_no].get_text("text")
            match = re.search(
                r"(?i)abstract[\s\-—:.]*\n?(.*?)"
                r"(?=\n\s*(?:keywords?|index terms?|1[\.\s]|introduction|i[\.\s]+introduction))",
                raw_text,
                re.DOTALL,
            )
            if match:
                text = re.sub(r"\s+", " ", match.group(1).strip())
                if len(text) > 50:
                    page = pdf[page_no]
                    hits = page.search_for(text[:60])
                    boxes = [Box(page=page_no + 1, bbox=tuple(round(v, 1) for v in hits[0]))] if hits else \
                        [Box(page=page_no + 1, bbox=tuple(round(v, 1) for v in page.rect))]
                    return Block(text=text, kind=TEXT, section="Abstract", boxes=boxes, group="Abstract")
        return None

    def _parse_with_docling(self, temp_filepath: str, is_scanned: bool) -> Optional[ParsedDocument]:
        try:
            converter = self.ocr_converter if is_scanned else self.digital_converter
            result = converter.convert(temp_filepath)
            parsed = blocks_from_docling(result.document)
            return parsed if parsed.blocks else None
        except Exception as e:
            logger.warning(f"Docling parsing failed ({e}); falling back to PyMuPDF block extraction.")
            return None

    def process_pdf_file(
        self, file_bytes: bytes, filename: str, temp_filepath: str
    ) -> Tuple[ParsedDocument, DocumentSummary]:
        """
        1. Detect whether the PDF needs OCR.
        2. Parse into layout blocks with Docling (PyMuPDF fallback), keeping page + bbox.
        3. Add a regex-extracted abstract only if layout parsing missed it.
        """
        started = time.perf_counter()
        doc_id = hashlib.sha256(file_bytes).hexdigest()[:12]

        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
            total_pages = len(pdf)
            is_scanned = self.is_scanned_or_handwritten(pdf)

            parsed = self._parse_with_docling(temp_filepath, is_scanned)
            parser_name = "docling_ocr" if is_scanned else "docling_digital"
            if parsed is None:
                parsed = blocks_from_pymupdf(pdf)
                parser_name = "pymupdf_fallback"

            abstract_found = any(b.group == "Abstract" for b in parsed.blocks)
            if not abstract_found:
                fallback = self.extract_abstract_fallback(pdf)
                if fallback:
                    parsed.blocks.insert(0, fallback)
                    abstract_found = True

        tables_found = sum(self.count_real_tables(b.text) for b in parsed.blocks if b.kind == TABLE)
        elapsed = time.perf_counter() - started
        logger.info(
            f"Parsed '{filename}' ({total_pages} pages) with {parser_name} in {elapsed:.1f}s: "
            f"{len(parsed.blocks)} blocks, {tables_found} tables"
        )

        summary = DocumentSummary(
            filename=filename,
            doc_id=doc_id,
            parser=parser_name,
            total_pages=total_pages,
            abstract_found=abstract_found,
            tables_found=tables_found,
            parse_seconds=round(elapsed, 2),
            layouts=[
                PageLayoutInfo(page=no, layout=parser_name, width=w, height=h)
                for no, (w, h) in sorted(parsed.page_sizes.items())
            ],
        )
        return parsed, summary


# Global singleton instance
pdf_parser_service = PDFParserService()
