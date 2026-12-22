from typing import List, Optional
from pydantic import BaseModel


class PageLayoutInfo(BaseModel):
    page: int
    layout: str
    width: Optional[float] = None   # PDF points; needed to map chunk bboxes onto a rendered page
    height: Optional[float] = None


class DocumentSummary(BaseModel):
    filename: str
    doc_id: str
    parser: str
    total_pages: int
    abstract_found: bool
    tables_found: int
    parse_seconds: float
    layouts: List[PageLayoutInfo]


class IngestResponse(BaseModel):
    session_id: str
    message: str
    total_documents: int
    total_chunks: int
    abstracts_indexed: int
    tables_indexed: int
    embedding_model: str
    file_summaries: List[DocumentSummary]
