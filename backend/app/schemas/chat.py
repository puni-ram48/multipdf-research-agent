from typing import List, Optional
from pydantic import BaseModel, Field


class SourceCitation(BaseModel):
    source: str
    page: Optional[int] = None
    section: str
    type: str
    chunk_id: Optional[str] = None
    pages: List[int] = Field(default_factory=list)
    section_group: Optional[str] = None
    snippet: Optional[str] = None


class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1, description="Question asked by user")


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceCitation]
    faithfulness_score: Optional[float] = None
    search_query: Optional[str] = None  # standalone query actually used for retrieval
