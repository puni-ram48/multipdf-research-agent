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


# Session ids become folder names (faiss_<id>), so only safe characters are accepted:
# "../x" or "a/b" would otherwise read, write or delete outside the index folder.
SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ChatRequest(BaseModel):
    session_id: str = Field(..., pattern=SESSION_ID_PATTERN)
    question: str = Field(..., min_length=1, description="Question asked by user")


class ChatResponse(BaseModel):
    question: str
    answer: str
    sources: List[SourceCitation]
    faithfulness_score: Optional[float] = None
    search_query: Optional[str] = None  # standalone query actually used for retrieval
