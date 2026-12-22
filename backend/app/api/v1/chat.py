import groq
from fastapi import APIRouter, HTTPException, Path

from app.core.concurrency import session_turn
from app.core.logging import logger
from app.schemas.chat import SESSION_ID_PATTERN, ChatRequest, ChatResponse
from app.services.rag_engine import rag_engine_service

router = APIRouter()


# A plain `def` (not `async def`): retrieval, embedding and the Groq call block, and
# FastAPI runs plain `def` endpoints in a thread pool. Inside `async def` they froze
# the whole server, so every other user (and /health) waited for this one answer.
@router.post("/chat", response_model=ChatResponse)
def chat_with_papers(request: ChatRequest):
    """
    Executes RAG Q&A query against session vector index:
    Rewrites follow-ups -> retrieves context -> injects memory -> Groq LLM -> cites sources & scores grounding.
    """
    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    try:
        with session_turn(request.session_id) as waited:
            if waited > 0.5:
                logger.info(f"chat waited {waited:.1f}s for the previous turn of session={request.session_id}")
            return rag_engine_service.answer_question(
                session_id=request.session_id,
                question=request.question.strip()
            )
    except groq.RateLimitError as e:
        # Free tier: tokens per minute are shared by everyone using the app
        logger.warning(f"Groq rate limit reached for session={request.session_id}: {e}")
        raise HTTPException(
            status_code=429,
            detail="The AI service is at its usage limit right now. Please wait a minute and ask again.",
        )
    except groq.AuthenticationError:
        logger.error("Groq rejected the API key (check GROQ_API_KEY)")
        raise HTTPException(status_code=503, detail="The AI service rejected the server's API key.")
    except groq.APIError as e:
        logger.warning(f"Groq request failed for session={request.session_id}: {type(e).__name__}: {e}")
        raise HTTPException(
            status_code=503,
            detail="The AI service is unavailable right now. Please try again shortly.",
        )


@router.delete("/chat/memory/{session_id}")
def clear_session_memory(session_id: str = Path(..., pattern=SESSION_ID_PATTERN)):
    """Clears conversation memory for a session."""
    with session_turn(session_id):
        rag_engine_service.clear_memory(session_id)
    return {"message": f"Conversation memory cleared for session '{session_id}'."}
