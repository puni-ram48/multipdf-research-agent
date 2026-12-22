"""
Several users at once: slow work for one user must not block the others.

The slow parts (Docling, embeddings, Groq) are replaced by sleeps, so these
tests need no models, PDFs or API key.
"""
import asyncio
import threading
import time

import httpx
import pytest

from app.main import app
from app.schemas.chat import ChatResponse
from app.services.rag_engine import rag_engine_service

SLOW_SECONDS = 1.5


def _slow_answer(session_id: str, question: str) -> ChatResponse:
    time.sleep(SLOW_SECONDS)  # stands in for retrieval + a Groq call
    return ChatResponse(question=question, answer="ok", sources=[])


async def _timed(coro):
    start = time.perf_counter()
    response = await coro
    return response, time.perf_counter() - start


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


def test_health_responds_while_a_chat_is_running(monkeypatch):
    monkeypatch.setattr(rag_engine_service, "answer_question", _slow_answer)

    async def scenario():
        async with _client() as client:
            chat = asyncio.create_task(
                client.post("/api/v1/chat", json={"session_id": "user-a", "question": "q"}))
            await asyncio.sleep(0.2)  # let the chat start first
            health = await client.get("/health")
            chat_still_running = not chat.done()
            await chat
            return health, chat_still_running

    health, chat_still_running = asyncio.run(scenario())
    assert health.status_code == 200
    assert chat_still_running, "/health had to wait until another user's chat finished"


def test_chats_from_different_users_run_in_parallel(monkeypatch):
    monkeypatch.setattr(rag_engine_service, "answer_question", _slow_answer)

    async def scenario():
        async with _client() as client:
            requests = [
                client.post("/api/v1/chat", json={"session_id": f"user-{i}", "question": "q"})
                for i in range(3)
            ]
            return await _timed(asyncio.gather(*requests))

    responses, seconds = asyncio.run(scenario())
    assert all(r.status_code == 200 for r in responses)
    # One after the other would take 3 x 1.5 s = 4.5 s
    assert seconds < 2 * SLOW_SECONDS, f"3 users took {seconds:.2f}s: requests ran one at a time"


def test_turns_in_the_same_session_run_one_at_a_time(monkeypatch):
    """Two quick questions in one chat must not interleave their memory and history."""
    active, peak = 0, 0
    lock = threading.Lock()

    def counting_answer(session_id, question):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.3)
        with lock:
            active -= 1
        return ChatResponse(question=question, answer="ok", sources=[])

    monkeypatch.setattr(rag_engine_service, "answer_question", counting_answer)

    async def scenario():
        async with _client() as client:
            return await asyncio.gather(*[
                client.post("/api/v1/chat", json={"session_id": "same-user", "question": f"q{i}"})
                for i in range(3)
            ])

    responses = asyncio.run(scenario())
    assert all(r.status_code == 200 for r in responses)
    assert peak == 1


# ---------------------------------------------------------------------------- #
# Session isolation, errors users see, request ids in logs
# ---------------------------------------------------------------------------- #
from fastapi.testclient import TestClient  # noqa: E402

from app.services.vector_store import vector_store_service  # noqa: E402

client = TestClient(app)


@pytest.mark.parametrize("bad_id", ["../../etc", "a/b", "a b", "x" * 65, ""])
def test_unsafe_session_ids_are_rejected(bad_id):
    response = client.post("/api/v1/chat", json={"session_id": bad_id, "question": "q"})
    assert response.status_code == 422
    with pytest.raises(ValueError):
        vector_store_service._get_session_index_path(bad_id)


def test_unsafe_session_id_on_upload_is_rejected():
    response = client.post(
        "/api/v1/ingest",
        files=[("files", ("a.pdf", b"%PDF-1.4", "application/pdf"))],
        data={"session_id": "../outside"},
    )
    assert response.status_code == 400


def _groq_error(cls, status_code):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return cls("limit", response=httpx.Response(status_code, request=request), body=None)


def test_groq_rate_limit_becomes_a_clear_429(monkeypatch):
    import groq

    def rate_limited(session_id, question):
        raise _groq_error(groq.RateLimitError, 429)

    monkeypatch.setattr(rag_engine_service, "answer_question", rate_limited)
    response = client.post("/api/v1/chat", json={"session_id": "user-a", "question": "q"})
    assert response.status_code == 429
    assert "wait a minute" in response.json()["detail"]


def test_groq_outage_becomes_503(monkeypatch):
    import groq

    def down(session_id, question):
        raise _groq_error(groq.InternalServerError, 500)

    monkeypatch.setattr(rag_engine_service, "answer_question", down)
    response = client.post("/api/v1/chat", json={"session_id": "user-a", "question": "q"})
    assert response.status_code == 503


def test_unexpected_error_returns_request_id_and_is_logged(monkeypatch, caplog):
    def broken(session_id, question):
        raise RuntimeError("boom")

    monkeypatch.setattr(rag_engine_service, "answer_question", broken)
    with caplog.at_level("INFO", logger="multipdf_agent"):
        response = TestClient(app, raise_server_exceptions=False).post(
            "/api/v1/chat", json={"session_id": "user-a", "question": "q"})
    assert response.status_code == 500
    request_id = response.json()["request_id"]
    assert response.headers["X-Request-ID"] == request_id
    error_records = [r for r in caplog.records if r.levelname == "ERROR"]
    assert error_records and error_records[0].request_id == request_id
    assert "boom" in caplog.text  # traceback is in the log, not in the response
    assert "boom" not in response.text


def test_log_lines_inside_a_request_carry_its_id(monkeypatch, caplog):
    from app.core.logging import logger

    def answer(session_id, question):
        logger.info("inside the chat handler")
        return ChatResponse(question=question, answer="ok", sources=[])

    monkeypatch.setattr(rag_engine_service, "answer_question", answer)
    with caplog.at_level("INFO", logger="multipdf_agent"):
        response = client.post("/api/v1/chat", json={"session_id": "user-a", "question": "q"},
                               headers={"X-Request-ID": "trace-123"})
    assert response.headers["X-Request-ID"] == "trace-123"
    inside = [r for r in caplog.records if r.getMessage() == "inside the chat handler"]
    assert inside and inside[0].request_id == "trace-123"
    assert any("POST /api/v1/chat 200" in r.getMessage() and r.request_id == "trace-123"
               for r in caplog.records)


def test_index_cache_keeps_recent_sessions_and_drops_the_oldest(monkeypatch, tmp_path):
    from app.services.vector_store import VectorStoreService

    store = VectorStoreService(base_storage_path=str(tmp_path))
    monkeypatch.setattr("app.services.vector_store.settings.INDEX_CACHE_SIZE", 2)
    a, b, c = object(), object(), object()
    store._remember("a", a)
    store._remember("b", b)
    assert store.load_index("a") is a          # served from RAM, "a" becomes most recent
    store._remember("c", c)                    # cache full: least recently used ("b") goes
    assert store.load_index("b") is None       # not cached and nothing on disk
    assert store.load_index("a") is a and store.load_index("c") is c
    store.delete_index("a")
    assert store.load_index("a") is None
