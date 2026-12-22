"""
Coordination between requests that run at the same time.

FastAPI runs the blocking endpoints in a thread pool, so several users are
served at once. Two things still have to happen one at a time:

- Turns of the same chat session: a second question must see the first one's
  answer in its conversation memory, and an upload must not append to a
  session's index while another upload is writing it.
- Ingestion across all users: parsing and embedding a PDF is the memory peak
  of the app (Docling models + bge-large on CPU), limited by
  settings.MAX_CONCURRENT_INGESTIONS.
"""
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator

from app.core.config import settings


class SessionLocks:
    """One lock per session id, created on first use."""

    def __init__(self) -> None:
        self._locks: Dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def get(self, session_id: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(session_id, threading.Lock())


session_locks = SessionLocks()
_ingestion_slots = threading.BoundedSemaphore(max(1, settings.MAX_CONCURRENT_INGESTIONS))


@contextmanager
def session_turn(session_id: str) -> Iterator[float]:
    """Run one chat turn or upload of a session at a time. Yields the seconds spent waiting."""
    start = time.perf_counter()
    with session_locks.get(session_id):
        yield time.perf_counter() - start


@contextmanager
def ingestion_slot() -> Iterator[float]:
    """Limit memory-heavy ingestion across all users. Yields the seconds spent waiting."""
    start = time.perf_counter()
    with _ingestion_slots:
        yield time.perf_counter() - start
