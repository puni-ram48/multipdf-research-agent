import os
import re
import tempfile
import time
import uuid
from typing import List, Optional, Tuple

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.core.concurrency import ingestion_slot, session_turn
from app.core.config import settings
from app.core.logging import logger
from app.schemas.chat import SESSION_ID_PATTERN
from app.schemas.ingest import DocumentSummary, IngestResponse
from app.services.chunker import chunker_service
from app.services.embedding import embedding_service
from app.services.pdf_parser import pdf_parser_service
from app.services.rag_engine import rag_engine_service
from app.services.vector_store import vector_store_service

router = APIRouter()


@router.post("/ingest", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_documents(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = Form(None)
):
    """
    Ingests one or more PDF research papers:
    1. Generates or reuses session_id.
    2. Parses each PDF into layout blocks (Docling, PyMuPDF fallback) with page + bbox.
    3. Groups blocks into section-aware chunks that keep their page/bbox spans.
    4. Embeds and updates the session FAISS index.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if session_id and not re.fullmatch(SESSION_ID_PATTERN, session_id):
        raise HTTPException(status_code=400, detail="Invalid session id.")

    # The full random id: the session id is what keeps one user's papers apart from
    # another's, so it must not be guessable (the earlier 8 hex characters were 32 bits).
    active_session_id = session_id or uuid.uuid4().hex

    uploads: List[Tuple[str, bytes]] = []
    for file in files:
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{file.filename}' is not a PDF.")
        uploads.append((file.filename, await file.read()))

    # Parsing and embedding block for minutes: run them in a worker thread so the
    # server keeps answering other users meanwhile.
    return await run_in_threadpool(_index_uploads, active_session_id, uploads)


def _index_uploads(session_id: str, uploads: List[Tuple[str, bytes]]) -> IngestResponse:
    start = time.perf_counter()
    # Session first, then the global slot: a chat turn of this session holds only the
    # session lock, so this order can never deadlock.
    with session_turn(session_id), ingestion_slot() as waited:
        if waited > 0.5:
            logger.info(f"ingest waited {waited:.1f}s for another user's upload to finish")

        # Reset previous memory on new ingestion pass for session
        rag_engine_service.clear_memory(session_id)

        all_chunks = []
        file_summaries: List[DocumentSummary] = []

        for filename, file_bytes in uploads:
            # Docling reads from disk
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(file_bytes)
                tmp_path = tmp.name

            try:
                parsed, summary = pdf_parser_service.process_pdf_file(
                    file_bytes=file_bytes,
                    filename=filename,
                    temp_filepath=tmp_path
                )
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            chunks = chunker_service.chunk_blocks(
                parsed.blocks,
                meta={"source": filename, "doc_id": summary.doc_id, "parser": summary.parser},
            )
            all_chunks.extend(chunks)
            file_summaries.append(summary)

        if not all_chunks:
            raise HTTPException(status_code=422, detail="Failed to extract readable content from uploaded PDFs.")

        embed_start = time.perf_counter()
        vector_store_service.build_index(session_id, all_chunks)
        embed_ms = (time.perf_counter() - embed_start) * 1000

    logger.info(
        f"ingest session={session_id} files={len(uploads)} chunks={len(all_chunks)} "
        f"waited_ms={waited * 1000:.0f} embed_ms={embed_ms:.0f} "
        f"total_ms={(time.perf_counter() - start) * 1000:.0f}"
    )
    return IngestResponse(
        session_id=session_id,
        message="PDFs processed and vector store index generated successfully.",
        total_documents=len(uploads),
        total_chunks=len(all_chunks),
        abstracts_indexed=sum(1 for c in all_chunks if c.metadata.get("type") == "abstract"),
        tables_indexed=sum(s.tables_found for s in file_summaries),
        embedding_model=embedding_service.active_model_name or settings.PRIMARY_EMBED_MODEL,
        file_summaries=file_summaries
    )
