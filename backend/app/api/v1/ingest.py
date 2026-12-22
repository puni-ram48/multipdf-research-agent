import os
import tempfile
import uuid
from typing import List

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import settings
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
    session_id: str = Form(None)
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

    active_session_id = session_id if session_id else str(uuid.uuid4())[:8]

    # Reset previous memory on new ingestion pass for session
    rag_engine_service.clear_memory(active_session_id)

    all_chunks = []
    file_summaries: List[DocumentSummary] = []

    for file in files:
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"File '{file.filename}' is not a PDF.")

        file_bytes = await file.read()

        # Docling reads from disk
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name

        try:
            parsed, summary = pdf_parser_service.process_pdf_file(
                file_bytes=file_bytes,
                filename=file.filename,
                temp_filepath=tmp_path
            )
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        chunks = chunker_service.chunk_blocks(
            parsed.blocks,
            meta={"source": file.filename, "doc_id": summary.doc_id, "parser": summary.parser},
        )
        all_chunks.extend(chunks)
        file_summaries.append(summary)

    if not all_chunks:
        raise HTTPException(status_code=422, detail="Failed to extract readable content from uploaded PDFs.")

    vector_store_service.build_index(active_session_id, all_chunks)

    return IngestResponse(
        session_id=active_session_id,
        message="PDFs processed and vector store index generated successfully.",
        total_documents=len(files),
        total_chunks=len(all_chunks),
        abstracts_indexed=sum(1 for c in all_chunks if c.metadata.get("type") == "abstract"),
        tables_indexed=sum(s.tables_found for s in file_summaries),
        embedding_model=embedding_service.active_model_name or settings.PRIMARY_EMBED_MODEL,
        file_summaries=file_summaries
    )

