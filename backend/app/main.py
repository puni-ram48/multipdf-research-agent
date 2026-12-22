import re
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import settings
from app.core.logging import logger, request_id_var
from app.api.v1.router import api_router
from app.db.database import init_db

# Import services to pre-warm models at server startup
from app.services.embedding import embedding_service
from app.services.pdf_parser import pdf_parser_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    # --- STARTUP LOGIC ---
    logger.info(f"Starting up {settings.PROJECT_NAME} backend...")

    # 1. Initialize PostgreSQL Database Schemas
    try:
        init_db()
        logger.info("✅ PostgreSQL database schemas initialized successfully.")
    except Exception as e:
        logger.warning(f"⚠️ Database connection deferred: {e}")

    # 2. Pre-warm models into RAM
    logger.info("Pre-warming models into RAM to eliminate ingestion cold-starts...")
    embedding_service.get_embeddings()
    pdf_parser_service.warm_up()
    logger.info("✅ All core models pre-warmed successfully!")

    yield  # Application processes HTTP requests

    # --- SHUTDOWN LOGIC ---
    logger.info(f"Shutting down {settings.PROJECT_NAME} backend...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# CORS Setup (allows Streamlit frontend communication)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_CLIENT_REQUEST_ID = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@app.middleware("http")
async def request_context(request: Request, call_next):
    """
    Gives every request an id (or keeps a safe one sent by the client), puts it on
    every log line of that request and in the X-Request-ID response header, and
    logs method, path, status and duration. An unexpected error is logged with its
    traceback and returned as JSON with the id, so a user can report it.
    """
    incoming = request.headers.get("x-request-id", "")
    request_id = incoming if _CLIENT_REQUEST_ID.match(incoming) else uuid.uuid4().hex[:12]
    token = request_id_var.set(request_id)
    start = time.perf_counter()
    try:
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(f"Unhandled error on {request.method} {request.url.path}")
            response = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error.", "request_id": request_id},
            )
        response.headers["X-Request-ID"] = request_id
        # The frontend polls /health on every page refresh: keep it out of the INFO log
        level = "debug" if request.url.path == "/health" else "info"
        getattr(logger, level)(
            f"{request.method} {request.url.path} {response.status_code} "
            f"{(time.perf_counter() - start) * 1000:.0f}ms"
        )
        return response
    finally:
        request_id_var.reset(token)


# Mount API v1 router
app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "ok", "app": settings.PROJECT_NAME}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)