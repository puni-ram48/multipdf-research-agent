from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "MultiPDF Research Agent"
    API_V1_STR: str = "/api/v1"

    # API Keys. An empty key does not stop the server from starting (health checks,
    # ingestion and tests still work); /chat returns a clear error instead.
    GROQ_API_KEY: str = ""

    # LLMs (Groq)
    LLM_MODEL: str = "openai/gpt-oss-120b"
    LLM_TEMPERATURE: float = 0.1
    REWRITE_MODEL: str = "openai/gpt-oss-20b"   # small/fast model for follow-up query rewriting
    QUERY_REWRITE_ENABLED: bool = True

    # Embedding Models
    PRIMARY_EMBED_MODEL: str = "BAAI/bge-large-en-v1.5"
    FALLBACK_EMBED_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Chunks embedded per forward pass. sentence-transformers defaults to 32; with long
    # chunks (512 tokens) bge-large then needs >1 GB extra at peak, which crashed the
    # process (native access violation) on a machine with ~3 GB of free RAM.
    EMBED_BATCH_SIZE: int = 8

    # Ingestion & Performance Settings
    INDEX_STORAGE_PATH: str = "./faiss_indices"
    NUM_CPU_THREADS: int = 8
    ENABLE_ADAPTIVE_OCR: bool = True
    CHUNK_SIZE: int = 2000      # characters (~450-500 tokens; bge-large truncates at 512)
    CHUNK_OVERLAP: int = 400    # characters of whole trailing paragraphs carried into the next chunk

    # Retrieval & RAG Hyperparameters
    RETRIEVAL_K: int = 7    # Default K for standard specific questions
    SEARCH_TOP_K: int = 12  # Expanded K for high-level summary / overview questions
    SECTION_BOOST_WEIGHT: float = 1.5        # Priority weight multiplier for Abstract/Intro/Conclusion chunks
    # "dense" = embeddings only, "bm25" = keywords only, "hybrid" = both merged with RRF.
    # Chosen from the QASPER retrieval evaluation (eval/results/).
    RETRIEVAL_MODE: str = "hybrid"
    RRF_K: int = 60                  # Reciprocal Rank Fusion constant (standard value from Cormack et al., 2009)
    MAX_MEMORY_TURNS: int = 6         # Number of Q&A turns retained in conversation memory

    # Several users at once
    # Parsing + embedding a PDF needs ~1-2 GB of RAM at peak; two at once could run a
    # 16 GB laptop out of memory, so further uploads wait for a free slot. Chat is not limited.
    MAX_CONCURRENT_INGESTIONS: int = 1
    INDEX_CACHE_SIZE: int = 8         # session indexes kept in RAM (each ~1-5 MB) instead of reloaded per question

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "text"          # "text" for reading in a terminal, "json" for log tools
    LOG_FILE: str = "logs/backend.log"   # rotating file next to the console output; "" = console only

    # PostgreSQL Database Configuration
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "mysecretpassword"
    POSTGRES_DB: str = "multipdf_db"
    POSTGRES_HOST: str = "localhost"
    POSTGRES_PORT: int = 5432

    model_config = SettingsConfigDict(
        # Works whether the server is started from the repo root or from backend/
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
