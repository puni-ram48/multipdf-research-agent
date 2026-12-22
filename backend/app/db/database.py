import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from app.core.config import settings

# Construct PostgreSQL connection string dynamically from config/env
POSTGRES_URL = os.getenv(
    "POSTGRES_URL",
    f"postgresql://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
)

# Fail fast if Postgres is down: persistence is best-effort, and the libpq default
# (no timeout per host, tried for ::1 and 127.0.0.1) stalled startup and every chat turn for minutes.
engine = create_engine(
    POSTGRES_URL,
    echo=False,
    pool_pre_ping=True,
    connect_args={"connect_timeout": 3},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Dependency provider yielding a transactional database session per HTTP request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Initializes database tables on FastAPI startup."""
    Base.metadata.create_all(bind=engine)