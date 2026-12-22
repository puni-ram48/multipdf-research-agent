"""
Logging for several users at once.

Every log line carries the id of the HTTP request that produced it, so the lines
of one user's request can be found among everyone else's. The id is also sent
back in the X-Request-ID response header: a user who reports a problem can quote
it. Logs hold metadata (timings, counts, status), not questions, answers or PDF
text: those stay in the user's session and in Postgres.
"""
import json
import logging
import os
import sys
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler

from app.core.config import settings

LOGGER_NAME = "multipdf_agent"

# Set per request by the middleware in main.py; "-" outside a request (startup, scripts)
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line, for log tools (Loki, CloudWatch, Datadog, ...)."""

    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


TEXT_FORMAT = "[%(asctime)s] [%(levelname)s] [%(request_id)s] %(message)s"


def setup_logging() -> logging.Logger:
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(settings.LOG_LEVEL.upper())

    # Avoid duplicate handlers if setup_logging is called multiple times
    if logger.handlers:
        return logger

    # On the logger (not a handler) so every record gets request_id, also in pytest's caplog
    logger.addFilter(RequestIdFilter())
    formatter = (
        JsonFormatter() if settings.LOG_FORMAT.lower() == "json"
        else logging.Formatter(TEXT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    )

    # On Windows, output redirected to a file uses the cp1252 code page, which cannot
    # encode the emoji in some messages: logging then printed a traceback per line.
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except (AttributeError, ValueError):
        pass  # replaced stdout (e.g. pytest capture) without reconfigure
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    if settings.LOG_FILE:
        # 3 files of 5 MB at most, so a long-running server cannot fill the disk
        os.makedirs(os.path.dirname(settings.LOG_FILE) or ".", exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


logger = setup_logging()
