"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _get_extensions(name: str, default: str = "pdf,txt") -> frozenset[str]:
    raw = os.getenv(name, default)
    exts = {item.strip().lower().lstrip(".") for item in raw.split(",") if item.strip()}
    return frozenset(exts) or frozenset({"pdf", "txt"})


def _resolve_dir(name: str, default: str) -> Path:
    raw = (os.getenv(name) or default).strip()
    path = Path(raw)
    return path if path.is_absolute() else BASE_DIR / path


class Config:
    """Centralized, env-driven configuration for the RAG assistant."""

    # Flask
    DEBUG: bool = _get_bool("FLASK_DEBUG", default=False)
    SECRET_KEY: str = os.getenv("SECRET_KEY") or secrets.token_hex(32)

    # Google Gemini API (langchain-google-genai checks GOOGLE_API_KEY, then GEMINI_API_KEY)
    GOOGLE_API_KEY: str = (
        os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    ).strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    GEMINI_EMBEDDING_MODEL: str = os.getenv(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
    ).strip()

    # Chunking
    CHUNK_SIZE: int = _get_int("CHUNK_SIZE", 500, minimum=1)
    CHUNK_OVERLAP: int = _get_int("CHUNK_OVERLAP", 50, minimum=0)
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    # Retrieval
    TOP_K: int = _get_int("TOP_K", 4, minimum=1)
    RETRIEVAL_DEBUG: bool = _get_bool("RETRIEVAL_DEBUG", default=False)

    # Uploads
    MAX_UPLOAD_SIZE_MB: int = _get_int("MAX_UPLOAD_SIZE_MB", 10, minimum=1)
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    ALLOWED_EXTENSIONS: frozenset[str] = _get_extensions("ALLOWED_EXTENSIONS", "pdf,txt")
    UPLOAD_DIR: Path = _resolve_dir("UPLOAD_DIR", "uploads")

    # ChromaDB
    CHROMA_DB_DIR: Path = _resolve_dir("CHROMA_DB_DIR", "chroma_db")
    CHROMA_COLLECTION_NAME: str = os.getenv(
        "CHROMA_COLLECTION_NAME", "knowledge_base"
    ).strip()
