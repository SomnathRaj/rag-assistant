"""Gemini embedding service with thread-safe lazy singleton initialization.

The same configured embedding model (default: ``gemini-embedding-001``) must be
used for both document chunks and user questions. Changing the embedding model
later requires re-indexing stored vectors in ChromaDB.
"""

from __future__ import annotations

import logging
import threading
from typing import Sequence

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import Config

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_cached_model: GoogleGenerativeAIEmbeddings | None = None
_cached_key: tuple[str, str] | None = None


class EmbeddingServiceError(RuntimeError):
    """Raised when embedding initialization or API calls fail."""


def _classify_embedding_error(exc: Exception) -> str:
    """Convert raw provider exceptions into safe, user-facing messages."""
    detail = f"{type(exc).__name__}: {exc}".lower()

    if any(
        token in detail
        for token in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "unauthenticated",
            "permission_denied",
            "permission denied",
            "401",
            "403",
        )
    ):
        return (
            "Gemini API authentication failed. "
            "Please verify your GOOGLE_API_KEY configuration."
        )

    if any(
        token in detail
        for token in ("resource_exhausted", "rate limit", "quota", "429")
    ):
        return "Gemini API rate limit or quota exceeded. Please try again shortly."

    if any(token in detail for token in ("not_found", "not found", "404")):
        return (
            "The configured Gemini embedding model is unavailable. "
            "Please check GEMINI_EMBEDDING_MODEL."
        )

    if any(
        token in detail
        for token in (
            "connection",
            "timeout",
            "timed out",
            "unreachable",
            "name resolution",
            "network",
        )
    ):
        return "Could not connect to the Gemini embedding service. Please try again later."

    return "Failed to generate embeddings via the Gemini API."


def get_embedding_model(
    *,
    model_name: str | None = None,
    api_key: str | None = None,
) -> GoogleGenerativeAIEmbeddings:
    """Return a lazily initialized, reused ``GoogleGenerativeAIEmbeddings`` client."""
    resolved_model = (
        Config.GEMINI_EMBEDDING_MODEL if model_name is None else model_name
    ).strip()
    resolved_key = (Config.GOOGLE_API_KEY if api_key is None else api_key).strip()

    if not resolved_key:
        raise EmbeddingServiceError(
            "GOOGLE_API_KEY is not configured. Please set it in your environment or .env file."
        )
    if not resolved_model:
        raise EmbeddingServiceError(
            "GEMINI_EMBEDDING_MODEL is not configured."
        )

    cache_key = (resolved_model, resolved_key)

    global _cached_model, _cached_key
    with _lock:
        if _cached_model is None or _cached_key != cache_key:
            try:
                _cached_model = GoogleGenerativeAIEmbeddings(
                    model=resolved_model,
                    google_api_key=resolved_key,
                )
                _cached_key = cache_key
            except Exception as exc:
                logger.exception(
                    "Failed to initialize Gemini embedding model '%s'", resolved_model
                )
                raise EmbeddingServiceError(_classify_embedding_error(exc)) from exc
        return _cached_model


def reset_embedding_model() -> None:
    """Clear the cached embedding client (intended for tests)."""
    global _cached_model, _cached_key
    with _lock:
        _cached_model = None
        _cached_key = None


def embed_texts(
    texts: Sequence[str],
    *,
    model_name: str | None = None,
    api_key: str | None = None,
) -> list[list[float]]:
    """Generate embedding vectors for a batch of document chunk texts."""
    if not texts:
        return []

    model = get_embedding_model(model_name=model_name, api_key=api_key)
    try:
        return model.embed_documents(list(texts))
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        logger.exception("Failed to embed %d document chunk(s)", len(texts))
        raise EmbeddingServiceError(_classify_embedding_error(exc)) from exc


def embed_query(
    text: str,
    *,
    model_name: str | None = None,
    api_key: str | None = None,
) -> list[float]:
    """Generate an embedding vector for a single user question."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Query text cannot be blank.")

    model = get_embedding_model(model_name=model_name, api_key=api_key)
    try:
        return model.embed_query(cleaned)
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        logger.exception("Failed to embed query text")
        raise EmbeddingServiceError(_classify_embedding_error(exc)) from exc
