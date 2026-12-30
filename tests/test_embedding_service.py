"""Unit tests for the Gemini embedding service."""

from __future__ import annotations

import pytest

from services.embedding_service import (
    EmbeddingServiceError,
    _classify_embedding_error,
    embed_query,
    embed_texts,
    get_embedding_model,
    reset_embedding_model,
)


def test_singleton_reuse_and_reset():
    reset_embedding_model()
    m1 = get_embedding_model(model_name="gemini-embedding-001", api_key="fake-key-1")
    m2 = get_embedding_model(model_name="gemini-embedding-001", api_key="fake-key-1")
    assert m1 is m2

    m3 = get_embedding_model(model_name="gemini-embedding-001", api_key="fake-key-2")
    assert m3 is not m1
    reset_embedding_model()


def test_missing_api_key_raises():
    with pytest.raises(EmbeddingServiceError, match="GOOGLE_API_KEY"):
        get_embedding_model(model_name="gemini-embedding-001", api_key="")


def test_empty_inputs():
    assert embed_texts([], api_key="unused") == []
    with pytest.raises(ValueError):
        embed_query("   ", api_key="unused")


@pytest.mark.parametrize(
    "exc,expected",
    [
        (Exception("401 API_KEY_INVALID"), "authentication"),
        (Exception("429 RESOURCE_EXHAUSTED"), "quota"),
        (Exception("404 NOT_FOUND model xyz"), "unavailable"),
        (TimeoutError("Request timed out"), "connect"),
        (RuntimeError("boom"), "failed to generate embeddings"),
    ],
)
def test_error_classification(exc, expected):
    assert expected in _classify_embedding_error(exc).lower()
