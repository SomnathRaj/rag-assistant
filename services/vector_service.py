"""Persistent ChromaDB vector storage service.

Stores document chunk text, Gemini embeddings, and Chroma-safe metadata in a
local persistent ChromaDB collection. All operations use deterministic chunk
IDs (``{document_id}_{chunk_index}``) so reprocessing a document never
duplicates chunks.
"""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any, Sequence

import chromadb
from langchain_core.documents import Document

from config import Config
from services.document_service import build_chunk_id, sanitize_metadata
from services.embedding_service import EmbeddingServiceError, embed_query, embed_texts

logger = logging.getLogger(__name__)

_UPSERT_BATCH_SIZE = 100

_client_lock = threading.Lock()
_clients: dict[str, chromadb.PersistentClient] = {}


class VectorStoreError(RuntimeError):
    """Raised when ChromaDB storage operations fail."""


def _resolve_persist_dir(persist_dir: Path | str | None) -> Path:
    raw = Config.CHROMA_DB_DIR if persist_dir is None else persist_dir
    return Path(raw).resolve()


def _resolve_collection_name(collection_name: str | None) -> str:
    name = (
        Config.CHROMA_COLLECTION_NAME if collection_name is None else collection_name
    ).strip()
    if not name:
        raise VectorStoreError("CHROMA_COLLECTION_NAME is not configured.")
    return name


def get_chroma_client(
    persist_dir: Path | str | None = None,
) -> chromadb.PersistentClient:
    """Return a cached persistent ChromaDB client for ``persist_dir``."""
    resolved = _resolve_persist_dir(persist_dir)
    key = str(resolved)
    with _client_lock:
        client = _clients.get(key)
        if client is None:
            try:
                resolved.mkdir(parents=True, exist_ok=True)
                client = chromadb.PersistentClient(path=key)
                _clients[key] = client
            except Exception as exc:
                logger.exception("Failed to initialize ChromaDB client")
                raise VectorStoreError(
                    "Could not initialize the local vector database."
                ) from exc
        return client


def reset_vector_clients() -> None:
    """Clear cached ChromaDB clients (useful for tests and restart simulations)."""
    with _client_lock:
        _clients.clear()


def get_collection(
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
):
    """Get or create the persistent ChromaDB collection configured for cosine distance."""
    client = get_chroma_client(persist_dir)
    name = _resolve_collection_name(collection_name)
    try:
        return client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        logger.exception("Failed to open ChromaDB collection '%s'", name)
        raise VectorStoreError(
            "Could not access the vector database collection."
        ) from exc


def count_vectors(
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
) -> int:
    """Return total number of stored chunk vectors in the collection."""
    collection = get_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )
    try:
        return int(collection.count())
    except Exception as exc:
        logger.exception("Failed to count ChromaDB vectors")
        raise VectorStoreError("Could not query vector database status.") from exc


def is_collection_empty(
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
) -> bool:
    """Return True when no document vectors are currently stored."""
    return (
        count_vectors(persist_dir=persist_dir, collection_name=collection_name) == 0
    )


def get_document_chunk_ids(
    document_id: str,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
) -> list[str]:
    """Return all stored chunk IDs associated with ``document_id``."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        return []
    collection = get_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )
    try:
        result = collection.get(where={"document_id": cleaned_id}, include=[])
        return list(result.get("ids") or [])
    except Exception as exc:
        logger.exception("Failed to fetch chunk IDs for document %s", cleaned_id)
        raise VectorStoreError("Could not read document vectors.") from exc


def delete_document_vectors(
    document_id: str,
    *,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete all vectors belonging to ``document_id`` from ChromaDB."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        raise ValueError("document_id cannot be blank.")

    collection = get_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )
    try:
        collection.delete(where={"document_id": cleaned_id})
    except Exception as exc:
        logger.exception("Failed to delete vectors for document %s", cleaned_id)
        raise VectorStoreError("Could not remove document vectors.") from exc


def _extract_chunk_id(chunk: Document, fallback_index: int) -> str:
    if chunk.id:
        return str(chunk.id)
    meta_id = chunk.metadata.get("chunk_id")
    if meta_id:
        return str(meta_id)
    doc_id = str(chunk.metadata.get("document_id") or "")
    if not doc_id:
        raise VectorStoreError("Each chunk must include a 'document_id' in metadata.")
    return build_chunk_id(doc_id, fallback_index)


def upsert_chunks(
    chunks: Sequence[Document],
    *,
    embeddings: Sequence[Sequence[float]] | None = None,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    api_key: str | None = None,
    batch_size: int = _UPSERT_BATCH_SIZE,
) -> list[str]:
    """Embed (if not precomputed) and upsert chunks into ChromaDB with dedup.

    Reprocessing a document updates existing IDs and removes any stale trailing
    chunk IDs for the same ``document_id``. If writing fails midway, partial
    writes for the touched document IDs are cleaned up.
    """
    if not chunks:
        return []
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, str | int | float | bool]] = []
    doc_ids_by_doc: dict[str, set[str]] = {}

    for idx, chunk in enumerate(chunks):
        chunk_id = _extract_chunk_id(chunk, idx)
        meta = sanitize_metadata(chunk.metadata)
        doc_id = str(meta.get("document_id") or "")
        if not doc_id:
            raise VectorStoreError(
                "Each chunk must include a 'document_id' in metadata."
            )
        meta["chunk_id"] = chunk_id
        ids.append(chunk_id)
        documents.append(chunk.page_content)
        metadatas.append(meta)
        doc_ids_by_doc.setdefault(doc_id, set()).add(chunk_id)

    if len(ids) != len(set(ids)):
        raise VectorStoreError("Duplicate chunk IDs detected in upsert batch.")

    if embeddings is None:
        vectors = embed_texts(
            documents,
            model_name=embedding_model_name,
            api_key=api_key,
        )
    else:
        if len(embeddings) != len(chunks):
            raise VectorStoreError(
                f"Expected {len(chunks)} embeddings, got {len(embeddings)}."
            )
        vectors = [list(vec) for vec in embeddings]

    collection = get_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )

    try:
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            collection.upsert(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=vectors[start:end],
                metadatas=metadatas[start:end],
            )

        # Remove stale chunks left over if a document shrank on reprocessing
        for doc_id, new_id_set in doc_ids_by_doc.items():
            existing = collection.get(where={"document_id": doc_id}, include=[])
            stale_ids = [
                cid for cid in (existing.get("ids") or []) if cid not in new_id_set
            ]
            if stale_ids:
                collection.delete(ids=stale_ids)
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        logger.exception("Failed while upserting chunks into ChromaDB")
        for doc_id in doc_ids_by_doc:
            try:
                collection.delete(where={"document_id": doc_id})
            except Exception:
                logger.exception(
                    "Failed to clean up partial vectors for document %s", doc_id
                )
        raise VectorStoreError("Failed to store document vectors in ChromaDB.") from exc

    return ids


def build_document_filter(
    document_ids: Sequence[str] | None,
) -> dict[str, Any] | None:
    """Build a ChromaDB ``where`` filter for optional document-ID scoping."""
    if not document_ids:
        return None
    cleaned = [doc_id.strip() for doc_id in document_ids if doc_id and doc_id.strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return {"document_id": cleaned[0]}
    return {"document_id": {"$in": cleaned}}


def _is_valid_distance(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def search_similar_chunks(
    query: str,
    *,
    top_k: int | None = None,
    document_ids: Sequence[str] | None = None,
    max_distance: float | None = None,
    query_embedding: Sequence[float] | None = None,
    persist_dir: Path | str | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    """Embed a question and retrieve the top-K most similar chunks from ChromaDB.

    Returns a list of chunk dictionaries ordered from most to least similar:
      - ``chunk_id``: stable chunk identifier
      - ``text``: chunk text content
      - ``metadata``: sanitized source metadata (``document_id``, ``source``,
        ``page``, ``chunk_index``, ``chunk_id``)
      - ``distance`` (included only when ChromaDB returns a finite numeric value):
        cosine distance where lower means more similar — NOT a probability or
        measure of factual correctness.

    Returns ``[]`` immediately if the collection is empty (without calling the
    embedding API), or when filters / ``max_distance`` exclude all results.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("Query text cannot be blank.")

    k = Config.TOP_K if top_k is None else top_k
    if k < 1:
        raise ValueError(f"top_k must be >= 1, got {k}")

    collection = get_collection(
        persist_dir=persist_dir, collection_name=collection_name
    )
    try:
        total_count = int(collection.count())
    except Exception as exc:
        logger.exception("Failed to count ChromaDB vectors before retrieval")
        raise VectorStoreError("Could not query vector database status.") from exc

    if total_count == 0:
        return []

    where_filter = build_document_filter(document_ids)
    n_results = min(k, total_count)

    if query_embedding is None:
        vector = embed_query(
            cleaned_query,
            model_name=embedding_model_name,
            api_key=api_key,
        )
    else:
        vector = list(query_embedding)

    try:
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [vector],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter
        raw = collection.query(**query_kwargs)
    except EmbeddingServiceError:
        raise
    except Exception as exc:
        logger.exception("Failed to query ChromaDB collection")
        raise VectorStoreError("Could not retrieve relevant document chunks.") from exc

    ids_batch = (raw.get("ids") or [[]])[0]
    docs_batch = (raw.get("documents") or [[]])[0]
    metas_batch = (raw.get("metadatas") or [[]])[0]
    dists_batch = (raw.get("distances") or [[]])[0]

    results: list[dict[str, Any]] = []
    for idx, chunk_id in enumerate(ids_batch):
        text = docs_batch[idx] if idx < len(docs_batch) else ""
        meta = metas_batch[idx] if idx < len(metas_batch) else {}
        distance = dists_batch[idx] if idx < len(dists_batch) else None

        if max_distance is not None and _is_valid_distance(distance):
            if float(distance) > max_distance:
                continue

        entry: dict[str, Any] = {
            "chunk_id": str(chunk_id),
            "text": text or "",
            "metadata": sanitize_metadata(meta or {}),
        }
        if _is_valid_distance(distance):
            entry["distance"] = round(float(distance), 4)
        results.append(entry)

    return results
