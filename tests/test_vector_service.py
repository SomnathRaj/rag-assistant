"""Unit tests for persistent ChromaDB storage and similarity retrieval."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from services import vector_service as vs


def _chunks(doc_id: str, count: int, source: str) -> list[Document]:
    return [
        Document(
            id=f"{doc_id}_{i}",
            page_content=f"Chunk {i} from {source}",
            metadata={
                "document_id": doc_id,
                "source": source,
                "page": i + 1,
                "chunk_index": i,
                "chunk_id": f"{doc_id}_{i}",
            },
        )
        for i in range(count)
    ]


def test_empty_collection_and_empty_search(tmp_path: Path):
    chroma_dir = tmp_path / "chroma"
    assert vs.is_collection_empty(persist_dir=chroma_dir, collection_name="test_kb") is True
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name="test_kb") == 0
    # Must short-circuit without calling Gemini embedding API
    assert (
        vs.search_similar_chunks(
            "What is Flask?",
            persist_dir=chroma_dir,
            collection_name="test_kb",
            api_key="",
        )
        == []
    )


def test_upsert_dedupe_stale_cleanup_restart_and_delete(tmp_path: Path):
    chroma_dir = tmp_path / "chroma"
    col = "test_kb"

    vs.upsert_chunks(
        _chunks("doc-a", 3, "a.pdf"),
        embeddings=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    vs.upsert_chunks(
        _chunks("doc-b", 2, "b.txt"),
        embeddings=[[0.0, 1.0, 0.0], [0.0, 0.9, 0.1]],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name=col) == 5

    # Reprocessing same IDs creates no duplicates
    vs.upsert_chunks(
        _chunks("doc-a", 3, "a.pdf"),
        embeddings=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.8, 0.2, 0.0]],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name=col) == 5

    # Reprocessing shorter version removes stale chunk doc-a_2
    vs.upsert_chunks(
        _chunks("doc-a", 2, "a.pdf"),
        embeddings=[[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    assert sorted(
        vs.get_document_chunk_ids("doc-a", persist_dir=chroma_dir, collection_name=col)
    ) == ["doc-a_0", "doc-a_1"]
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name=col) == 4

    # Simulated restart
    vs.reset_vector_clients()
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name=col) == 4

    # Delete doc-a, confirm doc-b stays searchable
    vs.delete_document_vectors("doc-a", persist_dir=chroma_dir, collection_name=col)
    assert (
        vs.get_document_chunk_ids("doc-a", persist_dir=chroma_dir, collection_name=col)
        == []
    )
    hits = vs.search_similar_chunks(
        "query",
        top_k=2,
        query_embedding=[0.0, 1.0, 0.0],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    assert hits and all(h["metadata"]["document_id"] == "doc-b" for h in hits)


def test_partial_batch_failure_rolls_back(tmp_path: Path):
    chroma_dir = tmp_path / "chroma"
    col = "test_kb"
    vs.upsert_chunks(
        _chunks("doc-ok", 2, "ok.txt"),
        embeddings=[[1.0, 0.0]] * 2,
        persist_dir=chroma_dir,
        collection_name=col,
    )

    real_col = vs.get_collection(persist_dir=chroma_dir, collection_name=col)
    calls = {"n": 0}

    class FlakyCollection:
        def __getattr__(self, name):
            return getattr(real_col, name)

        def upsert(self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("disk error")
            return real_col.upsert(*args, **kwargs)

    with patch.object(vs, "get_collection", return_value=FlakyCollection()):
        with pytest.raises(vs.VectorStoreError):
            vs.upsert_chunks(
                _chunks("doc-fail", 4, "fail.txt"),
                embeddings=[[0.0, 1.0]] * 4,
                persist_dir=chroma_dir,
                collection_name=col,
                batch_size=2,
            )

    assert (
        vs.get_document_chunk_ids(
            "doc-fail", persist_dir=chroma_dir, collection_name=col
        )
        == []
    )
    assert vs.count_vectors(persist_dir=chroma_dir, collection_name=col) == 2


def test_search_filters_and_distance_cutoff(tmp_path: Path):
    chroma_dir = tmp_path / "chroma"
    col = "test_kb"
    assert vs.build_document_filter(None) is None
    assert vs.build_document_filter(["a"]) == {"document_id": "a"}
    assert vs.build_document_filter(["a", "b"]) == {"document_id": {"$in": ["a", "b"]}}

    vs.upsert_chunks(
        _chunks("d1", 1, "one.pdf") + _chunks("d2", 1, "two.txt"),
        embeddings=[[1.0, 0.0], [0.0, 1.0]],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    hits = vs.search_similar_chunks(
        "q",
        top_k=2,
        document_ids=["d2"],
        query_embedding=[1.0, 0.0],
        persist_dir=chroma_dir,
        collection_name=col,
    )
    assert len(hits) == 1 and hits[0]["chunk_id"] == "d2_0"

    assert (
        vs.search_similar_chunks(
            "q",
            top_k=2,
            max_distance=0.05,
            query_embedding=[0.0, 1.0],
            persist_dir=chroma_dir,
            collection_name=col,
        )[0]["chunk_id"]
        == "d2_0"
    )
    assert (
        vs.search_similar_chunks(
            "q",
            top_k=2,
            max_distance=0.01,
            query_embedding=[0.7, 0.7],
            persist_dir=chroma_dir,
            collection_name=col,
        )
        == []
    )
