"""Shared pytest fixtures and helpers."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app import create_app
from services.vector_service import reset_vector_clients


def make_pdf_bytes(pages_text: list[str]) -> bytes:
    """Build a minimal valid PDF with Helvetica text on each page."""
    objs: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objs.append(body)
        return len(objs)

    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for txt in pages_text:
        safe = txt.replace("(", r"\(").replace(")", r"\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1")
        content_id = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode(
                "latin-1"
            )
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objs[catalog_id - 1] = f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode(
        "latin-1"
    )
    objs[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("latin-1")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode("latin-1") + obj + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1")
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode("latin-1")
    out += (
        f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("latin-1")
    return bytes(out)


def deterministic_vector(text: str) -> list[float]:
    """Produce a tiny deterministic 4-D embedding based on topic keywords."""
    low = text.lower()
    vec = [
        1.0 if "flask" in low else 0.0,
        1.0 if "django" in low else 0.0,
        1.0 if "sqlalchemy" in low else 0.0,
        1.0 if "bread" in low or "sourdough" in low else 0.0,
    ]
    if not any(vec):
        return [0.05, 0.05, 0.05, 0.05]
    return vec


def fake_embed_texts(texts, **_kwargs):
    return [deterministic_vector(t) for t in texts]


def fake_embed_query(text, **_kwargs):
    return deterministic_vector(text)


class FakeLLM:
    """Minimal mock LLM verifying prompt contents and returning grounded text."""

    def __init__(self, reply: str | list | Exception):
        self.reply = reply
        self.last_messages = None

    def invoke(self, messages):
        self.last_messages = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        return SimpleNamespace(content=self.reply)


@pytest.fixture()
def app_and_dirs(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    chroma_dir = tmp_path / "chroma_db"
    reset_vector_clients()
    app = create_app(
        {
            "TESTING": True,
            "PROPAGATE_EXCEPTIONS": False,
            "UPLOAD_DIR": upload_dir,
            "CHROMA_DB_DIR": chroma_dir,
            "CHROMA_COLLECTION_NAME": "pytest_kb",
            "MAX_CONTENT_LENGTH": 1024 * 1024,
            "MAX_UPLOAD_SIZE_MB": 1,
            "CHUNK_SIZE": 180,
            "CHUNK_OVERLAP": 30,
            "TOP_K": 3,
            "RETRIEVAL_DEBUG": True,
            "GOOGLE_API_KEY": "test-dummy-key",
        }
    )
    yield app, upload_dir, chroma_dir
    reset_vector_clients()


@pytest.fixture()
def client(app_and_dirs):
    app, _, _ = app_and_dirs
    return app.test_client()


@pytest.fixture()
def mock_embeddings():
    with (
        patch("services.vector_service.embed_texts", side_effect=fake_embed_texts),
        patch("services.vector_service.embed_query", side_effect=fake_embed_query),
    ):
        yield


def upload_file(client, content: bytes, filename: str):
    return client.post(
        "/api/documents/upload",
        data={"file": (io.BytesIO(content), filename)},
        content_type="multipart/form-data",
    )
