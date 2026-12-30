"""Unit tests for validation, loading, chunking, duplicates, and storage helpers."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from langchain_core.documents import Document
from werkzeug.datastructures import FileStorage

from conftest import make_pdf_bytes
from services.document_service import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    DocumentProcessingError,
    DocumentValidationError,
    build_chunk_id,
    delete_document_record_and_file,
    ingest_upload,
    list_documents,
    load_document,
    sanitize_filename,
    sanitize_metadata,
    split_documents,
    validate_upload,
)

ALLOWED = frozenset({"pdf", "txt"})


def _file_storage(data: bytes, filename: str) -> FileStorage:
    return FileStorage(stream=io.BytesIO(data), filename=filename)


def test_sanitize_filename_blocks_traversal():
    assert sanitize_filename("../../evil.pdf") == "evil.pdf"
    assert sanitize_filename(r"..\..\win\evil.txt") == "evil.txt"
    assert sanitize_filename("../../") == ""
    assert sanitize_filename("my notes.pdf") == "my_notes.pdf"


def test_validate_upload_accepts_pdf_and_txt():
    pdf = validate_upload(_file_storage(make_pdf_bytes(["hello"]), "a.pdf"), ALLOWED)
    assert pdf.filename == "a.pdf" and pdf.extension == "pdf" and len(pdf.content_hash) == 64

    txt = validate_upload(_file_storage("héllo".encode("utf-8-sig"), "b.txt"), ALLOWED)
    assert txt.filename == "b.txt" and txt.extension == "txt"


@pytest.mark.parametrize(
    "fs",
    [
        None,
        _file_storage(b"data", ""),
        _file_storage(b"data", "notes.docx"),
        _file_storage(b"", "empty.txt"),
        _file_storage(b"not really a pdf", "fake.pdf"),
        _file_storage(b"\x89PNG\x00\x01\x02", "binary.txt"),
        _file_storage(b"\xff\xfe\xfd", "bad_utf8.txt"),
    ],
)
def test_validate_upload_rejects_invalid_inputs(fs):
    with pytest.raises(DocumentValidationError):
        validate_upload(fs, ALLOWED)


def test_load_pdf_and_txt_preserve_metadata(tmp_path: Path):
    pdf_path = tmp_path / "doc.pdf"
    pdf_path.write_bytes(make_pdf_bytes(["Page one Flask", "Page two Django"]))
    pdf_docs = load_document(pdf_path, document_id="id-1", filename="guide.pdf", file_type="pdf")
    assert len(pdf_docs) == 2
    assert pdf_docs[0].metadata == {"document_id": "id-1", "source": "guide.pdf", "page": 1}
    assert pdf_docs[1].metadata == {"document_id": "id-1", "source": "guide.pdf", "page": 2}
    assert "Flask" in pdf_docs[0].page_content and "Django" in pdf_docs[1].page_content

    txt_path = tmp_path / "doc.txt"
    txt_path.write_bytes("\ufeffPython notes".encode("utf-8"))
    txt_docs = load_document(txt_path, document_id="id-2", filename="notes.txt", file_type="txt")
    assert len(txt_docs) == 1
    assert txt_docs[0].metadata == {"document_id": "id-2", "source": "notes.txt", "page": 1}
    assert txt_docs[0].page_content == "Python notes"


def test_load_empty_pdf_raises_processing_error(tmp_path: Path):
    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(make_pdf_bytes([""]))
    with pytest.raises(DocumentProcessingError):
        load_document(blank_pdf, document_id="id-blank", filename="blank.pdf", file_type="pdf")


def test_split_documents_metadata_types_and_stable_ids():
    pages = [
        Document(
            page_content=("Flask is a lightweight Python web framework. " * 10).strip(),
            metadata={"document_id": "doc-1", "source": "guide.pdf", "page": 1, "none_field": None},
        ),
        Document(
            page_content=("Django includes an ORM and admin panel. " * 6).strip(),
            metadata={"document_id": "doc-1", "source": "guide.pdf", "page": 2},
        ),
    ]
    chunks = split_documents(pages, chunk_size=150, chunk_overlap=25)
    assert len(chunks) >= 4
    for idx, ch in enumerate(chunks):
        expected_id = build_chunk_id("doc-1", idx)
        assert ch.id == expected_id
        assert ch.metadata["chunk_id"] == expected_id
        assert ch.metadata["chunk_index"] == idx
        assert ch.metadata["document_id"] == "doc-1"
        assert ch.metadata["source"] == "guide.pdf"
        assert ch.metadata["page"] in (1, 2)
        assert "none_field" not in ch.metadata
        for val in ch.metadata.values():
            assert isinstance(val, (str, int, float, bool))
        assert len(ch.page_content) <= 150

    again = split_documents(pages, chunk_size=150, chunk_overlap=25)
    assert [c.id for c in chunks] == [c.id for c in again]


def test_sanitize_metadata_filters_none_and_coerces():
    assert sanitize_metadata({"s": "x", "i": 2, "f": 0.5, "b": False, "n": None, "l": [1]}) == {
        "s": "x",
        "i": 2,
        "f": 0.5,
        "b": False,
        "l": "[1]",
    }


@pytest.mark.parametrize("cs,co", [(0, 0), (100, -1), (100, 100), (100, 120)])
def test_split_documents_invalid_params(cs, co):
    with pytest.raises(ValueError):
        split_documents([], chunk_size=cs, chunk_overlap=co)


def test_duplicate_policy_and_delete(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    payload = b"Flask is great for building web APIs."

    rec1, chunks1, dup1 = ingest_upload(
        _file_storage(payload, "flask.txt"),
        upload_dir=upload_dir,
        allowed_extensions=ALLOWED,
    )
    assert rec1["status"] == STATUS_COMPLETED and not dup1 and len(chunks1) == 1

    # Duplicate: same filename (case-insensitive) + same content hash
    rec2, chunks2, dup2 = ingest_upload(
        _file_storage(payload, "FLASK.TXT"),
        upload_dir=upload_dir,
        allowed_extensions=ALLOWED,
    )
    assert dup2 and rec2["id"] == rec1["id"] and chunks2 == []
    assert len(list_documents(upload_dir)) == 1

    # Different filename with same content -> new document
    rec3, _, dup3 = ingest_upload(
        _file_storage(payload, "flask_copy.txt"),
        upload_dir=upload_dir,
        allowed_extensions=ALLOWED,
    )
    assert not dup3 and rec3["id"] != rec1["id"]
    assert len(list_documents(upload_dir)) == 2

    deleted = delete_document_record_and_file(upload_dir, rec1["id"])
    assert deleted is not None and deleted["id"] == rec1["id"]
    assert not (upload_dir / f"{rec1['id']}.txt").exists()
    assert len(list_documents(upload_dir)) == 1


def test_corrupt_pdf_marked_failed(tmp_path: Path):
    upload_dir = tmp_path / "uploads"
    with pytest.raises(DocumentProcessingError) as exc_info:
        ingest_upload(
            _file_storage(b"%PDF-1.4\nCORRUPTED_BYTES", "corrupt.pdf"),
            upload_dir=upload_dir,
            allowed_extensions=ALLOWED,
        )
    assert getattr(exc_info.value, "document_id", None) is not None
    docs = list_documents(upload_dir)
    assert len(docs) == 1 and docs[0]["status"] == STATUS_FAILED
