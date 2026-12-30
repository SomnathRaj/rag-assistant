"""Document validation, safe storage, metadata persistence, and text loading.

Duplicate Policy
----------------
A newly uploaded file is considered a duplicate when BOTH of the following match
an existing document record whose status is ``Completed``:
  1. Sanitized display filename (case-insensitive comparison).
  2. SHA-256 hash of the raw file bytes.

When a ``Completed`` duplicate is detected:
  - The file is NOT saved a second time and is NOT re-indexed.
  - The existing document record is returned with ``duplicate=True``.

If a previous upload with the same filename and content hash has status ``Failed``,
the new upload is allowed so failed uploads can be retried cleanly.
Uploading updated content under the same filename (different hash) or the same
content under a different filename is treated as a new document.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

logger = logging.getLogger(__name__)

STATUS_PENDING = "Pending"
STATUS_PROCESSING = "Processing"
STATUS_COMPLETED = "Completed"
STATUS_FAILED = "Failed"

METADATA_FILENAME = "_metadata.json"

_metadata_lock = threading.Lock()


class DocumentValidationError(ValueError):
    """Raised when an uploaded file fails format, name, or content validation."""


class DocumentProcessingError(RuntimeError):
    """Raised when text cannot be extracted from a saved document."""


class DocumentNotFoundError(LookupError):
    """Raised when a document ID does not exist in the metadata store."""


@dataclass(frozen=True)
class ValidatedUpload:
    """Validated upload payload ready for duplicate checks and storage."""

    filename: str
    extension: str
    content: bytes
    content_hash: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory traversal components and return a safe display filename."""
    if not raw_filename:
        return ""
    # Normalize Windows and POSIX separators before taking basename
    basename = os.path.basename(raw_filename.replace("\\", "/").strip())
    return secure_filename(basename)


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def validate_upload(
    file_storage: FileStorage | None,
    allowed_extensions: frozenset[str],
) -> ValidatedUpload:
    """Validate uploaded file presence, name, extension, size, and basic content."""
    if file_storage is None or not (file_storage.filename or "").strip():
        raise DocumentValidationError("No file selected. Please upload a PDF or TXT file.")

    safe_name = sanitize_filename(file_storage.filename)
    if not safe_name:
        raise DocumentValidationError("Invalid filename.")

    ext = _get_extension(safe_name)
    if not ext or ext not in allowed_extensions:
        allowed_display = ", ".join(sorted(e.upper() for e in allowed_extensions))
        raise DocumentValidationError(
            f"Unsupported file format. Accepted formats: {allowed_display}."
        )

    content = file_storage.read()
    if not content:
        raise DocumentValidationError("The uploaded file is empty.")

    if ext == "pdf" and not content.lstrip()[:5].startswith(b"%PDF"):
        raise DocumentValidationError(
            "Invalid PDF file: missing PDF header signature."
        )

    if ext == "txt":
        if b"\x00" in content:
            raise DocumentValidationError(
                "Invalid TXT file: binary content is not supported."
            )
        try:
            content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentValidationError(
                "Invalid TXT file: could not decode content as UTF-8 text."
            ) from exc

    content_hash = hashlib.sha256(content).hexdigest()
    return ValidatedUpload(
        filename=safe_name,
        extension=ext,
        content=content,
        content_hash=content_hash,
    )


def _metadata_file_path(upload_dir: Path) -> Path:
    return Path(upload_dir) / METADATA_FILENAME


def _load_metadata_unlocked(upload_dir: Path) -> list[dict[str, Any]]:
    path = _metadata_file_path(upload_dir)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to read document metadata store")
        return []


def _save_metadata_unlocked(upload_dir: Path, records: list[dict[str, Any]]) -> None:
    upload_dir = Path(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = _metadata_file_path(upload_dir)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(records, indent=2), encoding="utf-8")
    os.replace(tmp, target)


def to_public_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return client-safe document metadata (no internal paths or stored filenames)."""
    return {
        "id": record["id"],
        "filename": record["filename"],
        "file_type": record["file_type"],
        "size_bytes": record["size_bytes"],
        "status": record["status"],
        "error_message": record.get("error_message"),
        "page_count": record.get("page_count", 0),
        "char_count": record.get("char_count", 0),
        "chunk_count": record.get("chunk_count", 0),
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
    }


def find_duplicate(
    upload_dir: Path,
    filename: str,
    content_hash: str,
) -> dict[str, Any] | None:
    """Return an existing Completed record matching filename + content hash, if any."""
    target_name = filename.lower()
    with _metadata_lock:
        for record in _load_metadata_unlocked(upload_dir):
            if (
                record.get("status") == STATUS_COMPLETED
                and record.get("filename", "").lower() == target_name
                and record.get("content_hash") == content_hash
            ):
                return dict(record)
    return None


def create_document_record(
    upload_dir: Path,
    *,
    document_id: str,
    filename: str,
    stored_filename: str,
    file_type: str,
    size_bytes: int,
    content_hash: str,
    status: str = STATUS_PENDING,
) -> dict[str, Any]:
    """Persist a new document metadata record with initial Pending status."""
    now = _utc_now_iso()
    record: dict[str, Any] = {
        "id": document_id,
        "filename": filename,
        "stored_filename": stored_filename,
        "file_type": file_type,
        "size_bytes": size_bytes,
        "content_hash": content_hash,
        "status": status,
        "error_message": None,
        "page_count": 0,
        "char_count": 0,
        "chunk_count": 0,
        "created_at": now,
        "updated_at": now,
    }
    with _metadata_lock:
        records = _load_metadata_unlocked(upload_dir)
        records.append(record)
        _save_metadata_unlocked(upload_dir, records)
    return dict(record)


def update_document_record(
    upload_dir: Path,
    document_id: str,
    **updates: Any,
) -> dict[str, Any] | None:
    """Update fields on an existing document metadata record."""
    with _metadata_lock:
        records = _load_metadata_unlocked(upload_dir)
        for record in records:
            if record.get("id") == document_id:
                record.update(updates)
                record["updated_at"] = _utc_now_iso()
                _save_metadata_unlocked(upload_dir, records)
                return dict(record)
    return None


def save_uploaded_file(
    upload_dir: Path,
    document_id: str,
    extension: str,
    content: bytes,
) -> tuple[str, Path]:
    """Save file bytes under a safe UUID-based filename inside upload_dir."""
    resolved_dir = Path(upload_dir).resolve()
    resolved_dir.mkdir(parents=True, exist_ok=True)
    stored_filename = f"{document_id}.{extension}"
    target_path = (resolved_dir / stored_filename).resolve()

    if target_path.parent != resolved_dir:
        raise DocumentValidationError("Invalid storage destination.")

    target_path.write_bytes(content)
    return stored_filename, target_path


def load_document(
    file_path: Path,
    *,
    document_id: str,
    filename: str,
    file_type: str,
) -> list[Document]:
    """Extract text from a PDF or TXT file via LangChain loaders with clean metadata."""
    try:
        if file_type == "pdf":
            loader = PyPDFLoader(str(file_path))
            raw_docs = loader.load()
        elif file_type == "txt":
            loader = TextLoader(str(file_path), encoding="utf-8-sig")
            raw_docs = loader.load()
        else:
            raise DocumentValidationError(f"Unsupported file type: {file_type}")
    except DocumentValidationError:
        raise
    except Exception as exc:
        logger.exception("Failed to load document %s (%s)", document_id, file_type)
        raise DocumentProcessingError(
            "The uploaded file could not be read. It may be corrupted or unreadable."
        ) from exc

    normalized_docs: list[Document] = []
    total_chars = 0
    for idx, doc in enumerate(raw_docs):
        text = doc.page_content or ""
        total_chars += len(text.strip())

        raw_page = doc.metadata.get("page")
        if file_type == "pdf" and isinstance(raw_page, int):
            page_num = raw_page + 1
        elif isinstance(raw_page, int):
            page_num = raw_page if raw_page >= 1 else 1
        else:
            page_num = idx + 1

        normalized_docs.append(
            Document(
                page_content=text,
                metadata={
                    "document_id": document_id,
                    "source": filename,
                    "page": page_num,
                },
            )
        )

    if not normalized_docs or total_chars == 0:
        raise DocumentProcessingError(
            "No readable text could be extracted from this document. "
            "Scanned or image-only PDFs are not supported."
        )

    return normalized_docs


def build_chunk_id(document_id: str, chunk_index: int) -> str:
    """Return a stable, deterministic chunk ID for vector storage upsert/dedup."""
    return f"{document_id}_{chunk_index}"


def sanitize_metadata(metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Keep only ChromaDB-supported primitive metadata values (no None values)."""
    cleaned: dict[str, str | int | float | bool] = {}
    for key, value in metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            cleaned[str(key)] = value
        else:
            cleaned[str(key)] = str(value)
    return cleaned


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[Document]:
    """Split loaded documents into overlapping chunks with Chroma-safe metadata.

    Each returned chunk has:
      - ``chunk.id`` set to ``{document_id}_{chunk_index}``
      - ``chunk.metadata`` containing ``document_id``, ``source``, ``page``,
        ``chunk_index``, and ``chunk_id`` (all primitive types, no ``None``).
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap must be in [0, chunk_size), got {chunk_overlap}"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    raw_chunks = splitter.split_documents(documents)

    chunks: list[Document] = []
    for raw_chunk in raw_chunks:
        text = (raw_chunk.page_content or "").strip()
        if not text:
            continue

        chunk_index = len(chunks)
        document_id = str(raw_chunk.metadata.get("document_id") or "")
        source = str(raw_chunk.metadata.get("source") or "")
        raw_page = raw_chunk.metadata.get("page")
        page = raw_page if isinstance(raw_page, int) and not isinstance(raw_page, bool) else 1
        chunk_id = build_chunk_id(document_id, chunk_index)

        metadata = sanitize_metadata(
            {
                **raw_chunk.metadata,
                "document_id": document_id,
                "source": source,
                "page": page,
                "chunk_index": chunk_index,
                "chunk_id": chunk_id,
            }
        )
        chunks.append(
            Document(
                id=chunk_id,
                page_content=text,
                metadata=metadata,
            )
        )

    return chunks


def ingest_upload(
    file_storage: FileStorage | None,
    *,
    upload_dir: Path,
    allowed_extensions: frozenset[str],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    index_chunks: Callable[[list[Document]], Any] | None = None,
) -> tuple[dict[str, Any], list[Document], bool]:
    """Validate, deduplicate, save, load, chunk, and optionally index an upload.

    Returns:
        (public_record, chunked_documents, is_duplicate)
    """
    validated = validate_upload(file_storage, allowed_extensions)

    existing = find_duplicate(upload_dir, validated.filename, validated.content_hash)
    if existing is not None:
        return to_public_record(existing), [], True

    document_id = str(uuid.uuid4())
    stored_filename, file_path = save_uploaded_file(
        upload_dir, document_id, validated.extension, validated.content
    )

    # Lifecycle: Pending -> Processing -> Completed / Failed
    create_document_record(
        upload_dir,
        document_id=document_id,
        filename=validated.filename,
        stored_filename=stored_filename,
        file_type=validated.extension,
        size_bytes=len(validated.content),
        content_hash=validated.content_hash,
        status=STATUS_PENDING,
    )
    update_document_record(upload_dir, document_id, status=STATUS_PROCESSING)

    try:
        loaded_docs = load_document(
            file_path,
            document_id=document_id,
            filename=validated.filename,
            file_type=validated.extension,
        )
        chunks = split_documents(
            loaded_docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise DocumentProcessingError(
                "No text chunks could be created from this document."
            )
        if index_chunks is not None:
            index_chunks(chunks)
    except DocumentProcessingError as exc:
        failed_record = update_document_record(
            upload_dir,
            document_id,
            status=STATUS_FAILED,
            error_message=str(exc),
        )
        # Attach safe record metadata so the route can report document_id & Failed status
        exc.document_id = document_id  # type: ignore[attr-defined]
        exc.record = to_public_record(failed_record) if failed_record else None  # type: ignore[attr-defined]
        raise
    except Exception as exc:
        # Preserve safe service errors (e.g. EmbeddingServiceError, VectorStoreError)
        safe_msg = (
            str(exc)
            if type(exc).__name__ in {"EmbeddingServiceError", "VectorStoreError"}
            else "An unexpected error occurred while processing the document."
        )
        if safe_msg == "An unexpected error occurred while processing the document.":
            logger.exception("Unexpected error processing document %s", document_id)
        failed_record = update_document_record(
            upload_dir,
            document_id,
            status=STATUS_FAILED,
            error_message=safe_msg,
        )
        err = DocumentProcessingError(safe_msg)
        err.document_id = document_id  # type: ignore[attr-defined]
        err.record = to_public_record(failed_record) if failed_record else None  # type: ignore[attr-defined]
        err.service_unavailable = type(exc).__name__ in {  # type: ignore[attr-defined]
            "EmbeddingServiceError",
            "VectorStoreError",
        }
        raise err

    page_count = len(loaded_docs)
    char_count = sum(len(doc.page_content) for doc in loaded_docs)
    chunk_count = len(chunks)
    completed_record = update_document_record(
        upload_dir,
        document_id,
        status=STATUS_COMPLETED,
        page_count=page_count,
        char_count=char_count,
        chunk_count=chunk_count,
        error_message=None,
    )
    assert completed_record is not None
    return to_public_record(completed_record), chunks, False


def list_documents(upload_dir: Path) -> list[dict[str, Any]]:
    """Return all document metadata records (newest first), client-safe."""
    with _metadata_lock:
        records = _load_metadata_unlocked(upload_dir)
    ordered = sorted(
        records,
        key=lambda rec: rec.get("created_at", ""),
        reverse=True,
    )
    return [to_public_record(rec) for rec in ordered]


def get_document(
    upload_dir: Path,
    document_id: str,
    *,
    include_internal: bool = False,
) -> dict[str, Any] | None:
    """Return a single document record by ID, or None if not found."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        return None
    with _metadata_lock:
        for record in _load_metadata_unlocked(upload_dir):
            if record.get("id") == cleaned_id:
                return dict(record) if include_internal else to_public_record(record)
    return None


def delete_document_record_and_file(
    upload_dir: Path,
    document_id: str,
) -> dict[str, Any] | None:
    """Delete a document's stored file and metadata record; return deleted public record."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        return None

    with _metadata_lock:
        records = _load_metadata_unlocked(upload_dir)
        target: dict[str, Any] | None = None
        remaining: list[dict[str, Any]] = []
        for record in records:
            if record.get("id") == cleaned_id and target is None:
                target = record
            else:
                remaining.append(record)

        if target is None:
            return None

        stored_filename = str(target.get("stored_filename") or "")
        if stored_filename:
            resolved_dir = Path(upload_dir).resolve()
            file_path = (resolved_dir / stored_filename).resolve()
            if file_path.parent == resolved_dir and file_path.exists():
                try:
                    file_path.unlink()
                except OSError:
                    logger.exception("Failed to delete stored file for %s", cleaned_id)

        _save_metadata_unlocked(upload_dir, remaining)
        return to_public_record(target)


def retry_document(
    upload_dir: Path,
    document_id: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    index_chunks: Callable[[list[Document]], Any] | None = None,
) -> dict[str, Any]:
    """Retry processing a Failed document using its saved file."""
    record = get_document(upload_dir, document_id, include_internal=True)
    if record is None:
        raise DocumentNotFoundError("Document not found.")

    if record.get("status") != STATUS_FAILED:
        raise DocumentValidationError("Only failed documents can be retried.")

    stored_filename = str(record.get("stored_filename") or "")
    resolved_dir = Path(upload_dir).resolve()
    file_path = (resolved_dir / stored_filename).resolve() if stored_filename else None
    if file_path is None or file_path.parent != resolved_dir or not file_path.exists():
        raise DocumentProcessingError(
            "The stored file for this document is no longer available. Please upload it again."
        )

    update_document_record(
        upload_dir,
        document_id,
        status=STATUS_PROCESSING,
        error_message=None,
    )

    try:
        loaded_docs = load_document(
            file_path,
            document_id=document_id,
            filename=record["filename"],
            file_type=record["file_type"],
        )
        chunks = split_documents(
            loaded_docs,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise DocumentProcessingError(
                "No text chunks could be created from this document."
            )
        if index_chunks is not None:
            index_chunks(chunks)
    except DocumentProcessingError as exc:
        failed_record = update_document_record(
            upload_dir,
            document_id,
            status=STATUS_FAILED,
            error_message=str(exc),
        )
        exc.document_id = document_id  # type: ignore[attr-defined]
        exc.record = to_public_record(failed_record) if failed_record else None  # type: ignore[attr-defined]
        raise
    except Exception as exc:
        safe_msg = (
            str(exc)
            if type(exc).__name__ in {"EmbeddingServiceError", "VectorStoreError"}
            else "An unexpected error occurred while retrying the document."
        )
        if safe_msg == "An unexpected error occurred while retrying the document.":
            logger.exception("Unexpected error retrying document %s", document_id)
        failed_record = update_document_record(
            upload_dir,
            document_id,
            status=STATUS_FAILED,
            error_message=safe_msg,
        )
        err = DocumentProcessingError(safe_msg)
        err.document_id = document_id  # type: ignore[attr-defined]
        err.record = to_public_record(failed_record) if failed_record else None  # type: ignore[attr-defined]
        err.service_unavailable = type(exc).__name__ in {  # type: ignore[attr-defined]
            "EmbeddingServiceError",
            "VectorStoreError",
        }
        raise err

    completed_record = update_document_record(
        upload_dir,
        document_id,
        status=STATUS_COMPLETED,
        page_count=len(loaded_docs),
        char_count=sum(len(doc.page_content) for doc in loaded_docs),
        chunk_count=len(chunks),
        error_message=None,
    )
    assert completed_record is not None
    return to_public_record(completed_record)
