"""Document upload and management API routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from services.document_service import (
    STATUS_FAILED,
    DocumentNotFoundError,
    DocumentProcessingError,
    DocumentValidationError,
    delete_document_record_and_file,
    get_document,
    ingest_upload,
    list_documents,
    retry_document,
)
from services.vector_service import (
    VectorStoreError,
    delete_document_vectors,
    upsert_chunks,
)

document_bp = Blueprint("documents", __name__, url_prefix="/api/documents")


def _error_response(status_code: int, message: str, **extra):
    payload = {
        "success": False,
        "error": {
            "code": status_code,
            "message": message,
        },
        **extra,
    }
    return jsonify(payload), status_code


def _make_index_callback():
    persist_dir = current_app.config["CHROMA_DB_DIR"]
    collection_name = current_app.config["CHROMA_COLLECTION_NAME"]
    embedding_model_name = current_app.config["GEMINI_EMBEDDING_MODEL"]
    api_key = current_app.config["GOOGLE_API_KEY"]

    def _index_chunks(chunks):
        return upsert_chunks(
            chunks,
            persist_dir=persist_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
            api_key=api_key,
        )

    return _index_chunks


@document_bp.post("/upload")
def upload_document():
    """Upload, validate, save, extract, chunk, embed, and store a document."""
    file_storage = request.files.get("file")

    try:
        record, _chunks, is_duplicate = ingest_upload(
            file_storage,
            upload_dir=current_app.config["UPLOAD_DIR"],
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            chunk_size=current_app.config["CHUNK_SIZE"],
            chunk_overlap=current_app.config["CHUNK_OVERLAP"],
            index_chunks=_make_index_callback(),
        )
    except DocumentValidationError as exc:
        return _error_response(400, str(exc))
    except DocumentProcessingError as exc:
        status_code = 503 if getattr(exc, "service_unavailable", False) else 400
        extra = {"status": STATUS_FAILED}
        doc_id = getattr(exc, "document_id", None)
        if doc_id:
            extra["document_id"] = doc_id
        return _error_response(status_code, str(exc), **extra)

    if is_duplicate:
        return (
            jsonify(
                {
                    "success": True,
                    "duplicate": True,
                    "document_id": record["id"],
                    "filename": record["filename"],
                    "status": record["status"],
                    "page_count": record["page_count"],
                    "char_count": record["char_count"],
                    "chunk_count": record["chunk_count"],
                    "message": (
                        "This document has already been uploaded and processed. "
                        "Skipping duplicate indexing."
                    ),
                }
            ),
            200,
        )

    return (
        jsonify(
            {
                "success": True,
                "duplicate": False,
                "document_id": record["id"],
                "filename": record["filename"],
                "status": record["status"],
                "page_count": record["page_count"],
                "char_count": record["char_count"],
                "chunk_count": record["chunk_count"],
                "message": "Document uploaded and indexed successfully.",
            }
        ),
        201,
    )


@document_bp.get("")
@document_bp.get("/")
def get_all_documents():
    """List uploaded documents with status and timestamps (newest first)."""
    docs = list_documents(current_app.config["UPLOAD_DIR"])
    return jsonify({"success": True, "documents": docs, "count": len(docs)}), 200


@document_bp.get("/<document_id>")
def get_single_document(document_id: str):
    """Return details and status for a single document (404 if missing)."""
    doc = get_document(current_app.config["UPLOAD_DIR"], document_id)
    if doc is None:
        return _error_response(404, "Document not found.")
    return jsonify({"success": True, "document": doc}), 200


@document_bp.delete("/<document_id>")
def remove_document(document_id: str):
    """Delete a document's vectors from ChromaDB, its stored file, and its metadata."""
    upload_dir = current_app.config["UPLOAD_DIR"]
    existing = get_document(upload_dir, document_id)
    if existing is None:
        return _error_response(404, "Document not found.")

    try:
        delete_document_vectors(
            document_id,
            persist_dir=current_app.config["CHROMA_DB_DIR"],
            collection_name=current_app.config["CHROMA_COLLECTION_NAME"],
        )
    except VectorStoreError as exc:
        return _error_response(503, str(exc))

    deleted = delete_document_record_and_file(upload_dir, document_id)
    if deleted is None:
        return _error_response(404, "Document not found.")

    return (
        jsonify(
            {
                "success": True,
                "document_id": deleted["id"],
                "filename": deleted["filename"],
                "message": "Document and its vectors deleted successfully.",
            }
        ),
        200,
    )


@document_bp.post("/<document_id>/retry")
def retry_failed_document(document_id: str):
    """Retry processing a Failed document upload using its saved file."""
    try:
        record = retry_document(
            current_app.config["UPLOAD_DIR"],
            document_id,
            chunk_size=current_app.config["CHUNK_SIZE"],
            chunk_overlap=current_app.config["CHUNK_OVERLAP"],
            index_chunks=_make_index_callback(),
        )
    except DocumentNotFoundError as exc:
        return _error_response(404, str(exc))
    except DocumentValidationError as exc:
        return _error_response(400, str(exc))
    except DocumentProcessingError as exc:
        status_code = 503 if getattr(exc, "service_unavailable", False) else 400
        return _error_response(
            status_code,
            str(exc),
            document_id=document_id,
            status=STATUS_FAILED,
        )

    return (
        jsonify(
            {
                "success": True,
                "document_id": record["id"],
                "filename": record["filename"],
                "status": record["status"],
                "page_count": record["page_count"],
                "char_count": record["char_count"],
                "chunk_count": record["chunk_count"],
                "message": "Document reprocessed and indexed successfully.",
            }
        ),
        200,
    )
