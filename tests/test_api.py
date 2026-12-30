"""End-to-end Flask API tests using test client, temp storage, and mocked AI services."""

from __future__ import annotations

from unittest.mock import patch

from conftest import FakeLLM, make_pdf_bytes, upload_file
from services.embedding_service import EmbeddingServiceError
from services.rag_service import LLMServiceError, NO_DOCUMENTS_MESSAGE
from services.vector_service import count_vectors, get_document_chunk_ids, reset_vector_clients


def test_health_pages_and_static(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.get_json()
    assert body["success"] is True and body["status"] == "ok"
    assert "test-dummy-key" not in r.get_data(as_text=True)

    assert client.get("/").status_code == 200
    assert client.get("/chat").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_upload_lifecycle_duplicates_persistence_and_delete(app_and_dirs, mock_embeddings):
    app, upload_dir, chroma_dir = app_and_dirs
    client = app.test_client()

    pdf = make_pdf_bytes(
        ["Flask is a lightweight Python web framework.", "SQLAlchemy is a Python SQL toolkit."]
    )
    r_pdf = upload_file(client, pdf, "python_guide.pdf")
    assert r_pdf.status_code == 201
    pdf_data = r_pdf.get_json()
    assert pdf_data["status"] == "Completed" and pdf_data["page_count"] == 2
    pdf_id = pdf_data["document_id"]

    r_txt = upload_file(client, b"Django is a batteries-included web framework.", "django.txt")
    assert r_txt.status_code == 201
    django_id = r_txt.get_json()["document_id"]

    # Duplicate upload skipped
    r_dup = upload_file(client, pdf, "python_guide.pdf")
    assert r_dup.status_code == 200 and r_dup.get_json()["duplicate"] is True
    assert r_dup.get_json()["document_id"] == pdf_id

    # Restart simulation -> vectors persist
    total_before = count_vectors(persist_dir=chroma_dir, collection_name="pytest_kb")
    reset_vector_clients()
    assert count_vectors(persist_dir=chroma_dir, collection_name="pytest_kb") == total_before

    # List documents (no internal paths or stored_filename)
    r_list = client.get("/api/documents")
    assert r_list.status_code == 200 and r_list.get_json()["count"] == 2
    assert "stored_filename" not in r_list.get_data(as_text=True)
    assert str(upload_dir) not in r_list.get_data(as_text=True)

    # Delete PDF -> vectors, file, metadata removed; Django remains searchable
    r_del = client.delete(f"/api/documents/{pdf_id}")
    assert r_del.status_code == 200
    assert not (upload_dir / f"{pdf_id}.pdf").exists()
    assert get_document_chunk_ids(pdf_id, persist_dir=chroma_dir, collection_name="pytest_kb") == []
    assert client.get(f"/api/documents/{pdf_id}").status_code == 404

    with patch("services.rag_service.get_llm", return_value=FakeLLM("Django is batteries-included.")):
        r_ask = client.post("/api/chat/ask", json={"question": "What is Django?"})
    assert r_ask.status_code == 200
    ask_body = r_ask.get_json()
    assert ask_body["sources"] == [{"filename": "django.txt", "page": 1}]
    assert ask_body["retrieved_chunks"][0]["metadata"]["document_id"] == django_id


def test_security_and_validation_errors(app_and_dirs, mock_embeddings):
    app, _, _ = app_and_dirs

    @app.get("/__test_500")
    def _boom():
        raise RuntimeError("secret /internal/path leak")

    client = app.test_client()

    # Path traversal neutralized
    r_trav = upload_file(client, b"Flask traversal test.", "../../evil.txt")
    assert r_trav.status_code == 201
    assert r_trav.get_json()["filename"] == "evil.txt"

    # Unsupported, empty, fake PDF
    assert upload_file(client, b"x", "file.exe").status_code == 400
    assert upload_file(client, b"", "empty.txt").status_code == 400
    assert upload_file(client, b"not a pdf", "fake.pdf").status_code == 400

    # Oversize upload (413)
    r_big = upload_file(client, b"a" * (1024 * 1024 + 10), "big.txt")
    assert r_big.status_code == 413 and r_big.get_json()["error"]["code"] == 413

    # Corrupt & blank PDFs marked Failed
    assert upload_file(client, b"%PDF-1.4\nBAD", "corrupt.pdf").status_code == 400
    assert upload_file(client, make_pdf_bytes([""]), "blank.pdf").status_code == 400

    # No internal stack traces or paths in 404 or 500
    r404 = client.get("/api/documents/nonexistent")
    assert r404.status_code == 404 and "Traceback" not in r404.get_data(as_text=True)

    r500 = client.get("/__test_500")
    assert r500.status_code == 500
    raw = r500.get_data(as_text=True)
    assert "secret" not in raw and "/internal/path" not in raw and "Traceback" not in raw


def test_chat_empty_db_blank_and_503(client, mock_embeddings):
    assert client.post("/api/chat/ask", json={"question": "   "}).status_code == 400

    r_empty = client.post("/api/chat/ask", json={"question": "What is Flask?"})
    assert r_empty.status_code == 200
    assert r_empty.get_json()["answer"] == NO_DOCUMENTS_MESSAGE

    # Upload doc then simulate Gemini outage (503)
    upload_file(client, b"Flask web framework.", "flask.txt")
    with patch(
        "services.rag_service.get_llm",
        return_value=FakeLLM(RuntimeError("429 RESOURCE_EXHAUSTED")),
    ):
        r_503 = client.post("/api/chat/ask", json={"question": "What is Flask?"})
    assert r_503.status_code == 503
    assert "test-dummy-key" not in r_503.get_data(as_text=True)

    # Also simulate embedding service error on upload (503 -> Failed -> Retry succeeds)
    with patch(
        "services.vector_service.embed_texts",
        side_effect=EmbeddingServiceError("Gemini API rate limit or quota exceeded."),
    ):
        r_fail = upload_file(client, b"Flask retry doc.", "retry.txt")
    assert r_fail.status_code == 503 and r_fail.get_json()["status"] == "Failed"
    failed_id = r_fail.get_json()["document_id"]

    r_retry = client.post(f"/api/documents/{failed_id}/retry")
    assert r_retry.status_code == 200 and r_retry.get_json()["status"] == "Completed"
