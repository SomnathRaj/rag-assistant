"""Chat / question-answering API routes."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

from services.embedding_service import EmbeddingServiceError
from services.rag_service import LLMServiceError, answer_question
from services.vector_service import VectorStoreError

chat_bp = Blueprint("chat", __name__, url_prefix="/api/chat")


def _error_response(status_code: int, message: str):
    return (
        jsonify(
            {
                "success": False,
                "error": {
                    "code": status_code,
                    "message": message,
                },
            }
        ),
        status_code,
    )


@chat_bp.post("/ask")
def ask_question():
    """Answer a user question using retrieved document chunks and Gemini."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _error_response(
            400, "Invalid request body. Expected JSON with a 'question' field."
        )

    question = payload.get("question")
    if not isinstance(question, str) or not question.strip():
        return _error_response(400, "Question cannot be blank.")

    document_ids = payload.get("document_ids")
    if document_ids is not None:
        if not isinstance(document_ids, list) or not all(
            isinstance(item, str) for item in document_ids
        ):
            return _error_response(
                400, "'document_ids' must be a list of document ID strings."
            )

    try:
        result = answer_question(
            question,
            top_k=current_app.config["TOP_K"],
            document_ids=document_ids,
            retrieval_debug=current_app.config["RETRIEVAL_DEBUG"],
            persist_dir=current_app.config["CHROMA_DB_DIR"],
            collection_name=current_app.config["CHROMA_COLLECTION_NAME"],
            embedding_model_name=current_app.config["GEMINI_EMBEDDING_MODEL"],
            llm_model_name=current_app.config["GEMINI_MODEL"],
            api_key=current_app.config["GOOGLE_API_KEY"],
        )
    except ValueError as exc:
        return _error_response(400, str(exc))
    except (EmbeddingServiceError, VectorStoreError, LLMServiceError) as exc:
        return _error_response(503, str(exc))

    response_body = {
        "success": True,
        "answer": result["answer"],
        "sources": result["sources"],
    }
    if "retrieved_chunks" in result:
        response_body["retrieved_chunks"] = result["retrieved_chunks"]

    return jsonify(response_body), 200
