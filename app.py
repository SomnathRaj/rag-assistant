"""Application factory and entry point for the Personal Knowledge Base AI Assistant."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template
from werkzeug.exceptions import HTTPException

from config import Config
from routes.chat_routes import chat_bp
from routes.document_routes import document_bp

ERROR_MESSAGES = {
    400: "Bad request.",
    404: "The requested resource was not found.",
    413: "Uploaded file exceeds the maximum allowed size.",
    500: "An unexpected server error occurred.",
    503: "The required AI service is currently unavailable.",
}


def _json_error(status_code: int, message: str | None = None):
    safe_message = message or ERROR_MESSAGES.get(status_code, "Request failed.")
    return (
        jsonify(
            {
                "success": False,
                "error": {
                    "code": status_code,
                    "message": safe_message,
                },
            }
        ),
        status_code,
    )


def register_error_handlers(app: Flask) -> None:
    """Register consistent JSON error handlers that never leak internals."""

    @app.errorhandler(400)
    def handle_bad_request(error: HTTPException):
        return _json_error(400, ERROR_MESSAGES[400])

    @app.errorhandler(404)
    def handle_not_found(error: HTTPException):
        return _json_error(404, ERROR_MESSAGES[404])

    @app.errorhandler(413)
    def handle_payload_too_large(error: HTTPException):
        max_mb = app.config.get("MAX_UPLOAD_SIZE_MB", 10)
        return _json_error(
            413, f"Uploaded file exceeds the maximum allowed size of {max_mb} MB."
        )

    @app.errorhandler(503)
    def handle_service_unavailable(error: HTTPException):
        return _json_error(503, ERROR_MESSAGES[503])

    @app.errorhandler(500)
    def handle_internal_error(error: Exception):
        app.logger.exception("Unhandled server error")
        return _json_error(500, ERROR_MESSAGES[500])

    @app.errorhandler(Exception)
    def handle_unexpected_exception(error: Exception):
        if isinstance(error, HTTPException):
            code = error.code or 500
            return _json_error(code, ERROR_MESSAGES.get(code))
        app.logger.exception("Unhandled exception")
        return _json_error(500, ERROR_MESSAGES[500])


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    # Ensure required local storage directories exist
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["CHROMA_DB_DIR"]).mkdir(parents=True, exist_ok=True)

    # Register blueprints
    app.register_blueprint(document_bp)
    app.register_blueprint(chat_bp)

    # Register error handlers
    register_error_handlers(app)

    @app.get("/api/health")
    def health_check():
        return jsonify(
            {
                "success": True,
                "status": "ok",
                "service": "rag-assistant",
                "gemini_configured": bool(app.config.get("GOOGLE_API_KEY")),
            }
        )

    @app.get("/")
    def index():
        allowed_exts = sorted(app.config["ALLOWED_EXTENSIONS"])
        return render_template(
            "index.html",
            allowed_extensions=[ext.upper() for ext in allowed_exts],
            max_upload_size_mb=app.config["MAX_UPLOAD_SIZE_MB"],
        )

    @app.get("/chat")
    def chat():
        return render_template("chat.html")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=app.config["DEBUG"])
