"""Factory aplikasi Flask KopiGrade (T3.1 & T3.7)."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.api import api_bp
from app.cli import register_cli
from app.config import CONFIG_MAP, Config
from app.database import close_db, ensure_db_initialized
from app.lot import lot_bp
from app.routes import main_bp
from app.storage import ERROR_MESSAGES
from app.utils import format_datetime_wib, format_number_id, format_percent, get_csrf_token
from src.config import CLASSES, CLASS_DISPLAY


def create_app(config_name: str | None = None, config_overrides: dict | None = None) -> Flask:
    """Membuat dan mengonfigurasi instance aplikasi Flask KopiGrade."""
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        static_url_path="/static",
    )

    cfg_cls = CONFIG_MAP.get(config_name or "default", Config)
    app.config.from_object(cfg_cls)
    if config_overrides:
        app.config.update(config_overrides)

    # Konfigurasi logging level INFO ke stdout (agar terbaca di log PythonAnywhere)
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter("[%(asctime)s] %(levelname)s in %(module)s: %(message)s")
    )
    if not app.logger.handlers:
        app.logger.addHandler(handler)
    app.logger.setLevel(logging.INFO)

    # Pastikan direktori upload dan database tersedia
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)
    ensure_db_initialized(app)
    app.teardown_appcontext(close_db)

    # Context processor & filter Jinja
    @app.context_processor
    def inject_globals() -> dict:
        return {
            "csrf_token": get_csrf_token,
            "CLASSES": CLASSES,
            "CLASS_DISPLAY": CLASS_DISPLAY,
        }

    app.jinja_env.globals["csrf_token"] = get_csrf_token
    app.jinja_env.globals["CLASSES"] = CLASSES
    app.jinja_env.globals["CLASS_DISPLAY"] = CLASS_DISPLAY
    app.jinja_env.filters["format_percent"] = format_percent
    app.jinja_env.filters["format_number_id"] = format_number_id
    app.jinja_env.filters["format_datetime_wib"] = format_datetime_wib

    # Register blueprints & CLI
    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(lot_bp)
    register_cli(app)

    # Error handlers (T3.7)
    def _is_api_request() -> bool:
        return request.path.startswith("/api/") or request.path == "/api"

    @app.errorhandler(404)
    def handle_404(err):
        if _is_api_request():
            return (
                jsonify(
                    {
                        "error": {
                            "code": "not_found",
                            "message": "Endpoint atau data tidak ditemukan.",
                        }
                    }
                ),
                404,
            )
        return (
            render_template(
                "error.html",
                page_title="Halaman tidak ditemukan",
                status_code=404,
                error_title="Halaman tidak ditemukan",
                error_message="Halaman atau hasil klasifikasi yang Anda cari tidak ditemukan atau sudah dihapus.",
                show_tab_bar=True,
                active_tab="scan",
            ),
            404,
        )

    @app.errorhandler(413)
    @app.errorhandler(RequestEntityTooLarge)
    def handle_413(err):
        msg = ERROR_MESSAGES["too_large"]
        if _is_api_request():
            return (
                jsonify(
                    {
                        "error": {
                            "code": "too_large",
                            "message": msg,
                        }
                    }
                ),
                413,
            )
        return (
            render_template(
                "error.html",
                page_title="Ukuran file terlalu besar",
                status_code=413,
                error_title="Ukuran file terlalu besar",
                error_message=msg,
                show_tab_bar=True,
                active_tab="scan",
            ),
            413,
        )

    @app.errorhandler(500)
    def handle_500(err):
        app.logger.error("Internal server error: %s", err)
        if _is_api_request():
            return (
                jsonify(
                    {
                        "error": {
                            "code": "server_error",
                            "message": "Terjadi kesalahan, coba lagi.",
                        }
                    }
                ),
                500,
            )
        return (
            render_template(
                "error.html",
                page_title="Terjadi kesalahan",
                status_code=500,
                error_title="Terjadi kesalahan",
                error_message="Maaf, terjadi gangguan saat memproses permintaan Anda. Silakan coba lagi.",
                show_tab_bar=True,
                active_tab="scan",
            ),
            500,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_exception(err: Exception):
        if isinstance(err, HTTPException):
            if err.code == 404:
                return handle_404(err)
            if err.code == 413:
                return handle_413(err)
            return err
        return handle_500(err)

    return app
