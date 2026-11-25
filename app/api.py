"""Blueprint REST API JSON untuk KopiGrade (T3.6)."""

from __future__ import annotations

from pathlib import Path
import uuid

from flask import Blueprint, current_app, jsonify, request, url_for

from app.database import insert_prediction
from app.lot import validate_batch_for_upload
from app.predictor import get_predictor
from app.routes import run_sample_prediction
from app.storage import UploadError, save_upload, validate_upload
from app.utils import verify_csrf

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.get("/health")
def api_health():
    """Endpoint pemeriksaan kesehatan aplikasi dan status model CNN."""
    try:
        predictor = get_predictor()
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "model_version": predictor.model_version,
                "backend": predictor.active_backend,
            }
        ), 200
    except Exception as exc:
        current_app.logger.exception("Health check gagal memuat model: %s", exc)
        return jsonify(
            {
                "status": "degraded",
                "model_loaded": False,
                "error": str(exc),
            }
        ), 500


@api_bp.post("/predict")
def api_predict():
    """Endpoint JSON untuk prediksi mutu biji kopi dari unggahan citra."""
    if not verify_csrf():
        return (
            jsonify(
                {
                    "error": {
                        "code": "csrf_invalid",
                        "message": "Sesi keamanan kedaluwarsa, muat ulang halaman.",
                    }
                }
            ),
            400,
        )

    try:
        batch_id_raw = (request.form.get("batch_id") or "").strip().lower()
        batch_id: str | None = None
        if batch_id_raw:
            ok_batch, err_code, err_msg = validate_batch_for_upload(batch_id_raw)
            if not ok_batch:
                return (
                    jsonify(
                        {
                            "error": {
                                "code": err_code,
                                "message": err_msg,
                            }
                        }
                    ),
                    400,
                )
            batch_id = batch_id_raw

        file_storage = request.files.get("image")
        raw_bytes = validate_upload(
            file_storage,
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            max_bytes=int(current_app.config["MAX_CONTENT_LENGTH"]),
        )
        image_file, thumb_file = save_upload(raw_bytes, Path(current_app.config["UPLOAD_DIR"]))
        predictor = get_predictor()
        result = predictor.predict(raw_bytes)

        pred_id = uuid.uuid4().hex
        insert_prediction(
            {
                "id": pred_id,
                "image_file": image_file,
                "thumb_file": thumb_file,
                "label_key": result["label_key"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "low_confidence": result["low_confidence"],
                "inference_ms": result["inference_ms"],
                "model_version": result["model_version"],
                "saved": False,
                "batch_id": batch_id,
                "cam": result.get("cam"),
                "morph": result.get("morph"),
                "detections": result.get("detections"),
            }
        )
        current_app.logger.info(
            "api_predict id=%s label=%s conf=%.4f ms=%d det=%d",
            pred_id,
            result["label_key"],
            result["confidence"],
            result["inference_ms"],
            int(result.get("detected_count", 0)),
        )
        return (
            jsonify(
                {
                    "id": pred_id,
                    "result_url": url_for("main.hasil_page", pred_id=pred_id),
                    "label": {
                        "key": result["label_key"],
                        "name": result["label_name"],
                        "mutu": result["mutu"],
                    },
                    "confidence": result["confidence"],
                    "confidence_text": result["confidence_text"],
                    "probabilities": result["probabilities"],
                    "low_confidence": result["low_confidence"],
                    "inference_ms": result["inference_ms"],
                    "detections": result.get("detections"),
                    "detected_count": int(result.get("detected_count", 0)),
                }
            ),
            200,
        )
    except UploadError as err:
        status_code = 413 if err.code == "too_large" else 400
        return (
            jsonify(
                {
                    "error": {
                        "code": err.code,
                        "message": err.message,
                    }
                }
            ),
            status_code,
        )
    except Exception as exc:
        current_app.logger.exception("Error pada api_predict: %s", exc)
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


@api_bp.post("/sample/<sample_id>")
def api_sample_predict(sample_id: str):
    """Endpoint JSON untuk prediksi cepat memakai citra sampel dari manifest (FR-15.2)."""
    if not verify_csrf():
        return (
            jsonify(
                {
                    "error": {
                        "code": "csrf_invalid",
                        "message": "Sesi keamanan kedaluwarsa, muat ulang halaman.",
                    }
                }
            ),
            400,
        )
    try:
        pred_id, result = run_sample_prediction(sample_id)
        return (
            jsonify(
                {
                    "id": pred_id,
                    "result_url": url_for("main.hasil_page", pred_id=pred_id),
                    "label": {
                        "key": result["label_key"],
                        "name": result["label_name"],
                        "mutu": result["mutu"],
                    },
                    "confidence": result["confidence"],
                    "confidence_text": result["confidence_text"],
                    "probabilities": result["probabilities"],
                    "low_confidence": result["low_confidence"],
                    "inference_ms": result["inference_ms"],
                }
            ),
            200,
        )
    except LookupError:
        return (
            jsonify(
                {
                    "error": {
                        "code": "bad_sample",
                        "message": "Sampel tidak ditemukan.",
                    }
                }
            ),
            404,
        )
    except Exception as exc:
        current_app.logger.exception("Error pada api_sample_predict: %s", exc)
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
