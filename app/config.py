"""Konfigurasi aplikasi Flask KopiGrade (T3.1)."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR: Path = Path(__file__).resolve().parent.parent


class Config:
    """Konfigurasi utama aplikasi KopiGrade."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    MAX_CONTENT_LENGTH: int = 5 * 1024 * 1024  # 5 MB
    ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "webp"}

    UPLOAD_DIR: Path = Path(os.environ.get("UPLOAD_DIR", str(ROOT_DIR / "uploads")))
    DATABASE: Path = Path(os.environ.get("DATABASE", str(ROOT_DIR / "instance" / "kopigrade.sqlite")))

    MODEL_DIR: Path = ROOT_DIR / "model"
    MODEL_BACKEND: str = os.environ.get("MODEL_BACKEND", "yolo_onnx").lower()
    MODEL_YOLO_ONNX_PATH: Path = Path(
        os.environ.get("MODEL_YOLO_ONNX_PATH", str(MODEL_DIR / "coffee_yolo.onnx"))
    )
    YOLO_CONF_THRESHOLD: float = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.25"))
    YOLO_IOU_THRESHOLD: float = float(os.environ.get("YOLO_IOU_THRESHOLD", "0.48"))
    MODEL_TFLITE_PATH: Path = Path(os.environ.get("MODEL_TFLITE_PATH", str(MODEL_DIR / "coffee_cnn.tflite")))
    MODEL_XAI_TFLITE_PATH: Path = Path(os.environ.get("MODEL_XAI_TFLITE_PATH", str(MODEL_DIR / "coffee_cnn_xai.tflite")))
    HEAD_WEIGHTS_PATH: Path = Path(os.environ.get("HEAD_WEIGHTS_PATH", str(MODEL_DIR / "head_weights.npz")))
    MODEL_KERAS_PATH: Path = Path(os.environ.get("MODEL_KERAS_PATH", str(MODEL_DIR / "coffee_cnn.keras")))
    LABELS_PATH: Path = Path(os.environ.get("LABELS_PATH", str(MODEL_DIR / "labels.json")))
    MODEL_CARD_PATH: Path = Path(os.environ.get("MODEL_CARD_PATH", str(MODEL_DIR / "model_card.json")))
    EXPERIMENTS_PATH: Path = Path(os.environ.get("EXPERIMENTS_PATH", str(MODEL_DIR / "experiments.json")))
    MORPH_REFERENCE_PATH: Path = Path(os.environ.get("MORPH_REFERENCE_PATH", str(MODEL_DIR / "morph_reference.json")))
    SAMPLES_MANIFEST_PATH: Path = Path(
        os.environ.get("SAMPLES_MANIFEST_PATH", str(ROOT_DIR / "app" / "static" / "samples" / "samples.json"))
    )

    XAI_ENABLED: bool = os.environ.get("XAI_ENABLED", "true").lower() in ("1", "true", "yes")
    MORPH_ENABLED: bool = os.environ.get("MORPH_ENABLED", "true").lower() in ("1", "true", "yes")

    LOT_MIN_IMAGES: int = int(os.environ.get("LOT_MIN_IMAGES", "2"))
    LOT_MAX_IMAGES: int = int(os.environ.get("LOT_MAX_IMAGES", "20"))
    LOT_FORM_MAX_BYTES: int = int(os.environ.get("LOT_FORM_MAX_BYTES", str(20 * 1024 * 1024)))
    LOT_DEFECT_GOOD_MAX: float = float(os.environ.get("LOT_DEFECT_GOOD_MAX", "5.0"))
    LOT_DEFECT_WARN_MAX: float = float(os.environ.get("LOT_DEFECT_WARN_MAX", "15.0"))
    LOT_LOWCONF_WARN_RATIO: float = float(os.environ.get("LOT_LOWCONF_WARN_RATIO", "0.30"))

    LOW_CONFIDENCE: float = 0.60
    UNSAVED_TTL_HOURS: int = 24
    HISTORY_PAGE_SIZE: int = 20
    TIMEZONE: str = "Asia/Jakarta"

    CSRF_ENABLED: bool = True
    TESTING: bool = False

    TEAM: list[dict[str, str]] = [
        {
            "nama": "Raden Aryo Dwiputra Permana",
            "nim": "224443017",
            "peran": "UI/UX Designer, Frontend Engineer & QA (Desain Figma, Antarmuka Web, Kamera WebRTC, Pengujian & Visual QA)",
        },
        {
            "nama": "Rafiq Kusuma Hidayat",
            "nim": "224443019",
            "peran": "Scrum Master & Backend Engineer (Flask, SQLite, REST API, ONNX Runtime, Mode Lot, Ekspor CSV & Deploy)",
        },
        {
            "nama": "Situngkir Johan Paska",
            "nim": "224443022",
            "peran": "Product Owner & ML Engineer (Dataset USK-Coffee, Arsitektur CNN Kustom, Pelatihan & Evaluasi YOLO11s)",
        },
    ]


class TestConfig(Config):
    """Konfigurasi pengujian otomatis (pytest)."""

    TESTING: bool = True
    SECRET_KEY: str = "test-secret-key-kopigrade"


CONFIG_MAP: dict[str, type[Config]] = {
    "default": Config,
    "production": Config,
    "development": Config,
    "testing": TestConfig,
}
