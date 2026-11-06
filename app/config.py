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
    MODEL_BACKEND: str = os.environ.get("MODEL_BACKEND", "tflite").lower()
    MODEL_TFLITE_PATH: Path = Path(os.environ.get("MODEL_TFLITE_PATH", str(MODEL_DIR / "coffee_cnn.tflite")))
    MODEL_KERAS_PATH: Path = Path(os.environ.get("MODEL_KERAS_PATH", str(MODEL_DIR / "coffee_cnn.keras")))
    LABELS_PATH: Path = Path(os.environ.get("LABELS_PATH", str(MODEL_DIR / "labels.json")))
    MODEL_CARD_PATH: Path = Path(os.environ.get("MODEL_CARD_PATH", str(MODEL_DIR / "model_card.json")))

    LOW_CONFIDENCE: float = 0.60
    UNSAVED_TTL_HOURS: int = 24
    HISTORY_PAGE_SIZE: int = 20
    TIMEZONE: str = "Asia/Jakarta"

    CSRF_ENABLED: bool = True
    TESTING: bool = False

    TEAM: list[dict[str, str]] = [
        {
            "nama": "Johan Paska Situngkir",
            "nim": "A1 (ML Engineer)",
            "peran": "Product Owner & Machine Learning Engineer (Dataset, Arsitektur & Pelatihan CNN)",
        },
        {
            "nama": "Rafiq (Anggota 2)",
            "nim": "A2 (Backend Engineer)",
            "peran": "Scrum Master & Backend Engineer (Flask, SQLite, Evaluasi & Deploy PythonAnywhere)",
        },
        {
            "nama": "Anggota 3",
            "nim": "A3 (Frontend & QA)",
            "peran": "UI/UX Designer, Frontend Engineer & QA (Desain Figma, Kamera Web, Pengujian)",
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
