"""Unit test untuk Predictor singleton dan paritas inferensi (T3.2 & T5.1)."""

from __future__ import annotations

import csv
import io
import time

import keras
import numpy as np
from PIL import Image

from app import create_app
from app.predictor import Predictor, get_predictor, reset_predictor
from src.config import CLASSES, MODEL_DIR, ROOT_DIR, SPLIT_CSV
from src.preprocess import preprocess


def test_predictor_singleton_and_output_structure(tmp_path) -> None:
    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
            "MODEL_BACKEND": "tflite",
        },
    )
    with app.app_context():
        p1 = get_predictor()
        p2 = get_predictor()
        assert p1 is p2
        assert "tflite" in p1.active_backend

        sample = ROOT_DIR / "tests" / "fixtures" / "premium_1.png"
        t0 = time.perf_counter()
        result = p1.predict(sample.read_bytes())
        elapsed = time.perf_counter() - t0

        assert elapsed < 1.0
        assert result["label_key"] in CLASSES
        assert isinstance(result["label_name"], str)
        assert result["mutu"] in (1, 2, 3, 4)
        assert 0.0 <= result["confidence"] <= 1.0
        assert "," in result["confidence_text"] and result["confidence_text"].endswith("%")
        assert isinstance(result["low_confidence"], bool)
        assert result["inference_ms"] >= 1
        assert len(result["probabilities"]) == 4

        probs = [item["prob"] for item in result["probabilities"]]
        assert np.isclose(sum(probs), 1.0, atol=1e-4)
        # Harus urut descending
        assert probs == sorted(probs, reverse=True)


def test_predictor_matches_keras_reference_on_10_test_images(tmp_path) -> None:
    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
            "MODEL_BACKEND": "tflite",
        },
    )
    rows = [
        r for r in csv.DictReader(SPLIT_CSV.open("r", encoding="utf-8")) if r["split"] == "test"
    ][:10]
    keras_model = keras.models.load_model(MODEL_DIR / "coffee_cnn.keras")

    with app.app_context():
        predictor = get_predictor()
        for r in rows:
            img_path = ROOT_DIR / r["filepath"]
            batch = preprocess(img_path)
            ref_probs = keras_model.predict(batch, verbose=0)[0]
            ref_idx = int(np.argmax(ref_probs))
            ref_key = CLASSES[ref_idx]

            pred = predictor.predict(img_path.read_bytes())
            assert pred["label_key"] == ref_key


def test_predictor_handles_rgba_png_and_exif_rotated_inputs(tmp_path) -> None:
    predictor = Predictor(
        backend="tflite",
        tflite_path=MODEL_DIR / "coffee_cnn.tflite",
        keras_path=MODEL_DIR / "coffee_cnn.keras",
        labels_path=MODEL_DIR / "labels.json",
        model_card_path=MODEL_DIR / "model_card.json",
    )

    # RGBA PNG
    rgba = Image.new("RGBA", (200, 200), color=(90, 140, 80, 180))
    buf_rgba = io.BytesIO()
    rgba.save(buf_rgba, format="PNG")
    res_rgba = predictor.predict(buf_rgba.getvalue())
    assert res_rgba["label_key"] in CLASSES

    # EXIF-rotated JPEG
    rgb = Image.new("RGB", (240, 160), color=(110, 90, 70))
    exif = rgb.getexif()
    exif[0x0112] = 6
    buf_exif = io.BytesIO()
    rgb.save(buf_exif, format="JPEG", exif=exif.tobytes())
    res_exif = predictor.predict(buf_exif.getvalue())
    assert res_exif["label_key"] in CLASSES


def test_predictor_keras_fallback_backend() -> None:
    predictor = Predictor(
        backend="keras",
        tflite_path=MODEL_DIR / "coffee_cnn.tflite",
        keras_path=MODEL_DIR / "coffee_cnn.keras",
        labels_path=MODEL_DIR / "labels.json",
        model_card_path=MODEL_DIR / "model_card.json",
    )
    assert predictor.active_backend == "keras"
    sample = ROOT_DIR / "tests" / "fixtures" / "longberry_1.png"
    res = predictor.predict(sample)
    assert res["label_key"] in CLASSES
