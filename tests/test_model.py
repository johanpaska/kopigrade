"""Unit test untuk arsitektur CNN kustom dan pemeriksaan larangan model pretrained (T2.2 & T5.1)."""

from __future__ import annotations

import re

import numpy as np
import pytest

from src.config import CLASSES, IMG_SIZE, ROOT_DIR
from src.model import build_model


@pytest.mark.parametrize("variant", ["S1", "S2", "S3"])
def test_build_model_shapes_and_softmax(variant: str) -> None:
    model = build_model(variant)
    assert model.name == f"kopigrade_cnn_{variant}"
    assert model.input_shape == (None, IMG_SIZE, IMG_SIZE, 3)
    assert model.output_shape == (None, len(CLASSES))

    dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
    preds = model.predict(dummy, verbose=0)
    assert preds.shape == (1, len(CLASSES))
    assert np.isclose(float(preds.sum()), 1.0, atol=1e-5)
    assert np.all((preds >= 0.0) & (preds <= 1.0))


def test_s2_s3_parameter_count_in_budget() -> None:
    model_s2 = build_model("S2")
    model_s3 = build_model("S3")
    params_s2 = model_s2.count_params()
    params_s3 = model_s3.count_params()
    assert params_s2 == params_s3
    # Target T2.2: ±0,5–0,7 juta parameter
    assert 500_000 <= params_s2 <= 700_000


def test_invalid_variant_raises() -> None:
    with pytest.raises(ValueError):
        build_model("RESNET50")


def test_no_pretrained_or_applications_imports_in_codebase() -> None:
    forbidden = re.compile(
        r"\b(keras\.applications|tensorflow\.keras\.applications|keras_cv|torchvision\.models|"
        r"timm|transformers|tf_keras_vis|pytorch_grad_cam|captum|shap|lime|"
        r"rembg|segment_anything|mediapipe)\b|"
        r"(tf-keras-vis|pytorch-grad-cam|opencv-contrib|segment-anything|weights\s*=\s*['\"]imagenet['\"])",
        re.IGNORECASE,
    )
    for folder in ("src", "app"):
        target_dir = ROOT_DIR / folder
        if not target_dir.exists():
            continue
        for py_file in target_dir.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            match = forbidden.search(content)
            assert match is None, f"Ditemukan pola terlarang {match.group(0)!r} di {py_file}"

    # Pastikan aplikasi web produksi (app/) tetap ringan tanpa ketergantungan ultralytics/torch
    heavy_train = re.compile(r"\b(ultralytics|torch)\b", re.IGNORECASE)
    for py_file in (ROOT_DIR / "app").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        # Hanya cek baris import agar komentar/docstring tidak memicu false positive
        for line in content.splitlines():
            stripped = line.strip()
            if stripped.startswith(("import ", "from ")):
                assert heavy_train.search(stripped) is None, f"Impor training berat di {py_file}: {stripped}"
