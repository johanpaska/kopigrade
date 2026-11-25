"""Unit tests for classical bean morphology and color analysis (T8.4 / §8.5)."""
from __future__ import annotations

import time

import numpy as np
from PIL import Image, ImageDraw

from app.morphology import analyze, shape_descriptor


def _draw_synthetic_shape(bbox: tuple[int, int, int, int], fill_rgb=(110, 85, 55)) -> Image.Image:
    img = Image.new("RGB", (128, 128), color=(245, 245, 242))
    draw = ImageDraw.Draw(img)
    draw.ellipse(bbox, fill=fill_rgb)
    return img


def test_morphology_synthetic_ellipse_aspect_ratio():
    """Synthetic 60x30 px ellipse on white background -> aspect_ratio 2.0 +- 0.1."""
    # Center (64, 64), width 60 (x: 34..94), height 30 (y: 49..79)
    img = _draw_synthetic_shape((34, 49, 94, 79))
    res = analyze(img)
    assert res["reliable"] is True
    assert abs(res["aspect_ratio"] - 2.0) <= 0.1
    assert shape_descriptor(res["aspect_ratio"]) == "lonjong"


def test_morphology_synthetic_circle_roundness_and_aspect():
    """Synthetic circle -> aspect_ratio 1.0 +- 0.05 and roundness >= 0.85."""
    # Center (64, 64), diameter 56 (36..92)
    img = _draw_synthetic_shape((36, 36, 92, 92))
    res = analyze(img)
    assert res["reliable"] is True
    assert abs(res["aspect_ratio"] - 1.0) <= 0.05
    assert res["roundness"] >= 0.85
    assert shape_descriptor(res["aspect_ratio"]) == "membulat"


def test_morphology_blank_image_unreliable():
    """Uniform plain image -> reliable=False."""
    img = Image.new("RGB", (128, 128), color=(240, 240, 240))
    res = analyze(img)
    assert res["reliable"] is False


def test_morphology_cropped_bean_touching_border_unreliable():
    """Bean cut off at image border (>25% boundary touching border) -> reliable=False."""
    img = Image.new("RGB", (128, 128), color=(245, 245, 242))
    draw = ImageDraw.Draw(img)
    # Rectangle/ellipse heavily touching left and top borders
    draw.rectangle((0, 0, 50, 50), fill=(100, 75, 45))
    res = analyze(img)
    assert res["reliable"] is False


def test_morphology_execution_time_under_20ms():
    """Execution time per 128x128 image must be <= 20 ms (FR-16.1)."""
    img = _draw_synthetic_shape((34, 44, 94, 84))
    # Warm-up
    _ = analyze(img)
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _ = analyze(img)
        times.append((time.perf_counter() - t0) * 1000.0)
    assert float(np.median(times)) <= 20.0


def test_hasil_morphology_card_rendered_and_unreliable_fallback(tmp_path):
    """Verify TC-40 & TC-41: morphology card on Hasil page for valid bean vs cropped/unreliable bean."""
    import io
    import re
    from app import create_app
    from app.predictor import reset_predictor
    from src.config import ROOT_DIR

    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
            "MODEL_BACKEND": "tflite",
        },
    )
    client = app.test_client()
    scan_html = client.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token"\s+content="([^"]+)"', scan_html).group(1)
    headers = {"X-CSRF-Token": csrf}

    # TC-40: Valid coffee bean image
    sample_bytes = (ROOT_DIR / "tests" / "fixtures" / "premium_1.png").read_bytes()
    res_ok = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(sample_bytes), "premium_1.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_ok.status_code == 200
    pred_id = res_ok.get_json()["id"]
    html_ok = client.get(f"/hasil/{pred_id}").get_data(as_text=True)
    assert "Analisis bentuk &amp; warna" in html_ok
    assert "Pendukung, bukan bagian dari keputusan CNN." in html_ok
    assert "Rasio panjang : lebar" in html_ok
    assert "Median rasio di data latih:" in html_ok

    # TC-41: Unreliable / uniform image -> fallback message
    blank_img = Image.new("RGB", (128, 128), color=(240, 240, 240))
    buf = io.BytesIO()
    blank_img.save(buf, format="PNG")
    buf.seek(0)
    res_unrel = client.post(
        "/api/predict",
        data={"image": (buf, "blank.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_unrel.status_code == 200
    unrel_id = res_unrel.get_json()["id"]
    html_unrel = client.get(f"/hasil/{unrel_id}").get_data(as_text=True)
    assert "Bentuk tidak dapat diukur dengan andal (biji terpotong atau latar tidak polos)." in html_unrel
