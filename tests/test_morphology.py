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
