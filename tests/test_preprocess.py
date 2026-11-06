"""Unit test untuk modul preprocessing citra (src/preprocess.py)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from src.config import IMG_SIZE
from src.preprocess import load_image, preprocess, to_array, to_model_image


def test_preprocess_rgb_image_bytes() -> None:
    img = Image.new("RGB", (256, 256), color=(120, 180, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    raw = buf.getvalue()

    batch = preprocess(raw)
    assert batch.shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= float(batch.min()) <= float(batch.max()) <= 1.0


def test_rgba_composited_on_white() -> None:
    # Transparan penuh (alpha=0) harus menjadi putih (255, 255, 255) -> 1.0
    rgba = Image.new("RGBA", (200, 200), color=(0, 0, 0, 0))
    rgb = to_model_image(rgba, size=IMG_SIZE)
    assert rgb.mode == "RGB"
    assert rgb.size == (IMG_SIZE, IMG_SIZE)
    arr = to_array(rgb)
    assert np.allclose(arr, 1.0, atol=1e-5)


def test_grayscale_and_palette_conversion() -> None:
    gray = Image.new("L", (300, 150), color=128)
    rgb_from_gray = to_model_image(gray, size=IMG_SIZE)
    assert rgb_from_gray.mode == "RGB"
    assert rgb_from_gray.size == (IMG_SIZE, IMG_SIZE)

    pal = Image.new("P", (160, 160))
    rgb_from_pal = to_model_image(pal, size=IMG_SIZE)
    assert rgb_from_pal.mode == "RGB"
    assert rgb_from_pal.size == (IMG_SIZE, IMG_SIZE)


def test_exif_orientation_transposed() -> None:
    # Buat citra 200x100 dengan EXIF Orientation = 6 (rotasi 90 CW -> harus menjadi 100x200)
    img = Image.new("RGB", (200, 100), color=(200, 100, 50))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())

    loaded = load_image(buf.getvalue())
    assert loaded.size == (100, 200)


def test_preprocess_deterministic(tmp_path) -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    img_path = tmp_path / "sample.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    out1 = preprocess(img_path)
    out2 = preprocess(img_path.read_bytes())
    with img_path.open("rb") as f:
        out3 = preprocess(f)

    assert np.array_equal(out1, out2)
    assert np.array_equal(out1, out3)
