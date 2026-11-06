"""Satu-satunya sumber kebenaran (single source of truth) untuk preprocessing citra KopiGrade.

Wajib digunakan baik saat persiapan data training (src/prepare_data.py)
maupun saat inferensi aplikasi web (app/predictor.py).
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image, ImageOps

from src.config import IMG_SIZE

ImageSource = Union[str, Path, bytes, bytearray, BinaryIO, Image.Image]


def load_image(src: ImageSource) -> Image.Image:
    """Memuat citra dari path, bytes, file-like object, atau PIL.Image dan menerapkan EXIF transpose."""
    if isinstance(src, Image.Image):
        img = src.copy()
    elif isinstance(src, (str, Path)):
        with Image.open(src) as opened:
            img = opened.copy()
    elif isinstance(src, (bytes, bytearray)):
        with Image.open(io.BytesIO(src)) as opened:
            img = opened.copy()
    elif hasattr(src, "read"):
        raw = src.read()
        if hasattr(src, "seek"):
            src.seek(0)
        with Image.open(io.BytesIO(raw)) as opened:
            img = opened.copy()
    else:
        raise TypeError(f"Tipe sumber citra tidak didukung: {type(src)!r}")

    img = ImageOps.exif_transpose(img)
    return img


def to_model_image(img: Image.Image, size: int = IMG_SIZE) -> Image.Image:
    """Mengonversi mode warna citra ke RGB (RGBA di-composite di atas putih) dan resize BILINEAR."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.Resampling.BILINEAR)
    return img


def to_array(img: Image.Image) -> np.ndarray:
    """Mengubah PIL.Image RGB berukuran (IMG_SIZE, IMG_SIZE) menjadi array float32 [0, 1]."""
    if img.mode != "RGB" or img.size != (IMG_SIZE, IMG_SIZE):
        img = to_model_image(img, size=IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def preprocess(src: ImageSource) -> np.ndarray:
    """Memuat, menormalisasi ukuran & warna, dan menghasilkan batch float32 (1, IMG_SIZE, IMG_SIZE, 3)."""
    img = load_image(src)
    img_rgb = to_model_image(img, size=IMG_SIZE)
    arr = to_array(img_rgb)
    return np.expand_dims(arr, axis=0)
