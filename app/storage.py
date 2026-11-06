"""Validasi dan penyimpanan file gambar unggahan pengguna (T3.4)."""

from __future__ import annotations

import io
from pathlib import Path
import uuid

from PIL import Image, ImageOps
from werkzeug.datastructures import FileStorage

ERROR_MESSAGES: dict[str, str] = {
    "no_file": "Pilih atau ambil foto terlebih dahulu.",
    "bad_type": "Format tidak didukung. Gunakan JPG, PNG, atau WEBP.",
    "corrupt": "File gambar rusak atau tidak dapat dibaca.",
    "too_small": "Resolusi gambar terlalu kecil.",
    "too_large": "Ukuran file maksimal 5 MB.",
}

ALLOWED_PIL_FORMATS: set[str] = {"JPEG", "PNG", "WEBP"}
MIN_DIMENSION: int = 32
MAX_DISPLAY_SIDE: int = 1024
THUMB_SIZE: int = 112


class UploadError(ValueError):
    """Exception khusus ketika validasi unggahan citra gagal."""

    def __init__(self, code: str, message: str | None = None) -> None:
        self.code = code
        self.message = message or ERROR_MESSAGES.get(code, "Unggahan tidak valid.")
        super().__init__(self.message)


def validate_upload(
    file_storage: FileStorage | None,
    allowed_extensions: set[str] | None = None,
    max_bytes: int = 5 * 1024 * 1024,
) -> bytes:
    """Memvalidasi keberadaan, ekstensi, ukuran, integritas MIME/Pillow, dan resolusi minimal citra."""
    if file_storage is None or not file_storage.filename:
        raise UploadError("no_file")

    allowed = allowed_extensions or {"jpg", "jpeg", "png", "webp"}
    filename = file_storage.filename.strip()
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in allowed:
        raise UploadError("bad_type")

    raw = file_storage.read()
    if hasattr(file_storage, "seek"):
        file_storage.seek(0)

    if not raw:
        raise UploadError("no_file")

    if len(raw) > max_bytes:
        raise UploadError("too_large")

    try:
        with Image.open(io.BytesIO(raw)) as img_check:
            img_check.verify()
        with Image.open(io.BytesIO(raw)) as img:
            fmt = (img.format or "").upper()
            w, h = img.size
            img.load()
    except Exception as exc:
        raise UploadError("corrupt") from exc

    if fmt not in ALLOWED_PIL_FORMATS:
        raise UploadError("bad_type")

    if w < MIN_DIMENSION or h < MIN_DIMENSION:
        raise UploadError("too_small")

    return raw


def _to_clean_rgb(img: Image.Image) -> Image.Image:
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def save_upload(raw_bytes: bytes, upload_dir: Path) -> tuple[str, str]:
    """Menyimpan gambar utama (maks 1024px) dan thumbnail persegi (112x112) dengan nama uuid4 hex."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        rgb = _to_clean_rgb(opened)

    # Gambar display (sisi terpanjang maks 1024 px)
    disp = rgb.copy()
    if max(disp.size) > MAX_DISPLAY_SIDE:
        disp.thumbnail((MAX_DISPLAY_SIDE, MAX_DISPLAY_SIDE), Image.Resampling.LANCZOS)

    image_file = f"{uuid.uuid4().hex}.jpg"
    disp.save(upload_dir / image_file, format="JPEG", quality=85, optimize=True)

    # Thumbnail center-crop 112x112
    thumb = ImageOps.fit(rgb, (THUMB_SIZE, THUMB_SIZE), method=Image.Resampling.BILINEAR, centering=(0.5, 0.5))
    thumb_file = f"{uuid.uuid4().hex}.jpg"
    thumb.save(upload_dir / thumb_file, format="JPEG", quality=85, optimize=True)

    return image_file, thumb_file
