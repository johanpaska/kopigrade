"""Unit & integration test untuk routes HTML, validasi upload, utils, dan CSRF (T3.1, T3.4, T3.5, T3.7, T5.1)."""

from __future__ import annotations

import io
import re

from PIL import Image
import pytest
from werkzeug.datastructures import FileStorage

from app import create_app
from app.storage import ERROR_MESSAGES, UploadError, save_upload, validate_upload
from app.utils import format_datetime_wib, format_number_id, format_percent
from src.config import ROOT_DIR


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
    assert match is not None, "CSRF token meta tag tidak ditemukan"
    return match.group(1)


def test_app_starts(tmp_path) -> None:
    """Verifikasi T3.1: aplikasi start dan GET / mengembalikan 200."""
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Periksa mutu biji kopi" in html
    assert "KopiGrade" in html


def test_utils_formatters_indonesian() -> None:
    """Verifikasi T3.4: format persen koma desimal & tanggal WIB."""
    assert format_percent(0.924) == "92,4%"
    assert format_percent(0.95833, decimals=2) == "95,83%"
    assert format_number_id(0.9581, decimals=4) == "0,9581"
    # 2026-11-05 02:14 UTC == 2026-11-05 09:14 WIB (UTC+7)
    assert format_datetime_wib("2026-11-05T02:14:00+00:00") == "5 Nov 2026, 09.14"
    assert format_datetime_wib("2026-11-05T02:14:00Z") == "5 Nov 2026, 09.14"
    assert format_datetime_wib("") == "-"


def test_validate_upload_all_error_codes_and_save(tmp_path) -> None:
    """Verifikasi T3.4: semua pesan error validasi upload dan penyimpanan."""
    # 1. no_file
    with pytest.raises(UploadError) as exc_no:
        validate_upload(None)
    assert exc_no.value.code == "no_file"
    assert exc_no.value.message == ERROR_MESSAGES["no_file"]

    # 2. bad_type (ekstensi salah)
    pdf_fs = FileStorage(stream=io.BytesIO(b"%PDF-1.4"), filename="dokumen.pdf")
    with pytest.raises(UploadError) as exc_type:
        validate_upload(pdf_fs)
    assert exc_type.value.code == "bad_type"
    assert exc_type.value.message == ERROR_MESSAGES["bad_type"]

    # 3. corrupt (isi bukan gambar valid meski ekstensi .jpg)
    corrupt_fs = FileStorage(stream=io.BytesIO(b"bukan-jpeg-valid"), filename="rusak.jpg")
    with pytest.raises(UploadError) as exc_corrupt:
        validate_upload(corrupt_fs)
    assert exc_corrupt.value.code == "corrupt"
    assert exc_corrupt.value.message == ERROR_MESSAGES["corrupt"]

    # 4. too_small (< 32x32)
    tiny = Image.new("RGB", (16, 16), color=(100, 100, 100))
    buf_tiny = io.BytesIO()
    tiny.save(buf_tiny, format="PNG")
    buf_tiny.seek(0)
    tiny_fs = FileStorage(stream=buf_tiny, filename="tiny.png")
    with pytest.raises(UploadError) as exc_small:
        validate_upload(tiny_fs)
    assert exc_small.value.code == "too_small"
    assert exc_small.value.message == ERROR_MESSAGES["too_small"]

    # 5. too_large (> 5 MB)
    huge_fs = FileStorage(stream=io.BytesIO(b"x" * (5 * 1024 * 1024 + 10)), filename="huge.jpg")
    with pytest.raises(UploadError) as exc_large:
        validate_upload(huge_fs)
    assert exc_large.value.code == "too_large"
    assert exc_large.value.message == ERROR_MESSAGES["too_large"]

    # 6. Valid image + save_upload
    big_img = Image.new("RGB", (1400, 900), color=(80, 120, 90))
    buf_valid = io.BytesIO()
    big_img.save(buf_valid, format="PNG")
    buf_valid.seek(0)
    valid_fs = FileStorage(stream=buf_valid, filename="../../unsafe_name.png")
    raw = validate_upload(valid_fs)
    img_file, thumb_file = save_upload(raw, tmp_path)

    assert "unsafe_name" not in img_file
    assert re.match(r"^[0-9a-f]{32}\.jpg$", img_file)
    assert re.match(r"^[0-9a-f]{32}\.jpg$", thumb_file)
    with Image.open(tmp_path / img_file) as saved_disp:
        assert max(saved_disp.size) <= 1024
    with Image.open(tmp_path / thumb_file) as saved_thumb:
        assert saved_thumb.size == (112, 112)


def test_full_html_workflow_predict_save_filter_delete_and_security(tmp_path) -> None:
    """Verifikasi T3.5 & T3.7: alur halaman lengkap, CSRF, media route, path traversal, 404."""
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()

    # Ambil halaman Scan & token CSRF
    scan_res = client.get("/")
    csrf = _extract_csrf(scan_res.get_data(as_text=True))

    # Tanpa CSRF harus ditolak (redirect ke / dengan flash error)
    sample_bytes = (ROOT_DIR / "tests" / "fixtures" / "premium_1.png").read_bytes()
    no_csrf_res = client.post(
        "/predict",
        data={"image": (io.BytesIO(sample_bytes), "premium_1.png")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "Sesi keamanan kedaluwarsa" in no_csrf_res.get_data(as_text=True)

    # POST /predict dengan CSRF valid -> redirect ke /hasil/<id>
    pred_res = client.post(
        "/predict",
        data={
            "csrf_token": csrf,
            "image": (io.BytesIO(sample_bytes), "premium_1.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert pred_res.status_code == 302
    hasil_path = pred_res.headers["Location"]
    assert "/hasil/" in hasil_path
    pred_id = hasil_path.rsplit("/", 1)[-1]

    # Buka halaman Hasil
    hasil_page = client.get(hasil_path)
    assert hasil_page.status_code == 200
    hasil_html = hasil_page.get_data(as_text=True)
    assert "Hasil klasifikasi" in hasil_html
    assert "Simpan ke riwayat" in hasil_html

    # Ambil gambar & thumbnail lewat /media/
    img_match = re.search(r'(/media/image/[0-9a-f]{32}\.jpg)', hasil_html)
    assert img_match is not None
    media_res = client.get(img_match.group(1))
    assert media_res.status_code == 200
    assert media_res.mimetype == "image/jpeg"

    # Path traversal pada /media harus 404
    assert client.get("/media/image/../../app/config.py").status_code == 404
    assert client.get("/media/image/not_a_hex_name.jpg").status_code == 404
    assert client.get("/media/unknown/00000000000000000000000000000000.jpg").status_code == 404

    # Simpan ke riwayat
    save_res = client.post(
        f"/hasil/{pred_id}/simpan",
        data={"csrf_token": csrf},
        follow_redirects=True,
    )
    assert save_res.status_code == 200
    save_html = save_res.get_data(as_text=True)
    assert "Tersimpan ✓" in save_html
    assert "Hapus dari riwayat" in save_html

    # Cek halaman Riwayat & filter
    riwayat_res = client.get("/riwayat")
    assert riwayat_res.status_code == 200
    assert pred_id in riwayat_res.get_data(as_text=True)

    riwayat_invalid_filter = client.get("/riwayat?kelas=tidakvalid")
    assert riwayat_invalid_filter.status_code == 200

    # Cek halaman Panduan
    panduan_res = client.get("/panduan")
    assert panduan_res.status_code == 200
    panduan_html = panduan_res.get_data(as_text=True)
    assert "Panduan" in panduan_html
    assert "Akurasi Test Set" in panduan_html

    # Hapus dari riwayat
    del_res = client.post(
        f"/hasil/{pred_id}/hapus",
        data={"csrf_token": csrf},
        follow_redirects=True,
    )
    assert del_res.status_code == 200
    assert "Belum ada riwayat" in del_res.get_data(as_text=True)

    # Setelah dihapus, /hasil/<id> harus 404
    assert client.get(f"/hasil/{pred_id}").status_code == 404
    assert client.get("/hasil/id-acak-tidak-valid").status_code == 404
    assert client.get("/halaman-tidak-ada").status_code == 404
