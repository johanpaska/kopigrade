"""Pengujian unit & integrasi detektor objek YOLO11s ONNX KopiGrade."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import re

from PIL import Image

from app import create_app
from app.predictor import reset_predictor
from app.yolo_detector import YoloOnnxDetector, render_detections_overlay
from src.config import CLASSES, DATA_DIR, MODEL_DIR

CSRF_RE = re.compile(r'name="csrf_token"\s+value="([^"]+)"')


def _find_multi_bean_test_image() -> Path:
    lbl_dir = DATA_DIR / "yolo_detect" / "labels" / "test"
    img_dir = DATA_DIR / "yolo_detect" / "images" / "test"
    if lbl_dir.is_dir():
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) >= 4:
                img_path = img_dir / f"{lbl_file.stem}.jpg"
                if img_path.is_file():
                    return img_path
    return Path("app/static/samples/premium_1.png")


def test_yolo_onnx_detector_single_and_multi_bean() -> None:
    onnx_path = MODEL_DIR / "coffee_yolo.onnx"
    assert onnx_path.is_file(), "model/coffee_yolo.onnx harus tersedia"

    detector = YoloOnnxDetector(onnx_path)

    # 1. Uji 1 biji (sampel test set)
    with Image.open("app/static/samples/longberry_1.png") as im:
        dets_single = detector.detect(im.convert("RGB"))
    assert len(dets_single) >= 1
    assert dets_single[0]["label_key"] in CLASSES
    assert 0.25 <= dets_single[0]["confidence"] <= 1.0
    assert len(dets_single[0]["bbox_norm"]) == 4

    # 2. Uji multi-biji (citra uji 640x640 dengan >= 4 biji)
    multi_path = _find_multi_bean_test_image()
    with Image.open(multi_path) as im:
        rgb = im.convert("RGB")
        dets_multi = detector.detect(rgb)
        overlay = render_detections_overlay(rgb, dets_multi)
    assert len(dets_multi) >= 2
    assert overlay.size == rgb.size
    assert overlay.mode == "RGB"


def test_yolo_web_routes_single_and_multi_bean(tmp_path: Path) -> None:
    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "yolo_test.db",
            "UPLOAD_DIR": tmp_path / "uploads",
            "MODEL_BACKEND": "yolo_onnx",
        },
    )
    client = app.test_client()

    # Ambil token CSRF dari halaman Scan
    res_scan = client.get("/")
    assert res_scan.status_code == 200
    m = CSRF_RE.search(res_scan.get_data(as_text=True))
    assert m is not None
    csrf = m.group(1)

    # 1. Upload foto multi-biji ke /api/predict
    multi_path = _find_multi_bean_test_image()
    res_api = client.post(
        "/api/predict",
        data={
            "csrf_token": csrf,
            "image": (BytesIO(multi_path.read_bytes()), "multi.jpg"),
        },
        content_type="multipart/form-data",
    )
    assert res_api.status_code == 200
    payload = res_api.get_json()
    assert payload is not None
    assert payload["detected_count"] >= 2
    assert isinstance(payload["detections"], list)
    pred_id = payload["id"]

    # 2. Cek halaman /hasil/<id> menampilkan ringkasan multi-biji & toggle Deteksi YOLO
    res_hasil = client.get(f"/hasil/{pred_id}")
    assert res_hasil.status_code == 200
    html = res_hasil.get_data(as_text=True)
    assert "Deteksi multi-biji (YOLO11s)" in html
    assert "SNI 01-2907-2008" in html
    assert f"/hasil/{pred_id}/deteksi.jpg" in html

    # 3. Cek endpoint overlay /hasil/<id>/deteksi.jpg mengembalikan JPEG valid
    res_img = client.get(f"/hasil/{pred_id}/deteksi.jpg")
    assert res_img.status_code == 200
    assert res_img.mimetype == "image/jpeg"
    with Image.open(BytesIO(res_img.data)) as out_im:
        assert out_im.format == "JPEG"
        assert out_im.size[0] >= 64

    # 4. Cek halaman laporan cetak /hasil/<id>/laporan memuat gambar deteksi YOLO
    res_lap = client.get(f"/hasil/{pred_id}/laporan")
    assert res_lap.status_code == 200
    assert f"/hasil/{pred_id}/deteksi.jpg" in res_lap.get_data(as_text=True)

    # 5. Cek /api/health melaporkan backend yolo11s-onnx
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health = res_health.get_json()
    assert health is not None
    assert "yolo11s-onnx" in health["backend"]

    reset_predictor()
