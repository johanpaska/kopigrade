"""Unit & integration test untuk REST API JSON (/api/predict & /api/health) (T3.6, T3.7, T5.1)."""

from __future__ import annotations

import io
import re

from app import create_app
from src.config import CLASSES, ROOT_DIR


def _get_csrf(client) -> str:
    res = client.get("/")
    match = re.search(r'name="csrf-token"\s+content="([^"]+)"', res.get_data(as_text=True))
    assert match is not None
    return match.group(1)


def test_api_health(tmp_path) -> None:
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert "model_version" in data
    assert "backend" in data


def test_api_predict_success_and_errors(tmp_path) -> None:
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()
    csrf = _get_csrf(client)
    headers = {"X-CSRF-Token": csrf}

    # 1. Valid image -> 200 JSON
    img_bytes = (ROOT_DIR / "tests" / "fixtures" / "peaberry_1.png").read_bytes()
    res_ok = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(img_bytes), "peaberry_1.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_ok.status_code == 200
    payload = res_ok.get_json()
    assert len(payload["id"]) == 32
    assert payload["result_url"] == f"/hasil/{payload['id']}"
    assert payload["label"]["key"] in CLASSES
    assert "," in payload["confidence_text"]
    assert len(payload["probabilities"]) == 4
    assert isinstance(payload["low_confidence"], bool)
    assert payload["inference_ms"] >= 1

    # 2. Tanpa CSRF -> 400 JSON
    res_no_csrf = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(img_bytes), "peaberry_1.png")},
        content_type="multipart/form-data",
    )
    assert res_no_csrf.status_code == 400
    assert res_no_csrf.get_json()["error"]["code"] == "csrf_invalid"

    # 3. File .pdf -> 400 bad_type JSON
    pdf_bytes = (ROOT_DIR / "tests" / "fixtures" / "sample.pdf").read_bytes()
    res_pdf = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(pdf_bytes), "sample.pdf")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_pdf.status_code == 400
    assert res_pdf.get_json()["error"]["code"] == "bad_type"

    # 4. File korup -> 400 corrupt JSON
    corrupt_bytes = (ROOT_DIR / "tests" / "fixtures" / "corrupt.jpg").read_bytes()
    res_corrupt = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(corrupt_bytes), "corrupt.jpg")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_corrupt.status_code == 400
    assert res_corrupt.get_json()["error"]["code"] == "corrupt"

    # 5. File > 5 MB (6 MB dibuat saat runtime) -> 413 too_large JSON
    six_mb = b"\xff\xd8\xff\xe0" + (b"A" * (6 * 1024 * 1024))
    res_413 = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(six_mb), "six_mb.jpg")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_413.status_code == 413
    data_413 = res_413.get_json()
    assert data_413 is not None
    assert data_413["error"]["code"] == "too_large"
    assert "5 MB" in data_413["error"]["message"]

    # 6. Endpoint /api/ tidak dikenal -> 404 JSON
    res_404 = client.get("/api/tidak-ada")
    assert res_404.status_code == 404
    assert res_404.get_json()["error"]["code"] == "not_found"
