"""Unit & integration tests for Mode Lot / Batch Grading (T8.9 / F-13)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import io
from pathlib import Path
import re

from app import create_app
from app.database import create_batch, insert_prediction, purge_unsaved
from app.predictor import reset_predictor
from src.config import ROOT_DIR


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
    assert match is not None
    return match.group(1)


def test_lot_api_workflow_mixed_files_and_save_delete(tmp_path):
    """Verify TC-24, TC-25, TC-29, TC-30, TC-31: create -> predict x5 (+1 pdf) -> selesai -> save -> Riwayat -> delete."""
    reset_predictor()
    upload_dir = tmp_path / "uploads"
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": upload_dir,
        },
    )
    client = app.test_client()
    csrf = _extract_csrf(client.get("/lot").get_data(as_text=True))
    headers = {"X-CSRF-Token": csrf}

    # 1. Create batch session
    res_lot = client.post("/api/lot", headers=headers)
    assert res_lot.status_code == 200
    batch_id = res_lot.get_json()["id"]
    assert len(batch_id) == 32

    # 2. Upload 3 valid bean images sequentially with batch_id
    fixtures = ["premium_1.png", "peaberry_1.png", "defect_1.png"]
    pred_ids = []
    for fname in fixtures:
        img_bytes = (ROOT_DIR / "tests" / "fixtures" / fname).read_bytes()
        res_p = client.post(
            "/api/predict",
            data={
                "batch_id": batch_id,
                "image": (io.BytesIO(img_bytes), fname),
            },
            headers=headers,
            content_type="multipart/form-data",
        )
        assert res_p.status_code == 200
        pred_ids.append(res_p.get_json()["id"])

    # 3. Before finalize, GET /lot/<batch_id> must return 404
    assert client.get(f"/lot/{batch_id}").status_code == 404

    # 4. Finalize with 1 failed file (.pdf)
    res_fin = client.post(
        f"/api/lot/{batch_id}/selesai",
        json={"failed": [{"name": "../../dokumen_rahasia.pdf", "code": "bad_type"}]},
        headers=headers,
    )
    assert res_fin.status_code == 200
    fin_data = res_fin.get_json()
    assert fin_data["result_url"] == f"/lot/{batch_id}"
    assert fin_data["summary"]["n_ok"] == 3
    assert fin_data["summary"]["n_failed"] == 1
    assert fin_data["summary"]["failed"][0]["name"] == "dokumen_rahasia.pdf"

    #Sum of class percentages is 100.0 +- 0.1
    total_pct = sum(fin_data["summary"]["pct"].values())
    assert abs(total_pct - 100.0) <= 0.1

    # 5. Open /lot/<batch_id>
    lot_html = client.get(f"/lot/{batch_id}").get_data(as_text=True)
    assert "3 biji" in lot_html
    assert "dokumen_rahasia.pdf: Format tidak didukung." in lot_html
    assert "SNI 01-2907-2008" in lot_html

    # 6. TC-31: Open single item from lot -> back link returns to /lot/<batch_id> & save button hidden
    item_html = client.get(f"/hasil/{pred_ids[0]}?from=lot&lot={batch_id}").get_data(as_text=True)
    assert f'href="/lot/{batch_id}"' in item_html
    assert "Bagian dari lot · 3 biji" in item_html
    assert "Simpan ke riwayat" not in item_html

    # 7. Save lot -> check Riwayat filter Semua (must NOT contain lot items) vs filter Lot (contains lot)
    res_save = client.post(f"/lot/{batch_id}/simpan", data={"csrf_token": csrf}, follow_redirects=True)
    assert res_save.status_code == 200
    assert "Tersimpan ✓" in res_save.get_data(as_text=True)

    riwayat_all = client.get("/riwayat").get_data(as_text=True)
    assert "Belum ada riwayat" in riwayat_all

    riwayat_lot = client.get("/riwayat?kelas=lot").get_data(as_text=True)
    assert "Lot · 3 biji" in riwayat_lot

    # 8. Delete lot -> removes batch and all image files from disk
    assert len(list(upload_dir.glob("*.jpg"))) == 6  # 3 images + 3 thumbs
    res_del = client.post(f"/lot/{batch_id}/hapus", data={"csrf_token": csrf}, follow_redirects=True)
    assert res_del.status_code == 200
    assert "Belum ada lot tersimpan" in res_del.get_data(as_text=True)
    assert len(list(upload_dir.glob("*.jpg"))) == 0


def test_lot_validation_errors_boundaries_and_purge(tmp_path):
    """Verify bad_batch, lot_too_small, lot_full (21st item), 5.0%/15.0% status boundaries, no-JS fallback, and purge."""
    reset_predictor()
    upload_dir = tmp_path / "uploads"
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": upload_dir,
        },
    )
    client = app.test_client()
    csrf = _extract_csrf(client.get("/lot").get_data(as_text=True))
    headers = {"X-CSRF-Token": csrf}
    sample_bytes = (ROOT_DIR / "tests" / "fixtures" / "premium_1.png").read_bytes()

    # 1. bad_batch on /api/predict
    res_bad = client.post(
        "/api/predict",
        data={"batch_id": "invalid_batch", "image": (io.BytesIO(sample_bytes), "p.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400
    assert res_bad.get_json()["error"]["code"] == "bad_batch"

    # 2. lot_too_small (< 2 items)
    b_small = client.post("/api/lot", headers=headers).get_json()["id"]
    client.post(
        "/api/predict",
        data={"batch_id": b_small, "image": (io.BytesIO(sample_bytes), "p1.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    res_small = client.post(f"/api/lot/{b_small}/selesai", json={}, headers=headers)
    assert res_small.status_code == 400
    assert res_small.get_json()["error"]["code"] == "lot_too_small"

    # 3. Boundary test: exact 5.0% defect (1 defect in 20) -> 'good', 15.0% (3 defect in 20) -> 'warn', 20.0% (4 in 20) -> 'bad', + 21st item -> 'lot_full'
    b_full = client.post("/api/lot", headers=headers).get_json()["id"]
    with app.app_context():
        for i in range(20):
            lbl = "defect" if i == 0 else "premium"  # 1/20 = 5.0%
            insert_prediction(
                {
                    "id": f"{i:032x}",
                    "image_file": "0" * 32 + ".jpg",
                    "thumb_file": "1" * 32 + ".jpg",
                    "label_key": lbl,
                    "confidence": 0.90,
                    "probabilities": [{"index": 0, "key": lbl, "name": lbl.capitalize(), "mutu": 1, "prob": 0.90}],
                    "low_confidence": False,
                    "inference_ms": 5,
                    "model_version": "1.0.0-s2",
                    "saved": False,
                    "batch_id": b_full,
                }
            )

    # 21st item via /api/predict must be rejected with lot_full
    res_21 = client.post(
        "/api/predict",
        data={"batch_id": b_full, "image": (io.BytesIO(sample_bytes), "p21.png")},
        headers=headers,
        content_type="multipart/form-data",
    )
    assert res_21.status_code == 400
    assert res_21.get_json()["error"]["code"] == "lot_full"

    # Finalize 1/20 (5.0% defect) -> status == 'good'
    fin_good = client.post(f"/api/lot/{b_full}/selesai", json={}, headers=headers).get_json()
    assert fin_good["summary"]["defect_pct"] == 5.0
    assert fin_good["summary"]["status"] == "good"

    # Boundary 3/20 (15.0% defect) -> status == 'warn'
    b_warn = client.post("/api/lot", headers=headers).get_json()["id"]
    with app.app_context():
        for i in range(20):
            lbl = "defect" if i < 3 else "premium"
            insert_prediction(
                {
                    "id": f"{(100 + i):032x}",
                    "image_file": "0" * 32 + ".jpg",
                    "thumb_file": "1" * 32 + ".jpg",
                    "label_key": lbl,
                    "confidence": 0.90,
                    "probabilities": [{"index": 0, "key": lbl, "name": lbl.capitalize(), "mutu": 1, "prob": 0.90}],
                    "low_confidence": False,
                    "inference_ms": 5,
                    "model_version": "1.0.0-s2",
                    "saved": False,
                    "batch_id": b_warn,
                }
            )
    fin_warn = client.post(f"/api/lot/{b_warn}/selesai", json={}, headers=headers).get_json()
    assert fin_warn["summary"]["defect_pct"] == 15.0
    assert fin_warn["summary"]["status"] == "warn"

    # Boundary > 15.0% (4/20 = 20.0%) -> status == 'bad'
    b_bad = client.post("/api/lot", headers=headers).get_json()["id"]
    with app.app_context():
        for i in range(20):
            lbl = "defect" if i < 4 else "premium"
            insert_prediction(
                {
                    "id": f"{(200 + i):032x}",
                    "image_file": "0" * 32 + ".jpg",
                    "thumb_file": "1" * 32 + ".jpg",
                    "label_key": lbl,
                    "confidence": 0.50,
                    "probabilities": [{"index": 0, "key": lbl, "name": lbl.capitalize(), "mutu": 1, "prob": 0.50}],
                    "low_confidence": True,
                    "inference_ms": 5,
                    "model_version": "1.0.0-s2",
                    "saved": False,
                    "batch_id": b_bad,
                }
            )
    fin_bad = client.post(f"/api/lot/{b_bad}/selesai", json={}, headers=headers).get_json()
    assert fin_bad["summary"]["defect_pct"] == 20.0
    assert fin_bad["summary"]["status"] == "bad"
    assert fin_bad["summary"]["low_conf_warning"] is True

    # 4. No-JS fallback form POST /lot with 2 valid files
    res_nojs = client.post(
        "/lot",
        data={
            "csrf_token": csrf,
            "images": [
                (io.BytesIO(sample_bytes), "biji1.png"),
                (io.BytesIO(sample_bytes), "biji2.png"),
            ],
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert res_nojs.status_code == 200
    assert "2 biji" in res_nojs.get_data(as_text=True)

    # 5. Purge unsaved batches older than 24h
    old_iso = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
    old_bid = "e" * 32
    with app.app_context():
        create_batch(old_bid, created_at=old_iso)
        insert_prediction(
            {
                "id": "f" * 32,
                "created_at": old_iso,
                "image_file": "0" * 32 + ".jpg",
                "thumb_file": "1" * 32 + ".jpg",
                "label_key": "premium",
                "confidence": 0.90,
                "probabilities": [{"index": 0, "key": "premium", "name": "Premium", "mutu": 1, "prob": 0.90}],
                "low_confidence": False,
                "inference_ms": 5,
                "model_version": "1.0.0-s2",
                "saved": False,
                "batch_id": old_bid,
            }
        )
        removed = purge_unsaved(older_than_hours=24.0)
        assert removed >= 1
    assert client.get(f"/lot/{old_bid}").status_code == 404
