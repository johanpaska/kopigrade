"""Unit & integration tests for Coba Sampel Cepat (T8.6 / F-15)."""
from __future__ import annotations

import csv
import hashlib
import json
import re

from app import create_app
from app.database import insert_prediction
from app.predictor import reset_predictor
from src.config import CLASSES, ROOT_DIR, SPLIT_CSV


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf-token"\s+content="([^"]+)"', html)
    assert match is not None
    return match.group(1)


def test_samples_manifest_and_sha1_against_test_split():
    """All 8 samples in samples.json must exist and match SHA-1 of split='test' in split.csv."""
    manifest_path = ROOT_DIR / "app" / "static" / "samples" / "samples.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) == 8

    test_sha1_by_label: dict[str, set[str]] = {c: set() for c in CLASSES}
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test":
                test_sha1_by_label[row["label"]].add(row["sha1"])

    counts_per_class = {c: 0 for c in CLASSES}
    for item in manifest:
        key = item["key"]
        assert key in CLASSES
        assert item["split"] == "test"
        counts_per_class[key] += 1
        img_path = ROOT_DIR / "app" / "static" / "samples" / item["file"]
        assert img_path.is_file()
        actual_sha1 = hashlib.sha1(img_path.read_bytes()).hexdigest()
        assert actual_sha1 == item["sha1"]
        assert actual_sha1 in test_sha1_by_label[key]

    assert all(cnt == 2 for cnt in counts_per_class.values())


def test_sample_routes_and_ground_truth_banners(tmp_path):
    """Verify POST /sampel/<id>, POST /api/sample/<id>, bad_sample 404, CSRF, and match/mismatch banners."""
    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()
    csrf = _extract_csrf(client.get("/").get_data(as_text=True))

    # 1. Missing CSRF on POST /api/sample/<id> -> 400
    res_no_csrf = client.post("/api/sample/premium-1")
    assert res_no_csrf.status_code == 400
    assert res_no_csrf.get_json()["error"]["code"] == "csrf_invalid"

    # 2. Invalid sample_id -> 404 bad_sample on API and 404 on HTML route
    res_bad_api = client.post("/api/sample/tidak-ada", headers={"X-CSRF-Token": csrf})
    assert res_bad_api.status_code == 404
    assert res_bad_api.get_json()["error"]["code"] == "bad_sample"

    res_bad_form = client.post("/sampel/../../etc/passwd", data={"csrf_token": csrf})
    assert res_bad_form.status_code == 404

    # 3. Valid POST /sampel/premium-1 -> redirects to /hasil/<id> with ground-truth banner
    res_form = client.post("/sampel/premium-1", data={"csrf_token": csrf}, follow_redirects=True)
    assert res_form.status_code == 200
    html = res_form.get_data(as_text=True)
    assert "Sampel test set · kelas asli <strong>Premium</strong>" in html
    assert ("prediksi sesuai ✓" in html) or ("prediksi tidak sesuai ✗" in html)

    # 4. Valid POST /api/sample/peaberry-2 -> 200 JSON
    res_api = client.post("/api/sample/peaberry-2", headers={"X-CSRF-Token": csrf})
    assert res_api.status_code == 200
    data = res_api.get_json()
    assert data["result_url"].startswith("/hasil/")

    # 5. Explicitly verify mismatch banner when true_label != label_key
    mismatch_id = "c" * 32
    with app.app_context():
        insert_prediction(
            {
                "id": mismatch_id,
                "image_file": "0" * 32 + ".jpg",
                "thumb_file": "1" * 32 + ".jpg",
                "label_key": "defect",
                "confidence": 0.65,
                "probabilities": [
                    {"index": 3, "key": "defect", "name": "Defect", "mutu": 4, "prob": 0.65},
                    {"index": 2, "key": "peaberry", "name": "Peaberry", "mutu": 3, "prob": 0.25},
                    {"index": 0, "key": "premium", "name": "Premium", "mutu": 1, "prob": 0.05},
                    {"index": 1, "key": "longberry", "name": "Longberry", "mutu": 2, "prob": 0.05},
                ],
                "low_confidence": False,
                "inference_ms": 10,
                "model_version": "1.0.0-s2",
                "saved": False,
                "source": "sample",
                "true_label": "peaberry",
            }
        )
    mismatch_html = client.get(f"/hasil/{mismatch_id}").get_data(as_text=True)
    assert "Sampel test set · kelas asli <strong>Peaberry</strong> · prediksi tidak sesuai ✗" in mismatch_html
    assert "info-banner--bad" in mismatch_html

    # 6. Verify TC-36 & TC-37: Tips sheet has 4 sample chips and Panduan has 8 sample buttons + credit
    scan_html = client.get("/").get_data(as_text=True)
    assert "Belum punya biji kopi?" in scan_html
    assert "/sampel/premium-1" in scan_html
    assert "/sampel/defect-1" in scan_html

    panduan_html = client.get("/panduan").get_data(as_text=True)
    assert "5. Coba dengan sampel" in panduan_html
    assert "Sampel dari USK-Coffee Dataset (Febriana dkk., 2022), split uji, tidak dipakai saat pelatihan." in panduan_html
    for cls_key in CLASSES:
        assert f"/sampel/{cls_key}-1" in panduan_html
        assert f"/sampel/{cls_key}-2" in panduan_html

    # 7. Verify TC-38 & TC-39 (T8.8): Interactive Panduan tables & toggles
    assert "4. Perbandingan eksperimen" in panduan_html
    assert "4.288.196" in panduan_html
    assert "84,92%" in panduan_html
    assert "0,4336" in panduan_html
    assert "617.700" in panduan_html
    assert "95,08%" in panduan_html
    assert "0,1345" in panduan_html
    assert "86,75%" in panduan_html
    assert "0,3756" in panduan_html
    assert "Longberry" in panduan_html and "300" in panduan_html  # Metrik per kelas dari model_card.json

    # Query-string toggles without JS
    panduan_persen = client.get("/panduan?cm=persen&kurva=s2").get_data(as_text=True)
    assert 'src="/static/reports/confusion_matrix_normalized.png"' in panduan_persen
    assert 'src="/static/reports/curves_S2.png"' in panduan_persen
