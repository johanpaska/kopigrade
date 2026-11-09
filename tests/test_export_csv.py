"""Unit & integration tests for CSV export in Riwayat and Mode Lot (T8.12 / F-14)."""
from __future__ import annotations

from app import create_app
from app.database import count_saved, create_batch, finalize_batch, insert_prediction, mark_batch_saved
from app.export import BATCH_CSV_COLUMNS, PREDICTION_CSV_COLUMNS, sanitize_csv_cell


def test_csv_injection_protection():
    """Values starting with = + - @ must be prefixed with a single quote (FR-14.6)."""
    assert sanitize_csv_cell("=SUM(A1:A10)") == "'=SUM(A1:A10)"
    assert sanitize_csv_cell("+cmd|' /C calc'!A0") == "'+cmd|' /C calc'!A0"
    assert sanitize_csv_cell("-100") == "'-100"
    assert sanitize_csv_cell("@RISK") == "'@RISK"
    assert sanitize_csv_cell("Premium") == "Premium"
    assert sanitize_csv_cell(None) == ""


def test_riwayat_and_lot_csv_export_format_and_filters(tmp_path):
    """Verify BOM, ';' delimiter, comma decimal, CRLF, row counts, class filter, and lot CSV (FR-14.1–FR-14.5)."""
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
        },
    )
    client = app.test_client()

    batch_id = "b" * 32
    with app.app_context():
        # Insert 2 saved single predictions (1 premium, 1 defect with dangerous model_version)
        insert_prediction(
            {
                "id": "1" * 32,
                "image_file": "0" * 32 + ".jpg",
                "thumb_file": "1" * 32 + ".jpg",
                "label_key": "premium",
                "confidence": 0.924,
                "probabilities": [
                    {"index": 0, "key": "premium", "name": "Premium", "mutu": 1, "prob": 0.924},
                    {"index": 1, "key": "longberry", "name": "Longberry", "mutu": 2, "prob": 0.036},
                    {"index": 2, "key": "peaberry", "name": "Peaberry", "mutu": 3, "prob": 0.025},
                    {"index": 3, "key": "defect", "name": "Defect", "mutu": 4, "prob": 0.015},
                ],
                "low_confidence": False,
                "inference_ms": 12,
                "model_version": "1.0.0-s2",
                "saved": True,
                "source": "sample",
                "true_label": "premium",
            }
        )
        insert_prediction(
            {
                "id": "2" * 32,
                "image_file": "0" * 32 + ".jpg",
                "thumb_file": "1" * 32 + ".jpg",
                "label_key": "defect",
                "confidence": 0.551,
                "probabilities": [
                    {"index": 3, "key": "defect", "name": "Defect", "mutu": 4, "prob": 0.551},
                    {"index": 0, "key": "premium", "name": "Premium", "mutu": 1, "prob": 0.449},
                ],
                "low_confidence": True,
                "inference_ms": 9,
                "model_version": "=CMD()",
                "saved": True,
                "source": "upload",
            }
        )

        # Insert 1 saved finalized lot with 2 items
        create_batch(batch_id)
        for i in range(2):
            insert_prediction(
                {
                    "id": f"{(50 + i):032x}",
                    "image_file": "0" * 32 + ".jpg",
                    "thumb_file": "1" * 32 + ".jpg",
                    "label_key": "peaberry",
                    "confidence": 0.885,
                    "probabilities": [{"index": 2, "key": "peaberry", "name": "Peaberry", "mutu": 3, "prob": 0.885}],
                    "low_confidence": False,
                    "inference_ms": 8,
                    "model_version": "1.0.0-s2",
                    "saved": True,
                    "batch_id": batch_id,
                }
            )
        finalize_batch(
            batch_id,
            {
                "n_ok": 2,
                "n_failed": 0,
                "counts": {"premium": 0, "longberry": 0, "peaberry": 2, "defect": 0},
                "pct": {"premium": 0.0, "longberry": 0.0, "peaberry": 100.0, "defect": 0.0},
                "mean_confidence": 0.885,
                "n_low_conf": 0,
                "dominant_key": "peaberry",
                "defect_pct": 0.0,
                "status": "good",
                "low_conf_warning": False,
                "failed": [],
            },
        )
        mark_batch_saved(batch_id)
        expected_all = count_saved(None)
        expected_premium = count_saved("premium")

    # 1. GET /riwayat/unduh.csv (all single predictions)
    res_all = client.get("/riwayat/unduh.csv")
    assert res_all.status_code == 200
    assert "attachment; filename=\"kopigrade-riwayat-" in res_all.headers["Content-Disposition"]
    raw_bytes = res_all.data
    assert raw_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM
    assert b"\r\n" in raw_bytes  # CRLF line endings

    text_all = raw_bytes.decode("utf-8-sig")
    lines_all = [line for line in text_all.split("\r\n") if line]
    assert lines_all[0] == ";".join(PREDICTION_CSV_COLUMNS)
    assert len(lines_all) - 1 == expected_all == 2
    assert ";92,4;" in text_all
    assert ";sampel;Premium;" in text_all
    assert ";'=CMD()" in text_all  # CSV injection prefixed

    # 2. GET /riwayat/unduh.csv?kelas=premium (filtered)
    res_prem = client.get("/riwayat/unduh.csv?kelas=premium")
    lines_prem = [line for line in res_prem.data.decode("utf-8-sig").split("\r\n") if line]
    assert len(lines_prem) - 1 == expected_premium == 1

    # 3. GET /riwayat/unduh.csv?kelas=lot (saved batches summary)
    res_lot_summary = client.get("/riwayat/unduh.csv?kelas=lot")
    lines_lot_sum = [line for line in res_lot_summary.data.decode("utf-8-sig").split("\r\n") if line]
    assert lines_lot_sum[0] == ";".join(BATCH_CSV_COLUMNS)
    assert len(lines_lot_sum) - 1 == 1
    assert ";88,5;Lot baik;" in lines_lot_sum[1]

    # 4. GET /lot/<batch_id>/unduh.csv (per-bean rows in lot)
    res_lot_items = client.get(f"/lot/{batch_id}/unduh.csv")
    assert res_lot_items.status_code == 200
    assert f"kopigrade-lot-{batch_id[:8]}-" in res_lot_items.headers["Content-Disposition"]
    lines_lot_items = [line for line in res_lot_items.data.decode("utf-8-sig").split("\r\n") if line]
    assert lines_lot_items[0] == ";".join(PREDICTION_CSV_COLUMNS)
    assert len(lines_lot_items) - 1 == 2

    # 5. Verify TC-34 & TC-35 (T8.13): Printable report pages /hasil/<id>/laporan and /lot/<id>/laporan
    pred_id = "1" * 32
    rep_hasil = client.get(f"/hasil/{pred_id}/laporan")
    assert rep_hasil.status_code == 200
    rep_hasil_html = rep_hasil.get_data(as_text=True)
    assert "Laporan Pemeriksaan Mutu Biji Kopi" in rep_hasil_html
    assert "CNN kustom dilatih dari nol" in rep_hasil_html
    assert "Cetak / simpan PDF" in rep_hasil_html
    assert "print.css" in rep_hasil_html

    rep_lot = client.get(f"/lot/{batch_id}/laporan")
    assert rep_lot.status_code == 200
    rep_lot_html = rep_lot.get_data(as_text=True)
    assert "Laporan Pemeriksaan Lot Biji Kopi" in rep_lot_html
    assert "SNI 01-2907-2008" in rep_lot_html
    assert "Rincian per biji (2 biji)" in rep_lot_html
    assert "print.css" in rep_lot_html

    assert client.get("/hasil/invalid/laporan").status_code == 404
    assert client.get("/lot/invalid/laporan").status_code == 404
