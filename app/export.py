"""Modul ekspor CSV untuk Excel Indonesia (UTF-8 BOM, pemisah ';', desimal koma, CRLF, anti CSV-injection) (T8.12 / F-14)."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import io
from typing import Any

from flask import Response

from app.utils import format_datetime_wib, format_number_id
from src.config import CLASSES, CLASS_DISPLAY, CLASS_METADATA

WIB_TZ = timezone(timedelta(hours=7))
DANGEROUS_CSV_PREFIXES = ("=", "+", "-", "@")
STATUS_LABELS = {
    "good": "Lot baik",
    "warn": "Perlu sortasi ringan",
    "bad": "Perlu sortasi ulang",
}

PREDICTION_CSV_COLUMNS = [
    "id",
    "waktu_wib",
    "kelas",
    "mutu",
    "keyakinan_persen",
    "prob_premium_persen",
    "prob_longberry_persen",
    "prob_peaberry_persen",
    "prob_defect_persen",
    "keyakinan_rendah",
    "sumber",
    "kelas_asli",
    "waktu_inferensi_ms",
    "versi_model",
]

BATCH_CSV_COLUMNS = [
    "id",
    "waktu_wib",
    "jumlah_biji",
    "premium",
    "longberry",
    "peaberry",
    "defect",
    "persen_defect",
    "rata_keyakinan_persen",
    "status",
    "versi_model",
]


def sanitize_csv_cell(val: Any) -> str:
    """Melindungi nilai sel teks dari CSV injection (FR-14.6): nilai berawalan '= + - @' diberi prefiks \"'\"."""
    if val is None:
        return ""
    text = str(val)
    if text and text[0] in DANGEROUS_CSV_PREFIXES:
        return "'" + text
    return text


def wib_filename_timestamp() -> str:
    """Mengembalikan stempel waktu WIB berformat YYYYMMDD-HHMM untuk nama file CSV."""
    now_wib = datetime.now(WIB_TZ)
    return now_wib.strftime("%Y%m%d-%H%M")


def _format_prediction_csv_row(rec: dict[str, Any]) -> list[str]:
    key = str(rec.get("label_key", "premium"))
    cls_name = CLASS_DISPLAY.get(key, key.capitalize())
    mutu = str(CLASS_METADATA.get(key, {}).get("mutu", 1))
    conf_str = format_number_id(float(rec.get("confidence", 0.0)) * 100.0, decimals=1)

    probs_by_key: dict[str, float] = {c: 0.0 for c in CLASSES}
    for p in rec.get("probabilities", []):
        pk = p.get("key")
        if pk in probs_by_key:
            probs_by_key[pk] = float(p.get("prob", 0.0))

    source_raw = str(rec.get("source") or "upload")
    sumber_id = "sampel" if source_raw == "sample" else "upload"
    true_lbl = rec.get("true_label")
    kelas_asli_str = CLASS_DISPLAY.get(str(true_lbl), str(true_lbl)) if true_lbl else "-"

    raw_cells = [
        rec.get("id", ""),
        format_datetime_wib(str(rec.get("created_at", ""))),
        cls_name,
        mutu,
        conf_str,
        format_number_id(probs_by_key["premium"] * 100.0, decimals=1),
        format_number_id(probs_by_key["longberry"] * 100.0, decimals=1),
        format_number_id(probs_by_key["peaberry"] * 100.0, decimals=1),
        format_number_id(probs_by_key["defect"] * 100.0, decimals=1),
        "Ya" if rec.get("low_confidence") else "Tidak",
        sumber_id,
        kelas_asli_str,
        str(int(rec.get("inference_ms", 0))),
        str(rec.get("model_version", "1.0.0-s2")),
    ]
    return [sanitize_csv_cell(c) for c in raw_cells]


def _format_batch_csv_row(batch: dict[str, Any], model_version: str = "1.0.0-s2") -> list[str]:
    summary = batch.get("summary") or {}
    counts = summary.get("counts") or {}
    status_code = str(summary.get("status", "good"))
    status_lbl = STATUS_LABELS.get(status_code, "Lot baik")

    raw_cells = [
        batch.get("id", ""),
        format_datetime_wib(str(batch.get("created_at", ""))),
        str(int(summary.get("n_ok", 0))),
        str(int(counts.get("premium", 0))),
        str(int(counts.get("longberry", 0))),
        str(int(counts.get("peaberry", 0))),
        str(int(counts.get("defect", 0))),
        format_number_id(float(summary.get("defect_pct", 0.0)), decimals=1),
        format_number_id(float(summary.get("mean_confidence", 0.0)) * 100.0, decimals=1),
        status_lbl,
        model_version,
    ]
    return [sanitize_csv_cell(c) for c in raw_cells]


def build_predictions_csv(records: list[dict[str, Any]]) -> str:
    """Membuat string CSV (termasuk UTF-8 BOM & CRLF) untuk daftar prediksi biji kopi."""
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf, delimiter=";", lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(PREDICTION_CSV_COLUMNS)
    for rec in records:
        writer.writerow(_format_prediction_csv_row(rec))
    return buf.getvalue()


def build_batches_csv(batches: list[dict[str, Any]], model_version: str = "1.0.0-s2") -> str:
    """Membuat string CSV (termasuk UTF-8 BOM & CRLF) untuk daftar lot tersimpan (FR-14.5)."""
    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf, delimiter=";", lineterminator="\r\n", quoting=csv.QUOTE_MINIMAL)
    writer.writerow(BATCH_CSV_COLUMNS)
    for b in batches:
        writer.writerow(_format_batch_csv_row(b, model_version=model_version))
    return buf.getvalue()


def make_csv_response(csv_text: str, filename: str) -> Response:
    """Membungkus teks CSV dalam Flask Response dengan header attachment yang sesuai."""
    resp = Response(csv_text.encode("utf-8"), mimetype="text/csv; charset=utf-8")
    resp.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return resp
