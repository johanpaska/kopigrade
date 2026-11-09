"""Blueprint Mode Lot / Batch Grading untuk KopiGrade (T8.9 / F-13)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any
import uuid

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from app.database import (
    count_batch_items,
    create_batch,
    delete_batch,
    finalize_batch,
    get_batch,
    insert_prediction,
    list_batch_items,
    mark_batch_saved,
)
from app.export import build_predictions_csv, make_csv_response, wib_filename_timestamp
from app.predictor import get_predictor
from app.storage import ERROR_MESSAGES, UploadError, save_upload, validate_upload
from app.utils import format_datetime_wib, format_number_id, format_percent, verify_csrf
from src.config import CLASSES, CLASS_DISPLAY, CLASS_METADATA

lot_bp = Blueprint("lot", __name__)

HEX32_RE = re.compile(r"^[0-9a-f]{32}$")

LOT_STATUS_META = {
    "good": {
        "label": "Lot baik",
        "short_label": "Baik",
        "title": "Lot baik",
    },
    "warn": {
        "label": "Perlu sortasi ringan",
        "short_label": "Sortasi ringan",
        "title": "Perlu sortasi ringan",
    },
    "bad": {
        "label": "Perlu sortasi ulang",
        "short_label": "Sortasi ulang",
        "title": "Perlu sortasi ulang",
    },
}


def sanitize_failed_list(raw_failed: Any) -> list[dict[str, str]]:
    """Memotong nama file gagal maks 40 karakter dan memetakan kode ke pesan Bahasa Indonesia (FR-13.5)."""
    if not isinstance(raw_failed, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_failed[:40]:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("name") or "file").strip()
        # Buang direktori jika browser mengirim path relatif
        clean_name = raw_name.replace("\\", "/").rsplit("/", 1)[-1][:40] or "file"
        code = str(item.get("code") or "bad_type").strip()
        reason = ERROR_MESSAGES.get(code) or str(item.get("message") or "Format tidak didukung.")
        out.append({"name": clean_name, "code": code, "reason": reason})
    return out


def compute_lot_summary(items: list[dict[str, Any]], failed: list[dict[str, str]]) -> dict[str, Any]:
    """Menghitung ringkasan komposisi mutu lot sesuai FR-13.6 & FR-13.7."""
    n_ok = len(items)
    n_failed = len(failed)
    counts: dict[str, int] = {cls_key: 0 for cls_key in CLASSES}
    conf_sum = 0.0
    n_low_conf = 0

    for it in items:
        key = str(it["label_key"])
        if key in counts:
            counts[key] += 1
        conf_sum += float(it["confidence"])
        if it.get("low_confidence"):
            n_low_conf += 1

    pct: dict[str, float] = {
        cls_key: round((counts[cls_key] / n_ok) * 100.0, 2) if n_ok > 0 else 0.0
        for cls_key in CLASSES
    }
    mean_conf = round(conf_sum / n_ok, 6) if n_ok > 0 else 0.0

    # Dominant key (tie-break dengan urutan Mutu 1->4 di CLASSES)
    dominant_key = max(CLASSES, key=lambda k: counts[k]) if n_ok > 0 else "premium"
    defect_pct = pct["defect"]

    good_max = float(current_app.config.get("LOT_DEFECT_GOOD_MAX", 5.0))
    warn_max = float(current_app.config.get("LOT_DEFECT_WARN_MAX", 15.0))
    lowconf_warn_ratio = float(current_app.config.get("LOT_LOWCONF_WARN_RATIO", 0.30))

    if defect_pct <= good_max:
        status = "good"
    elif defect_pct <= warn_max:
        status = "warn"
    else:
        status = "bad"

    low_conf_warning = bool(n_ok > 0 and (n_low_conf / n_ok) > lowconf_warn_ratio)

    return {
        "n_ok": n_ok,
        "n_failed": n_failed,
        "counts": counts,
        "pct": pct,
        "mean_confidence": mean_conf,
        "n_low_conf": n_low_conf,
        "dominant_key": dominant_key,
        "defect_pct": defect_pct,
        "status": status,
        "low_conf_warning": low_conf_warning,
        "failed": failed,
    }


def validate_batch_for_upload(batch_id: str) -> tuple[bool, str, str]:
    """Memvalidasi apakah batch_id boleh menerima foto baru (FR-13.3)."""
    if not batch_id or not HEX32_RE.match(batch_id):
        return False, "bad_batch", "Sesi lot tidak valid, mulai ulang."
    batch = get_batch(batch_id)
    if batch is None or batch.get("finalized_at") is not None:
        return False, "bad_batch", "Sesi lot tidak valid, mulai ulang."
    max_imgs = int(current_app.config.get("LOT_MAX_IMAGES", 20))
    if count_batch_items(batch_id) >= max_imgs:
        return False, "lot_full", f"Maksimal {max_imgs} foto per lot."
    return True, "", ""


@lot_bp.get("/lot")
def lot_upload_page():
    """Layar Unggah Mode Lot (/lot)."""
    return render_template(
        "lot.html",
        page_title="Periksa lot",
        show_tab_bar=False,
        active_tab="scan",
        lot_min=int(current_app.config.get("LOT_MIN_IMAGES", 2)),
        lot_max=int(current_app.config.get("LOT_MAX_IMAGES", 20)),
    )


@lot_bp.post("/lot")
def lot_upload_fallback():
    """Fallback tanpa JS untuk form multipart banyak foto sekaligus (FR-13.10)."""
    # Naikkan batas ukuran form khusus route ini hingga 20 MB (Flask 3.1)
    request.max_content_length = int(current_app.config.get("LOT_FORM_MAX_BYTES", 20 * 1024 * 1024))

    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("lot.lot_upload_page"))

    files = [f for f in request.files.getlist("images") if f and (f.filename or "").strip()]
    min_imgs = int(current_app.config.get("LOT_MIN_IMAGES", 2))
    max_imgs = int(current_app.config.get("LOT_MAX_IMAGES", 20))

    if len(files) < min_imgs:
        flash("Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot.", "error")
        return redirect(url_for("lot.lot_upload_page"))
    if len(files) > max_imgs:
        flash(f"Maksimal {max_imgs} foto per lot.", "error")
        files = files[:max_imgs]

    batch_id = uuid.uuid4().hex
    create_batch(batch_id)

    predictor = get_predictor()
    upload_dir = Path(current_app.config["UPLOAD_DIR"])
    allowed_exts = current_app.config["ALLOWED_EXTENSIONS"]
    max_file_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 5 * 1024 * 1024))

    failed_raw: list[dict[str, str]] = []
    ok_count = 0

    for fs in files:
        try:
            raw_bytes = validate_upload(fs, allowed_extensions=allowed_exts, max_bytes=max_file_bytes)
            image_file, thumb_file = save_upload(raw_bytes, upload_dir)
            res = predictor.predict(raw_bytes)
            insert_prediction(
                {
                    "id": uuid.uuid4().hex,
                    "image_file": image_file,
                    "thumb_file": thumb_file,
                    "label_key": res["label_key"],
                    "confidence": res["confidence"],
                    "probabilities": res["probabilities"],
                    "low_confidence": res["low_confidence"],
                    "inference_ms": res["inference_ms"],
                    "model_version": res["model_version"],
                    "saved": False,
                    "batch_id": batch_id,
                    "cam": res.get("cam"),
                    "morph": res.get("morph"),
                }
            )
            ok_count += 1
        except UploadError as err:
            failed_raw.append({"name": fs.filename or "file", "code": err.code, "message": err.message})
        except Exception as exc:
            current_app.logger.exception("Gagal memproses foto lot fallback: %s", exc)
            failed_raw.append({"name": fs.filename or "file", "code": "corrupt", "message": ERROR_MESSAGES["corrupt"]})

    if ok_count < min_imgs:
        flash("Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot.", "error")
        return redirect(url_for("lot.lot_upload_page"))

    items = list_batch_items(batch_id)
    summary = compute_lot_summary(items, sanitize_failed_list(failed_raw))
    finalize_batch(batch_id, summary)
    return redirect(url_for("lot.lot_hasil_page", batch_id=batch_id))


def build_lot_view_context(batch_id: str) -> dict[str, Any]:
    """Menyiapkan seluruh konteks template untuk halaman Hasil Lot dan Laporan Lot."""
    if not HEX32_RE.match(batch_id):
        abort(404)
    batch = get_batch(batch_id)
    if batch is None or batch.get("finalized_at") is None or not batch.get("summary"):
        abort(404)

    items = list_batch_items(batch_id)
    summary = batch["summary"]
    status = summary.get("status", "good")
    status_meta = LOT_STATUS_META.get(status, LOT_STATUS_META["good"])
    defect_pct_str = format_percent(float(summary.get("defect_pct", 0.0)) / 100.0, decimals=1)
    mean_conf_str = format_percent(float(summary.get("mean_confidence", 0.0)), decimals=1)

    if status == "good":
        status_explanation = (
            f"Persentase biji cacat {defect_pct_str} (≤ 5,0%). "
            "Komposisi mutu lot baik dan siap dilanjutkan ke proses berikutnya."
        )
    elif status == "warn":
        status_explanation = (
            f"Persentase biji cacat {defect_pct_str}. "
            "Sortir biji cacat sebelum dijual sebagai grade utama."
        )
    else:
        status_explanation = (
            f"Persentase biji cacat {defect_pct_str} (> 15,0%). "
            "Diperlukan sortasi ulang menyeluruh untuk memisahkan biji cacat."
        )

    low_conf_note = ""
    if summary.get("low_conf_warning"):
        low_conf_note = (
            f"Catatan keandalan: {summary.get('n_low_conf', 0)} dari {summary.get('n_ok', 0)} foto "
            "memiliki keyakinan rendah (< 60%). Pastikan pencahayaan dan fokus foto sudah merata."
        )

    # Urutan tetap Mutu 1 -> 4 (Premium, Longberry, Peaberry, Defect) sesuai §5.4 C.2
    class_rows = []
    counts_map = summary.get("counts", {})
    pct_map = summary.get("pct", {})
    for cls_key in CLASSES:
        cnt = int(counts_map.get(cls_key, 0))
        pct_val = float(pct_map.get(cls_key, 0.0))
        class_rows.append(
            {
                "key": cls_key,
                "name": CLASS_DISPLAY[cls_key],
                "mutu": CLASS_METADATA[cls_key]["mutu"],
                "count": cnt,
                "label_with_count": f"{CLASS_DISPLAY[cls_key]} ({cnt})",
                "pct": pct_val,
                "pct_text": format_percent(pct_val / 100.0, decimals=1),
                "bar_width_pct": round(max(1.5, pct_val), 1) if cnt > 0 else 0.0,
            }
        )

    formatted_items = []
    for idx, it in enumerate(items, start=1):
        key = it["label_key"]
        thumb_file = it.get("thumb_file") or ""
        formatted_items.append(
            {
                "index": idx,
                "id": it["id"],
                "label_key": key,
                "label_name": CLASS_DISPLAY.get(key, key),
                "confidence_text": format_percent(it["confidence"], decimals=1),
                "low_confidence": bool(it.get("low_confidence")),
                "thumb_url": url_for("main.media_file", kind="thumb", filename=thumb_file) if thumb_file else "",
                "use_bean_placeholder": not bool(thumb_file),
                "detail_url": url_for("main.hasil_page", pred_id=it["id"], **{"from": "lot", "lot": batch_id}),
            }
        )

    from_riwayat = request.args.get("from") == "riwayat"
    back_url = url_for("main.riwayat_page", kelas="lot") if from_riwayat else url_for("lot.lot_upload_page")

    return {
        "batch": batch,
        "summary": summary,
        "status": status,
        "status_label": status_meta["label"],
        "status_title": status_meta["title"],
        "status_explanation": status_explanation,
        "low_conf_note": low_conf_note,
        "defect_pct_str": defect_pct_str,
        "mean_conf_str": mean_conf_str,
        "class_rows": class_rows,
        "items": formatted_items,
        "failed_list": summary.get("failed", []),
        "created_wib": format_datetime_wib(batch["created_at"]),
        "back_url": back_url,
    }


@lot_bp.get("/lot/<batch_id>")
def lot_hasil_page(batch_id: str):
    """Layar Hasil Lot (/lot/<id>)."""
    ctx = build_lot_view_context(batch_id)
    return render_template(
        "lot_hasil.html",
        page_title="Hasil lot",
        show_tab_bar=False,
        active_tab="scan",
        **ctx,
    )


@lot_bp.get("/lot/<batch_id>/unduh.csv")
def lot_unduh_csv(batch_id: str):
    """Mengunduh satu baris per biji dalam lot dalam format CSV Excel Indonesia (FR-14.2)."""
    if not HEX32_RE.match(batch_id):
        abort(404)
    batch = get_batch(batch_id)
    if batch is None or batch.get("finalized_at") is None:
        abort(404)

    items = list_batch_items(batch_id)
    csv_text = build_predictions_csv(items)
    ts = wib_filename_timestamp()
    filename = f"kopigrade-lot-{batch_id[:8]}-{ts}.csv"
    return make_csv_response(csv_text, filename)


@lot_bp.get("/lot/<batch_id>/laporan")
def lot_laporan_page(batch_id: str):
    """Halaman laporan pemeriksaan lot siap cetak A4 / simpan PDF (FR-14.7 & FR-14.9)."""
    ctx = build_lot_view_context(batch_id)
    card_path = Path(current_app.config["MODEL_CARD_PATH"])
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    metrics = card.get("test_metrics", {})

    return render_template(
        "laporan_lot.html",
        page_title="Laporan lot",
        show_tab_bar=False,
        active_tab="scan",
        model_version=str(card.get("version", "1.0.0-s2")),
        test_acc_str=format_percent(metrics.get("accuracy", 0.9583), decimals=2),
        macro_f1_str=format_number_id(metrics.get("macro_f1", 0.9581), decimals=4),
        printed_wib=format_datetime_wib(datetime.now(timezone.utc).isoformat()),
        **ctx,
    )


@lot_bp.post("/lot/<batch_id>/simpan")
def lot_simpan(batch_id: str):
    """Menandai lot beserta seluruh bijinya sebagai tersimpan di Riwayat (FR-13.9)."""
    if not HEX32_RE.match(batch_id):
        abort(404)
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("lot.lot_hasil_page", batch_id=batch_id))

    batch = get_batch(batch_id)
    if batch is None or batch.get("finalized_at") is None:
        abort(404)

    mark_batch_saved(batch_id)
    flash("Lot disimpan ke riwayat.", "success")
    return redirect(url_for("lot.lot_hasil_page", batch_id=batch_id))


@lot_bp.post("/lot/<batch_id>/hapus")
def lot_hapus(batch_id: str):
    """Menghapus lot beserta semua item dan file gambarnya dari disk (FR-13.9)."""
    if not HEX32_RE.match(batch_id):
        abort(404)
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("lot.lot_hasil_page", batch_id=batch_id))

    deleted = delete_batch(batch_id)
    if not deleted:
        abort(404)

    flash("Lot dihapus dari riwayat.", "success")
    return redirect(url_for("main.riwayat_page", kelas="lot"))


# ==============================================================================
# Endpoint API JSON untuk Mode Lot (FR-13.2 & FR-13.4)
# ==============================================================================
@lot_bp.post("/api/lot")
def api_create_lot():
    """Membuat sesi batch lot baru (saved=0) dan mengembalikan id lot (FR-13.2)."""
    if not verify_csrf():
        return (
            jsonify(
                {
                    "error": {
                        "code": "csrf_invalid",
                        "message": "Sesi keamanan kedaluwarsa, muat ulang halaman.",
                    }
                }
            ),
            400,
        )
    batch_id = uuid.uuid4().hex
    create_batch(batch_id)
    return (
        jsonify(
            {
                "id": batch_id,
                "upload_url": url_for("api.api_predict"),
            }
        ),
        200,
    )


@lot_bp.post("/api/lot/<batch_id>/selesai")
def api_finalize_lot(batch_id: str):
    """Menyelesaikan sesi lot, menghitung komposisi, dan mengembalikan result_url (FR-13.4)."""
    if not verify_csrf():
        return (
            jsonify(
                {
                    "error": {
                        "code": "csrf_invalid",
                        "message": "Sesi keamanan kedaluwarsa, muat ulang halaman.",
                    }
                }
            ),
            400,
        )
    if not HEX32_RE.match(batch_id):
        return (
            jsonify(
                {
                    "error": {
                        "code": "bad_batch",
                        "message": "Sesi lot tidak valid, mulai ulang.",
                    }
                }
            ),
            400,
        )

    batch = get_batch(batch_id)
    if batch is None or batch.get("finalized_at") is not None:
        return (
            jsonify(
                {
                    "error": {
                        "code": "bad_batch",
                        "message": "Sesi lot tidak valid, mulai ulang.",
                    }
                }
            ),
            400,
        )

    items = list_batch_items(batch_id)
    min_imgs = int(current_app.config.get("LOT_MIN_IMAGES", 2))
    if len(items) < min_imgs:
        return (
            jsonify(
                {
                    "error": {
                        "code": "lot_too_small",
                        "message": "Minimal 2 foto berhasil dianalisis untuk membuat ringkasan lot.",
                    }
                }
            ),
            400,
        )

    payload = request.get_json(silent=True) or {}
    failed_clean = sanitize_failed_list(payload.get("failed", []))
    summary = compute_lot_summary(items, failed_clean)
    finalize_batch(batch_id, summary)

    return (
        jsonify(
            {
                "id": batch_id,
                "result_url": url_for("lot.lot_hasil_page", batch_id=batch_id),
                "summary": summary,
            }
        ),
        200,
    )
