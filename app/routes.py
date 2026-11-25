"""Routes halaman HTML aplikasi KopiGrade (T3.5)."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
import re
import uuid

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)
from PIL import Image

from app.database import (
    count_batch_items,
    count_saved,
    count_saved_batches,
    delete_prediction,
    get_prediction,
    insert_prediction,
    list_saved,
    list_saved_batches,
    list_saved_batches_for_export,
    list_saved_for_export,
    mark_saved,
)
from app.export import build_batches_csv, build_predictions_csv, make_csv_response, wib_filename_timestamp
from app.lot import LOT_STATUS_META
from app.morphology import load_morph_reference, shape_descriptor
from app.predictor import get_predictor
from app.storage import UploadError, save_upload, validate_upload
from app.utils import format_datetime_wib, format_number_id, format_percent, verify_csrf
from app.xai import nested_list_to_cam, render_overlay
from app.yolo_detector import render_detections_overlay
from src.config import CLASSES, CLASS_DISPLAY, CLASS_METADATA

main_bp = Blueprint("main", __name__)

HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
MEDIA_FILENAME_RE = re.compile(r"^[0-9a-f]{32}\.jpg$")


def _load_labels_and_card() -> tuple[list[dict], dict]:
    labels_path = Path(current_app.config["LABELS_PATH"])
    card_path = Path(current_app.config["MODEL_CARD_PATH"])
    labels = (
        json.loads(labels_path.read_text(encoding="utf-8"))
        if labels_path.exists()
        else [CLASS_METADATA[c] for c in CLASSES]
    )
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    return labels, card


def load_samples_manifest() -> list[dict]:
    """Memuat manifest sampel dari app/static/samples/samples.json."""
    manifest_path = Path(current_app.config.get("SAMPLES_MANIFEST_PATH", "app/static/samples/samples.json"))
    if not manifest_path.exists():
        return []
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def run_sample_prediction(sample_id: str) -> tuple[str, dict]:
    """Menjalankan prediksi pada sampel test set berdasarkan sample_id dari manifest (FR-15.2)."""
    manifest = load_samples_manifest()
    entry = next((item for item in manifest if item.get("id") == sample_id), None)
    if entry is None:
        raise LookupError("Sampel tidak ditemukan.")

    samples_dir = Path(current_app.config.get("SAMPLES_MANIFEST_PATH", "app/static/samples/samples.json")).resolve().parent
    sample_file = (samples_dir / str(entry["file"])).resolve()
    if sample_file.parent != samples_dir or not sample_file.is_file():
        raise LookupError("File sampel tidak ditemukan.")

    raw_bytes = sample_file.read_bytes()
    image_file, thumb_file = save_upload(raw_bytes, Path(current_app.config["UPLOAD_DIR"]))
    predictor = get_predictor()
    result = predictor.predict(raw_bytes)

    pred_id = uuid.uuid4().hex
    insert_prediction(
        {
            "id": pred_id,
            "image_file": image_file,
            "thumb_file": thumb_file,
            "label_key": result["label_key"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "low_confidence": result["low_confidence"],
            "inference_ms": result["inference_ms"],
            "model_version": result["model_version"],
            "saved": False,
            "cam": result.get("cam"),
            "morph": result.get("morph"),
            "source": "sample",
            "true_label": str(entry["key"]),
            "detections": result.get("detections"),
        }
    )
    current_app.logger.info(
        "sample_predict sample=%s id=%s true=%s pred=%s conf=%.4f",
        sample_id,
        pred_id,
        entry["key"],
        result["label_key"],
        result["confidence"],
    )
    return pred_id, result


def _format_morph_view(morph_raw: dict | None) -> dict | None:
    """Menyiapkan data tampilan kartu Analisis Bentuk & Warna (§8.4)."""
    if not current_app.config.get("MORPH_ENABLED", True):
        return None
    if not morph_raw or not isinstance(morph_raw, dict):
        return None

    ref = load_morph_reference(Path(current_app.config.get("MORPH_REFERENCE_PATH", "model/morph_reference.json")))
    if ref and not ref.get("quality_gate_pass", True):
        return None

    if not morph_raw.get("reliable", False):
        return {"reliable": False}

    ar = float(morph_raw.get("aspect_ratio", 1.0))
    shape_lbl = shape_descriptor(ar, ref)
    ref_caption = ""
    if ref and "classes" in ref:
        c = ref["classes"]
        parts = []
        for key in ("premium", "longberry", "peaberry", "defect"):
            if key in c and "aspect_ratio" in c[key]:
                med_str = format_number_id(float(c[key]["aspect_ratio"]["median"]), decimals=2)
                parts.append(f"{CLASS_DISPLAY[key]} {med_str}")
        if parts:
            ref_caption = "Median rasio di data latih: " + " · ".join(parts)

    return {
        "reliable": True,
        "aspect_ratio_str": f"{format_number_id(ar, decimals=2)} · {shape_lbl}",
        "roundness_str": format_number_id(float(morph_raw.get("roundness", 0.0)), decimals=2),
        "area_pct_str": f"{format_number_id(float(morph_raw.get('area_pct', 0.0)), decimals=1)}%",
        "mean_rgb": str(morph_raw.get("mean_rgb", "#8A7B55")),
        "brightness_str": f"{format_number_id(float(morph_raw.get('brightness', 0.0)), decimals=1)} / 100",
        "dark_pct_str": f"{format_number_id(float(morph_raw.get('dark_pct', 0.0)), decimals=1)}%",
        "ref_caption": ref_caption,
    }


@main_bp.get("/")
def scan_page():
    """Layar 1: Scan / Pemeriksaan Mutu Biji Kopi."""
    _, card = _load_labels_and_card()
    input_sz = card.get("input_size", [128, 128, 3])
    return render_template(
        "scan.html",
        page_title="Scan",
        active_tab="scan",
        show_tab_bar=True,
        input_size_str=f"{input_sz[0]}×{input_sz[1]}",
    )


@main_bp.post("/predict")
def predict_form():
    """Fallback tanpa JS untuk form multipart unggahan citra."""
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("main.scan_page"))

    try:
        file_storage = request.files.get("image")
        raw_bytes = validate_upload(
            file_storage,
            allowed_extensions=current_app.config["ALLOWED_EXTENSIONS"],
            max_bytes=int(current_app.config["MAX_CONTENT_LENGTH"]),
        )
        image_file, thumb_file = save_upload(raw_bytes, Path(current_app.config["UPLOAD_DIR"]))
        predictor = get_predictor()
        result = predictor.predict(raw_bytes)

        pred_id = uuid.uuid4().hex
        insert_prediction(
            {
                "id": pred_id,
                "image_file": image_file,
                "thumb_file": thumb_file,
                "label_key": result["label_key"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"],
                "low_confidence": result["low_confidence"],
                "inference_ms": result["inference_ms"],
                "model_version": result["model_version"],
                "saved": False,
                "cam": result.get("cam"),
                "morph": result.get("morph"),
                "detections": result.get("detections"),
            }
        )
        current_app.logger.info(
            "predict_form id=%s label=%s conf=%.4f ms=%d",
            pred_id,
            result["label_key"],
            result["confidence"],
            result["inference_ms"],
        )
        return redirect(url_for("main.hasil_page", pred_id=pred_id))
    except UploadError as err:
        flash(err.message, "error")
        return redirect(url_for("main.scan_page"))
    except Exception as exc:
        current_app.logger.exception("Error pada predict_form: %s", exc)
        flash("Terjadi kesalahan saat menganalisis foto, coba lagi.", "error")
        return redirect(url_for("main.scan_page"))


@main_bp.post("/sampel/<sample_id>")
def sample_predict_form(sample_id: str):
    """Menjalankan prediksi cepat 1-klik menggunakan foto sampel test set (FR-15.2)."""
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("main.scan_page"))
    try:
        pred_id, _ = run_sample_prediction(sample_id)
        return redirect(url_for("main.hasil_page", pred_id=pred_id))
    except LookupError:
        abort(404)
    except Exception as exc:
        current_app.logger.exception("Error pada sample_predict_form: %s", exc)
        flash("Terjadi kesalahan saat menganalisis sampel, coba lagi.", "error")
        return redirect(url_for("main.scan_page"))


@main_bp.get("/hasil/<pred_id>")
def hasil_page(pred_id: str):
    """Layar 2: Hasil Klasifikasi."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    record = get_prediction(pred_id)
    if record is None:
        abort(404)

    labels, card = _load_labels_and_card()
    meta_by_key = {m["key"]: m for m in labels}
    cls_meta = meta_by_key.get(record["label_key"], CLASS_METADATA.get(record["label_key"], {}))

    probs = record["probabilities"]
    for item in probs:
        if "prob_text" not in item:
            item["prob_text"] = format_percent(item["prob"], decimals=1)
        if "bar_width_pct" not in item:
            p_val = float(item["prob"])
            item["bar_width_pct"] = round(max(1.2, p_val * 100.0), 1) if p_val > 0 else 0.0

    input_sz = card.get("input_size", [128, 128, 3])
    from_param = request.args.get("from", "")
    lot_param = request.args.get("lot", "")
    record_batch_id = str(record["batch_id"]) if record.get("batch_id") else ""
    if from_param == "riwayat":
        back_url = url_for("main.riwayat_page")
    elif from_param == "lot" and HEX32_RE.match(lot_param):
        back_url = url_for("lot.lot_hasil_page", batch_id=lot_param)
    elif record_batch_id and HEX32_RE.match(record_batch_id):
        back_url = url_for("lot.lot_hasil_page", batch_id=record_batch_id)
    else:
        back_url = url_for("main.scan_page")

    lot_item_count = count_batch_items(record_batch_id) if (record_batch_id and HEX32_RE.match(record_batch_id)) else 0

    label_name = cls_meta.get("name", CLASS_DISPLAY.get(record["label_key"], record["label_key"]))

    # Deteksi YOLO11s multi-biji (v2.0) & XAI Grad-CAM (v1.1)
    detections_raw = record.get("detections")
    has_yolo = isinstance(detections_raw, list)
    detections_list: list[dict] = detections_raw if has_yolo else []
    detected_count = len(detections_list)
    no_detection = bool(has_yolo and detected_count == 0)

    cam_arr = nested_list_to_cam(record.get("cam"))
    has_cam = bool(cam_arr is not None and record.get("image_file"))
    cam_is_zero = bool(cam_arr is not None and float(cam_arr.max()) <= 1e-8)

    photo_url = (
        url_for("main.media_file", kind="image", filename=record["image_file"])
        if record.get("image_file")
        else ""
    )
    deteksi_url = (
        url_for("main.hasil_deteksi_jpg", pred_id=record["id"])
        if (has_yolo and detected_count > 0 and record.get("image_file"))
        else ""
    )
    fokus_url = url_for("main.hasil_fokus_jpg", pred_id=record["id"]) if has_cam else ""
    photo_alt = "Foto biji kopi yang dianalisis"
    deteksi_alt = f"Hasil deteksi YOLO11s: {detected_count} biji kopi terdeteksi"
    fokus_alt = f"Peta area fokus model CNN untuk kelas {label_name}"

    default_view = "deteksi" if deteksi_url else "foto"
    raw_tampilan = (request.args.get("tampilan") or default_view).strip().lower()
    if raw_tampilan == "deteksi" and deteksi_url:
        active_tampilan = "deteksi"
    elif raw_tampilan == "fokus" and has_cam:
        active_tampilan = "fokus"
    else:
        active_tampilan = "foto"

    query_extra: dict[str, str] = {}
    if from_param in ("riwayat", "lot"):
        query_extra["from"] = from_param
    if lot_param and HEX32_RE.match(lot_param):
        query_extra["lot"] = lot_param

    view_toggle_options = []
    if deteksi_url:
        view_toggle_options = [
            {
                "label": f"Deteksi YOLO ({detected_count})",
                "href": url_for("main.hasil_page", pred_id=record["id"], tampilan="deteksi", **query_extra),
                "active": active_tampilan == "deteksi",
                "data_view": "deteksi",
                "data_src": deteksi_url,
                "data_alt": deteksi_alt,
            },
            {
                "label": "Foto asli",
                "href": url_for("main.hasil_page", pred_id=record["id"], tampilan="foto", **query_extra),
                "active": active_tampilan == "foto",
                "data_view": "foto",
                "data_src": photo_url,
                "data_alt": photo_alt,
            },
        ]
    elif has_cam:
        view_toggle_options = [
            {
                "label": "Foto",
                "href": url_for("main.hasil_page", pred_id=record["id"], tampilan="foto", **query_extra),
                "active": active_tampilan == "foto",
                "data_view": "foto",
                "data_src": photo_url,
                "data_alt": photo_alt,
            },
            {
                "label": "Area fokus AI",
                "href": url_for("main.hasil_page", pred_id=record["id"], tampilan="fokus", **query_extra),
                "active": active_tampilan == "fokus",
                "data_view": "fokus",
                "data_src": fokus_url,
                "data_alt": fokus_alt,
            },
        ]

    # Ringkasan multi-biji bila YOLO mendeteksi >1 biji dalam 1 foto
    multi_summary = None
    if has_yolo and detected_count > 1:
        counts = {c: 0 for c in CLASSES}
        for d in detections_list:
            k = str(d.get("label_key", ""))
            if k in counts:
                counts[k] += 1
        defect_pct = (counts["defect"] / float(detected_count)) * 100.0
        good_max = float(current_app.config.get("LOT_DEFECT_GOOD_MAX", 5.0))
        warn_max = float(current_app.config.get("LOT_DEFECT_WARN_MAX", 15.0))
        if defect_pct <= good_max:
            st_key = "good"
        elif defect_pct <= warn_max:
            st_key = "warn"
        else:
            st_key = "bad"
        st_meta = LOT_STATUS_META[st_key]
        multi_summary = {
            "total": detected_count,
            "counts": counts,
            "defect_pct": round(defect_pct, 1),
            "defect_pct_str": format_percent(defect_pct / 100.0, decimals=1),
            "status": st_key,
            "status_meta": st_meta,
            "detections_formatted": [
                {
                    "index": idx + 1,
                    "label_key": d.get("label_key", "premium"),
                    "label_name": CLASS_DISPLAY.get(str(d.get("label_key", "")), str(d.get("label_name", ""))),
                    "confidence_text": format_percent(float(d.get("confidence", 0.0)), decimals=1),
                }
                for idx, d in enumerate(detections_list)
            ],
        }

    # Sample ground-truth banner (FR-15.3)
    sample_banner = None
    if record.get("source") == "sample" and record.get("true_label"):
        true_key = str(record["true_label"])
        true_name = CLASS_DISPLAY.get(true_key, true_key.capitalize())
        is_match = (not no_detection) and (record["label_key"] == true_key)
        sample_banner = {
            "match": is_match,
            "variant": "good" if is_match else "bad",
            "true_name": true_name,
        }

    if active_tampilan == "deteksi" and deteksi_url:
        active_img_src = deteksi_url
        active_img_alt = deteksi_alt
    elif active_tampilan == "fokus" and fokus_url:
        active_img_src = fokus_url
        active_img_alt = fokus_alt
    else:
        active_img_src = photo_url
        active_img_alt = photo_alt

    return render_template(
        "hasil.html",
        page_title="Hasil deteksi" if has_yolo else "Hasil klasifikasi",
        show_tab_bar=False,
        active_tab="scan",
        pred=record,
        label_name="Tidak terdeteksi" if no_detection else label_name,
        mutu=cls_meta.get("mutu", 1),
        description=cls_meta.get("description", ""),
        recommendation=cls_meta.get("recommendation", ""),
        confidence_text=format_percent(record["confidence"], decimals=1),
        created_wib=format_datetime_wib(record["created_at"]),
        probabilities=probs,
        input_size_str=f"{input_sz[0]}×{input_sz[1]}",
        back_url=back_url,
        has_cam=has_cam,
        cam_is_zero=cam_is_zero,
        has_yolo=has_yolo,
        detected_count=detected_count,
        no_detection=no_detection,
        multi_summary=multi_summary,
        active_tampilan=active_tampilan,
        active_img_src=active_img_src,
        active_img_alt=active_img_alt,
        view_toggle_options=view_toggle_options,
        morph_view=_format_morph_view(record.get("morph")),
        sample_banner=sample_banner,
        lot_item_count=lot_item_count,
    )


@main_bp.get("/hasil/<pred_id>/deteksi.jpg")
def hasil_deteksi_jpg(pred_id: str):
    """Me-render overlay bounding box & label YOLO11s on-demand di atas foto display."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    record = get_prediction(pred_id)
    if record is None or not record.get("image_file") or not isinstance(record.get("detections"), list):
        abort(404)

    filename = str(record["image_file"])
    if not MEDIA_FILENAME_RE.match(filename):
        abort(404)
    upload_dir = Path(current_app.config["UPLOAD_DIR"]).resolve()
    img_path = (upload_dir / filename).resolve()
    if img_path.parent != upload_dir or not img_path.is_file():
        abort(404)

    with Image.open(img_path) as disp_img:
        overlay_img = render_detections_overlay(disp_img.convert("RGB"), record["detections"])

    buf = BytesIO()
    overlay_img.save(buf, format="JPEG", quality=88, optimize=True)
    buf.seek(0)
    resp = send_file(buf, mimetype="image/jpeg", max_age=86400)
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@main_bp.get("/hasil/<pred_id>/fokus.jpg")
def hasil_fokus_jpg(pred_id: str):
    """Me-render overlay Grad-CAM on-demand di atas foto display (FR-12.7)."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    record = get_prediction(pred_id)
    if record is None or not record.get("image_file") or not record.get("cam"):
        abort(404)

    cam_arr = nested_list_to_cam(record["cam"])
    if cam_arr is None:
        abort(404)

    filename = str(record["image_file"])
    if not MEDIA_FILENAME_RE.match(filename):
        abort(404)
    upload_dir = Path(current_app.config["UPLOAD_DIR"]).resolve()
    img_path = (upload_dir / filename).resolve()
    if img_path.parent != upload_dir or not img_path.is_file():
        abort(404)

    with Image.open(img_path) as disp_img:
        overlay_img = render_overlay(disp_img.convert("RGB"), cam_arr)

    buf = BytesIO()
    overlay_img.save(buf, format="JPEG", quality=85, optimize=True)
    buf.seek(0)
    resp = send_file(buf, mimetype="image/jpeg", max_age=86400)
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@main_bp.get("/hasil/<pred_id>/laporan")
def hasil_laporan_page(pred_id: str):
    """Halaman laporan pemeriksaan siap cetak A4 / simpan PDF (FR-14.7 & FR-14.8)."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    record = get_prediction(pred_id)
    if record is None:
        abort(404)

    labels, card = _load_labels_and_card()
    meta_by_key = {m["key"]: m for m in labels}
    cls_meta = meta_by_key.get(record["label_key"], CLASS_METADATA.get(record["label_key"], {}))
    label_name = cls_meta.get("name", CLASS_DISPLAY.get(record["label_key"], record["label_key"]))

    probs = record["probabilities"]
    for item in probs:
        if "prob_text" not in item:
            item["prob_text"] = format_percent(item["prob"], decimals=1)

    cam_arr = nested_list_to_cam(record.get("cam"))
    has_cam = bool(cam_arr is not None and record.get("image_file"))
    metrics = card.get("test_metrics", {})

    return render_template(
        "laporan_hasil.html",
        page_title="Laporan pemeriksaan",
        show_tab_bar=False,
        active_tab="scan",
        pred=record,
        label_name=label_name,
        description=cls_meta.get("description", ""),
        recommendation=cls_meta.get("recommendation", ""),
        confidence_text=format_percent(record["confidence"], decimals=1),
        created_wib=format_datetime_wib(record["created_at"]),
        printed_wib=format_datetime_wib(datetime.now(timezone.utc).isoformat()),
        probabilities=probs,
        has_cam=has_cam,
        morph_view=_format_morph_view(record.get("morph")),
        test_acc_str=format_percent(metrics.get("accuracy", 0.9583), decimals=2),
        macro_f1_str=format_number_id(metrics.get("macro_f1", 0.9581), decimals=4),
    )


@main_bp.post("/hasil/<pred_id>/simpan")
def simpan_hasil(pred_id: str):
    """Menandai hasil prediksi sebagai tersimpan di Riwayat."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("main.hasil_page", pred_id=pred_id))

    record = get_prediction(pred_id)
    if record is None:
        abort(404)

    mark_saved(pred_id)
    flash("Hasil disimpan ke riwayat.", "success")
    return redirect(url_for("main.hasil_page", pred_id=pred_id))


@main_bp.post("/hasil/<pred_id>/hapus")
def hapus_hasil(pred_id: str):
    """Menghapus hasil prediksi dari Riwayat dan disk."""
    if not HEX32_RE.match(pred_id):
        abort(404)
    if not verify_csrf():
        flash("Sesi keamanan kedaluwarsa, silakan coba lagi.", "error")
        return redirect(url_for("main.hasil_page", pred_id=pred_id))

    deleted = delete_prediction(pred_id)
    if not deleted:
        abort(404)

    flash("Hasil dihapus dari riwayat.", "success")
    return redirect(url_for("main.riwayat_page"))


@main_bp.get("/riwayat")
def riwayat_page():
    """Layar 3: Riwayat Klasifikasi Tersimpan (tunggal & filter Lot)."""
    raw_kelas = (request.args.get("kelas") or "").strip().lower()
    is_lot_filter = raw_kelas == "lot"
    active_kelas = "lot" if is_lot_filter else (raw_kelas if raw_kelas in CLASSES else None)

    try:
        page = max(1, int(request.args.get("page", "1")))
    except ValueError:
        page = 1

    page_size = int(current_app.config.get("HISTORY_PAGE_SIZE", 20))
    limit = page * page_size

    items = []
    if is_lot_filter:
        total_items = count_saved_batches()
        batch_rows = list_saved_batches(limit=limit, offset=0)
        for b in batch_rows:
            summary = b.get("summary") or {}
            status = summary.get("status", "good")
            st_meta = LOT_STATUS_META.get(status, LOT_STATUS_META["good"])
            n_ok = int(summary.get("n_ok", 0))
            defect_str = format_percent(float(summary.get("defect_pct", 0.0)) / 100.0, decimals=1)
            thumb_file = b.get("thumb_file") or ""
            items.append(
                {
                    "is_lot": True,
                    "id": b["id"],
                    "title": f"Lot · {n_ok} biji",
                    "created_wib": format_datetime_wib(b["created_at"]),
                    "defect_meta": f"Defect {defect_str}",
                    "status": status,
                    "status_short": st_meta["short_label"],
                    "thumb_url": url_for("main.media_file", kind="thumb", filename=thumb_file) if thumb_file else "",
                    "use_bean_placeholder": not bool(thumb_file),
                    "detail_url": url_for("lot.lot_hasil_page", batch_id=b["id"], **{"from": "riwayat"}),
                }
            )
    else:
        total_items = count_saved(label_key=active_kelas)
        rows = list_saved(label_key=active_kelas, limit=limit, offset=0)
        for r in rows:
            key = r["label_key"]
            meta = CLASS_METADATA.get(key, {})
            thumb_file = r["thumb_file"] or ""
            items.append(
                {
                    "is_lot": False,
                    "id": r["id"],
                    "label_key": key,
                    "label_name": meta.get("name", CLASS_DISPLAY.get(key, key)),
                    "mutu": meta.get("mutu", 1),
                    "confidence_text": format_percent(r["confidence"], decimals=1),
                    "created_wib": format_datetime_wib(r["created_at"]),
                    "thumb_url": url_for("main.media_file", kind="thumb", filename=thumb_file) if thumb_file else "",
                    "use_bean_placeholder": not bool(thumb_file),
                    "detail_url": url_for("main.hasil_page", pred_id=r["id"], **{"from": "riwayat"}),
                }
            )

    filters = [{"key": "", "name": "Semua", "active": active_kelas is None}]
    for cls_key in CLASSES:
        filters.append(
            {
                "key": cls_key,
                "name": CLASS_DISPLAY[cls_key],
                "active": active_kelas == cls_key,
            }
        )
    filters.append({"key": "lot", "name": "Lot", "active": is_lot_filter})

    has_more = total_items > len(items)
    return render_template(
        "riwayat.html",
        page_title="Riwayat",
        active_tab="riwayat",
        show_tab_bar=True,
        items=items,
        filters=filters,
        active_kelas=active_kelas,
        is_lot_filter=is_lot_filter,
        active_kelas_name="Lot" if is_lot_filter else (CLASS_DISPLAY.get(active_kelas, "") if active_kelas else ""),
        page=page,
        has_more=has_more,
        total_items=total_items,
    )


@main_bp.get("/riwayat/unduh.csv")
def riwayat_unduh_csv():
    """Mengunduh seluruh Riwayat tersimpan (tanpa pagination) dalam format CSV Excel Indonesia (FR-14.1)."""
    raw_kelas = (request.args.get("kelas") or "").strip().lower()
    is_lot = raw_kelas == "lot"
    active_kelas = raw_kelas if raw_kelas in CLASSES else None

    ts = wib_filename_timestamp()
    filename = f"kopigrade-riwayat-{ts}.csv"

    if is_lot:
        _, card = _load_labels_and_card()
        model_ver = str(card.get("version", "1.0.0-s2"))
        batches = list_saved_batches_for_export()
        csv_text = build_batches_csv(batches, model_version=model_ver)
    else:
        rows = list_saved_for_export(label_key=active_kelas)
        csv_text = build_predictions_csv(rows)

    return make_csv_response(csv_text, filename)


@main_bp.get("/panduan")
@main_bp.get("/about")
@main_bp.get("/team")
def panduan_page():
    """Layar 4: Panduan Penggunaan, Tentang Model CNN, Perbandingan Eksperimen, Sampel, dan Tim."""
    labels, card = _load_labels_and_card()
    metrics = card.get("test_metrics", {})
    acc_pct = format_percent(metrics.get("accuracy", 0.9583), decimals=2)
    macro_f1_str = format_number_id(metrics.get("macro_f1", 0.9581), decimals=4)
    trained_iso = card.get("training", {}).get("trained_at_utc", "")

    # Metrik per kelas dari model_card.json (FR-15.9)
    per_class_raw = metrics.get("per_class", {})
    per_class_rows = []
    for cls_key in CLASSES:
        c_meta = per_class_raw.get(cls_key, {})
        if c_meta:
            per_class_rows.append(
                {
                    "key": cls_key,
                    "name": c_meta.get("name", CLASS_DISPLAY[cls_key]),
                    "precision_str": format_percent(float(c_meta.get("precision", 0.0)), decimals=2),
                    "recall_str": format_percent(float(c_meta.get("recall", 0.0)), decimals=2),
                    "f1_str": format_number_id(float(c_meta.get("f1_score", 0.0)), decimals=4),
                    "support": int(c_meta.get("support", 300)),
                }
            )

    # Perbandingan eksperimen dari model/experiments.json (FR-15.7)
    exp_path = Path(current_app.config.get("EXPERIMENTS_PATH", "model/experiments.json"))
    exp_raw = json.loads(exp_path.read_text(encoding="utf-8")) if exp_path.exists() else []
    experiment_rows = []
    for item in exp_raw:
        params_fmt = f"{int(item['params']):,}".replace(",", ".")
        experiment_rows.append(
            {
                "variant": item["variant"],
                "params_str": params_fmt,
                "augment_str": "Ya" if item.get("augment") else "Tidak",
                "best_epoch": int(item["best_epoch"]),
                "val_acc_str": format_percent(float(item["best_val_acc"]), decimals=2),
                "val_loss_str": format_number_id(float(item["best_val_loss"]), decimals=4),
                "selected": bool(item.get("selected")),
            }
        )

    # Toggle Confusion Matrix (?cm=jumlah|persen) & Kurva (?kurva=banding|s2) (FR-15.6, FR-15.8)
    raw_cm = (request.args.get("cm") or "jumlah").strip().lower()
    active_cm = "persen" if raw_cm == "persen" else "jumlah"
    raw_kurva = (request.args.get("kurva") or "banding").strip().lower()
    active_kurva = "s2" if raw_kurva == "s2" else "banding"

    cm_jumlah_url = url_for("static", filename="reports/confusion_matrix.png")
    cm_persen_url = url_for("static", filename="reports/confusion_matrix_normalized.png")
    cm_toggle_options = [
        {
            "label": "Jumlah",
            "href": url_for("main.panduan_page", cm="jumlah", kurva=active_kurva),
            "active": active_cm == "jumlah",
            "data_view": "jumlah",
            "data_src": cm_jumlah_url,
            "data_alt": "Confusion Matrix jumlah sampel evaluasi test set KopiGrade",
        },
        {
            "label": "Persentase",
            "href": url_for("main.panduan_page", cm="persen", kurva=active_kurva),
            "active": active_cm == "persen",
            "data_view": "persen",
            "data_src": cm_persen_url,
            "data_alt": "Confusion Matrix ternormalisasi persentase evaluasi test set KopiGrade",
        },
    ]

    kurva_banding_url = url_for("static", filename="reports/curves_comparison.png")
    kurva_s2_url = url_for("static", filename="reports/curves_S2.png")
    kurva_toggle_options = [
        {
            "label": "Perbandingan",
            "href": url_for("main.panduan_page", cm=active_cm, kurva="banding"),
            "active": active_kurva == "banding",
            "data_view": "banding",
            "data_src": kurva_banding_url,
            "data_alt": "Kurva perbandingan akurasi dan loss validasi skenario S1, S2, dan S3",
        },
        {
            "label": "Kurva S2",
            "href": url_for("main.panduan_page", cm=active_cm, kurva="s2"),
            "active": active_kurva == "s2",
            "data_view": "s2",
            "data_src": kurva_s2_url,
            "data_alt": "Kurva training dan validasi model terpilih S2",
        },
    ]

    return render_template(
        "panduan.html",
        page_title="Panduan",
        active_tab="panduan",
        show_tab_bar=True,
        labels=labels,
        model_card=card,
        acc_pct=acc_pct,
        macro_f1_str=macro_f1_str,
        trained_wib=format_datetime_wib(trained_iso) if trained_iso else "-",
        team=current_app.config.get("TEAM", []),
        samples=load_samples_manifest(),
        per_class_rows=per_class_rows,
        experiment_rows=experiment_rows,
        active_cm=active_cm,
        active_cm_src=cm_persen_url if active_cm == "persen" else cm_jumlah_url,
        active_cm_alt=cm_toggle_options[1]["data_alt"] if active_cm == "persen" else cm_toggle_options[0]["data_alt"],
        cm_toggle_options=cm_toggle_options,
        active_kurva=active_kurva,
        active_kurva_src=kurva_s2_url if active_kurva == "s2" else kurva_banding_url,
        active_kurva_alt=kurva_toggle_options[1]["data_alt"] if active_kurva == "s2" else kurva_toggle_options[0]["data_alt"],
        kurva_toggle_options=kurva_toggle_options,
    )


@main_bp.get("/media/<kind>/<filename>")
def media_file(kind: str, filename: str):
    """Menyajikan file gambar/thumbnail dari UPLOAD_DIR secara aman (anti path-traversal)."""
    if kind not in ("image", "thumb"):
        abort(404)
    if not MEDIA_FILENAME_RE.match(filename):
        abort(404)
    upload_dir = Path(current_app.config["UPLOAD_DIR"]).resolve()
    target = (upload_dir / filename).resolve()
    if target.parent != upload_dir or not target.is_file():
        abort(404)
    return send_from_directory(str(upload_dir), filename, mimetype="image/jpeg", max_age=86400)
