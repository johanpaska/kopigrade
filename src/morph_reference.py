"""Menghitung median & IQR morfologi per kelas dari split train serta membuat reports/morph_audit.png (T8.4 / FR-16.3–16.5)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from app.morphology import analyze, compute_boundary
from src.config import CLASSES, CLASS_DISPLAY, IMG_SIZE, MODEL_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT_DIR, SPLIT_CSV


def _load_train_entries() -> tuple[list[str], list[int]]:
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    paths: list[str] = []
    labels: list[int] = []
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                paths.append(str((ROOT_DIR / row["filepath"]).resolve()))
                labels.append(class_to_idx[row["label"]])
    return paths, labels


METRICS = ("aspect_ratio", "roundness", "brightness", "dark_pct", "area_pct", "uniformity")


def _compute_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "q25": 0.0, "q75": 0.0, "iqr": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median": round(float(med), 3),
        "q25": round(float(q25), 3),
        "q75": round(float(q75), 3),
        "iqr": round(float(q75 - q25), 3),
    }


def generate_morph_reference_and_audit() -> dict[str, Any]:
    """Menjalankan analisis morfologi pada seluruh citra split train dan menyimpan referensi + audit visual."""
    paths, labels = _load_train_entries()
    per_class_records: dict[str, list[dict[str, Any]]] = {cls_key: [] for cls_key in CLASSES}
    audit_samples: dict[str, list[tuple[np.ndarray, np.ndarray, dict[str, Any]]]] = {cls_key: [] for cls_key in CLASSES}

    for path_str, cls_idx in zip(paths, labels):
        cls_key = CLASSES[int(cls_idx)]
        p = Path(path_str)
        # Gunakan citra 128x128 di data/processed jika ada agar jauh lebih cepat
        proc_candidate = PROCESSED_DIR / "train" / cls_key / p.name
        target_path = proc_candidate if proc_candidate.exists() else p

        with Image.open(target_path) as img:
            rgb_img = img.convert("RGB")
            if rgb_img.size != (IMG_SIZE, IMG_SIZE):
                rgb_img = rgb_img.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            need_mask = len(audit_samples[cls_key]) < 6
            res = analyze(rgb_img, return_mask=need_mask)
            if need_mask:
                mask = res.pop("_mask")
                audit_samples[cls_key].append((np.asarray(rgb_img, dtype=np.uint8), mask, res))
            per_class_records[cls_key].append(res)

    classes_summary: dict[str, Any] = {}
    min_reliable_rate = 1.0

    for cls_key in CLASSES:
        recs = per_class_records[cls_key]
        n_total = len(recs)
        rel_recs = [r for r in recs if r["reliable"]]
        n_rel = len(rel_recs)
        rel_rate = (n_rel / n_total) if n_total > 0 else 0.0
        min_reliable_rate = min(min_reliable_rate, rel_rate)

        cls_entry: dict[str, Any] = {
            "name": CLASS_DISPLAY[cls_key],
            "n_train": n_total,
            "n_reliable": n_rel,
            "reliable_rate": round(rel_rate, 4),
        }
        for m in METRICS:
            cls_entry[m] = _compute_stats([float(r[m]) for r in rel_recs])
        classes_summary[cls_key] = cls_entry

    quality_gate_pass = bool(min_reliable_rate >= 0.90)
    payload = {
        "split_used": "train",
        "n_train_total": len(paths),
        "min_reliable_rate": round(min_reliable_rate, 4),
        "quality_gate_threshold": 0.90,
        "quality_gate_pass": quality_gate_pass,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "classes": classes_summary,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_path = MODEL_DIR / "morph_reference.json"
    ref_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Buat reports/morph_audit.png (4 baris kelas x 6 kolom contoh)
    fig, axes = plt.subplots(4, 6, figsize=(15, 10.5), dpi=130)
    fig.suptitle(
        f"Audit Segmentasi Morfologi KopiGrade (Split Train — Min Reliable Rate: {min_reliable_rate * 100:.1f}%)",
        fontsize=13,
        fontweight="bold",
    )

    for row_idx, cls_key in enumerate(CLASSES):
        samples = audit_samples[cls_key]
        for col_idx in range(6):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx >= len(samples):
                continue
            rgb_arr, mask, res = samples[col_idx]
            vis = rgb_arr.copy()
            boundary = compute_boundary(mask)
            # Gambar kontur hijau terang (#1F4D3A / #2ECC71)
            vis[boundary] = [46, 204, 113]
            ax.imshow(vis)
            status_tag = "OK" if res["reliable"] else "LOW"
            title = f"{CLASS_DISPLAY[cls_key]} #{col_idx + 1} ({status_tag})\nAR={res['aspect_ratio']:.2f} R={res['roundness']:.2f} A={res['area_pct']:.0f}%"
            ax.set_title(title, fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    audit_path = REPORTS_DIR / "morph_audit.png"
    fig.savefig(audit_path)
    plt.close(fig)

    print("=== REFERENSI MORFOLOGI SPLIT TRAIN (T8.4 / FR-16.3–16.5) ===")
    for cls_key in CLASSES:
        c = classes_summary[cls_key]
        print(
            f"  - {c['name']:10s}: reliable={c['reliable_rate']*100:5.1f}% ({c['n_reliable']}/{c['n_train']}), "
            f"median AR={c['aspect_ratio']['median']:.2f}, roundness={c['roundness']['median']:.2f}, "
            f"brightness={c['brightness']['median']:.1f}"
        )
    print(f"Gerbang Kualitas (>=90%): {'PASS' if quality_gate_pass else 'FAIL'} (min={min_reliable_rate*100:.2f}%)")
    print(f"Disimpan: {ref_path}")
    print(f"Disimpan: {audit_path}")
    return payload


if __name__ == "__main__":
    generate_morph_reference_and_audit()
