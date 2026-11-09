"""Menyalin aset sampel test set deterministik (FR-15.1) dan aset grafik laporan Panduan interaktif (FR-15.5) (T8.6)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil
from typing import Any

from src.config import CLASSES, CLASS_DISPLAY, MODEL_DIR, REPORTS_DIR, ROOT_DIR, SEED, SPLIT_CSV


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def export_samples(seed: int = SEED) -> list[dict[str, Any]]:
    """Memilih 2 citra per kelas dari split test secara deterministik (Random(42)) tanpa cherry-pick (FR-15.1)."""
    by_class: dict[str, list[dict[str, str]]] = {cls_key: [] for cls_key in CLASSES}
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "test" and row["label"] in by_class:
                by_class[row["label"]].append(row)

    samples_dir = ROOT_DIR / "app" / "static" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    manifest: list[dict[str, Any]] = []

    for cls_key in CLASSES:
        candidates = sorted(by_class[cls_key], key=lambda item: item["filepath"])
        if len(candidates) < 2:
            raise RuntimeError(f"Split test untuk kelas {cls_key} kurang dari 2 citra.")
        chosen = rng.sample(candidates, 2)
        for idx, entry in enumerate(chosen, start=1):
            src_path = (ROOT_DIR / entry["filepath"]).resolve()
            dst_filename = f"{cls_key}_{idx}.png"
            dst_path = samples_dir / dst_filename
            shutil.copy2(src_path, dst_path)
            sha1_hex = _sha1_file(dst_path)
            if sha1_hex != entry["sha1"]:
                raise ValueError(f"SHA-1 mismatch pada sampel {dst_filename}: {sha1_hex} != {entry['sha1']}")

            manifest.append(
                {
                    "id": f"{cls_key}-{idx}",
                    "key": cls_key,
                    "name": CLASS_DISPLAY[cls_key],
                    "index": idx,
                    "file": dst_filename,
                    "split": "test",
                    "sha1": sha1_hex,
                    "source_filepath": entry["filepath"],
                }
            )

    manifest_path = samples_dir / "samples.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Disimpan {len(manifest)} sampel test set ke {manifest_path}")
    return manifest


def export_reports() -> list[dict[str, Any]]:
    """Menyalin grafik laporan ke app/static/reports/ dan membuat model/experiments.json dari CSV (FR-15.5)."""
    static_reports = ROOT_DIR / "app" / "static" / "reports"
    static_reports.mkdir(parents=True, exist_ok=True)

    report_files = (
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "curves_comparison.png",
        "curves_S2.png",
    )
    for fname in report_files:
        src = REPORTS_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"File laporan tidak ditemukan: {src}")
        shutil.copy2(src, static_reports / fname)

    csv_path = REPORTS_DIR / "experiments_summary.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"File CSV eksperimen tidak ditemukan: {csv_path}")

    experiments: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            variant = row["variant"].strip()
            params = int(row["params"])
            augment = row["augment"].strip().lower() == "true"
            epochs_ran = int(row["epochs_ran"])
            best_epoch = int(row["best_epoch"])
            best_val_acc = float(row["best_val_acc"])
            max_val_acc = float(row["max_val_acc"])
            best_val_loss = float(row["best_val_loss"])
            train_time_sec = float(row["train_time_sec"])

            experiments.append(
                {
                    "variant": variant,
                    "params": params,
                    "augment": augment,
                    "epochs_ran": epochs_ran,
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_acc,
                    "max_val_acc": max_val_acc,
                    "best_val_loss": best_val_loss,
                    "train_time_sec": train_time_sec,
                    "selected": variant == "S2",
                }
            )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    exp_json_path = MODEL_DIR / "experiments.json"
    exp_json_path.write_text(json.dumps(experiments, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Disalin {len(report_files)} grafik ke {static_reports} & disimpan {exp_json_path}")
    return experiments


def main() -> None:
    parser = argparse.ArgumentParser(description="Export aset sampel test set & laporan Panduan KopiGrade")
    parser.add_argument("--samples", action="store_true", help="Export 8 citra sampel test set & samples.json")
    parser.add_argument("--reports", action="store_true", help="Salin grafik laporan & buat model/experiments.json")
    args = parser.parse_args()

    run_both = not (args.samples or args.reports)
    if args.samples or run_both:
        export_samples()
    if args.reports or run_both:
        export_reports()


if __name__ == "__main__":
    main()
