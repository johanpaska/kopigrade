"""Modul audit kualitas data (T1.2), preprocessing citra (T1.3), dan pembagian split stratified (T1.3)."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import (
    CLASSES,
    IMG_SIZE,
    PROCESSED_DIR,
    RAW_DIR,
    REJECTED_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    SPLIT,
    SPLIT_CSV,
)
from src.preprocess import load_image, to_model_image


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _move_to_rejected(path: Path, reason: str, cls_name: str) -> Path:
    dest_dir = REJECTED_DIR / reason
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{cls_name}__{path.name}"
    counter = 1
    while dest.exists():
        dest = dest_dir / f"{cls_name}__{path.stem}_{counter}{path.suffix}"
        counter += 1
    shutil.move(str(path), str(dest))
    return dest


def audit() -> dict[str, Any]:
    """Menjalankan audit kualitas dataset raw (T1.2) dan menyimpan reports/dataset_audit.json."""
    counts_before: dict[str, int] = {}
    corrupt_files: list[dict[str, str]] = []
    formats: Counter[str] = Counter()
    modes: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()
    hash_map: dict[str, list[tuple[str, Path]]] = defaultdict(list)

    for cls in CLASSES:
        cls_dir = RAW_DIR / cls
        files = sorted([p for p in cls_dir.iterdir() if p.is_file()]) if cls_dir.exists() else []
        counts_before[cls] = len(files)

        for fpath in files:
            try:
                with Image.open(fpath) as img:
                    img.verify()
                with Image.open(fpath) as img2:
                    fmt = img2.format or "UNKNOWN"
                    mode = img2.mode
                    w, h = img2.size
                    img2.load()
                formats[fmt] += 1
                modes[mode] += 1
                resolutions[f"{w}x{h}"] += 1
                digest = _sha1_file(fpath)
                hash_map[digest].append((cls, fpath))
            except Exception as exc:
                corrupt_files.append({"class": cls, "file": fpath.name, "error": str(exc)})
                _move_to_rejected(fpath, "corrupt", cls)

    within_class_dups: list[dict[str, Any]] = []
    cross_class_dups: list[dict[str, Any]] = []

    for digest, items in hash_map.items():
        if len(items) <= 1:
            continue
        classes_involved = sorted({c for c, _ in items})
        if len(classes_involved) > 1:
            # Duplikat lintas kelas: label ambigu -> keluarkan semua salinan
            moved = []
            for c, p in items:
                if p.exists():
                    _move_to_rejected(p, "cross_class_dup", c)
                    moved.append(f"{c}/{p.name}")
            cross_class_dups.append({"sha1": digest, "classes": classes_involved, "removed": moved})
        else:
            # Duplikat dalam kelas yang sama: sisakan 1, pindahkan sisanya
            c0, keep_path = items[0]
            moved = []
            for c, p in items[1:]:
                if p.exists():
                    _move_to_rejected(p, "within_class_dup", c)
                    moved.append(f"{c}/{p.name}")
            within_class_dups.append(
                {"sha1": digest, "class": c0, "kept": keep_path.name, "removed": moved}
            )

    counts_after: dict[str, int] = {}
    for cls in CLASSES:
        cls_dir = RAW_DIR / cls
        counts_after[cls] = (
            len([p for p in cls_dir.iterdir() if p.is_file()]) if cls_dir.exists() else 0
        )

    report: dict[str, Any] = {
        "counts_before": counts_before,
        "total_before": sum(counts_before.values()),
        "counts_after": counts_after,
        "total_after": sum(counts_after.values()),
        "corrupt_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "within_class_duplicate_groups": len(within_class_dups),
        "within_class_duplicates_removed": sum(len(d["removed"]) for d in within_class_dups),
        "within_class_duplicates": within_class_dups,
        "cross_class_duplicate_groups": len(cross_class_dups),
        "cross_class_duplicates_removed": sum(len(d["removed"]) for d in cross_class_dups),
        "cross_class_duplicates": cross_class_dups,
        "formats": dict(formats),
        "color_modes": dict(modes),
        "resolutions": dict(resolutions),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = REPORTS_DIR / "dataset_audit.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== RINGKASAN AUDIT DATASET (T1.2) ===")
    print(f"{'Kelas':<12} {'Sebelum':>10} {'Sesudah':>10}")
    print("-" * 34)
    for cls in CLASSES:
        print(f"{cls:<12} {counts_before[cls]:>10} {counts_after[cls]:>10}")
    print("-" * 34)
    print(f"{'TOTAL':<12} {report['total_before']:>10} {report['total_after']:>10}")
    print(f"Korup dipindahkan           : {report['corrupt_count']}")
    print(f"Duplikat dalam kelas dihapus: {report['within_class_duplicates_removed']}")
    print(f"Duplikat lintas kelas dihapus: {report['cross_class_duplicates_removed']}")
    print(f"Resolusi                    : {dict(resolutions)}")
    print(f"Mode warna                  : {dict(modes)}")
    print(f"Laporan disimpan di         : {out_file.relative_to(ROOT_DIR)}")
    return report


def process() -> dict[str, int]:
    """Memproses seluruh citra raw valid menjadi 128x128 RGB PNG di data/processed/ (T1.3)."""
    counts: dict[str, int] = {}
    seen_sha1: dict[str, tuple[str, Path]] = {}
    dup_after_resize = 0

    for cls in CLASSES:
        in_dir = RAW_DIR / cls
        out_dir = PROCESSED_DIR / cls
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        files = sorted([p for p in in_dir.iterdir() if p.is_file()])
        kept = 0
        for fpath in files:
            img = load_image(fpath)
            img_128 = to_model_image(img, size=IMG_SIZE)
            out_path = out_dir / f"{fpath.stem}.png"
            img_128.save(out_path, format="PNG", compress_level=1)
            digest = _sha1_file(out_path)
            if digest in seen_sha1:
                prev_cls, prev_path = seen_sha1[digest]
                out_path.unlink()
                dup_after_resize += 1
                if prev_cls != cls and prev_path.exists():
                    # Hapus juga yang sebelumnya jika lintas kelas
                    prev_path.unlink()
                    counts[prev_cls] -= 1
                continue
            seen_sha1[digest] = (cls, out_path)
            kept += 1
        counts[cls] = kept

    print("=== RINGKASAN PREPROCESSING 128x128 PNG (T1.3) ===")
    for cls in CLASSES:
        print(f"  {cls:<12}: {counts[cls]} citra")
    print(f"  Total       : {sum(counts.values())} citra (duplikat pasca-resize: {dup_after_resize})")
    return counts


def split() -> list[dict[str, str]]:
    """Membagi data processed secara stratified 70/15/15 dan menulis data/splits/split.csv (T1.3)."""
    records: list[dict[str, str]] = []
    for cls in CLASSES:
        cls_dir = PROCESSED_DIR / cls
        for fpath in sorted(cls_dir.glob("*.png")):
            rel_path = fpath.relative_to(ROOT_DIR).as_posix()
            records.append(
                {
                    "filepath": rel_path,
                    "label": cls,
                    "sha1": _sha1_file(fpath),
                }
            )

    labels = [r["label"] for r in records]
    val_test_ratio = SPLIT["val"] + SPLIT["test"]
    test_Share_of_temp = SPLIT["test"] / val_test_ratio

    train_recs, temp_recs = train_test_split(
        records,
        test_size=val_test_ratio,
        random_state=SEED,
        stratify=labels,
    )
    temp_labels = [r["label"] for r in temp_recs]
    val_recs, test_recs = train_test_split(
        temp_recs,
        test_size=test_Share_of_temp,
        random_state=SEED,
        stratify=temp_labels,
    )

    final_rows: list[dict[str, str]] = []
    for split_name, subset in [("train", train_recs), ("val", val_recs), ("test", test_recs)]:
        for r in subset:
            final_rows.append(
                {
                    "filepath": r["filepath"],
                    "label": r["label"],
                    "split": split_name,
                    "sha1": r["sha1"],
                }
            )

    # Urutkan deterministik berdasarkan split lalu filepath
    split_order = {"train": 0, "val": 1, "test": 2}
    final_rows.sort(key=lambda r: (split_order[r["split"]], r["filepath"]))

    # Cek kebocoran SHA-1 lintas split
    split_hashes: dict[str, set[str]] = {
        "train": {r["sha1"] for r in final_rows if r["split"] == "train"},
        "val": {r["sha1"] for r in final_rows if r["split"] == "val"},
        "test": {r["sha1"] for r in final_rows if r["split"] == "test"},
    }
    leak_tv = len(split_hashes["train"] & split_hashes["val"])
    leak_tt = len(split_hashes["train"] & split_hashes["test"])
    leak_vt = len(split_hashes["val"] & split_hashes["test"])
    if leak_tv or leak_tt or leak_vt:
        raise RuntimeError(
            f"Kebocoran data terdeteksi! train-val={leak_tv}, train-test={leak_tt}, val-test={leak_vt}"
        )

    SPLIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "label", "split", "sha1"])
        writer.writeheader()
        writer.writerows(final_rows)

    # Cetak tabel kelas x split
    table: dict[str, Counter[str]] = {c: Counter() for c in CLASSES}
    for r in final_rows:
        table[r["label"]][r["split"]] += 1

    print("=== TABEL DISTRIBUSI SPLIT STRATIFIED (T1.3) ===")
    print(f"{'Kelas':<12} {'Train':>8} {'Val':>8} {'Test':>8} {'Total':>8}")
    print("-" * 48)
    for cls in CLASSES:
        tr, va, te = table[cls]["train"], table[cls]["val"], table[cls]["test"]
        tot = tr + va + te
        print(f"{cls:<12} {tr:>8} {va:>8} {te:>8} {tot:>8}")
    print("-" * 48)
    tot_tr = sum(table[c]["train"] for c in CLASSES)
    tot_va = sum(table[c]["val"] for c in CLASSES)
    tot_te = sum(table[c]["test"] for c in CLASSES)
    tot_all = tot_tr + tot_va + tot_te
    print(f"{'TOTAL':<12} {tot_tr:>8} {tot_va:>8} {tot_te:>8} {tot_all:>8}")
    print(
        f"Proporsi    : train={tot_tr/tot_all:.2%}, val={tot_va/tot_all:.2%}, test={tot_te/tot_all:.2%}"
    )
    print(f"Kebocoran SHA-1 lintas split: {leak_tv + leak_tt + leak_vt}")
    print(f"File split disimpan di      : {SPLIT_CSV.relative_to(ROOT_DIR)}")
    return final_rows


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    cmd = args[0] if args else "all"
    if cmd == "audit":
        audit()
    elif cmd == "process":
        process()
    elif cmd == "split":
        split()
    elif cmd == "all":
        audit()
        process()
        split()
    else:
        raise SystemExit(f"Perintah tidak dikenal: {cmd}. Gunakan: audit | process | split | all")


if __name__ == "__main__":
    main()
