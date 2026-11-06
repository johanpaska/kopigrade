"""Exploratory Data Analysis (EDA) dan visualisasi dataset USK-Coffee (T1.4)."""

from __future__ import annotations

import csv
import json
from collections import Counter
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.config import CLASSES, CLASS_DISPLAY, REPORTS_DIR, ROOT_DIR, SEED, SPLIT_CSV


def load_split_rows() -> list[dict[str, str]]:
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_class_distribution(rows: list[dict[str, str]]) -> None:
    counts: dict[str, Counter[str]] = {c: Counter() for c in CLASSES}
    for r in rows:
        counts[r["label"]][r["split"]] += 1

    splits = ["train", "val", "test"]
    split_labels = ["Train (70%)", "Validation (15%)", "Test (15%)"]
    colors = ["#1f4d3a", "#4b5a12", "#7a4b0b"]

    x = np.arange(len(CLASSES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    for idx, (sp, sp_label, col) in enumerate(zip(splits, split_labels, colors)):
        vals = [counts[c][sp] for c in CLASSES]
        rects = ax.bar(x + (idx - 1) * width, vals, width, label=sp_label, color=col, edgecolor="white")
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_title("Distribusi Citra per Kelas dan Split (USK-Coffee)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Kelas Mutu Biji Kopi Arabika", fontsize=11)
    ax.set_ylabel("Jumlah Citra", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{CLASS_DISPLAY[c]}\n(Mutu {i+1})" for i, c in enumerate(CLASSES)], fontsize=10)
    ax.set_ylim(0, 1650)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)
    fig.tight_layout()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "class_distribution.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {out.relative_to(ROOT_DIR)}")


def plot_sample_grid(rows: list[dict[str, str]], cols: int = 6) -> None:
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(CLASSES), cols, figsize=(cols * 2.0, len(CLASSES) * 2.1), dpi=160)
    fig.suptitle("Contoh Citra per Kelas Mutu (Train Split, 128×128)", fontsize=14, fontweight="bold", y=0.99)

    for row_idx, cls in enumerate(CLASSES):
        cls_rows = [r for r in rows if r["label"] == cls and r["split"] == "train"]
        chosen_idx = rng.choice(len(cls_rows), size=min(cols, len(cls_rows)), replace=False)
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            rec = cls_rows[int(chosen_idx[col_idx])]
            img = Image.open(ROOT_DIR / rec["filepath"])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(
                    f"{CLASS_DISPLAY[cls]}\n(Mutu {row_idx+1})",
                    fontsize=10,
                    fontweight="bold",
                    rotation=0,
                    labelpad=42,
                    va="center",
                )
            ax.set_title(Path_stem(rec["filepath"]), fontsize=7, color="#5a615c")

    fig.tight_layout(rect=(0.06, 0.0, 1.0, 0.96))
    out = REPORTS_DIR / "sample_grid.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {out.relative_to(ROOT_DIR)}")


def Path_stem(rel_path: str) -> str:
    return rel_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]


def compute_rgb_stats(rows: list[dict[str, str]]) -> dict[str, Any]:
    stats: dict[str, Any] = {}
    rng = np.random.default_rng(SEED)

    for cls in CLASSES:
        cls_rows = [r for r in rows if r["label"] == cls and r["split"] == "train"]
        # Gunakan seluruh data train kelas tersebut untuk akurasi statistik penuh
        sum_rgb = np.zeros(3, dtype=np.float64)
        sum_sq_rgb = np.zeros(3, dtype=np.float64)
        n_pixels = 0

        for r in cls_rows:
            with Image.open(ROOT_DIR / r["filepath"]) as img:
                arr = np.asarray(img, dtype=np.float64) / 255.0
            flat = arr.reshape(-1, 3)
            sum_rgb += flat.sum(axis=0)
            sum_sq_rgb += (flat ** 2).sum(axis=0)
            n_pixels += flat.shape[0]

        mean = sum_rgb / n_pixels
        var = (sum_sq_rgb / n_pixels) - (mean ** 2)
        std = np.sqrt(np.maximum(var, 0.0))

        stats[cls] = {
            "train_count": len(cls_rows),
            "mean_rgb": [round(float(x), 4) for x in mean],
            "std_rgb": [round(float(x), 4) for x in std],
        }

    out = REPORTS_DIR / "dataset_stats.json"
    out.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Disimpan: {out.relative_to(ROOT_DIR)}")
    return stats


def main() -> None:
    rows = load_split_rows()
    plot_class_distribution(rows)
    plot_sample_grid(rows)
    stats = compute_rgb_stats(rows)
    print("=== STATISTIK RGB TRAIN PER KELAS ===")
    for cls, st in stats.items():
        print(f"  {cls:<12}: mean={st['mean_rgb']}, std={st['std_rgb']}")


if __name__ == "__main__":
    main()
