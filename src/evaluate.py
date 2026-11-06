"""Visualisasi kurva training (T2.5) dan evaluasi final model CNN pada test set (T2.6)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from typing import Any

# Gunakan backend GPU PyTorch jika tersedia untuk mempercepat inferensi batch test set
if "KERAS_BACKEND" not in os.environ:
    try:
        import torch
        if torch.cuda.is_available():
            os.environ["KERAS_BACKEND"] = "torch"
    except Exception:
        pass

import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_recall_fscore_support

from src.config import (
    CLASSES,
    CLASS_DISPLAY,
    EXPERIMENTS_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SPLIT_CSV,
)
from src.data import load_split_entries, make_dataset


def _read_history(variant: str) -> list[dict[str, float]]:
    hist_path = EXPERIMENTS_DIR / variant / "history.csv"
    with hist_path.open("r", encoding="utf-8") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def _read_config(variant: str) -> dict[str, Any]:
    cfg_path = EXPERIMENTS_DIR / variant / "config.json"
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def plot_history(variants: list[str] | None = None) -> None:
    """Membuat kurva accuracy & loss per skenario (curves_<V>.png) serta perbandingan (curves_comparison.png) (T2.5)."""
    if variants is None:
        variants = ["S1", "S2", "S3"]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    all_histories: dict[str, list[dict[str, float]]] = {}
    all_configs: dict[str, dict[str, Any]] = {}

    for v in variants:
        hist_file = EXPERIMENTS_DIR / v / "history.csv"
        if not hist_file.exists():
            continue
        rows = _read_history(v)
        cfg = _read_config(v)
        all_histories[v] = rows
        all_configs[v] = cfg

        epochs = [int(r["epoch"]) + 1 for r in rows]
        acc = [r["accuracy"] * 100 for r in rows]
        val_acc = [r["val_accuracy"] * 100 for r in rows]
        loss = [r["loss"] for r in rows]
        val_loss = [r["val_loss"] for r in rows]
        best_ep = int(cfg["best_epoch_by_val_loss"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=160)
        fig.suptitle(
            f"Kurva Pelatihan Skenario {v} (Best Epoch = {best_ep}, Val Acc = {cfg['val_acc_at_best_loss']*100:.2f}%)",
            fontsize=13,
            fontweight="bold",
        )

        # Subplot 1: Accuracy
        ax1.plot(epochs, acc, label="Train Accuracy", color="#1f4d3a", linewidth=2)
        ax1.plot(epochs, val_acc, label="Validation Accuracy", color="#d97706", linewidth=2)
        ax1.axvline(best_ep, color="#8a2c16", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_ep})")
        ax1.set_title("Akurasi per Epoch", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Akurasi (%)")
        ax1.grid(True, linestyle="--", alpha=0.4)
        ax1.legend(loc="lower right")

        # Subplot 2: Loss
        ax2.plot(epochs, loss, label="Train Loss", color="#1f4d3a", linewidth=2)
        ax2.plot(epochs, val_loss, label="Validation Loss", color="#d97706", linewidth=2)
        ax2.axvline(best_ep, color="#8a2c16", linestyle="--", linewidth=1.3, label=f"Best Epoch ({best_ep})")
        ax2.set_title("Loss (Categorical Cross-Entropy) per Epoch", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend(loc="upper right")

        fig.tight_layout()
        out_path = REPORTS_DIR / f"curves_{v}.png"
        fig.savefig(out_path, dpi=160)
        plt.close(fig)
        print(f"Disimpan: {out_path.relative_to(ROOT_DIR)}")

    if all_histories:
        fig, ax = plt.subplots(figsize=(8.5, 5), dpi=160)
        palette = {"S1": "#8a2c16", "S2": "#1f4d3a", "S3": "#7a4b0b"}
        for v, rows in all_histories.items():
            epochs = [int(r["epoch"]) + 1 for r in rows]
            val_acc = [r["val_accuracy"] * 100 for r in rows]
            cfg = all_configs[v]
            best_ep = int(cfg["best_epoch_by_val_loss"])
            best_acc = cfg["val_acc_at_best_loss"] * 100
            col = palette.get(v, "#1b1f1c")
            ax.plot(
                epochs,
                val_acc,
                label=f"{v} (Best Val Acc: {best_acc:.2f}% @ Ep {best_ep})",
                color=col,
                linewidth=2.2,
            )
            ax.scatter([best_ep], [best_acc], color=col, s=55, zorder=5)

        ax.axhline(85.0, color="#5a615c", linestyle=":", linewidth=1.2, label="Target PRD (85,0%)")
        ax.set_title("Perbandingan Validation Accuracy Antar Skenario (S1 vs S2 vs S3)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Accuracy (%)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")
        fig.tight_layout()
        comp_path = REPORTS_DIR / "curves_comparison.png"
        fig.savefig(comp_path, dpi=160)
        plt.close(fig)
        print(f"Disimpan: {comp_path.relative_to(ROOT_DIR)}")


def _predict_test_set(variant: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    model_path = EXPERIMENTS_DIR / variant / "best.keras"
    model = keras.models.load_model(model_path)
    ds_test = make_dataset("test", batch_size=32, augment=False, shuffle=False)
    paths, y_true_list = load_split_entries("test")
    y_true = np.asarray(y_true_list, dtype=np.int64)
    probs = model.predict(ds_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    return y_true, y_pred, probs, paths


def evaluate_test(selected_variant: str = "S2") -> dict[str, Any]:
    """Mengevaluasi model terpilih pada test set dan menghasilkan seluruh artefak T2.6."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, probs, paths = _predict_test_set(selected_variant)

    display_names = [CLASS_DISPLAY[c] for c in CLASSES]
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_norm = cm.astype(np.float64) / cm.sum(axis=1, keepdims=True)

    # 1. Confusion matrix gabungan (jumlah absolut + persentase baris)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.8, 5.8), dpi=160)
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Greens",
        xticklabels=display_names,
        yticklabels=display_names,
        cbar=True,
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title(f"Confusion Matrix Model CNN Kustom ({selected_variant}) pada Test Set (n={len(y_true)})", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Kelas Prediksi", fontsize=10, fontweight="bold")
    ax.set_ylabel("Kelas Aktual (Ground Truth)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {cm_path.relative_to(ROOT_DIR)}")

    # 2. Confusion matrix normalized
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=160)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2%",
        cmap="Greens",
        xticklabels=display_names,
        yticklabels=display_names,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
        annot_kws={"size": 10, "weight": "bold"},
    )
    ax.set_title(f"Normalized Confusion Matrix ({selected_variant}) pada Test Set", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Kelas Prediksi", fontsize=10, fontweight="bold")
    ax.set_ylabel("Kelas Aktual (Ground Truth)", fontsize=10, fontweight="bold")
    fig.tight_layout()
    cm_norm_path = REPORTS_DIR / "confusion_matrix_normalized.png"
    fig.savefig(cm_norm_path, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {cm_norm_path.relative_to(ROOT_DIR)}")

    # 3. Classification report & metrics
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(CLASSES))))
    acc = float(np.mean(y_true == y_pred))
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_key in enumerate(CLASSES):
        per_class[cls_key] = {
            "name": CLASS_DISPLAY[cls_key],
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
            "support": int(sup[idx]),
        }

    target_acc_ok = acc >= 0.85
    target_macro_f1_ok = macro_f1 >= 0.85
    target_per_class_ok = all(float(f1[i]) >= 0.80 for i in range(len(CLASSES)))
    overall_status = "PASS" if (target_acc_ok and target_macro_f1_ok and target_per_class_ok) else "FAIL"

    # Evaluasi tabel perbandingan S1, S2, S3 untuk dokumentasi laporan (tanpa mengubah pilihan model)
    comparison_test: list[dict[str, Any]] = []
    for v in ["S1", "S2", "S3"]:
        if not (EXPERIMENTS_DIR / v / "best.keras").exists():
            continue
        cfg_v = _read_config(v)
        if v == selected_variant:
            v_acc, v_mf1 = acc, macro_f1
        else:
            yt_v, yp_v, _, _ = _predict_test_set(v)
            v_acc = float(np.mean(yt_v == yp_v))
            v_mf1 = float(f1_score(yt_v, yp_v, average="macro"))
        comparison_test.append(
            {
                "variant": v,
                "params": cfg_v["total_params"],
                "augment": cfg_v["augment"],
                "best_val_acc": round(float(cfg_v["val_acc_at_best_loss"]), 4),
                "test_accuracy": round(v_acc, 4),
                "test_macro_f1": round(v_mf1, 4),
                "selected": v == selected_variant,
            }
        )

    report_dict: dict[str, Any] = {
        "model_variant": selected_variant,
        "n_test": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "targets": {
            "accuracy_gte_0.85": target_acc_ok,
            "macro_f1_gte_0.85": target_macro_f1_ok,
            "per_class_f1_gte_0.80": target_per_class_ok,
            "status": overall_status,
        },
        "scenarios_comparison": comparison_test,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    (REPORTS_DIR / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (REPORTS_DIR / "test_metrics.json").write_text(
        json.dumps(report_dict, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Buat classification_report.md
    md_lines = [
        f"# Laporan Evaluasi Test Set — Model CNN Kustom ({selected_variant})",
        "",
        f"- **Status Target PRD:** **{overall_status}**",
        f"- **Test Accuracy:** **{acc*100:.2f}%** (Target ≥ 85,0%)",
        f"- **Macro Precision:** **{macro_prec:.4f}**",
        f"- **Macro Recall:** **{macro_rec:.4f}**",
        f"- **Macro F1-Score:** **{macro_f1:.4f}** (Target ≥ 0,85)",
        f"- **Jumlah Sampel Test:** {len(y_true)} citra",
        "",
        "## Metrik per Kelas",
        "",
        "| Kelas | Mutu | Precision | Recall | F1-Score | Support | Status (F1 ≥ 0,80) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for idx, cls_key in enumerate(CLASSES):
        c = per_class[cls_key]
        st = "PASS" if float(c["f1_score"]) >= 0.80 else "FAIL"
        md_lines.append(
            f"| **{c['name']}** | Mutu {idx+1} | {c['precision']:.4f} | {c['recall']:.4f} | "
            f"**{c['f1_score']:.4f}** | {c['support']} | {st} |"
        )
    md_lines.extend(
        [
            f"| **Macro Avg** | - | {macro_prec:.4f} | {macro_rec:.4f} | **{macro_f1:.4f}** | {len(y_true)} | {overall_status} |",
            "",
            "## Perbandingan Skenario Eksperimen (S1 vs S2 vs S3)",
            "",
            "| Skenario | Parameter | Augmentasi | Val Accuracy | Test Accuracy | Test Macro F1 | Keterangan |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for row in comparison_test:
        ket = "**Model Terpilih**" if row["selected"] else "Pembanding"
        md_lines.append(
            f"| **{row['variant']}** | {row['params']:,} | {row['augment']} | "
            f"{row['best_val_acc']*100:.2f}% | {row['test_accuracy']*100:.2f}% | {row['test_macro_f1']:.4f} | {ket} |"
        )

    (REPORTS_DIR / "classification_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Disimpan: reports/classification_report.json, reports/classification_report.md, reports/test_metrics.json")

    # 4. Misclassified grid (maks 16 contoh salah prediksi)
    mis_indices = np.where(y_true != y_pred)[0]
    n_show = min(16, len(mis_indices))
    fig, axes = plt.subplots(4, 4, figsize=(9.5, 9.5), dpi=160)
    fig.suptitle(
        f"Contoh Salah Prediksi pada Test Set ({selected_variant}: total salah {len(mis_indices)} dari {len(y_true)} citra)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    for idx_plot, ax in enumerate(axes.flat):
        if idx_plot < n_show:
            sample_i = int(mis_indices[idx_plot])
            img = Image.open(paths[sample_i])
            true_name = CLASS_DISPLAY[CLASSES[int(y_true[sample_i])]]
            pred_idx = int(y_pred[sample_i])
            pred_name = CLASS_DISPLAY[CLASSES[pred_idx]]
            conf_pct = float(probs[sample_i, pred_idx]) * 100.0
            ax.imshow(img)
            ax.set_title(f"{true_name} → {pred_name} ({conf_pct:.1f}%)", fontsize=8.5, color="#8a2c16", fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    mis_path = REPORTS_DIR / "misclassified_grid.png"
    fig.savefig(mis_path, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {mis_path.relative_to(ROOT_DIR)}")

    print("\n=== RINGKASAN EVALUASI TEST SET (T2.6) ===")
    print(classification_report(y_true, y_pred, target_names=display_names, digits=4))
    print(f"Accuracy    : {acc*100:.2f}% (Target >= 85%)")
    print(f"Macro F1    : {macro_f1:.4f} (Target >= 0.85)")
    print(f"Status PRD  : {overall_status}")
    return report_dict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi model CNN KopiGrade (T2.5 & T2.6)")
    parser.add_argument("--variant", default="S2", help="Varian model terpilih untuk dievaluasi pada test set")
    parser.add_argument("--curves-only", action="store_true", help="Hanya buat kurva training T2.5")
    args = parser.parse_args()

    plot_history(["S1", "S2", "S3"])
    if not args.curves_only:
        evaluate_test(args.variant)


if __name__ == "__main__":
    main()
