"""Export model CNN terpilih ke .keras & .tflite, pembuatan metadata model, dan uji paritas (T2.7)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from typing import Any

# Paksa backend TensorFlow agar konversi TFLiteConverter berjalan langsung dari keras.Model
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import tensorflow as tf

from src.config import (
    CLASSES,
    CLASS_METADATA,
    EXPERIMENTS_DIR,
    IMG_SIZE,
    MODEL_DIR,
    REPORTS_DIR,
    ROOT_DIR,
    SPLIT_CSV,
)
from src.data import load_split_entries
from src.preprocess import preprocess


def _split_counts() -> dict[str, int]:
    counts: Counter[str] = Counter()
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            counts[row["split"]] += 1
    return {
        "train": counts["train"],
        "val": counts["val"],
        "test": counts["test"],
        "total": sum(counts.values()),
    }


def export_production_model(variant: str = "S2", verify: bool = True) -> dict[str, Any]:
    """Menyalin model .keras terpilih, mengonversi ke .tflite, membuat labels.json & model_card.json, dan menguji paritas."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    src_keras = EXPERIMENTS_DIR / variant / "best.keras"
    if not src_keras.exists():
        raise FileNotFoundError(f"Model eksperimen tidak ditemukan: {src_keras}")

    dst_keras = MODEL_DIR / "coffee_cnn.keras"
    dst_tflite = MODEL_DIR / "coffee_cnn.tflite"
    labels_json = MODEL_DIR / "labels.json"
    model_card_json = MODEL_DIR / "model_card.json"

    shutil.copy2(src_keras, dst_keras)
    print(f"Disalin: {dst_keras.relative_to(ROOT_DIR)} ({dst_keras.stat().st_size:,} byte)")

    # Muat model di backend TensorFlow dan konversi ke TFLite float32 melalui SavedModel resmi Keras 3
    model = keras.models.load_model(dst_keras)
    with tempfile.TemporaryDirectory() as tmpdir:
        model.export(tmpdir)
        converter = tf.lite.TFLiteConverter.from_saved_model(tmpdir)
        tflite_bytes = converter.convert()
    dst_tflite.write_bytes(tflite_bytes)
    print(f"Dikonversi: {dst_tflite.relative_to(ROOT_DIR)} ({len(tflite_bytes):,} byte / {len(tflite_bytes)/1048576:.2f} MB)")

    # Tulis model/labels.json
    labels_list = [CLASS_METADATA[c] for c in CLASSES]
    labels_json.write_text(json.dumps(labels_list, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Disimpan: {labels_json.relative_to(ROOT_DIR)}")

    # Salin confusion_matrix.png ke app/static/reports/
    cm_src = REPORTS_DIR / "confusion_matrix.png"
    cm_dst_dir = ROOT_DIR / "app" / "static" / "reports"
    cm_dst_dir.mkdir(parents=True, exist_ok=True)
    if cm_src.exists():
        shutil.copy2(cm_src, cm_dst_dir / "confusion_matrix.png")
        print(f"Disalin: app/static/reports/confusion_matrix.png")

    # Tulis model/model_card.json
    exp_cfg = json.loads((EXPERIMENTS_DIR / variant / "config.json").read_text(encoding="utf-8"))
    test_metrics = json.loads((REPORTS_DIR / "test_metrics.json").read_text(encoding="utf-8"))

    model_card: dict[str, Any] = {
        "model_name": "KopiGrade Custom CNN",
        "version": f"1.0.0-{variant.lower()}",
        "variant": variant,
        "architecture_name": exp_cfg["architecture_name"],
        "pretrained": False,
        "weights_initialization": exp_cfg["weights_init"],
        "input_size": [IMG_SIZE, IMG_SIZE, 3],
        "classes": CLASSES,
        "total_params": exp_cfg["total_params"],
        "trainable_params": exp_cfg["trainable_params"],
        "keras_size_bytes": dst_keras.stat().st_size,
        "tflite_size_bytes": dst_tflite.stat().st_size,
        "tflite_size_mb": round(dst_tflite.stat().st_size / (1024 * 1024), 2),
        "dataset": {
            "name": "USK-Coffee Dataset (Multi-class Green Arabica Coffee Bean Dataset)",
            "splits": _split_counts(),
            "resolution_original": "256x256 RGB",
            "resolution_model": "128x128 RGB",
        },
        "training": {
            "best_epoch": exp_cfg["best_epoch_by_val_loss"],
            "epochs_ran": exp_cfg["epochs_ran"],
            "batch_size": exp_cfg["batch_size"],
            "initial_learning_rate": exp_cfg["learning_rate"],
            "augment": exp_cfg["augment"],
            "best_val_accuracy": exp_cfg["val_acc_at_best_loss"],
            "best_val_loss": exp_cfg["best_val_loss"],
            "trained_at_utc": exp_cfg["timestamp_utc"],
            "tensorflow_version": tf.__version__,
            "keras_version": keras.__version__,
        },
        "test_metrics": {
            "n_test": test_metrics["n_test"],
            "accuracy": test_metrics["accuracy"],
            "macro_precision": test_metrics["macro_precision"],
            "macro_recall": test_metrics["macro_recall"],
            "macro_f1": test_metrics["macro_f1"],
            "per_class": test_metrics["per_class"],
            "status": test_metrics["targets"]["status"],
        },
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    model_card_json.write_text(json.dumps(model_card, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Disimpan: {model_card_json.relative_to(ROOT_DIR)}")

    parity_result: dict[str, Any] = {}
    if verify:
        parity_result = verify_parity(model, dst_tflite)
    return parity_result


def verify_parity(keras_model: keras.Model, tflite_path: os.PathLike[str]) -> dict[str, Any]:
    """Menguji kesamaan output antara model Keras dan TFLite di seluruh test set (1.200 citra)."""
    paths, y_true = load_split_entries("test")
    n_test = len(paths)

    # Muat seluruh test set menggunakan fungsi preprocess resmi
    batches = [preprocess(p) for p in paths]
    x_all = np.concatenate(batches, axis=0)

    keras_probs = keras_model.predict(x_all, batch_size=64, verbose=0)

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    tflite_probs_list: list[np.ndarray] = []
    for i in range(n_test):
        sample = x_all[i : i + 1]
        interpreter.set_tensor(input_details["index"], sample)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])
        tflite_probs_list.append(out[0])

    tflite_probs = np.stack(tflite_probs_list, axis=0)

    keras_argmax = np.argmax(keras_probs, axis=1)
    tflite_argmax = np.argmax(tflite_probs, axis=1)
    agreement = float(np.mean(keras_argmax == tflite_argmax))
    max_abs_diff = float(np.max(np.abs(keras_probs - tflite_probs)))
    mean_abs_diff = float(np.mean(np.abs(keras_probs - tflite_probs)))

    y_arr = np.asarray(y_true, dtype=np.int64)
    keras_acc = float(np.mean(keras_argmax == y_arr))
    tflite_acc = float(np.mean(tflite_argmax == y_arr))

    passed = (agreement >= 0.995) and (max_abs_diff < 1e-3) and (tflite_path.stat().st_size <= 10 * 1024 * 1024)
    parity: dict[str, Any] = {
        "n_test": n_test,
        "argmax_agreement": round(agreement, 6),
        "max_probability_abs_diff": max_abs_diff,
        "mean_probability_abs_diff": mean_abs_diff,
        "keras_test_accuracy": round(keras_acc, 4),
        "tflite_test_accuracy": round(tflite_acc, 4),
        "tflite_size_bytes": tflite_path.stat().st_size,
        "status": "PASS" if passed else "FAIL",
    }

    parity_file = REPORTS_DIR / "export_parity.json"
    parity_file.write_text(json.dumps(parity, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== UJI PARITAS KERAS vs TFLITE PADA TEST SET (T2.7) ===")
    print(f"Jumlah sampel test     : {n_test}")
    print(f"Kesepakatan argmax     : {agreement*100:.2f}% (Target >= 99,5%)")
    print(f"Selisih prob maksimum  : {max_abs_diff:.6e} (Target < 1e-3)")
    print(f"Akurasi test Keras     : {keras_acc*100:.2f}%")
    print(f"Akurasi test TFLite    : {tflite_acc*100:.2f}%")
    print(f"Ukuran file TFLite     : {tflite_path.stat().st_size/1048576:.2f} MB (Target <= 10 MB)")
    print(f"Status Paritas         : {parity['status']}")
    if not passed:
        raise RuntimeError(f"Uji paritas gagal: {parity}")
    return parity


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model CNN ke produksi dan verifikasi paritas TFLite")
    parser.add_argument("--variant", default="S2", help="Varian model terpilih")
    parser.add_argument("--verify", action="store_true", help="Jalankan verifikasi paritas pada test set")
    args = parser.parse_args()
    export_production_model(variant=args.variant, verify=True if args.verify else True)


if __name__ == "__main__":
    main()
