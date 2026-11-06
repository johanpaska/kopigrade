"""Script pelatihan model CNN kustom KopiGrade (T2.3 & T2.4)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from typing import Any

# Gunakan backend GPU PyTorch secara otomatis jika CUDA tersedia dan KERAS_BACKEND belum di-set
if "KERAS_BACKEND" not in os.environ:
    try:
        import torch
        if torch.cuda.is_available():
            os.environ["KERAS_BACKEND"] = "torch"
    except Exception:
        pass

import keras
import numpy as np
import tensorflow as tf

from src.config import EXPERIMENTS_DIR, REPORTS_DIR, ROOT_DIR, SEED
from src.data import class_weights, make_dataset
from src.model import build_model


def train_variant(
    variant: str = "S3",
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 1e-3,
    augment: bool | None = None,
    patience_es: int = 10,
    patience_lr: int = 4,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Melatih satu skenario model CNN dan menyimpan artefak eksperimen ke experiments/<variant>/."""
    keras.utils.set_random_seed(SEED)
    if deterministic:
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    else:
        try:
            import torch
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark = True
        except Exception:
            pass

    if augment is None:
        augment = variant.upper().startswith("S3")

    exp_dir = EXPERIMENTS_DIR / variant
    exp_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = exp_dir / "best.keras"
    history_csv_path = exp_dir / "history.csv"
    config_json_path = exp_dir / "config.json"

    ds_train = make_dataset("train", batch_size=batch_size, augment=augment, shuffle=True)
    ds_val = make_dataset("val", batch_size=batch_size, augment=False, shuffle=False)

    model = build_model(variant)
    optimizer = keras.optimizers.Adam(learning_rate=lr)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience_es,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=patience_lr,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(history_csv_path), append=False),
    ]

    print(
        f"\n=== MULAI TRAINING {variant} | params={model.count_params():,} | "
        f"epochs={epochs} | batch={batch_size} | lr={lr} | augment={augment} ==="
    )
    t0 = time.perf_counter()
    hist = model.fit(
        ds_train,
        validation_data=ds_val,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights(),
        verbose=2,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    val_losses = [float(x) for x in hist.history["val_loss"]]
    val_accs = [float(x) for x in hist.history["val_accuracy"]]
    train_losses = [float(x) for x in hist.history["loss"]]
    train_accs = [float(x) for x in hist.history["accuracy"]]

    best_idx = int(np.argmin(val_losses))
    best_epoch = best_idx + 1
    best_val_loss = round(val_losses[best_idx], 6)
    best_val_acc = round(val_accs[best_idx], 6)
    max_val_acc = round(max(val_accs), 6)
    max_val_acc_epoch = int(np.argmax(val_accs)) + 1

    # Pastikan best.keras tersimpan (restore_best_weights sudah aktif)
    if not best_model_path.exists():
        model.save(best_model_path)

    cfg: dict[str, Any] = {
        "variant": variant,
        "architecture_name": model.name,
        "total_params": int(model.count_params()),
        "trainable_params": int(sum(keras.ops.size(w) for w in model.trainable_weights)),
        "epochs_requested": epochs,
        "epochs_ran": len(val_losses),
        "batch_size": batch_size,
        "learning_rate": lr,
        "augment": bool(augment),
        "patience_early_stopping": patience_es,
        "patience_reduce_lr": patience_lr,
        "seed": SEED,
        "pretrained": False,
        "weights_init": "he_normal (random from scratch)",
        "best_epoch_by_val_loss": best_epoch,
        "best_val_loss": best_val_loss,
        "val_acc_at_best_loss": best_val_acc,
        "max_val_acc": max_val_acc,
        "max_val_acc_epoch": max_val_acc_epoch,
        "final_train_acc": round(train_accs[best_idx], 6),
        "final_train_loss": round(train_losses[best_idx], 6),
        "train_time_seconds": elapsed_sec,
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    config_json_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"=== SELESAI {variant}: best_epoch={best_epoch}, val_acc={best_val_acc:.4%}, "
        f"max_val_acc={max_val_acc:.4%}, val_loss={best_val_loss:.4f}, time={elapsed_sec:.1f}s ==="
    )
    return cfg


def write_experiments_summary(variants: list[str] | None = None) -> None:
    """Menyusun reports/experiments_summary.csv dari config.json setiap skenario (T2.4)."""
    if variants is None:
        variants = ["S1", "S2", "S3"]
    rows: list[dict[str, Any]] = []
    for v in variants:
        cfg_file = EXPERIMENTS_DIR / v / "config.json"
        if not cfg_file.exists():
            continue
        cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        rows.append(
            {
                "variant": cfg["variant"],
                "params": cfg["total_params"],
                "augment": cfg["augment"],
                "epochs_ran": cfg["epochs_ran"],
                "best_epoch": cfg["best_epoch_by_val_loss"],
                "best_val_acc": cfg["val_acc_at_best_loss"],
                "max_val_acc": cfg["max_val_acc"],
                "best_val_loss": cfg["best_val_loss"],
                "train_time_sec": cfg["train_time_seconds"],
            }
        )

    if not rows:
        return

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = REPORTS_DIR / "experiments_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Ringkasan eksperimen disimpan di: {summary_csv.relative_to(ROOT_DIR)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Script training CNN kustom KopiGrade")
    parser.add_argument("--variant", default="S3", help="Varian skenario: S1 | S2 | S3 | all")
    parser.add_argument("--epochs", type=int, default=50, help="Jumlah maksimum epoch")
    parser.add_argument("--batch", type=int, default=32, help="Ukuran batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate awal Adam")
    parser.add_argument("--augment", action="store_true", help="Aktifkan augmentasi data train")
    parser.add_argument("--no-augment", action="store_true", help="Nonaktifkan augmentasi data train")
    parser.add_argument("--deterministic", action="store_true", help="Aktifkan op determinism TF")
    args = parser.parse_args()

    if args.augment:
        aug_flag: bool | None = True
    elif args.no_augment:
        aug_flag = False
    else:
        aug_flag = None

    if args.variant.lower() == "all":
        for v, aug in [("S1", False), ("S2", False), ("S3", True)]:
            train_variant(
                variant=v,
                epochs=args.epochs,
                batch_size=args.batch,
                lr=args.lr,
                augment=aug,
                deterministic=args.deterministic,
            )
        write_experiments_summary(["S1", "S2", "S3"])
    else:
        train_variant(
            variant=args.variant,
            epochs=args.epochs,
            batch_size=args.batch,
            lr=args.lr,
            augment=aug_flag,
            deterministic=args.deterministic,
        )
        write_experiments_summary()


if __name__ == "__main__":
    main()
