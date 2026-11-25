"""Pelatihan (fine-tuning) model YOLO11s Object Detection untuk KopiGrade di GPU CUDA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from ultralytics import YOLO

from src.config import DATA_DIR, EXPERIMENTS_DIR, SEED

YOLO_DATA_YAML: Path = DATA_DIR / "yolo_detect" / "data.yaml"


def train_yolo(
    weights: str = "yolo11s.pt",
    epochs: int = 60,
    batch: int = 16,
    imgsz: int = 640,
    patience: int = 15,
    name: str = "yolo11s",
) -> Path:
    """Melatih model YOLO11s pada dataset deteksi biji kopi multi-biji KopiGrade."""
    if not YOLO_DATA_YAML.is_file():
        raise FileNotFoundError(
            f"Dataset YOLO belum dibuat: {YOLO_DATA_YAML}. Jalankan 'python -m src.prepare_yolo_data' terlebih dahulu."
        )

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Memulai pelatihan YOLO11 ({weights}) pada device={device}, epochs={epochs}, batch={batch}, imgsz={imgsz}")
    if torch.cuda.is_available():
        print(f"       GPU: {torch.cuda.get_device_name(0)}")

    model = YOLO(weights)
    results = model.train(
        data=str(YOLO_DATA_YAML),
        epochs=epochs,
        patience=patience,
        batch=batch,
        imgsz=imgsz,
        device=device,
        workers=4,
        project=str(EXPERIMENTS_DIR),
        name=name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        # Augmentasi khusus ketahanan foto HP (rotasi penuh 360 derajat, variasi pencahayaan/warna)
        degrees=180.0,
        translate=0.1,
        scale=0.5,
        flipud=0.5,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        mosaic=0.8,
        close_mosaic=10,
        seed=SEED,
        deterministic=True,
        verbose=True,
    )

    run_dir = Path(results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    summary = {
        "weights_init": weights,
        "device": str(device),
        "epochs_max": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "best_weights": str(best_pt),
        "metrics": {
            "precision": float(results.results_dict.get("metrics/precision(B)", 0.0)),
            "recall": float(results.results_dict.get("metrics/recall(B)", 0.0)),
            "mAP50": float(results.results_dict.get("metrics/mAP50(B)", 0.0)),
            "mAP50_95": float(results.results_dict.get("metrics/mAP50-95(B)", 0.0)),
        },
    }
    (run_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Pelatihan selesai. Bobot terbaik: {best_pt}")
    print(f"     Val mAP@50={summary['metrics']['mAP50']:.4f}, mAP@50-95={summary['metrics']['mAP50_95']:.4f}")
    return best_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih model YOLO11s Object Detection KopiGrade")
    parser.add_argument("--weights", default="yolo11s.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--name", default="yolo11s")
    args = parser.parse_args()
    train_yolo(
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        patience=args.patience,
        name=args.name,
    )


if __name__ == "__main__":
    main()
