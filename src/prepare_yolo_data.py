"""Pembuatan dataset YOLO11 Object Detection multi-biji & latar realistis dari USK-Coffee.

Menjaga pemisahan ketat train/val/test berdasarkan data/splits/split.csv (0 kebocoran SHA-1)
agar evaluasi pada val dan test set sepenuhnya jujur.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
import shutil
from typing import Any

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patches as patches  # noqa: E402

from src.config import CLASSES, CLASS_DISPLAY, DATA_DIR, RAW_DIR, REPORTS_DIR, ROOT_DIR, SEED, SPLITS_DIR

YOLO_DATA_DIR: Path = DATA_DIR / "yolo_detect"
CANVAS_SIZE: int = 640
CLASS_TO_IDX: dict[str, int] = {cls: i for i, cls in enumerate(CLASSES)}

# Warna BGR/RGB untuk preview bounding box
PREVIEW_COLORS: dict[int, str] = {
    0: "#1f4d3a",  # premium
    1: "#4d5d1a",  # longberry
    2: "#7a4b0b",  # peaberry
    3: "#8a2c16",  # defect
}


def load_raw_split_entries(split_name: str) -> dict[str, list[Path]]:
    """Memuat path citra mentah 256x256 USK-Coffee berdasarkan data/splits/split.csv."""
    split_csv = SPLITS_DIR / "split.csv"
    by_class: dict[str, list[Path]] = {c: [] for c in CLASSES}
    with split_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["split"] != split_name:
                continue
            label = row["label"]
            if label not in by_class:
                continue
            stem = Path(row["filepath"]).stem
            raw_path = RAW_DIR / label / f"{stem}.jpg"
            if raw_path.is_file():
                by_class[label].append(raw_path)
            else:
                # Fallback ke processed PNG jika raw tidak ditemukan
                proc_path = ROOT_DIR / row["filepath"]
                if proc_path.is_file():
                    by_class[label].append(proc_path)
    return by_class


def extract_bean_cutout(img_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Mengekstrak cutout RGBA biji kopi dengan tepi halus + bounding box ketat (x1, y1, x2, y2)."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Otsu pada gambar terang (biji lebih gelap daripada latar putih USK-Coffee)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Tutup lubang kecil di dalam biji & rapikan tepi
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return None

    # Ambil komponen terbesar (kecuali background index 0)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    best_area = int(areas[best_idx - 1])
    if best_area < int(0.015 * h * w) or best_area > int(0.90 * h * w):
        return None

    mask = np.where(labels == best_idx, 255, 0).astype(np.uint8)

    # Isi lubang internal dengan floodFill dari sudut
    flood = mask.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(flood)
    mask = cv2.bitwise_or(mask, holes)

    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return None

    x1 = max(0, int(xs.min()) - 2)
    y1 = max(0, int(ys.min()) - 2)
    x2 = min(w, int(xs.max()) + 3)
    y2 = min(h, int(ys.max()) + 3)
    if (x2 - x1) < 16 or (y2 - y1) < 16:
        return None

    # Erosi sangat tipis 1px lalu blur alpha agar tidak ada halo putih di latar gelap
    eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
    soft_alpha = cv2.GaussianBlur(eroded, (3, 3), 0.8)

    crop_rgb = img_rgb[y1:y2, x1:x2]
    crop_alpha = soft_alpha[y1:y2, x1:x2]
    rgba = np.dstack([crop_rgb, crop_alpha])
    return rgba, (x1, y1, x2, y2)


def _generate_realistic_background(size: int, rng: np.random.Generator) -> np.ndarray:
    """Menghasilkan latar belakang realistis (kertas putih, krem, abu meja, kayu, karton, slate)."""
    bg_type = rng.choice(
        ["white_paper", "warm_cream", "light_gray", "wood_light", "kraft", "dark_slate"],
        p=[0.30, 0.22, 0.18, 0.14, 0.10, 0.06],
    )

    if bg_type == "white_paper":
        base = rng.uniform(225, 250, size=3)
        base = np.array([base[0], base[0] - rng.uniform(-3, 3), base[0] - rng.uniform(-4, 4)])
    elif bg_type == "warm_cream":
        r = rng.uniform(222, 245)
        base = np.array([r, r - rng.uniform(4, 14), r - rng.uniform(14, 28)])
    elif bg_type == "light_gray":
        g = rng.uniform(165, 215)
        base = np.array([g + rng.uniform(-5, 5), g + rng.uniform(-5, 5), g + rng.uniform(-5, 5)])
    elif bg_type == "wood_light":
        r = rng.uniform(155, 205)
        base = np.array([r, r * rng.uniform(0.76, 0.86), r * rng.uniform(0.55, 0.68)])
    elif bg_type == "kraft":
        r = rng.uniform(170, 210)
        base = np.array([r, r * rng.uniform(0.82, 0.90), r * rng.uniform(0.66, 0.76)])
    else:  # dark_slate
        g = rng.uniform(55, 105)
        base = np.array([g + rng.uniform(-6, 6), g + rng.uniform(-6, 6), g + rng.uniform(-4, 8)])

    canvas = np.full((size, size, 3), np.clip(base, 10, 252), dtype=np.float32)

    # Tambahkan tekstur serat kayu jika wood_light
    if bg_type == "wood_light":
        axis = int(rng.integers(0, 2))
        coords = np.linspace(0, rng.uniform(6, 18), size, dtype=np.float32)
        wave = np.sin(coords * np.pi + rng.uniform(0, 6.28)) * rng.uniform(5, 14)
        wave += np.sin(coords * 3.1 * np.pi + rng.uniform(0, 6.28)) * rng.uniform(2, 6)
        if axis == 0:
            canvas += wave[:, None, None]
        else:
            canvas += wave[None, :, None]

    # Tambahkan gradien pencahayaan lembut (simulasi cahaya tidak 100% merata di foto HP)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    angle = rng.uniform(0, 2 * np.pi)
    grad = (xx - 0.5) * np.cos(angle) + (yy - 0.5) * np.sin(angle)
    canvas += grad[:, :, None] * rng.uniform(8.0, 26.0)

    # Tambahkan noise halus kamera
    noise = rng.normal(0.0, rng.uniform(1.5, 4.5), size=(size, size, 3)).astype(np.float32)
    canvas = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    return canvas


def _rotate_and_scale_rgba(rgba: np.ndarray, target_max_side: int, angle_deg: float) -> np.ndarray:
    """Memutar dan menskalakan cutout RGBA secara halus tanpa memotong sudut."""
    pil_img = Image.fromarray(rgba, mode="RGBA")
    rotated = pil_img.rotate(angle_deg, resample=Image.Resampling.BICUBIC, expand=True)

    # Crop ketat ke piksel alpha > 12
    arr = np.asarray(rotated)
    ys, xs = np.where(arr[:, :, 3] > 12)
    if ys.size == 0 or xs.size == 0:
        return rgba
    arr = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    h, w = arr.shape[:2]
    scale = float(target_max_side) / float(max(h, w))
    new_w = max(14, int(round(w * scale)))
    new_h = max(14, int(round(h * scale)))
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    return resized


def _paste_with_shadow(
    canvas: np.ndarray,
    bean_rgba: np.ndarray,
    x: int,
    y: int,
    shadow_dx: int,
    shadow_dy: int,
    shadow_alpha: float,
) -> tuple[int, int, int, int]:
    """Menempelkan biji RGBA ke canvas dengan bayangan lembut dan mengembalikan bbox (x1, y1, x2, y2)."""
    ch, cw = canvas.shape[:2]
    bh, bw = bean_rgba.shape[:2]

    # 1. Bayangan lembut (digeser shadow_dx, shadow_dy)
    if shadow_alpha > 0.01:
        sx = x + shadow_dx
        sy = y + shadow_dy
        sx1, sy1 = max(0, sx), max(0, sy)
        sx2, sy2 = min(cw, sx + bw), min(ch, sy + bh)
        if sx2 > sx1 and sy2 > sy1:
            bx1, by1 = sx1 - sx, sy1 - sy
            bx2, by2 = bx1 + (sx2 - sx1), by1 + (sy2 - sy1)
            sh_mask = cv2.GaussianBlur(bean_rgba[:, :, 3], (9, 9), 3.0)
            sh_crop = (sh_mask[by1:by2, bx1:bx2].astype(np.float32) / 255.0) * shadow_alpha
            roi = canvas[sy1:sy2, sx1:sx2].astype(np.float32)
            roi *= (1.0 - sh_crop[:, :, None])
            canvas[sy1:sy2, sx1:sx2] = np.clip(roi, 0, 255).astype(np.uint8)

    # 2. Komposit biji RGBA
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(cw, x + bw), min(ch, y + bh)
    bx1, by1 = x1 - x, y1 - y
    bx2, by2 = bx1 + (x2 - x1), by1 + (y2 - y1)

    fg_rgb = bean_rgba[by1:by2, bx1:bx2, :3].astype(np.float32)
    alpha = bean_rgba[by1:by2, bx1:bx2, 3:4].astype(np.float32) / 255.0
    bg_roi = canvas[y1:y2, x1:x2].astype(np.float32)
    blended = fg_rgb * alpha + bg_roi * (1.0 - alpha)
    canvas[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)

    return x1, y1, x2, y2


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    return inter / float(area_a + area_b - inter + 1e-6)


def _apply_camera_jitter(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Simulasi variasi pencahayaan/white-balance/ketajaman kamera HP."""
    out = img.astype(np.float32)
    # White balance & brightness jitter ringan
    gains = rng.uniform(0.92, 1.08, size=3) * rng.uniform(0.88, 1.12)
    out = out * gains[None, None, :]
    out = np.clip(out, 0, 255).astype(np.uint8)
    # Kadang sedikit blur fokus HP (15% peluang)
    if rng.random() < 0.15:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.4, 0.9))
    return out


def _compose_authentic_single(
    raw_path: Path,
    cls_idx: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]] | None:
    """Membuat citra 640x640 dari 1 citra asli USK-Coffee (tanpa cutout) agar fidelitas studio terjaga."""
    img_bgr = cv2.imread(str(raw_path))
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    extracted = extract_bean_cutout(img_rgb)
    if extracted is None:
        return None
    _, (bx1, by1, bx2, by2) = extracted

    # Latar mengikuti warna tepi gambar asli
    border_pixels = np.concatenate(
        [img_rgb[0, :, :], img_rgb[-1, :, :], img_rgb[:, 0, :], img_rgb[:, -1, :]], axis=0
    )
    bg_color = np.median(border_pixels, axis=0).astype(np.uint8)
    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), bg_color, dtype=np.uint8)

    scale = rng.uniform(0.85, 2.05)
    new_side = int(round(img_rgb.shape[0] * scale))
    new_side = min(CANVAS_SIZE, max(180, new_side))
    resized = cv2.resize(img_rgb, (new_side, new_side), interpolation=cv2.INTER_LINEAR)

    max_off = CANVAS_SIZE - new_side
    ox = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
    oy = int(rng.integers(0, max_off + 1)) if max_off > 0 else 0
    canvas[oy : oy + new_side, ox : ox + new_side] = resized

    ratio = new_side / float(img_rgb.shape[0])
    x1 = int(round(ox + bx1 * ratio))
    y1 = int(round(oy + by1 * ratio))
    x2 = int(round(ox + bx2 * ratio))
    y2 = int(round(oy + by2 * ratio))

    canvas = _apply_camera_jitter(canvas, rng)
    return canvas, [(cls_idx, x1, y1, x2, y2)]


def _compose_scene(
    cutout_cache: dict[str, list[np.ndarray]],
    n_beans: int,
    rng: np.random.Generator,
    single_class_only: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, int, int]]]:
    """Menyusun 1 adegan 640x640 berisi n_beans biji dengan latar realistis dan bayangan."""
    canvas = _generate_realistic_background(CANVAS_SIZE, rng)
    if n_beans <= 0:
        return _apply_camera_jitter(canvas, rng), []

    # Konsistensi arah bayangan dalam 1 foto
    shadow_dx = int(rng.integers(-6, 7))
    shadow_dy = int(rng.integers(2, 8))
    shadow_alpha = float(rng.uniform(0.14, 0.30))

    # Ukuran biji konsisten per foto (simulasi jarak kamera)
    if n_beans == 1:
        base_size = float(rng.uniform(120, 320))
    elif n_beans <= 4:
        base_size = float(rng.uniform(105, 195))
    elif n_beans <= 8:
        base_size = float(rng.uniform(85, 145))
    else:
        base_size = float(rng.uniform(72, 118))

    chosen_single_cls = CLASSES[int(rng.integers(0, len(CLASSES)))] if single_class_only else None
    placed_boxes: list[tuple[int, int, int, int]] = []
    annotations: list[tuple[int, int, int, int, int]] = []

    margin = 14
    for _ in range(n_beans):
        cls_name = chosen_single_cls or CLASSES[int(rng.integers(0, len(CLASSES)))]
        pool = cutout_cache[cls_name]
        rgba = pool[int(rng.integers(0, len(pool)))]
        target_side = int(round(base_size * rng.uniform(0.86, 1.14)))
        angle = float(rng.uniform(0.0, 360.0))
        transformed = _rotate_and_scale_rgba(rgba, target_side, angle)
        bh, bw = transformed.shape[:2]

        if bw >= CANVAS_SIZE - 2 * margin or bh >= CANVAS_SIZE - 2 * margin:
            continue

        placed = False
        for _attempt in range(35):
            px = int(rng.integers(margin, CANVAS_SIZE - margin - bw + 1))
            py = int(rng.integers(margin, CANVAS_SIZE - margin - bh + 1))
            cand = (px, py, px + bw, py + bh)
            if all(_iou(cand, prev) <= 0.06 for prev in placed_boxes):
                box = _paste_with_shadow(canvas, transformed, px, py, shadow_dx, shadow_dy, shadow_alpha)
                placed_boxes.append(box)
                annotations.append((CLASS_TO_IDX[cls_name], box[0], box[1], box[2], box[3]))
                placed = True
                break
        if not placed:
            continue

    canvas = _apply_camera_jitter(canvas, rng)
    return canvas, annotations


def _save_yolo_sample(
    img_rgb: np.ndarray,
    annotations: list[tuple[int, int, int, int, int]],
    img_path: Path,
    lbl_path: Path,
) -> None:
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(img_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    lines: list[str] = []
    for cls_idx, x1, y1, x2, y2 in annotations:
        bw = max(1.0, float(x2 - x1))
        bh = max(1.0, float(y2 - y1))
        xc = (x1 + x2) / 2.0 / CANVAS_SIZE
        yc = (y1 + y2) / 2.0 / CANVAS_SIZE
        wn = bw / CANVAS_SIZE
        hn = bh / CANVAS_SIZE
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        wn = min(max(wn, 0.001), 1.0)
        hn = min(max(hn, 0.001), 1.0)
        lines.append(f"{cls_idx} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
    lbl_path.write_text("\n".join(lines), encoding="utf-8")


def _build_cutout_cache(by_class: dict[str, list[Path]]) -> dict[str, list[np.ndarray]]:
    cache: dict[str, list[np.ndarray]] = {c: [] for c in CLASSES}
    for cls_name, paths in by_class.items():
        for p in paths:
            img_bgr = cv2.imread(str(p))
            if img_bgr is None:
                continue
            extracted = extract_bean_cutout(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            if extracted is not None:
                cache[cls_name].append(extracted[0])
    return cache


def _save_preview_grid(preview_items: list[tuple[np.ndarray, list[tuple[int, int, int, int, int]]]], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5), dpi=150)
    for ax, (img, anns) in zip(axes.flat, preview_items):
        ax.imshow(img)
        for cls_idx, x1, y1, x2, y2 in anns:
            color = PREVIEW_COLORS[cls_idx]
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.8, edgecolor=color, facecolor="none")
            ax.add_patch(rect)
            ax.text(
                x1 + 2,
                max(10, y1 - 3),
                CLASS_DISPLAY[CLASSES[cls_idx]],
                color="white",
                fontsize=7,
                fontweight="bold",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1.2, "alpha": 0.85},
            )
        ax.set_title(f"{len(anns)} biji", fontsize=9)
        ax.axis("off")
    fig.suptitle("Contoh Dataset YOLO11 Object Detection KopiGrade (640×640)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_dataset(
    n_train: int = 3600,
    n_val: int = 600,
    n_test: int = 600,
) -> dict[str, Any]:
    """Menghasilkan dataset YOLO lengkap (train/val/test) tanpa kebocoran antar split."""
    if YOLO_DATA_DIR.exists():
        shutil.rmtree(YOLO_DATA_DIR)

    split_counts = {"train": n_train, "val": n_val, "test": n_test}
    rng = np.random.default_rng(SEED)
    random.seed(SEED)

    summary: dict[str, Any] = {"splits": {}, "canvas_size": CANVAS_SIZE, "classes": CLASSES}
    preview_items: list[tuple[np.ndarray, list[tuple[int, int, int, int, int]]]] = []

    for split_name, total_imgs in split_counts.items():
        print(f"[INFO] Memproses split '{split_name}' ({total_imgs} citra)...")
        by_class = load_raw_split_entries(split_name)
        cutouts = _build_cutout_cache(by_class)
        print(
            f"       Cutout siap: "
            + ", ".join(f"{c}={len(cutouts[c])}" for c in CLASSES)
        )

        img_dir = YOLO_DATA_DIR / "images" / split_name
        lbl_dir = YOLO_DATA_DIR / "labels" / split_name
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        inst_counts = {c: 0 for c in CLASSES}
        n_neg = 0

        for idx in range(total_imgs):
            r = float(rng.random())
            img_rgb: np.ndarray | None = None
            anns: list[tuple[int, int, int, int, int]] = []

            if r < 0.05:
                # 5% latar kosong (hard negative)
                img_rgb, anns = _compose_scene(cutouts, 0, rng)
                n_neg += 1
            elif r < 0.25:
                # 20% citra studio asli USK-Coffee (1 biji)
                cls_name = CLASSES[idx % len(CLASSES)]
                raw_pool = by_class[cls_name]
                raw_path = raw_pool[int(rng.integers(0, len(raw_pool)))]
                res = _compose_authentic_single(raw_path, CLASS_TO_IDX[cls_name], rng)
                if res is not None:
                    img_rgb, anns = res
            elif r < 0.45:
                # 20% 1 biji di latar realistis bervariasi
                img_rgb, anns = _compose_scene(cutouts, 1, rng, single_class_only=True)
            else:
                # 55% multi-biji (2 s.d. 12 biji) di latar realistis
                n_beans = int(rng.integers(2, 13))
                single_cls = bool(rng.random() < 0.30)
                img_rgb, anns = _compose_scene(cutouts, n_beans, rng, single_class_only=single_cls)

            if img_rgb is None:
                img_rgb, anns = _compose_scene(cutouts, 1, rng, single_class_only=True)

            stem = f"{split_name}_{idx:05d}"
            _save_yolo_sample(img_rgb, anns, img_dir / f"{stem}.jpg", lbl_dir / f"{stem}.txt")

            for cls_idx, *_ in anns:
                inst_counts[CLASSES[cls_idx]] += 1

            if split_name == "train" and len(preview_items) < 12 and len(anns) >= 1:
                preview_items.append((img_rgb, anns))

        summary["splits"][split_name] = {
            "images": total_imgs,
            "negative_images": n_neg,
            "instances_per_class": inst_counts,
            "total_instances": sum(inst_counts.values()),
        }
        print(f"       Selesai '{split_name}': {sum(inst_counts.values())} instansi biji ({inst_counts})")

    # Tulis data.yaml untuk Ultralytics YOLO11
    yaml_lines = [
        f"path: {YOLO_DATA_DIR.as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
    ]
    for i, c in enumerate(CLASSES):
        yaml_lines.append(f"  {i}: {c}")
    (YOLO_DATA_DIR / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Simpan preview visual & ringkasan JSON
    _save_preview_grid(preview_items, REPORTS_DIR / "yolo_dataset_preview.png")
    (REPORTS_DIR / "yolo_dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Dataset YOLO11 siap di {YOLO_DATA_DIR}")
    return summary


if __name__ == "__main__":
    generate_dataset()
