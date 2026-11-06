"""Pipeline tf.data dan augmentasi citra untuk training & evaluasi model CNN KopiGrade (T2.1)."""

from __future__ import annotations

import argparse
import csv
from collections import Counter

import keras
from keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from src.config import (
    CLASSES,
    CLASS_DISPLAY,
    IMG_SIZE,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    SPLIT_CSV,
)


def load_split_entries(split_name: str) -> tuple[list[str], list[int]]:
    """Membaca path absolut dan index kelas dari split.csv untuk split tertentu."""
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    paths: list[str] = []
    labels: list[int] = []
    with SPLIT_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == split_name:
                abs_path = str((ROOT_DIR / row["filepath"]).resolve())
                paths.append(abs_path)
                labels.append(class_to_idx[row["label"]])
    if not paths:
        raise ValueError(f"Tidak ada data untuk split={split_name!r} di {SPLIT_CSV}")
    return paths, labels


def build_augmenter(seed: int = SEED) -> keras.Sequential:
    """Membangun pipeline augmentasi Keras (hanya untuk data train di dalam tf.data)."""
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical", seed=seed),
            layers.RandomRotation(factor=20.0 / 360.0, fill_mode="nearest", seed=seed),
            layers.RandomZoom(height_factor=(-0.1, 0.1), width_factor=(-0.1, 0.1), fill_mode="nearest", seed=seed),
            layers.RandomBrightness(factor=0.1, value_range=(0.0, 1.0), seed=seed),
            layers.RandomContrast(factor=0.1, seed=seed),
        ],
        name="train_augmenter",
    )


def _decode_png(path: tf.Tensor, label_idx: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    raw = tf.io.read_file(path)
    img = tf.image.decode_png(raw, channels=3)
    img = tf.ensure_shape(img, (IMG_SIZE, IMG_SIZE, 3))
    img = tf.cast(img, tf.float32) / 255.0
    one_hot = tf.one_hot(label_idx, depth=len(CLASSES), dtype=tf.float32)
    return img, one_hot


def make_dataset(
    split: str,
    batch_size: int = 32,
    augment: bool = False,
    shuffle: bool = False,
) -> tf.data.Dataset:
    """Membuat tf.data.Dataset untuk split ('train', 'val', 'test')."""
    if split != "train" and (augment or shuffle):
        raise ValueError("Augmentasi dan shuffle hanya diizinkan pada split 'train'.")

    paths, labels = load_split_entries(split)
    n_samples = len(paths)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode_png, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache()

    if shuffle:
        ds = ds.shuffle(buffer_size=n_samples, seed=SEED, reshuffle_each_iteration=True)

    ds = ds.batch(batch_size)

    if augment:
        if keras.backend.backend() == "tensorflow":
            augmenter = build_augmenter(seed=SEED)

            def _apply_aug(images: tf.Tensor, targets: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
                aug_imgs = augmenter(images, training=True)
                aug_imgs = tf.clip_by_value(aug_imgs, 0.0, 1.0)
                return aug_imgs, targets
        else:
            def _apply_aug(images: tf.Tensor, targets: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
                aug_imgs = tf.image.random_flip_left_right(images, seed=SEED)
                aug_imgs = tf.image.random_flip_up_down(aug_imgs, seed=SEED + 1)
                # Random 90-degree rotations + random zoom crop (90%..100%)
                k = tf.random.uniform([], minval=0, maxval=4, dtype=tf.int32, seed=SEED + 2)
                aug_imgs = tf.image.rot90(aug_imgs, k=k)
                scale = tf.random.uniform([], minval=0.90, maxval=1.00, seed=SEED + 3)
                crop_sz = tf.cast(tf.round(scale * float(IMG_SIZE)), tf.int32)
                batch_sz = tf.shape(aug_imgs)[0]
                aug_imgs = tf.image.random_crop(aug_imgs, size=[batch_sz, crop_sz, crop_sz, 3], seed=SEED + 4)
                aug_imgs = tf.image.resize(aug_imgs, [IMG_SIZE, IMG_SIZE], method="bilinear")
                aug_imgs = tf.image.random_brightness(aug_imgs, max_delta=0.10, seed=SEED + 5)
                aug_imgs = tf.image.random_contrast(aug_imgs, lower=0.90, upper=1.10, seed=SEED + 6)
                aug_imgs = tf.clip_by_value(aug_imgs, 0.0, 1.0)
                return aug_imgs, targets

        ds = ds.map(_apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def class_weights() -> dict[int, float]:
    """Menghitung bobot kelas balanced dari split train."""
    _, labels = load_split_entries("train")
    counts = Counter(labels)
    total = len(labels)
    n_classes = len(CLASSES)
    return {idx: total / (n_classes * counts[idx]) for idx in range(n_classes)}


def save_augmentation_preview() -> None:
    """Menyimpan contoh citra asli vs 5 hasil augmentasi per kelas ke reports/augmentation_preview.png."""
    keras.utils.set_random_seed(SEED)
    augmenter = build_augmenter(seed=SEED)
    paths, labels = load_split_entries("train")

    cols = 6  # kolom 0 = Asli, kolom 1..5 = Augmentasi 1..5
    fig, axes = plt.subplots(len(CLASSES), cols, figsize=(cols * 2.0, len(CLASSES) * 2.1), dpi=160)
    fig.suptitle("Pratinjau Augmentasi Data Train (Asli vs 5 Variasi Augmentasi)", fontsize=13, fontweight="bold", y=0.99)

    for cls_idx, cls_key in enumerate(CLASSES):
        sample_idx = next(i for i, lbl in enumerate(labels) if lbl == cls_idx)
        img_tensor, _ = _decode_png(tf.constant(paths[sample_idx]), tf.constant(cls_idx))

        for col in range(cols):
            ax = axes[cls_idx, col]
            if col == 0:
                vis = img_tensor.numpy()
                if cls_idx == 0:
                    ax.set_title("Citra Asli", fontsize=9, fontweight="bold")
            else:
                aug = augmenter(tf.expand_dims(img_tensor, 0), training=True)[0]
                vis = tf.clip_by_value(aug, 0.0, 1.0).numpy()
                if cls_idx == 0:
                    ax.set_title(f"Aug #{col}", fontsize=9)

            ax.imshow(vis)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(
                    f"{CLASS_DISPLAY[cls_key]}",
                    fontsize=10,
                    fontweight="bold",
                    rotation=0,
                    labelpad=38,
                    va="center",
                )

    fig.tight_layout(rect=(0.06, 0.0, 1.0, 0.96))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORTS_DIR / "augmentation_preview.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Disimpan: {out.relative_to(ROOT_DIR)}")


def check_pipeline() -> None:
    keras.utils.set_random_seed(SEED)
    ds_train = make_dataset("train", batch_size=32, augment=True, shuffle=True)
    ds_val = make_dataset("val", batch_size=32, augment=False, shuffle=False)

    first_batch, first_labels = next(iter(ds_train))
    print("=== VERIFIKASI PIPELINE tf.data (T2.1) ===")
    print(f"Batch train image shape : {tuple(first_batch.shape)}, dtype={first_batch.dtype.name}")
    print(f"Batch train label shape : {tuple(first_labels.shape)}, dtype={first_labels.dtype.name}")
    print(f"Rentang nilai batch     : min={float(tf.reduce_min(first_batch)):.4f}, max={float(tf.reduce_max(first_batch)):.4f}")

    # Distribusi label 1 epoch penuh
    epoch_counts = np.zeros(len(CLASSES), dtype=np.int64)
    for _, y_batch in ds_train:
        epoch_counts += tf.reduce_sum(tf.cast(y_batch, tf.int64), axis=0).numpy()
    dist = {CLASSES[i]: int(epoch_counts[i]) for i in range(len(CLASSES))}
    print(f"Distribusi 1 epoch train: {dist} (total={int(epoch_counts.sum())})")

    # Cek determinisme val
    val_b1, val_y1 = next(iter(ds_val))
    val_b2, val_y2 = next(iter(ds_val))
    assert np.allclose(val_b1.numpy(), val_b2.numpy())
    assert np.array_equal(val_y1.numpy(), val_y2.numpy())
    print("Determinisme val split  : OK")
    print(f"Class weights           : {class_weights()}")

    save_augmentation_preview()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline data tf.data KopiGrade")
    parser.add_argument("--check", action="store_true", help="Verifikasi pipeline dan buat augmentation_preview.png")
    args = parser.parse_args()
    if args.check:
        check_pipeline()
    else:
        check_pipeline()


if __name__ == "__main__":
    main()
