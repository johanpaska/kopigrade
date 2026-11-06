"""Definisi arsitektur CNN kustom KopiGrade dari nol (S1, S2, S3) sesuai PRD §5.1 dan T2.2."""

from __future__ import annotations

import keras
from keras import layers

from src.config import CLASSES, IMG_SIZE


def _conv_bn_relu(x: keras.KerasTensor, filters: int, name_prefix: str) -> keras.KerasTensor:
    x = layers.Conv2D(
        filters,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name_prefix}_conv",
    )(x)
    x = layers.BatchNormalization(momentum=0.9, name=f"{name_prefix}_bn")(x)
    x = layers.Activation("relu", name=f"{name_prefix}_relu")(x)
    return x


def build_model(variant: str = "S3") -> keras.Model:
    """Membangun model CNN kustom berdasarkan varian skenario ('S1', 'S2', 'S3', 'S3b', 'S3c')."""
    v = variant.upper()
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="input_rgb_128")
    n_classes = len(CLASSES)

    if v == "S1":
        # S1 Baseline: 3 blok Conv-ReLU-MaxPool -> Flatten -> Dense128 -> Softmax4
        x = layers.Conv2D(
            32, kernel_size=3, padding="same", activation="relu",
            kernel_initializer="he_normal", name="b1_conv",
        )(inputs)
        x = layers.MaxPooling2D(pool_size=2, name="b1_pool")(x)

        x = layers.Conv2D(
            64, kernel_size=3, padding="same", activation="relu",
            kernel_initializer="he_normal", name="b2_conv",
        )(x)
        x = layers.MaxPooling2D(pool_size=2, name="b2_pool")(x)

        x = layers.Conv2D(
            128, kernel_size=3, padding="same", activation="relu",
            kernel_initializer="he_normal", name="b3_conv",
        )(x)
        x = layers.MaxPooling2D(pool_size=2, name="b3_pool")(x)

        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="fc1")(x)
        outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
        return keras.Model(inputs=inputs, outputs=outputs, name=f"kopigrade_cnn_{variant}")

    if v in ("S2", "S3", "S3B", "S3C"):
        # S2 / S3: 4 blok Conv+BN+ReLU + MaxPool + Dropout -> GAP -> Dense128 + Dropout -> Softmax4
        x = _conv_bn_relu(inputs, 32, "b1_1")
        x = _conv_bn_relu(x, 32, "b1_2")
        x = layers.MaxPooling2D(pool_size=2, name="b1_pool")(x)
        x = layers.Dropout(0.25, name="b1_drop")(x)

        x = _conv_bn_relu(x, 64, "b2_1")
        x = _conv_bn_relu(x, 64, "b2_2")
        x = layers.MaxPooling2D(pool_size=2, name="b2_pool")(x)
        x = layers.Dropout(0.25, name="b2_drop")(x)

        x = _conv_bn_relu(x, 128, "b3_1")
        x = _conv_bn_relu(x, 128, "b3_2")
        x = layers.MaxPooling2D(pool_size=2, name="b3_pool")(x)
        x = layers.Dropout(0.30, name="b3_drop")(x)

        x = _conv_bn_relu(x, 256, "b4_1")
        x = layers.MaxPooling2D(pool_size=2, name="b4_pool")(x)

        x = layers.GlobalAveragePooling2D(name="gap")(x)
        x = layers.Dense(128, activation="relu", kernel_initializer="he_normal", name="fc1")(x)
        x = layers.Dropout(0.50, name="fc1_drop")(x)
        outputs = layers.Dense(n_classes, activation="softmax", name="probs")(x)
        return keras.Model(inputs=inputs, outputs=outputs, name=f"kopigrade_cnn_{variant}")

    raise ValueError(f"Varian model tidak dikenal: {variant!r}. Gunakan 'S1', 'S2', atau 'S3'.")


if __name__ == "__main__":
    for var in ("S1", "S2", "S3"):
        m = build_model(var)
        print(f"\n=== SUMMARY {m.name} (total params: {m.count_params():,}) ===")
        m.summary()
