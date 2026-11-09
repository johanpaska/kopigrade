"""Unit tests for analytical Grad-CAM computation and overlay rendering (T8.2)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.xai import (
    cam_to_nested_list,
    compute_gradcam,
    load_head_weights,
    nested_list_to_cam,
    render_overlay,
)


def test_compute_gradcam_vs_gradient_tape():
    """Analytical NumPy Grad-CAM must match tf.GradientTape within 1e-3 on 5 test images."""
    import os
    os.environ["KERAS_BACKEND"] = "tensorflow"
    import keras
    import tensorflow as tf

    from src.config import ROOT_DIR
    from src.data import load_split_entries
    from src.preprocess import preprocess

    keras_path = Path("model/coffee_cnn.keras")
    npz_path = Path("model/head_weights.npz")
    if not keras_path.exists() or not npz_path.exists():
        pytest.skip("Model artifacts not found")

    head = load_head_weights(npz_path)
    base_model = keras.models.load_model(keras_path, compile=False)

    probs_layer = base_model.get_layer("probs")
    probs_k, probs_b = probs_layer.get_weights()
    fc1_tensor = base_model.get_layer("fc1_drop").output
    logit_layer = keras.layers.Dense(4, activation=None, name="test_probs_logit")
    logits_tensor = logit_layer(fc1_tensor)
    logit_layer.set_weights([probs_k, probs_b])

    grad_model = keras.Model(
        inputs=base_model.inputs,
        outputs=[
            base_model.get_layer("b4_pool").output,
            logits_tensor,
            base_model.output,
        ],
    )

    test_paths, _ = load_split_entries("test")

    for i in range(5):
        arr = preprocess(test_paths[i])
        x_tf = tf.constant(arr, dtype=tf.float32)

        with tf.GradientTape() as tape:
            conv_out, logits, probs = grad_model(x_tf, training=False)
            tape.watch(conv_out)
            pred_idx = int(tf.argmax(probs[0]).numpy())
            target_logit = logits[:, pred_idx]

        grads = tape.gradient(target_logit, conv_out)[0].numpy()
        fmap = conv_out[0].numpy()
        weights = np.mean(grads, axis=(0, 1))
        cam_tape = np.maximum(np.tensordot(fmap, weights, axes=([2], [0])), 0.0)
        if np.max(cam_tape) > 1e-8:
            cam_tape = cam_tape / np.max(cam_tape)

        cam_np = compute_gradcam(fmap, head, pred_idx)
        assert cam_np.shape == (8, 8)
        assert cam_np.dtype == np.float32
        assert 0.0 <= float(np.min(cam_np)) <= float(np.max(cam_np)) <= 1.0
        assert float(np.max(np.abs(cam_np - cam_tape))) < 1e-3


def test_compute_gradcam_zero_map():
    """Zero feature map returns all-zero CAM of shape (8, 8) without NaN."""
    head = {
        "fc1_kernel": np.zeros((256, 128), dtype=np.float32),
        "fc1_bias": np.zeros((128,), dtype=np.float32),
        "probs_kernel": np.zeros((128, 4), dtype=np.float32),
        "probs_bias": np.zeros((4,), dtype=np.float32),
    }
    fmap = np.zeros((8, 8, 256), dtype=np.float32)
    cam = compute_gradcam(fmap, head, 0)
    assert cam.shape == (8, 8)
    assert float(np.max(cam)) == 0.0
    assert not np.isnan(cam).any()


def test_cam_serialization_roundtrip():
    rng = np.random.default_rng(42)
    cam = rng.uniform(0.0, 1.0, size=(8, 8)).astype(np.float32)
    nested = cam_to_nested_list(cam)
    assert len(nested) == 8 and all(len(r) == 8 for r in nested)
    restored = nested_list_to_cam(nested)
    assert restored is not None
    assert restored.shape == (8, 8)
    assert np.allclose(cam, restored, atol=1e-4)
    assert nested_list_to_cam(None) is None
    assert nested_list_to_cam([[1.0, 2.0]]) is None


def test_render_overlay_preserves_dimensions():
    display_img = Image.new("RGB", (640, 480), color=(210, 200, 185))
    cam = np.linspace(0.0, 1.0, 64, dtype=np.float32).reshape((8, 8))
    overlay = render_overlay(display_img, cam)
    assert overlay.mode == "RGB"
    assert overlay.size == (640, 480)
    # High activation corner should differ from original pixel color
    assert overlay.getpixel((635, 475)) != display_img.getpixel((635, 475))
    # Zero activation corner should match original pixel color
    assert overlay.getpixel((0, 0)) == display_img.getpixel((0, 0))
