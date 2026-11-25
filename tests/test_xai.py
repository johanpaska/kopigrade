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


def test_hasil_view_toggle_and_fokus_route(tmp_path):
    """Verify TC-21..TC-23: /hasil/<id>/fokus.jpg 200/404, view-toggle, ?tampilan=fokus, and legacy NULL cam."""
    import io
    import re
    from app import create_app
    from app.database import insert_prediction
    from app.predictor import reset_predictor
    from src.config import ROOT_DIR

    reset_predictor()
    app = create_app(
        "testing",
        {
            "DATABASE": tmp_path / "test.sqlite",
            "UPLOAD_DIR": tmp_path / "uploads",
            "MODEL_BACKEND": "tflite",
        },
    )
    client = app.test_client()

    scan_html = client.get("/").get_data(as_text=True)
    csrf = re.search(r'name="csrf-token"\s+content="([^"]+)"', scan_html).group(1)

    sample_bytes = (ROOT_DIR / "tests" / "fixtures" / "premium_1.png").read_bytes()
    res = client.post(
        "/api/predict",
        data={"image": (io.BytesIO(sample_bytes), "premium_1.png")},
        headers={"X-CSRF-Token": csrf},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    pred_id = res.get_json()["id"]

    # TC-21: Default view is foto, view-toggle is rendered
    page_foto = client.get(f"/hasil/{pred_id}").get_data(as_text=True)
    assert "Area fokus AI" in page_foto
    assert f"/hasil/{pred_id}/fokus.jpg" in page_foto

    # TC-22: ?tampilan=fokus renders active focus view and legend visible
    page_fokus = client.get(f"/hasil/{pred_id}?tampilan=fokus").get_data(as_text=True)
    assert f'src="/hasil/{pred_id}/fokus.jpg"' in page_fokus
    assert "Warna merah menunjukkan bagian foto yang paling memengaruhi keputusan model" in page_fokus

    # GET /hasil/<id>/fokus.jpg returns valid JPEG with identical dimensions
    fokus_res = client.get(f"/hasil/{pred_id}/fokus.jpg")
    assert fokus_res.status_code == 200
    assert fokus_res.mimetype == "image/jpeg"
    with Image.open(io.BytesIO(fokus_res.data)) as ov_img:
        assert ov_img.size == (128, 128)

    # TC-23: Legacy record without CAM hides view-toggle and returns 404 on fokus.jpg
    legacy_id = "a" * 32
    with app.app_context():
        insert_prediction(
            {
                "id": legacy_id,
                "image_file": "0" * 32 + ".jpg",
                "thumb_file": "1" * 32 + ".jpg",
                "label_key": "premium",
                "confidence": 0.91,
                "probabilities": [
                    {"index": 0, "key": "premium", "name": "Premium", "mutu": 1, "prob": 0.91},
                    {"index": 1, "key": "longberry", "name": "Longberry", "mutu": 2, "prob": 0.03},
                    {"index": 2, "key": "peaberry", "name": "Peaberry", "mutu": 3, "prob": 0.03},
                    {"index": 3, "key": "defect", "name": "Defect", "mutu": 4, "prob": 0.03},
                ],
                "low_confidence": False,
                "inference_ms": 10,
                "model_version": "1.0.0-s2",
                "saved": False,
                "cam": None,
            }
        )
    legacy_html = client.get(f"/hasil/{legacy_id}").get_data(as_text=True)
    assert "Area fokus AI" not in legacy_html
    assert client.get(f"/hasil/{legacy_id}/fokus.jpg").status_code == 404
    assert client.get("/hasil/b" * 32 + "/fokus.jpg").status_code == 404
    assert client.get("/hasil/invalid/fokus.jpg").status_code == 404
