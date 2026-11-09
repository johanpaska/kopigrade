"""Export model multi-output TFLite (b4_pool + probs) dan bobot kepala untuk Grad-CAM analitik (T8.1)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import tempfile
from typing import Any

# Gunakan backend TensorFlow agar konversi TFLiteConverter & GradientTape berjalan langsung
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
import numpy as np
import tensorflow as tf

from src.config import MODEL_DIR, REPORTS_DIR, ROOT_DIR
from src.data import load_split_entries
from src.preprocess import preprocess


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def compute_analytic_cam_np(
    fmap_8x8x256: np.ndarray,
    fc1_kernel: np.ndarray,
    fc1_bias: np.ndarray,
    probs_kernel: np.ndarray,
    class_index: int,
) -> np.ndarray:
    """Menghitung Grad-CAM 8x8 secara analitik (NumPy murni) sesuai rumus PRD v1.1 §4.2."""
    a = np.asarray(fmap_8x8x256, dtype=np.float32)
    if a.ndim == 4:
        a = a[0]
    g = np.mean(a, axis=(0, 1))  # (256,)
    h = g @ fc1_kernel + fc1_bias  # (128,)
    relu_mask = (h > 0.0).astype(np.float32)
    w2_c = probs_kernel[:, int(class_index)]  # (128,)
    dz_dg = fc1_kernel @ (w2_c * relu_mask)  # (256,)
    alpha = dz_dg / 64.0  # (256,)
    cam = np.maximum(np.tensordot(a, alpha, axes=([2], [0])), 0.0)  # (8, 8)
    max_val = float(np.max(cam))
    if max_val > 1e-8:
        cam = cam / max_val
    else:
        cam = np.zeros((8, 8), dtype=np.float32)
    return cam.astype(np.float32)


def export_xai_artifacts(verify: bool = True) -> dict[str, Any]:
    """Membuat model/coffee_cnn_xai.tflite & model/head_weights.npz serta memverifikasi paritas (FR-12.1–12.3)."""
    src_keras = MODEL_DIR / "coffee_cnn.keras"
    base_tflite = MODEL_DIR / "coffee_cnn.tflite"
    if not src_keras.exists():
        raise FileNotFoundError(f"Model Keras tidak ditemukan: {src_keras}")

    dst_xai_tflite = MODEL_DIR / "coffee_cnn_xai.tflite"
    dst_head_npz = MODEL_DIR / "head_weights.npz"

    base_model = keras.models.load_model(src_keras)
    b4_pool_out = base_model.get_layer("b4_pool").output
    probs_out = base_model.get_layer("probs").output

    xai_model = keras.Model(
        inputs=base_model.inputs,
        outputs=[b4_pool_out, probs_out],
        name="kopigrade_cnn_S2_xai",
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        xai_model.export(tmpdir)
        converter = tf.lite.TFLiteConverter.from_saved_model(tmpdir)
        tflite_bytes = converter.convert()
    dst_xai_tflite.write_bytes(tflite_bytes)
    print(
        f"Dikonversi: {dst_xai_tflite.relative_to(ROOT_DIR)} "
        f"({len(tflite_bytes):,} byte / {len(tflite_bytes) / 1048576:.2f} MB)"
    )

    # Ekstrak bobot kepala fc1 dan probs (FR-12.2)
    fc1_w, fc1_b = base_model.get_layer("fc1").get_weights()
    probs_w, probs_b = base_model.get_layer("probs").get_weights()
    np.savez(
        dst_head_npz,
        fc1_kernel=np.asarray(fc1_w, dtype=np.float32),
        fc1_bias=np.asarray(fc1_b, dtype=np.float32),
        probs_kernel=np.asarray(probs_w, dtype=np.float32),
        probs_bias=np.asarray(probs_b, dtype=np.float32),
    )
    print(f"Disimpan: {dst_head_npz.relative_to(ROOT_DIR)} ({dst_head_npz.stat().st_size:,} byte)")

    if not verify:
        return {"status": "EXPORTED"}

    return verify_xai_parity(base_model, base_tflite, dst_xai_tflite, dst_head_npz)


def verify_xai_parity(
    base_model: keras.Model,
    base_tflite_path: os.PathLike[str],
    xai_tflite_path: os.PathLike[str],
    head_npz_path: os.PathLike[str],
) -> dict[str, Any]:
    """Memverifikasi syarat (a), (b), dan (c) di FR-12.3 pada test set."""
    paths, _ = load_split_entries("test")
    n_test = len(paths)
    batches = [preprocess(p) for p in paths]
    x_all = np.concatenate(batches, axis=0)

    # Interpreter base TFLite
    interp_base = tf.lite.Interpreter(model_path=str(base_tflite_path))
    interp_base.allocate_tensors()
    in_base = interp_base.get_input_details()[0]["index"]
    out_base = interp_base.get_output_details()[0]["index"]

    # Interpreter XAI TFLite (identifikasi output berdasarkan shape sesuai FR-12.4)
    interp_xai = tf.lite.Interpreter(model_path=str(xai_tflite_path))
    interp_xai.allocate_tensors()
    in_xai = interp_xai.get_input_details()[0]["index"]
    out_fmap_idx = None
    out_probs_idx = None
    for det in interp_xai.get_output_details():
        shape = tuple(int(s) for s in det["shape"])
        if len(shape) == 4 and shape[1:] == (8, 8, 256):
            out_fmap_idx = int(det["index"])
        elif len(shape) == 2 and shape[-1] == 4:
            out_probs_idx = int(det["index"])
    if out_fmap_idx is None or out_probs_idx is None:
        raise RuntimeError(f"Output tensor XAI tidak sesuai: {interp_xai.get_output_details()}")

    head = np.load(head_npz_path)
    fc1_k = head["fc1_kernel"]
    fc1_b = head["fc1_bias"]
    probs_k = head["probs_kernel"]
    probs_b = head["probs_bias"]

    base_probs_list = []
    xai_probs_list = []
    np_head_probs_list = []
    fmaps_50 = []

    for i in range(n_test):
        sample = x_all[i : i + 1]
        interp_base.set_tensor(in_base, sample)
        interp_base.invoke()
        p_base = interp_base.get_tensor(out_base)[0].copy()

        interp_xai.set_tensor(in_xai, sample)
        interp_xai.invoke()
        fmap = interp_xai.get_tensor(out_fmap_idx)[0].copy()
        p_xai = interp_xai.get_tensor(out_probs_idx)[0].copy()

        # Rekonstruksi softmax(head(GAP(A))) di NumPy
        g = np.mean(fmap, axis=(0, 1))
        h = np.maximum(g @ fc1_k + fc1_b, 0.0)
        z = h @ probs_k + probs_b
        p_np = _softmax_np(z)

        base_probs_list.append(p_base)
        xai_probs_list.append(p_xai)
        np_head_probs_list.append(p_np)
        if i < 50:
            fmaps_50.append(fmap)

    base_probs = np.stack(base_probs_list, axis=0)
    xai_probs = np.stack(xai_probs_list, axis=0)
    np_head_probs = np.stack(np_head_probs_list, axis=0)

    # (a) Paritas probs XAI vs coffee_cnn.tflite
    argmax_agree = float(np.mean(np.argmax(base_probs, axis=1) == np.argmax(xai_probs, axis=1)))
    max_diff_xai_vs_base = float(np.max(np.abs(base_probs - xai_probs)))

    # (b) Paritas softmax(head(GAP(A))) NumPy vs probs XAI
    max_diff_np_head = float(np.max(np.abs(np_head_probs - xai_probs)))

    # (c) Paritas CAM analitik NumPy vs CAM tf.GradientTape (logit sebelum softmax) pada 50 citra test pertama
    logit_layer = keras.layers.Dense(4, activation=None, name="probs_logit")
    b4_tensor = base_model.get_layer("b4_pool").output
    gap_tensor = base_model.get_layer("gap")(b4_tensor)
    fc1_tensor = base_model.get_layer("fc1")(gap_tensor)
    logits_tensor = logit_layer(fc1_tensor)
    logit_layer.set_weights([probs_k, probs_b])
    grad_model = keras.Model(inputs=base_model.inputs, outputs=[b4_tensor, logits_tensor])

    cam_diffs: list[float] = []
    for i in range(50):
        sample_tf = tf.convert_to_tensor(x_all[i : i + 1], dtype=tf.float32)
        cls_idx = int(np.argmax(xai_probs[i]))
        with tf.GradientTape() as tape:
            conv_out, logits = grad_model(sample_tf, training=False)
            tape.watch(conv_out)
            loss_c = logits[:, cls_idx]
        grads = tape.gradient(loss_c, conv_out)[0].numpy()  # (8, 8, 256)
        weights_tf = np.mean(grads, axis=(0, 1))
        cam_tf = np.maximum(np.tensordot(conv_out[0].numpy(), weights_tf, axes=([2], [0])), 0.0)
        if np.max(cam_tf) > 1e-8:
            cam_tf = cam_tf / np.max(cam_tf)
        else:
            cam_tf = np.zeros((8, 8), dtype=np.float32)

        cam_np = compute_analytic_cam_np(fmaps_50[i], fc1_k, fc1_b, probs_k, cls_idx)
        cam_diffs.append(float(np.max(np.abs(cam_np - cam_tf))))

    max_cam_diff = float(np.max(cam_diffs))
    mean_cam_diff = float(np.mean(cam_diffs))
    xai_size_bytes = Path(xai_tflite_path).stat().st_size if hasattr(xai_tflite_path, "stat") else os.path.getsize(xai_tflite_path)

    passed = (
        argmax_agree == 1.0
        and max_diff_xai_vs_base < 1e-5
        and max_diff_np_head < 1e-4
        and max_cam_diff < 1e-3
        and xai_size_bytes <= 3 * 1024 * 1024
    )

    report = {
        "n_test": n_test,
        "n_cam_verified": 50,
        "a_argmax_agreement_vs_base_tflite": argmax_agree,
        "a_max_prob_diff_vs_base_tflite": max_diff_xai_vs_base,
        "b_max_prob_diff_numpy_head_vs_xai": max_diff_np_head,
        "c_max_cam_abs_diff_numpy_vs_gradtape": max_cam_diff,
        "c_mean_cam_abs_diff_numpy_vs_gradtape": mean_cam_diff,
        "xai_tflite_size_bytes": xai_size_bytes,
        "xai_tflite_size_mb": round(xai_size_bytes / (1024 * 1024), 2),
        "head_weights_size_bytes": int(os.path.getsize(head_npz_path)),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
    }
    out_json = REPORTS_DIR / "xai_parity.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== UJI PARITAS GRAD-CAM XAI (T8.1 / FR-12.3) ===")
    print(f"(a) Argmax XAI vs Base TFLite : {argmax_agree*100:.2f}% (max diff: {max_diff_xai_vs_base:.3e}, target < 1e-5)")
    print(f"(b) Head NumPy vs XAI Probs   : max diff {max_diff_np_head:.3e} (target < 1e-4)")
    print(f"(c) CAM NumPy vs GradientTape : max diff {max_cam_diff:.3e} (target < 1e-3)")
    print(f"Ukuran coffee_cnn_xai.tflite  : {report['xai_tflite_size_mb']:.2f} MB (target <= 3 MB)")
    print(f"Status                        : {report['status']}")
    if not passed:
        raise RuntimeError(f"Verifikasi paritas XAI gagal: {report}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export model XAI TFLite dan bobot kepala Grad-CAM")
    parser.add_argument("--verify", action="store_true", help="Verifikasi paritas XAI pada test set")
    args = parser.parse_args()
    export_xai_artifacts(verify=True if args.verify else True)


if __name__ == "__main__":
    from pathlib import Path
    main()
