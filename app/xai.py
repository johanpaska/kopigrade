"""Analytical Grad-CAM computation and server-side heatmap overlay rendering."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


# Colormap stops matching tokens.css (§3.1 PRD v1.1):
# 0.00 -> rgba(31, 77, 58, 0)       (--heat-0)
# 0.40 -> rgba(31, 77, 58, 89)      (--heat-1, alpha 0.35 * 255 = 89.25)
# 0.65 -> rgba(217, 164, 65, 150)   (--heat-2, #d9a441)
# 0.85 -> rgba(194, 87, 31, 175)    (--heat-3, #c2571f)
# 1.00 -> rgba(138, 44, 22, 190)    (--heat-4, #8a2c16)
_STOP_POS = np.array([0.00, 0.40, 0.65, 0.85, 1.00], dtype=np.float32)
_STOP_RGBA = np.array(
    [
        [31.0, 77.0, 58.0, 0.0],
        [31.0, 77.0, 58.0, 89.0],
        [217.0, 164.0, 65.0, 150.0],
        [194.0, 87.0, 31.0, 175.0],
        [138.0, 44.0, 22.0, 190.0],
    ],
    dtype=np.float32,
)


def load_head_weights(npz_path: Path) -> dict[str, np.ndarray]:
    """Load exported head weights (`fc1` and `probs` kernel/bias) from an `.npz` file."""
    with np.load(npz_path, allow_pickle=False) as data:
        return {
            "fc1_kernel": np.asarray(data["fc1_kernel"], dtype=np.float32),
            "fc1_bias": np.asarray(data["fc1_bias"], dtype=np.float32),
            "probs_kernel": np.asarray(data["probs_kernel"], dtype=np.float32),
            "probs_bias": np.asarray(data["probs_bias"], dtype=np.float32),
        }


def compute_gradcam(
    feature_map: np.ndarray,
    head: dict[str, np.ndarray],
    class_index: int,
) -> np.ndarray:
    """Compute exact analytical Grad-CAM on the (8, 8, 256) `b4_pool` feature map.

    Args:
        feature_map: Array of shape `(8, 8, 256)` or `(1, 8, 8, 256)` float32.
        head: Dictionary with `fc1_kernel`, `fc1_bias`, `probs_kernel`, `probs_bias`.
        class_index: Target class index in `0..3`.

    Returns:
        `(8, 8)` float32 array normalized to `[0, 1]`, or all zeros if max <= 1e-8.
    """
    arr = np.asarray(feature_map, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (8, 8, 256):
        raise ValueError(f"Expected feature_map shape (8, 8, 256), got {arr.shape}")

    w1 = head["fc1_kernel"]
    b1 = head["fc1_bias"]
    w2 = head["probs_kernel"]

    # g = GAP(A) in R^256
    g = np.mean(arr, axis=(0, 1))
    # h = W1^T g + b1 in R^128
    h = g @ w1 + b1
    relu_mask = (h > 0.0).astype(np.float32)

    # dz_c / dg = W1 (W2[:, c] * 1[h > 0]) in R^256
    dz_dh = w2[:, int(class_index)] * relu_mask
    dz_dg = w1 @ dz_dh

    # alpha_k = (1 / 64) * dz_c / dg_k
    alpha = dz_dg / 64.0
    cam = np.tensordot(arr, alpha, axes=([2], [0])).astype(np.float32)
    cam = np.maximum(cam, 0.0)

    max_val = float(np.max(cam))
    if max_val > 1e-8:
        cam = cam / max_val
    else:
        cam = np.zeros((8, 8), dtype=np.float32)
    return cam.astype(np.float32)


def cam_to_nested_list(cam: np.ndarray) -> list[list[float]]:
    """Serialize an `(8, 8)` CAM array into a nested list rounded to 4 decimals."""
    arr = np.asarray(cam, dtype=np.float32)
    return [[round(float(val), 4) for val in row] for row in arr]


def nested_list_to_cam(data: Any) -> np.ndarray | None:
    """Deserialize an `(8, 8)` nested list into a float32 NumPy array in `[0, 1]`."""
    if not data or not isinstance(data, list):
        return None
    try:
        arr = np.asarray(data, dtype=np.float32)
    except (ValueError, TypeError):
        return None
    if arr.shape != (8, 8):
        return None
    return np.clip(arr, 0.0, 1.0)


def _apply_colormap(cam_2d: np.ndarray) -> np.ndarray:
    """Map a 2D float32 array in `[0, 1]` to an `(H, W, 4)` uint8 RGBA heatmap."""
    flat = np.clip(cam_2d.ravel(), 0.0, 1.0)
    rgba = np.empty((flat.size, 4), dtype=np.float32)
    for ch in range(4):
        rgba[:, ch] = np.interp(flat, _STOP_POS, _STOP_RGBA[:, ch])
    return np.clip(np.rint(rgba), 0, 255).astype(np.uint8).reshape(cam_2d.shape + (4,))


def render_overlay(display_img: Image.Image, cam: np.ndarray) -> Image.Image:
    """Render the Grad-CAM heatmap overlay onto `display_img` preserving exact `(W, H)`."""
    arr = np.asarray(cam, dtype=np.float32)
    if arr.shape != (8, 8):
        raise ValueError(f"Expected CAM shape (8, 8), got {arr.shape}")

    width, height = display_img.size
    cam_img = Image.fromarray(np.clip(arr, 0.0, 1.0), mode="F")
    cam_resized = cam_img.resize((width, height), resample=Image.Resampling.BICUBIC)
    cam_2d = np.clip(np.asarray(cam_resized, dtype=np.float32), 0.0, 1.0)

    heatmap_rgba = _apply_colormap(cam_2d)
    overlay_layer = Image.fromarray(heatmap_rgba, mode="RGBA")
    base_rgba = display_img.convert("RGBA")
    composited = Image.alpha_composite(base_rgba, overlay_layer)
    return composited.convert("RGB")
