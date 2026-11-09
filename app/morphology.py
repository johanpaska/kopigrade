"""Classical NumPy image processing for supporting bean morphology and color metrics (T8.4 / F-16).

Strictly classical image processing using pure NumPy + Pillow on the 128x128 model image.
Does NOT affect CNN classification, confidence, or lot status.
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.config import IMG_SIZE
from src.preprocess import load_image, to_model_image


def _otsu_threshold(values: np.ndarray) -> float:
    """Compute Otsu threshold on a float array in [0, 255] using a 256-bin histogram."""
    clipped = np.clip(values, 0.0, 255.0).ravel()
    hist, _ = np.histogram(clipped, bins=256, range=(0.0, 256.0))
    total = float(clipped.size)
    if total == 0:
        return 12.0

    prob = hist.astype(np.float64) / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256, dtype=np.float64))
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    return float(np.argmax(sigma_b2))


def _largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected foreground component using BFS."""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    best_coords: list[tuple[int, int]] = []

    ys, xs = np.nonzero(mask)
    for r0, c0 in zip(ys.tolist(), xs.tolist()):
        if visited[r0, c0]:
            continue
        visited[r0, c0] = True
        queue: deque[tuple[int, int]] = deque([(r0, c0)])
        comp: list[tuple[int, int]] = []
        while queue:
            r, c = queue.popleft()
            comp.append((r, c))
            if r > 0 and mask[r - 1, c] and not visited[r - 1, c]:
                visited[r - 1, c] = True
                queue.append((r - 1, c))
            if r + 1 < h and mask[r + 1, c] and not visited[r + 1, c]:
                visited[r + 1, c] = True
                queue.append((r + 1, c))
            if c > 0 and mask[r, c - 1] and not visited[r, c - 1]:
                visited[r, c - 1] = True
                queue.append((r, c - 1))
            if c + 1 < w and mask[r, c + 1] and not visited[r, c + 1]:
                visited[r, c + 1] = True
                queue.append((r, c + 1))
        if len(comp) > len(best_coords):
            best_coords = comp

    out = np.zeros((h, w), dtype=bool)
    if best_coords:
        rr, cc = zip(*best_coords)
        out[rr, cc] = True
    return out


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill internal holes in `mask` by flood-filling background from image borders."""
    h, w = mask.shape
    bg_reach = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for r in range(h):
        for c in (0, w - 1):
            if not mask[r, c] and not bg_reach[r, c]:
                bg_reach[r, c] = True
                queue.append((r, c))
    for c in range(w):
        for r in (0, h - 1):
            if not mask[r, c] and not bg_reach[r, c]:
                bg_reach[r, c] = True
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        if r > 0 and not mask[r - 1, c] and not bg_reach[r - 1, c]:
            bg_reach[r - 1, c] = True
            queue.append((r - 1, c))
        if r + 1 < h and not mask[r + 1, c] and not bg_reach[r + 1, c]:
            bg_reach[r + 1, c] = True
            queue.append((r + 1, c))
        if c > 0 and not mask[r, c - 1] and not bg_reach[r, c - 1]:
            bg_reach[r, c - 1] = True
            queue.append((r, c - 1))
        if c + 1 < w and not mask[r, c + 1] and not bg_reach[r, c + 1]:
            bg_reach[r, c + 1] = True
            queue.append((r, c + 1))

    return ~bg_reach


def extract_bean_mask(rgb: np.ndarray) -> np.ndarray:
    """Segment the coffee bean mask from a `(128, 128, 3)` uint8/float32 RGB image (§8.2)."""
    arr = np.asarray(rgb, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    # 1. Luminance (0..255)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 2. Estimate background from 4 px border frame
    border_mask = np.zeros(lum.shape, dtype=bool)
    border_mask[:4, :] = True
    border_mask[-4:, :] = True
    border_mask[:, :4] = True
    border_mask[:, -4:] = True
    bg = float(np.median(lum[border_mask]))

    # 3. Foreground difference (bean is darker than light background)
    diff = np.maximum(bg - lum, 0.0)

    # 4. Otsu threshold on diff with floor 12
    t_otsu = _otsu_threshold(diff)
    thresh = max(t_otsu, 12.0)
    mask = diff > thresh

    # 5. Shadow suppression: low chroma (< 18) and moderate diff (< 2 * thresh)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    shadow = (chroma < 18.0) & (diff < 2.0 * thresh)
    # Only apply shadow suppression if removing shadows still leaves foreground pixels;
    # for synthetic neutral gray shapes with sharp contrast (diff >= 2*thresh), they are kept.
    cand_mask = mask & (~shadow)
    if np.count_nonzero(cand_mask) >= int(0.01 * lum.size):
        mask = cand_mask

    if not np.any(mask):
        return np.zeros(lum.shape, dtype=bool)

    # 6. Largest 4-connected component + hole filling
    lcc = _largest_connected_component(mask)
    filled = _fill_holes(lcc)
    return filled


def compute_boundary(mask: np.ndarray) -> np.ndarray:
    """Return boolean boundary pixels of `mask` (foreground pixels with at least 1 background 4-neighbour)."""
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    padded = np.pad(mask, pad_width=1, mode="constant", constant_values=False)
    eroded = (
        padded[1:-1, 1:-1]
        & padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return mask & (~eroded)


def analyze(image_source: Any, return_mask: bool = False) -> dict[str, Any]:
    """Analyze bean morphology & color on the 128x128 model image (FR-16.1, §8.2)."""
    if isinstance(image_source, Image.Image) and image_source.mode == "RGB" and image_source.size == (IMG_SIZE, IMG_SIZE):
        model_img = image_source
    else:
        loaded = load_image(image_source)
        model_img = to_model_image(loaded, size=IMG_SIZE)

    rgb = np.asarray(model_img, dtype=np.float32)
    mask = extract_bean_mask(rgb)
    total_px = float(IMG_SIZE * IMG_SIZE)
    area_px = int(np.count_nonzero(mask))
    area_pct = (area_px / total_px) * 100.0

    if area_px < 10:
        result: dict[str, Any] = {
            "reliable": False,
            "area_pct": round(area_pct, 2),
            "aspect_ratio": 1.0,
            "roundness": 0.0,
            "mean_rgb": "#000000",
            "brightness": 0.0,
            "uniformity": 0.0,
            "dark_pct": 0.0,
            "border_touch_ratio": 1.0,
        }
        if return_mask:
            result["_mask"] = mask
        return result

    boundary = compute_boundary(mask)
    perimeter = float(max(1, int(np.count_nonzero(boundary))))

    # Touching image border check
    img_edge = np.zeros_like(mask, dtype=bool)
    img_edge[0, :] = True
    img_edge[-1, :] = True
    img_edge[:, 0] = True
    img_edge[:, -1] = True
    border_touch_px = int(np.count_nonzero(boundary & img_edge))
    border_touch_ratio = border_touch_px / perimeter

    # PCA eigenvalues of mask coordinates for aspect_ratio
    ys, xs = np.nonzero(mask)
    coords = np.column_stack((xs.astype(np.float64), ys.astype(np.float64)))
    if coords.shape[0] >= 3:
        cov = np.cov(coords, rowvar=False)
        eigvals = np.linalg.eigvalsh(cov)
        l_min = max(float(eigvals[0]), 1e-6)
        l_max = max(float(eigvals[1]), l_min)
        aspect_ratio = float(np.sqrt(l_max / l_min))
    else:
        aspect_ratio = 1.0

    # Roundness = 4 * pi * A / P^2 (clipped <= 1.0)
    roundness = float(min(1.0, (4.0 * np.pi * float(area_px)) / (perimeter * perimeter)))

    # Color & luminance metrics inside mask
    r_m = rgb[:, :, 0][mask]
    g_m = rgb[:, :, 1][mask]
    b_m = rgb[:, :, 2][mask]
    lum_m = 0.299 * r_m + 0.587 * g_m + 0.114 * b_m

    mean_r = int(np.clip(round(float(np.mean(r_m))), 0, 255))
    mean_g = int(np.clip(round(float(np.mean(g_m))), 0, 255))
    mean_b = int(np.clip(round(float(np.mean(b_m))), 0, 255))
    mean_hex = f"#{mean_r:02X}{mean_g:02X}{mean_b:02X}"

    brightness = float(np.mean(lum_m) / 255.0 * 100.0)
    std_lum = float(np.std(lum_m))
    uniformity = float(max(0.0, 100.0 - min(100.0, std_lum / 0.64)))
    dark_pct = float(np.mean(lum_m < 60.0) * 100.0)

    # Reliability check (§8.2 step 8)
    reliable = bool(3.0 <= area_pct <= 85.0 and border_touch_ratio <= 0.25)

    result = {
        "reliable": reliable,
        "area_pct": round(area_pct, 2),
        "aspect_ratio": round(aspect_ratio, 3),
        "roundness": round(roundness, 3),
        "mean_rgb": mean_hex,
        "brightness": round(brightness, 2),
        "uniformity": round(uniformity, 2),
        "dark_pct": round(dark_pct, 2),
        "border_touch_ratio": round(border_touch_ratio, 4),
    }
    if return_mask:
        result["_mask"] = mask
    return result


def shape_descriptor(aspect_ratio: float, morph_ref: dict[str, Any] | None = None) -> str:
    """Return data-driven shape descriptor ('membulat', 'oval', 'lonjong') per FR-16.6."""
    peaberry_med = 1.18
    longberry_med = 1.55
    if morph_ref and "classes" in morph_ref:
        classes_ref = morph_ref["classes"]
        if "peaberry" in classes_ref:
            peaberry_med = float(classes_ref["peaberry"]["aspect_ratio"]["median"])
        if "longberry" in classes_ref:
            longberry_med = float(classes_ref["longberry"]["aspect_ratio"]["median"])
    if aspect_ratio <= peaberry_med:
        return "membulat"
    if aspect_ratio >= longberry_med:
        return "lonjong"
    return "oval"


def load_morph_reference(path: Path) -> dict[str, Any] | None:
    """Load `model/morph_reference.json` if it exists."""
    if not path or not Path(path).exists():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None
