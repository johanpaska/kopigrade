"""Detektor objek YOLO11 berbasis ONNX Runtime murni (tanpa torch/ultralytics di produksi)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import CLASSES, CLASS_DISPLAY

YOLO_INPUT_SIZE: int = 640
DEFAULT_CONF_THRESHOLD: float = 0.25
DEFAULT_IOU_THRESHOLD: float = 0.48
MAX_DETECTIONS: int = 50

# Palet warna resmi KopiGrade (selaras dengan tokens.css Figma)
BOX_COLORS: dict[str, tuple[int, int, int]] = {
    "premium": (31, 77, 58),     # #1f4d3a
    "longberry": (77, 93, 26),   # #4d5d1a
    "peaberry": (122, 75, 11),   # #7a4b0b
    "defect": (138, 44, 22),     # #8a2c16
}


def _estimate_border_color(rgb: Image.Image) -> tuple[int, int, int]:
    """Memperkirakan warna latar tepi gambar untuk padding alami saat tidak di-upscale berlebih."""
    arr = np.asarray(rgb, dtype=np.uint8)
    borders = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
    med = np.median(borders, axis=0)
    return (int(med[0]), int(med[1]), int(med[2]))


def letterbox_image(
    img: Image.Image,
    target_size: int = YOLO_INPUT_SIZE,
    pad_color: tuple[int, int, int] | None = None,
    max_upscale: float = 1.15,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Mengubah ukuran citra RGB ke target_size x target_size dengan letterbox menjaga rasio aspek.

    Untuk citra kecil (mis. 128x128 atau 256x256), skala dibatasi oleh max_upscale agar objek biji
    tidak terlihat raksasa di luar rentang skala pelatihan YOLO11s.
    """
    rgb = img.convert("RGB")
    orig_w, orig_h = rgb.size
    raw_scale = min(float(target_size) / float(orig_w), float(target_size) / float(orig_h))
    scale = min(raw_scale, float(max_upscale))
    new_w = max(1, int(round(orig_w * scale)))
    new_h = max(1, int(round(orig_h * scale)))

    resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
    fill = pad_color if pad_color is not None else (_estimate_border_color(rgb) if raw_scale > max_upscale else (114, 114, 114))
    canvas = Image.new("RGB", (target_size, target_size), fill)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]  # (1, 3, H, W)
    return np.ascontiguousarray(tensor), scale, (pad_x, pad_y)


def _nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Non-Maximum Suppression (class-agnostic agar 1 biji tidak terdeteksi ganda lintas kelas)."""
    if boxes.shape[0] == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]

    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if len(keep) >= MAX_DETECTIONS or order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        iou = inter / union
        order = rest[iou <= iou_threshold]
    return keep


class YoloOnnxDetector:
    """Wrapper ringan ONNX Runtime untuk model YOLO11 Object Detection KopiGrade."""

    def __init__(
        self,
        onnx_path: Path,
        input_size: int = YOLO_INPUT_SIZE,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    ) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        self.input_size = int(input_size)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Warm-up sekali saat load
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        self.session.run([self.output_name], {self.input_name: dummy})

    def _run_once(
        self,
        img: Image.Image,
        conf_thr: float,
        iou_thr: float,
        max_upscale: float = 1.15,
    ) -> list[dict[str, Any]]:
        orig_w, orig_h = img.size
        tensor, scale, (pad_x, pad_y) = letterbox_image(img, self.input_size, max_upscale=max_upscale)
        raw_out = self.session.run([self.output_name], {self.input_name: tensor})[0]

        # YOLO11 output shape: (1, 4 + num_classes, N) -> transpose ke (N, 4 + num_classes)
        preds = np.squeeze(raw_out, axis=0)
        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # (8400, 8)

        n_classes = len(CLASSES)
        if preds.ndim != 2 or preds.shape[1] < 4 + n_classes:
            return []

        boxes_xywh = preds[:, :4]
        cls_scores = preds[:, 4 : 4 + n_classes]

        best_cls_idx = np.argmax(cls_scores, axis=1)
        best_scores = cls_scores[np.arange(cls_scores.shape[0]), best_cls_idx]

        mask = best_scores >= conf_thr
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        cls_scores_f = cls_scores[mask]
        best_cls_idx = best_cls_idx[mask]
        best_scores = best_scores[mask]

        # Konversi cx, cy, w, h -> x1, y1, x2, y2 (koordinat letterbox 640x640)
        cx, cy, bw, bh = boxes_xywh[:, 0], boxes_xywh[:, 1], boxes_xywh[:, 2], boxes_xywh[:, 3]
        x1 = (cx - bw / 2.0 - pad_x) / scale
        y1 = (cy - bh / 2.0 - pad_y) / scale
        x2 = (cx + bw / 2.0 - pad_x) / scale
        y2 = (cy + bh / 2.0 - pad_y) / scale

        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        keep_indices = _nms_boxes(boxes_xyxy, best_scores, iou_thr)

        detections: list[dict[str, Any]] = []
        for idx in keep_indices:
            bx1, by1, bx2, by2 = boxes_xyxy[idx]
            if (bx2 - bx1) < 4.0 or (by2 - by1) < 4.0:
                continue
            cls_i = int(best_cls_idx[idx])
            cls_key = CLASSES[cls_i]
            raw_vec = cls_scores_f[idx]
            vec_sum = float(np.sum(raw_vec))
            probs = {
                CLASSES[j]: round(float(raw_vec[j]) / vec_sum, 4) if vec_sum > 1e-8 else (1.0 if j == cls_i else 0.0)
                for j in range(n_classes)
            }
            detections.append(
                {
                    "label_key": cls_key,
                    "label_name": CLASS_DISPLAY[cls_key],
                    "confidence": round(float(best_scores[idx]), 4),
                    "probabilities": probs,
                    "bbox_norm": [
                        round(float(bx1) / float(orig_w), 5),
                        round(float(by1) / float(orig_h), 5),
                        round(float(bx2) / float(orig_w), 5),
                        round(float(by2) / float(orig_h), 5),
                    ],
                }
            )
        return detections

    def detect(
        self,
        img: Image.Image,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> list[dict[str, Any]]:
        """Mendeteksi seluruh biji kopi pada citra RGB dan mengembalikan daftar deteksi terurut."""
        conf_thr = self.conf_threshold if conf_threshold is None else float(conf_threshold)
        iou_thr = self.iou_threshold if iou_threshold is None else float(iou_threshold)

        detections = self._run_once(img, conf_thr, iou_thr, max_upscale=1.15)

        # Jika terdeteksi tepat 1 biji close-up besar (>52% lebar/tinggi frame), jalankan pass skala nyaman
        if len(detections) == 1:
            bx1, by1, bx2, by2 = detections[0]["bbox_norm"]
            orig_w, orig_h = img.size
            raw_scale = min(float(self.input_size) / float(orig_w), float(self.input_size) / float(orig_h))
            eff_scale = min(raw_scale, 1.15)
            box_px = max((bx2 - bx1) * orig_w * eff_scale, (by2 - by1) * orig_h * eff_scale)
            if box_px > 0.52 * self.input_size:
                target_scale = eff_scale * (0.36 * self.input_size / box_px)
                refined = self._run_once(img, conf_thr, iou_thr, max_upscale=target_scale)
                if len(refined) == 1 and refined[0]["confidence"] >= detections[0]["confidence"] - 0.05:
                    return refined

        return detections


def _load_label_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(font_name, font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def render_detections_overlay(img: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Menggambar bounding box berwarna dan label kelas YOLO di atas foto asli."""
    canvas = img.convert("RGB").copy()
    w, h = canvas.size
    draw = ImageDraw.Draw(canvas)

    min_side = min(w, h)
    line_w = max(2, int(round(min_side * 0.0055)))
    font_size = max(12, int(round(min_side * 0.028)))
    font = _load_label_font(font_size)

    for det in detections:
        bbox = det.get("bbox_norm")
        if not bbox or len(bbox) != 4:
            continue
        x1 = int(round(float(bbox[0]) * w))
        y1 = int(round(float(bbox[1]) * h))
        x2 = int(round(float(bbox[2]) * w))
        y2 = int(round(float(bbox[3]) * h))

        key = str(det.get("label_key", "premium"))
        color = BOX_COLORS.get(key, (31, 77, 58))
        name = CLASS_DISPLAY.get(key, key.title())
        conf_pct = f"{float(det.get('confidence', 0.0)) * 100.0:.0f}%"
        tag = f"{name} {conf_pct}"

        # Kotak pembatas utama
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line_w)

        # Label pil di atas (atau di dalam bagian atas jika mentok tepi atas)
        tb = draw.textbbox((0, 0), tag, font=font)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        pad_x = max(4, font_size // 3)
        pad_y = max(2, font_size // 5)
        lbl_h = th + 2 * pad_y
        lbl_w = tw + 2 * pad_x

        ly1 = y1 - lbl_h
        if ly1 < 0:
            ly1 = y1
        lx1 = min(max(0, x1), max(0, w - lbl_w))
        draw.rectangle([lx1, ly1, lx1 + lbl_w, ly1 + lbl_h], fill=color)
        draw.text((lx1 + pad_x, ly1 + pad_y - tb[1]), tag, fill=(255, 255, 255), font=font)

    return canvas
