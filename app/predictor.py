"""Predictor singleton untuk inferensi model CNN KopiGrade (T3.2 + T8.3 Grad-CAM XAI)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from app.morphology import analyze as analyze_morphology
from app.utils import format_percent
from app.xai import cam_to_nested_list, compute_gradcam, load_head_weights
from app.yolo_detector import DEFAULT_CONF_THRESHOLD, DEFAULT_IOU_THRESHOLD, YoloOnnxDetector
from src.config import IMG_SIZE
from src.preprocess import load_image, to_array, to_model_image


def _create_tflite_interpreter(model_path: Path):
    """Mencoba memuat interpreter TFLite dari ai_edge_litert, tflite_runtime, lalu tensorflow.lite."""
    for mod_name in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter"):
        try:
            mod = __import__(mod_name, fromlist=["Interpreter"])
            return mod.Interpreter(model_path=str(model_path)), mod_name
        except ImportError:
            continue
    import tensorflow as tf
    return tf.lite.Interpreter(model_path=str(model_path)), "tensorflow.lite"


class Predictor:
    """Pembungkus model CNN kustom (TFLite / Keras) dengan preprocessing identik training & Grad-CAM."""

    def __init__(
        self,
        backend: str,
        tflite_path: Path,
        keras_path: Path,
        labels_path: Path,
        model_card_path: Path,
        low_confidence_threshold: float = 0.60,
        xai_enabled: bool = True,
        xai_tflite_path: Path | None = None,
        head_weights_path: Path | None = None,
        morph_enabled: bool = True,
        yolo_onnx_path: Path | None = None,
        yolo_conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        yolo_iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    ) -> None:
        self.backend_requested = backend.lower()
        self.yolo_onnx_path = Path(yolo_onnx_path) if yolo_onnx_path else None
        self.yolo_conf_threshold = float(yolo_conf_threshold)
        self.yolo_iou_threshold = float(yolo_iou_threshold)
        self.tflite_path = Path(tflite_path)
        self.keras_path = Path(keras_path)
        self.labels_path = Path(labels_path)
        self.model_card_path = Path(model_card_path)
        self.low_confidence_threshold = float(low_confidence_threshold)
        self.xai_enabled = bool(xai_enabled)
        self.xai_tflite_path = Path(xai_tflite_path) if xai_tflite_path else None
        self.head_weights_path = Path(head_weights_path) if head_weights_path else None
        self.morph_enabled = bool(morph_enabled)
        self._infer_lock = threading.Lock()

        if not self.labels_path.exists():
            raise FileNotFoundError(f"File label tidak ditemukan: {self.labels_path}")
        self.labels: list[dict[str, Any]] = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.labels.sort(key=lambda item: int(item["index"]))

        self.model_card: dict[str, Any] = (
            json.loads(self.model_card_path.read_text(encoding="utf-8"))
            if self.model_card_path.exists()
            else {"version": "2.0.0-yolo11s", "input_size": [640, 640, 3]}
        )
        self.model_version: str = str(self.model_card.get("version", "2.0.0-yolo11s"))

        self._yolo_detector: YoloOnnxDetector | None = None
        self._interpreter = None
        self._input_index: int = 0
        self._output_index: int = 0
        self._fmap_output_index: int | None = None
        self._head_weights: dict[str, np.ndarray] | None = None
        self._keras_model = None
        self.active_backend: str = ""

        self._load_and_warmup()

    def _load_and_warmup(self) -> None:
        use_yolo = (
            self.backend_requested in ("yolo", "yolo_onnx", "onnx")
            and self.yolo_onnx_path is not None
            and self.yolo_onnx_path.exists()
        )
        if use_yolo:
            self._yolo_detector = YoloOnnxDetector(
                self.yolo_onnx_path,
                conf_threshold=self.yolo_conf_threshold,
                iou_threshold=self.yolo_iou_threshold,
            )
            self.active_backend = "yolo11s-onnx (onnxruntime)"
            return

        use_xai_tflite = (
            self.backend_requested in ("tflite", "yolo_onnx")
            and self.xai_enabled
            and self.xai_tflite_path is not None
            and self.xai_tflite_path.exists()
            and self.head_weights_path is not None
            and self.head_weights_path.exists()
        )
        if use_xai_tflite:
            interp, provider = _create_tflite_interpreter(self.xai_tflite_path)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            probs_idx = None
            fmap_idx = None
            for det in interp.get_output_details():
                shape = tuple(int(s) for s in det["shape"])
                if len(shape) == 4 and shape[1:] == (8, 8, 256):
                    fmap_idx = int(det["index"])
                elif len(shape) == 2 and shape[-1] == len(self.labels):
                    probs_idx = int(det["index"])
            if probs_idx is None or fmap_idx is None:
                raise ValueError(
                    f"Output tensor XAI TFLite tidak sesuai shape (1,8,8,256)/(1,{len(self.labels)})"
                )
            self._interpreter = interp
            self._input_index = int(in_det["index"])
            self._output_index = probs_idx
            self._fmap_output_index = fmap_idx
            self._head_weights = load_head_weights(self.head_weights_path)
            self.active_backend = f"tflite-xai ({provider})"
        elif self.backend_requested in ("tflite", "yolo_onnx") and self.tflite_path.exists():
            interp, provider = _create_tflite_interpreter(self.tflite_path)
            interp.allocate_tensors()
            in_det = interp.get_input_details()[0]
            out_det = interp.get_output_details()[0]
            out_classes = int(out_det["shape"][-1])
            if out_classes != len(self.labels):
                raise ValueError(f"Jumlah output TFLite ({out_classes}) != jumlah label ({len(self.labels)})")
            self._interpreter = interp
            self._input_index = int(in_det["index"])
            self._output_index = int(out_det["index"])
            self._fmap_output_index = None
            self._head_weights = None
            self.active_backend = f"tflite ({provider})"
        elif self.keras_path.exists():
            import keras
            model = keras.models.load_model(self.keras_path)
            out_classes = int(model.output_shape[-1])
            if out_classes != len(self.labels):
                raise ValueError(f"Jumlah output Keras ({out_classes}) != jumlah label ({len(self.labels)})")
            self._keras_model = model
            self.active_backend = "keras"
        else:
            raise FileNotFoundError(
                f"Model tidak ditemukan di {self.yolo_onnx_path}, {self.tflite_path}, maupun {self.keras_path}"
            )

        # Warm-up dengan input nol
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        _ = self._raw_predict(dummy)

    def _raw_predict(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        with self._infer_lock:
            if self._interpreter is not None:
                self._interpreter.set_tensor(self._input_index, batch)
                self._interpreter.invoke()
                probs = self._interpreter.get_tensor(self._output_index)[0].copy()
                fmap = None
                if self._fmap_output_index is not None:
                    fmap = self._interpreter.get_tensor(self._fmap_output_index)[0].copy()
                return probs, fmap
            probs = self._keras_model.predict(batch, verbose=0)[0]
            return np.asarray(probs, dtype=np.float32), None

    def _predict_yolo(self, image_source: Any) -> dict[str, Any]:
        """Menjalankan deteksi objek multi-biji YOLO11s ONNX dan menyusun ringkasan terstruktur."""
        t0 = time.perf_counter()
        loaded = load_image(image_source)
        with self._infer_lock:
            detections = self._yolo_detector.detect(loaded)  # type: ignore[union-attr]
        elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))

        n_det = len(detections)
        label_by_key = {m["key"]: m for m in self.labels}

        if n_det == 0:
            # Tidak ada biji kopi yang terdeteksi
            prob_items = [
                {
                    "index": idx,
                    "key": meta["key"],
                    "name": meta["name"],
                    "mutu": int(meta["mutu"]),
                    "prob": 0.0,
                    "prob_text": format_percent(0.0, decimals=1),
                    "bar_width_pct": 0.0,
                }
                for idx, meta in enumerate(self.labels)
            ]
            fallback_meta = label_by_key.get("defect", self.labels[0])
            return {
                "label_key": fallback_meta["key"],
                "label_name": "Tidak terdeteksi",
                "mutu": int(fallback_meta["mutu"]),
                "description": "Tidak ada biji kopi yang terdeteksi pada foto ini.",
                "recommendation": "Pastikan biji kopi terlihat jelas, fokus tajam, dan pencahayaan merata, lalu coba foto ulang.",
                "confidence": 0.0,
                "confidence_text": format_percent(0.0, decimals=1),
                "probabilities": prob_items,
                "low_confidence": True,
                "inference_ms": elapsed_ms,
                "model_version": self.model_version,
                "backend": self.active_backend,
                "cam": None,
                "morph": None,
                "detections": [],
                "detected_count": 0,
            }

        if n_det == 1:
            det = detections[0]
            det_probs = det.get("probabilities", {})
            prob_items = []
            for idx, meta in enumerate(self.labels):
                p_val = float(det_probs.get(meta["key"], 0.0))
                prob_items.append(
                    {
                        "index": idx,
                        "key": meta["key"],
                        "name": meta["name"],
                        "mutu": int(meta["mutu"]),
                        "prob": round(p_val, 6),
                        "prob_text": format_percent(p_val, decimals=1),
                        "bar_width_pct": round(max(1.2, p_val * 100.0), 1) if p_val > 0 else 0.0,
                    }
                )
            prob_items.sort(key=lambda item: item["prob"], reverse=True)
            top_key = det["label_key"]
            top_meta = label_by_key[top_key]
            conf = float(det["confidence"])

            morph_data: dict[str, Any] | None = None
            if self.morph_enabled:
                # Analisis morfologi pada crop area biji (dengan padding 18% agar latar terlihat untuk Otsu)
                orig_w, orig_h = loaded.size
                bx1, by1, bx2, by2 = det["bbox_norm"]
                bw = (bx2 - bx1) * orig_w
                bh = (by2 - by1) * orig_h
                pad = max(bw, bh) * 0.22
                cx1 = max(0, int(round(bx1 * orig_w - pad)))
                cy1 = max(0, int(round(by1 * orig_h - pad)))
                cx2 = min(orig_w, int(round(bx2 * orig_w + pad)))
                cy2 = min(orig_h, int(round(by2 * orig_h + pad)))
                crop_img = loaded.crop((cx1, cy1, cx2, cy2)) if (cx2 - cx1 >= 16 and cy2 - cy1 >= 16) else loaded
                morph_data = analyze_morphology(to_model_image(crop_img, size=IMG_SIZE))

            return {
                "label_key": top_key,
                "label_name": top_meta["name"],
                "mutu": int(top_meta["mutu"]),
                "description": top_meta["description"],
                "recommendation": top_meta["recommendation"],
                "confidence": round(conf, 6),
                "confidence_text": format_percent(conf, decimals=1),
                "probabilities": prob_items,
                "low_confidence": conf < self.low_confidence_threshold,
                "inference_ms": elapsed_ms,
                "model_version": self.model_version,
                "backend": self.active_backend,
                "cam": None,
                "morph": morph_data,
                "detections": detections,
                "detected_count": 1,
            }

        # Multi-biji (>1 biji dalam 1 foto): hitung proporsi komposisi per kelas
        counts = {m["key"]: 0 for m in self.labels}
        for d in detections:
            if d["label_key"] in counts:
                counts[d["label_key"]] += 1

        prob_items = []
        for idx, meta in enumerate(self.labels):
            cnt = counts[meta["key"]]
            ratio = cnt / float(n_det)
            prob_items.append(
                {
                    "index": idx,
                    "key": meta["key"],
                    "name": meta["name"],
                    "mutu": int(meta["mutu"]),
                    "count": cnt,
                    "prob": round(ratio, 6),
                    "prob_text": format_percent(ratio, decimals=1),
                    "bar_width_pct": round(max(1.2, ratio * 100.0), 1) if cnt > 0 else 0.0,
                }
            )
        prob_items.sort(key=lambda item: (item["count"], item["prob"]), reverse=True)
        top_key = prob_items[0]["key"]
        top_meta = label_by_key[top_key]
        avg_conf = sum(float(d["confidence"]) for d in detections) / float(n_det)

        return {
            "label_key": top_key,
            "label_name": top_meta["name"],
            "mutu": int(top_meta["mutu"]),
            "description": top_meta["description"],
            "recommendation": top_meta["recommendation"],
            "confidence": round(avg_conf, 6),
            "confidence_text": format_percent(avg_conf, decimals=1),
            "probabilities": prob_items,
            "low_confidence": avg_conf < self.low_confidence_threshold,
            "inference_ms": elapsed_ms,
            "model_version": self.model_version,
            "backend": self.active_backend,
            "cam": None,
            "morph": None,
            "detections": detections,
            "detected_count": n_det,
        }

    def predict(self, image_source: Any) -> dict[str, Any]:
        """Melakukan preprocessing identik training dan mengembalikan hasil prediksi terstruktur."""
        if self._yolo_detector is not None:
            return self._predict_yolo(image_source)

        t0 = time.perf_counter()
        loaded = load_image(image_source)
        model_img = to_model_image(loaded, size=IMG_SIZE)
        batch = np.expand_dims(to_array(model_img), axis=0)
        probs, fmap = self._raw_predict(batch)
        elapsed_ms = max(1, int(round((time.perf_counter() - t0) * 1000.0)))

        # Normalisasi numerik ringan agar jumlah probabilitas tepat 1.0
        total_p = float(np.sum(probs))
        if total_p > 0:
            probs = probs / total_p

        prob_items: list[dict[str, Any]] = []
        for idx, meta in enumerate(self.labels):
            p_val = float(probs[idx])
            prob_items.append(
                {
                    "index": idx,
                    "key": meta["key"],
                    "name": meta["name"],
                    "mutu": int(meta["mutu"]),
                    "prob": round(p_val, 6),
                    "prob_text": format_percent(p_val, decimals=1),
                    "bar_width_pct": round(max(1.2, p_val * 100.0), 1) if p_val > 0 else 0.0,
                }
            )

        # Urutkan descending berdasarkan probabilitas sesuai D4 & Figma
        prob_items.sort(key=lambda item: item["prob"], reverse=True)
        top = prob_items[0]
        top_meta = next(m for m in self.labels if m["key"] == top["key"])
        conf = float(top["prob"])

        cam_nested: list[list[float]] | None = None
        if fmap is not None and self._head_weights is not None:
            cam_arr = compute_gradcam(fmap, self._head_weights, int(top["index"]))
            cam_nested = cam_to_nested_list(cam_arr)

        morph_data: dict[str, Any] | None = None
        if self.morph_enabled:
            morph_data = analyze_morphology(model_img)

        return {
            "label_key": top["key"],
            "label_name": top["name"],
            "mutu": top["mutu"],
            "description": top_meta["description"],
            "recommendation": top_meta["recommendation"],
            "confidence": round(conf, 6),
            "confidence_text": format_percent(conf, decimals=1),
            "probabilities": prob_items,
            "low_confidence": conf < self.low_confidence_threshold,
            "inference_ms": elapsed_ms,
            "model_version": self.model_version,
            "backend": self.active_backend,
            "cam": cam_nested,
            "morph": morph_data,
        }


_PREDICTOR_INSTANCE: Predictor | None = None
_PREDICTOR_LOCK = threading.Lock()


def get_predictor(app=None) -> Predictor:
    """Mengambil instance singleton Predictor (lazy load sekali per proses)."""
    global _PREDICTOR_INSTANCE
    if _PREDICTOR_INSTANCE is None:
        with _PREDICTOR_LOCK:
            if _PREDICTOR_INSTANCE is None:
                if app is None:
                    from flask import current_app
                    cfg = current_app.config
                else:
                    cfg = app.config
                _PREDICTOR_INSTANCE = Predictor(
                    backend=cfg["MODEL_BACKEND"],
                    tflite_path=Path(cfg["MODEL_TFLITE_PATH"]),
                    keras_path=Path(cfg["MODEL_KERAS_PATH"]),
                    labels_path=Path(cfg["LABELS_PATH"]),
                    model_card_path=Path(cfg["MODEL_CARD_PATH"]),
                    low_confidence_threshold=float(cfg["LOW_CONFIDENCE"]),
                    xai_enabled=bool(cfg.get("XAI_ENABLED", True)),
                    xai_tflite_path=Path(cfg["MODEL_XAI_TFLITE_PATH"]) if cfg.get("MODEL_XAI_TFLITE_PATH") else None,
                    head_weights_path=Path(cfg["HEAD_WEIGHTS_PATH"]) if cfg.get("HEAD_WEIGHTS_PATH") else None,
                    morph_enabled=bool(cfg.get("MORPH_ENABLED", True)),
                    yolo_onnx_path=Path(cfg["MODEL_YOLO_ONNX_PATH"]) if cfg.get("MODEL_YOLO_ONNX_PATH") else None,
                    yolo_conf_threshold=float(cfg.get("YOLO_CONF_THRESHOLD", DEFAULT_CONF_THRESHOLD)),
                    yolo_iou_threshold=float(cfg.get("YOLO_IOU_THRESHOLD", DEFAULT_IOU_THRESHOLD)),
                )
    return _PREDICTOR_INSTANCE


def reset_predictor() -> None:
    """Mereset singleton predictor (digunakan pada pengujian)."""
    global _PREDICTOR_INSTANCE
    with _PREDICTOR_LOCK:
        _PREDICTOR_INSTANCE = None
