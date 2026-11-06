"""Predictor singleton untuk inferensi model CNN KopiGrade (T3.2)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from app.utils import format_percent
from src.config import IMG_SIZE
from src.preprocess import preprocess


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
    """ Pembungkus model CNN kustom (TFLite / Keras) dengan preprocessing identik training."""

    def __init__(
        self,
        backend: str,
        tflite_path: Path,
        keras_path: Path,
        labels_path: Path,
        model_card_path: Path,
        low_confidence_threshold: float = 0.60,
    ) -> None:
        self.backend_requested = backend.lower()
        self.tflite_path = Path(tflite_path)
        self.keras_path = Path(keras_path)
        self.labels_path = Path(labels_path)
        self.model_card_path = Path(model_card_path)
        self.low_confidence_threshold = float(low_confidence_threshold)
        self._infer_lock = threading.Lock()

        if not self.labels_path.exists():
            raise FileNotFoundError(f"File label tidak ditemukan: {self.labels_path}")
        self.labels: list[dict[str, Any]] = json.loads(self.labels_path.read_text(encoding="utf-8"))
        self.labels.sort(key=lambda item: int(item["index"]))

        self.model_card: dict[str, Any] = (
            json.loads(self.model_card_path.read_text(encoding="utf-8"))
            if self.model_card_path.exists()
            else {"version": "1.0.0-s2", "input_size": [IMG_SIZE, IMG_SIZE, 3]}
        )
        self.model_version: str = str(self.model_card.get("version", "1.0.0-s2"))

        self._interpreter = None
        self._input_index: int = 0
        self._output_index: int = 0
        self._keras_model = None
        self.active_backend: str = ""

        self._load_and_warmup()

    def _load_and_warmup(self) -> None:
        if self.backend_requested == "tflite" and self.tflite_path.exists():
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
                f"Model tidak ditemukan di {self.tflite_path} maupun {self.keras_path}"
            )

        # Warm-up dengan input nol
        dummy = np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
        _ = self._raw_predict(dummy)

    def _raw_predict(self, batch: np.ndarray) -> np.ndarray:
        with self._infer_lock:
            if self._interpreter is not None:
                self._interpreter.set_tensor(self._input_index, batch)
                self._interpreter.invoke()
                probs = self._interpreter.get_tensor(self._output_index)[0].copy()
                return probs
            probs = self._keras_model.predict(batch, verbose=0)[0]
            return np.asarray(probs, dtype=np.float32)

    def predict(self, image_source: Any) -> dict[str, Any]:
        """Melakukan preprocessing identik training dan mengembalikan hasil prediksi terstruktur."""
        t0 = time.perf_counter()
        batch = preprocess(image_source)
        probs = self._raw_predict(batch)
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
                )
    return _PREDICTOR_INSTANCE


def reset_predictor() -> None:
    """Mereset singleton predictor (digunakan pada pengujian)."""
    global _PREDICTOR_INSTANCE
    with _PREDICTOR_LOCK:
        _PREDICTOR_INSTANCE = None
