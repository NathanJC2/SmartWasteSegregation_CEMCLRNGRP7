from __future__ import annotations

import io
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.services.model_registry import ModelRegistryService


class CloudModelUnavailable(RuntimeError):
    """Raised when the cloud inference model or TensorFlow runtime is unavailable."""


class CloudPredictor:
    """Thread-safe lazy loader and predictor for the active Tier 2 cloud Keras model."""

    def __init__(self, registry: ModelRegistryService) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self._loaded_version: str | None = None
        self._model: Any = None

    def _load_model(self, path: Path) -> Any:
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise CloudModelUnavailable(
                "TensorFlow is not installed on this server; cloud inference is unavailable"
            ) from exc
        return tf.keras.models.load_model(path)

    def predict(self, content: bytes) -> dict[str, Any]:
        record = self.registry.db.get_latest_active_model(target="cloud")
        if not record:
            raise CloudModelUnavailable("No active cloud model is registered")

        version = str(record["version"])
        try:
            _, file_path = self.registry.resolve_model_file(version)
        except FileNotFoundError as exc:
            raise CloudModelUnavailable(str(exc)) from exc

        with Image.open(io.BytesIO(content)) as img:
            rgb = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            batch = np.asarray(rgb, dtype=np.float32)[None, ...]

        with self._lock:
            if self._loaded_version != version or self._model is None:
                self._model = self._load_model(file_path)
                self._loaded_version = version
            t0 = time.perf_counter()
            raw_preds = self._model.predict(batch, verbose=0)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        probs = np.asarray(raw_preds, dtype=np.float64).reshape(-1)
        class_names = list(record["class_names"])
        if len(probs) != len(class_names):
            raise CloudModelUnavailable(
                f"Cloud model output size {len(probs)} does not match {len(class_names)} classes"
            )

        top_idx = int(np.argmax(probs))
        return {
            "predicted_label": class_names[top_idx],
            "confidence": float(probs[top_idx]),
            "probabilities": {name: float(probs[i]) for i, name in enumerate(class_names)},
            "model_version": version,
            "architecture": str(record["architecture"]),
            "latency_ms": round(latency_ms, 3),
        }
