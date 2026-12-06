from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.storage.database import Database
from backend.storage.files import compute_sha256_file
from ml.utils.config import load_labels


class ModelRegistryService:
    """Manages versioned TFLite model metadata and file resolution."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)

    def bootstrap_default_model(self) -> dict[str, Any] | None:
        if self.db.list_model_versions():
            return self.db.get_latest_active_model()

        tflite_path = self.settings.model_dir / "mobilenet_v1.tflite"
        if not tflite_path.exists():
            return None

        class_names, _ = load_labels(self.settings.labels_path)
        compat_path = self.settings.model_dir / "mobilenet_v1.compatibility.json"
        input_shape = [1, 224, 224, 3]
        input_dtype = "float32"
        if compat_path.exists():
            compat = json.loads(compat_path.read_text(encoding="utf-8"))
            input_shape = compat.get("input_shape", input_shape)
            raw_dtype = str(compat.get("input_dtype", "float32"))
            input_dtype = "float32" if "float32" in raw_dtype else raw_dtype

        metrics: dict[str, Any] = {}
        results_dir = self.settings.repo_root / "results"
        for key, filename in (
            ("realwaste", "metrics_v1_realwaste.json"),
            ("trashnet", "metrics_v1_trashnet.json"),
        ):
            metric_file = results_dir / filename
            if metric_file.exists():
                loaded = json.loads(metric_file.read_text(encoding="utf-8"))
                metrics[key] = {
                    "accuracy": loaded.get("accuracy"),
                    "macro_f1": loaded.get("macro_f1"),
                }

        return self.db.upsert_model_version(
            version="v1",
            architecture="MobileNetV3-Small",
            file_path=tflite_path.name,
            sha256=compute_sha256_file(tflite_path),
            size_bytes=tflite_path.stat().st_size,
            input_shape=input_shape,
            input_dtype=input_dtype,
            preprocessing="rgb_224x224_float32_0_255",
            class_names=class_names,
            metrics=metrics,
            is_active=True,
            approved=True,
        )

    def publish_model(
        self,
        *,
        version: str,
        architecture: str,
        file_name: str,
        preprocessing: str,
        metrics: dict[str, Any],
        approved: bool,
    ) -> dict[str, Any]:
        clean_name = Path(file_name).name
        model_path = (self.settings.model_dir / clean_name).resolve()
        if not model_path.is_relative_to(self.settings.model_dir.resolve()):
            raise ValueError("Invalid model file path")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found in model_dir: {clean_name}")

        class_names, _ = load_labels(self.settings.labels_path)
        return self.db.upsert_model_version(
            version=version,
            architecture=architecture,
            file_path=clean_name,
            sha256=compute_sha256_file(model_path),
            size_bytes=model_path.stat().st_size,
            input_shape=[1, 224, 224, 3],
            input_dtype="float32",
            preprocessing=preprocessing,
            class_names=class_names,
            metrics=metrics,
            is_active=approved,
            approved=approved,
        )

    def resolve_model_file(self, version: str) -> tuple[dict[str, Any], Path]:
        record = self.db.get_model_version(version)
        if not record:
            raise FileNotFoundError(f"Model version not found: {version}")
        file_path = (self.settings.model_dir / record["file_path"]).resolve()
        if not file_path.is_relative_to(self.settings.model_dir.resolve()) or not file_path.exists():
            raise FileNotFoundError(f"Model artifact missing on disk for version: {version}")
        return record, file_path
