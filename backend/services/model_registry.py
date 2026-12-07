from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.storage.database import Database
from backend.storage.files import compute_sha256_file
from ml.utils.config import load_labels


class ModelRegistryService:
    """Manages versioned mobile TFLite and cloud Keras model metadata and file resolution."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        if self.settings.cloud_model_dir is not None:
            self.settings.cloud_model_dir.mkdir(parents=True, exist_ok=True)

    def _target_dir(self, target: str) -> Path:
        if target == "cloud":
            assert self.settings.cloud_model_dir is not None
            return self.settings.cloud_model_dir
        if target == "mobile":
            return self.settings.model_dir
        raise ValueError(f"Unsupported model target: {target}")

    def _read_metrics(self, tag: str) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        results_dir = self.settings.results_dir or (self.settings.repo_root / "results")
        for key, filename in (
            ("realwaste", f"metrics_{tag}_realwaste.json"),
            ("trashnet", f"metrics_{tag}_trashnet.json"),
        ):
            metric_file = results_dir / filename
            if metric_file.exists():
                loaded = json.loads(metric_file.read_text(encoding="utf-8"))
                metrics[key] = {
                    "accuracy": loaded.get("accuracy"),
                    "macro_f1": loaded.get("macro_f1"),
                }
        return metrics

    def _bootstrap_mobile_version(
        self, version: str, filename: str, *, is_active: bool
    ) -> dict[str, Any] | None:
        tflite_path = self.settings.model_dir / filename
        if not tflite_path.exists():
            return None

        class_names, _ = load_labels(self.settings.labels_path)
        compat_path = tflite_path.with_suffix(".compatibility.json")
        input_shape = [1, 224, 224, 3]
        input_dtype = "float32"
        metrics = self._read_metrics(version)
        if compat_path.exists():
            compat = json.loads(compat_path.read_text(encoding="utf-8"))
            input_shape = compat.get("input_shape", input_shape)
            raw_dtype = str(compat.get("input_dtype", "float32"))
            input_dtype = "float32" if "float32" in raw_dtype else raw_dtype
            if "max_prediction_difference" in compat:
                metrics["max_tflite_difference"] = compat["max_prediction_difference"]

        return self.db.upsert_model_version(
            version=version,
            target="mobile",
            architecture="MobileNetV3-Small",
            file_path=tflite_path.name,
            sha256=compute_sha256_file(tflite_path),
            size_bytes=tflite_path.stat().st_size,
            input_shape=input_shape,
            input_dtype=input_dtype,
            preprocessing="rgb_224x224_float32_0_255",
            class_names=class_names,
            metrics=metrics,
            is_active=is_active,
            approved=True,
        )

    def bootstrap_default_model(self) -> dict[str, Any] | None:
        if self.db.list_model_versions(target="mobile"):
            return self.db.get_latest_active_model(target="mobile")

        has_v2 = (self.settings.model_dir / "mobilenet_v2.tflite").exists()
        self._bootstrap_mobile_version("v1", "mobilenet_v1.tflite", is_active=not has_v2)
        if has_v2:
            self._bootstrap_mobile_version("v2", "mobilenet_v2.tflite", is_active=True)
        return self.db.get_latest_active_model(target="mobile")

    def bootstrap_cloud_model(self) -> dict[str, Any] | None:
        if self.db.list_model_versions(target="cloud"):
            return self.db.get_latest_active_model(target="cloud")

        cloud_dir = self._target_dir("cloud")
        keras_path = cloud_dir / "efficientnet_b0.keras"
        if not keras_path.exists():
            return None

        class_names, _ = load_labels(self.settings.labels_path)
        return self.db.upsert_model_version(
            version="cloud-v1",
            target="cloud",
            architecture="EfficientNetB0",
            file_path=keras_path.name,
            sha256=compute_sha256_file(keras_path),
            size_bytes=keras_path.stat().st_size,
            input_shape=[1, 224, 224, 3],
            input_dtype="float32",
            preprocessing="rgb_224x224_float32_0_255",
            class_names=class_names,
            metrics=self._read_metrics("cloud"),
            is_active=True,
            approved=True,
        )

    def next_version(self, target: str) -> str:
        if target == "mobile":
            prefix = "v"
            floor = 1
        elif target == "cloud":
            prefix = "cloud-v"
            floor = 0
        else:
            raise ValueError(f"Unsupported model target: {target}")

        pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
        highest = floor
        for row in self.db.list_model_versions(target=target):
            match = pattern.match(str(row["version"]))
            if match:
                highest = max(highest, int(match.group(1)))

        candidate_num = highest + 1
        target_dir = self._target_dir(target)
        while True:
            candidate = f"{prefix}{candidate_num}"
            if target == "mobile":
                exists_on_disk = (
                    (target_dir / f"mobilenet_{candidate}.tflite").exists()
                    or (target_dir / f"mobilenet_{candidate}.keras").exists()
                )
            else:
                exists_on_disk = (target_dir / f"efficientnet_b0_{candidate}.keras").exists()
            if not exists_on_disk and self.db.get_model_version(candidate) is None:
                return candidate
            candidate_num += 1

    def register_mobile_candidate(self, version: str, tflite_path: Path) -> dict[str, Any]:
        resolved = tflite_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Candidate mobile TFLite file not found: {resolved}")

        class_names, _ = load_labels(self.settings.labels_path)
        metrics = self._read_metrics(version)
        compat_path = resolved.with_suffix(".compatibility.json")
        input_shape = [1, 224, 224, 3]
        input_dtype = "float32"
        if compat_path.exists():
            compat = json.loads(compat_path.read_text(encoding="utf-8"))
            input_shape = compat.get("input_shape", input_shape)
            raw_dtype = str(compat.get("input_dtype", "float32"))
            input_dtype = "float32" if "float32" in raw_dtype else raw_dtype
            if "max_prediction_difference" in compat:
                metrics["max_tflite_difference"] = compat["max_prediction_difference"]

        return self.db.upsert_model_version(
            version=version,
            target="mobile",
            architecture="MobileNetV3-Small",
            file_path=resolved.name,
            sha256=compute_sha256_file(resolved),
            size_bytes=resolved.stat().st_size,
            input_shape=input_shape,
            input_dtype=input_dtype,
            preprocessing="rgb_224x224_float32_0_255",
            class_names=class_names,
            metrics=metrics,
            is_active=False,
            approved=False,
        )

    def register_trained_cloud_model(self, version: str, keras_path: Path) -> dict[str, Any]:
        resolved = keras_path.resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Trained cloud Keras model not found: {resolved}")

        metrics = self._read_metrics("cloud")
        active = self.db.get_latest_active_model(target="cloud")
        if active is None:
            should_activate = True
        else:
            new_acc = (metrics.get("realwaste") or {}).get("accuracy")
            active_acc = ((active.get("metrics") or {}).get("realwaste") or {}).get("accuracy")
            should_activate = (
                new_acc is not None
                and active_acc is not None
                and float(new_acc) >= float(active_acc)
            )

        class_names, _ = load_labels(self.settings.labels_path)
        return self.db.upsert_model_version(
            version=version,
            target="cloud",
            architecture="EfficientNetB0",
            file_path=resolved.name,
            sha256=compute_sha256_file(resolved),
            size_bytes=resolved.stat().st_size,
            input_shape=[1, 224, 224, 3],
            input_dtype="float32",
            preprocessing="rgb_224x224_float32_0_255",
            class_names=class_names,
            metrics=metrics,
            is_active=should_activate,
            approved=should_activate,
        )

    def publish_model(
        self,
        *,
        version: str,
        target: str = "mobile",
        architecture: str,
        file_name: str,
        preprocessing: str,
        metrics: dict[str, Any],
        approved: bool,
    ) -> dict[str, Any]:
        base_dir = self._target_dir(target).resolve()
        clean_name = Path(file_name).name
        model_path = (base_dir / clean_name).resolve()
        if not model_path.is_relative_to(base_dir):
            raise ValueError("Invalid model file path")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found in {target} model_dir: {clean_name}")

        class_names, _ = load_labels(self.settings.labels_path)
        return self.db.upsert_model_version(
            version=version,
            target=target,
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
        base_dir = self._target_dir(str(record.get("target", "mobile"))).resolve()
        file_path = (base_dir / record["file_path"]).resolve()
        if not file_path.is_relative_to(base_dir) or not file_path.exists():
            raise FileNotFoundError(f"Model artifact missing on disk for version: {version}")
        return record, file_path
