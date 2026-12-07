from __future__ import annotations

import logging
import subprocess
import sys
import uuid
from typing import Any

from backend.config import Settings
from backend.services.model_registry import ModelRegistryService
from backend.storage.database import Database, utc_now_iso

logger = logging.getLogger("ecosort.training")


class TrainingBusyError(RuntimeError):
    """Raised when a training job is already queued or running."""


class InsufficientDataError(ValueError):
    """Raised when there are not enough verified samples to trigger training."""


class TrainingManager:
    """Coordinates cloud and mobile retraining job records."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        registry: ModelRegistryService | None = None,
    ) -> None:
        self.db = db
        self.settings = settings
        self.registry = registry or ModelRegistryService(db, settings)

    def enqueue_job(
        self,
        *,
        model_type: str,
        min_new_samples: int,
        dry_run: bool,
        notes: str | None,
    ) -> dict[str, Any]:
        if self.db.has_running_training_job():
            raise TrainingBusyError("A training job is already queued or running")

        verified_count = self.db.count_verified_feedback()
        if not dry_run and verified_count < min_new_samples:
            raise InsufficientDataError(
                f"Insufficient verified feedback samples: {verified_count} < {min_new_samples}"
            )

        job_id = f"train-{uuid.uuid4().hex[:12]}"
        return self.db.create_training_job(
            job_id=job_id,
            model_type=model_type,
            dry_run=dry_run,
            triggered_samples=verified_count,
            notes=notes,
        )

    def _run_ml_script(self, script_name: str, extra_args: list[str] | None = None) -> None:
        script_path = self.settings.repo_root / "ml" / script_name
        if not script_path.exists():
            raise FileNotFoundError(f"Training script not found: {script_path}")

        results_dir = self.settings.results_dir or (self.settings.repo_root / "results")
        cmd = [
            sys.executable,
            str(script_path),
            "--db-path",
            str(self.settings.database_path),
            "--storage-dir",
            str(self.settings.storage_dir),
            "--data-root",
            str(self.settings.repo_root),
            "--results-dir",
            str(results_dir),
        ]
        if extra_args:
            cmd.extend(extra_args)
        result = subprocess.run(
            cmd,
            cwd=str(self.settings.repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            tail = (result.stderr or result.stdout)[-1000:]
            raise RuntimeError(f"{script_name} failed (code {result.returncode}): {tail}")

    def execute_job(self, job_id: str) -> None:
        job = self.db.get_training_job(job_id)
        if not job:
            return

        self.db.update_training_job(job_id, status="running", started_at=utc_now_iso())
        try:
            if job["dry_run"]:
                logger.info("Completed dry-run training job %s", job_id)
                self.db.update_training_job(
                    job_id,
                    status="completed",
                    finished_at=utc_now_iso(),
                )
                return

            model_type = str(job["model_type"])
            produced: list[str] = []
            if model_type in ("cloud", "all"):
                cloud_version = self.registry.next_version("cloud")
                assert self.settings.cloud_model_dir is not None
                cloud_out = self.settings.cloud_model_dir / f"efficientnet_b0_{cloud_version}.keras"
                cloud_out.parent.mkdir(parents=True, exist_ok=True)
                self._run_ml_script("05_train_cloud_model.py", ["--output", str(cloud_out)])
                self.registry.register_trained_cloud_model(cloud_version, cloud_out)
                produced.append(cloud_version)
            if model_type in ("mobile", "all"):
                mobile_version = self.registry.next_version("mobile")
                keras_out = self.settings.model_dir / f"mobilenet_{mobile_version}.keras"
                tflite_out = self.settings.model_dir / f"mobilenet_{mobile_version}.tflite"
                self._run_ml_script(
                    "06_retrain_mobile_model.py",
                    [
                        "--version",
                        mobile_version,
                        "--output",
                        str(keras_out),
                        "--tflite-output",
                        str(tflite_out),
                    ],
                )
                self.registry.register_mobile_candidate(mobile_version, tflite_out)
                produced.append(mobile_version)

            self.db.update_training_job(
                job_id,
                status="completed",
                produced_versions=",".join(produced) or None,
                finished_at=utc_now_iso(),
            )
        except Exception as exc:
            logger.exception("Training job %s failed", job_id)
            self.db.update_training_job(
                job_id,
                status="failed",
                error_message=str(exc),
                finished_at=utc_now_iso(),
            )
