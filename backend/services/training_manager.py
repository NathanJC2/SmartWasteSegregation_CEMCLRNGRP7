from __future__ import annotations

import logging
import uuid
from typing import Any

from backend.config import Settings
from backend.storage.database import Database, utc_now_iso

logger = logging.getLogger("ecosort.training")


class TrainingBusyError(RuntimeError):
    """Raised when a training job is already queued or running."""


class InsufficientDataError(ValueError):
    """Raised when there are not enough verified samples to trigger training."""


class TrainingManager:
    """Coordinates cloud and mobile retraining job records."""

    def __init__(self, db: Database, settings: Settings) -> None:
        self.db = db
        self.settings = settings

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

            cloud_script = self.settings.repo_root / "ml" / "05_train_cloud_model.py"
            mobile_script = self.settings.repo_root / "ml" / "06_retrain_mobile_model.py"
            if not cloud_script.exists() or not mobile_script.exists():
                raise FileNotFoundError(
                    "Cloud retraining scripts (ml/05_train_cloud_model.py, "
                    "ml/06_retrain_mobile_model.py) are scheduled for Phases 7-8."
                )

            self.db.update_training_job(
                job_id,
                status="completed",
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
