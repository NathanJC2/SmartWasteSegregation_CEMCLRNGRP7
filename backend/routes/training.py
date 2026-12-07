from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, status

from backend.routes.deps import get_db, get_training_manager, require_admin_token
from backend.schemas import TrainRequest, TrainingJobResponse, TrainingStatusListResponse
from backend.services.training_manager import (
    InsufficientDataError,
    TrainingBusyError,
    TrainingManager,
)
from backend.storage.database import Database

router = APIRouter(tags=["training"])


def _to_job_response(job: dict) -> TrainingJobResponse:
    raw_produced = job.get("produced_versions") or ""
    produced_versions = [s for s in str(raw_produced).split(",") if s]
    return TrainingJobResponse(
        job_id=str(job["job_id"]),
        model_type=str(job["model_type"]),
        status=str(job["status"]),
        dry_run=bool(job["dry_run"]),
        triggered_samples=int(job["triggered_samples"]),
        notes=job["notes"],
        error_message=job["error_message"],
        produced_versions=produced_versions,
        created_at=str(job["created_at"]),
        started_at=job["started_at"],
        finished_at=job["finished_at"],
    )


@router.post(
    "/train",
    response_model=TrainingJobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_admin_token)],
)
def trigger_training(
    payload: TrainRequest,
    background_tasks: BackgroundTasks,
    manager: TrainingManager = Depends(get_training_manager),
) -> TrainingJobResponse:
    try:
        job = manager.enqueue_job(
            model_type=payload.model_type,
            min_new_samples=payload.min_new_samples,
            dry_run=payload.dry_run,
            notes=payload.notes,
        )
    except TrainingBusyError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except InsufficientDataError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    background_tasks.add_task(manager.execute_job, job["job_id"])
    return _to_job_response(job)


@router.get("/training/status", response_model=TrainingStatusListResponse)
def list_training_status(db: Database = Depends(get_db)) -> TrainingStatusListResponse:
    jobs = [_to_job_response(j) for j in db.list_training_jobs()]
    return TrainingStatusListResponse(jobs=jobs)


@router.get("/training/status/{job_id}", response_model=TrainingJobResponse)
def get_training_status(job_id: str, db: Database = Depends(get_db)) -> TrainingJobResponse:
    job = db.get_training_job(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Training job not found")
    return _to_job_response(job)
