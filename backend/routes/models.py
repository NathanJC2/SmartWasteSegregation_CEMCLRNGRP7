from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse

from backend.routes.deps import get_db, get_model_registry, require_admin_token
from backend.schemas import ModelPublishRequest, ModelVersionResponse
from backend.services.model_registry import ModelRegistryService
from backend.storage.database import Database

router = APIRouter(tags=["models"])


def _to_model_response(record: dict[str, Any]) -> ModelVersionResponse:
    version = str(record["version"])
    return ModelVersionResponse(
        version=version,
        target=str(record.get("target", "mobile")),
        architecture=str(record["architecture"]),
        file_path=str(record["file_path"]),
        download_url=f"/models/download/{version}",
        sha256=str(record["sha256"]),
        size_bytes=int(record["size_bytes"]),
        input_shape=list(record["input_shape"]),
        input_dtype=str(record["input_dtype"]),
        preprocessing=str(record["preprocessing"]),
        class_names=list(record["class_names"]),
        metrics=dict(record["metrics"]),
        is_active=bool(record["is_active"]),
        approved=bool(record["approved"]),
        created_at=str(record["created_at"]),
    )


@router.get("/models/latest", response_model=ModelVersionResponse)
def get_latest_model(
    target: str = Query(default="mobile", pattern="^(mobile|cloud)$"),
    db: Database = Depends(get_db),
) -> ModelVersionResponse:
    record = db.get_latest_active_model(target=target)
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No active approved {target} model version is registered",
        )
    return _to_model_response(record)


@router.get("/models/versions", response_model=list[ModelVersionResponse])
def list_models(
    target: str = Query(default="mobile", pattern="^(mobile|cloud|all)$"),
    db: Database = Depends(get_db),
) -> list[ModelVersionResponse]:
    db_target = None if target == "all" else target
    return [_to_model_response(row) for row in db.list_model_versions(target=db_target)]


@router.post(
    "/models/publish",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin_token)],
)
def publish_model(
    payload: ModelPublishRequest,
    registry: ModelRegistryService = Depends(get_model_registry),
) -> ModelVersionResponse:
    try:
        record = registry.publish_model(
            version=payload.version,
            target=payload.target,
            architecture=payload.architecture,
            file_name=payload.file_name,
            preprocessing=payload.preprocessing,
            metrics=payload.metrics,
            approved=payload.approved,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _to_model_response(record)


@router.get("/models/download/{version}")
def download_model(
    version: str,
    registry: ModelRegistryService = Depends(get_model_registry),
) -> FileResponse:
    try:
        record, file_path = registry.resolve_model_file(version)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return FileResponse(
        path=file_path,
        media_type="application/octet-stream",
        filename=file_path.name,
        headers={
            "X-Model-Version": str(record["version"]),
            "X-Model-SHA256": str(record["sha256"]),
        },
    )
