from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

from backend.config import Settings
from backend.routes.deps import get_db, get_settings, get_storage
from backend.schemas import (
    BatchFeedbackItemResult,
    BatchFeedbackResponse,
    DatasetStatsResponse,
    FeedbackResponse,
)
from backend.services.validation import (
    ValidationError,
    validate_feedback_labels,
    validate_uploaded_image,
)
from backend.storage.database import Database
from backend.storage.files import FileStorage

router = APIRouter(tags=["feedback"])


def _to_feedback_response(
    row: dict[str, Any], *, duplicate: bool, message: str
) -> FeedbackResponse:
    return FeedbackResponse(
        id=int(row["id"]),
        status=str(row["status"]),
        duplicate=duplicate,
        message=message,
        predicted_label=str(row["predicted_label"]),
        confidence=float(row["confidence"]),
        confirmed=bool(row["confirmed"]),
        corrected_label=row["corrected_label"],
        verified_label=str(row["verified_label"]),
        model_version=str(row["model_version"]),
        exact_hash=str(row["exact_hash"]),
        image_path=str(row["image_path"]),
        client_submission_id=row["client_submission_id"],
        created_at=str(row["created_at"]),
    )


def _ingest_single_feedback(
    *,
    db: Database,
    storage: FileStorage,
    settings: Settings,
    filename: str,
    content: bytes,
    predicted_label: str,
    confidence: float,
    confirmed: bool,
    corrected_label: str | None,
    model_version: str,
    source: str,
    device_id: str | None,
    client_submission_id: str | None,
) -> tuple[dict[str, Any], bool, str]:
    clean_submission_id = client_submission_id.strip() if client_submission_id else None
    if clean_submission_id:
        existing = db.find_feedback_by_submission_id(clean_submission_id)
        if existing:
            return existing, True, "Duplicate submission ignored (matching client_submission_id)"

    norm_pred, norm_corrected, verified_label = validate_feedback_labels(
        labels_path=settings.labels_path,
        predicted_label=predicted_label,
        confidence=confidence,
        confirmed=confirmed,
        corrected_label=corrected_label,
    )
    validated_img = validate_uploaded_image(filename, content, settings.max_upload_bytes)

    existing_same_hash = db.find_feedback_by_exact_hash(validated_img.exact_hash)
    if not existing_same_hash:
        existing_same_hash = db.find_feedback_by_decoded_hash(validated_img.decoded_hash)

    record_status = "verified"
    message = "Feedback accepted and stored"
    if existing_same_hash:
        for prev in existing_same_hash:
            if prev["verified_label"] == verified_label:
                return prev, True, "Duplicate image with matching label already recorded"
        record_status = "conflict"
        message = "Conflicting label detected for existing image; quarantined as conflict"

    stored_rel_path = storage.save_feedback_image(
        category=verified_label if record_status == "verified" else "_conflicts",
        exact_hash=validated_img.exact_hash,
        extension=validated_img.extension,
        content=content,
    )
    row = db.insert_feedback(
        client_submission_id=clean_submission_id,
        image_path=stored_rel_path,
        exact_hash=validated_img.exact_hash,
        decoded_hash=validated_img.decoded_hash,
        predicted_label=norm_pred,
        confidence=confidence,
        confirmed=confirmed,
        corrected_label=norm_corrected,
        verified_label=verified_label,
        model_version=model_version.strip() or "v1",
        source=source.strip() or "mobile",
        device_id=device_id.strip() if device_id else None,
        status=record_status,
    )
    return row, False, message


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    response: Response,
    image: UploadFile = File(...),
    predicted_label: str = Form(...),
    confidence: float = Form(...),
    confirmed: bool = Form(...),
    corrected_label: str | None = Form(default=None),
    model_version: str = Form(default="v1"),
    source: str = Form(default="mobile"),
    device_id: str | None = Form(default=None),
    client_submission_id: str | None = Form(default=None),
    db: Database = Depends(get_db),
    storage: FileStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> FeedbackResponse:
    content = await image.read()
    try:
        row, duplicate, message = _ingest_single_feedback(
            db=db,
            storage=storage,
            settings=settings,
            filename=image.filename or "upload.jpg",
            content=content,
            predicted_label=predicted_label,
            confidence=confidence,
            confirmed=confirmed,
            corrected_label=corrected_label,
            model_version=model_version,
            source=source,
            device_id=device_id,
            client_submission_id=client_submission_id,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    response.status_code = status.HTTP_200_OK if duplicate else status.HTTP_201_CREATED
    return _to_feedback_response(row, duplicate=duplicate, message=message)


@router.post("/feedback/batch", response_model=BatchFeedbackResponse)
async def submit_feedback_batch(
    images: list[UploadFile] = File(...),
    metadata_json: str = Form(...),
    db: Database = Depends(get_db),
    storage: FileStorage = Depends(get_storage),
    settings: Settings = Depends(get_settings),
) -> BatchFeedbackResponse:
    try:
        items = json.loads(metadata_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid metadata_json: {exc}",
        ) from exc

    if not isinstance(items, list) or len(items) != len(images):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="metadata_json must be a JSON list matching the number of uploaded images",
        )

    results: list[BatchFeedbackItemResult] = []
    accepted = 0
    duplicates = 0
    rejected = 0

    for idx, (upload, meta) in enumerate(zip(images, items)):
        filename = upload.filename or f"item_{idx}.jpg"
        content = await upload.read()
        if not isinstance(meta, dict):
            rejected += 1
            results.append(
                BatchFeedbackItemResult(
                    index=idx,
                    filename=filename,
                    accepted=False,
                    status="rejected",
                    message="Metadata item must be a JSON object",
                )
            )
            continue

        try:
            row, duplicate, message = _ingest_single_feedback(
                db=db,
                storage=storage,
                settings=settings,
                filename=filename,
                content=content,
                predicted_label=str(meta["predicted_label"]),
                confidence=float(meta["confidence"]),
                confirmed=bool(meta["confirmed"]),
                corrected_label=meta.get("corrected_label"),
                model_version=str(meta.get("model_version", "v1")),
                source=str(meta.get("source", "trashnet_sim")),
                device_id=meta.get("device_id"),
                client_submission_id=meta.get("client_submission_id"),
            )
            if duplicate:
                duplicates += 1
            else:
                accepted += 1
            results.append(
                BatchFeedbackItemResult(
                    index=idx,
                    filename=filename,
                    accepted=True,
                    duplicate=duplicate,
                    status=str(row["status"]),
                    message=message,
                    feedback_id=int(row["id"]),
                )
            )
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            rejected += 1
            results.append(
                BatchFeedbackItemResult(
                    index=idx,
                    filename=filename,
                    accepted=False,
                    status="rejected",
                    message=str(exc),
                )
            )

    return BatchFeedbackResponse(
        total=len(images),
        accepted=accepted,
        duplicates=duplicates,
        rejected=rejected,
        results=results,
    )


@router.get("/dataset/stats", response_model=DatasetStatsResponse)
def get_dataset_stats(
    db: Database = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DatasetStatsResponse:
    stats = db.get_feedback_stats()
    baseline: dict[str, Any] | None = None
    if settings.stats_path.exists():
        baseline = json.loads(settings.stats_path.read_text(encoding="utf-8"))
    return DatasetStatsResponse(**stats, baseline_datasets=baseline)
