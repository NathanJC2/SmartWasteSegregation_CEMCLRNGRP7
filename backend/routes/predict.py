from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from backend.config import Settings
from backend.routes.deps import get_cloud_predictor, get_settings
from backend.schemas import PredictionResponse
from backend.services.cloud_inference import CloudModelUnavailable, CloudPredictor
from backend.services.validation import ValidationError, validate_uploaded_image

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictionResponse)
async def predict_waste(
    image: UploadFile = File(...),
    predictor: CloudPredictor = Depends(get_cloud_predictor),
    settings: Settings = Depends(get_settings),
) -> PredictionResponse:
    content = await image.read()
    try:
        validate_uploaded_image(
            image.filename or "upload.jpg",
            content,
            settings.max_upload_bytes,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    try:
        result = await run_in_threadpool(predictor.predict, content)
    except CloudModelUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return PredictionResponse(**result)
