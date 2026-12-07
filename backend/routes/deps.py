from __future__ import annotations

import secrets
from fastapi import Depends, Header, HTTPException, Request, status

from backend.config import Settings
from backend.services.cloud_inference import CloudPredictor
from backend.services.model_registry import ModelRegistryService
from backend.services.training_manager import TrainingManager
from backend.storage.database import Database
from backend.storage.files import FileStorage


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Database:
    return request.app.state.db


def get_storage(request: Request) -> FileStorage:
    return request.app.state.storage


def get_model_registry(request: Request) -> ModelRegistryService:
    return request.app.state.model_registry


def get_training_manager(request: Request) -> TrainingManager:
    return request.app.state.training_manager


def get_cloud_predictor(request: Request) -> CloudPredictor:
    return request.app.state.cloud_predictor


def require_admin_token(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.admin_token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Administrative endpoints are disabled until ECOSORT_ADMIN_TOKEN is configured",
        )
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.admin_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key",
        )
