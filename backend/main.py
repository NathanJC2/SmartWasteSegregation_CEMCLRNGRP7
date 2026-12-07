from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings
from backend.routes import feedback, health, models, predict, training
from backend.services.cloud_inference import CloudPredictor
from backend.services.model_registry import ModelRegistryService
from backend.services.training_manager import TrainingManager
from backend.storage.database import Database
from backend.storage.files import LocalFileStorage


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    app = FastAPI(
        title="EcoSort Cloud API",
        description="Tier 2 FastAPI backend for EcoSort waste classification feedback, training, and TFLite model delivery.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    db = Database(cfg.database_path)
    storage = LocalFileStorage(cfg.storage_dir)
    registry = ModelRegistryService(db, cfg)
    registry.bootstrap_default_model()
    registry.bootstrap_cloud_model()
    training_manager = TrainingManager(db, cfg, registry=registry)
    cloud_predictor = CloudPredictor(registry)

    app.state.settings = cfg
    app.state.db = db
    app.state.storage = storage
    app.state.model_registry = registry
    app.state.training_manager = training_manager
    app.state.cloud_predictor = cloud_predictor

    app.include_router(health.router)
    app.include_router(feedback.router)
    app.include_router(training.router)
    app.include_router(models.router)
    app.include_router(predict.router)

    return app


app = create_app()
