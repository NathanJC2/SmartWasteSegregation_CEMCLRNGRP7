from __future__ import annotations

from fastapi import APIRouter, Depends

from backend.routes.deps import get_db
from backend.schemas import HealthResponse
from backend.storage.database import Database

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(db: Database = Depends(get_db)) -> HealthResponse:
    db_ok = db.ping()
    active_model = db.get_latest_active_model(target="mobile")
    active_cloud = db.get_latest_active_model(target="cloud")
    verified_count = db.count_verified_feedback()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        service="ecosort-backend",
        active_model_version=active_model["version"] if active_model else None,
        active_cloud_model_version=active_cloud["version"] if active_cloud else None,
        verified_feedback_count=verified_count,
        database_ready=db_ok,
    )
