from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    active_model_version: str | None = None
    active_cloud_model_version: str | None = None
    verified_feedback_count: int = 0
    database_ready: bool = True


class FeedbackResponse(BaseModel):
    id: int
    status: str
    duplicate: bool = False
    message: str
    predicted_label: str
    confidence: float
    confirmed: bool
    corrected_label: str | None = None
    verified_label: str
    model_version: str
    exact_hash: str
    image_path: str
    client_submission_id: str | None = None
    created_at: str


class BatchFeedbackItemResult(BaseModel):
    index: int
    filename: str
    accepted: bool
    duplicate: bool = False
    status: str
    message: str
    feedback_id: int | None = None


class BatchFeedbackResponse(BaseModel):
    total: int
    accepted: int
    duplicates: int
    rejected: int
    results: list[BatchFeedbackItemResult]


class DatasetStatsResponse(BaseModel):
    incoming_total: int
    incoming_verified: int
    incoming_conflicts: int
    by_verified_category: dict[str, int]
    by_source: dict[str, int]
    confirmed_count: int
    corrected_count: int
    baseline_datasets: dict[str, Any] | None = None


class TrainRequest(BaseModel):
    model_type: str = Field(default="all", pattern="^(cloud|mobile|all)$")
    min_new_samples: int = Field(default=1, ge=0)
    dry_run: bool = False
    notes: str | None = Field(default=None, max_length=500)


class TrainingJobResponse(BaseModel):
    job_id: str
    model_type: str
    status: str
    dry_run: bool
    triggered_samples: int
    notes: str | None = None
    error_message: str | None = None
    produced_versions: list[str] = Field(default_factory=list)
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class TrainingStatusListResponse(BaseModel):
    jobs: list[TrainingJobResponse]


class ModelVersionResponse(BaseModel):
    version: str
    target: str = "mobile"
    architecture: str
    file_path: str
    download_url: str
    sha256: str
    size_bytes: int
    input_shape: list[int]
    input_dtype: str
    preprocessing: str
    class_names: list[str]
    metrics: dict[str, Any] = Field(default_factory=dict)
    is_active: bool
    approved: bool
    created_at: str


class ModelPublishRequest(BaseModel):
    version: str = Field(min_length=1, max_length=64, pattern="^[A-Za-z0-9._-]+$")
    target: str = Field(default="mobile", pattern="^(mobile|cloud)$")
    architecture: str = Field(default="MobileNetV3-Small", min_length=1, max_length=64)
    file_name: str = Field(min_length=1, max_length=255)
    preprocessing: str = Field(default="rgb_224x224_float32_0_255")
    metrics: dict[str, Any] = Field(default_factory=dict)
    approved: bool = True


class PredictionResponse(BaseModel):
    predicted_label: str
    confidence: float
    probabilities: dict[str, float]
    model_version: str
    architecture: str
    latency_ms: float
