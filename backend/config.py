from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_path(raw: str, base_dir: Path) -> Path:
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    return (base_dir / candidate).resolve()


def _parse_sqlite_url(database_url: str, base_dir: Path) -> Path:
    prefix = "sqlite:///"
    if database_url.startswith(prefix):
        raw_path = database_url[len(prefix):]
    else:
        raw_path = database_url
    return _resolve_path(raw_path, base_dir)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the EcoSort FastAPI backend."""

    repo_root: Path
    database_path: Path
    storage_dir: Path
    model_dir: Path
    labels_path: Path
    stats_path: Path
    admin_token: str
    max_upload_bytes: int
    log_level: str
    allowed_origins: tuple[str, ...]
    cloud_model_dir: Path | None = None
    results_dir: Path | None = None

    def __post_init__(self) -> None:
        if self.cloud_model_dir is None:
            object.__setattr__(
                self,
                "cloud_model_dir",
                (self.repo_root / "models" / "cloud").resolve(),
            )
        if self.results_dir is None:
            object.__setattr__(
                self,
                "results_dir",
                (self.repo_root / "results").resolve(),
            )

    @classmethod
    def from_env(cls, repo_root: Path = REPO_ROOT) -> Settings:
        database_url = os.getenv("ECOSORT_DATABASE_URL", "sqlite:///./ecosort.db")
        storage_dir = os.getenv("ECOSORT_STORAGE_DIR", "./data/incoming")
        model_dir = os.getenv("ECOSORT_MODEL_DIR", "./models/mobile")
        cloud_model_dir = os.getenv("ECOSORT_CLOUD_MODEL_DIR", "./models/cloud")
        results_dir = os.getenv("ECOSORT_RESULTS_DIR", "./results")
        labels_path = os.getenv("ECOSORT_LABELS_PATH", "./configs/labels.json")
        stats_path = os.getenv("ECOSORT_STATS_PATH", "./results/dataset_statistics.json")
        admin_token = os.getenv("ECOSORT_ADMIN_TOKEN", "").strip()
        max_upload_mb = int(os.getenv("ECOSORT_MAX_UPLOAD_MB", "10"))
        log_level = os.getenv("ECOSORT_LOG_LEVEL", "INFO").upper()
        raw_origins = os.getenv("ECOSORT_ALLOWED_ORIGINS", "*")
        origins = tuple(item.strip() for item in raw_origins.split(",") if item.strip()) or ("*",)

        return cls(
            repo_root=repo_root.resolve(),
            database_path=_parse_sqlite_url(database_url, repo_root),
            storage_dir=_resolve_path(storage_dir, repo_root),
            model_dir=_resolve_path(model_dir, repo_root),
            cloud_model_dir=_resolve_path(cloud_model_dir, repo_root),
            results_dir=_resolve_path(results_dir, repo_root),
            labels_path=_resolve_path(labels_path, repo_root),
            stats_path=_resolve_path(stats_path, repo_root),
            admin_token=admin_token,
            max_upload_bytes=max_upload_mb * 1024 * 1024,
            log_level=log_level,
            allowed_origins=origins,
        )
