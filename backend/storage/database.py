from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """SQLite persistence layer for EcoSort feedback, training jobs, and model versions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    client_submission_id TEXT UNIQUE,
                    image_path TEXT NOT NULL,
                    exact_hash TEXT NOT NULL,
                    decoded_hash TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    confirmed INTEGER NOT NULL,
                    corrected_label TEXT,
                    verified_label TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    source TEXT NOT NULL,
                    device_id TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_exact_hash ON feedback(exact_hash);
                CREATE INDEX IF NOT EXISTS idx_feedback_decoded_hash ON feedback(decoded_hash);
                CREATE INDEX IF NOT EXISTS idx_feedback_status ON feedback(status);

                CREATE TABLE IF NOT EXISTS training_jobs (
                    job_id TEXT PRIMARY KEY,
                    model_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    dry_run INTEGER NOT NULL,
                    triggered_samples INTEGER NOT NULL,
                    notes TEXT,
                    error_message TEXT,
                    produced_versions TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS model_versions (
                    version TEXT PRIMARY KEY,
                    target TEXT NOT NULL DEFAULT 'mobile',
                    architecture TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    input_shape_json TEXT NOT NULL,
                    input_dtype TEXT NOT NULL,
                    preprocessing TEXT NOT NULL,
                    class_names_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    approved INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );
                """
            )
            for table, column, col_def in (
                ("model_versions", "target", "TEXT NOT NULL DEFAULT 'mobile'"),
                ("training_jobs", "produced_versions", "TEXT"),
            ):
                existing_cols = {
                    row["name"]
                    for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                if column not in existing_cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")

    def ping(self) -> bool:
        with self._connect() as conn:
            conn.execute("SELECT 1").fetchone()
        return True

    def find_feedback_by_submission_id(self, submission_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM feedback WHERE client_submission_id = ?",
                (submission_id,),
            ).fetchone()
        return dict(row) if row else None

    def find_feedback_by_exact_hash(self, exact_hash: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE exact_hash = ? ORDER BY id ASC",
                (exact_hash,),
            ).fetchall()
        return [dict(r) for r in rows]

    def find_feedback_by_decoded_hash(self, decoded_hash: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE decoded_hash = ? ORDER BY id ASC",
                (decoded_hash,),
            ).fetchall()
        return [dict(r) for r in rows]

    def insert_feedback(
        self,
        *,
        client_submission_id: str | None,
        image_path: str,
        exact_hash: str,
        decoded_hash: str,
        predicted_label: str,
        confidence: float,
        confirmed: bool,
        corrected_label: str | None,
        verified_label: str,
        model_version: str,
        source: str,
        device_id: str | None,
        status: str,
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO feedback (
                    client_submission_id, image_path, exact_hash, decoded_hash,
                    predicted_label, confidence, confirmed, corrected_label,
                    verified_label, model_version, source, device_id, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    client_submission_id,
                    image_path,
                    exact_hash,
                    decoded_hash,
                    predicted_label,
                    confidence,
                    1 if confirmed else 0,
                    corrected_label,
                    verified_label,
                    model_version,
                    source,
                    device_id,
                    status,
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM feedback WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        assert row is not None
        return dict(row)

    def count_verified_feedback(self) -> int:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM feedback WHERE status = 'verified'"
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_feedback_stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])
            verified = int(
                conn.execute("SELECT COUNT(*) FROM feedback WHERE status = 'verified'").fetchone()[0]
            )
            conflicts = int(
                conn.execute("SELECT COUNT(*) FROM feedback WHERE status = 'conflict'").fetchone()[0]
            )
            confirmed_count = int(
                conn.execute("SELECT COUNT(*) FROM feedback WHERE confirmed = 1 AND status = 'verified'").fetchone()[0]
            )
            corrected_count = int(
                conn.execute("SELECT COUNT(*) FROM feedback WHERE confirmed = 0 AND status = 'verified'").fetchone()[0]
            )
            cat_rows = conn.execute(
                "SELECT verified_label, COUNT(*) AS cnt FROM feedback WHERE status = 'verified' GROUP BY verified_label"
            ).fetchall()
            src_rows = conn.execute(
                "SELECT source, COUNT(*) AS cnt FROM feedback GROUP BY source"
            ).fetchall()

        return {
            "incoming_total": total,
            "incoming_verified": verified,
            "incoming_conflicts": conflicts,
            "confirmed_count": confirmed_count,
            "corrected_count": corrected_count,
            "by_verified_category": {row["verified_label"]: int(row["cnt"]) for row in cat_rows},
            "by_source": {row["source"]: int(row["cnt"]) for row in src_rows},
        }

    def create_training_job(
        self,
        *,
        job_id: str,
        model_type: str,
        dry_run: bool,
        triggered_samples: int,
        notes: str | None,
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO training_jobs (
                    job_id, model_type, status, dry_run, triggered_samples, notes, created_at
                ) VALUES (?, ?, 'queued', ?, ?, ?, ?)
                """,
                (job_id, model_type, 1 if dry_run else 0, triggered_samples, notes, created_at),
            )
            row = conn.execute(
                "SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        assert row is not None
        return dict(row)

    def update_training_job(
        self,
        job_id: str,
        *,
        status: str,
        error_message: str | None = None,
        produced_versions: str | None = None,
        started_at: str | None = None,
        finished_at: str | None = None,
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if not existing:
                return None
            conn.execute(
                """
                UPDATE training_jobs
                SET status = ?,
                    error_message = COALESCE(?, error_message),
                    produced_versions = COALESCE(?, produced_versions),
                    started_at = COALESCE(?, started_at),
                    finished_at = COALESCE(?, finished_at)
                WHERE job_id = ?
                """,
                (status, error_message, produced_versions, started_at, finished_at, job_id),
            )
            row = conn.execute(
                "SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def get_training_job(self, job_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM training_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        return dict(row) if row else None

    def list_training_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM training_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def has_running_training_job(self) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM training_jobs WHERE status IN ('queued', 'running')"
            ).fetchone()
        return bool(row and int(row["cnt"]) > 0)

    def upsert_model_version(
        self,
        *,
        version: str,
        target: str = "mobile",
        architecture: str,
        file_path: str,
        sha256: str,
        size_bytes: int,
        input_shape: list[int],
        input_dtype: str,
        preprocessing: str,
        class_names: list[str],
        metrics: dict[str, Any],
        is_active: bool,
        approved: bool,
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self._connect() as conn:
            if is_active:
                conn.execute("UPDATE model_versions SET is_active = 0 WHERE target = ?", (target,))
            conn.execute(
                """
                INSERT INTO model_versions (
                    version, target, architecture, file_path, sha256, size_bytes,
                    input_shape_json, input_dtype, preprocessing, class_names_json,
                    metrics_json, is_active, approved, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(version) DO UPDATE SET
                    target = excluded.target,
                    architecture = excluded.architecture,
                    file_path = excluded.file_path,
                    sha256 = excluded.sha256,
                    size_bytes = excluded.size_bytes,
                    input_shape_json = excluded.input_shape_json,
                    input_dtype = excluded.input_dtype,
                    preprocessing = excluded.preprocessing,
                    class_names_json = excluded.class_names_json,
                    metrics_json = excluded.metrics_json,
                    is_active = excluded.is_active,
                    approved = excluded.approved
                """,
                (
                    version,
                    target,
                    architecture,
                    file_path,
                    sha256,
                    size_bytes,
                    json.dumps(input_shape),
                    input_dtype,
                    preprocessing,
                    json.dumps(class_names),
                    json.dumps(metrics),
                    1 if is_active else 0,
                    1 if approved else 0,
                    created_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM model_versions WHERE version = ?", (version,)
            ).fetchone()
        assert row is not None
        return self._decode_model_row(row)

    def get_latest_active_model(self, target: str = "mobile") -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE is_active = 1 AND approved = 1 AND target = ? ORDER BY created_at DESC LIMIT 1",
                (target,),
            ).fetchone()
        return self._decode_model_row(row) if row else None

    def get_model_version(self, version: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM model_versions WHERE version = ?", (version,)
            ).fetchone()
        return self._decode_model_row(row) if row else None

    def list_model_versions(self, target: str | None = "mobile") -> list[dict[str, Any]]:
        with self._connect() as conn:
            if target is None:
                rows = conn.execute(
                    "SELECT * FROM model_versions ORDER BY created_at DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM model_versions WHERE target = ? ORDER BY created_at DESC",
                    (target,),
                ).fetchall()
        return [self._decode_model_row(r) for r in rows]

    @staticmethod
    def _decode_model_row(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["input_shape"] = json.loads(item.pop("input_shape_json"))
        item["class_names"] = json.loads(item.pop("class_names_json"))
        item["metrics"] = json.loads(item.pop("metrics_json"))
        item["is_active"] = bool(item["is_active"])
        item["approved"] = bool(item["approved"])
        return item
