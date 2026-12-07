from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.services.model_registry import ModelRegistryService
from backend.storage.database import Database

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(
    tmp_path: Path,
    *,
    admin_token: str = "lifecycle-secret",
    create_v1: bool = True,
    create_v2: bool = False,
) -> Settings:
    mobile_dir = tmp_path / "models" / "mobile"
    cloud_dir = tmp_path / "models" / "cloud"
    results_dir = tmp_path / "results"
    mobile_dir.mkdir(parents=True, exist_ok=True)
    cloud_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if create_v1:
        (mobile_dir / "mobilenet_v1.tflite").write_bytes(b"fake-tflite-v1")
    if create_v2:
        (mobile_dir / "mobilenet_v2.tflite").write_bytes(b"fake-tflite-v2")

    return Settings(
        repo_root=REPO_ROOT,
        database_path=tmp_path / "ecosort_lifecycle.db",
        storage_dir=tmp_path / "incoming",
        model_dir=mobile_dir,
        cloud_model_dir=cloud_dir,
        results_dir=results_dir,
        labels_path=REPO_ROOT / "configs" / "labels.json",
        stats_path=results_dir / "dataset_statistics.json",
        admin_token=admin_token,
        max_upload_bytes=2 * 1024 * 1024,
        log_level="INFO",
        allowed_origins=("*",),
    )


def test_schema_migration_adds_target_and_produced_versions(tmp_path: Path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE training_jobs (
            job_id TEXT PRIMARY KEY,
            model_type TEXT NOT NULL,
            status TEXT NOT NULL,
            dry_run INTEGER NOT NULL,
            triggered_samples INTEGER NOT NULL,
            notes TEXT,
            error_message TEXT,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT
        );
        CREATE TABLE model_versions (
            version TEXT PRIMARY KEY,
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
        INSERT INTO model_versions (
            version, architecture, file_path, sha256, size_bytes,
            input_shape_json, input_dtype, preprocessing, class_names_json,
            metrics_json, is_active, approved, created_at
        ) VALUES (
            'v1', 'MobileNetV3-Small', 'mobilenet_v1.tflite', 'abc', 10,
            '[1,224,224,3]', 'float32', 'rgb_224x224_float32_0_255',
            '["Cardboard","Glass","Metal","Paper","Plastic","Trash"]',
            '{}', 1, 1, '2026-01-01T00:00:00Z'
        );
        """
    )
    conn.commit()
    conn.close()

    db = Database(db_path)
    migrated = db.get_model_version("v1")
    assert migrated is not None
    assert migrated["target"] == "mobile"

    job = db.create_training_job(
        job_id="job-1",
        model_type="all",
        dry_run=True,
        triggered_samples=0,
        notes=None,
    )
    updated = db.update_training_job(job["job_id"], status="completed", produced_versions="cloud-v1,v2")
    assert updated is not None
    assert updated["produced_versions"] == "cloud-v1,v2"


def test_mobile_and_cloud_target_separation(tmp_path: Path):
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)
    registry: ModelRegistryService = app.state.model_registry

    cloud_bytes = b"fake-cloud-efficientnet"
    (settings.cloud_model_dir / "efficientnet_b0_cloud-v1.keras").write_bytes(cloud_bytes)
    registry.publish_model(
        version="cloud-v1",
        target="cloud",
        architecture="EfficientNetB0",
        file_name="efficientnet_b0_cloud-v1.keras",
        preprocessing="rgb_224x224_float32_0_255",
        metrics={"realwaste": {"accuracy": 0.86}},
        approved=True,
    )

    latest_mobile = client.get("/models/latest")
    assert latest_mobile.status_code == 200
    assert latest_mobile.json()["version"] == "v1"
    assert latest_mobile.json()["target"] == "mobile"

    latest_cloud = client.get("/models/latest?target=cloud")
    assert latest_cloud.status_code == 200
    assert latest_cloud.json()["version"] == "cloud-v1"
    assert latest_cloud.json()["target"] == "cloud"

    mobile_versions = client.get("/models/versions").json()
    assert [v["version"] for v in mobile_versions] == ["v1"]

    cloud_versions = client.get("/models/versions?target=cloud").json()
    assert [v["version"] for v in cloud_versions] == ["cloud-v1"]

    all_versions = client.get("/models/versions?target=all").json()
    assert {v["version"] for v in all_versions} == {"v1", "cloud-v1"}

    health = client.get("/health").json()
    assert health["active_model_version"] == "v1"
    assert health["active_cloud_model_version"] == "cloud-v1"


def test_bootstrap_activates_v2_while_preserving_v1(tmp_path: Path):
    settings = _make_settings(tmp_path, create_v1=True, create_v2=True)
    client = TestClient(create_app(settings))

    latest = client.get("/models/latest").json()
    assert latest["version"] == "v2"
    assert latest["is_active"] is True

    versions = {v["version"]: v for v in client.get("/models/versions").json()}
    assert set(versions.keys()) == {"v1", "v2"}
    assert versions["v1"]["is_active"] is False

    dl_v1 = client.get("/models/download/v1")
    assert dl_v1.status_code == 200
    assert hashlib.sha256(dl_v1.content).hexdigest() == versions["v1"]["sha256"]


def test_next_version_respects_registry_and_disk_artifacts(tmp_path: Path):
    settings = _make_settings(tmp_path)
    db = Database(settings.database_path)
    registry = ModelRegistryService(db, settings)
    registry.bootstrap_default_model()

    assert registry.next_version("mobile") == "v2"
    assert registry.next_version("cloud") == "cloud-v1"

    (settings.model_dir / "mobilenet_v2.tflite").write_bytes(b"unregistered-v2")
    assert registry.next_version("mobile") == "v3"

    (settings.cloud_model_dir / "efficientnet_b0_cloud-v1.keras").write_bytes(b"unregistered-cloud")
    assert registry.next_version("cloud") == "cloud-v2"


def test_versioned_training_job_and_cloud_regression_retention(tmp_path: Path, monkeypatch):
    import json

    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)
    manager = app.state.training_manager

    cloud_acc_box = {"rw": 0.80}

    def fake_run(script_name: str, extra_args: list[str] | None = None) -> None:
        args = extra_args or []
        parsed: dict[str, str] = {}
        i = 0
        while i < len(args):
            if args[i].startswith("--") and i + 1 < len(args):
                parsed[args[i]] = args[i + 1]
                i += 2
            else:
                i += 1

        if script_name == "05_train_cloud_model.py":
            out_path = Path(parsed["--output"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(f"cloud-keras-{cloud_acc_box['rw']}".encode("utf-8"))
            payload = {"accuracy": cloud_acc_box["rw"], "macro_f1": cloud_acc_box["rw"]}
            (settings.results_dir / "metrics_cloud_realwaste.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            (settings.results_dir / "metrics_cloud_trashnet.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        elif script_name == "06_retrain_mobile_model.py":
            version = parsed["--version"]
            tflite_path = Path(parsed["--tflite-output"])
            tflite_path.parent.mkdir(parents=True, exist_ok=True)
            tflite_path.write_bytes(f"mobile-tflite-{version}".encode("utf-8"))
            payload = {"accuracy": 0.82, "macro_f1": 0.81}
            (settings.results_dir / f"metrics_{version}_realwaste.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
            (settings.results_dir / f"metrics_{version}_trashnet.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        else:
            raise AssertionError(f"Unexpected script: {script_name}")

    monkeypatch.setattr(manager, "_run_ml_script", fake_run)

    job1 = manager.enqueue_job(
        model_type="all", min_new_samples=0, dry_run=False, notes="first run"
    )
    manager.execute_job(job1["job_id"])

    job1_resp = client.get(f"/training/status/{job1['job_id']}").json()
    assert job1_resp["status"] == "completed"
    assert job1_resp["produced_versions"] == ["cloud-v1", "v2"]

    v2_row = app.state.db.get_model_version("v2")
    assert v2_row is not None
    assert v2_row["approved"] is False
    assert v2_row["is_active"] is False

    assert client.get("/models/latest").json()["version"] == "v1"
    assert client.get("/models/latest?target=cloud").json()["version"] == "cloud-v1"

    # Second run with lower cloud accuracy (0.50 < 0.80) produces cloud-v2 & v3, keeping cloud-v1 active
    cloud_acc_box["rw"] = 0.50
    job2 = manager.enqueue_job(
        model_type="all", min_new_samples=0, dry_run=False, notes="second run"
    )
    manager.execute_job(job2["job_id"])

    job2_resp = client.get(f"/training/status/{job2['job_id']}").json()
    assert job2_resp["status"] == "completed"
    assert job2_resp["produced_versions"] == ["cloud-v2", "v3"]
    assert client.get("/models/latest?target=cloud").json()["version"] == "cloud-v1"
    cloud_v2_row = app.state.db.get_model_version("cloud-v2")
    assert cloud_v2_row is not None
    assert cloud_v2_row["is_active"] is False
    assert cloud_v2_row["approved"] is False


def test_predict_endpoint_cloud_inference(tmp_path: Path, monkeypatch):
    import io
    import numpy as np
    from PIL import Image

    settings = _make_settings(tmp_path)
    app = create_app(settings)
    client = TestClient(app)

    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 140, 160)).save(buf, format="JPEG")
    valid_jpeg = buf.getvalue()

    # 1. No active cloud model -> 503
    no_model = client.post(
        "/predict",
        files={"image": ("sample.jpg", valid_jpeg, "image/jpeg")},
    )
    assert no_model.status_code == 503

    # 2. Register cloud-v1 and mock _load_model
    (settings.cloud_model_dir / "efficientnet_b0_cloud-v1.keras").write_bytes(b"fake-keras")
    app.state.model_registry.publish_model(
        version="cloud-v1",
        target="cloud",
        architecture="EfficientNetB0",
        file_name="efficientnet_b0_cloud-v1.keras",
        preprocessing="rgb_224x224_float32_0_255",
        metrics={"realwaste": {"accuracy": 0.86}},
        approved=True,
    )

    class FakeKerasModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 224, 224, 3)
            assert batch.dtype == np.float32
            assert float(batch.min()) >= 0.0 and float(batch.max()) <= 255.0
            return np.array([[0.05, 0.1, 0.6, 0.1, 0.1, 0.05]], dtype=np.float32)

    monkeypatch.setattr(
        app.state.cloud_predictor,
        "_load_model",
        lambda path: FakeKerasModel(),
    )

    ok = client.post(
        "/predict",
        files={"image": ("can.jpg", valid_jpeg, "image/jpeg")},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["predicted_label"] == "Metal"
    assert abs(body["confidence"] - 0.6) < 1e-6
    assert body["model_version"] == "cloud-v1"
    assert body["architecture"] == "EfficientNetB0"
    assert set(body["probabilities"].keys()) == {
        "Cardboard",
        "Glass",
        "Metal",
        "Paper",
        "Plastic",
        "Trash",
    }

    # 3. Corrupt image -> 400
    bad = client.post(
        "/predict",
        files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
    )
    assert bad.status_code == 400
