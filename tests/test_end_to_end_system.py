from __future__ import annotations

import hashlib
import importlib.util
import io
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app
from backend.storage.database import Database
from backend.storage.files import LocalFileStorage
from ml.utils.tf_data import assert_no_test_leakage, load_ingested_feedback

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _make_jpeg_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="JPEG")
    return buf.getvalue()


def test_assert_no_test_leakage_detects_overlap(tmp_path: Path):
    rw_manifest = tmp_path / "rw.csv"
    tn_manifest = tmp_path / "tn.csv"
    pd.DataFrame(
        [
            {"split": "train", "exact_hash": "train1", "decoded_hash": "d_train1"},
            {"split": "test", "exact_hash": "test1", "decoded_hash": "d_test1"},
        ]
    ).to_csv(rw_manifest, index=False)
    pd.DataFrame(
        [
            {"split": "incoming", "exact_hash": "inc1", "decoded_hash": "d_inc1"},
            {"split": "test", "exact_hash": "test2", "decoded_hash": "d_test2"},
        ]
    ).to_csv(tn_manifest, index=False)

    # Disjoint passes
    assert_no_test_leakage({"train1", "inc1"}, rw_manifest, tn_manifest)

    # Overlap raises RuntimeError
    with pytest.raises(RuntimeError, match="Data leakage detected"):
        assert_no_test_leakage({"train1", "test2"}, rw_manifest, tn_manifest)


def test_load_ingested_feedback_excludes_conflicts(tmp_path: Path):
    db_path = tmp_path / "ecosort.db"
    storage_dir = tmp_path / "incoming"
    db = Database(db_path)
    storage = LocalFileStorage(storage_dir)

    img_ok = _make_jpeg_bytes((10, 200, 30))
    rel_ok = storage.save_feedback_image("Plastic", "hash_ok", ".jpg", img_ok)
    db.insert_feedback(
        client_submission_id="sub-ok",
        image_path=rel_ok,
        exact_hash="hash_ok",
        decoded_hash="d_ok",
        predicted_label="Plastic",
        confidence=0.9,
        confirmed=True,
        corrected_label=None,
        verified_label="Plastic",
        model_version="v1",
        source="mobile",
        device_id=None,
        status="verified",
    )

    img_bad = _make_jpeg_bytes((200, 10, 30))
    rel_bad = storage.save_feedback_image("_conflicts", "hash_bad", ".jpg", img_bad)
    db.insert_feedback(
        client_submission_id="sub-bad",
        image_path=rel_bad,
        exact_hash="hash_bad",
        decoded_hash="d_bad",
        predicted_label="Glass",
        confidence=0.4,
        confirmed=False,
        corrected_label="Metal",
        verified_label="Metal",
        model_version="v1",
        source="mobile",
        device_id=None,
        status="conflict",
    )

    frame = load_ingested_feedback(
        db_path,
        storage_dir,
        {"Cardboard": 0, "Glass": 1, "Metal": 2, "Paper": 3, "Plastic": 4, "Trash": 5},
    )
    assert len(frame) == 1
    assert frame.iloc[0]["category"] == "Plastic"
    assert frame.iloc[0]["class_index"] == 4


def test_publish_approval_gate():
    pub = _load_module("ml/07_publish_model.py", "publish_model")
    compat_ok = {
        "input_shape": [1, 224, 224, 3],
        "output_shape": [1, 6],
        "max_prediction_difference": 1e-6,
    }
    ok, reasons = pub.evaluate_approval_gate(
        compatibility=compat_ok,
        v1_realwaste={"accuracy": 0.70},
        v1_trashnet={"accuracy": 0.37},
        v2_realwaste={"accuracy": 0.72},
        v2_trashnet={"accuracy": 0.78},
    )
    assert ok is True
    assert reasons == []

    bad, bad_reasons = pub.evaluate_approval_gate(
        compatibility={**compat_ok, "max_prediction_difference": 0.05},
        v1_realwaste={"accuracy": 0.70},
        v1_trashnet={"accuracy": 0.37},
        v2_realwaste={"accuracy": 0.50},
        v2_trashnet={"accuracy": 0.30},
    )
    assert bad is False
    assert len(bad_reasons) == 3


def test_end_to_end_feedback_publish_and_rollback_retention(tmp_path: Path):
    model_dir = tmp_path / "models" / "mobile"
    model_dir.mkdir(parents=True, exist_ok=True)
    real_v1 = REPO_ROOT / "models" / "mobile" / "mobilenet_v1.tflite"
    if real_v1.exists():
        shutil.copy2(real_v1, model_dir / "mobilenet_v1.tflite")
    else:
        (model_dir / "mobilenet_v1.tflite").write_bytes(b"v1-bytes")

    settings = Settings(
        repo_root=REPO_ROOT,
        database_path=tmp_path / "ecosort.db",
        storage_dir=tmp_path / "incoming",
        model_dir=model_dir,
        labels_path=REPO_ROOT / "configs" / "labels.json",
        stats_path=REPO_ROOT / "results" / "dataset_statistics.json",
        admin_token="e2e-secret",
        max_upload_bytes=5 * 1024 * 1024,
        log_level="INFO",
        allowed_origins=("*",),
    )
    client = TestClient(create_app(settings))

    # 1. Submit feedback
    r = client.post(
        "/feedback",
        files={"image": ("bottle.jpg", _make_jpeg_bytes((40, 120, 220)), "image/jpeg")},
        data={
            "predicted_label": "Glass",
            "confidence": "0.51",
            "confirmed": "false",
            "corrected_label": "Plastic",
            "client_submission_id": "e2e-001",
        },
    )
    assert r.status_code == 201
    assert client.get("/dataset/stats").json()["incoming_verified"] == 1

    # 2. Publish v2 and verify v1 remains downloadable for rollback
    v2_bytes = b"mock-mobilenet-v2-tflite"
    (model_dir / "mobilenet_v2.tflite").write_bytes(v2_bytes)
    pub = client.post(
        "/models/publish",
        headers={"X-API-Key": "e2e-secret"},
        json={
            "version": "v2",
            "architecture": "MobileNetV3-Small",
            "file_name": "mobilenet_v2.tflite",
            "metrics": {"trashnet": {"accuracy": 0.78}},
            "approved": True,
        },
    )
    assert pub.status_code == 201
    latest = client.get("/models/latest").json()
    assert latest["version"] == "v2"

    dl_v2 = client.get("/models/download/v2")
    assert dl_v2.status_code == 200
    assert hashlib.sha256(dl_v2.content).hexdigest() == latest["sha256"]

    dl_v1 = client.get("/models/download/v1")
    assert dl_v1.status_code == 200
