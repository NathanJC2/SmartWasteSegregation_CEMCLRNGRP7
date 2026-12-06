from __future__ import annotations

import hashlib
import io
import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.config import Settings
from backend.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_jpeg_bytes(color: tuple[int, int, int] = (20, 140, 60), size: tuple[int, int] = (32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _make_test_client(tmp_path: Path, *, admin_token: str = "secret-admin-token", copy_v1: bool = True) -> TestClient:
    model_dir = tmp_path / "models" / "mobile"
    model_dir.mkdir(parents=True, exist_ok=True)
    if copy_v1:
        real_tflite = REPO_ROOT / "models" / "mobile" / "mobilenet_v1.tflite"
        if real_tflite.exists():
            shutil.copy2(real_tflite, model_dir / "mobilenet_v1.tflite")
            compat = REPO_ROOT / "models" / "mobile" / "mobilenet_v1.compatibility.json"
            if compat.exists():
                shutil.copy2(compat, model_dir / "mobilenet_v1.compatibility.json")
        else:
            (model_dir / "mobilenet_v1.tflite").write_bytes(b"fake-tflite-model")

    settings = Settings(
        repo_root=REPO_ROOT,
        database_path=tmp_path / "ecosort_test.db",
        storage_dir=tmp_path / "incoming",
        model_dir=model_dir,
        labels_path=REPO_ROOT / "configs" / "labels.json",
        stats_path=REPO_ROOT / "results" / "dataset_statistics.json",
        admin_token=admin_token,
        max_upload_bytes=2 * 1024 * 1024,
        log_level="INFO",
        allowed_origins=("*",),
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_and_bootstrapped_v1_model(tmp_path: Path):
    client = _make_test_client(tmp_path)
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["active_model_version"] == "v1"
    assert body["database_ready"] is True

    latest = client.get("/models/latest")
    assert latest.status_code == 200
    model_data = latest.json()
    assert model_data["version"] == "v1"
    assert model_data["input_shape"] == [1, 224, 224, 3]
    assert model_data["class_names"] == ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]

    dl = client.get(model_data["download_url"])
    assert dl.status_code == 200
    assert dl.headers["X-Model-SHA256"] == model_data["sha256"]
    assert hashlib.sha256(dl.content).hexdigest() == model_data["sha256"]


def test_feedback_confirmed_corrected_and_validation_errors(tmp_path: Path):
    client = _make_test_client(tmp_path)
    img_bytes = _make_jpeg_bytes((200, 100, 50))

    # Confirmed prediction
    res1 = client.post(
        "/feedback",
        files={"image": ("bottle.jpg", img_bytes, "image/jpeg")},
        data={
            "predicted_label": "Plastic",
            "confidence": "0.87",
            "confirmed": "true",
            "model_version": "v1",
            "client_submission_id": "sub-001",
        },
    )
    assert res1.status_code == 201
    data1 = res1.json()
    assert data1["status"] == "verified"
    assert data1["duplicate"] is False
    assert data1["predicted_label"] == "Plastic"
    assert data1["verified_label"] == "Plastic"
    assert (tmp_path / "incoming" / data1["image_path"]).exists()

    # Corrected prediction keeps predicted_label separate from verified_label
    img_bytes2 = _make_jpeg_bytes((10, 20, 200))
    res2 = client.post(
        "/feedback",
        files={"image": ("can.jpg", img_bytes2, "image/jpeg")},
        data={
            "predicted_label": "Plastic",
            "confidence": "0.42",
            "confirmed": "false",
            "corrected_label": "Metal",
            "model_version": "v1",
            "client_submission_id": "sub-002",
        },
    )
    assert res2.status_code == 201
    data2 = res2.json()
    assert data2["predicted_label"] == "Plastic"
    assert data2["corrected_label"] == "Metal"
    assert data2["verified_label"] == "Metal"

    # Missing corrected_label when confirmed=false
    bad_corr = client.post(
        "/feedback",
        files={"image": ("x.jpg", img_bytes2, "image/jpeg")},
        data={"predicted_label": "Plastic", "confidence": "0.4", "confirmed": "false"},
    )
    assert bad_corr.status_code == 400

    # Corrupt image rejected
    bad_img = client.post(
        "/feedback",
        files={"image": ("bad.jpg", b"not-an-image", "image/jpeg")},
        data={"predicted_label": "Paper", "confidence": "0.9", "confirmed": "true"},
    )
    assert bad_img.status_code == 400

    # Unsupported extension rejected
    bad_ext = client.post(
        "/feedback",
        files={"image": ("bad.gif", img_bytes, "image/gif")},
        data={"predicted_label": "Paper", "confidence": "0.9", "confirmed": "true"},
    )
    assert bad_ext.status_code == 400

    # Invalid label rejected
    bad_lbl = client.post(
        "/feedback",
        files={"image": ("x.jpg", img_bytes, "image/jpeg")},
        data={"predicted_label": "Vegetation", "confidence": "0.9", "confirmed": "true"},
    )
    assert bad_lbl.status_code == 400


def test_feedback_dedup_and_label_conflict_quarantine(tmp_path: Path):
    client = _make_test_client(tmp_path)
    img_bytes = _make_jpeg_bytes((90, 90, 90))

    r1 = client.post(
        "/feedback",
        files={"image": ("item.jpg", img_bytes, "image/jpeg")},
        data={
            "predicted_label": "Glass",
            "confidence": "0.80",
            "confirmed": "true",
            "client_submission_id": "dup-1",
        },
    )
    assert r1.status_code == 201

    # Same client_submission_id -> 200 duplicate
    r_sub_dup = client.post(
        "/feedback",
        files={"image": ("item.jpg", img_bytes, "image/jpeg")},
        data={
            "predicted_label": "Glass",
            "confidence": "0.80",
            "confirmed": "true",
            "client_submission_id": "dup-1",
        },
    )
    assert r_sub_dup.status_code == 200
    assert r_sub_dup.json()["duplicate"] is True

    # Different submission id, same image, same label -> 200 duplicate
    r_hash_dup = client.post(
        "/feedback",
        files={"image": ("item_copy.jpg", img_bytes, "image/jpeg")},
        data={
            "predicted_label": "Glass",
            "confidence": "0.85",
            "confirmed": "true",
            "client_submission_id": "dup-2",
        },
    )
    assert r_hash_dup.status_code == 200
    assert r_hash_dup.json()["duplicate"] is True

    # Same image, conflicting verified label -> quarantined as conflict
    r_conflict = client.post(
        "/feedback",
        files={"image": ("item_conflict.jpg", img_bytes, "image/jpeg")},
        data={
            "predicted_label": "Glass",
            "confidence": "0.45",
            "confirmed": "false",
            "corrected_label": "Plastic",
            "client_submission_id": "dup-3",
        },
    )
    assert r_conflict.status_code == 201
    assert r_conflict.json()["status"] == "conflict"

    stats = client.get("/dataset/stats").json()
    assert stats["incoming_verified"] == 1
    assert stats["incoming_conflicts"] == 1
    assert stats["by_verified_category"] == {"Glass": 1}


def test_batch_feedback_ingestion(tmp_path: Path):
    client = _make_test_client(tmp_path)
    img1 = _make_jpeg_bytes((10, 10, 10))
    img2 = _make_jpeg_bytes((20, 20, 20))
    meta = [
        {
            "predicted_label": "Cardboard",
            "confidence": 0.91,
            "confirmed": True,
            "source": "trashnet_sim",
            "client_submission_id": "batch-1",
        },
        {
            "predicted_label": "Paper",
            "confidence": 0.55,
            "confirmed": False,
            "corrected_label": "Trash",
            "source": "trashnet_sim",
            "client_submission_id": "batch-2",
        },
        {
            "predicted_label": "Paper",
            "confidence": 0.77,
            "confirmed": True,
            "source": "trashnet_sim",
            "client_submission_id": "batch-3",
        },
    ]
    res = client.post(
        "/feedback/batch",
        files=[
            ("images", ("a.jpg", img1, "image/jpeg")),
            ("images", ("b.jpg", img2, "image/jpeg")),
            ("images", ("bad.jpg", b"corrupt", "image/jpeg")),
        ],
        data={"metadata_json": json.dumps(meta)},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total"] == 3
    assert body["accepted"] == 2
    assert body["rejected"] == 1


def test_admin_auth_training_dry_run_and_model_publish(tmp_path: Path):
    client = _make_test_client(tmp_path, admin_token="top-secret")

    # Unauthorized training request rejected
    unauth = client.post("/train", json={"model_type": "all", "dry_run": True})
    assert unauth.status_code == 401

    # Authorized dry-run training job
    ok_train = client.post(
        "/train",
        headers={"X-API-Key": "top-secret"},
        json={"model_type": "all", "dry_run": True, "notes": "smoke check"},
    )
    assert ok_train.status_code == 202
    job_id = ok_train.json()["job_id"]

    job_status = client.get(f"/training/status/{job_id}")
    assert job_status.status_code == 200
    assert job_status.json()["status"] == "completed"

    # Publish v2 model
    v2_bytes = b"mock-tflite-v2-binary"
    (tmp_path / "models" / "mobile" / "mobilenet_v2.tflite").write_bytes(v2_bytes)
    pub = client.post(
        "/models/publish",
        headers={"X-API-Key": "top-secret"},
        json={
            "version": "v2",
            "architecture": "MobileNetV3-Small",
            "file_name": "mobilenet_v2.tflite",
            "metrics": {"realwaste_accuracy": 0.78},
            "approved": True,
        },
    )
    assert pub.status_code == 201
    latest = client.get("/models/latest").json()
    assert latest["version"] == "v2"
    assert latest["sha256"] == hashlib.sha256(v2_bytes).hexdigest()

    versions = client.get("/models/versions").json()
    assert {v["version"] for v in versions} == {"v1", "v2"}

    # Missing admin token fails closed with 503
    locked_client = _make_test_client(tmp_path / "locked", admin_token="")
    locked = locked_client.post("/train", json={"model_type": "all", "dry_run": True})
    assert locked.status_code == 503
