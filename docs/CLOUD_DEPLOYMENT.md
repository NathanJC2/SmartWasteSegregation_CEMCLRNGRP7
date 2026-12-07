# EcoSort Cloud Deployment Guide (Free-Tier Ready)

EcoSort's Tier 2 FastAPI service can be deployed to any container host (such as Render's free Web Service tier, Railway, Fly.io, or a university/cloud VM) using the repository's [Dockerfile](../Dockerfile) and [render.yaml](../render.yaml).

## 1. Environment Variables

Set these on your cloud host (never commit `.env` or real secrets to Git):

| Variable | Description |
|---|---|
| `ECOSORT_ADMIN_TOKEN` | Secret API key required in `X-API-Key` for `POST /train` and `POST /models/publish` |
| `ECOSORT_DATABASE_URL` | SQLite path (e.g. `sqlite:///./data/ecosort.db`) |
| `ECOSORT_STORAGE_DIR` | Directory for uploaded feedback images |
| `ECOSORT_MODEL_DIR` | Directory containing mobile `.tflite` artifacts (`mobilenet_v1.tflite`, `mobilenet_v2.tflite`) |
| `ECOSORT_CLOUD_MODEL_DIR` | Directory containing cloud `.keras` artifacts (`efficientnet_b0.keras`) when TensorFlow is installed |
| `ECOSORT_RESULTS_DIR` | Directory containing `metrics_*.json` files for registry bootstrapping |
| `ECOSORT_MAX_UPLOAD_MB` | Maximum upload size in MB (default `10`) |

## 2. Deploy via Render Blueprint

1. Ensure [ml/__init__.py](../ml/__init__.py) and the trained mobile models (`models/mobile/mobilenet_v1.tflite` and `mobilenet_v2.tflite`) are committed and pushed to GitHub. When both `.tflite` files are present on disk, the backend automatically bootstraps `v2` as the active mobile model while keeping `v1` downloadable for rollback.
2. In Render, choose **New -> Blueprint** and select `SmartWasteSegregation_CEMCLRNGRP7`.
3. Render automatically builds from `Dockerfile`, generates `ECOSORT_ADMIN_TOKEN`, binds `$PORT`, and checks `GET /health`.

## 3. Run Locally via Docker

```powershell
docker build -t ecosort-backend .
docker run -p 8000:8000 -e ECOSORT_ADMIN_TOKEN="change-me-in-production" ecosort-backend
```

## 4. Verify Live Deployment & Log Latency

Run the smoke-test script against your live deployment URL (it never reads or prints `ECOSORT_ADMIN_TOKEN`):

```powershell
python scripts/verify_cloud_deployment.py --url https://<your-service>.onrender.com --verify-download --check-feedback
```

Paste the Markdown output into the log below after deploying:

### Live Cloud Deployment Verification Log

- **Live URL:** `https://ecosort-backend-gakv.onrender.com`
- **Verified On (UTC):** `2026-12-07T21:22:44Z`
- **Command Run:** `python scripts/verify_cloud_deployment.py --url https://ecosort-backend-gakv.onrender.com --check-feedback --timeout 60`

| Endpoint | HTTP Status | Latency (ms) | Result | Notes |
|---|---:|---:|---|---|
| `GET /health` | 200 | 617.29 | PASS | `active_model=None, db=True` |
| `GET /models/latest` | 404 | 224.39 | EXPECTED (Pending `.tflite`) | `{"detail":"No active approved mobile model version is registered"}` |
| `POST /feedback` | 201 | 337.21 | PASS | `client_submission_id=cloud-smoke-4ee5a4c71e76` (persisted; `GET /dataset/stats` confirmed `incoming_verified=1`) |
| `GET /dataset/stats` | 200 | — | PASS | Confirmed `incoming_total=1, incoming_verified=1, by_source={"cloud_smoke_test": 1}` |

> **Note on `/models/latest` (`404`):** `GET /models/latest` currently returns `404` solely because `models/mobile/mobilenet_v1.tflite` and `models/mobile/mobilenet_v2.tflite` have not yet been committed to GitHub. Once those `.tflite` files are pushed, Render will auto-redeploy and `GET /models/latest` will immediately return `200 OK` serving `v2`. Afterward, re-run with `--verify-download` and test live feedback upload + OTA `v2` download from the Android app over mobile data/Wi-Fi.

## 5. Connect the Android Mobile App

In the EcoSort Android app:
1. Open **Model & Cloud Settings** (top-right gear icon).
2. Set **FastAPI Backend URL** to your deployed `https://<service>.onrender.com` URL (or `http://127.0.0.1:8000` over `adb reverse tcp:8000 tcp:8000`).
3. Tap **Save & Test Connection**, then **Check Update** -> **Download & Activate** to receive Model V2 over the air.

## 6. Deployment Limitations (Slim Docker / Render Free Tier)

- **No TensorFlow or datasets in the slim Docker image:** `Dockerfile` installs only the lightweight API runtime (`fastapi`, `uvicorn`, `Pillow`, `PyYAML`, `numpy`) so builds fit free-tier memory limits. Inside the container, `POST /train` will fail and `POST /predict` returns `503` (`TensorFlow is not installed on this server`).
- **Ephemeral free-tier storage:** On Render's free tier, container restarts reset the local SQLite database (`ecosort.db`) and uploaded `data/incoming/` images unless a persistent disk is attached.
- **Committed `.tflite` required for `/models/latest`:** Until `models/mobile/mobilenet_v1.tflite` and `mobilenet_v2.tflite` are committed to Git, a fresh container boot has no mobile models to bootstrap and `GET /models/latest` returns `404`.
- **Recommendation for the live demo:** Use Render (or a cloud VM) to showcase live `/health`, `/feedback`, and OTA `/models/latest` + `/models/download/v2` over mobile data/Wi-Fi, or run the full Tier 2 environment (`pip install -r requirements.txt` + `models/cloud/efficientnet_b0.keras`) on a local PC/VM when demonstrating `POST /predict` and live `POST /train`.
