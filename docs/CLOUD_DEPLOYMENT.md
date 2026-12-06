# EcoSort Cloud Deployment Guide (Free-Tier Ready)

EcoSort's Tier 2 FastAPI service can be deployed to any container host (such as Render's free Web Service tier, Railway, Fly.io, or a university/cloud VM) using the repository's [Dockerfile](file:///c:/Users/natha/OneDrive/Documents/GitHub/SmartWasteSegregation_CEMCLRNGRP7/Dockerfile) and [render.yaml](file:///c:/Users/natha/OneDrive/Documents/GitHub/SmartWasteSegregation_CEMCLRNGRP7/render.yaml).

## 1. Environment Variables

Set these on your cloud host (never commit `.env` or real secrets to Git):

| Variable | Description |
|---|---|
| `ECOSORT_ADMIN_TOKEN` | Secret API key required in `X-API-Key` for `POST /train` and `POST /models/publish` |
| `ECOSORT_DATABASE_URL` | SQLite path (e.g. `sqlite:///./data/ecosort.db`) |
| `ECOSORT_STORAGE_DIR` | Directory for uploaded feedback images |
| `ECOSORT_MODEL_DIR` | Directory containing `.tflite` artifacts (`mobilenet_v1.tflite`, `mobilenet_v2.tflite`) |
| `ECOSORT_MAX_UPLOAD_MB` | Maximum upload size in MB (default `10`) |

## 2. Deploy via Render Blueprint

1. Push the repository to GitHub (keeping datasets and secrets excluded via `.gitignore`).
2. In Render, choose **New → Blueprint** and select `SmartWasteSegregation_CEMCLRNGRP7`.
3. Render automatically builds from `Dockerfile`, generates `ECOSORT_ADMIN_TOKEN`, and checks `GET /health`.

## 3. Run Locally via Docker

```powershell
docker build -t ecosort-backend .
docker run -p 8000:8000 -e ECOSORT_ADMIN_TOKEN="change-me-in-production" ecosort-backend
```

## 4. Connect the Android Mobile App

In the EcoSort Android app:
1. Open **Model & Cloud Settings** (top-right gear icon).
2. Set **FastAPI Backend URL** to your deployed `https://<service>.onrender.com` URL (or `http://127.0.0.1:8000` over `adb reverse tcp:8000 tcp:8000`).
3. Tap **Save & Test Connection**, then **Check Update** → **Download & Activate** to receive Model V2 over the air.
