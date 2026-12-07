# SmartWasteSegregation_CEMCLRNGRP7
# EcoSort

EcoSort is a university project for local, offline waste classification and cloud-assisted model improvement. This repository implements **Phases 1–11**: dataset preparation, MobileNetV3-Small baseline (`v1`), Flutter Android application (`mobile/`), FastAPI cloud backend (`backend/`), simulated incoming ingestion (`scripts/simulate_incoming_ingestion.py`), `EfficientNetB0` cloud training (`05_train_cloud_model.py`), `MobileNetV3-Small V2` retraining (`06_retrain_mobile_model.py`), model approval/publication (`07_publish_model.py`), system benchmarking (`08_evaluate_system.py`), cloud deployment (`Dockerfile`, `render.yaml`), and academic documentation (`docs/ACM_TECHNICAL_REPORT.md`, `docs/DEMO_PLAN.md`).

## Repository layout

```text
data/          raw datasets, processed data, manifests, and incoming simulation data
ml/            preparation, baseline training, evaluation, and TensorFlow Lite export
configs/       shared labels and training defaults
models/        generated Keras and TensorFlow Lite models
results/       generated metrics, plots, and training history
notebooks/     Colab-compatible workflows
tests/         unit and integration tests
docs/          architecture and development roadmap
scripts/       Windows/Colab helper commands
```

## Supported classes

The shared mapping is defined in `configs/labels.json`:

| ID | Category |
|---:|---|
| 0 | Cardboard |
| 1 | Glass |
| 2 | Metal |
| 3 | Paper |
| 4 | Plastic |
| 5 | Trash |

Unsupported categories are excluded. RealWaste's `miscellaneous trash` and TrashNet's `trash` should be mapped to `Trash` only after confirming the preparation report shows the mappings are semantically compatible.

## Dataset setup

Both datasets are already committed in the repository for reproducible offline and Google Colab execution:

- **RealWaste (Primary Baseline)**: `realwaste/realwaste-main/RealWaste/` (`4,752` raw images across 9 folders; `3,587` used after excluding unsupported classes)
- **TrashNet (Simulated Incoming / Secondary)**: `dataset-resized/dataset-resized/` (`2,527` raw images across 6 classes; used only as a simulated incoming/secondary dataset and never described as personally collected)

Preserve original dataset files; preparation never modifies raw datasets. Supported formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.

## Windows PowerShell setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest tests -q
```

TensorFlow availability on other Windows/Python combinations should be verified before installation. This project targets Python 3.12 where TensorFlow has a supported wheel version; use a supported TensorFlow/Python pairing if `pip` reports no compatible package.

## Prepare datasets

```powershell
python ml/01_prepare_dataset.py `
  --realwaste-dir realwaste/realwaste-main/RealWaste `
  --trashnet-dir dataset-resized/dataset-resized `
  --output-dir data/manifests `
  --statistics-output results/dataset_statistics.json `
  --plot-output results/class_distribution.png `
  --seed 42
```

## Train Model V1

Training is not started automatically. Install dependencies and prepare real datasets first:

```powershell
python ml/02_train_baseline.py --config configs/training.yaml --labels configs/labels.json
```

## Evaluate

```powershell
python ml/03_evaluate_model.py --model models/mobile/mobilenet_v1.keras --labels configs/labels.json
```

## Export TensorFlow Lite

```powershell
python ml/04_export_tflite.py `
  --keras-model models/mobile/mobilenet_v1.keras `
  --output models/mobile/mobilenet_v1.tflite `
  --labels configs/labels.json
```

## Testing

```powershell
python -m pytest -v
```

## Phase 5: FastAPI Backend (`backend/`)

Configure environment variables (see `.env.example`), then start the backend:

```powershell
$env:ECOSORT_ADMIN_TOKEN = "change-me-in-production"
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Implemented endpoints:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service health, DB check, active mobile & cloud model versions |
| `POST` | `/predict` | Server-side inference using the active Tier 2 cloud `EfficientNetB0` model |
| `POST` | `/feedback` | Multipart image + prediction/correction ingestion with dedup & conflict quarantine |
| `POST` | `/feedback/batch` | Batch image + JSON metadata ingestion |
| `GET` | `/dataset/stats` | Verified incoming feedback breakdown + baseline dataset stats |
| `POST` | `/train` | Admin-protected (`X-API-Key`) versioned training job trigger |
| `GET` | `/training/status` | List training jobs (`GET /training/status/{job_id}` for one job, including `produced_versions`) |
| `GET` | `/models/latest` | Active approved model metadata & SHA-256 (`?target=mobile` default or `?target=cloud`) |
| `GET` | `/models/versions` | Registered model versions (`?target=mobile` default, `cloud`, or `all`) |
| `POST` | `/models/publish` | Admin-protected (`X-API-Key`) model version registration (`target`: `mobile` or `cloud`) |
| `GET` | `/models/download/{version}` | Download model binary with `X-Model-SHA256` header |

## Phase 4: Flutter Android Application (`mobile/`)

Sync `configs/labels.json` and `models/mobile/mobilenet_v1.tflite` into `mobile/assets/` before building:

```powershell
python scripts/sync_mobile_assets.py
```

On a machine with the Flutter SDK and Android SDK installed:

```powershell
cd mobile
flutter pub get
flutter analyze
flutter test
flutter build apk --debug
```

- Android Emulator connects to a local backend at `http://10.0.2.2:8000` (configurable inside **Model & Cloud Settings**).
- Physical Android devices over USB can run `adb reverse tcp:8000 tcp:8000` and connect to `http://127.0.0.1:8000`.
- External image preprocessing produces `[1, 224, 224, 3]` `float32` tensors in `[0.0, 255.0]` matching `MobileNetV3Small(include_preprocessing=True)`.

## Phases 6–10: Cloud Ingestion, Retraining, Publishing & Evaluation

```powershell
# Phase 6: Stream TrashNet incoming split (1,758 images) through FastAPI
python scripts/simulate_incoming_ingestion.py --backend-url http://127.0.0.1:8000 --batch-size 50

# Phase 7: Train complex cloud EfficientNetB0 model
python ml/05_train_cloud_model.py --epochs 8 --fine-tune-epochs 3

# Phase 8: Retrain MobileNetV3-Small Model V2 and export TFLite
python ml/06_retrain_mobile_model.py --epochs 10 --fine-tune-epochs 5

# Phase 9: Validate V2 approval gate and publish to FastAPI registry
python ml/07_publish_model.py --backend-url http://127.0.0.1:8000 --admin-token change-me-in-production

# Phase 10: Generate comparison report, plots, and desktop CPU latency benchmarks
python ml/08_evaluate_system.py
```

See [docs/CLOUD_DEPLOYMENT.md](docs/CLOUD_DEPLOYMENT.md), [docs/DEMO_PLAN.md](docs/DEMO_PLAN.md), and [docs/ACM_TECHNICAL_REPORT.md](docs/ACM_TECHNICAL_REPORT.md) for deployment and presentation materials.

## Versioned retraining & trained artifacts

- **Versioned retraining**: Triggering `POST /train` allocates a fresh version for each run (`cloud-vN` for `EfficientNetB0` and `vN` for `MobileNetV3-Small`) so previously published `.tflite` files and SHA-256 digests are never overwritten. Newly trained mobile models are registered as **unapproved candidates** (`approved=false`, `is_active=false`) until promoted via `python ml/07_publish_model.py --version vN ...`, while new cloud models auto-activate only if their `RealWaste` test accuracy does not regress below the currently active cloud model.
- **Trained artifacts**: `.gitignore` allows committing `models/mobile/*.tflite` and `results/*.json|csv|png` while keeping `*.keras` checkpoints out of Git. The group member holding the trained outputs must commit `models/mobile/mobilenet_v1.tflite`, `models/mobile/mobilenet_v2.tflite`, and `results/` metrics/plots so fresh clones and cloud builds can serve `v1`/`v2` and sync mobile assets (`python scripts/sync_mobile_assets.py`), and must copy `models/cloud/efficientnet_b0.keras` to the Tier 2 server machine if enabling `POST /predict`.

No real dataset values or model benchmarks are hardcoded into this repository. Results are created only by actual script execution.