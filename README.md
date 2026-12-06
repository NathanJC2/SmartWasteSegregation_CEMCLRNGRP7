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

RealWaste:

1. Download the UCI RealWaste archive.
2. Extract it under `data/raw/RealWaste/` or pass `--realwaste-dir`.
3. Preserve the original files; preparation never modifies raw datasets.

TrashNet:

1. Clone or download TrashNet into `data/raw/TrashNet/` or pass `--trashnet-dir`.
2. Preserve the original files.
3. TrashNet is used only as a simulated incoming/secondary dataset. It must not be described as personally collected.

Supported formats are `.jpg`, `.jpeg`, `.png`, `.bmp`, and `.webp`.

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
  --realwaste-dir data/raw/RealWaste `
  --trashnet-dir data/raw/TrashNet `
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
| `GET` | `/health` | Service health, DB check, active model version |
| `POST` | `/feedback` | Multipart image + prediction/correction ingestion with dedup & conflict quarantine |
| `POST` | `/feedback/batch` | Batch image + JSON metadata ingestion |
| `GET` | `/dataset/stats` | Verified incoming feedback breakdown + baseline dataset stats |
| `POST` | `/train` | Admin-protected (`X-API-Key`) training job trigger |
| `GET` | `/training/status` | List training jobs (`GET /training/status/{job_id}` for one job) |
| `GET` | `/models/latest` | Active approved TFLite model metadata & SHA-256 |
| `GET` | `/models/versions` | All registered model versions |
| `POST` | `/models/publish` | Admin-protected (`X-API-Key`) model version registration |
| `GET` | `/models/download/{version}` | Download `.tflite` binary with `X-Model-SHA256` header |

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

No real dataset values or model benchmarks are hardcoded into this repository. Results are created only by actual script execution.