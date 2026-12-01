# SmartWasteSegregation_CEMCLRNGRP7
# EcoSort

EcoSort is a university project for local, offline waste classification and cloud-assisted model improvement. This repository currently implements **Phases 1–3**: project setup, reproducible dataset preparation, and the initial MobileNetV3-Small/Keras to TensorFlow Lite pipeline.

The Flutter mobile application and FastAPI cloud retraining backend are intentionally not implemented until the initial ML pipeline is verified.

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
python ml/03_evaluate_model.py --model models/mobile/mobilenet_v1.keras --config configs/training.yaml --labels configs/labels.json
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
python -m pytest tests -q
```

No real dataset values or model benchmarks are hardcoded into this repository. Results are created only by actual script execution.