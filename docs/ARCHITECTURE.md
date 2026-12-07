# EcoSort Architecture

EcoSort implements a **two-tier machine learning system** across **Mobile (Tier 1)** and **Cloud (Tier 2)** computing environments.

## System Architecture Diagram

```mermaid
flowchart LR
    subgraph Tier1["Tier 1 — Android Mobile (Flutter + TFLite)"]
        Cam["Camera / Gallery"] --> Pre["Image Preprocessor\nRGB 224x224 Float32 [0..255]"]
        Pre --> TFL["Local TFLite Interpreter\nMobileNetV3-Small (V1 / V2)"]
        TFL --> Guide["Confidence Check + Segregation Guide"]
        Guide --> Feedback["Confirm or Correct Label"]
        Feedback --> Queue["Offline Queue\nfeedback_queue.json"]
        Updater["Model Manager\nSHA-256 + Shape Check + Rollback"] --> TFL
    end

    subgraph Tier2["Tier 2 — Cloud Environment (FastAPI + Python ML)"]
        API["FastAPI Service\n/predict, /feedback, /models, /train"] --> Val["Image & Label Validation\nExact/Decoded Hash Dedup"]
        Val --> DB[("SQLite DB\nfeedback, jobs, models (mobile/cloud)")]
        Val --> Store[("Image Storage\ndata/incoming/images")]
        DB --> CloudTrain["05_train_cloud_model.py\nEfficientNetB0 (cloud-vN)"]
        CloudTrain --> CloudPred["POST /predict\nCloud EfficientNetB0 Inference"]
        DB --> MobileRetrain["06_retrain_mobile_model.py\nMobileNetV3-Small (vN candidates)"]
        MobileRetrain --> Export["04_export_tflite.py\nKeras vs TFLite Check"]
        Export --> Publish["07_publish_model.py\nApproval Gate -> /models/publish"]
        Publish --> DB
    end

    Queue -- "HTTPS/HTTP Multipart\nPOST /feedback" --> API
    API -- "GET /models/latest\nGET /models/download/v2" --> Updater
```

## Tier 1: Mobile (`mobile/`)

- Performs **100% offline inference** on Android using `tflite_flutter` (`LiteRT` runtime) and `MobileNetV3-Small` (`mobilenet_v1.tflite`, upgraded over-the-air to `mobilenet_v2.tflite`).
- Standardizes preprocessing across Python and Dart: `224 × 224` RGB `float32` pixel values in `[0.0, 255.0]` matching `MobileNetV3Small(include_preprocessing=True)`.
- Flags predictions below `60%` confidence, presents Philippine-context segregation guidance, queues confirmed/corrected labels offline, and supports SHA-256 verified OTA model activation with rollback.

## Tier 2: Cloud (`backend/` and `ml/`)

- FastAPI service validates uploaded images (`verify()` + full RGB load), computes `exact_hash` (SHA-256) and `decoded_hash`, deduplicates repeat submissions, and quarantines conflicting-label uploads (`status="conflict"`).
- Stores verified images and metadata cleanly in SQLite (`ecosort.db`) and local filesystem storage (`data/incoming/images/`), behind clean storage abstractions ready for cloud object storage/managed DB migration.
- Protects `POST /train` and `POST /models/publish` with `X-API-Key` (`ECOSORT_ADMIN_TOKEN`).
- Manages **mobile** (`v1`, `v2`, ...) and **cloud** (`cloud-v1`, ...) targets separately in `model_versions`; allocates unique versions per `/train` job, registers trained mobile models as unapproved candidates until promoted by `07_publish_model.py`, and exposes the active cloud `EfficientNetB0` model on `POST /predict`.
- Trains **EfficientNetB0** as the higher-capacity cloud model (`4.05M+` parameters) and retrains **MobileNetV3-Small** (`~0.94M` parameters) as **Model V2**, enforcing `assert_no_test_leakage` against fixed held-out `RealWaste test` and `TrashNet test` partitions.

## Shared Six-Class Contract (`configs/labels.json`)

```text
Cardboard=0, Glass=1, Metal=2, Paper=3, Plastic=4, Trash=5
```
