# EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation

**Course:** CEMCLRN / MAC-LRN — Group 7  
**Authors:** Nathan James Catapang, Raeka Estrelle Hernaez, Ram Miguel Liwanag, Paul Rhazzel Serrano, Chelsea Nichole Tamayo  
**Affiliation:** De La Salle University, Manila, Philippines  
**Repository:** `https://github.com/NathanJC2/SmartWasteSegregation_CEMCLRNGRP7`  
**Live Tier 2 API:** `https://ecosort-backend-gakv.onrender.com`

---

## Abstract

Sorting household garbage accurately at home is difficult when packaging combines different materials and collection rules vary by barangay. **EcoSort** splits waste classification across two computing tiers: an offline Android mobile app (**Tier 1**) and a FastAPI cloud backend with a TensorFlow retraining pipeline (**Tier 2**). On the phone, a Flutter app runs a `MobileNetV3-Small` TensorFlow Lite model (`0.94M` parameters, `3.58 MB`) to classify photos into six classes (*Cardboard, Glass, Metal, Paper, Plastic, Trash*) without mobile data, then pairs the prediction with Philippine-specific preparation and disposal advice. When a user confirms or fixes a label, the photo queues locally and uploads once the device reconnects. On the server, FastAPI validates uploaded images, blocks duplicates, quarantines conflicting labels, runs `EfficientNetB0` (`4.06M` parameters) for server-side inference (`POST /predict`), retrains updated mobile candidates (`vN`) while keeping published checksums intact, and serves approved updates back to the app with SHA-256 verification and rollback. Trained initially on `RealWaste` (`3,587` usable images) and retrained using `1,758` `TrashNet` images streamed through the live `/feedback/batch` endpoint as simulated mobile feedback, `MobileNetV3-Small V2` raised held-out test accuracy from **70.87% to 80.71%** on `RealWaste` and from **37.60% to 85.38%** on `TrashNet` while running in **3.541 ms** on desktop CPU. The Tier 2 backend is live on Render (`GET /health` `200 OK` in `617.29 ms`, `POST /feedback` `201 Created` in `337.21 ms`).

**Keywords:** Waste Segregation, Multi-Tier Machine Learning, MobileNetV3-Small, EfficientNetB0, TensorFlow Lite, Flutter, FastAPI

---

## 1. Introduction & Problem Statement

In Philippine households, everyday waste mixes PET bottles, sardine and tuna cans, corrugated delivery boxes, glass jars, office paper, food-stained wrappers, and multi-layer coffee or shampoo sachets. Under Republic Act No. 9003 (Ecological Solid Waste Management Act of 2000), segregation at the source is required before pickup, yet once clean recyclables are mixed with wet food residue or residual trash, recovery at barangay Materials Recovery Facilities (MRFs) or local junkshops becomes impractical.

Building a practical sorting assistant for this setting brings two constraints that pull in opposite directions:

1. **Offline availability on an everyday smartphone:** People throw away packaging in kitchens, garages, or outdoors where mobile data may be slow or turned off. Image classification has to run locally on the phone without waiting on a server round-trip.
2. **Adaptation after deployment:** A compact model trained on a single dataset rarely holds up when lighting, camera angles, or packaging styles change. Our baseline `MobileNetV3-Small V1` reached `70.87%` test accuracy on `RealWaste` but dropped to `37.60%` on `TrashNet`. The system needs a cloud feedback loop that collects verified corrections, trains both a larger cloud model and an updated mobile model, and ships verified updates back to phones over the air.

EcoSort addresses both constraints with four concrete objectives: (1) build a Flutter Android classifier that works completely offline, (2) queue user confirmations and label corrections locally until connectivity returns, (3) implement a FastAPI backend that validates incoming feedback, tracks dataset statistics, runs higher-capacity cloud inference, and triggers versioned retraining, and (4) deliver approved `.tflite` updates safely with checksum checks and rollback.

---

## 2. System Design & Computing Environments

EcoSort spans two computing environments—**Mobile (Tier 1)** and **Cloud (Tier 2)**—communicating over REST endpoints with a shared six-class label contract (`configs/labels.json`: `Cardboard=0, Glass=1, Metal=2, Paper=3, Plastic=4, Trash=5`).

### 2.1 Tier 1: Flutter Android Application

The mobile client (`mobile/`) is built in Flutter using `tflite_flutter 0.12.1` (`LiteRT 1.4.0`). Users take a photo or pick one from the gallery. Before inference, `ImagePreprocessor` (`mobile/lib/services/image_preprocessor.dart`) decodes the image, resizes it to `224 × 224` RGB, and emits a `[1, 224, 224, 3]` `float32` tensor in `[0.0, 255.0]`.

The `ClassificationResultScreen` displays the top category, confidence bar, measured inference latency in milliseconds, per-class probabilities, and disposal instructions from `WasteCategoryGuide` (`mobile/lib/models/waste_category.dart`). Those instructions are written for Philippine disposal practices: rinsing and drying sardine or tuna cans, flattening clean delivery cartons, separating wet or greasy paper into residual waste, and noting that 3-in-1 coffee and shampoo sachets belong in *Residual Waste (Di-Nabubulok)* rather than regular rigid-plastic recycling. Any prediction below the `0.60` confidence threshold triggers a low-confidence prompt asking the user to double-check or fix the label.

When the user taps **Confirm** or **Correct Label**, `FeedbackQueueService` appends the image path and metadata to `feedback_queue.json` on device storage. `AppController` listens to `connectivity_plus` events and uploads queued entries automatically via multipart `POST /feedback` once connectivity returns. On the **Model & Cloud Settings** screen (`mobile/lib/screens/model_info_screen.dart`), users can configure the backend URL, test `/health`, check `/models/latest`, download a new `.tflite` binary, verify its SHA-256 digest and `[1, 224, 224, 3]` tensor shape, activate it without reinstalling the APK, or roll back to the previous model.

| EcoSort Home Screen | EcoSort Classification Result |
|:---:|:---:|
| ![EcoSort home screen showing online status, active v2 badge, and 2 queued items](figures/app_home_screen.png) | ![EcoSort result screen predicting Paper at 98.3% confidence in 87 ms using v2](figures/app_classification_result.png) |

### 2.2 Tier 2: FastAPI Cloud Backend & ML Pipeline

The cloud tier (`backend/` and `ml/`) runs on Python 3.12 and FastAPI, backed by SQLite (`ecosort.db`) and `LocalFileStorage` (`data/incoming/`). It exposes eleven endpoints across health, inference, ingestion, training, and model distribution:

- **Ingestion & Validation (`POST /feedback`, `POST /feedback/batch`, `GET /dataset/stats`):** `backend/services/validation.py` verifies each uploaded image by running Pillow's `img.verify()` and a full RGB decode, computes both file SHA-256 (`exact_hash`) and raw RGB pixel hash (`decoded_hash`), and validates predicted/corrected labels against `configs/labels.json`. Repeat submissions with the same `client_submission_id` or matching hash + label return `duplicate=true` without creating duplicate records. Uploads with the same image hash but a conflicting label are quarantined under `status="conflict"` (`_conflicts/`) so they never enter retraining.
- **Target-Separated Model Registry (`GET /models/latest`, `GET /models/versions`, `POST /models/publish`, `GET /models/download/{version}`):** SQLite's `model_versions` table separates `target="mobile"` (`v1`, `v2`, ...) from `target="cloud"` (`cloud-v1`, ...). On startup, `ModelRegistryService` automatically registers `v1` and promotes `v2` when both `.tflite` binaries exist on disk while keeping `v1` downloadable for rollback. Downloads include the `X-Model-SHA256` and `X-Model-Version` headers.
- **Server-Side Cloud Inference (`POST /predict`):** `CloudPredictor` (`backend/services/cloud_inference.py`) lazy-loads the active `EfficientNetB0` `.keras` model behind a thread lock, resizes uploaded images to `224 × 224` RGB `float32`, and returns class probabilities and server inference latency. If TensorFlow or a cloud checkpoint is absent (as in the slim free-tier Docker image), `/predict` fails explicitly with HTTP `503`.
- **Admin-Gated Versioned Retraining (`POST /train`, `GET /training/status`):** Protected by `X-API-Key` (`ECOSORT_ADMIN_TOKEN`), `TrainingManager` runs `05_train_cloud_model.py` and `06_retrain_mobile_model.py` in the background. Each run receives a fresh version (`cloud-vN`, `vN`) so published artifacts and checksums are never overwritten. Newly retrained mobile models register as **unapproved candidates** (`approved=false`, `is_active=false`) until `07_publish_model.py` validates TFLite parity and accuracy gates. New cloud models auto-activate only if `RealWaste` accuracy does not drop below the current active cloud model.

### 2.3 System Architecture & Data Flow

![EcoSort two-tier system architecture and data flow between Tier 1 Android and Tier 2 FastAPI](figures/system_architecture.png)

Data flows through two closed loops. On the **collection loop**, a user classifies an item offline on Android, confirms or corrects the label, stores it in `feedback_queue.json`, and uploads it over HTTPS multipart `POST /feedback` once online; Tier 2 deduplicates the image and saves verified samples into SQLite and `data/incoming/`. On the **deployment loop**, Tier 2 retrains `EfficientNetB0` (`cloud-vN`) and `MobileNetV3-Small` (`vN`), verifies TFLite numerical agreement (`04_export_tflite.py`) and accuracy non-regression (`07_publish_model.py`), publishes `vN` to the registry, and lets Tier 1 pull, SHA-256 verify, and hot-swap the `.tflite` file via `GET /models/latest` and `GET /models/download/{version}`.

### 2.4 Design Decisions & Justifications

| Design Choice | Selected Option | Justification |
|---|---|---|
| Mobile Framework & Runtime | Flutter + `tflite_flutter` (`LiteRT 1.4.0`) | Cross-platform UI paired with native on-device TFLite execution (`noCompress "tflite"`), local file persistence for offline queuing, and zero cloud bandwidth needed for inference. |
| Tier 1 vs. Tier 2 Backbones | `MobileNetV3-Small` (`0.94M`) vs. `EfficientNetB0` (`4.06M`) | `MobileNetV3-Small` stays at `3.58 MB` and `3.54 ms` desktop CPU latency for mobile storage and battery limits, while `EfficientNetB0` (`4.3×` more parameters) provides higher capacity on Tier 2 (`POST /predict` and cloud evaluation). |
| Input Preprocessing Contract | Built-in `include_preprocessing=True`, RGB `224×224` `float32` `[0, 255]` | Keeps normalization inside the exported model graph so Python `tf.data`, Keras evaluation, TFLite export, and Dart `ImagePreprocessor` share the exact same numeric range with zero scaling drift. |
| Persistence & Deployment | FastAPI + SQLite + `LocalFileStorage` + slim Docker | Runs locally or on Render's free tier at zero cost without external managed databases, while `FileStorage` protocol boundaries keep migration to object storage straightforward. |
| Versioned Candidate Gate | Separate `mobile`/`cloud` targets + `approved=false` candidates | Prevents a retraining job from overwriting an already published `mobilenet_v2.tflite` file or breaking its SHA-256 verification before `07_publish_model.py` clears the accuracy and parity checks. |

---

## 3. Data Engineering & Leakage Prevention

EcoSort combines two public waste image datasets mapped onto the shared six-class taxonomy (`configs/labels.json`):

1. **RealWaste (Primary Baseline Dataset):** `4,752` raw images across nine folders. Three categories outside our six-class scope—`Food Organics` (`411`), `Textile Trash` (`318`), and `Vegetation` (`436`), totaling `1,165` images—were excluded, while `Miscellaneous Trash` was mapped to `Trash`. All `3,587` remaining images passed full RGB decode checks (`0` corrupt) and were divided via stratified splitting (`seed=42`, `70/15/15`) into **2,510 train**, **538 validation**, and **539 test** images.
2. **TrashNet (Simulated Incoming Dataset):** `2,527` raw images (`0` corrupt, `0` excluded). Global deduplication across both datasets detected `3` exact-hash groups, `3` decoded-pixel groups, and `29` perceptual-hash (pHash) links at Hamming distance $\le 2$. From those checks, `3` conflicting-label groups (`7` images) and `1` cross-dataset duplicate (a TrashNet copy matching RealWaste) were quarantined, leaving **2,519** usable images split into **1,758 incoming**, **378 validation**, and **383 test** partitions.

| Partition | RealWaste (Baseline) | TrashNet (Simulated Incoming) | Combined Purpose |
|---|---:|---:|---|
| Train / Simulated Incoming | 2,510 | 1,758 | Baseline training (`2,510`), then `4,268` combined |
| Validation | 538 | 378 | Model selection & early stopping (`916` combined) |
| Held-out Test | 539 | 383 | Fixed evaluation partitions (`922` total) |
| Excluded / Quarantined | 1,165 (out-of-scope) | 8 (7 conflict + 1 dup) | Never used in training or evaluation |
| **Raw Discovered** | **4,752** | **2,527** | **7,279 total discovered images** |

![Dataset partition breakdown across RealWaste and TrashNet after deduplication and leakage filtering](figures/dataset_partitions.png)

> **Dataset Disclosure:** All `1,758` `incoming` images come from TrashNet and were not personally collected from Philippine households. Rather than copying files straight into a training directory, `scripts/simulate_incoming_ingestion.py` ran local `mobilenet_v1.tflite` inference on each image and streamed all `1,758` items in batches of `50` through the live FastAPI `POST /feedback/batch` endpoint.

Before any cloud or V2 training run begins, `assert_no_test_leakage()` (`ml/utils/tf_data.py`) collects every `exact_hash` and `decoded_hash` in the combined training and validation sets and aborts if any hash intersects either fixed held-out test set (`539` RealWaste + `383` TrashNet).

*(Note: Once `results/class_distribution.png` generated by `ml/01_prepare_dataset.py` is committed to the repository, it provides the per-class breakdown alongside Figure 3.)*

---

## 4. Machine Learning Pipeline

All Keras models share a `224 × 224 × 3` RGB `[0, 255]` input contract, sparse categorical cross-entropy loss, Adam optimization, and training-only augmentation (`RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`).

- **MobileNetV3-Small V1 (`ml/02_train_baseline.py`):** ImageNet-pretrained `MobileNetV3Small(include_preprocessing=True)` frozen backbone, `GlobalAveragePooling2D`, `Dropout(0.2)`, and `Dense(6, softmax)`. Trained for `20` epochs (`lr=1e-4`, `batch_size=32`) on `RealWaste train` (`2,510` images) and validated on `RealWaste val` (`538` images).
- **EfficientNetB0 Cloud Model (`ml/05_train_cloud_model.py`):** `EfficientNetB0` frozen backbone with `Dropout(0.3)` and `Dense(6, softmax)`. Trained on `RealWaste train` plus verified feedback in `ecosort.db` (`4,268` training images total) and validated on `RealWaste val + TrashNet val` (`916` images): `8` frozen-head epochs (`lr=1e-3`) followed by `3` fine-tuning epochs (`lr=1e-4`) with the top `30` non-`BatchNormalization` layers unfrozen.
- **MobileNetV3-Small V2 (`ml/06_retrain_mobile_model.py`):** Same `MobileNetV3-Small` topology trained on the `4,268` training and `916` validation images for `10` frozen-head epochs (`lr=1e-3`) and `5` fine-tuning epochs (`lr=1e-4`) unfreezing the top `40` non-`BatchNormalization` layers. Passing `--version vN` writes isolated `mobilenet_{version}.keras`, `.tflite`, and result files.
- **TFLite Export & Approval Gate (`ml/04_export_tflite.py`, `ml/07_publish_model.py`):** Converts the saved Keras model to `.tflite` and checks numeric parity against the Keras model. On `30` held-out test images, `mobilenet_v2.tflite` matched Keras predictions on `100%` of argmax classes with a maximum probability difference of `5.25e-06` (well below the `1e-5` gate). `07_publish_model.py` also blocks publication if `RealWaste` test accuracy drops by more than `0.05` or if V2 fails to improve over V1.

---

## 5. System Integration & Engineering Challenges

### 5.1 Mobile-to-Cloud Sync & OTA Flow

During Android device verification, predictions confirmed or corrected offline remained stored locally across app sessions and synced cleanly once connectivity returned. In the captured demonstration session, the **Cloud Sync Queue** screen displayed confirmed entries moving to `SYNCED` status (`2` items synchronized, `0` failures), while **Model & Cloud Settings** verified `v2` download, SHA-256 matching, and live activation on the Home Screen (`Model: v2` chip).

### 5.2 Engineering Challenges & Fixes

- **Preprocessing Parity:** Earlier baseline code mixed `include_preprocessing=False` with manual `mobilenet_v3.preprocess_input()` calls, which risked double-scaling or mismatched normalization in Dart. Switching all mobile and cloud pipelines to `include_preprocessing=True` with raw `[0, 255]` `float32` tensors aligned Python and Flutter (`100%` argmax agreement).
- **Android Toolchain & LiteRT Packaging:** Building `mobile/` with Flutter `3.50.2` hit a JDK 25 / Gradle 8.4 incompatibility, Java/Kotlin JVM-target mismatches across plugins, and a duplicate `org.tensorflow.lite` manifest namespace in `tflite_flutter 0.11.0`. Pinning Temurin JDK 17, upgrading Gradle to `9.5.0`, aligning subproject JVM targets, and moving to `tflite_flutter 0.12.1` (`LiteRT 1.4.0`) yielded a clean debug APK (`182,799,603` bytes) verified on a physical Samsung `SM S908E`.
- **Portable Dataset Manifests:** Early manifests stored machine-local Windows paths, breaking Colab and cross-machine runs. Updating `01_prepare_dataset.py` to emit repository-relative POSIX paths fixed cross-OS execution.
- **Docker Build Context & Render Health Checks:** Deploying the backend to Render initially failed because `ml/__init__.py` was missing for `COPY ml/__init__.py`, `.dockerignore` did not exist (which would pull ~700 MB of dataset files into the Docker context), and `HEALTHCHECK` hardcoded port `8000` instead of `$PORT`. Adding `ml/__init__.py`, `.dockerignore`, `$PORT`-aware `HEALTHCHECK`, and automatic `v2` + `v1` startup bootstrapping resolved container deployment.
- **Cross-Domain Generalization:** `MobileNetV3-Small V1` scored only `37.60%` on `TrashNet` despite `70.87%` on `RealWaste`. Streaming `1,758` incoming feedback images into retraining lifted `V2` to `85.38%` on `TrashNet` and `80.71%` on `RealWaste` without increasing model size.

---

## 6. Performance Evaluation, Cloud Verification & Limitations

### 6.1 Held-Out Classification Accuracy

All accuracy and macro-averaged metrics below were measured on the **same fixed held-out test partitions** (`RealWaste test`: `539` images; `TrashNet test`: `383` images).

| Metric | MobileNetV3 V1 | EfficientNetB0 (Cloud) | MobileNetV3 V2 |
|---|---:|---:|---:|
| RealWaste Test Accuracy | 70.87% | **86.09%** | 80.71% |
| RealWaste Macro Precision | 0.7195 | **0.8562** | 0.8155 |
| RealWaste Macro Recall | 0.6872 | **0.8569** | 0.7986 |
| RealWaste Macro F1-Score | 0.6951 | **0.8549** | 0.8043 |
| TrashNet Test Accuracy | 37.60% | **85.38%** | **85.38%** |
| TrashNet Macro Precision | 0.3906 | 0.8162 | **0.8176** |
| TrashNet Macro Recall | 0.3590 | 0.7672 | **0.7866** |
| TrashNet Macro F1-Score | 0.3178 | 0.7674 | **0.7933** |

Adding the `1,758` validated incoming samples improved `MobileNetV3-Small` by **+9.84 percentage points** on `RealWaste` (`70.87% -> 80.71%`) and **+47.78 percentage points** on `TrashNet` (`37.60% -> 85.38%`). `EfficientNetB0` led on `RealWaste` (`86.09%`), while `MobileNetV3 V2` matched its `85.38%` accuracy on `TrashNet` and edged ahead on `TrashNet` Macro-F1 (`0.7933` vs. `0.7674`).

![Comparison of V1, Cloud EfficientNetB0, and V2 across accuracy, macro-F1, latency, and size](figures/model_comparison.png)

*(Note: Per-class confusion matrices `results/confusion_matrix_v2_realwaste.png`, `results/confusion_matrix_v2_trashnet.png` and training curves `results/training_curves_v2.png`, `results/training_curves_cloud.png` are generated by `05_train_cloud_model.py` and `06_retrain_mobile_model.py` and slot into the LaTeX report automatically once committed.)*

### 6.2 Model Footprint & Inference Latency

| Metric | MobileNetV3 V1 | EfficientNetB0 (Cloud) | MobileNetV3 V2 |
|---|---:|---:|---:|
| Parameter Count | 942,582 | 4,057,257 | 942,582 |
| Deployable Artifact Size | 3.572 MB (TFLite) | 27.676 MB (Keras) | 3.578 MB (TFLite) |
| Desktop CPU Latency (30 samples) | 3.838 ms | 397.573 ms | **3.541 ms** |
| Keras vs. TFLite Parity | 100.0% (`3.22e-06` diff) | N/A | 100.0% (`5.25e-06` diff) |
| Training Duration (Desktop CPU) | 20 epochs | 1,668.76 s | 624.99 s |

On the physical Samsung `SM S908E` Android device running `v2`, a single observed classification on **Paper** (`98.3%` confidence) reported **87 ms** inference latency in the UI. We report this explicitly as a single observed device reading rather than a repeated multi-image benchmark.

### 6.3 Automated Tests & Simulated Ingestion

- **Test Suites:** All **24 Python tests** (`tests/test_data_preparation.py`, `tests/test_backend_api.py`, `tests/test_end_to_end_system.py`, `tests/test_model_lifecycle.py`) and **3 Flutter unit tests** (`flutter test`) passed with `0` failures. The 6 lifecycle tests in `test_model_lifecycle.py` cover SQLite schema migration, `mobile`/`cloud` registry separation, `next_version()` allocation, versioned candidate registration with mocked training scripts, and `POST /predict` validation/mocked inference.
- **Simulated Ingestion:** `scripts/simulate_incoming_ingestion.py` streamed `1,758 / 1,758` `TrashNet incoming` images through live `POST /feedback/batch` in `96.29 s` (`54.77 ms` mean per-image end-to-end latency, `0` rejections), producing `741` confirmed predictions and `1,017` ground-truth corrections.

### 6.4 Live Cloud Deployment Verification

The Tier 2 FastAPI service was deployed to Render at **`https://ecosort-backend-gakv.onrender.com`** and tested on **`2026-12-07T21:22:44Z`** using `scripts/verify_cloud_deployment.py --check-feedback`:

| Endpoint | HTTP Status | Measured Latency (ms) | Observed Result |
|---|---:|---:|---|
| `GET /health` | 200 | 617.29 | `status="ok"`, `database_ready=true`, `active_model=None` |
| `POST /feedback` | 201 | 337.21 | Synthetic 32×32 JPEG ingested (`source="cloud_smoke_test"`) |
| `GET /dataset/stats` | 200 | — | Confirmed persistence (`incoming_total=1, incoming_verified=1`) |
| `GET /models/latest` | 404 | 224.39 | Pending commit of `mobilenet_v1.tflite` & `mobilenet_v2.tflite` |

To stay within Render free-tier RAM limits, `Dockerfile` installs only the API runtime without TensorFlow, so `POST /train` and `POST /predict` (`503`) are reserved for a local PC or VM running `requirements.txt`, and free-tier container restarts reset SQLite and local uploads unless a persistent disk is attached.

### 6.5 System Limitations

1. **Dataset Coverage:** Both datasets are public benchmarks rather than photos from Philippine kitchens or street bins, so locally prevalent multi-layer sachets and wet food-contaminated wrappers remain underrepresented.
2. **Six-Class Scope:** Excluding organics, textiles, and multi-material composites means EcoSort outputs should serve as disposal guidance alongside barangay rules rather than an authoritative recycling guarantee.
3. **Android Timing & Pending Repo Artifacts:** Only a single observed on-device latency reading (`87 ms`) has been recorded so far, and `models/mobile/*.tflite` plus `results/*.png` training plots still await commit from the training workstation to enable live Render OTA `v2` downloads.

---

## 7. Conclusion & Future Work

EcoSort integrates offline Android inference (`MobileNetV3-Small`, `3.58 MB`, `3.541 ms` desktop CPU) with a versioned FastAPI cloud backend (`EfficientNetB0` cloud inference, feedback validation/deduplication, and SHA-256 OTA updates). Incorporating `1,758` verified incoming samples into retraining boosted `MobileNetV3-Small` test accuracy by **+9.84 percentage points** on `RealWaste` (`80.71%`) and **+47.78 percentage points** on `TrashNet` (`85.38%`). Future work includes committing the remaining `.tflite` and plot artifacts for live Render OTA verification, running a 30-image on-device Android latency benchmark for both `v1` and `v2`, collecting a Philippine sachet and household packaging dataset, expanding categories to organics and textiles, and testing post-training `int8` quantization.

---

## 8. References

1. Republic of the Philippines. 2001. *Republic Act No. 9003: Ecological Solid Waste Management Act of 2000*. Official Gazette of the Republic of the Philippines.
2. S. Single, S. Iranmanesh, and R. Raad. 2023. *RealWaste: A Novel Real-Life Data Set for Landfill Waste Classification Using Deep Learning*. Information 14, 12 (2023), 633. UCI Machine Learning Repository.
3. M. Yang and G. Thung. 2016. *Classification of Trash for Recyclability Status*. CS229 Project Report, Stanford University (TrashNet Dataset).
4. A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q. V. Le, and H. Adam. 2019. *Searching for MobileNetV3*. In Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 1314–1324.
5. M. Tan and Q. V. Le. 2019. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. In Proceedings of the International Conference on Machine Learning (ICML), 6105–6114.
6. Google LLC. 2025. *LiteRT (TensorFlow Lite) On-Device Machine Learning Runtime & `tflite_flutter` Plugin*. https://ai.google.dev/edge/litert
7. Google LLC. 2025. *Flutter Cross-Platform UI Toolkit*. https://flutter.dev
8. S. Ramírez. 2025. *FastAPI Web Framework for Python*. https://fastapi.tiangolo.com
