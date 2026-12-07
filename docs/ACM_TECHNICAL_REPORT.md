# EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation

**Course:** CEMCLRN / MAC-LRN — Group 7  
**Authors:** Nathan James Catapang, Raeka Estrelle Hernaez, Ram Miguel Liwanag, Paul Rhazzel Serrano, Chelsea Nichole Tamayo  
**Repository:** `SmartWasteSegregation_CEMCLRNGRP7`

---

## Abstract

Improper household waste segregation remains a persistent challenge in the Philippines, where mixed packaging and unclear material categories contaminate recyclable streams and overload municipal collection. **EcoSort** addresses this problem through an end-to-end, two-tier machine learning system spanning an **Android mobile application (Tier 1)** and a **Python cloud backend and training pipeline (Tier 2)**. Tier 1 runs a lightweight `MobileNetV3-Small` TensorFlow Lite model locally on the smartphone for offline waste classification across six shared categories (*Cardboard, Glass, Metal, Paper, Plastic, Trash*) and provides localized segregation guidance. Users can confirm or correct predictions, queuing verified feedback offline for synchronization when connectivity returns. Tier 2 ingests validated feedback via a FastAPI service backed by SQLite and content-addressed image storage, trains a higher-capacity `EfficientNetB0` cloud model (`4.06M` parameters), retrains an updated `MobileNetV3-Small` (`0.94M` parameters, `3.58 MB` `.tflite`) Model V2, validates TFLite numerical parity (`100%` argmax agreement on 30 held-out samples, max probability difference `5.25e-06`), and publishes approved updates for over-the-air mobile activation with SHA-256 verification and rollback. Using `RealWaste` (`3,587` usable images) for baseline V1 training and `1,758` `TrashNet` `incoming` images streamed through the live FastAPI ingestion endpoint to simulate mobile feedback, **MobileNetV3-Small V2** improved test accuracy from **70.87% to 80.71%** on `RealWaste` and from **37.60% to 85.38%** on `TrashNet` on fixed held-out test partitions.

---

## 1. Introduction & Problem Definition

Solid waste management in Philippine households is complicated by diverse packaging materials—PET bottles, tin cans, corrugated cartons, glass jars, clean paper, and multi-layer residual plastics—that are frequently mixed at the point of disposal. Once recyclables are contaminated by food residue or residual trash, recovery at barangay Materials Recovery Facilities (MRFs) becomes costly or impossible.

A practical decision-support assistant must satisfy two competing constraints:
1. **Accessibility & Offline Availability**: Users sort waste in kitchens, garages, or outdoors where mobile internet may be intermittent or unavailable. Inference must run locally on a smartphone without cloud round-trips.
2. **Continuous Adaptation**: A model trained solely on one dataset generalizes poorly to different lighting, backgrounds, or packaging styles (demonstrated by V1's `37.60%` cross-domain accuracy on `TrashNet`). The system therefore needs a feedback loop that collects user-verified corrections in the cloud, retrains models, and pushes verified updates back to the mobile client.

---

## 2. System Design & Computing Environments

EcoSort integrates **Mobile (Tier 1)** and **Cloud (Tier 2)** computing environments, connected via a versioned REST API contract (`backend/` and `mobile/`).

```text
Tier 1 (Flutter Android + LiteRT/TFLite)
  Camera / Gallery -> RGB 224x224 Float32 [0..255] -> MobileNetV3-Small TFLite
  -> Confidence Check (<60% warning) + Segregation Guide
  -> Confirm / Correct -> Persistent Offline Queue (feedback_queue.json)
  -> [When Online] Multipart POST /feedback -> Tier 2 FastAPI

Tier 2 (FastAPI + SQLite + TensorFlow/Keras)
  POST /feedback(/batch) -> Image Decode + Hash Dedup + Conflict Quarantine
  -> SQLite (feedback, training_jobs, model_versions [mobile/cloud]) + Image Storage
  -> EfficientNetB0 Cloud Training (05_train_cloud_model.py -> POST /predict)
  -> MobileNetV3-Small Retraining (06_retrain_mobile_model.py -> unapproved candidate vN)
  -> TFLite Export & Parity Check (04_export_tflite.py)
  -> Approval Gate & Publish (07_publish_model.py -> POST /models/publish)
  -> [Tier 1 OTA Check] GET /models/latest + SHA-256 Download + Activation / Rollback
```

Each `/train` run allocates a fresh version (`cloud-vN` / `vN`) and registers mobile outputs as unapproved candidates until `07_publish_model.py` passes the accuracy and TFLite parity gates, ensuring published artifacts and SHA-256 digests are never overwritten.

### Justification of Key Implementation Decisions

| Decision | Choice | Justification |
|---|---|---|
| Mobile Framework & Runtime | Flutter + `tflite_flutter` (`LiteRT 1.4.0`) | Cross-platform Dart UI with native on-device TFLite inference, `noCompress "tflite"` APK packaging, and offline persistence. |
| Mobile Backbone | `MobileNetV3-Small` (`942,582` params, `3.58 MB` `.tflite`) | Compact depthwise-separable architecture fast enough for sub-5 ms desktop CPU and responsive mobile inference. |
| Cloud Backbone | `EfficientNetB0` (`4,057,257` params, `27.68 MB` `.keras`) | Over `4.3×` the parameter count of `MobileNetV3-Small`, providing a higher-capacity cloud benchmark on Tier 2. |
| Standardized Preprocessing | `include_preprocessing=True`, RGB `224×224` `float32` `[0, 255]` | Eliminates normalization drift between Python (`tf.data`), TFLite export, and Dart (`ImagePreprocessor`). |
| Backend & Persistence | FastAPI + SQLite + `LocalFileStorage` | Clean protocol abstractions allow zero-cost local/cloud-VM deployment (`Dockerfile` / `render.yaml`) while remaining portable to cloud object storage and managed databases. |

---

## 3. Data Engineering & Leakage Prevention

EcoSort combines two public datasets under a canonical six-class taxonomy (`configs/labels.json`: `Cardboard=0, Glass=1, Metal=2, Paper=3, Plastic=4, Trash=5`):

1. **RealWaste (Primary Baseline Dataset)**: `4,752` discovered images across nine original folders. Three unsupported categories (`Food Organics`: `411`, `Textile Trash`: `318`, `Vegetation`: `436`) totaling `1,165` images were excluded, while `Miscellaneous Trash` was mapped to `Trash`. All `3,587` remaining images passed full RGB decode verification (`0` corrupt), yielding **2,510 train**, **538 validation**, and **539 test** images via stratified `70/15/15` splitting (`seed=42`).
2. **TrashNet (Secondary / Simulated Incoming Dataset)**: `2,527` discovered images (`0` corrupt, `0` excluded). After global deduplication across both datasets (`3` exact-hash groups, `3` decoded-pixel groups, `29` perceptual-hash links at Hamming distance ≤ 2), `3` conflicting-label groups (`7` images) and `1` cross-dataset duplicate (`TrashNet` copy) were quarantined, leaving **2,519** usable images split into **1,758 incoming**, **378 validation**, and **383 test** partitions.

To preserve academic integrity, **TrashNet is explicitly disclosed as simulated incoming mobile data** rather than personally collected photographs. Rather than copying files into a training folder, `scripts/simulate_incoming_ingestion.py` ran local `mobilenet_v1.tflite` inference on all `1,758` `incoming` images and streamed them in batches of `50` through the live FastAPI `POST /feedback/batch` endpoint (`1,758 / 1,758` accepted, `100%` ingestion success rate, `96.29 s` total duration, `54.77 ms` mean per-image end-to-end ingestion latency). Before every cloud and V2 training run, `assert_no_test_leakage()` verified zero SHA-256 or decoded-pixel overlap against both fixed test sets (`539` RealWaste + `383` TrashNet).

---

## 4. Machine Learning Implementation

- **Baseline Model V1 (`ml/02_train_baseline.py`)**: `MobileNetV3-Small` (frozen ImageNet backbone, `Dropout(0.2)`, `Dense(6, softmax)`), trained for `20` epochs on `RealWaste train` (`2,510` images) with Adam (`lr=1e-4`), sparse categorical cross-entropy, and training-only augmentation (horizontal flip, rotation `0.08`, zoom `0.10`).
- **Cloud Model (`ml/05_train_cloud_model.py`)**: `EfficientNetB0` (`Dropout(0.3)`) trained on `RealWaste train` + `1,758` verified incoming images from `ecosort.db` (`4,268` total training images), validated on `RealWaste validation` + `TrashNet validation` (`916` images): `8` frozen-head epochs (`lr=1e-3`) followed by `3` fine-tuning epochs (`lr=1e-4`, top `30` layers unfrozen with `BatchNormalization` frozen).
- **Updated Mobile Model V2 (`ml/06_retrain_mobile_model.py`)**: `MobileNetV3-Small` trained on the same `4,268` training and `916` validation images (`10` frozen-head epochs at `lr=1e-3` + `5` fine-tuning epochs at `lr=1e-4` with top `40` layers unfrozen, `BatchNormalization` frozen), then exported via `ml/04_export_tflite.py` and gated by `ml/07_publish_model.py`.

---

## 5. System Integration & Challenges Encountered

1. **Preprocessing Parity**: Early baseline code combined `include_preprocessing=False` with manual `mobilenet_v3.preprocess_input()`, risking double or mismatched scaling in Dart. Standardizing on `include_preprocessing=True` with raw `[0, 255]` `float32` RGB inputs aligned Python training, TFLite export, and Dart `ImagePreprocessor` (`100%` Keras-vs-TFLite argmax agreement).
2. **Android Build Toolchain Compatibility**: Building `mobile/` with Flutter `3.50.2` uncovered a JDK 25 / Gradle 8.4 incompatibility, a Java/Kotlin JVM-target mismatch in plugins, and a duplicate `org.tensorflow.lite` Android manifest namespace in `tflite_flutter 0.11.0`. Resolving these via Temurin JDK 17, Gradle 9.5.0, subproject JVM target alignment, and upgrading to `tflite_flutter 0.12.1` (`LiteRT 1.4.0`) produced a verified debug APK (`182,799,603` bytes) deployed on a physical Samsung `SM S908E` Android device.
3. **Cross-Platform Manifest Portability**: Early dataset manifests stored Windows absolute paths; converting `01_prepare_dataset.py` to emit repository-relative POSIX paths enabled seamless reuse across Windows and Linux/Google Colab.

---

## 6. Performance Evaluation & Results

All model accuracy metrics below were measured on the **same fixed held-out test partitions** (`RealWaste test`: `539` images; `TrashNet test`: `383` images). Latency benchmarks were measured on **Windows Desktop CPU** over `30` held-out images; on-device Android smartphone latency is measured separately during live device testing.

| Metric | MobileNetV3 V1 | EfficientNetB0 (Cloud) | MobileNetV3 V2 |
|---|---:|---:|---:|
| **RealWaste Test Accuracy** | 70.87% | **86.09%** | 80.71% |
| **RealWaste Macro Precision** | 0.7195 | **0.8562** | 0.8155 |
| **RealWaste Macro Recall** | 0.6872 | **0.8569** | 0.7986 |
| **RealWaste Macro F1-Score** | 0.6951 | **0.8549** | 0.8043 |
| **TrashNet Test Accuracy** | 37.60% | **85.38%** | **85.38%** |
| **TrashNet Macro Precision** | 0.3906 | 0.8162 | **0.8176** |
| **TrashNet Macro Recall** | 0.3590 | 0.7672 | **0.7866** |
| **TrashNet Macro F1-Score** | 0.3178 | 0.7674 | **0.7933** |
| **Parameter Count** | 942,582 | 4,057,257 | 942,582 |
| **Deployable Model Size** | 3.572 MB (TFLite) | 27.676 MB (Keras) | 3.578 MB (TFLite) |
| **Desktop CPU Inference Latency** | 3.838 ms | 397.573 ms | **3.541 ms** |
| **On-Device Android Latency** | *Measured in live demo* | N/A (Cloud) | *Measured in live demo* |
| **Keras vs. TFLite Agreement** | 100.0% (`3.22e-06` diff) | N/A | 100.0% (`5.25e-06` diff) |
| **Training Duration (Desktop CPU)** | 20 epochs | 1,668.76 s | 624.99 s |

### System & Integration Verification
- **Automated Test Suite (`pytest`)**: All `18` unit and integration tests (`tests/test_data_preparation.py`, `tests/test_backend_api.py`, `tests/test_end_to_end_system.py`) and `3` Flutter unit tests (`flutter test`) passed with `0` failures.
- **Ingestion Reliability**: `1,758 / 1,758` simulated mobile feedback records (`741` confirmed, `1,017` corrected by ground truth) ingested with `0` rejections; duplicate and label-conflict handling verified in automated tests.
- **OTA Update Verification**: `ml/07_publish_model.py` passed all approval gates and published `v2` (`sha256: fd1c12e0...`) via `POST /models/publish`, confirmed active on `GET /models/latest` while preserving `v1` for rollback.

---

## 7. Conclusions & Future Work

EcoSort demonstrates that integrating a lightweight offline mobile classifier with a cloud feedback, retraining, and versioned distribution pipeline substantially improves generalization without sacrificing mobile efficiency. Incorporating `1,758` validated feedback images increased `MobileNetV3-Small` accuracy by **+9.83 percentage points** on `RealWaste` and **+47.78 percentage points** on `TrashNet`, while keeping the deployable `.tflite` artifact at `3.58 MB` and `3.54 ms` desktop CPU latency. Future work includes expanding the taxonomy to include `Food Organics`, `Textile Trash`, and `Vegetation`, collecting a larger corpus of Philippine-specific sachet and packaging photographs, and evaluating int8 post-training quantization on target Android devices.
