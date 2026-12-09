# EcoSort On-Device Android Benchmarks (Real Philippine Household Waste)

This document records actual on-device smartphone classification accuracy and inference latency measured directly inside the **EcoSort Flutter Android application** on real Philippine household waste and packaging items, comparing **Model V1** (`mobilenet_v1.tflite`, `3.57 MB`) and **Model V2** (`mobilenet_v2.tflite`, `3.58 MB`).

---

## 1. Test Environment

- **Device:** Samsung Galaxy S22 Ultra (`SM S908E`, `android-arm64`, Android 13 / API 33)
- **Application Runtime:** Flutter (`3.50.2`) + `tflite_flutter` (`0.12.1`, LiteRT `1.4.0`)
- **Models Evaluated:**
  - **V1:** `MobileNetV3-Small` (`v1-bundled`, trained on `RealWaste train` only)
  - **V2:** `MobileNetV3-Small` (`v2`, retrained on `RealWaste train` + `1,758` `TrashNet incoming` samples)
- **Sample Set:** `16` real smartphone photographs across 5 material categories (`Cardboard`, `Glass`, `Metal`, `Paper`, `Plastic`). *(`Trash` residual sachet/wrapper items were not yet included in this 16-photo batch.)*
- **Latency Measurement:** On-device TFLite `Stopwatch` timing around `interpreter.run(input, output)` displayed on `ClassificationResultScreen`.

---

## 2. Overall Summary (On-Device Android vs. Desktop CPU)

| Metric | MobileNetV3 V1 | MobileNetV3 V2 |
|---|---:|---:|
| **Real Philippine Waste Accuracy (16 photos)** | **7 / 16 (43.75%)** | **6 / 16 (37.50%)** |
| **On-Device Android Mean Latency** | **76.56 ms** | **71.19 ms** |
| **On-Device Android Median Latency** | **75.5 ms** | **71.5 ms** |
| **On-Device Android Min / Max Latency** | 66 ms / 91 ms | 61 ms / 81 ms |
| **Desktop CPU Reference Latency (`ml/08_evaluate_system.py`)** | 3.838 ms | 3.541 ms |
| **Held-Out RealWaste Test Accuracy (539 imgs)** | 70.87% | 80.71% |
| **Held-Out TrashNet Test Accuracy (383 imgs)** | 37.60% | 85.38% |

> **Latency Note:** On-device mobile latency (`~71–77 ms`) is ~20× slower than Desktop CPU (`~3.5–3.8 ms`) due to mobile ARM CPU constraints, yet remains well under `100 ms`—providing near-instant offline classification without internet access.

---

## 3. Per-Category Accuracy Breakdown

| Actual Category | Samples | V1 Correct | V2 Correct | Observed Confusions |
|---|---:|---:|---:|---|
| **Cardboard** | 4 | **3 / 4** (75.0%) | **3 / 4** (75.0%) | 1 confused with `Plastic` (V1) or `Paper` (V2) |
| **Glass** | 2 | **0 / 2** (0.0%) | **1 / 2** (50.0%) | Transparent glass frequently confused with `Plastic` |
| **Metal** | 2 | **2 / 2** (100.0%) | **0 / 2** (0.0%) | V2 confused metallic reflections with `Glass` and `Trash` |
| **Paper** | 2 | **1 / 2** (50.0%) | **1 / 2** (50.0%) | 1 sample confused with `Cardboard` in both versions |
| **Plastic** | 6 | **1 / 6** (16.7%) | **1 / 6** (16.7%) | Mixed confusions with `Cardboard`, `Paper`, `Glass`, and `Trash` |
| **Trash** | 0 | N/A | N/A | Pending residual sachet/wrapper test photos |
| **Total** | **16** | **7 / 16 (43.75%)** | **6 / 16 (37.50%)** | — |

---

## 4. Full Trial-by-Trial Log (16 Samples)

| Trial # | Actual Category | V1 Prediction | V1 Correct? | V1 Latency (ms) | V2 Prediction | V2 Correct? | V2 Latency (ms) |
|---:|---|---|---|---:|---|---|---:|
| 1 | Plastic | Cardboard | No | 76 | Paper | No | 64 |
| 2 | Cardboard | Cardboard | **Yes** | 77 | Cardboard | **Yes** | 73 |
| 3 | Cardboard | Plastic | No | 72 | Paper | No | 73 |
| 4 | Cardboard | Cardboard | **Yes** | 68 | Cardboard | **Yes** | 70 |
| 5 | Cardboard | Cardboard | **Yes** | 75 | Cardboard | **Yes** | 61 |
| 6 | Plastic | Cardboard | No | 90 | Cardboard | No | 72 |
| 7 | Plastic | Glass | No | 89 | Trash | No | 69 |
| 8 | Plastic | Plastic | **Yes** | 84 | Plastic | **Yes** | 71 |
| 9 | Paper | Cardboard | No | 70 | Cardboard | No | 73 |
| 10 | Paper | Paper | **Yes** | 69 | Paper | **Yes** | 77 |
| 11 | Metal | Metal | **Yes** | 91 | Glass | No | 78 |
| 12 | Metal | Metal | **Yes** | 66 | Trash | No | 67 |
| 13 | Plastic | Paper | No | 81 | Cardboard | No | 81 |
| 14 | Glass | Plastic | No | 77 | Glass | **Yes** | 67 |
| 15 | Glass | Plastic | No | 71 | Plastic | No | 71 |
| 16 | Plastic | Glass | No | 69 | Glass | No | 72 |

---

## 5. Interpretation & Academic Insights

1. **Responsive Offline Edge Performance:** Both `MobileNetV3-Small` models run in **71–77 ms** on average on-device, confirming that local TensorFlow Lite inference is viable for real-time waste sorting without network dependence.
2. **Real-World Domain Shift Beyond Benchmark Datasets:** While adding `1,758` `TrashNet incoming` images boosted Model V2 accuracy to **80.71% (RealWaste)** and **85.38% (TrashNet)** on fixed benchmark test sets, real Philippine household photos scored **43.75% (V1)** and **37.50% (V2)**. Two main factors explain this gap:
   - **Environmental & Background Shift:** `TrashNet` consists mostly of centered items on plain white studio backgrounds, whereas real household photos contain indoor tabletops, cluttered backgrounds, shadows, and printed commercial packaging labels.
   - **Transparent & Reflective Materials:** Clear `Plastic` bottles and `Glass` containers share strong visual overlap under indoor lighting, while metallic highlights on `Metal` cans caused V2 to misclassify them as `Glass` or `Trash`.
3. **Validation of EcoSort's Closed-Loop Architecture:** These findings directly justify why EcoSort does not treat Model V2 as static or infallible. Instead, the system provides:
   - **Low-confidence warnings (`< 60%`)** and **user correction capture** (`Confirm` / `Correct Label`) so real Philippine household examples can be collected into Tier 2 (`POST /feedback`).
   - **OTA Rollback** (`ModelManagerService.rollback()`) so users or administrators can immediately revert to `v1-bundled` if a newly deployed model underperforms on local real-world inputs.

---

## 6. Optional Pre-Commit Additions (For Tester / Member 2)

Before committing this file, you may optionally fill in these observed checks from your live phone test:
- **Offline Inference Check (Airplane Mode):** *Passed / Not yet recorded*
- **Cloud Feedback Sync (`POST /feedback` -> Render):** *Passed / Not yet recorded*
- **OTA `v2` Download & Rollback Verified on Render URL:** *Passed / Not yet recorded*
- **Optional `Trash` Sachet Samples:** Add 2–3 residual sachet/wrapper trials if tested.
