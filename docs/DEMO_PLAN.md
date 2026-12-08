# EcoSort — 15-Minute Live Demonstration Plan

**Project:** EcoSort — Smart Waste Segregation Assistant  
**Group:** Group 7 (Catapang, Hernaez, Liwanag, Serrano, Tamayo)  
**Target Duration:** 15 minutes (12 minutes presentation + live demo, 3 minutes Q&A)

---

## Speaker Assignments & Timing

| Time | Segment | Assigned Speaker | Focus |
|---|---|---|---|
| 0:00 – 2:00 | Problem, Architecture & Dataset Prep | **Raeka Estrelle Hernaez** | Philippine household waste problem (RA 9003), two-tier design, RealWaste/TrashNet splits & `assert_no_test_leakage()` |
| 2:00 – 5:30 | Tier 1 Live Offline Mobile Demo | **Chelsea Nichole Tamayo** | Airplane Mode ON, local TFLite inference, 60% confidence prompt, Philippine MRF/sachet disposal tips, confirm/correct into local offline queue |
| 5:30 – 8:00 | Tier 2 Live Cloud Sync & Render Backend | **Paul Rhazzel Serrano** | Reconnect phone, sync queue to `https://ecosort-backend-gakv.onrender.com`, `/health`, `/dataset/stats`, dedup/conflict quarantine, Docker/Render & `POST /predict` |
| 8:00 – 10:30 | Retraining Pipeline & Model Results | **Nathan James Catapang** | `1,758` TrashNet simulated incoming stream, `EfficientNetB0` vs. `MobileNetV3-Small V1/V2`, TFLite parity check, versioned candidate gate |
| 10:30 – 12:00 | OTA Model Update, Tests & Wrap-Up | **Ram Miguel Liwanag** | Publish `v2`, OTA download + SHA-256 verify/rollback on phone, 24 Python + 3 Flutter tests, limitations & future work |
| 12:00 – 15:00 | Q&A | **All 5 Members** | Each member answers questions on their assigned tier/component |

---

## Pre-Demo Checklist

1. **Primary Cloud Backend (Live on Render — Public HTTPS):**
   - Service URL: `https://ecosort-backend-gakv.onrender.com`
   - Wake/check before starting: open `https://ecosort-backend-gakv.onrender.com/health` or `/docs` (free-tier Render containers sleep after inactivity and take ~30–50 s to cold-start).
2. **Local PC Fallback / Full ML Server (for live `POST /train` and `POST /predict` with TensorFlow):**
   ```powershell
   $env:ECOSORT_ADMIN_TOKEN = "ecosort-demo-token"
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
   ```powershell
   "%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" reverse tcp:8000 tcp:8000
   ```
3. **Android Phone (Physical Device):**
   - EcoSort installed and initially running bundled **Model V1** (`v1`).
   - Screen mirroring (`scrcpy` or Android Studio Device Mirroring) visible on projector.
   - Sample packaging ready on the table: PET plastic bottle, corrugated cardboard box, empty tin/aluminum can, glass jar, clean paper, and a 3-in-1 coffee/snack sachet.

---

## Step-by-Step Script (15 Minutes)

### 1. Problem, Two-Tier Design & Dataset Prep (0:00 – 2:00) — *Raeka Estrelle Hernaez*
- Introduce household waste mixing in the Philippines: clean recyclables get contaminated before reaching barangay MRFs or junkshops, and people often sort in kitchens or garages without mobile data.
- Walk through `docs/figures/system_architecture.png`:
  - **Tier 1 (Mobile / Offline Edge):** Flutter Android app + `MobileNetV3-Small` TFLite (`3.58 MB`).
  - **Tier 2 (Cloud):** FastAPI backend + SQLite/storage + `EfficientNetB0` (`4.06M` params) + versioned `MobileNetV3-Small` retraining.
- Briefly highlight `RealWaste` (`3,587` usable images) and `TrashNet` (`2,519` usable images after global hash/pHash deduplication and `assert_no_test_leakage()`).

### 2. Tier 1 Live Offline Inference & Philippine Disposal Tips (2:00 – 5:30) — *Chelsea Nichole Tamayo*
- Turn **Airplane Mode ON** on the Android phone and confirm the offline status chip on the Home Screen.
- Capture a real household item (e.g., PET plastic bottle or clean paper) via **Take Photo** or **Gallery**.
- Point out on the Result Screen:
  - Predicted category, confidence bar, inference latency (ms), and active model badge.
  - Philippine-context guidance from `WasteCategoryGuide` (rinsing sardine/tuna cans, keeping cartons dry, putting 3-in-1 sachets into *Residual Waste / Di-Nabubulok*).
  - Low-confidence prompt when confidence drops below `60%`.
- While still offline, tap **Confirm** on one item and **Correct Label** on another, then open **Cloud Sync Queue** to show both items persisted locally as `PENDING`.

### 3. Mobile-to-Cloud Sync & Live Render Backend (5:30 – 8:00) — *Paul Rhazzel Serrano*
- Turn **Airplane Mode OFF** (or tap **Sync Now**) with the app pointed at `https://ecosort-backend-gakv.onrender.com` (or local `127.0.0.1:8000` over `adb reverse`).
- Show queued items transitioning to `SYNCED` with zero failures.
- Open `/docs`, `/health`, and `/dataset/stats` on the Render backend to show live ingestion counts and explain how `validation.py` computes `exact_hash` (SHA-256) and `decoded_hash` to block duplicates and quarantine conflicting labels under `_conflicts/`.
- Note why Render runs the slim API container (`ml/__init__.py`, `.dockerignore`, `$PORT` health check) while `POST /predict` (`EfficientNetB0`) and `POST /train` run on a TensorFlow-equipped PC/VM.

### 4. Retraining Pipeline & Evaluation Results (8:00 – 10:30) — *Nathan James Catapang*
- Explain how `scripts/simulate_incoming_ingestion.py` streamed `1,758` `TrashNet incoming` images through `POST /feedback/batch` (`54.77 ms` mean per-image latency, `0` rejections) while keeping `RealWaste test` (`539`) and `TrashNet test` (`383`) strictly held out.
- Show `docs/figures/model_comparison.png` and discuss results:
  - `MobileNetV3 V1`: `70.87%` RealWaste, `37.60%` TrashNet (`3.838 ms` desktop CPU).
  - `EfficientNetB0 (Cloud)`: `86.09%` RealWaste, `85.38%` TrashNet (`397.573 ms` desktop CPU, `27.68 MB`).
  - `MobileNetV3 V2`: `80.71%` RealWaste, `85.38%` TrashNet (`3.541 ms` desktop CPU, `3.58 MB`), with `100%` Keras-to-TFLite agreement (`5.25e-06` max diff).
- Explain versioned retraining: `/train` allocates `cloud-vN` and unapproved mobile `vN` candidates so published SHA-256 checksums are never overwritten until `07_publish_model.py` clears its gates.

### 5. OTA Model Update, Testing & Wrap-Up (10:30 – 12:00) — *Ram Miguel Liwanag*
- Query `GET /models/latest` showing approved Model `v2` metadata and SHA-256 digest.
- On the phone, open **Model & Cloud Settings**:
  1. Tap **Check Update** to fetch `v2` metadata.
  2. Tap **Download & Activate** to download `mobilenet_v2.tflite`, verify SHA-256 and `[1, 224, 224, 3]` shape, and switch to `v2` without reinstalling the APK (noting **Rollback** to `v1` if validation ever fails).
- Re-classify a sample item and show the updated `Model: v2` badge.
- Close with system verification (**24 Python tests** + **3 Flutter unit tests** passing) and key limitations (public datasets, 6-class scope, multi-layer sachets).

### 6. Q&A (12:00 – 15:00) — *All 5 Members*
- **Raeka:** Problem scope, dataset curation, and `assert_no_test_leakage()` checks.
- **Chelsea:** Flutter UI, local TFLite preprocessing, Philippine MRF tips, and offline queue.
- **Paul:** FastAPI endpoints, deduplication/conflict quarantine, Render deployment, and `POST /predict`.
- **Nathan:** `MobileNetV3-Small` vs. `EfficientNetB0` training, TFLite parity, and versioned candidate gating.
- **Ram:** OTA SHA-256 verification/rollback, automated test coverage, and limitations.
