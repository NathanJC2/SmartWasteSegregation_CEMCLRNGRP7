# EcoSort — 15-Minute Live Demonstration Plan

**Project:** EcoSort — Smart Waste Segregation Assistant  
**Group:** Group 7 (Catapang, Hernaez, Liwanag, Serrano, Tamayo)  
**Target Duration:** 15 minutes (12 minutes live demo + 3 minutes Q&A buffer)

---

## Pre-Demo Checklist

1. **Terminal 1 (FastAPI Backend — Repo Root)**:
   ```powershell
   $env:ECOSORT_ADMIN_TOKEN = "ecosort-demo-token"
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
2. **Terminal 2 (ADB Port Forwarding for Connected Android Phone)**:
   ```powershell
   "%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe" reverse tcp:8000 tcp:8000
   ```
3. **Android Phone**:
   - EcoSort installed and initially running bundled **Model V1** (`v1-bundled`).
   - Screen mirroring active (e.g. `scrcpy` or Android Studio Device Mirroring) for projection.
   - Sample real household packaging items ready on the table (e.g., PET plastic bottle, corrugated cardboard box, aluminum can, glass jar, clean paper, multi-layer snack sachet).

---

## Step-by-Step Script (15 Minutes)

### 1. Problem & Architecture Overview (0:00 – 1:30)
- Introduce the waste segregation challenge in the Philippines (mixed household packaging, recyclable contamination).
- Show the two-tier architecture diagram in `docs/ARCHITECTURE.md`:
  - **Tier 1 (Mobile / Offline Edge)**: Flutter Android app + `MobileNetV3-Small` TFLite model.
  - **Tier 2 (Cloud)**: FastAPI backend + SQLite/storage + `EfficientNetB0` cloud trainer + `MobileNetV3-Small` retraining & model registry.

### 2. Initial Mobile Model V1 Classification & Offline Inference (1:30 – 4:00)
- Turn **Airplane Mode ON** on the Android phone (confirm **Offline Mode (Local TFLite Ready)** chip in Home Screen).
- Capture a real household item (e.g., PET plastic bottle) via **Take Photo** or **Gallery**.
- Point out:
  - Predicted waste category + confidence bar + **inference latency (ms)** + `v1-bundled` tag.
  - **Philippine waste segregation guide** (bin category, rinse/dry/flatten instructions).
  - Low-confidence warning behavior (< 60%) if an ambiguous item is tested.

### 3. User Feedback, Correction & Offline Queue (4:00 – 5:30)
- While still offline, demonstrate **Confirm** on one item and **Correct Label** on a misclassified or low-confidence item.
- Open the **Cloud Sync Queue** screen and show items persisted locally in `PENDING` state.

### 4. Mobile-to-Cloud Data Transmission & Cloud Management (5:30 – 7:30)
- Turn **Airplane Mode OFF** (or tap **Sync Now**).
- Show queued items automatically transitioning to `SYNCED` (and duplicate protection if re-sent).
- In a browser or PowerShell, query:
  - `GET http://127.0.0.1:8000/dataset/stats` showing incoming verified records separated from conflicts (`predicted_label` vs. `verified_label`).
  - Show `data/incoming/images/` where uploaded images are stored by verified category.

### 5. Cloud Retraining Workflow & Actual Experimental Results (7:30 – 9:30)
- Explain how TrashNet's `incoming` partition (`1,758` images) was streamed through `POST /feedback/batch` (`scripts/simulate_incoming_ingestion.py`) to simulate scaled user feedback while keeping `RealWaste test` (`539` images) and `TrashNet test` (`383` images) strictly held out.
- Show the training trigger endpoint (`POST /train` with `X-API-Key`) and present the actual pre-trained results in `results/model_comparison.md` and `results/model_comparison.png`:
  - **MobileNetV3 V1** vs. **EfficientNetB0 (Cloud)** vs. **MobileNetV3 V2**.
  - Show confusion matrices (`results/confusion_matrix_*.png`) and training curves (`results/training_curves_*.png`).

### 6. Model Version Publication & Over-the-Air Mobile Update (9:30 – 12:00)
- Show `GET http://127.0.0.1:8000/models/latest` returning approved Model **`v2`** with SHA-256 checksum and evaluation metrics.
- On the Android phone, open **Model & Cloud Settings**:
  1. Tap **Check Update** → displays remote `v2` metadata & checksum.
  2. Tap **Download & Activate** → downloads `mobilenet_v2.tflite`, verifies SHA-256, validates `[1, 224, 224, 3]` tensor compatibility, and activates `v2` without reinstalling the APK.
  3. Mention built-in **Rollback** button restoring the previous working model if activation ever fails.
- Re-classify a waste item on the Home Screen and point out the updated **`Model: v2`** badge.

### 7. Q&A and Wrap-Up (12:00 – 15:00)
- Answer instructor questions on data leakage prevention, duplicate quarantine, offline-first design, and Philippine deployment considerations.
