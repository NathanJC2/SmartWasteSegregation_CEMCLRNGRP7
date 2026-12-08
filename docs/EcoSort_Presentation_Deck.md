# EcoSort — Final Presentation Slide Deck (12 Slides, 15 Minutes)

**Deck PDF:** [EcoSort_Presentation_Deck.pdf](EcoSort_Presentation_Deck.pdf)  
**Group 7:** Nathan James Catapang, Raeka Estrelle Hernaez, Ram Miguel Liwanag, Paul Rhazzel Serrano, Chelsea Nichole Tamayo

---

## Slide 1 — Title & Team (0:00 – 0:25) | *Raeka Estrelle Hernaez*
- **Title:** EcoSort: A Two-Tier Mobile and Cloud Machine Learning System for Household Waste Segregation
- **Course:** CEMCLRN / MAC-LRN — Group 7 (De La Salle University)
- **Live Cloud API:** `https://ecosort-backend-gakv.onrender.com`
- **Speaker Notes:** Introduce the project name, team members, and goal: offline smartphone waste sorting paired with cloud retraining and over-the-air updates.

## Slide 2 — Problem Statement & Constraints (0:25 – 1:10) | *Raeka Estrelle Hernaez*
- Household waste in the Philippines mixes recyclables (PET, cans, cartons, glass, paper) with wet food residue and sachets, contaminating streams before barangay MRF pickup (RA 9003).
- **Constraint 1 (Offline First):** Kitchens, garages, and outdoor bins often lack stable mobile data; inference must run locally on the phone.
- **Constraint 2 (Domain Drift):** A single static model fails on unfamiliar lighting and packaging (`V1`: `70.87%` RealWaste vs. `37.60%` TrashNet).
- **Speaker Notes:** Frame the two competing requirements that motivate a multi-tier mobile + cloud system rather than a single-tier app.

## Slide 3 — Two-Tier System Architecture (1:10 – 1:40) | *Raeka Estrelle Hernaez*
- **Visual:** `docs/figures/system_architecture.png`
- **Tier 1 (Android):** Flutter + `tflite_flutter` (`LiteRT 1.4.0`), `MobileNetV3-Small`, local queue (`feedback_queue.json`), OTA manager.
- **Tier 2 (Cloud):** FastAPI, SQLite + `LocalFileStorage`, `EfficientNetB0` (`POST /predict` & training), `MobileNetV3-Small` candidate retraining & model registry.
- **Speaker Notes:** Walk left-to-right across the collection loop (phone -> `/feedback`) and deployment loop (`/models/latest` -> OTA update).

## Slide 4 — Dataset Engineering & Leakage Prevention (1:40 – 2:10) | *Raeka Estrelle Hernaez*
- **Visual:** `docs/figures/dataset_partitions.png`
- **RealWaste (`4,752` raw -> `3,587` usable):** Excluded `1,165` out-of-scope images (`Food Organics`, `Textile Trash`, `Vegetation`); split `2,510 / 538 / 539`.
- **TrashNet (`2,527` raw -> `2,519` usable):** Simulated incoming feedback (`1,758` incoming / `378` val / `383` test); `7` conflict images + `1` cross-dup quarantined.
- **Leakage Guard:** `assert_no_test_leakage()` verifies zero `exact_hash` or `decoded_hash` overlap against both held-out test sets.
- **Speaker Notes:** Emphasize academic transparency: TrashNet is explicitly used as simulated incoming mobile feedback, never claimed as personally collected photos.

## Slide 5 — Tier 1 Mobile App & Philippine Disposal Guide (2:10 – 3:30) | *Chelsea Nichole Tamayo*
- **Visual:** `docs/figures/app_home_screen.png` and `docs/figures/app_classification_result.png`
- Standardized `[1, 224, 224, 3]` `float32` `[0, 255]` input matching Python `include_preprocessing=True`.
- Localized Philippine tips (`waste_category.dart`): rinse sardine/tuna cans, keep cartons dry, route 3-in-1 coffee/shampoo sachets to *Residual Waste (Di-Nabubulok)*.
- Flags predictions below `60%` confidence and queues Confirm/Correct actions offline.
- **Speaker Notes:** Transition into the live Android demo in Airplane Mode right after this slide.

## Slide 6 — Live Demo Part 1: Offline Classification & Queue (3:30 – 5:30) | *Chelsea Nichole Tamayo*
- **Live Walkthrough Checklist:**
  1. Enable **Airplane Mode** -> verify offline chip.
  2. Classify sample packaging -> show category, confidence bar, latency (ms), and PH disposal tips.
  3. Tap **Confirm** and **Correct Label** -> show `PENDING` items persisted in **Cloud Sync Queue**.
- **Speaker Notes:** Narrate each tap clearly while mirroring the Samsung Android screen.

## Slide 7 — Tier 2 FastAPI Backend & Live Cloud Deployment (5:30 – 8:00) | *Paul Rhazzel Serrano*
- **Live Demo Part 2:** Reconnect phone -> sync queued feedback -> inspect live `/health`, `/dataset/stats`, `/docs`.
- **Render Deployment (`https://ecosort-backend-gakv.onrender.com`):**
  - `GET /health`: `200 OK` (`617.29 ms`) | `POST /feedback`: `201 Created` (`337.21 ms`) | `GET /dataset/stats`: `200 OK`.
- **Cloud Engineering Fixes:** Added `ml/__init__.py`, `.dockerignore` (excluded ~700 MB datasets from build context), `$PORT` healthcheck, and `POST /predict` (`EfficientNetB0`).
- **Speaker Notes:** Explain hash deduplication (`exact_hash` + `decoded_hash`), `_conflicts/` quarantine, and why TensorFlow endpoints (`/train`, `/predict`) run on a full-env PC/VM rather than the slim free-tier container.

## Slide 8 — Retraining Pipeline & Versioned Registry (8:00 – 9:15) | *Nathan James Catapang*
- Streamed all `1,758` `TrashNet incoming` images through live `POST /feedback/batch` (`96.29 s` total, `54.77 ms`/image, `741` confirmed + `1,017` corrected).
- **Target Separation:** `model_versions` isolates `mobile` (`v1`, `v2`, ...) from `cloud` (`cloud-v1`, ...).
- **Safe Versioning:** Each `/train` job allocates a fresh version; mobile outputs stay `approved=false` until `07_publish_model.py` passes parity (`<= 1e-5`) and non-regression checks.
- **Speaker Notes:** Highlight why versioned candidate registration protects published SHA-256 digests from being overwritten mid-training.

## Slide 9 — Model Evaluation: Accuracy, Footprint & Latency (9:15 – 10:30) | *Nathan James Catapang*
- **Visual:** `docs/figures/model_comparison.png`
- **RealWaste Test (539 imgs):** `V1: 70.87%` -> `V2: 80.71%` (+9.84 pts) | `EfficientNetB0: 86.09%`.
- **TrashNet Test (383 imgs):** `V1: 37.60%` -> `V2: 85.38%` (+47.78 pts) | `EfficientNetB0: 85.38%` (`V2` higher Macro-F1: `0.7933` vs. `0.7674`).
- **Efficiency:** `V2` keeps `942,582` params, `3.578 MB` `.tflite`, `3.541 ms` desktop CPU (`100%` Keras/TFLite parity, `5.25e-06` max diff); `87 ms` single observed Samsung `SM S908E` reading.
- **Speaker Notes:** Contrast `MobileNetV3-Small` (`3.58 MB`, `3.54 ms`) with `EfficientNetB0` (`27.68 MB`, `397.57 ms`) to justify keeping Tier 1 lightweight.

## Slide 10 — Live Demo Part 3: OTA Model Update & Rollback (10:30 – 11:20) | *Ram Miguel Liwanag*
- **Live Walkthrough Checklist:**
  1. Show `GET /models/latest` returning approved `v2` metadata & SHA-256.
  2. In **Model & Cloud Settings**, tap **Check Update** -> **Download & Activate**.
  3. Confirm tensor shape `[1, 224, 224, 3]` + SHA-256 verification, show **Rollback** button, and re-classify an item with the `Model: v2` badge.
- **Speaker Notes:** Emphasize zero-reinstall model upgrades on the user's phone.

## Slide 11 — Automated Verification, Challenges & Limitations (11:20 – 12:00) | *Ram Miguel Liwanag*
- **Verification:** `24` Python tests + `3` Flutter unit tests passing (`0` failures); Android APK (`182.8 MB`) verified on Samsung `SM S908E`.
- **Key Fixes:** Preprocessing parity (`include_preprocessing=True`), JDK 17 / Gradle 9.5 / `tflite_flutter 0.12.1`, POSIX manifest paths.
- **Limitations:** Public datasets (sachets underrepresented), 6-class taxonomy, single observed Android timing (`87 ms`), ephemeral free-tier Render SQLite, and pending commit of `.tflite`/plot artifacts.
- **Speaker Notes:** Summarize honestly what is verified vs. what awaits next-iteration field data.

## Slide 12 — Conclusion & Q&A (12:00 – 15:00) | *All 5 Members*
- **Key Takeaway:** End-to-end two-tier ML integration raised cross-domain mobile accuracy by **+47.78 pts** while preserving offline speed (`3.58 MB`).
- **Next Steps:** Commit remaining `.tflite`/`results/` plots, run 30-image on-device Android latency benchmark, collect local sachet photos, test `int8` quantization.
- **Q&A Ownership:** Raeka (Problem/Data) | Chelsea (Mobile) | Paul (Backend/Cloud) | Nathan (ML/Retraining) | Ram (OTA/Testing).
