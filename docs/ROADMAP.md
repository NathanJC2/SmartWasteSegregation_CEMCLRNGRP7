# Development roadmap and checklist

## Completed

- [x] Phase 1: Project structure, shared six-class mapping, and training configuration
- [x] Phase 2: RealWaste + TrashNet auditing, deduplication, leakage-safe split planning, and portable manifests
- [x] Phase 3: MobileNetV3-Small baseline Model V1 training, evaluation, and verified TFLite export (`mobilenet_v1.tflite`)
- [x] Phase 4: Flutter Android mobile application (`mobile/`), verified on physical Android device (`SM S908E`) with offline TFLite inference, offline queue, and OTA update/rollback
- [x] Phase 5: FastAPI cloud backend (`backend/`) with SQLite persistence, image/label validation, duplicate/conflict handling, model registry, and admin auth
- [x] Phase 6: TrashNet `incoming` (`1,758` images) streamed end-to-end through `POST /feedback/batch` (`scripts/simulate_incoming_ingestion.py`)
- [x] Phase 7: Complex cloud `EfficientNetB0` training & evaluation (`ml/05_train_cloud_model.py`)
- [x] Phase 8: Updated `MobileNetV3-Small V2` retraining, evaluation, and TFLite parity verification (`ml/06_retrain_mobile_model.py`)
- [x] Phase 9: Model approval gate, `v2` registry publication (`ml/07_publish_model.py`), and free-tier cloud deployment configs (`Dockerfile`, `render.yaml`, `docs/CLOUD_DEPLOYMENT.md`)
- [x] Phase 10: System evaluation & benchmarking (`ml/08_evaluate_system.py`) and 18 pytest + 3 Flutter automated tests
- [x] Phase 11: Architecture diagram (`docs/ARCHITECTURE.md`), 15-minute demo script (`docs/DEMO_PLAN.md`), and ACM technical report draft (`docs/ACM_TECHNICAL_REPORT.md`)

## Remaining (Pre-Submission Group Actions)

- [x] Deploy `Dockerfile` / `render.yaml` to Render (`https://ecosort-backend-gakv.onrender.com`) and record live `/health` & `/feedback` verification in `docs/CLOUD_DEPLOYMENT.md`
- [ ] Commit trained mobile `.tflite` artifacts (`models/mobile/mobilenet_v1.tflite`, `mobilenet_v2.tflite`) and `results/` metrics/plots so Render auto-redeploys with `v2` (`200 OK` on `/models/latest`), then re-run `scripts/verify_cloud_deployment.py --verify-download` and verify Android OTA `v2` over mobile data/Wi-Fi
- [ ] Ensure every team member commits at least once (Hernaez, Liwanag, Tamayo) with `Co-authored-by:` trailers where shared, and confirm the GitHub repository is set to **Public**
- [ ] Capture actual smartphone packaging photos & record on-device Android V1/V2 inference latency during final dry run
- [ ] Export `docs/ACM_TECHNICAL_REPORT.md` into final 5–7 page ACM PDF template and rehearse the 15-minute live demonstration
