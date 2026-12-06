# Development roadmap and checklist

## Completed

- [x] Project structure
- [x] Shared six-class mapping
- [x] Training configuration
- [x] Dataset preparation and manifest generation
- [x] Exact and approximate duplicate detection
- [x] Leakage-aware split planning
- [x] Unit tests for mapping, splitting, and backend API
- [x] MobileNetV3-Small training entry point
- [x] Reproducible baseline Model V1 training and independent evaluation
- [x] TensorFlow Lite export and consistency validation (`mobilenet_v1.tflite`)
- [x] FastAPI backend (feedback ingestion, SQLite persistence, model registry, admin-protected training trigger)
- [x] Flutter Android mobile application codebase (`mobile/`, offline TFLite inference, offline feedback queue, OTA model update & rollback)

## Remaining

- [ ] Verify Flutter build/tests on a machine with Flutter SDK + Android SDK installed (`flutter pub get`, `flutter test`, `flutter build apk`)
- [ ] Simulate TrashNet incoming data ingestion and collect live smartphone test photos (Phase 6)
- [ ] EfficientNetB0 cloud model (Phase 7)
- [ ] MobileNetV3-Small Model V2 retraining and publication (Phase 8)
- [ ] Cloud deployment and end-to-end system performance metrics (Phases 9–10)
- [ ] ACM technical report and 15-minute live demonstration (Phase 11)
