# EcoSort Cloud & Baseline Training in Google Colab

Mount Google Drive or clone the repository and upload datasets (`RealWaste` and `TrashNet`), then run:

```python
!git clone https://github.com/NathanJC2/SmartWasteSegregation_CEMCLRNGRP7.git
%cd SmartWasteSegregation_CEMCLRNGRP7
!pip install -r requirements.txt

# Phase 2: Prepare portable manifests (relative POSIX paths)
!python ml/01_prepare_dataset.py \
  --realwaste-dir realwaste/realwaste-main/RealWaste \
  --trashnet-dir dataset-resized/dataset-resized \
  --seed 42

# Phase 3: Baseline MobileNetV3-Small (V1)
!python ml/02_train_baseline.py --config configs/training.yaml --labels configs/labels.json --data-root .
!python ml/03_evaluate_model.py --model models/mobile/mobilenet_v1.keras --labels configs/labels.json --data-root .
!python ml/04_export_tflite.py --keras-model models/mobile/mobilenet_v1.keras --output models/mobile/mobilenet_v1.tflite --labels configs/labels.json

# Phase 6: Stream TrashNet incoming split through FastAPI (or run locally and upload ecosort.db + data/incoming/)
# Phase 7: Cloud EfficientNetB0 training
!python ml/05_train_cloud_model.py --epochs 8 --fine-tune-epochs 3 --data-root .

# Phase 8: Updated MobileNetV3-Small (V2) retraining & TFLite export
!python ml/06_retrain_mobile_model.py --epochs 10 --fine-tune-epochs 5 --data-root .

# Phase 10: System comparison & latency benchmarking
!python ml/08_evaluate_system.py
```

Upload the RealWaste and TrashNet datasets with the layouts documented in `docs/DATASET_SETUP.md`. Because `ml/01_prepare_dataset.py` writes repository-relative POSIX paths, manifests generated on Windows work directly on Google Colab Linux with `--data-root .`.
