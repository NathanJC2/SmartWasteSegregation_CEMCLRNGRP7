# EcoSort baseline training in Google Colab

Mount Google Drive or upload the repository and datasets, then run:

```python
!git clone https://github.com/NathanJC2/SmartWasteSegregation_CEMCLRNGRP7.git
%cd SmartWasteSegregation_CEMCLRNGRP7
!pip install -r requirements.txt

!python ml/01_prepare_dataset.py \
  --realwaste-dir data/raw/RealWaste \
  --trashnet-dir data/raw/TrashNet \
  --seed 42

!python ml/02_train_baseline.py
!python ml/03_evaluate_model.py
!python ml/04_export_tflite.py
```

Upload the RealWaste and TrashNet datasets with the layouts documented in `docs/DATASET_SETUP.md`. Colab must not install the mobile or cloud application phases that are outside the current scope.
