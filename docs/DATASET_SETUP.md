# Dataset Setup

## RealWaste

RealWaste is distributed by the UCI Machine Learning Repository and is committed in this repository under `realwaste/realwaste-main/RealWaste/` (do not rename or modify source files):

```text
realwaste/realwaste-main/RealWaste/
  Cardboard/
  Glass/
  Metal/
  Paper/
  Plastic/
  ...
```

The preparation script can discover category folders at one or more directory levels below the dataset root.

## TrashNet

TrashNet is committed in this repository under `dataset-resized/dataset-resized/`. The script recognizes both common TrashNet folder names and category aliases.

These images are simulated incoming data after mobile deployment. The project must not imply manual collection or ownership of TrashNet images.

## Splits

- RealWaste: 70% training, 15% validation, 15% test
- TrashNet: 70% simulated incoming, 15% validation, 15% test

Exact duplicates and weakly detected near-duplicates are kept within one split to reduce data leakage. Held-out test partitions are not read by baseline training.
