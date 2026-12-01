# Dataset Setup

## RealWaste

RealWaste is distributed by the UCI Machine Learning Repository. Download the official archive and extract it without renaming or modifying source files.

Suggested layout:

```text
data/raw/RealWaste/
  Cardboard/
  Glass/
  Metal/
  Paper/
  Plastic/
  Trash/
```

The preparation script can discover category folders at one or more directory levels below the dataset root.

## TrashNet

Use the official TrashNet repository or dataset archive. Extract it under `data/raw/TrashNet/`. The script recognizes both common TrashNet folder names and category aliases.

These images are simulated incoming data after mobile deployment. The project must not imply manual collection or ownership of TrashNet images.

## Splits

- RealWaste: 70% training, 15% validation, 15% test
- TrashNet: 70% simulated incoming, 15% validation, 15% test

Exact duplicates and weakly detected near-duplicates are kept within one split to reduce data leakage. Held-out test partitions are not read by baseline training.
