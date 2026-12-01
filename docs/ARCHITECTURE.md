# EcoSort Architecture

## Tier 1: Mobile

The future Flutter application will use a TensorFlow Lite MobileNetV3-Small model for local inference. It will preprocess images using MobileNetV3 preprocessing, return class/index predictions, apply rule-based segregation guidance, support correction and upload feedback, and queue uploads offline. Model activation will preserve the previous working model until validation succeeds.

## Tier 2: Cloud

The future FastAPI service will validate and deduplicate feedback images, store verified labels and files in configurable local storage/SQLite implementations, and manage model versions and downloads. EfficientNetB0 retraining and MobileNetV3 retraining will follow the initial pipeline.

## Phase 1–3 workflow

```text
Raw RealWaste + optional TrashNet
  -> validate/unhash/deduplicate
  -> normalize category names
  -> leakage-safe stratified splits
  -> manifests and statistics
  -> RealWaste-only Model V1 training
  -> independent evaluation
  -> TensorFlow Lite conversion and consistency validation
```

TrashNet incoming/validation/test partitions are isolated from the initial RealWaste training. The TrashNet test set is used only for independent evaluation of Model V1.

## Public interfaces

Shared class mapping:

```text
Cardboard=0, Glass=1, Metal=2, Paper=3, Plastic=4, Trash=5
```

Future backend training and publication endpoints must require authorization. Database and storage components will use interfaces to permit SQLite/local-filesystem first and cloud providers later.
