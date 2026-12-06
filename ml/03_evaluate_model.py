#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix


def load_model(path: Path) -> tf.keras.Model:
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    return tf.keras.models.load_model(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an EcoSort model")
    parser.add_argument("--model", default="models/mobile/mobilenet_v1.keras")
    parser.add_argument("--labels", default="configs/labels.json")
    parser.add_argument("--realwaste-manifest", default="data/manifests/realwaste_manifest.csv")
    parser.add_argument("--trashnet-manifest", default="data/manifests/trashnet_manifest.csv")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def evaluate_dataset(model: tf.keras.Model, manifest: Path, split: str,
                     class_names: list[str], batch_size: int,
                     data_root: Path | None = None) -> dict[str, object]:
    frame = pd.read_csv(manifest)
    frame = frame.loc[frame["split"].eq(split)]
    if frame.empty:
        raise ValueError(f"No images found for {manifest} split={split}")

    root = (data_root or Path(__file__).resolve().parents[1]).resolve()
    paths = [
        str(Path(p) if Path(p).is_absolute() else root / p)
        for p in frame["path"].astype(str)
    ]
    labels = frame["class_index"].astype("int32").to_numpy()

    def load(path: tf.Tensor) -> tf.Tensor:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.ensure_shape(image, (None, None, 3))
        image = tf.image.resize(image, (224, 224))
        return tf.cast(image, tf.float32)

    dataset = (
        tf.data.Dataset.from_tensor_slices(paths)
        .map(load, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    probabilities = model.predict(dataset, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    label_ids = list(range(len(class_names)))
    report = classification_report(
        labels, predictions, labels=label_ids, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=label_ids)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in class_names
        },
        "confusion_matrix": matrix.tolist(),
        "sample_count": int(len(frame)),
    }


def save_confusion(matrix: np.ndarray, class_names: list[str], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format="d",
    )
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    try:
        from utils.config import load_labels
    except ModuleNotFoundError:
        from ml.utils.config import load_labels

    class_names, _ = load_labels(args.labels)
    model = load_model(Path(args.model))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluations = (
        ("v1_realwaste", Path(args.realwaste_manifest), "test", "metrics_v1_realwaste.json", "confusion_matrix_v1_realwaste.png"),
        ("v1_trashnet", Path(args.trashnet_manifest), "test", "metrics_v1_trashnet.json", "confusion_matrix_v1_trashnet.png"),
    )
    data_root = Path(args.data_root) if args.data_root else None
    for name, manifest, split, metrics_name, matrix_name in evaluations:
        if not manifest.exists():
            raise FileNotFoundError(f"Required test manifest not found for {name}: {manifest}")
        metrics = evaluate_dataset(model, manifest, split, class_names, args.batch_size, data_root)
        (output_dir / metrics_name).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        save_confusion(np.asarray(metrics["confusion_matrix"]), class_names, output_dir / matrix_name)
        print(f"Saved {name} metrics: {output_dir / metrics_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
