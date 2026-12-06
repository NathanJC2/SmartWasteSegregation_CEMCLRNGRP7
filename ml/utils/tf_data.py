from __future__ import annotations

import random
import sqlite3
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from tensorflow.keras import layers

REPO_ROOT = Path(__file__).resolve().parents[2]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_device(prefer_gpu: bool) -> str:
    gpus = tf.config.list_physical_devices("GPU")
    if prefer_gpu and gpus:
        msg = f"GPU ({len(gpus)} device(s))"
        print(f"Using {msg}")
        return msg
    msg = "CPU" if not gpus else "CPU (prefer_gpu=false)"
    print(f"Using {msg}")
    return msg


def resolve_manifest_paths(frame: pd.DataFrame, data_root: Path | None = None) -> list[str]:
    root = (data_root or REPO_ROOT).resolve()
    resolved: list[str] = []
    for raw_path in frame["path"].astype(str):
        candidate = Path(raw_path)
        resolved.append(str(candidate if candidate.is_absolute() else (root / candidate)))
    return resolved


def load_ingested_feedback(
    db_path: Path,
    storage_dir: Path,
    class_to_index: dict[str, int],
) -> pd.DataFrame:
    """Load verified incoming feedback samples from the Tier 2 SQLite database."""
    db_resolved = db_path.resolve()
    if not db_resolved.exists():
        raise FileNotFoundError(
            f"Feedback database not found: {db_resolved}. Run Phase 6 ingestion first."
        )
    storage_resolved = storage_dir.resolve()

    conn = sqlite3.connect(str(db_resolved), timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT image_path, verified_label, exact_hash, decoded_hash
            FROM feedback
            WHERE status = 'verified'
            ORDER BY id ASC
            """
        ).fetchall()
    finally:
        conn.close()

    records: list[dict[str, Any]] = []
    for row in rows:
        label = str(row["verified_label"])
        if label not in class_to_index:
            continue
        abs_img = (storage_resolved / str(row["image_path"])).resolve()
        if not abs_img.exists():
            raise FileNotFoundError(f"Ingested image missing on disk: {abs_img}")
        try:
            portable = abs_img.relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            portable = abs_img.as_posix()
        records.append(
            {
                "path": portable,
                "category": label,
                "class_index": int(class_to_index[label]),
                "exact_hash": str(row["exact_hash"]),
                "decoded_hash": str(row["decoded_hash"]),
                "dataset": "Incoming",
            }
        )

    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError(f"No verified incoming feedback records found in {db_resolved}")
    return frame


def assert_no_test_leakage(
    train_val_hashes: set[str],
    realwaste_manifest: Path,
    trashnet_manifest: Path,
) -> None:
    """Fail if any training/validation image hash matches any held-out test image."""
    for manifest_path in (realwaste_manifest, trashnet_manifest):
        if not manifest_path.exists():
            raise FileNotFoundError(f"Required manifest missing: {manifest_path}")
        frame = pd.read_csv(manifest_path)
        test_rows = frame.loc[frame["split"].eq("test")]
        for col in ("exact_hash", "decoded_hash"):
            if col not in test_rows.columns:
                continue
            test_hashes = {str(v) for v in test_rows[col].dropna() if str(v)}
            overlap = train_val_hashes.intersection(test_hashes)
            if overlap:
                raise RuntimeError(
                    f"Data leakage detected against {manifest_path.name} ({col}): "
                    f"{len(overlap)} overlapping hash(es)"
                )


def make_tf_dataset(
    paths: list[str],
    labels: np.ndarray,
    *,
    batch_size: int,
    image_size: tuple[int, int] = (224, 224),
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Create a batched tf.data.Dataset yielding RGB Float32 images in [0, 255]."""
    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="training_augmentation",
    )

    path_arr = np.asarray(paths, dtype=str)
    label_arr = np.asarray(labels, dtype=np.int32)

    def load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.ensure_shape(image, (None, None, 3))
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.float32)
        if training:
            image = augmentation(image)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((path_arr, label_arr))
    if training:
        ds = ds.shuffle(min(len(path_arr), 10000), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def evaluate_keras_model(
    model: tf.keras.Model,
    manifest: Path,
    split: str,
    class_names: list[str],
    batch_size: int = 32,
    data_root: Path | None = None,
) -> dict[str, Any]:
    frame = pd.read_csv(manifest)
    frame = frame.loc[frame["split"].eq(split)].copy()
    if frame.empty:
        raise ValueError(f"No images found for {manifest} split={split}")

    paths = resolve_manifest_paths(frame, data_root)
    labels = frame["class_index"].astype("int32").to_numpy()

    def load_image(path: tf.Tensor) -> tf.Tensor:
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.ensure_shape(image, (None, None, 3))
        image = tf.image.resize(image, (224, 224))
        return tf.cast(image, tf.float32)

    ds = (
        tf.data.Dataset.from_tensor_slices(paths)
        .map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    probabilities = model.predict(ds, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    label_ids = list(range(len(class_names)))
    report = classification_report(
        labels,
        predictions,
        labels=label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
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


def save_confusion_matrix(matrix: np.ndarray, class_names: list[str], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, values_format="d"
    )
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def save_training_curves(history_csv: Path, output_png: Path, title: str) -> None:
    df = pd.read_csv(history_csv)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(df) + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, df["accuracy"], label="Train Accuracy")
    axes[0].plot(epochs, df["val_accuracy"], label="Validation Accuracy")
    axes[0].set_title(f"{title} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, df["loss"], label="Train Loss")
    axes[1].plot(epochs, df["val_loss"], label="Validation Loss")
    axes[1].set_title(f"{title} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
