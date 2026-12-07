#!/usr/bin/env python3
"""Phase 8: Retrain MobileNetV3-Small (Model V2) on RealWaste + verified incoming data."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

try:
    from utils.config import load_labels, load_yaml
    from utils.tf_data import (
        REPO_ROOT,
        assert_no_test_leakage,
        configure_device,
        evaluate_keras_model,
        load_ingested_feedback,
        make_tf_dataset,
        resolve_manifest_paths,
        save_confusion_matrix,
        save_training_curves,
        set_seed,
    )
except ModuleNotFoundError:
    from ml.utils.config import load_labels, load_yaml
    from ml.utils.tf_data import (
        REPO_ROOT,
        assert_no_test_leakage,
        configure_device,
        evaluate_keras_model,
        load_ingested_feedback,
        make_tf_dataset,
        resolve_manifest_paths,
        save_confusion_matrix,
        save_training_curves,
        set_seed,
    )


def build_mobile_model(num_classes: int, learning_rate: float) -> tuple[tf.keras.Model, tf.keras.Model]:
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    backbone.trainable = False
    inputs = layers.Input(shape=(224, 224, 3))
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name="ecosort_mobilenet_v3_small_v2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone


def unfreeze_top_layers(backbone: tf.keras.Model, num_layers_to_unfreeze: int) -> None:
    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - num_layers_to_unfreeze)
    for idx, layer in enumerate(backbone.layers):
        if idx < cutoff or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain EcoSort MobileNetV3-Small Model V2")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--labels", default="configs/labels.json")
    parser.add_argument("--realwaste-manifest", default="data/manifests/realwaste_manifest.csv")
    parser.add_argument("--trashnet-manifest", default="data/manifests/trashnet_manifest.csv")
    parser.add_argument("--db-path", default="ecosort.db")
    parser.add_argument("--storage-dir", default="data/incoming")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--version", default="v2")
    parser.add_argument("--output", default=None)
    parser.add_argument("--tflite-output", default=None)
    parser.add_argument("--results-dir", default="results")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.data_root).resolve() if args.data_root else REPO_ROOT
    config = load_yaml(root / args.config if not Path(args.config).is_absolute() else args.config)
    labels_path = root / args.labels if not Path(args.labels).is_absolute() else Path(args.labels)
    class_names, class_to_index = load_labels(labels_path)

    seed = int(config["seed"])
    set_seed(seed)
    device_used = configure_device(bool(config["device"]["prefer_gpu"]))
    image_size = tuple(config["image_size"])
    batch_size = int(args.batch_size or config["batch_size"])

    rw_manifest = Path(args.realwaste_manifest)
    if not rw_manifest.is_absolute():
        rw_manifest = root / rw_manifest
    tn_manifest = Path(args.trashnet_manifest)
    if not tn_manifest.is_absolute():
        tn_manifest = root / tn_manifest

    rw_df = pd.read_csv(rw_manifest)
    tn_df = pd.read_csv(tn_manifest)

    rw_train = rw_df.loc[rw_df["split"].eq("train")].copy()
    rw_val = rw_df.loc[rw_df["split"].eq("validation")].copy()
    tn_val = tn_df.loc[tn_df["split"].eq("validation")].copy()

    db_path = Path(args.db_path) if Path(args.db_path).is_absolute() else (root / args.db_path)
    storage_dir = (
        Path(args.storage_dir) if Path(args.storage_dir).is_absolute() else (root / args.storage_dir)
    )
    incoming_train = load_ingested_feedback(db_path, storage_dir, class_to_index)

    combined_train = pd.concat([rw_train, incoming_train], ignore_index=True)
    combined_val = pd.concat([rw_val, tn_val], ignore_index=True)

    train_val_hashes: set[str] = set()
    for df in (combined_train, combined_val):
        for col in ("exact_hash", "decoded_hash"):
            if col in df.columns:
                train_val_hashes.update(str(v) for v in df[col].dropna() if str(v))
    assert_no_test_leakage(train_val_hashes, rw_manifest, tn_manifest)

    train_paths = resolve_manifest_paths(combined_train, root)
    train_labels = combined_train["class_index"].astype("int32").to_numpy()
    val_paths = resolve_manifest_paths(combined_val, root)
    val_labels = combined_val["class_index"].astype("int32").to_numpy()

    train_ds = make_tf_dataset(
        train_paths, train_labels, batch_size=batch_size, image_size=image_size, training=True, seed=seed
    )
    val_ds = make_tf_dataset(
        val_paths, val_labels, batch_size=batch_size, image_size=image_size, training=False, seed=seed
    )

    version = str(args.version)
    raw_output = args.output or f"models/mobile/mobilenet_{version}.keras"
    raw_tflite = args.tflite_output or f"models/mobile/mobilenet_{version}.tflite"

    output_path = Path(raw_output) if Path(raw_output).is_absolute() else (root / raw_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tflite_output = (
        Path(raw_tflite)
        if Path(raw_tflite).is_absolute()
        else (root / raw_tflite)
    )
    results_dir = Path(args.results_dir) if Path(args.results_dir).is_absolute() else (root / args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    model, backbone = build_mobile_model(len(class_names), learning_rate=1e-3)
    checkpoint = callbacks.ModelCheckpoint(
        str(output_path), monitor="val_accuracy", mode="max", save_best_only=True, verbose=1
    )
    early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=int(config["early_stopping_patience"]),
        restore_best_weights=True,
    )

    t0 = time.perf_counter()
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(args.epochs),
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )
    history_rows = pd.DataFrame(h1.history)
    history_rows["stage"] = "frozen_head"

    if int(args.fine_tune_epochs) > 0:
        unfreeze_top_layers(backbone, num_layers_to_unfreeze=40)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(args.fine_tune_epochs),
            callbacks=[checkpoint, early_stop],
            verbose=1,
        )
        h2_df = pd.DataFrame(h2.history)
        h2_df["stage"] = "fine_tune"
        history_rows = pd.concat([history_rows, h2_df], ignore_index=True)

    training_duration_sec = time.perf_counter() - t0

    history_csv = results_dir / f"training_history_{version}.csv"
    history_rows.to_csv(history_csv, index=False)
    save_training_curves(
        history_csv,
        results_dir / f"training_curves_{version}.png",
        f"MobileNetV3-Small {version.upper()}",
    )

    best_model = tf.keras.models.load_model(output_path)
    rw_metrics = evaluate_keras_model(
        best_model, rw_manifest, "test", class_names, batch_size=batch_size, data_root=root
    )
    tn_metrics = evaluate_keras_model(
        best_model, tn_manifest, "test", class_names, batch_size=batch_size, data_root=root
    )

    (results_dir / f"metrics_{version}_realwaste.json").write_text(
        json.dumps(rw_metrics, indent=2), encoding="utf-8"
    )
    (results_dir / f"metrics_{version}_trashnet.json").write_text(
        json.dumps(tn_metrics, indent=2), encoding="utf-8"
    )
    save_confusion_matrix(
        np.asarray(rw_metrics["confusion_matrix"]),
        class_names,
        results_dir / f"confusion_matrix_{version}_realwaste.png",
    )
    save_confusion_matrix(
        np.asarray(tn_metrics["confusion_matrix"]),
        class_names,
        results_dir / f"confusion_matrix_{version}_trashnet.png",
    )

    export_script = REPO_ROOT / "ml" / "04_export_tflite.py"
    subprocess.run(
        [
            sys.executable,
            str(export_script),
            "--keras-model",
            str(output_path),
            "--output",
            str(tflite_output),
            "--labels",
            str(labels_path),
        ],
        check=True,
    )

    summary: dict[str, Any] = {
        "version": version,
        "architecture": f"MobileNetV3-Small ({version.upper()})",
        "device": device_used,
        "train_samples_realwaste": int(len(rw_train)),
        "train_samples_incoming": int(len(incoming_train)),
        "train_samples_total": int(len(combined_train)),
        "validation_samples_total": int(len(combined_val)),
        "training_duration_sec": round(training_duration_sec, 2),
        "parameter_count": int(best_model.count_params()),
        "keras_model_bytes": int(output_path.stat().st_size),
        "tflite_model_bytes": int(tflite_output.stat().st_size),
        "realwaste_test_accuracy": rw_metrics["accuracy"],
        "trashnet_test_accuracy": tn_metrics["accuracy"],
    }
    (results_dir / f"{version}_model_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
