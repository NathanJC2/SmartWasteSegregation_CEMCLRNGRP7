#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def configure_device(prefer_gpu: bool) -> None:
    gpus = tf.config.list_physical_devices("GPU")
    if prefer_gpu and gpus:
        print(f"Using GPU: {len(gpus)} device(s)")
        return
    print("Using CPU" if not gpus else "GPU available but prefer_gpu=false")


def load_split(manifest: Path, split: str) -> pd.DataFrame:
    frame = pd.read_csv(manifest)
    return frame.loc[frame["split"].eq(split)].copy()


def make_dataset(frame: pd.DataFrame, batch_size: int, image_size: tuple[int, int],
                 training: bool, seed: int, data_root: Path | None = None) -> tf.data.Dataset:
    augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.1),
    ], name="training_augmentation")

    root = (data_root or Path(__file__).resolve().parents[1]).resolve()
    paths = [
        str(Path(p) if Path(p).is_absolute() else root / p)
        for p in frame["path"].astype(str)
    ]
    labels = frame["class_index"].astype("int32").to_numpy()

    def load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(image, channels=3, expand_animations=False)
        image = tf.ensure_shape(image, (None, None, 3))
        image = tf.image.resize(image, image_size)
        image = tf.cast(image, tf.float32)
        if training:
            image = augmentation(image)
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(min(len(frame), 10000), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(num_classes: int, learning_rate: float) -> tf.keras.Model:
    backbone = tf.keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
    )
    backbone.trainable = False
    inputs = layers.Input(shape=(224, 224, 3))
    features = backbone(inputs, training=False)
    features = layers.GlobalAveragePooling2D()(features)
    features = layers.Dropout(0.2)(features)
    outputs = layers.Dense(num_classes, activation="softmax")(features)
    model = models.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EcoSort baseline MobileNetV3-Small")
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--labels", default="configs/labels.json")
    parser.add_argument("--manifest", default="data/manifests/realwaste_manifest.csv")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--output", default="models/mobile/mobilenet_v1.keras")
    parser.add_argument("--history-output", default="results/training_history_v1.csv")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        from utils.config import load_labels, load_yaml
    except ModuleNotFoundError:
        from ml.utils.config import load_labels, load_yaml

    config = load_yaml(args.config)
    names, mapping = load_labels(args.labels)
    if len(names) != config["num_classes"]:
        raise ValueError("Configured class count does not match labels")

    seed = int(config["seed"])
    set_seed(seed)
    configure_device(bool(config["device"]["prefer_gpu"]))

    manifest = Path(args.manifest)
    if not manifest.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest}. Run ml/01_prepare_dataset.py first."
        )

    train_frame = load_split(manifest, "train")
    val_frame = load_split(manifest, "validation")
    if train_frame.empty or val_frame.empty:
        raise ValueError("Training and validation splits must both contain images")

    image_size = tuple(config["image_size"])
    batch_size = int(config["batch_size"])
    data_root = Path(args.data_root) if args.data_root else None
    train_ds = make_dataset(train_frame, batch_size, image_size, True, seed, data_root)
    val_ds = make_dataset(val_frame, batch_size, image_size, False, seed, data_root)

    model = build_model(config["num_classes"], float(config["learning_rate"]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    history_output = Path(args.history_output)
    history_output.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = callbacks.ModelCheckpoint(
        str(output), monitor="val_accuracy", mode="max",
        save_best_only=True, verbose=1,
    )
    early_stop = callbacks.EarlyStopping(
        monitor="val_accuracy", patience=int(config["early_stopping_patience"]),
        restore_best_weights=True,
    )
    epochs = int(args.epochs) if args.epochs is not None else int(config["epochs"])
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint, early_stop],
        verbose=1,
    )
    pd.DataFrame(history.history).to_csv(history_output, index=False)
    model.save(output)

    print(f"Saved Model V1: {output}")
    print(f"Saved training history: {history_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
