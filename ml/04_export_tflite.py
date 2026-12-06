#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export and verify EcoSort TensorFlow Lite model")
    parser.add_argument("--keras-model", default="models/mobile/mobilenet_v1.keras")
    parser.add_argument("--output", default="models/mobile/mobilenet_v1.tflite")
    parser.add_argument("--labels", default="configs/labels.json")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--optimize", action="store_true", help="Enable default TFLite optimizations")
    return parser.parse_args()


def verify_tflite(model_path: Path, keras_model: tf.keras.Model, tolerance: float) -> dict[str, object]:
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = tuple(input_details[0]["shape"])
    if input_shape != (1, 224, 224, 3):
        raise RuntimeError(f"Unexpected TFLite input shape: {input_shape}")
    if tuple(output_details[0]["shape"]) != (1, 6):
        raise RuntimeError(f"Unexpected TFLite output shape: {tuple(output_details[0]['shape'])}")

    rng = np.random.default_rng(42)
    sample = rng.integers(0, 256, size=(1, 224, 224, 3), dtype=np.uint8)
    prepared = sample.astype(np.float32)
    keras_predictions = keras_model.predict(prepared, verbose=0)

    interpreter.set_tensor(input_details[0]["index"], np.asarray(prepared, dtype=np.float32))
    interpreter.invoke()
    tflite_predictions = interpreter.get_tensor(output_details[0]["index"])
    max_difference = float(np.max(np.abs(keras_predictions - tflite_predictions)))
    if max_difference > tolerance:
        raise RuntimeError(
            f"TensorFlow Lite/Keras prediction mismatch: max difference {max_difference}"
        )
    return {
        "input_shape": [int(x) for x in input_shape],
        "output_shape": [int(x) for x in output_details[0]["shape"]],
        "input_dtype": str(input_details[0]["dtype"]),
        "output_dtype": str(output_details[0]["dtype"]),
        "max_prediction_difference": max_difference,
    }


def main() -> int:
    args = parse_args()
    keras_path = Path(args.keras_model)
    if not keras_path.exists():
        raise FileNotFoundError(f"Keras model not found: {keras_path}")

    with Path(args.labels).open("r", encoding="utf-8") as handle:
        labels = json.load(handle)
    if len(labels["class_names"]) != 6:
        raise ValueError("TensorFlow Lite export requires exactly six classes")

    keras_model = tf.keras.models.load_model(keras_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    if args.optimize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(tflite_model)
    report = verify_tflite(output, keras_model, args.tolerance)
    report["model_bytes"] = output.stat().st_size
    report["labels"] = labels["class_names"]

    report_path = output.with_suffix(".compatibility.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved TensorFlow Lite model: {output}")
    print(f"Saved compatibility report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
