#!/usr/bin/env python3
"""Phase 6: Stream TrashNet 'incoming' partition through FastAPI POST /feedback/batch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate mobile-to-cloud ingestion using TrashNet incoming split"
    )
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000")
    parser.add_argument("--trashnet-manifest", default="data/manifests/trashnet_manifest.csv")
    parser.add_argument("--tflite-model", default="models/mobile/mobilenet_v1.tflite")
    parser.add_argument("--labels", default="configs/labels.json")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default="results/ingestion_simulation_report.json")
    return parser.parse_args()


def _predict_tflite(
    interpreter: tf.lite.Interpreter,
    input_index: int,
    output_index: int,
    image_path: Path,
    class_names: list[str],
) -> tuple[str, float]:
    with Image.open(image_path) as img:
        resized = img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32)[np.newaxis, ...]
    interpreter.set_tensor(input_index, arr)
    interpreter.invoke()
    probs = interpreter.get_tensor(output_index)[0]
    best_idx = int(np.argmax(probs))
    return class_names[best_idx], float(probs[best_idx])


def main() -> int:
    args = parse_args()
    root = Path(args.data_root).resolve() if args.data_root else REPO_ROOT
    manifest_path = Path(args.trashnet_manifest)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(f"TrashNet manifest not found: {manifest_path}")

    labels_path = Path(args.labels)
    if not labels_path.is_absolute():
        labels_path = root / labels_path
    labels_data = json.loads(labels_path.read_text(encoding="utf-8"))
    class_names: list[str] = labels_data["class_names"]

    model_path = Path(args.tflite_model)
    if not model_path.is_absolute():
        model_path = root / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"TFLite model not found: {model_path}")

    frame = pd.read_csv(manifest_path)
    incoming = frame.loc[frame["split"].eq("incoming")].copy()
    if incoming.empty:
        raise ValueError("No split='incoming' rows found in TrashNet manifest")
    if args.limit is not None:
        incoming = incoming.head(args.limit).copy()

    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_idx = int(interpreter.get_input_details()[0]["index"])
    output_idx = int(interpreter.get_output_details()[0]["index"])

    base_url = args.backend_url.rstrip("/")
    total_rows = len(incoming)
    batch_size = max(1, int(args.batch_size))

    accepted_total = 0
    duplicates_total = 0
    rejected_total = 0
    confirmed_total = 0
    corrected_total = 0
    batch_latencies_ms: list[float] = []

    start_all = time.perf_counter()
    with httpx.Client(timeout=120.0) as client:
        health = client.get(f"{base_url}/health")
        health.raise_for_status()

        for offset in range(0, total_rows, batch_size):
            chunk = incoming.iloc[offset : offset + batch_size]
            files_payload: list[tuple[str, tuple[str, bytes, str]]] = []
            meta_payload: list[dict[str, Any]] = []

            for _, row in chunk.iterrows():
                rel = Path(str(row["path"]))
                abs_path = rel if rel.is_absolute() else (root / rel)
                ground_truth = str(row["category"])
                pred_label, conf = _predict_tflite(
                    interpreter, input_idx, output_idx, abs_path, class_names
                )
                is_confirmed = pred_label == ground_truth
                if is_confirmed:
                    confirmed_total += 1
                else:
                    corrected_total += 1

                ext = abs_path.suffix.lower()
                mime = "image/png" if ext == ".png" else "image/jpeg"
                files_payload.append(
                    ("images", (abs_path.name, abs_path.read_bytes(), mime))
                )
                meta_payload.append(
                    {
                        "predicted_label": pred_label,
                        "confidence": round(conf, 6),
                        "confirmed": is_confirmed,
                        "corrected_label": None if is_confirmed else ground_truth,
                        "model_version": "v1",
                        "source": "trashnet_sim",
                        "client_submission_id": f"tn-{row['exact_hash'][:16]}",
                    }
                )

            t0 = time.perf_counter()
            resp = client.post(
                f"{base_url}/feedback/batch",
                files=files_payload,
                data={"metadata_json": json.dumps(meta_payload)},
            )
            resp.raise_for_status()
            batch_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            body = resp.json()
            accepted_total += int(body["accepted"])
            duplicates_total += int(body["duplicates"])
            rejected_total += int(body["rejected"])

        stats_resp = client.get(f"{base_url}/dataset/stats")
        stats_resp.raise_for_status()
        backend_stats = stats_resp.json()

    total_duration_sec = time.perf_counter() - start_all
    report = {
        "backend_url": base_url,
        "source_split": "TrashNet/incoming",
        "total_attempted": total_rows,
        "accepted": accepted_total,
        "duplicates": duplicates_total,
        "rejected": rejected_total,
        "ingestion_success_rate": float((accepted_total + duplicates_total) / total_rows),
        "v1_confirmed_predictions": confirmed_total,
        "v1_corrected_predictions": corrected_total,
        "total_duration_sec": round(total_duration_sec, 3),
        "mean_batch_latency_ms": round(float(np.mean(batch_latencies_ms)), 2),
        "mean_per_image_latency_ms": round((total_duration_sec * 1000.0) / total_rows, 2),
        "backend_dataset_stats": backend_stats,
    }

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
