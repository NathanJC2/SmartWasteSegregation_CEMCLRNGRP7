#!/usr/bin/env python3
"""Phase 10: Aggregate metrics, benchmark desktop CPU latencies, and generate comparison reports."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

try:
    from utils.tf_data import REPO_ROOT, save_training_curves
except ModuleNotFoundError:
    from ml.utils.tf_data import REPO_ROOT, save_training_curves


def _load_sample_images(manifest_path: Path, count: int = 30) -> np.ndarray:
    df = pd.read_csv(manifest_path)
    test_df = df.loc[df["split"].eq("test")].head(count)
    arrays: list[np.ndarray] = []
    for raw_path in test_df["path"].astype(str):
        p = Path(raw_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        with Image.open(p) as img:
            arr = np.asarray(
                img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
        arrays.append(arr)
    return np.stack(arrays, axis=0)


def _benchmark_tflite_vs_keras(
    keras_path: Path,
    tflite_path: Path,
    samples: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    keras_model = tf.keras.models.load_model(keras_path)
    keras_load_ms = (time.perf_counter() - t0) * 1000.0
    keras_params = int(keras_model.count_params())

    t0 = time.perf_counter()
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    tflite_load_ms = (time.perf_counter() - t0) * 1000.0

    in_idx = int(interpreter.get_input_details()[0]["index"])
    out_idx = int(interpreter.get_output_details()[0]["index"])

    keras_probs = keras_model.predict(samples, batch_size=len(samples), verbose=0)

    # Warm-up invoke
    interpreter.set_tensor(in_idx, samples[0:1])
    interpreter.invoke()

    tflite_probs_list: list[np.ndarray] = []
    latencies_ms: list[float] = []
    for i in range(len(samples)):
        item = samples[i : i + 1]
        t_start = time.perf_counter()
        interpreter.set_tensor(in_idx, item)
        interpreter.invoke()
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
        tflite_probs_list.append(interpreter.get_tensor(out_idx)[0].copy())

    tflite_probs = np.stack(tflite_probs_list, axis=0)
    agreement = float(
        np.mean(np.argmax(keras_probs, axis=1) == np.argmax(tflite_probs, axis=1))
    )
    max_diff = float(np.max(np.abs(keras_probs - tflite_probs)))

    return {
        "parameter_count": keras_params,
        "keras_size_mb": round(keras_path.stat().st_size / (1024 * 1024), 3),
        "tflite_size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 3),
        "keras_load_ms_desktop": round(keras_load_ms, 2),
        "tflite_load_ms_desktop": round(tflite_load_ms, 2),
        "tflite_mean_inference_ms_desktop": round(float(np.mean(latencies_ms)), 3),
        "keras_tflite_argmax_agreement": agreement,
        "keras_tflite_max_prob_diff": max_diff,
    }


def _benchmark_keras_only(keras_path: Path, samples: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    model = tf.keras.models.load_model(keras_path)
    load_ms = (time.perf_counter() - t0) * 1000.0
    params = int(model.count_params())

    # Warm-up
    _ = model.predict(samples[0:1], verbose=0)
    latencies_ms: list[float] = []
    for i in range(len(samples)):
        t_start = time.perf_counter()
        _ = model(samples[i : i + 1], training=False)
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

    return {
        "parameter_count": params,
        "keras_size_mb": round(keras_path.stat().st_size / (1024 * 1024), 3),
        "keras_load_ms_desktop": round(load_ms, 2),
        "keras_mean_inference_ms_desktop": round(float(np.mean(latencies_ms)), 3),
    }


def _count_v1_duration_fallback(history_csv: Path) -> str:
    df = pd.read_csv(history_csv)
    return f"20 epochs ({len(df)} recorded)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Phase 10 EcoSort system comparison")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--realwaste-manifest", default="data/manifests/realwaste_manifest.csv")
    parser.add_argument("--sample-count", type=int, default=30)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    results_dir = REPO_ROOT / args.results_dir
    models_dir = REPO_ROOT / args.models_dir
    rw_manifest = REPO_ROOT / args.realwaste_manifest

    v1_history = results_dir / "training_history_v1.csv"
    if v1_history.exists():
        save_training_curves(
            v1_history,
            results_dir / "training_curves_v1.png",
            "MobileNetV3-Small V1 (Baseline)",
        )

    samples = _load_sample_images(rw_manifest, count=args.sample_count)

    v1_bench = _benchmark_tflite_vs_keras(
        models_dir / "mobile" / "mobilenet_v1.keras",
        models_dir / "mobile" / "mobilenet_v1.tflite",
        samples,
    )
    cloud_bench = _benchmark_keras_only(
        models_dir / "cloud" / "efficientnet_b0.keras",
        samples,
    )
    v2_bench = _benchmark_tflite_vs_keras(
        models_dir / "mobile" / "mobilenet_v2.keras",
        models_dir / "mobile" / "mobilenet_v2.tflite",
        samples,
    )

    m_v1_rw = json.loads((results_dir / "metrics_v1_realwaste.json").read_text(encoding="utf-8"))
    m_v1_tn = json.loads((results_dir / "metrics_v1_trashnet.json").read_text(encoding="utf-8"))
    m_c_rw = json.loads((results_dir / "metrics_cloud_realwaste.json").read_text(encoding="utf-8"))
    m_c_tn = json.loads((results_dir / "metrics_cloud_trashnet.json").read_text(encoding="utf-8"))
    m_v2_rw = json.loads((results_dir / "metrics_v2_realwaste.json").read_text(encoding="utf-8"))
    m_v2_tn = json.loads((results_dir / "metrics_v2_trashnet.json").read_text(encoding="utf-8"))

    cloud_summary = json.loads((results_dir / "cloud_model_summary.json").read_text(encoding="utf-8"))
    v2_summary = json.loads((results_dir / "v2_model_summary.json").read_text(encoding="utf-8"))

    comparison = {
        "benchmark_environment": "Windows Desktop CPU (not on-device Android latency)",
        "benchmark_sample_count": int(len(samples)),
        "models": {
            "MobileNetV3_V1": {
                "realwaste_test": {
                    "accuracy": m_v1_rw["accuracy"],
                    "macro_precision": m_v1_rw["macro_precision"],
                    "macro_recall": m_v1_rw["macro_recall"],
                    "macro_f1": m_v1_rw["macro_f1"],
                },
                "trashnet_test": {
                    "accuracy": m_v1_tn["accuracy"],
                    "macro_precision": m_v1_tn["macro_precision"],
                    "macro_recall": m_v1_tn["macro_recall"],
                    "macro_f1": m_v1_tn["macro_f1"],
                },
                "training_duration": _count_v1_duration_fallback(v1_history),
                **v1_bench,
            },
            "EfficientNetB0_Cloud": {
                "realwaste_test": {
                    "accuracy": m_c_rw["accuracy"],
                    "macro_precision": m_c_rw["macro_precision"],
                    "macro_recall": m_c_rw["macro_recall"],
                    "macro_f1": m_c_rw["macro_f1"],
                },
                "trashnet_test": {
                    "accuracy": m_c_tn["accuracy"],
                    "macro_precision": m_c_tn["macro_precision"],
                    "macro_recall": m_c_tn["macro_recall"],
                    "macro_f1": m_c_tn["macro_f1"],
                },
                "training_duration_sec": cloud_summary["training_duration_sec"],
                **cloud_bench,
            },
            "MobileNetV3_V2": {
                "realwaste_test": {
                    "accuracy": m_v2_rw["accuracy"],
                    "macro_precision": m_v2_rw["macro_precision"],
                    "macro_recall": m_v2_rw["macro_recall"],
                    "macro_f1": m_v2_rw["macro_f1"],
                },
                "trashnet_test": {
                    "accuracy": m_v2_tn["accuracy"],
                    "macro_precision": m_v2_tn["macro_precision"],
                    "macro_recall": m_v2_tn["macro_recall"],
                    "macro_f1": m_v2_tn["macro_f1"],
                },
                "training_duration_sec": v2_summary["training_duration_sec"],
                **v2_bench,
            },
        },
    }

    (results_dir / "model_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    v1 = comparison["models"]["MobileNetV3_V1"]
    cl = comparison["models"]["EfficientNetB0_Cloud"]
    v2 = comparison["models"]["MobileNetV3_V2"]

    md_lines = [
        "# EcoSort Model Comparison (Actual Measured Results)",
        "",
        f"Benchmark environment for latency: **{comparison['benchmark_environment']}** ({len(samples)} held-out images).",
        "",
        "| Metric | MobileNetV3 V1 | EfficientNetB0 (Cloud) | MobileNetV3 V2 |",
        "|---|---:|---:|---:|",
        f"| RealWaste Test Accuracy | {v1['realwaste_test']['accuracy']*100:.2f}% | {cl['realwaste_test']['accuracy']*100:.2f}% | {v2['realwaste_test']['accuracy']*100:.2f}% |",
        f"| RealWaste Macro F1 | {v1['realwaste_test']['macro_f1']:.4f} | {cl['realwaste_test']['macro_f1']:.4f} | {v2['realwaste_test']['macro_f1']:.4f} |",
        f"| TrashNet Test Accuracy | {v1['trashnet_test']['accuracy']*100:.2f}% | {cl['trashnet_test']['accuracy']*100:.2f}% | {v2['trashnet_test']['accuracy']*100:.2f}% |",
        f"| TrashNet Macro F1 | {v1['trashnet_test']['macro_f1']:.4f} | {cl['trashnet_test']['macro_f1']:.4f} | {v2['trashnet_test']['macro_f1']:.4f} |",
        f"| Parameter Count | {v1['parameter_count']:,} | {cl['parameter_count']:,} | {v2['parameter_count']:,} |",
        f"| Deployable Size (MB) | {v1['tflite_size_mb']} (TFLite) | {cl['keras_size_mb']} (Keras) | {v2['tflite_size_mb']} (TFLite) |",
        f"| Desktop CPU Inference Latency (ms) | {v1['tflite_mean_inference_ms_desktop']} | {cl['keras_mean_inference_ms_desktop']} | {v2['tflite_mean_inference_ms_desktop']} |",
        f"| Keras vs. TFLite Agreement | {v1['keras_tflite_argmax_agreement']*100:.1f}% | N/A | {v2['keras_tflite_argmax_agreement']*100:.1f}% |",
        f"| Training Duration | {v1['training_duration']} | {cl['training_duration_sec']}s | {v2['training_duration_sec']}s |",
    ]
    (results_dir / "model_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Comparison bar chart
    labels = ["MobileNetV3 V1", "EfficientNetB0", "MobileNetV3 V2"]
    rw_accs = [
        v1["realwaste_test"]["accuracy"] * 100,
        cl["realwaste_test"]["accuracy"] * 100,
        v2["realwaste_test"]["accuracy"] * 100,
    ]
    tn_accs = [
        v1["trashnet_test"]["accuracy"] * 100,
        cl["trashnet_test"]["accuracy"] * 100,
        v2["trashnet_test"]["accuracy"] * 100,
    ]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.bar(x - width / 2, rw_accs, width, label="RealWaste Test (%)")
    ax.bar(x + width / 2, tn_accs, width, label="TrashNet Test (%)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("EcoSort Baseline (V1) vs. Cloud (EfficientNetB0) vs. Updated Mobile (V2)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for bar_group in ax.containers:
        ax.bar_label(bar_group, fmt="%.1f%%", padding=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    print(json.dumps(comparison, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
