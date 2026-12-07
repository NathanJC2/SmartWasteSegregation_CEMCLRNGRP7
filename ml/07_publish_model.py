#!/usr/bin/env python3
"""Phase 9: Validate Model V2 metrics & TFLite compatibility, then publish to FastAPI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]


def evaluate_approval_gate(
    *,
    compatibility: dict[str, Any],
    v1_realwaste: dict[str, Any],
    v1_trashnet: dict[str, Any],
    v2_realwaste: dict[str, Any],
    v2_trashnet: dict[str, Any],
    max_realwaste_drop: float = 0.05,
    max_tflite_diff: float = 1e-5,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    if compatibility.get("input_shape") != [1, 224, 224, 3]:
        reasons.append(f"Invalid TFLite input_shape: {compatibility.get('input_shape')}")
    if compatibility.get("output_shape") != [1, 6]:
        reasons.append(f"Invalid TFLite output_shape: {compatibility.get('output_shape')}")
    diff = float(compatibility.get("max_prediction_difference", 1.0))
    if diff > max_tflite_diff:
        reasons.append(f"Keras/TFLite max_prediction_difference {diff} > {max_tflite_diff}")

    v1_rw_acc = float(v1_realwaste["accuracy"])
    v2_rw_acc = float(v2_realwaste["accuracy"])
    v1_tn_acc = float(v1_trashnet["accuracy"])
    v2_tn_acc = float(v2_trashnet["accuracy"])

    if (v1_rw_acc - v2_rw_acc) > max_realwaste_drop:
        reasons.append(
            f"RealWaste test accuracy regressed from {v1_rw_acc:.4f} to {v2_rw_acc:.4f}"
        )

    v1_mean = (v1_rw_acc + v1_tn_acc) / 2.0
    v2_mean = (v2_rw_acc + v2_tn_acc) / 2.0
    if v2_mean <= v1_mean and v2_tn_acc <= v1_tn_acc:
        reasons.append(
            f"V2 did not improve over V1 (mean {v1_mean:.4f} -> {v2_mean:.4f}, "
            f"TrashNet {v1_tn_acc:.4f} -> {v2_tn_acc:.4f})"
        )

    return len(reasons) == 0, reasons


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Publish approved Model V2 to EcoSort backend")
    parser.add_argument("--backend-url", default="http://127.0.0.1:8000")
    parser.add_argument("--admin-token", default=os.getenv("ECOSORT_ADMIN_TOKEN", ""))
    parser.add_argument("--version", default="v2")
    parser.add_argument("--baseline-version", default="v1")
    parser.add_argument("--tflite-file", default=None)
    parser.add_argument("--compatibility-file", default=None)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--max-realwaste-drop", type=float, default=0.05)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.admin_token:
        raise ValueError("Admin token is required (--admin-token or ECOSORT_ADMIN_TOKEN)")

    version = str(args.version)
    baseline = str(args.baseline_version)
    raw_tflite = args.tflite_file or f"models/mobile/mobilenet_{version}.tflite"
    raw_compat = args.compatibility_file or f"models/mobile/mobilenet_{version}.compatibility.json"
    raw_output = args.output or f"results/publish_report_{version}.json"

    results_dir = (
        Path(args.results_dir)
        if Path(args.results_dir).is_absolute()
        else (REPO_ROOT / args.results_dir)
    )
    compat_path = (
        Path(raw_compat)
        if Path(raw_compat).is_absolute()
        else (REPO_ROOT / raw_compat)
    )
    tflite_path = (
        Path(raw_tflite)
        if Path(raw_tflite).is_absolute()
        else (REPO_ROOT / raw_tflite)
    )

    compatibility = json.loads(compat_path.read_text(encoding="utf-8"))
    v1_rw = json.loads((results_dir / f"metrics_{baseline}_realwaste.json").read_text(encoding="utf-8"))
    v1_tn = json.loads((results_dir / f"metrics_{baseline}_trashnet.json").read_text(encoding="utf-8"))
    v2_rw = json.loads((results_dir / f"metrics_{version}_realwaste.json").read_text(encoding="utf-8"))
    v2_tn = json.loads((results_dir / f"metrics_{version}_trashnet.json").read_text(encoding="utf-8"))

    approved, reasons = evaluate_approval_gate(
        compatibility=compatibility,
        v1_realwaste=v1_rw,
        v1_trashnet=v1_tn,
        v2_realwaste=v2_rw,
        v2_trashnet=v2_tn,
        max_realwaste_drop=args.max_realwaste_drop,
    )
    if not approved and not args.force:
        raise RuntimeError(f"Model V2 rejected by approval gate: {reasons}")

    payload = {
        "version": args.version,
        "architecture": "MobileNetV3-Small",
        "file_name": tflite_path.name,
        "preprocessing": "rgb_224x224_float32_0_255",
        "metrics": {
            "realwaste": {
                "accuracy": v2_rw["accuracy"],
                "macro_f1": v2_rw["macro_f1"],
            },
            "trashnet": {
                "accuracy": v2_tn["accuracy"],
                "macro_f1": v2_tn["macro_f1"],
            },
            "max_tflite_difference": compatibility["max_prediction_difference"],
        },
        "approved": True,
    }

    base_url = args.backend_url.rstrip("/")
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(
            f"{base_url}/models/publish",
            headers={"X-API-Key": args.admin_token},
            json=payload,
        )
        resp.raise_for_status()
        published = resp.json()

        latest_resp = client.get(f"{base_url}/models/latest")
        latest_resp.raise_for_status()
        latest = latest_resp.json()

    report = {
        "approved_by_gate": approved,
        "gate_notes": reasons,
        "forced": bool(args.force),
        "published_record": published,
        "latest_active_model": latest,
    }
    output_path = (
        Path(raw_output) if Path(raw_output).is_absolute() else (REPO_ROOT / raw_output)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
