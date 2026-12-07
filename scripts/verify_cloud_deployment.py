#!/usr/bin/env python3
"""Verify a live EcoSort Tier 2 deployment and format latency results for docs/CLOUD_DEPLOYMENT.md."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from PIL import Image


def _make_smoke_jpeg() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (34, 139, 34)).save(buf, format="JPEG")
    return buf.getvalue()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke-test a deployed EcoSort FastAPI backend")
    parser.add_argument(
        "--url",
        required=True,
        help="Base URL of the deployed FastAPI backend (e.g. https://ecosort-backend.onrender.com)",
    )
    parser.add_argument(
        "--verify-download",
        action="store_true",
        help="Download the active model artifact and verify its SHA-256 digest",
    )
    parser.add_argument(
        "--check-feedback",
        action="store_true",
        help="Upload a small synthetic 32x32 JPEG via POST /feedback (source=cloud_smoke_test)",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.url.rstrip("/")
    checks: list[dict[str, Any]] = []
    all_ok = True

    with httpx.Client(timeout=args.timeout, follow_redirects=True) as client:
        # 1. GET /health
        t0 = time.perf_counter()
        health_resp = client.get(f"{base_url}/health")
        health_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        health_body = health_resp.json() if health_resp.headers.get("content-type", "").startswith("application/json") else {}
        health_ok = health_resp.status_code == 200 and health_body.get("status") == "ok"
        all_ok = all_ok and health_ok
        checks.append(
            {
                "endpoint": "GET /health",
                "status_code": health_resp.status_code,
                "latency_ms": health_ms,
                "ok": health_ok,
                "details": f"active_model={health_body.get('active_model_version')}, db={health_body.get('database_ready')}",
            }
        )

        # 2. GET /models/latest
        t0 = time.perf_counter()
        latest_resp = client.get(f"{base_url}/models/latest")
        latest_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latest_body = latest_resp.json() if latest_resp.status_code == 200 else {}
        latest_ok = latest_resp.status_code == 200 and bool(latest_body.get("version"))
        all_ok = all_ok and latest_ok
        checks.append(
            {
                "endpoint": "GET /models/latest",
                "status_code": latest_resp.status_code,
                "latency_ms": latest_ms,
                "ok": latest_ok,
                "details": (
                    f"version={latest_body.get('version')}, size={latest_body.get('size_bytes')}"
                    if latest_ok
                    else latest_resp.text[:160]
                ),
            }
        )

        # 3. Optional model download + SHA-256 check
        if args.verify_download:
            if latest_ok and latest_body.get("download_url"):
                dl_url = str(latest_body["download_url"])
                target = dl_url if dl_url.startswith("http") else f"{base_url}{dl_url}"
                t0 = time.perf_counter()
                dl_resp = client.get(target)
                dl_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                actual_sha = hashlib.sha256(dl_resp.content).hexdigest()
                expected_sha = str(latest_body.get("sha256", ""))
                dl_ok = dl_resp.status_code == 200 and actual_sha.lower() == expected_sha.lower()
                all_ok = all_ok and dl_ok
                checks.append(
                    {
                        "endpoint": f"GET {dl_url}",
                        "status_code": dl_resp.status_code,
                        "latency_ms": dl_ms,
                        "ok": dl_ok,
                        "details": f"sha256_match={actual_sha.lower() == expected_sha.lower()} ({len(dl_resp.content)} bytes)",
                    }
                )
            else:
                all_ok = False
                checks.append(
                    {
                        "endpoint": "GET /models/download/<active>",
                        "status_code": 0,
                        "latency_ms": 0.0,
                        "ok": False,
                        "details": "Skipped: GET /models/latest did not return an active model",
                    }
                )

        # 4. Optional synthetic POST /feedback check
        if args.check_feedback:
            sub_id = f"cloud-smoke-{uuid.uuid4().hex[:12]}"
            t0 = time.perf_counter()
            fb_resp = client.post(
                f"{base_url}/feedback",
                files={"image": ("smoke.jpg", _make_smoke_jpeg(), "image/jpeg")},
                data={
                    "predicted_label": "Plastic",
                    "confidence": "0.85",
                    "confirmed": "true",
                    "model_version": str(latest_body.get("version") or "v1"),
                    "source": "cloud_smoke_test",
                    "client_submission_id": sub_id,
                },
            )
            fb_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            fb_ok = fb_resp.status_code in (200, 201)
            all_ok = all_ok and fb_ok
            checks.append(
                {
                    "endpoint": "POST /feedback",
                    "status_code": fb_resp.status_code,
                    "latency_ms": fb_ms,
                    "ok": fb_ok,
                    "details": f"client_submission_id={sub_id}",
                }
            )

    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "all_ok": all_ok,
        "checks": checks,
    }
    print(json.dumps(report, indent=2))
    print("\n--- Ready-to-paste Markdown table for docs/CLOUD_DEPLOYMENT.md ---")
    print("| Endpoint | HTTP Status | Latency (ms) | Result | Notes |")
    print("|---|---:|---:|---|---|")
    for item in checks:
        status_label = "PASS" if item["ok"] else "FAIL"
        print(
            f"| `{item['endpoint']}` | {item['status_code']} | {item['latency_ms']:.2f} | "
            f"{status_label} | {item['details']} |"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
