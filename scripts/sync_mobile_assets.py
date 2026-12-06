#!/usr/bin/env python3
"""Sync shared labels and TFLite baseline model into Flutter mobile assets."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sync_file(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required source asset missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    src_hash = sha256_file(src)
    dst_hash = sha256_file(dst)
    if src_hash != dst_hash:
        raise RuntimeError(f"Checksum mismatch after copying {src} -> {dst}")
    print(f"Synced {src.relative_to(REPO_ROOT)} -> {dst.relative_to(REPO_ROOT)} (sha256={dst_hash[:12]}...)")


def main() -> int:
    sync_file(
        REPO_ROOT / "configs" / "labels.json",
        REPO_ROOT / "mobile" / "assets" / "labels.json",
    )
    sync_file(
        REPO_ROOT / "models" / "mobile" / "mobilenet_v1.tflite",
        REPO_ROOT / "mobile" / "assets" / "models" / "mobilenet_v1.tflite",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
