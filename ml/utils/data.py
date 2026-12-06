from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CATEGORY_ALIASES = {
    "cardboard": "Cardboard",
    "glass": "Glass",
    "metal": "Metal",
    "paper": "Paper",
    "plastic": "Plastic",
    "trash": "Trash",
    "miscellaneous trash": "Trash",
    "miscellaneous_trash": "Trash",
    "other": "Trash",
}


def normalize_category(raw_name: str) -> str | None:
    normalized = raw_name.strip().lower().replace("-", " ").replace("_", " ")
    normalized = " ".join(normalized.split())
    return CATEGORY_ALIASES.get(normalized)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB").load()
        return True
    except (OSError, ValueError):
        return False


def decoded_image_hash(path: Path) -> str | None:
    """Return a SHA-256 hash of the decoded RGB pixels and dimensions."""
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            digest = hashlib.sha256()
            digest.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
            digest.update(rgb.tobytes())
            return digest.hexdigest()
    except (OSError, ValueError):
        return None


def perceptual_hash(path: Path) -> str | None:
    """Return a 64-bit difference hash for practical near-duplicate grouping."""
    try:
        with Image.open(path) as image:
            gray = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
            pixels = np.asarray(gray, dtype=np.uint8)
        differences = pixels[:, 1:] > pixels[:, :-1]
        bits = "".join("1" if value else "0" for value in differences.ravel())
        return f"{int(bits, 2):016x}"
    except (OSError, ValueError):
        return None


def hamming_distance(left: str, right: str) -> int:
    if left is None or right is None:
        return 999
    return sum(a != b for a, b in zip(f"{int(left, 16):064b}", f"{int(right, 16):064b}"))


def discover_images(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
        and "__MACOSX" not in path.parts
        and not path.name.startswith("._")
    )
