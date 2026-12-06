from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from backend.storage.files import compute_sha256_bytes
from ml.utils.config import load_labels
from ml.utils.data import SUPPORTED_EXTENSIONS, normalize_category


class ValidationError(ValueError):
    """Domain validation error mapped to HTTP 400 or 422."""


@dataclass(frozen=True)
class ValidatedImage:
    extension: str
    exact_hash: str
    decoded_hash: str
    width: int
    height: int


def validate_uploaded_image(filename: str, content: bytes, max_bytes: int) -> ValidatedImage:
    if not content:
        raise ValidationError("Uploaded image file is empty")
    if len(content) > max_bytes:
        raise ValidationError(
            f"Uploaded image exceeds maximum size of {max_bytes // (1024 * 1024)} MB"
        )

    suffix = Path(filename or "upload.jpg").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported image extension '{suffix}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
        with Image.open(io.BytesIO(content)) as img:
            rgb = img.convert("RGB")
            rgb.load()
            width, height = rgb.width, rgb.height
            pixel_digest = hashlib.sha256()
            pixel_digest.update(f"{width}x{height}:".encode("ascii"))
            pixel_digest.update(rgb.tobytes())
            decoded_hash = pixel_digest.hexdigest()
    except (OSError, ValueError) as exc:
        raise ValidationError(f"Corrupted or unreadable image file: {exc}") from exc

    return ValidatedImage(
        extension=suffix,
        exact_hash=compute_sha256_bytes(content),
        decoded_hash=decoded_hash,
        width=width,
        height=height,
    )


def validate_feedback_labels(
    *,
    labels_path: Path,
    predicted_label: str,
    confidence: float,
    confirmed: bool,
    corrected_label: str | None,
) -> tuple[str, str | None, str]:
    class_names, _ = load_labels(labels_path)
    allowed = set(class_names)

    norm_pred = normalize_category(predicted_label)
    if norm_pred is None or norm_pred not in allowed:
        raise ValidationError(
            f"Invalid predicted_label '{predicted_label}'. Expected one of {class_names}"
        )

    if not (0.0 <= confidence <= 1.0):
        raise ValidationError("confidence must be between 0.0 and 1.0")

    norm_corrected: str | None = None
    if corrected_label is not None and corrected_label.strip():
        norm_corrected = normalize_category(corrected_label)
        if norm_corrected is None or norm_corrected not in allowed:
            raise ValidationError(
                f"Invalid corrected_label '{corrected_label}'. Expected one of {class_names}"
            )

    if not confirmed and norm_corrected is None:
        raise ValidationError("corrected_label is required when confirmed is false")

    verified_label = norm_pred if confirmed else norm_corrected
    assert verified_label is not None
    return norm_pred, norm_corrected, verified_label
