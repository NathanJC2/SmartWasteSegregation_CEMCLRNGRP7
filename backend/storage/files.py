from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Protocol


def compute_sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def compute_sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class FileStorage(Protocol):
    """Protocol allowing local filesystem storage now and cloud object storage later."""

    def save_feedback_image(
        self,
        category: str,
        exact_hash: str,
        extension: str,
        content: bytes,
    ) -> str:
        ...

    def resolve_path(self, relative_path: str) -> Path:
        ...


class LocalFileStorage:
    """Stores uploaded feedback images safely under a configured local directory."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = base_dir.resolve()
        self.images_dir = (self.base_dir / "images").resolve()
        self.images_dir.mkdir(parents=True, exist_ok=True)

    def save_feedback_image(
        self,
        category: str,
        exact_hash: str,
        extension: str,
        content: bytes,
    ) -> str:
        safe_category = "".join(ch for ch in category if ch.isalnum() or ch in ("_", "-"))
        if not safe_category:
            raise ValueError("Invalid category name for file storage")
        clean_ext = extension.lower() if extension.startswith(".") else f".{extension.lower()}"
        target_dir = (self.images_dir / safe_category).resolve()
        if not target_dir.is_relative_to(self.images_dir):
            raise ValueError("Invalid target directory path")
        target_dir.mkdir(parents=True, exist_ok=True)

        target_file = (target_dir / f"{exact_hash}{clean_ext}").resolve()
        if not target_file.is_relative_to(self.images_dir):
            raise ValueError("Invalid target file path")
        if not target_file.exists():
            target_file.write_bytes(content)
        return target_file.relative_to(self.base_dir).as_posix()

    def resolve_path(self, relative_path: str) -> Path:
        resolved = (self.base_dir / relative_path).resolve()
        if not resolved.is_relative_to(self.base_dir):
            raise ValueError("Path escapes configured storage directory")
        return resolved
