from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return data


def load_labels(path: str | Path) -> tuple[list[str], dict[str, int]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    names = data["class_names"]
    mapping = data["class_to_index"]
    if len(names) != len(set(mapping.values())):
        raise ValueError("Label names and class indices are inconsistent")
    return names, mapping
