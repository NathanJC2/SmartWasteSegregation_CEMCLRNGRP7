import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ml.utils.data import (
    decoded_image_hash,
    discover_images,
    hamming_distance,
    normalize_category,
    perceptual_hash,
    sha256_file,
    verify_image,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(rel_path: str, name: str):
    script = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_category_aliases():
    assert normalize_category("Cardboard") == "Cardboard"
    assert normalize_category("miscellaneous_trash") == "Trash"
    assert normalize_category("Miscellaneous Trash") == "Trash"
    assert normalize_category("vegetation") is None
    assert normalize_category("Food Organics") is None


def test_duplicate_hash_and_decoded_hash(tmp_path):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    image = Image.new("RGB", (16, 16), "red")
    image.save(first)
    image.save(second)
    assert sha256_file(first) == sha256_file(second)
    assert decoded_image_hash(first) == decoded_image_hash(second)
    assert verify_image(first)


def test_corrupt_image(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert not verify_image(bad)


def test_discover_images_ignores_macosx_and_nested(tmp_path):
    good = tmp_path / "Cardboard" / "nested" / "item.jpg"
    good.parent.mkdir(parents=True)
    Image.new("RGB", (16, 16), "blue").save(good)

    macosx = tmp_path / "__MACOSX" / "Cardboard" / "._item.jpg"
    macosx.parent.mkdir(parents=True)
    macosx.write_bytes(b"metadata")

    dotfile = tmp_path / "Cardboard" / "._hidden.jpg"
    dotfile.write_bytes(b"metadata")

    found = discover_images(tmp_path)
    assert found == [good]


def test_missing_and_empty_dataset_raise(tmp_path):
    prep = _load_module("ml/01_prepare_dataset.py", "prepare_dataset")
    with pytest.raises(FileNotFoundError):
        prep.scan_dataset(tmp_path / "does_not_exist", "RealWaste", REPO_ROOT)

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        prep.scan_dataset(empty_dir, "RealWaste", REPO_ROOT)


def test_cross_dataset_and_conflicting_label_quarantine(tmp_path):
    prep = _load_module("ml/01_prepare_dataset.py", "prepare_dataset")
    real = pd.DataFrame([
        {"path": "r1.jpg", "category": "Cardboard", "dataset": "RealWaste", "exact_hash": "h1", "decoded_hash": "d1", "phash": "0000000000000000"},
        {"path": "r2.jpg", "category": "Glass", "dataset": "RealWaste", "exact_hash": "h2", "decoded_hash": "d2", "phash": "ffffffffffffffff"},
    ])
    trash = pd.DataFrame([
        # Cross-dataset duplicate with same label -> TrashNet copy quarantined
        {"path": "t1.jpg", "category": "Cardboard", "dataset": "TrashNet", "exact_hash": "h1", "decoded_hash": "d1", "phash": "0000000000000000"},
        # Conflicting label with r2 -> both quarantined
        {"path": "t2.jpg", "category": "Plastic", "dataset": "TrashNet", "exact_hash": "h2", "decoded_hash": "d2", "phash": "ffffffffffffffff"},
        # Unique TrashNet image -> kept
        {"path": "t3.jpg", "category": "Metal", "dataset": "TrashNet", "exact_hash": "h3", "decoded_hash": "d3", "phash": "0f0f0f0f0f0f0f0f"},
    ])
    real_out, trash_out, report = prep.resolve_duplicates_and_conflicts(real, trash, phash_threshold=2)
    assert report["conflicting_label_groups"] == 1
    assert report["cross_dataset_duplicate_groups"] == 1
    assert list(real_out["path"]) == ["r1.jpg"]
    assert list(trash_out["path"]) == ["t3.jpg"]


def test_near_duplicate_false_positive_not_grouped(tmp_path):
    img1 = tmp_path / "a.png"
    img2 = tmp_path / "b.png"
    arr1 = np.zeros((32, 32, 3), dtype=np.uint8)
    arr1[:, :16] = 255
    arr2 = np.zeros((32, 32, 3), dtype=np.uint8)
    arr2[:16, :] = 255
    Image.fromarray(arr1).save(img1)
    Image.fromarray(arr2).save(img2)
    h1 = perceptual_hash(img1)
    h2 = perceptual_hash(img2)
    assert hamming_distance(h1, h2) > 2


def test_stratified_split_is_disjoint_and_reproducible():
    prep = _load_module("ml/01_prepare_dataset.py", "prepare_dataset")
    rows = []
    for group in range(30):
        category = ["Cardboard", "Plastic", "Glass"][group % 3]
        rows.append({
            "path": f"{group}.jpg",
            "category": category,
            "duplicate_group": f"group-{group}",
        })
    frame = pd.DataFrame(rows)
    split1 = prep.assign_splits(frame, seed=42, incoming=False)
    split2 = prep.assign_splits(frame, seed=42, incoming=False)
    assert split1["split"].tolist() == split2["split"].tolist()
    assert set(split1["split"]) == {"train", "validation", "test"}
    for group in split1["duplicate_group"].unique():
        assert split1.loc[split1["duplicate_group"].eq(group), "split"].nunique() == 1


def test_portable_path():
    prep = _load_module("ml/01_prepare_dataset.py", "prepare_dataset")
    p = REPO_ROOT / "data" / "manifests" / "realwaste_manifest.csv"
    assert prep.to_portable_path(p, REPO_ROOT) == "data/manifests/realwaste_manifest.csv"
