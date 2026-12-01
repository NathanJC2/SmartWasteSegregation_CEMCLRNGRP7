import pandas as pd
from PIL import Image

from ml.utils.data import normalize_category, sha256_file, verify_image


def test_category_aliases():
    assert normalize_category("Cardboard") == "Cardboard"
    assert normalize_category("miscellaneous_trash") == "Trash"
    assert normalize_category("vegetation") is None


def test_duplicate_hash(tmp_path):
    first = tmp_path / "first.jpg"
    second = tmp_path / "second.jpg"
    image = Image.new("RGB", (16, 16), "red")
    image.save(first)
    image.save(second)
    assert sha256_file(first) == sha256_file(second)
    assert verify_image(first)


def test_corrupt_image(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert not verify_image(bad)


def test_stratified_split_is_disjoint(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "ml" / "01_prepare_dataset.py"
    spec = importlib.util.spec_from_file_location("prepare_dataset", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    rows = []
    for group in range(20):
        category = ["Cardboard", "Plastic"][group % 2]
        rows.append({
            "path": f"{group}.jpg",
            "category": category,
            "class_index": 0 if category == "Cardboard" else 4,
            "duplicate_group": f"group-{group}",
        })
    frame = pd.DataFrame(rows)
    split = module.assign_splits(frame, seed=42, incoming=False)
    assert set(split["split"]) == {"train", "validation", "test"}
    for group in split["duplicate_group"].unique():
        assert split.loc[split["duplicate_group"].eq(group), "split"].nunique() == 1
