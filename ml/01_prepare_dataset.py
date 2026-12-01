#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from utils.data import (
        discover_images,
        normalize_category,
        perceptual_hash,
        sha256_file,
        verify_image,
    )
except ModuleNotFoundError:
    from ml.utils.data import (
        discover_images,
        normalize_category,
        perceptual_hash,
        sha256_file,
        verify_image,
    )


def prepare_dataset(root: Path, dataset_name: str, seed: int) -> tuple[pandas.DataFrame, dict[str, int]]:
    import pandas

    records: list[dict[str, object]] = []
    excluded: Counter[str] = Counter()
    corrupt = 0
    root = root.resolve()
    if not root.exists():
        print(f"WARNING: dataset directory does not exist: {root}", file=sys.stderr)
        return pandas.DataFrame(), dict(excluded)

    for path in discover_images(root):
        category = normalize_category(path.parent.name)
        if category is None:
            category = normalize_category(path.relative_to(root).parts[0])
        if category is None:
            excluded[path.parent.name] += 1
            continue
        if not verify_image(path):
            corrupt += 1
            continue
        records.append({
            "path": str(path),
            "category": category,
            "dataset": dataset_name,
            "exact_hash": sha256_file(path),
            "phash": perceptual_hash(path),
        })

    frame = pandas.DataFrame(records)
    if frame.empty:
        print(f"WARNING: no supported, readable images found under {root}", file=sys.stderr)
        return frame, {"corrupt": corrupt, **dict(excluded)}

    # Group exact duplicates and near-duplicates conservatively (Hamming distance <= 5).
    duplicate_groups: dict[str, str] = {}
    group_counter = 0
    for (category, exact_hash), exact_rows in frame.groupby(["category", "exact_hash"]):
        indices = exact_rows.index.tolist()
        group_counter += 1
        group_id = f"{exact_hash[:12]}-{group_counter}"
        for index in indices:
            duplicate_groups[index] = group_id

    # Split within exact-hash groups before near-duplicate grouping.
    seen_phashes: dict[str, dict[int, str]] = defaultdict(dict)
    for index, row in frame.iterrows():
        phash = row["phash"]
        if phash is None:
            continue
        category_seen = seen_phashes[row["category"]]
        matching = [
            existing_index for existing_index, existing_hash in category_seen.items()
            if hamming64(phash, existing_hash) <= 5
        ]
        if matching:
            representative_index = matching[0]
            duplicate_groups[index] = duplicate_groups[representative_index]
        else:
            category_seen[index] = phash

    frame["duplicate_group"] = [duplicate_groups[index] for index in frame.index]

    print(
        f"{dataset_name}: discovered={len(discover_images(root))}, "
        f"corrupt={corrupt}, excluded={sum(excluded.values())}, usable={len(frame)}"
    )
    return frame, {"corrupt": corrupt, **dict(excluded)}


def hamming64(left: str, right: str) -> int:
    if left is None or right is None:
        return 64
    left_bits = f"{int(left, 16):064b}"
    right_bits = f"{int(right, 16):064b}"
    return sum(a != b for a, b in zip(left_bits, right_bits))


def assign_splits(frame: pd.DataFrame, seed: int, incoming: bool) -> pd.DataFrame:
    if frame.empty:
        return frame

    # One representative row per duplicate group determines the split.
    representatives = (
        frame.sort_values(["duplicate_group", "category", "path"])
        .drop_duplicates("duplicate_group")
        .copy()
    )
    groups = representatives["duplicate_group"].tolist()
    labels = representatives["category"].tolist()
    if len(set(labels)) < 2:
        raise ValueError("At least two supported categories are required for splitting")

    try:
        train_groups, remainder_groups, _, remainder_labels = train_test_split(
            groups,
            labels,
            test_size=0.30,
            random_state=seed,
            stratify=labels,
        )
        val_groups, test_groups = train_test_split(
            remainder_groups,
            test_size=0.50,
            random_state=seed,
            stratify=remainder_labels,
        )
    except ValueError:
        print(
            "WARNING: insufficient duplicate groups for strict stratification; "
            "using deterministic category-block fallback"
        )
        shuffled = representatives.sample(frac=1, random_state=seed)
        train_groups, val_groups, test_groups = [], [], []
        for category in shuffled["category"].drop_duplicates():
            category_groups = shuffled.loc[
                shuffled["category"].eq(category), "duplicate_group"
            ].tolist()
            split_index = max(1, int(len(category_groups) * 0.70))
            val_index = max(split_index + 1, int(len(category_groups) * 0.85))
            train_groups.extend(category_groups[:split_index])
            val_groups.extend(category_groups[split_index:val_index])
            test_groups.extend(category_groups[val_index:])
    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    def choose(group: str) -> str:
        if group in train_set:
            return "incoming" if incoming else "train"
        if group in val_set:
            return "validation"
        if group in test_set:
            return "test"
        raise RuntimeError("Duplicate group was not assigned")

    frame["split"] = frame["duplicate_group"].map(choose)
    frame["class_index"] = frame["category"].map({
        "Cardboard": 0, "Glass": 1, "Metal": 2,
        "Paper": 3, "Plastic": 4, "Trash": 5,
    })
    return frame


def save_outputs(real: pd.DataFrame, trash: pd.DataFrame, args: argparse.Namespace) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame in (real, trash):
        if frame.empty:
            for column in ("path", "category", "dataset", "exact_hash", "phash", "duplicate_group", "split", "class_index"):
                if column not in frame.columns:
                    frame[column] = pd.Series(dtype="object" if column != "class_index" else "int64")
    if not real.empty and not trash.empty:
        real_hashes = set(real["exact_hash"])
        trash_duplicates = trash["exact_hash"].isin(real_hashes)
        trash = trash.copy()
        trash["cross_dataset_duplicate"] = trash_duplicates
        real_duplicates = real["exact_hash"].isin(set(trash["exact_hash"]))
        real = real.copy()
        real["cross_dataset_duplicate"] = real_duplicates
    real.to_csv(output_dir / "realwaste_manifest.csv", index=False)
    trash.to_csv(output_dir / "trashnet_manifest.csv", index=False)

    statistics: dict[str, object] = {
        "seed": args.seed,
        "class_mapping": {
            "Cardboard": 0, "Glass": 1, "Metal": 2,
            "Paper": 3, "Plastic": 4, "Trash": 5,
        },
        "datasets": {},
    }
    distributions: dict[str, Counter[str]] = {}
    for name, frame in (("RealWaste", real), ("TrashNet", trash)):
        if frame.empty:
            split_counts: dict[str, dict[str, int]] = {}
            category_counts: dict[str, int] = {}
        else:
            split_counts = frame.groupby(["split", "category"]).size().unstack(fill_value=0).to_dict("index")
            category_counts = frame["category"].value_counts().sort_index().to_dict()
        distributions[name] = Counter(frame["category"].to_dict().values()) if not frame.empty else Counter()
        statistics["datasets"][name] = {
            "usable_images": int(len(frame)),
            "split_category_counts": split_counts,
            "category_counts": category_counts,
        }

    statistics_path = Path(args.statistics_output)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.write_text(json.dumps(statistics, indent=2), encoding="utf-8")

    plot_path = Path(args.plot_output)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    categories = ["Cardboard", "Glass", "Metal", "Paper", "Plastic", "Trash"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("RealWaste", "TrashNet")):
        counts = [int((real if name == "RealWaste" else trash)["category"].eq(category).sum()) for category in categories]
        ax.bar(categories, counts)
        ax.set_title(name)
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylabel("Image count")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    return statistics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare EcoSort datasets")
    parser.add_argument("--realwaste-dir", default="data/raw/RealWaste")
    parser.add_argument("--trashnet-dir", default="data/raw/TrashNet")
    parser.add_argument("--output-dir", default="data/manifests")
    parser.add_argument("--statistics-output", default="results/dataset_statistics.json")
    parser.add_argument("--plot-output", default="results/class_distribution.png")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    real, real_status = prepare_dataset(Path(args.realwaste_dir), "RealWaste", args.seed)
    trash, trash_status = prepare_dataset(Path(args.trashnet_dir), "TrashNet", args.seed)

    if not real.empty:
        real = assign_splits(real, args.seed, incoming=False)
    if not trash.empty:
        trash = assign_splits(trash, args.seed, incoming=True)

    save_outputs(real, trash, args)
    print(json.dumps({"RealWaste": real_status, "TrashNet": trash_status}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
