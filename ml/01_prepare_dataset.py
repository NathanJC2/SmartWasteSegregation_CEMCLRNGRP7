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
        decoded_image_hash,
        discover_images,
        hamming_distance,
        normalize_category,
        perceptual_hash,
        sha256_file,
        verify_image,
    )
except ModuleNotFoundError:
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
CLASS_MAPPING = {
    "Cardboard": 0,
    "Glass": 1,
    "Metal": 2,
    "Paper": 3,
    "Plastic": 4,
    "Trash": 5,
}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def to_portable_path(path: Path, repo_root: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def scan_dataset(root: Path, dataset_name: str, repo_root: Path = REPO_ROOT) -> tuple[pd.DataFrame, dict[str, object]]:
    root = root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"{dataset_name} directory does not exist: {root}")

    discovered = discover_images(root)
    if not discovered:
        raise ValueError(f"{dataset_name} directory contains no supported images: {root}")

    records: list[dict[str, object]] = []
    excluded: Counter[str] = Counter()
    corrupt_files: list[str] = []

    for path in discovered:
        category = normalize_category(path.parent.name)
        if category is None:
            category = normalize_category(path.relative_to(root).parts[0])
        if category is None:
            excluded[path.parent.name] += 1
            continue
        if not verify_image(path):
            corrupt_files.append(to_portable_path(path, repo_root))
            continue
        records.append({
            "path": to_portable_path(path, repo_root),
            "category": category,
            "dataset": dataset_name,
            "exact_hash": sha256_file(path),
            "decoded_hash": decoded_image_hash(path),
            "phash": perceptual_hash(path),
        })

    frame = pd.DataFrame(records)
    if frame.empty:
        raise ValueError(
            f"{dataset_name} produced 0 usable images under {root} "
            f"(discovered={len(discovered)}, corrupt={len(corrupt_files)}, excluded={sum(excluded.values())})"
        )

    status = {
        "discovered": len(discovered),
        "corrupt": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "excluded_unsupported_count": sum(excluded.values()),
        "excluded_by_folder": dict(excluded),
        "usable_before_dedup": len(frame),
    }
    print(
        f"{dataset_name}: discovered={len(discovered)}, "
        f"corrupt={len(corrupt_files)}, excluded={sum(excluded.values())}, usable={len(frame)}"
    )
    return frame, status


def resolve_duplicates_and_conflicts(
    real: pd.DataFrame,
    trash: pd.DataFrame,
    phash_threshold: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    combined = pd.concat([real, trash], ignore_index=True)
    n = len(combined)
    uf = UnionFind(n)

    # 1. Exact file hash grouping (global across both datasets)
    exact_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(combined["exact_hash"]):
        exact_buckets[str(h)].append(idx)
    for indices in exact_buckets.values():
        for idx in indices[1:]:
            uf.union(indices[0], idx)

    # 2. Identical decoded image hash grouping (global across both datasets)
    decoded_buckets: dict[str, list[int]] = defaultdict(list)
    for idx, h in enumerate(combined["decoded_hash"]):
        if h is not None:
            decoded_buckets[str(h)].append(idx)
    for indices in decoded_buckets.values():
        for idx in indices[1:]:
            uf.union(indices[0], idx)

    # 3. Conservative near-duplicate grouping within same category using Union-Find
    cat_phashes: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for idx, row in combined.iterrows():
        phash = row["phash"]
        if phash is not None:
            cat_phashes[str(row["category"])].append((idx, str(phash)))

    near_dup_pairs = 0
    for cat, items in cat_phashes.items():
        # Compare against representative hashes to keep grouping transitive and fast
        reps: list[tuple[int, str]] = []
        for idx, ph in items:
            matched = False
            for rep_idx, rep_ph in reps:
                if hamming_distance(ph, rep_ph) <= phash_threshold:
                    uf.union(rep_idx, idx)
                    near_dup_pairs += 1
                    matched = True
                    break
            if not matched:
                reps.append((idx, ph))

    roots = [uf.find(i) for i in range(n)]
    combined["duplicate_group"] = [f"grp-{r:06d}" for r in roots]

    # Detect conflicting labels within any duplicate group
    group_categories = combined.groupby("duplicate_group")["category"].nunique()
    conflicting_groups = set(group_categories[group_categories > 1].index.tolist())
    conflicting_rows = combined[combined["duplicate_group"].isin(conflicting_groups)]

    # Quarantine conflicting-label images
    if conflicting_groups:
        combined = combined[~combined["duplicate_group"].isin(conflicting_groups)].copy()

    # Detect cross-dataset duplicate groups and quarantine TrashNet copies to prevent leakage
    group_datasets = combined.groupby("duplicate_group")["dataset"].nunique()
    cross_groups = set(group_datasets[group_datasets > 1].index.tolist())
    cross_quarantined = combined[
        combined["duplicate_group"].isin(cross_groups) & combined["dataset"].eq("TrashNet")
    ]
    if cross_groups:
        combined = combined[
            ~(combined["duplicate_group"].isin(cross_groups) & combined["dataset"].eq("TrashNet"))
        ].copy()

    real_out = combined[combined["dataset"].eq("RealWaste")].copy().reset_index(drop=True)
    trash_out = combined[combined["dataset"].eq("TrashNet")].copy().reset_index(drop=True)

    exact_dup_groups = sum(1 for v in exact_buckets.values() if len(v) > 1)
    decoded_dup_groups = sum(1 for v in decoded_buckets.values() if len(v) > 1)

    report = {
        "phash_threshold": phash_threshold,
        "exact_duplicate_groups": exact_dup_groups,
        "decoded_duplicate_groups": decoded_dup_groups,
        "near_duplicate_links": near_dup_pairs,
        "conflicting_label_groups": len(conflicting_groups),
        "conflicting_label_images_quarantined": len(conflicting_rows),
        "cross_dataset_duplicate_groups": len(cross_groups),
        "cross_dataset_trashnet_quarantined": len(cross_quarantined),
    }
    return real_out, trash_out, report


def assign_splits(frame: pd.DataFrame, seed: int, incoming: bool) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("Cannot assign splits to an empty dataset")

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
    except ValueError as exc:
        raise ValueError(
            "Insufficient duplicate groups per category for stratified 70/15/15 splitting"
        ) from exc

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

    frame = frame.copy()
    frame["split"] = frame["duplicate_group"].map(choose)
    frame["class_index"] = frame["category"].map(CLASS_MAPPING)

    # Validate split integrity
    expected_splits = {"incoming" if incoming else "train", "validation", "test"}
    actual_splits = set(frame["split"].unique())
    if actual_splits != expected_splits:
        raise ValueError(f"Expected splits {expected_splits}, got {actual_splits}")
    if frame.groupby("duplicate_group")["split"].nunique().max() > 1:
        raise RuntimeError("Data leakage detected: duplicate group spans multiple splits")

    return frame


def save_outputs(
    real: pd.DataFrame,
    trash: pd.DataFrame,
    real_status: dict[str, object],
    trash_status: dict[str, object],
    dup_report: dict[str, object],
    args: argparse.Namespace,
) -> dict[str, object]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    real.to_csv(output_dir / "realwaste_manifest.csv", index=False)
    trash.to_csv(output_dir / "trashnet_manifest.csv", index=False)

    statistics: dict[str, object] = {
        "seed": args.seed,
        "class_mapping": CLASS_MAPPING,
        "datasets": {},
        "integrity": dup_report,
    }
    for name, frame, status in (
        ("RealWaste", real, real_status),
        ("TrashNet", trash, trash_status),
    ):
        split_counts = frame.groupby(["split", "category"]).size().unstack(fill_value=0).to_dict("index")
        category_counts = frame["category"].value_counts().sort_index().to_dict()
        statistics["datasets"][name] = {
            "scan_status": status,
            "usable_images": int(len(frame)),
            "split_category_counts": split_counts,
            "category_counts": category_counts,
        }

    statistics_path = Path(args.statistics_output)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.write_text(json.dumps(statistics, indent=2), encoding="utf-8")

    dup_report_path = statistics_path.parent / "duplicate_integrity_report.json"
    dup_report_path.write_text(json.dumps(dup_report, indent=2), encoding="utf-8")

    plot_path = Path(args.plot_output)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    categories = list(CLASS_MAPPING.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, ("RealWaste", "TrashNet")):
        target = real if name == "RealWaste" else trash
        counts = [int(target["category"].eq(category).sum()) for category in categories]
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
    parser.add_argument("--realwaste-dir", default="realwaste/realwaste-main/RealWaste")
    parser.add_argument("--trashnet-dir", default="dataset-resized/dataset-resized")
    parser.add_argument("--output-dir", default="data/manifests")
    parser.add_argument("--statistics-output", default="results/dataset_statistics.json")
    parser.add_argument("--plot-output", default="results/class_distribution.png")
    parser.add_argument("--phash-threshold", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    real, real_status = scan_dataset(Path(args.realwaste_dir), "RealWaste")
    trash, trash_status = scan_dataset(Path(args.trashnet_dir), "TrashNet")

    real, trash, dup_report = resolve_duplicates_and_conflicts(
        real, trash, phash_threshold=args.phash_threshold
    )
    real = assign_splits(real, args.seed, incoming=False)
    trash = assign_splits(trash, args.seed, incoming=True)

    save_outputs(real, trash, real_status, trash_status, dup_report, args)
    print(json.dumps(dup_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
