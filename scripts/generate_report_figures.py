#!/usr/bin/env python3
"""Generate verified publication figures for the EcoSort ACM report and slide deck."""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "docs" / "figures"


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#2C3E50",
    title_color: str = "#1B2631",
    fontsize: float = 8.5,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.35,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=fontsize - 1.3,
            color="#34495E",
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold",
            color=title_color,
        )


def _draw_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.0),
    color: str = "#2C3E50",
    rad: float = 0.0,
    style: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.35,
        linestyle=style,
    )
    ax.add_patch(arrow)
    if label:
        mx = (start[0] + end[0]) / 2 + label_offset[0]
        my = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        )


def generate_system_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=300)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Tier 1 container
    tier1 = FancyBboxPatch(
        (0.015, 0.05),
        0.415,
        0.90,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F2F9F6",
        edgecolor="#1E8449",
        linewidth=1.8,
    )
    ax.add_patch(tier1)
    ax.text(
        0.2225,
        0.915,
        "TIER 1: Android Mobile App (Flutter + LiteRT / TFLite)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#145A32",
    )

    # Tier 2 container
    tier2 = FancyBboxPatch(
        (0.515, 0.05),
        0.47,
        0.90,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#F3F7FC",
        edgecolor="#1F618D",
        linewidth=1.8,
    )
    ax.add_patch(tier2)
    ax.text(
        0.75,
        0.915,
        "TIER 2: Cloud Backend & ML Pipeline (FastAPI + TensorFlow)",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#154360",
    )

    # Tier 1 boxes
    _draw_box(
        ax, 0.04, 0.75, 0.16, 0.11,
        "Camera / Gallery", "Image Capture",
        edgecolor="#1E8449",
    )
    _draw_box(
        ax, 0.24, 0.75, 0.165, 0.11,
        "Image Preprocessor", "RGB 224x224 Float32 [0..255]",
        edgecolor="#1E8449",
    )
    _draw_box(
        ax, 0.04, 0.56, 0.18, 0.115,
        "TFLite Interpreter", "MobileNetV3-Small (v1 / v2)",
        facecolor="#E8F8F0", edgecolor="#1E8449",
    )
    _draw_box(
        ax, 0.255, 0.56, 0.15, 0.115,
        "Segregation Guide", "60% Flag + PH MRF Tips",
        edgecolor="#1E8449",
    )
    _draw_box(
        ax, 0.24, 0.36, 0.165, 0.115,
        "User Feedback", "Confirm or Correct Label",
        edgecolor="#1E8449",
    )
    _draw_box(
        ax, 0.24, 0.145, 0.165, 0.125,
        "Offline Sync Queue", "feedback_queue.json\n(Auto-sync when online)",
        facecolor="#FEF9E7", edgecolor="#B7950B",
    )
    _draw_box(
        ax, 0.04, 0.145, 0.17, 0.125,
        "OTA Model Manager", "SHA-256 + Shape Check\n+ Safe Rollback",
        facecolor="#EBF5FB", edgecolor="#2874A6",
    )

    # Tier 1 internal arrows
    _draw_arrow(ax, (0.20, 0.805), (0.24, 0.805), color="#1E8449")
    _draw_arrow(ax, (0.31, 0.75), (0.145, 0.675), color="#1E8449")
    _draw_arrow(ax, (0.22, 0.618), (0.255, 0.618), color="#1E8449")
    _draw_arrow(ax, (0.33, 0.56), (0.33, 0.475), color="#1E8449")
    _draw_arrow(ax, (0.322, 0.36), (0.322, 0.27), color="#1E8449")
    _draw_arrow(ax, (0.125, 0.27), (0.125, 0.56), label="Activate", label_offset=(-0.032, 0.0), color="#2874A6")

    # Tier 2 boxes
    _draw_box(
        ax, 0.54, 0.73, 0.195, 0.13,
        "FastAPI Service", "/health, /feedback(/batch),\n/predict, /train, /models/*",
        facecolor="#EBF5FB", edgecolor="#1F618D",
    )
    _draw_box(
        ax, 0.765, 0.73, 0.195, 0.13,
        "Validation & Dedup", "RGB Decode + SHA-256\n+ Conflict Quarantine",
        edgecolor="#1F618D",
    )
    _draw_box(
        ax, 0.765, 0.535, 0.195, 0.125,
        "SQLite + File Storage", "feedback, jobs, models\n(mobile & cloud targets)",
        facecolor="#F4F6F7", edgecolor="#566573",
    )
    _draw_box(
        ax, 0.54, 0.535, 0.195, 0.125,
        "Cloud Inference", "POST /predict\nEfficientNetB0 (4.06M)",
        facecolor="#FDEDEC", edgecolor="#B03A2E",
    )
    _draw_box(
        ax, 0.54, 0.34, 0.195, 0.12,
        "Cloud Trainer (05)", "EfficientNetB0 -> cloud-vN\n(Non-regression Gate)",
        edgecolor="#1F618D",
    )
    _draw_box(
        ax, 0.765, 0.34, 0.195, 0.12,
        "Mobile Retrainer (06)", "MobileNetV3-Small -> vN\n(Unapproved Candidate)",
        edgecolor="#1F618D",
    )
    _draw_box(
        ax, 0.54, 0.145, 0.42, 0.125,
        "TFLite Export (04) & Approval Gate (07)",
        "100% Argmax Parity + Non-Regression Check -> POST /models/publish",
        facecolor="#EAFAF1", edgecolor="#1E8449",
    )

    # Tier 2 internal arrows
    _draw_arrow(ax, (0.735, 0.795), (0.765, 0.795), color="#1F618D")
    _draw_arrow(ax, (0.862, 0.73), (0.862, 0.66), color="#1F618D")
    _draw_arrow(ax, (0.637, 0.66), (0.637, 0.73), color="#B03A2E")
    _draw_arrow(ax, (0.765, 0.598), (0.735, 0.598), color="#566573")
    _draw_arrow(ax, (0.79, 0.535), (0.68, 0.46), color="#1F618D")
    _draw_arrow(ax, (0.862, 0.535), (0.862, 0.46), color="#1F618D")
    _draw_arrow(ax, (0.862, 0.34), (0.862, 0.27), color="#1E8449")
    _draw_arrow(ax, (0.637, 0.46), (0.637, 0.535), color="#B03A2E", style="--")

    # Cross-tier arrows (REST / HTTPS)
    _draw_arrow(
        ax,
        (0.405, 0.21),
        (0.54, 0.775),
        label="POST /feedback\n(HTTPS Multipart)",
        label_offset=(-0.015, 0.05),
        color="#B7950B",
        rad=-0.12,
    )
    _draw_arrow(
        ax,
        (0.54, 0.165),
        (0.14, 0.145),
        label="GET /models/latest + /download/{ver}",
        label_offset=(0.11, -0.055),
        color="#1F618D",
        rad=-0.11,
    )

    out = FIG_DIR / "system_architecture.png"
    fig.tight_layout(pad=0.35)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_model_comparison() -> Path:
    metrics = [
        "RealWaste\nAccuracy",
        "RealWaste\nMacro-F1",
        "TrashNet\nAccuracy",
        "TrashNet\nMacro-F1",
    ]
    v1_vals = [70.87, 69.51, 37.60, 31.78]
    cloud_vals = [86.09, 85.49, 85.38, 76.74]
    v2_vals = [80.71, 80.43, 85.38, 79.33]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.3), dpi=300, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Panel A: Accuracy & Macro-F1 (%)
    x = np.arange(len(metrics))
    width = 0.25
    bars1 = ax1.bar(x - width, v1_vals, width, label="MobileNetV3 V1", color="#95A5A6", edgecolor="#566573")
    bars2 = ax1.bar(x, cloud_vals, width, label="EfficientNetB0 (Cloud)", color="#2E86C1", edgecolor="#1B4F72")
    bars3 = ax1.bar(x + width, v2_vals, width, label="MobileNetV3 V2", color="#27AE60", edgecolor="#196F3D")

    for bars in (bars1, bars2, bars3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Score (%)", fontsize=9)
    ax1.set_title("(a) Held-Out Test Performance (RealWaste & TrashNet)", fontsize=9.8, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True)

    # Panel B: Latency vs Size (Desktop CPU benchmark, 30 samples)
    names = ["MobileNetV3 V1\n(TFLite)", "MobileNetV3 V2\n(TFLite)", "EfficientNetB0\n(Keras Cloud)"]
    latencies = [3.838, 3.541, 397.573]
    sizes = [3.572, 3.578, 27.676]
    colors = ["#7F8C8D", "#27AE60", "#2E86C1"]

    y_pos = np.arange(len(names))
    h_bars = ax2.barh(y_pos, latencies, height=0.52, color=colors, edgecolor="#2C3E50")
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 2200)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(names, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Desktop CPU Latency (ms, log scale)", fontsize=9)
    ax2.set_title("(b) Inference Latency & Artifact Size", fontsize=9.8, fontweight="bold")
    ax2.grid(axis="x", which="both", linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for bar, lat, sz in zip(h_bars, latencies, sizes):
        ax2.text(
            lat * 1.18,
            bar.get_y() + bar.get_height() / 2,
            f"{lat:.2f} ms\n({sz:.2f} MB)",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#1B2631",
        )

    out = FIG_DIR / "model_comparison.png"
    fig.tight_layout(pad=1.0)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_dataset_partitions() -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=300)

    datasets = ["RealWaste\n(4,752 raw)", "TrashNet\n(2,527 raw)"]
    y = np.arange(len(datasets))

    # Segments: Train/Incoming, Val, Test, Excluded/Quarantined
    seg_train = np.array([2510, 1758])
    seg_val = np.array([538, 378])
    seg_test = np.array([539, 383])
    seg_drop = np.array([1165, 8])

    b1 = ax.barh(y, seg_train, height=0.52, color="#2E86C1", label="Train / Simulated Incoming")
    b2 = ax.barh(y, seg_val, left=seg_train, height=0.52, color="#58D68D", label="Validation")
    b3 = ax.barh(y, seg_test, left=seg_train + seg_val, height=0.52, color="#F5B041", label="Held-out Test")
    b4 = ax.barh(
        y,
        seg_drop,
        left=seg_train + seg_val + seg_test,
        height=0.52,
        color="#BDC3C7",
        hatch="//",
        edgecolor="#7F8C8D",
        label="Excluded / Quarantined",
    )

    labels_rw = ["Train\n2,510", "Val\n538", "Test\n539", "Excluded\n1,165"]
    labels_tn = ["Incoming\n1,758", "Val\n378", "Test\n383", ""]
    starts_rw = [0, 2510, 2510 + 538, 2510 + 538 + 539]
    widths_rw = [2510, 538, 539, 1165]
    starts_tn = [0, 1758, 1758 + 378, 1758 + 378 + 383]
    widths_tn = [1758, 378, 383, 8]

    for s, w, txt in zip(starts_rw, widths_rw, labels_rw):
        ax.text(s + w / 2, 0, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1B2631")
    for s, w, txt in zip(starts_tn, widths_tn, labels_tn):
        if txt:
            ax.text(s + w / 2, 1, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1B2631")
    ax.text(2527 + 55, 1, "Quarantined: 8\n(3 conflict groups + 1 cross-dup)", ha="left", va="center", fontsize=7.4, color="#566573")

    ax.set_yticks(y)
    ax.set_yticklabels(datasets, fontsize=9, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 5150)
    ax.set_xlabel("Image Count (Disjoint SHA-256 & Decoded-Pixel Partitions)", fontsize=8.8)
    ax.set_title("Dataset Partitions After Deduplication & Leakage Filtering", fontsize=9.8, fontweight="bold", pad=24)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=7.6, frameon=True)

    out = FIG_DIR / "dataset_partitions.png"
    fig.tight_layout(pad=0.8)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    generated = [
        generate_system_architecture(),
        generate_model_comparison(),
        generate_dataset_partitions(),
    ]
    for path in generated:
        print(f"Generated {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
