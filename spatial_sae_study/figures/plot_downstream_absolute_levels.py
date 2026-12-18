#!/usr/bin/env python
"""Plot absolute Spatial and Baseline downstream scores across DINOv2 blocks.

Each plotted point is the arithmetic mean across the three training seeds.
There are no confidence intervals. Full, G0, and G1 are shown as separate
panels so the two model curves remain directly readable.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "downstream_3seed" / "absolute_levels"
OUT.mkdir(parents=True, exist_ok=True)

BLOCKS = [0, 2, 4, 6, 8, 10, 11]
GROUPS = ["Full", "G0", "G1"]
ARM_STYLE = {
    "Spatial SAE": dict(color="#2878B5", marker="o"),
    "Baseline SAE": dict(color="#D95319", marker="s"),
}


def save_three_panel(rows, spatial_col, baseline_col, title, ylabel, filename):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), sharey=True)
    for ax, group in zip(axes, GROUPS):
        z = rows[rows["group"] == group].sort_values("block")
        ax.plot(z.block, z[spatial_col], lw=2, ms=5,
                label="Spatial SAE", **ARM_STYLE["Spatial SAE"])
        ax.plot(z.block, z[baseline_col], lw=2, ms=5,
                label="Baseline SAE", **ARM_STYLE["Baseline SAE"])
        ax.set_title(group, fontweight="bold")
        ax.set_xlabel("DINOv2 block")
        ax.set_xticks(BLOCKS)
        ax.grid(alpha=.22)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{title} — mean across 3 seeds", y=1.02, fontweight="bold")
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(path)


def segmentation():
    d = pd.read_csv(RESULTS / "segmentation_groupwise_3seed_summary.csv")
    d = d[d.task == "segment"]
    specs = [
        ("gap", "ADE20K segmentation alignment",
         "Same-object minus different-object cosine", "segmentation_alignment_absolute_levels.png"),
        ("prec5", "ADE20K same-object neighbor retrieval",
         "Precision@5", "precision_at_5_absolute_levels.png"),
    ]
    for metric, title, ylabel, filename in specs:
        save_three_panel(d[d.metric == metric], "spatial", "baseline",
                         title, ylabel, filename)


def transformation():
    d = pd.read_csv(RESULTS / "transformation_invariance_3seed_summary.csv")
    d["group"] = d["split"].map(
        {"all": "Full", "high_level": "G0", "low_level": "G1"})
    specs = [
        ("scale_0.5", "Zoom-out invariance (scale 0.5)",
         "Corresponding-patch cosine", "zoom_out_absolute_levels.png"),
        ("scale_2.0", "Zoom-in invariance (scale 2.0)",
         "Corresponding-patch cosine", "zoom_in_absolute_levels.png"),
    ]
    for transform, title, ylabel, filename in specs:
        save_three_panel(d[d["transform"] == transform],
                         "spatial_mean", "baseline_mean",
                         title, ylabel, filename)


if __name__ == "__main__":
    segmentation()
    transformation()
