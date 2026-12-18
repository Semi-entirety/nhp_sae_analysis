#!/usr/bin/env python
"""Plot absolute downstream levels using the median of three seed scores."""
from pathlib import Path
import glob

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve()
STUDY = HERE.parents[1]
WORKSPACE = HERE.parents[4]
SEG_ROOT = WORKSPACE / "artifacts" / "segmentation_groups"
HISTORICAL = Path("/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang/Projects/nhp_sae_analysis/results")
OUT = STUDY / "figures" / "downstream_3seed" / "absolute_levels_median"
OUT.mkdir(parents=True, exist_ok=True)

BLOCKS = [0, 2, 4, 6, 8, 10, 11]
GROUPS = ["Full", "G0", "G1"]
STYLE = {
    "Spatial": dict(color="#2878B5", marker="o", label="Spatial SAE"),
    "Baseline": dict(color="#D95319", marker="s", label="Baseline SAE"),
}


def plot_panels(d, title, ylabel, filename):
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), sharey=True)
    for ax, group in zip(axes, GROUPS):
        for arm in ("Spatial", "Baseline"):
            z = d[(d.group == group) & (d.arm == arm)].sort_values("block")
            ax.plot(z.block, z.value, lw=2, ms=5, **STYLE[arm])
        ax.set_title(group, fontweight="bold")
        ax.set_xlabel("DINOv2 block")
        ax.set_xticks(BLOCKS)
        ax.grid(alpha=.22)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle(f"{title} — median across 3 seeds", y=1.02, fontweight="bold")
    fig.tight_layout()
    path = OUT / filename
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(path)


def segmentation():
    files = glob.glob(str(SEG_ROOT / "b*_s*" / "segment_summary.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for metric, title, ylabel, filename in [
        ("gap", "ADE20K segmentation alignment",
         "Same-object minus different-object cosine", "segmentation_alignment_absolute_levels_median.png"),
        ("prec5", "ADE20K same-object neighbor retrieval",
         "Precision@5", "precision_at_5_absolute_levels_median.png"),
    ]:
        z = (d.groupby(["block", "arm", "group"], as_index=False)[metric]
               .median().rename(columns={metric: "value"}))
        plot_panels(z, title, ylabel, filename)


def transformation_paths(block, seed, arm):
    arm_l = arm.lower()
    if block == 0:
        return HISTORICAL / "suite_dino_b0_postLN" / f"tinv_s{seed}_{arm_l}" / "per_image_metrics.csv"
    if seed == 0:
        return HISTORICAL / "transinv_seed0_allblocks" / f"b{block}_{arm_l}" / "per_image_metrics.csv"
    return HISTORICAL / "transinv_3seed_allblocks" / f"b{block}_s{seed}_{arm_l}" / "per_image_metrics.csv"


def transformation():
    split_names = {"all": "Full", "high_level": "G0", "low_level": "G1"}
    rows = []
    for block in BLOCKS:
        for seed in range(3):
            for arm in ("Spatial", "Baseline"):
                d = pd.read_csv(transformation_paths(block, seed, arm))
                q = (d[d["transform"].isin(["scale_0.5", "scale_2.0"])]
                       .groupby(["transform", "split"], as_index=False)
                       ["spatial_corr_correspondence"].mean())
                for r in q.itertuples(index=False):
                    rows.append(dict(block=block, seed=seed, arm=arm,
                                     group=split_names[r.split], transform=r.transform,
                                     score=r.spatial_corr_correspondence))
    d = pd.DataFrame(rows)
    d = (d.groupby(["block", "arm", "group", "transform"], as_index=False)
          .score.median().rename(columns={"score": "value"}))
    for transform, title, filename in [
        ("scale_0.5", "Zoom-out invariance (scale 0.5)", "zoom_out_absolute_levels_median.png"),
        ("scale_2.0", "Zoom-in invariance (scale 2.0)", "zoom_in_absolute_levels_median.png"),
    ]:
        plot_panels(d[d["transform"] == transform], title,
                    "Corresponding-patch cosine", filename)


if __name__ == "__main__":
    segmentation()
    transformation()
