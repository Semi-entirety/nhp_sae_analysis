#!/usr/bin/env python
"""Plot absolute downstream levels using the median of three seed scores."""
from pathlib import Path
import glob

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve()
STUDY = HERE.parents[1]
WORKSPACE = HERE.parents[4]
SEG_ROOT = WORKSPACE / "artifacts" / "segmentation_groups"
HISTORICAL = Path("/n/holylfs06/LABS/kempner_fellow_binxuwang/Users/binxuwang/Projects/nhp_sae_analysis/results")
OUT = STUDY / "figures" / "downstream_3seed" / "final"
OUT.mkdir(parents=True, exist_ok=True)

BLOCKS = [0, 2, 4, 6, 8, 10, 11]
GROUPS = ["Full", "G0", "G1"]
GROUP_COLORS = {"Full": "#E07A28", "G0": "#2878B5", "G1": "#2E8B57"}
ARM_LINES = {
    "Spatial": dict(linestyle="-", marker="o"),
    "Baseline": dict(linestyle="--", marker="s"),
}


def plot_axis(ax, d, title, ylabel):
    """Put Full/G0/G1 and both SAE arms into one six-line axis."""
    for group in GROUPS:
        for arm in ("Spatial", "Baseline"):
            z = d[(d.group == group) & (d.arm == arm)].sort_values("block")
            ax.plot(z.block, z.value, color=GROUP_COLORS[group], lw=2, ms=5,
                    **ARM_LINES[arm])
    ax.set_xlabel("DINOv2 block")
    ax.set_ylabel(ylabel)
    ax.set_xticks(BLOCKS)
    ax.grid(alpha=.22)
    ax.set_title(title, fontweight="bold")


def plot_pair(specs, title, filename):
    """Place two related six-line tasks side-by-side with one shared legend."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))
    for ax, (d, panel_title, ylabel) in zip(axes, specs):
        plot_axis(ax, d, panel_title, ylabel)

    group_handles = [Line2D([0], [0], color=GROUP_COLORS[g], lw=2.5, label=g)
                     for g in GROUPS]
    arm_handles = [Line2D([0], [0], color="#555555", lw=2,
                          label=f"{a} SAE", **ARM_LINES[a])
                   for a in ("Spatial", "Baseline")]
    handles = group_handles + arm_handles
    fig.legend(handles=handles, ncol=5, loc="upper center",
               bbox_to_anchor=(0.5, 0.91), frameon=False,
               fontsize=10, handlelength=3.4, columnspacing=1.8)
    fig.suptitle(f"{title} — median across 3 seeds",
                 fontweight="bold", fontsize=15, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=2.6)
    path = OUT / filename
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(path)


def segmentation():
    files = glob.glob(str(SEG_ROOT / "b*_s*" / "segment_summary.csv"))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    specs = []
    for metric, title, ylabel in [
        ("gap", "ADE20K segmentation alignment",
         "Same-object minus different-object cosine"),
        ("prec5", "ADE20K same-object neighbor retrieval",
         "Precision@5"),
    ]:
        z = (d.groupby(["block", "arm", "group"], as_index=False)[metric]
               .median().rename(columns={metric: "value"}))
        specs.append((z, title, ylabel))
    plot_pair(specs, "ADE20K segmentation tasks",
              "segmentation_tasks_absolute_levels_median.png")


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
    specs = []
    for transform, title in [
        ("scale_0.5", "Zoom-out invariance (scale 0.5)"),
        ("scale_2.0", "Zoom-in invariance (scale 2.0)"),
    ]:
        specs.append((d[d["transform"] == transform], title,
                      "Corresponding-patch cosine"))
    plot_pair(specs, "Transformation invariance",
              "transformation_tasks_absolute_levels_median.png")


if __name__ == "__main__":
    segmentation()
    transformation()
