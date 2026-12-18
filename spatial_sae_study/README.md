# Spatial SAE study

Code and final three-seed results for grouped Matryoshka sparse autoencoders
trained on frozen DINOv2 patch representations. The Spatial SAE adds a local
contrastive objective to the reconstruction and Matryoshka losses; the matched
baseline uses the same architecture and training pipeline with zero spatial
loss weight.

The main models use a 16,384-feature dictionary on a 16×16 patch grid. The
first Matryoshka group (`G0`, 3,276 features) is trained as the reconstruction
prefix; `G1` contains the remaining features.

## Formal training configuration

The defaults in `training/new_spatial_train.py` reproduce the final checkpoint
suite. They were audited against all 42 stored `run_args.json` files (seven
blocks, two arms, and three seeds).

| Hyperparameter | Formal value |
|---|---:|
| Backbone | Frozen DINOv2 ViT-B/14, post-LayerNorm patch tokens |
| Input / patch grid | 224 x 224 / 16 x 16 |
| Activation / dictionary size | 768 / 16,384 |
| Matryoshka groups | 20% (`G0`) / 80% (`G1`) |
| DINOv2 blocks | 0, 2, 4, 6, 8, 10, 11 |
| Training seeds | 0, 1, 2 |
| Training steps | 50,000 |
| BatchTopK | 32 |
| Images / pairs per image / pair batch | 8 / 64 / 512 |
| Patch neighborhood | 8-connected |
| Learning rate | 2e-4 (automatic value for dictionary size 16,384) |
| Optimizer | Adam, betas=(0.9, 0.999) |
| Warmup | 1,000 steps |
| AuxK coefficient | 1/32 |
| Contrastive normalization | L2-normalized `G0` codes |
| Contrastive multiplier (`temp_alpha`) | 100 |
| Contrastive arm weight | Spatial: 1; baseline: 0 |
| Neighbor reconstruction | Disabled |
| Training data | 100,000-image, 200-class ImageNet-derived parquet |

The production launchers explicitly passed `--steps 50000 --temp_alpha 100`.
The earlier public defaults of 10,000 steps, 65,536 features, four equal
groups, and `temp_alpha=0.1` were exploratory and did not describe the final
models.

Example matched pair (repeat for all blocks and seeds):

```bash
python training/new_spatial_train.py --data_path IMAGENET_TRAIN.parquet \
  --dino_repo_path DINOV2_REPO --dino_block 0 --seed 0 \
  --contrastive_weight 1 --save_dir results/block0_spatial_s0

python training/new_spatial_train.py --data_path IMAGENET_TRAIN.parquet \
  --dino_repo_path DINOV2_REPO --dino_block 0 --seed 0 \
  --contrastive_weight 0 --save_dir results/block0_baseline_s0
```

## Final downstream results

All comparisons pair Spatial and baseline checkpoints within each of three
training seeds and cover DINOv2 blocks 0, 2, 4, 6, 8, 10, and 11. Each plotted
point is the mean of the three paired seed differences; the summary CSVs retain
the seed standard deviations and p-values, while the figures omit error bars.

### ADE20K segmentation

At block 0, Spatial SAE improves:

- same-vs-different object patch separation from **0.184 to 0.284**
  (**+0.100 absolute; +55% relative**), and
- same-object neighbor precision@5 from **0.742 to 0.802**
  (**+0.061 absolute; +8% relative**).

Full-code and G0 curves are nearly identical, while G1 alone has substantially
lower absolute performance and no stable Spatial advantage. The segmentation
gain is therefore localized almost entirely to G0 and is strongest in early
layers.

### Transformation invariance

At block 0, G0 improves:

- zoom-out invariance from **0.163 to 0.202**
  (**+0.039 absolute; +24% relative**), and
- zoom-in invariance from **0.100 to 0.139**
  (**+0.039 absolute; +39% relative**).

The effect is again strongest in early layers and G0. It does not generalize to
rotation or horizontal flipping, for which the Spatial SAE is equal or worse.

Final figures (absolute Spatial and Baseline levels; median across three seeds):

| Task family | Figure |
|---|---|
| Segmentation alignment + same-object precision@5 | [`segmentation_tasks_absolute_levels_median.png`](figures/downstream_3seed/final/segmentation_tasks_absolute_levels_median.png) |
| Zoom-out + zoom-in invariance | [`transformation_tasks_absolute_levels_median.png`](figures/downstream_3seed/final/transformation_tasks_absolute_levels_median.png) |

The exact paired-seed values and p-values are committed under `results/`.
Relative percentages are calculated as `(Spatial − Baseline) / |Baseline|`.
No multiple-comparison correction is applied; the three-seed uncertainty and
complete blockwise curves should accompany individual p-values.

## No-PCA anchor-patch visualization

`visualization/anchor_group_similarity_no_pca.py` reproduces the qualitative
ADE20K analysis used in the write-up. For each image, it selects the largest
valid ground-truth instance and uses the patch nearest its geometric center as
an activation-independent anchor. It then directly computes anchor-to-patch
cosine similarity from the original SAE codes (no PCA) for Full, G0, and G1.
Spatial and Baseline panels share a fixed cosine range of `[0, 1]`.

Example using the two retained examples from the 12-image pool:

```bash
python spatial_sae_study/visualization/anchor_group_similarity_no_pca.py \
  --block 0 --n 12 --keep-rows 2 3 \
  --checkpoint-root /path/to/T-SAE-Spatial-checkpoints \
  --out spatial_sae_study/figures/anchor_group_similarity_no_pca/block0.png
```

Final panels for blocks 0, 2, 4, 6, 8, 10, and 11 are stored in
`figures/anchor_group_similarity_no_pca/`.

## Directory map

### `training/`

- `new_spatial_train.py`: main DINOv2 Matryoshka SAE training entry point.
- `train_multiscale_spatial_independent_subsae.py`: multiscale/independent-group
  variant.
- `temporal_sequence_top_k.py`: grouped TopK SAE implementation.

### `downstream_tasks/`

- `segmentation_groups_eval.py`: final Full/G0/G1 ADE20K segment-alignment,
  precision@5, and label-propagation evaluation for paired Spatial/baseline
  checkpoints.
- `aggregate_segmentation_groups.py`: paired three-seed aggregation of the 21
  block/seed evaluation cells.
- `transformation_invariance.py`: Full/G0/G1 rotation, flip, crop, zoom-in, and
  zoom-out invariance evaluation.
- `segment_alignment.py`: ADE20K instance-mask construction and alignment
  metrics used by `segmentation_groups_eval.py`.
- `two_view_correspondence.py`: cross-view patch-localization analysis.
- `code_smoothness_same_vs_across.py`, `code_smoothness_batch_random.py`, and
  `code_contrastive_direct_eval.py`: direct spatial-code controls.
  The formal relative-local-similarity result uses horizontal/vertical adjacent
  patch pairs and a random-patch control sampled strictly from other images in
  the same eight-image batch (`--cross_image_only`).

### `mechanistic_analysis/`

Channel energy, low-rank participation, G0 routing, reconstruction quality,
PCA structure, and channel-whitening analyses. The multiblock scripts cover the
same seven DINOv2 blocks as the final downstream evaluation.

### `synthetic/`

Controlled smooth/rough factor generators, paired SAE training, recovery and
routing analyses, plus energy/low-rank shortcut interventions.

### `figures/` and `results/`

- `figures/downstream_3seed/final/`: the two final paired-panel downstream figures.
- `figures/plot_downstream_absolute_levels_median.py`: regenerates the final
  figures from the three checkpoint-level seed scores.
- `results/`: three-seed summaries used by the plotting script.
- `figures/anchor_group_similarity_no_pca/`: final two-example Full/G0/G1
  anchor-similarity panels for all seven trained blocks.
- Other figure folders contain still-relevant smoothness and direct-objective
  controls; obsolete groupwise plotting code and the historical archive zip
  were removed.

### `slurm/` and `utils/`

SLURM launchers and shared checkpoint-specific preprocessing/reproducibility
helpers. Cluster paths in historical launchers are retained for provenance and
must be adapted on another system.

## Environment

Principal dependencies are PyTorch, torchvision, NumPy, pandas, SciPy,
scikit-learn, Pillow, Hugging Face `datasets`, and DINOv2 dependencies.
Checkpoints and datasets are not committed.

## Statistical conventions

- Spatial and baseline checkpoints are paired by training seed and evaluated on
  identical images and patch-label draws.
- Seed-level tests (`n=3`) measure reproducibility across training runs.
- Item-level paired tests, when present in raw outputs, measure reliability for
  one checkpoint pair and are not substituted for seed uncertainty.
- Positive plotted values always mean Spatial minus baseline.
