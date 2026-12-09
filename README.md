# StripContext

Research materials for **StripContext: Enhancing FastSDNet with Local and Directional Context Fusion for Surface Defect Segmentation**.

This package accompanies the **SIVP submission manuscript of 9 December 2026**, with 11 tables. StripContext combines local and directional responses in a shared low-dimensional residual path at the E3 decoder input of FastSDNet. The backbone, decoder and four-head objective are retained.

## Recompute all manuscript tables

Python 3.12 and the standard library are sufficient. No training, inference, images, checkpoints or GPU are needed:

```bash
python tables.py --output generated
```

Outputs `table1.csv` through `table11.csv` follow the **current manuscript numbering**. Ratios are converted to percentages; variability is the sample standard deviation (n−1). Paired differences match training seeds. Missing normal-image metrics are undefined, not zero.

| Table | Content | Repeated runs |
| --- | --- | --- |
| 1 | Fixed partitions and input resolutions | Five datasets |
| 2–3 | KSDD2 method comparison and errors | Four shared seeds |
| 4–5 | Branch ablations and errors | Five shared seeds |
| 6 | Decoder-input placement | Three shared seeds |
| 7 | Output-projection initialization | Four paired seeds |
| 8–9 | Dataset-specific segmentation and errors | Six DeepCrack pairs; three each for KSDD1, MSD and corrected AITEX |
| 10 | Area-stratified paired IoU and recall changes | Four KSDD2 pairs; six DeepCrack pairs; three otherwise |
| 11 | Model size and full four-head forward cost | Recorded hardware measurement |

The initialization table adds no new training runs in this release: it summarizes the completed four-seed experiment of 1 December 2026. `results/initialization/` contains saved counts and validation histories; `results/area/` contains saved subgroup counts and training-derived thresholds. `added_tables.py` recounts these statistics and exports per-seed initialization values, paired differences and first-20-epoch validation summaries.

Area groups use total foreground area per image (AITEX: tile), not connected defect size. Thresholds are training-derived Q25/Q75. Normal samples are separate. The original smallR definition is retained. Subgroup associations do not identify causal texture or morphology effects.

## Reporting scope and provenance

The main comparison uses seeds 1261985776, 1927119363, 42 and 2026, reused retrospectively from earlier baseline and StripContext runs. DeepCrack uses all six completed pairs in `DeepCrack_all6`; the older `DeepCrack` group is historical and excluded from the manuscript tables. Corrected AITEX uses all three recorded pairs. Groups may reuse runs and must not be pooled as independent observations. The findings are descriptive; test feedback informed earlier model exploration and reporting choices.

This update extends public snapshot [`82f3862`](https://github.com/Wanglihao806/StripContext/tree/82f386297722f5cd70f3a12c9c497df26918b344). Existing experimental measurements and data splits are preserved. Tables 7, 8 and 9 from that snapshot are now Tables 8, 9 and 11; initialization and area analysis are Tables 7 and 10. The additions were prepared with the v25 manuscript and are now checked against the 9 December submission. `verification/submission_20261209.json` records agreement for all 283 numeric cells in the 11 tables, and retains the submission source hash without distributing the manuscript.

The repository address remains `https://github.com/Wanglihao806/StripContext`. The older snapshot remains available for historical citations; use the commit containing this update when citing the complete 11-table package. No manuscript PDF, source manuscript, dataset images or trained weights are included in this update.

## Environment

Reference training used Python 3.12.7, PyTorch 2.9.1+cu128, NumPy 2.2.6 and Pillow 11.3.0 on an RTX 5060 Laptop GPU. Install in a fresh environment with NVIDIA CUDA-compatible hardware and BF16 support:

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Use `configs/recipe.json` and `configs/datasets.json` for exact training, augmentation, normalization and small-defect thresholds. All reported models train from scratch for 200 epochs with batch size 16, BF16 mixed precision, Adam, cosine decay, and the same four-head cross-entropy/Dice loss. Changing batch size, precision, preprocessing or model initialization creates a different experiment.

## Obtain and prepare data

Dataset source links and provenance are in `configs/data_sources.json`. Images and trained weights are **not** bundled. Observe each dataset publisher's access and use conditions. Split lists contain fixed assignments and SHA-256 hashes; do not generate a fresh split to reproduce these tables.

For KSDD2, KSDD1 and MSD, the data root is the parent of the image paths in `splits/<dataset>.csv`. KSDD2 contains `train/` and `test/`. MSD is the specified Kaggle mirror version, not a verified byte-identical copy of the original author archive. Empty mask paths for normal MSD images mean all-background targets. MSD overlap metrics use 213 defective test images; 20 further normal images supply false alarms.

DeepCrack and AITEX use prepared PNGs. Obtain the exact source release, then locate the directory corresponding to the suffix following `data/external/<release>/` in `splits/<dataset>_manifest.json`. The preparation utility reconstructs the fixed samples, verifies source and output hashes, and preserves group assignment, crop geometry and image order:

```bash
python prepare_data.py --dataset DeepCrack --source /path/to/DeepCrack-source --output data/DeepCrack
python prepare_data.py --dataset AITEX --source /path/to/AITEX-source --output data/AITEX
```

Use a new output directory. A hash mismatch stops preparation; do not ignore it. The optional `--check-first 2` performs a bounded check including positive and normal samples where present. The complete preparation is still required before training. Pillow 11.3.0 is required for matching prepared PNGs.

DeepCrack retains the official test set after removing 12 overlapping learning-pool images. All test images contain cracks, so normal-image FPR is undefined. Corrected AITEX splits source groups before 256×256 nonoverlapping tiling, retains partial edge tiles, removes the audited constant empty duplicates, and resizes retained tiles to 512×256. Its test unit is a tile: 24 defective and 672 normal tiles. The old contaminated AITEX experiment is not reported in this revision. KSDD1 is fold 0 only. SD900 files are retained as historical records, not as results in the current manuscript.

## Train and evaluate

Example matched pair (all paths relative to this repository):

```bash
python experiment.py train --dataset KSDD2 --data data/KSDD2 --model FastSDNet --seed 42 --output runs/base_42
python experiment.py train --dataset KSDD2 --data data/KSDD2 --model FSD_StripContext --seed 42 --output runs/strip_42
python experiment.py test --dataset KSDD2 --data data/KSDD2 --model FastSDNet --seed 42 --output runs/base_42
python experiment.py test --dataset KSDD2 --data data/KSDD2 --model FSD_StripContext --seed 42 --output runs/strip_42
```

To reproduce ECA, select `--model FSD_E3ECA` with the same seed and a separate new output directory. The other active datasets are `KSDD1`, `MSD`, `DeepCrack` and `AITEX`. The paper compares FastSDNet and FSD_StripContext on these datasets.

Complete the predefined model–seed training set before held-out testing. Each training command requires a fresh output directory, writes validation history, and saves the checkpoint with maximum pooled validation IoU (earlier epoch retained within 1e-8). Testing loads this checkpoint, uses main-head argmax without postprocessing, and saves `test.json` with per-image counts and aggregate metrics. This portable runner does not reproduce the original local queue supervisor, pauses or GPU-resource controller. Full retraining has not been independently rerun from this release; hardware and software can affect numerical agreement.


## Initialization ablation

`FSD_StripContextRandomInit` retains the original Conv2d initialization of the 16-input output projection, uniform on [−0.25, 0.25]. The full module defaults to zero initialization. Both constructors draw the same random values; only the final zero overwrite differs, so the other parameters, buffers and module RNG handling are preserved. Scientific settings and seeds are in `configs/initialization.json`.

Use the same commands under “Train and evaluate”, substituting `--model FSD_StripContextRandomInit` and a fresh output directory. The four seeds are 1261985776, 1927119363, 42 and 2026. Complete all predefined trainings and reviews before testing. Table generation does not execute these commands.

## Implementation and verification scope

- `models.py`: FastSDNet, full StripContext, the default-initialization ablation, SPM, CA, ECA, branches and placements. Existing variants retain their behavior.
- `experiment.py`, `numeric.py`: unchanged portable training, evaluation and loss implementations.
- `prepare_data.py`, `splits/`: fixed preparation, group assignments and hashes.
- `results/per_seed.csv`: archived primary, ablation, additional-dataset and historical results; `results/initialization/` and `results/area/` add the new study records.
- `results/figure3_cases.csv` and `figure4_cases.csv`: post hoc illustration provenance and full-image/tile pixel counts.
- `results/forward_timings.json`: five model-order groups for batch sizes 1 and 16. Batch-one stability criteria failed for FastSDNet, CA and StripContext; all batch-16 configurations passed. All four heads are included; timing excludes acquisition, preprocessing, transfers and output handling. Convolutional MACs are not total FLOPs.
- `verification/`: `submission_20261209.json` records the current 11-table check. Historical checks retain their version labels. The v25 model check compares CPU initial states; it does not retrain models or reproduce full-training scores.
- `third_party/`: unchanged author sources, revisions and license notices. No blanket license is assigned to upstream code.

Full retraining has not been independently rerun from this release. The supplied checks validate saved-result recomputation and packaging; numerical agreement in a new training run can depend on hardware and software.
