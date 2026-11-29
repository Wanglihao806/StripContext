# StripContext

Research materials for **StripContext: Fusing Local and Directional Context for Surface Defect Segmentation**. StripContext projects the E3 decoder input of FastSDNet into a shared low-dimensional space, combines local and axis-wise depthwise filtering, and adds a zero-initialized residual update. The backbone, decoder and four-head objective are retained.

Research materials for the five-method, five-dataset manuscript revision v11, dated 29 November 2026. The implementation and saved measurements come from public snapshot [`1c07b25`](https://github.com/Wanglihao806/StripContext/tree/1c07b25482484a7ac1698f923c607a77bea7e51e). Revision v11 updates the manuscript aggregation to all six completed DeepCrack pairs; no training or test measurements were rerun.

## Recompute the manuscript tables

Python 3.12 and the standard library suffice; no images, checkpoints, GPU or training are needed:

```bash
python tables.py --output generated
```

The outputs are `table1.csv` through `table9.csv` and `paired_differences.csv`. Ratios are stored on a 0–1 scale in `results/per_seed.csv` and converted to percentages in the tables. Standard deviations use the sample denominator n−1. Paired differences match seeds before aggregation. Missing normal-image metrics are undefined, not zero.

| Tables | Study and statistical unit |
| --- | --- |
| 1 | Five fixed dataset partitions and input resolutions |
| 2–3 | FastSDNet, SPM, CA, ECA and StripContext on four shared KSDD2 seeds |
| 4–5 | Six branch configurations on five shared KSDD2 seeds |
| 6 | Five placements on three shared KSDD2 seeds |
| 7–8 | FastSDNet and StripContext: six DeepCrack pairs; three pairs each for KSDD1, MSD and corrected AITEX |
| 9 | Full-network parameters, convolution-only MACs and measured four-head forward cost |

The historical identifier `main4` denotes four seeds, not four methods. Its shared KSDD2 seeds are 1261985776, 1927119363, 42 and 2026, reused retrospectively from earlier baseline and StripContext runs. All three corrected AITEX pairs (295510014, 1747911317 and 1159464494) are reported.

**DeepCrack reporting scope.** Tables 7–8 include **all six completed paired runs**, with seeds 295510014, 1159464494, 1308209787, 1567314912, 1606310458 and 1747911317. The active study is `DeepCrack_all6` in [`results/per_seed.csv`](results/per_seed.csv). A standalone [six-pair CSV](results/deepcrack_all6.csv), [summary](results/deepcrack_all6_summary.json) and [readable results table](results/DeepCrack_all6.html) are also provided. The older `DeepCrack` group is a legacy reporting group and is not used in the v11 tables.

Historical and manuscript groups are kept separate and may reuse runs; do not combine them as independent observations. The results are descriptive; test feedback informed model exploration and reporting choices.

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

## Implementation and verification scope

- `models.py`: baseline, full StripContext, SPM, CA, ECA, internal branches and placements. ECA imports the author's kernel-size-3 layer without modification. Initial shared backbone values and isolated module RNG handling follow the recorded experiments.
- `numeric.py`, `experiment.py`: loss, minibatch construction, training and evaluation.
- `splits/`: fixed paths, image/mask checksums, source audits and preparation manifests.
- `results/per_seed.csv`: archived results, with group labels separating primary, ablation, additional-dataset and historical analyses.
- `results/figure3_cases.csv`, `figure4_cases.csv`: seed, common crop, full-image/tile TP, FP, FN and IoU for the **post hoc** illustrations. Right/bottom crop coordinates are exclusive. The displayed masks were verified against saved predictions, not newly inferred.
- `results/forward_timings.json`: all 50 blocks from the five-method measurement on 29 November 2026 (five balanced orders at each of two batch sizes; 26,000 total forwards, no optimizer updates). The earlier four-method session remains in `results/efficiency_archive/`. Baseline, CA and StripContext failed the batch-one latency-variation check; all batch-16 configurations passed. Individual latency samples and grouped throughput are retained. All heads are included. Timing excludes image I/O, preprocessing, transfer and prediction decoding; it is not end-to-end latency. Convolutional MACs include Conv1d and Conv2d only, not all FLOPs.
- `verification/`: current v11 table, layout and six-pair scope checks; earlier manuscript checks are preserved in `verification/history_v9/`. Model, preparation and timing checks below were inherited from the earlier release and were not rerun for v11. Exact initial state, RNG and four-head CPU outputs were verified for the five methods at one seed and ECA at the other three seeds (16 small-input forwards, no training). Data preparation was checked on 7 DeepCrack and 10 AITEX samples. These checks validate packaging, not independent recovery of full-training scores.
- `third_party/`: author sources, revisions and license notices for Fast-SDNet, SPNet, Coordinate Attention and ECA-Net. No new blanket license is assigned to upstream code.

No new training or held-out evaluation is launched by table generation, data preparation or opening this repository. Review the dataset and model arguments before starting a new experiment.
