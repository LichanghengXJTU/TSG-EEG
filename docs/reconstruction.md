# Reconstruction

This module contains the executed 5 × 5 TSG-EEG reconstruction method, nine accompanying routes, and the independent HIVE reproduction recipe used in the comparison table. It includes raw preprocessing, development selection, fresh formal training, EEG-only generation, evaluation, and statistical aggregation. It does not train a diffusion prior. Frozen priors, image models, author feature caches, and EEG must be supplied separately; their identities are listed under `assets/`.

## Scientific contract

TSG-EEG receives FP32 EEG `[batch,63,250]`. Five 200 ms windows share the local encoder. Five stage adapters, five depth adapters, raw decoders, and a global 25-cell EEG-only gate produce five 256D depth representations. A `Linear(1280,1024)` followed by affine `LayerNorm(eps=1e-6)` predicts the frozen HIVE-H14 pre-adapter condition. The gate input uses stop-gradient; both condition and correspondence objectives still update the encoder through their prediction paths. This reconstruction encoder starts from random initialization; it does not load a retrieval checkpoint or use candidate images during generation.

The main TSG-EEG loss is symmetric condition NCE + cell NCE + α raw pre-adapter MSE, with α in `{0,.1,1}` and LR `5e-4`. Its common-NCE control drops the cell/MSE losses and uses the common training recipe. The two HIVE priors each run with G63 and G17. ViEEG-paper and ViEEG-release each run native and common-NCE objectives. `configs/reconstruction/protocol.json` records all ten routes, precision, optimizers, LR grids, temperatures, and output aggregation rules. These are full-system and training-regime comparisons; changing the objective also changes native/common optimizer or precision settings.

Development uses 13,240 fit images, 1,650 validation images and 1,650 reserved images, split by concept with seed 2024. Each route has three configurations, two development seeds (2023/2024), and candidate epochs 1/2/5/10/20/40/60/80. Each candidate generates the complete 165-image validation panel twice. The selector requires all 48 evaluations, averages the two training seeds, then ranks by generated Top1, MRR, earlier epoch, and fixed configuration order. Formal training starts from fresh initialization on all 16,540 images. The cosine scheduler retains its 80-epoch horizon even when selection stops training earlier. Each image is used once per epoch; batches contain distinct concepts without fillers.

## Data and asset preparation

Copy `configs/paths.example.json` to a local paths file and set `TSGEEG_PATHS_FILE` to its absolute path. Supply the external repositories described by `baselines/third_party/locks/` and the content-bound assets in `assets/reconstruction.json`. `check-assets` only checks local existence; training and generation additionally verify content, shapes, row order, teacher identity, and relevant source code.

```bash
tsgeeg reconstruction prepare-evaluator --config configs/reconstruction/unified.json
tsgeeg reconstruction check-assets --config configs/reconstruction/unified.json
tsgeeg reconstruction prepare \
  --raw-root external/data/canonical/data/raw/nm000232 \
  --data-root external/data/reconstruction/prepared \
  --pca external/assets/visual/pca_development.npz --subjects 8
```

`prepare-evaluator` writes the local path map for offline evaluator loading, using the four fields shown in `configs/reconstruction/evaluator_cache.example.json`. This does not download or validate weights. Put AlexNet, Inception and EfficientNet checkpoints in `torch_checkpoints`, CLIP ViT-L/14 at `clip_checkpoint`, and the declared SwAV checkout/checkpoint at the remaining paths. Evaluation checks their content against the asset manifest. `check-assets` returns exit code 2 while inputs are missing.

Replace those example directories if the local path file differs. Preprocessing selects native trials with seed 20200220, epochs at 1000 Hz, includes time zero in the 201-point baseline, Fourier-resamples 1200→300 samples and crops samples 50:300. MVNN fits each session's training stimuli, including development validation stimuli, and never fits test EEG. G17 is selected before a separate covariance fit; slicing whitened G63 is not equivalent. Training is mean4; testing includes mean80 and twenty disjoint mean4 groups with one trial from each session. An optional `--reference-processed-root` enables independent waveform parity checks; it is not required to prepare raw data.

The fixed development PCA and raw five-depth features must match the declared hashes. Raw reconstruction targets retain magnitude; the normalized retrieval bank cannot substitute for them. The existing visual preparation commands can recreate feature inputs when the exact upstream model, images and preprocessing are available; a mismatch fails explicitly rather than silently replacing the feature space.

## Tuning and the representative refit

```bash
tsgeeg reconstruction tune --config configs/reconstruction/unified.json \
  --route tsg_eeg_g63_main --subject 8 --dry-run
tsgeeg reconstruction tune --config configs/reconstruction/unified.json \
  --route tsg_eeg_g63_main --subject 8
```

The second command performs the real six training runs and 48 generation/evaluation panels, then freezes selection. It requires one exposed CUDA GPU with BF16 support. The first command describes that workload and does not train or load weights.

For partial reproduction, the release includes the executed sub08 selection for all ten routes in `configs/selected/reconstruction_sub08.json`. It carries all 24 two-seed candidate aggregate scores and the selection rule. A formal refit independently recomputes the selector, records the selected-file SHA in the new output, and never requires another experiment's directory. This is a fixed-selected-configuration refit, not a claim that the local run repeated tuning.

```bash
tsgeeg reconstruction train --config configs/reconstruction/unified.json \
  --route tsg_eeg_g63_main --subject 8 --seed 2025
tsgeeg reconstruction generate --config configs/reconstruction/unified.json \
  --route tsg_eeg_g63_main --subject 8 --seed 2025 --aggregation mean80
tsgeeg reconstruction evaluate --config configs/reconstruction/unified.json \
  --generation-root outputs/reconstruction/formal/tsg_eeg_g63_main/sub-08/seed-2025/generation/mean80 \
  --golden
```

The representative model uses α=1, cell weight=1, LR `5e-4`, epoch 80. Other subjects can run their own `tune`; the packaged selected file only covers sub08. For a complete formal comparison, run seeds 2025–2029 and all routes, mean80, shuffle_mean80, and all 20 mean4 groups. Generation always keeps all ten repeats of all 200 stimuli. `report --subject 8` requires complete route/seed/aggregation data and the four oracle panels; it will not label a single-seed subset a complete subject report. Single-run metrics are already in the evaluator's `summary.json`. Generate each formal oracle with `generate --config ... --oracle-prior hive_h14 --phase formal` (and the other three prior names), then evaluate its output directory with the same evaluator. Oracle images are separate decoder diagnostics, never EEG reconstructions.

Generation calls the adapter once, then four 2048D IP tokens and the frozen Turbo decoder: 512 × 512, four Euler ancestral steps, empty prompt, CFG=0, IP scale=1, BF16. Noise is keyed by phase/image/repeat and shared across methods, subjects, training seeds, and EEG aggregation. The fixed RNG domain separator is preserved exactly. Resume checks model, optimizer, scheduler, RNG, input identity and source fingerprints. It rejects mismatched files instead of silently restarting.

The eight evaluator metrics preserve upstream formulas and image preprocessing. `--golden` compares against the unmodified upstream evaluator. CLIP Top1/Top5/MRR/mean rank use the same Pearson matrix with pessimistic ties; CLIP two-way is not 200-way Top1. Repeats are averaged first, then mean4 groups, then five seeds, with sample SD (`ddof=1`). Subject comparisons use equal subject weight and paired resampling over fixed-gallery observations.

## Independent HIVE reproduction

This is a separate executed recipe, not the unified HIVE route with another label. It uses author-preprocessed EEG, the author H14+B32+VAE caches, G17, a frozen teacher kept in training mode with dropout 0.1, and the original `BrainCLIPModel + Trainer`. It runs 25 epochs/425 updates with AdamW, LR `5e-4`, batch1024, ten warmup steps and a 25-epoch cosine horizon. There is no validation-based epoch selection. The input manifest pins author EEG revision, subject files, feature Parquet inputs and output feature arrays.

```bash
python -m tsgeeg_baselines.hive_reproduction prepare \
  --config configs/reconstruction/hive_reproduction.json --subject 8
python -m tsgeeg_baselines.hive_reproduction train \
  --config configs/reconstruction/hive_reproduction.json --subject 8 --seed 2025
python -m tsgeeg_baselines.hive_reproduction generate \
  --config configs/reconstruction/hive_reproduction.json --subject 8 --seed 2025
python -m tsgeeg_baselines.hive_reproduction evaluate \
  --config configs/reconstruction/hive_reproduction.json --subject 8 --seed 2025 --golden
```

`prepare` uses a data-only interpreter for the known NumPy records in the author `.pt` archive, preserves source-dtype `torch.mean` (including FP16 rounding), selects channels by name, then casts to FP32. It recreates missing author visual arrays from declared Parquet files in exact image order. Generation retains the executed continuous CUDA generator per training seed and batch of ten images per stimulus. This RNG contract deliberately differs from the unified protocol. The evaluator is the actual upstream evaluator, not a simplified substitute.

## Verification and limits

CPU tests cover window routing and gradients, frozen teachers, raw MSE, concept splits and sampling, montage covariance, checkpoint/RNG recovery, selector completeness and tie-breaks, generated checkpoint identity, noise keys, paired statistics, and author-EEG averaging. They use synthetic inputs where real assets are unavailable and do not establish scientific metric reproduction. Source tests require the test environment; real image generation additionally requires the pinned reconstruction GPU environment and all separately supplied assets. No pretrained weights or EEG/images are bundled with this repository.
