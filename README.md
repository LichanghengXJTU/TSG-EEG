# TSG-EEG: Temporal-Semantic Granularity Alignment for EEG-to-Image Retrieval and Reconstruction

Official code, configurations, ablation suites, baseline comparison adapters, reference experimental results, and LaTeX manuscript for **TSG-EEG** (*Temporal-Semantic Granularity Contrastive Learning*), a unified framework for zero-shot EEG-to-image retrieval and image-free visual reconstruction on **THINGS-EEG2**.

## Highlights

- **Temporal-Depth Correspondence Grid:** Partitions post-onset EEG signals into disjoint local temporal windows ($5 \times 200\text{ ms}$ default; $6 \times 6$ balanced granularity) and aligns them with multi-depth intermediate spatial patch representations of a frozen OpenCLIP ViT-H/14 vision encoder without enforcing rigid diagonal paths.
- **Unified Three-Component Importance Posterior:** Combines a global correspondence prior $\boldsymbol{\pi}$, stop-gradient sample-specific EEG evidence $\boldsymbol{\Lambda}$, and an out-of-fold gallery-conditioned LOSO calibration head $h$ that activates when $K_{\mathrm{src}} > 1$ and naturally reduces to unity in within-subject decoding ($K_{\mathrm{src}} = 1$).
- **Image-Free Reconstruction Conditioning:** Predicts a $5 \times 5$ interaction cell tensor $\mathbf{U}$ and depth-specific linear decoders ($R$-pathway) directly from test EEG, aligning to a frozen diffusion prior via joint **Condition InfoNCE + Five-Depth Cell InfoNCE + Unnormalized Condition MSE**.
- **Highlighted Performance Across 10 Subjects (5 Formal Seeds):**
  - **200-Way Zero-Shot Retrieval (Strict Protocol):** **91.0% Top-1 / 99.2% Top-5** within-subject (`+13.7` percentage points Top-1 over `HIVE-Release`) and **19.3% Top-1 / 45.7% Top-5** calibrated LOSO; **$6\times 6$ granularity** further reaches **92.9% Top-1 / 99.5% Top-5** within-subject and **19.7% Top-1 / 47.7% Top-5** LOSO.
  - **Zero-Shot Image Reconstruction:** Ranks **1st on 9 of 10 metrics** on the ten-subject mean (`SSIM 0.339`, `AlexNet(2) 0.834`, `AlexNet(5) 0.905`, `CLIP 0.815`, `CLIP Rank 37.835`) and **1st on all 10 metrics** on `Subject 08`.

## Repository Structure

```text
TSG-EEG/
├── manuscript/                        # Compiled PDF manuscript, LaTeX source, BibTeX & vector figures
├── src/tsgeeg/                        # Core TSG-EEG Python package
│   ├── data/                          # Raw THINGS-EEG2 63-ch preprocessing & session-wise MVNN whitening
│   ├── models/                        # SegmentEEGEncoder, N×N GridSpec, 3-part Posterior & CorrectionHead
│   ├── retrieval/                     # Stage A/B/C training, OOF teachers, nested HPO & 200-way evaluation
│   ├── reconstruction/                # Image-free TSGBrain (U-grid & R-decoders), 3-loss training & evaluation
│   └── runtime/                       # Path configuration, external asset SHA checks & table aggregation
├── baselines/                         # Standalone HIVE & ViEEG baseline adapters, upstream references & results
│   ├── tsgeeg_baselines/              # Unified baseline runner, protocol hooks & 17-ch HIVE reproduction
│   ├── hive_reference/                # Upstream HIVE model reference source
│   ├── vieeg_reference/               # Upstream ViEEG model reference source
│   ├── configs/ & third_party/        # All 24 retrieval baseline configs, HIVE repro config & commit locks
│   └── results/                       # Complete HIVE & ViEEG per-subject/seed retrieval & reconstruction CSVs
├── ablations/                         # Dedicated folders for the two manuscript ablation studies
│   ├── grid_granularity/              # Sec. 4.1: 3×3, 4×4, 5×5, 6×6, 10×10 grid configs, posterior stats & plots
│   └── reconstruction_objectives/     # Sec. 4.2: Tri-Loss vs. Condition-NCE-Only configs, scripts & paired stats
├── results/                           # Summary tables, 10-subject × 5-seed CSVs & Subject 08 reconstructions
│   ├── summary/                       # CSV tables matching Manuscript Tables 1–8
│   ├── per_subject_seed/              # Full cell-level numeric tables & SHA-256 verification manifest
│   └── sub08_reconstructions/         # 6-stimulus cross-method comparison + 24 TSG-EEG samples + 200-stimulus CSV
├── configs/                           # Retrieval, reconstruction & locked development-selected HPO configs
├── assets/                            # SHA-256 manifests for external EEG datasets, visual caches & priors
├── docs/                              # Detailed guides on data prep, methodology, retrieval & reconstruction
├── examples/                          # Minimal synthetic smoke & Subject 08 reproduction examples
└── tests/                             # Unit, protocol, regression, baseline & reconstruction test suites
```

## Installation

Training and GPU inference target Python 3.10+ with PyTorch and CUDA. Install the pinned retrieval or reconstruction environment and install the package in editable mode:

```bash
# Retrieval environment
python -m pip install -r requirements/retrieval.lock.txt
python -m pip install --no-deps -e .

# Or reconstruction environment (recommended in a separate virtual environment)
python -m pip install -r requirements/reconstruction.lock.txt
python -m pip install --no-deps -e .
```

For lightweight CPU verification, synthetic smoke tests, and recomputing summary tables from the per-subject/per-seed result cells:

```bash
python -m pip install -e '.[test,data]'
python -m pytest -q
tsgeeg retrieval smoke --output outputs/cpu-smoke
tsgeeg report --reference-dir results/per_subject_seed --output outputs/recomputed-tables
```

## External Datasets & Pretrained Priors

To keep this repository lightweight without GitHub LFS or release archives, raw THINGS-EEG2 recordings, stimulus images, pretrained OpenCLIP / BiRefNet weights, and frozen SDXL-Turbo / HIVE diffusion priors are **not** bundled. Their exact directory layout and SHA-256 digests are specified in `assets/manifest.json` and [docs/data.md](docs/data.md).

1. Copy `configs/paths.example.json` to `configs/paths.local.json` and set `DATA_ROOT`, `ASSET_ROOT`, `OUTPUT_ROOT`, and `SOURCE_ROOT`.
2. Verify external assets before launching full runs:
   ```bash
   export TSGEEG_PATHS_FILE="$PWD/configs/paths.local.json"
   tsgeeg assets check --paths configs/paths.local.json --group retrieval
   ```

## Reproducing Retrieval & Reconstruction

### 1. Zero-Shot Retrieval (`5×5` Default & Grid Ablations)

```bash
# Prepare pinned OpenCLIP ViT-H/14 visual checkpoint and multi-depth PCA banks
tsgeeg retrieval prepare-checkpoint --config configs/retrieval/prepare_checkpoint.json --download
tsgeeg visual prepare --config configs/retrieval/prepare_visual.json

# Train and evaluate within-subject retrieval (e.g., Subject 08, seed 2025)
tsgeeg retrieval plan --config configs/retrieval/partial_sub08_within.json
tsgeeg retrieval train --config configs/retrieval/partial_sub08_within.json
tsgeeg retrieval evaluate --config configs/retrieval/partial_sub08_within.json

# Run temporal-depth grid granularity ablations (3×3, 4×4, 6×6, 10×10)
tsgeeg retrieval train --config ablations/grid_granularity/configs/grid-6.json
```

### 2. Zero-Shot Image Reconstruction

```bash
# Prepare canonical 63-ch reconstruction splits, train tri-loss TSG-EEG, generate & evaluate
python -m tsgeeg.reconstruction prepare --config configs/reconstruction/unified.json --subjects 8
python -m tsgeeg.reconstruction train --config configs/reconstruction/unified.json --route tsg_eeg_g63_main --subject 8 --phase formal --seed 2025
python -m tsgeeg.reconstruction generate --config configs/reconstruction/unified.json --route tsg_eeg_g63_main --subject 8 --phase formal --seed 2025 --aggregation mean80
python -m tsgeeg.reconstruction evaluate --config configs/reconstruction/unified.json --route tsg_eeg_g63_main --subject 8 --phase formal --seed 2025 --aggregation mean80
```

### 3. Baselines & Manuscript Compilation

- **HIVE & ViEEG Baselines:** See [baselines/README.md](baselines/README.md) and [baselines/PROTOCOLS_AND_USAGE.md](baselines/PROTOCOLS_AND_USAGE.md).
- **Ablation Studies:** See [ablations/grid_granularity/README.md](ablations/grid_granularity/README.md) and [ablations/reconstruction_objectives/README.md](ablations/reconstruction_objectives/README.md).
- **Manuscript:** Compiled PDF (`manuscript/main.pdf`) and full LaTeX source (`manuscript/main.tex`, rebuildable via `./manuscript/compile.sh`).
