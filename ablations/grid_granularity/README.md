# Ablation Study 1: Granularity of Temporal-Depth Interaction Grids

Corresponds to **Section 4.1 (Table 4 & Figure 3)** of the TSG-EEG manuscript.

## Overview

To evaluate how temporal-semantic partitioning resolution affects 200-way zero-shot retrieval and whether a shallow-to-deep neural-visual progression emerges across scales, TSG-EEG is evaluated across five $N \times N$ grid granularities ($N \in \{3, 4, 5, 6, 10\}$, $N^2 \in \{9, 16, 25, 36, 100\}$ cells) over the $[0, 1000)\text{ ms}$ post-onset interval and frozen OpenCLIP ViT-H/14 hierarchy. All non-$5\times 5$ grids transfer the locked $5\times 5$ development-selected hyperparameters (`configs/selected/retrieval_5x5.json`) without additional per-grid hyperparameter tuning.

| Grid ($N^2$) | EEG Window Boundaries (ms) | CLIP ViT-H/14 Blocks | Within Top-1 / Top-5 (%) | Calibrated LOSO Top-1 / Top-5 (%) |
|---|---|---|---|---|
| `3x3` (9) | `0, 200, 600, 1000` | `6, 16, 32` | 93.0 / **99.7** | 18.3 / 44.6 |
| `4x4` (16) | `0, 200, 400, 600, 1000` | `6, 11, 16, 32` | **93.3** / 99.6 | 18.8 / 45.6 |
| `5x5` (25, default) | `0, 200, 400, 600, 800, 1000` | `6, 11, 16, 24, 32` | 91.0 / 99.2 | 19.3 / 45.7 |
| **`6x6` (36, balanced)** | `0, 100, 200, 400, 600, 800, 1000` | `3, 6, 11, 16, 24, 32` | 92.9 / 99.5 | 19.7 / 47.7 |
| `10x10` (100) | Uniform `100 ms` steps (`0..1000`) | `3, 6, 9, 11, 14, 16, 20, 24, 28, 32` | 90.3 / 99.0 | **20.5** / **48.8** |

## Contents

- `configs/grid-{3,4,5,6,10}.json`: Exact execution recipes for each grid resolution (run via `tsgeeg retrieval train --config ...`). Grid definitions live in `src/tsgeeg/models/grid.py`.
- `plot_grid_ablation.py`: Script to plot grid-granularity performance curves from the per-seed reference cells.
- `results/`:
  - `table4_grid_ablation_strict.csv`: Main-text Table 4 summary with 95% crossed bootstrap confidence intervals.
  - `grid_ablation_cells.csv`: Complete 1,500-row per-subject, per-seed retrieval metrics (`5 grids × 6 selectors × 10 subjects × 5 seeds`).
  - `grid_ablation_all_protocols_summary.csv`: Aggregated means and bootstrap CIs across Strict, NeuroBridge-style, and EEGiT-style selectors.
  - `paired_differences_vs_5x5.csv`: Paired differences relative to the default $5\times 5$ grid.
  - `model_geometry.csv`: Exact window slices, CLIP layer indices, PCA seeds, and parameter counts per grid.
  - `posterior_per_cell.csv`: Learned $P^0$ and $P$ posterior entropy, effective-cell fraction, and early ($\le 200\text{ ms}$) mass statistics.
  - `fig_grid_ablation_heatmap.pdf`: Vector heatmap of relative cell mass $N^2 P_{q\ell}$ across all five grids (Manuscript Fig. 3).
