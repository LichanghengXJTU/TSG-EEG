# Ablation Study 2: Reconstruction Training Objectives (Tri-Loss vs. Condition-NCE-Only)

Corresponds to **Section 4.2 (Table 5) and Appendix D (Figure 5)** of the TSG-EEG manuscript.

## Overview

TSG-EEG trains its image-free $U$-interaction grid, depth-wise $R$-decoders, base posterior $P^0$, and $1,280 \to 1,024$ conditioning head using three complementary objectives (`tsg_eeg_g63_main`):

1. **Condition InfoNCE** $\mathcal{L}_{\mathrm{sym}}(\mathbf{S}^z)$: Aligns normalized EEG conditions $\widehat{\mathbf{z}}^b$ against frozen HIVE-H14 image conditions $\widehat{\mathbf{z}}^I$.
2. **Auxiliary Five-Depth Cell InfoNCE** $\mathcal{L}_{\mathrm{sym}}(\mathbf{S}^{\mathrm{cell}})$: Directly supervises intermediate depth predictions $\mathbf{r}_{iq\ell}$ and posterior weights $P^0_{iq\ell}$ against five-depth OpenCLIP ViT-H/14 spatial PCA targets $\mathbf{y}_{j\ell}$, preventing 25-cell routing collapse.
3. **Unnormalized Condition MSE** $\frac{\alpha}{1024 B}\sum_i \lVert \mathbf{z}_i^b - \mathbf{z}_i^I \rVert_2^2$: Calibrates radial coordinate magnitudes prior to the frozen diffusion adapter and IP-Adapter.

The ablated **`TSG-EEG (NCE only)`** control (`tsg_eeg_g63_control`) keeps the exact same network architecture and inference path while removing both Cell NCE and Condition MSE. Across all ten subjects (`Mean Sub01--10`), full tri-loss supervision improves **all ten** low-level and high-level reconstruction metrics over `TSG-EEG (NCE only)` (e.g., PixCorr `0.170 -> 0.187`, SSIM `0.329 -> 0.339`, AlexNet(2) `0.816 -> 0.834`, CLIP 2-way `0.793 -> 0.815`, CLIP 200-way rank `42.230 -> 37.835`).

## Contents

- `configs/objective_ablation_routes.json`: Route definitions mapping `tsg_eeg_g63_main` (Full 3-Loss), `tsg_eeg_g63_control` (NCE-only), and Condition-NCE baseline controls.
- `compare_objectives.py`: Script computing subject-paired differences and 95% confidence intervals between full and NCE-only training regimes.
- `results/`:
  - `table5_objective_ablation_summary.csv`: Complete 10-metric comparison across `Mean Sub01--10` and `Sub08` (Manuscript Table 5).
  - `objective_ablation_cells.csv`: Per-subject, per-seed reconstruction metrics across `mean80`, `mean4`, and `shuffle_mean80` aggregations.
  - `paired_summary.json`: Subject-paired effect sizes and 95% $t$-intervals across metrics.
  - `fig_recon_ablation_architecture.pdf`: Vector diagram of the ablated `TSG-EEG (NCE only)` training graph (Manuscript Fig. 5).
