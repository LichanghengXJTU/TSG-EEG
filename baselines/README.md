# Baseline Implementations & Comparative Results (HIVE & ViEEG)

This directory isolates all baseline comparison adapters, configurations, upstream reference code, source hash locks, and baseline-specific numerical outputs outside `src/tsgeeg`.

## Compared Baselines

| Baseline Variant | Task Scope | EEG Montage | Visual Supervision / Conditioning |
|---|---|---|---|
| `HIVE-Paper` | Retrieval | 17 posterior channels | OpenAI CLIP RN50 (1024-D) + ViT-B/32 (512-D) + SDXL VAE (1024-D) |
| `HIVE-Release` | Retrieval | 17 posterior channels | SynCLR (768-D) + ViT-B/32 (512-D) + SDXL VAE (1024-D) |
| `HIVE-H14` / `HIVE-RN50` | Reconstruction | 63 / 17 channels | Unified 63-ch & 17-ch HIVE conditioning with frozen HIVE diffusion priors |
| `HIVE-Repro.` | Reconstruction | 17 posterior channels | Independent reproduction of the official HIVE pipeline with author feature caches |
| `ViEEG-Paper` | Retrieval & Recon. | 63 channels | Three-head cross-attention over BiRefNet contour mask, foreground & raw H/14 views (`lr=2e-3`) |
| `ViEEG-Release` | Retrieval & Recon. | 63 channels | Released single-head configuration and RGB view conversion (`lr=2e-4`) |

> **Note on Evaluation Protocols:** `Strict` (main text Table 1), `NeuroBridge-Style (NB)` (Appendix Table 7), and `EEGiT-Style` (Appendix Table 8) denote checkpoint/hyperparameter selection protocols applied consistently across TSG-EEG, HIVE, and ViEEG trajectories rather than additional encoder rows.

## Directory Layout

- `tsgeeg_baselines/`: Unified baseline training/evaluation runner, protocol selection hooks, and the 17-channel HIVE reconstruction reproduction (`python -m tsgeeg baseline ...`).
- `hive_reference/`: Reference upstream HIVE source modules (`BrainCLIPModel` & prior utilities).
- `vieeg_reference/`: Reference upstream ViEEG source modules (`ViEEG` encoder, view segmentation & metrics) with original license.
- `configs/`: All 24 retrieval baseline configuration recipes (`hive_*.json`, `vieeg_*.json`), `published_epochs.json`, and `hive_reproduction.json`.
- `third_party/`: Upstream Git commit and SHA-256 file locks (`locks/*.json`) and checkout verifier (`fetch.py`).
- `results/`:
  - `retrieval_baseline_cells.csv`: Per-subject, per-seed 200-way retrieval metrics across all four HIVE/ViEEG variants and six protocol selectors (1,200 cells).
  - `reconstruction_baseline_cells.csv`: Per-subject, per-seed reconstruction metrics across HIVE and ViEEG routes.
  - `hive_reproduction_data.json`: Reference asset hashes for the 17-channel HIVE reproduction.
- `PROTOCOLS_AND_USAGE.md`: Detailed preparation, tuning, training, and evaluation commands for all baselines.
