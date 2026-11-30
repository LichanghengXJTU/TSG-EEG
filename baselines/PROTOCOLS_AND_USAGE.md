# Retrieval comparisons

This release includes the four methods actually used in the comparison: HIVE-Paper, HIVE-Release, ViEEG-Paper and ViEEG-Release. EEGiT and NeuroBridge label selection protocols, not additional EEG encoders. Each run is one method, subject, selector and seed. No training budget is reduced for a partial reproduction.

| Method | Inputs | Native training |
|---|---|---|
| HIVE-Paper | 17 EEG channels; RN50 1024 + B32 512 + VAE 1024 | symmetric CLIP NCE; batch 1024; AdamW 5e-4; 25-epoch horizon; 10 warmup steps; CUDA bf16 |
| HIVE-Release | 17 EEG channels; SynCLR 768 + B32 512 + VAE 1024 | same native architecture/loss; zero warmup steps; 25-epoch horizon |
| ViEEG-Paper | 63 EEG channels; BiRefNet/H14 raw, foreground and mask features | one-way EEG-to-image CE; batch 1000; Adam 2e-3, betas (0.5,0.999); 3 heads; 80 within / 40 LOSO epochs; fp32 |
| ViEEG-Release | 63 EEG channels; released BiRefNet/H14 view processing | Adam 2e-4; 1 head; 80 epochs; other native settings retained |

HIVE loads `BrainCLIPModel` from an explicitly supplied, locked source checkout. The adapter retains the executed in-memory compatibility fix for the optional `subject_ids` argument. ViEEG imports only its model and utility modules, preserving its objective, temperature, visual branches and precision. The released ViEEG foreground handling discards alpha on conversion to RGB, so its foreground feature equals its raw-image feature; this behavior is preserved.

## Prepare inputs

Prepare at least one subject with `data prepare`. Place RN50/H14 visual-only checkpoints and the BiRefNet model under `$ASSET_ROOT/models/{openai/RN50_visual.pt,clip-h14/visual.pt,BiRefNet/}`. TSG-EEG and ViEEG share the same H14 checkpoint path. Obtain all twelve parquet shards (two per train/test branch) from `fakekungfu/Brain-HIVE_Visual_Embeddings` separately, placing them directly in `$ASSET_ROOT/hive-parquet`. Then:

```bash
python -m tsgeeg baseline prepare-visuals --data-root "$DATA_ROOT/canonical" --asset-root "$ASSET_ROOT" --parquet-root "$ASSET_ROOT/hive-parquet" --device cuda:0
```

The converter aligns every parquet branch with the canonical metadata IDs before concatenation. RN50 extraction and both ViEEG view-processing branches are provided. Existing native HIVE `.pt` banks can instead be placed under `$ASSET_ROOT/reuse/hive/` as `hive_refit_native.pt` and `hive_official_native.pt`, each containing `features` and `image_ids`; omit `--parquet-root` for that route. Without `--asset-root`, the fallback is `assets/` inside the dataset workspace. The source checkout and all pretrained weights remain external assets. Source locks in `baselines/third_party/locks/` verify Git revision and actual source-file hashes before training. `assets check --group baseline` checks the parquet preparation route, all four source checkouts and the three pretrained visual assets; the converter then checks exact shard counts, dimensions and canonical image coverage.

## Tune, train and evaluate

`strict_within` and `strict_loso` tune with seed 2024 on the concept-disjoint development split. HIVE maximizes development Top-1; ViEEG minimizes native validation loss. Ties choose the earlier epoch. Formal seeds 2025–2029 refit on all 16,540 images. A selected epoch stays on the original 25/40/80-epoch learning-rate trajectory.

```bash
python -m tsgeeg baseline tune --data-root "$DATA_ROOT/canonical" --source-root "$SOURCE_ROOT/hive" --source-lock baselines/third_party/locks/hive.json --method hive_release_synclr_b32_vae_g17 --selector strict_within --subject 8 --output "$OUTPUT_ROOT/baseline-tuning"
python -m tsgeeg baseline train --config baselines/configs/hive_strict_within.json
```

The provided Strict training configs use `published_epochs.json`, containing the executed four-method, ten-subject within/LOSO epoch choices. They support a single-cell refit without repeating tuning and record `selection_origin=published`. To use a new development selection, pass `--selection PATH/selection.json` and use a config without `recipe`; exactly one is required. Selection artifacts bind data hashes, source revisions and implementation hashes.

`nb_intra` and `nb_inter` train every native epoch and select the minimum official-test contrastive loss, then higher Top-1, then earlier epoch. The exact pinned NeuroBridge loss/retrieval functions are called. HIVE uses its learned-temperature logits; ViEEG uses temperature-scaled logits for selection and unscaled cosine for ranking.

`eegit_intra` applies the pinned Lightning 2.4.0 train-loss stopper (min_delta 0.001, patience 40), reporting the stopping/latest checkpoint. `eegit_leak` selects maximum target official-test Top-1 with the earlier-epoch tie break over the full native horizon. Both call the pinned EEGiT ranking hooks. NB and EEGiT-leak are explicitly nonblind. They do not turn into Strict estimates when fewer subjects are run.

For these protocols use the corresponding configs, or set `--selector` and `--protocol-root` to the locked NeuroBridge/EEGiT checkout. The code does not import another experimental package or require an old run directory.

Every train command writes epoch history, selected inference checkpoint, content manifest, restored-checkpoint evaluation, and 200×200 scores. Nonblind runs retain each epoch's score matrix and NB selection logits. `baseline evaluate` restores the saved checkpoint, verifies the data/source/code bindings and writes fresh metrics. Output directories must be fresh. This compact runner deliberately starts a cell from scratch after interruption; it never labels an incomplete epoch domain as complete.

Full raw-data/GPU reproduction requires the separately supplied licensed dataset, visual/model assets and source checkouts. The public CPU tests validate numerical preprocessing, native configurations, selection domains and checkpoint replay; they do not stand in for real-data accuracy.

After installing the locked runtime and preparing source checkouts, native CPU interface tests are available without EEG or pretrained weights:

```bash
TSGEEG_TEST_SOURCE_ROOT="$SOURCE_ROOT" python -m pytest -q tests/baselines/test_upstream_integration.py
```

These exercise the actual HIVE encoder with a 200-way synthetic score/reload round trip and EEGiT's inherited validation/test hooks. Without that environment variable they are skipped explicitly.
