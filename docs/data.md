# Data preparation

The released EEG preparation starts from the THINGS-EEG2 NEMAR `nm000232` BIDS files and stimulus inventory. Supply the dataset separately; EEG, images and model weights are not distributed in Git.

Use `$DATA_ROOT/canonical` as the dataset workspace, with `data/raw/nm000232/sub-XX/ses-XX/eeg/` and `data/raw/nm000232/stimuli/`. Then run:

```bash
python -m tsgeeg data prepare --data-root "$DATA_ROOT/canonical" --subjects 8
```

This keeps the executed preprocessing: image-event repetition selection with seed 20200220, the fixed 63-channel order, epochs from −200 to 1000 ms, baseline subtraction over the first 201 original samples, FFT resampling to 300 samples, and the final 250 samples (0–1000 ms at 250 Hz). Each session's whitening matrix is estimated from that session's training EEG only. Training images are averaged across four repetitions and official images across 80 repetitions.

The output for each subject is `data/processed/sub-XX/{train_eeg.npy,official_eeg.npy,train_items.tsv,official_items.tsv,channels.txt}`. Arrays are float32 `[16540,63,250]` and `[200,63,250]`; metadata fixes image, concept and channel order. The common concept split uses seed 2024: 1,324 training concepts, 165 validation concepts and 165 reserved concepts, with ten images per concept. Development validation contains ten complete 165-way panels. Official scoring remains 200-way.

A within-subject reproduction can prepare only sub08. LOSO needs all source subjects and the target's official EEG. The target's training EEG supplies its MVNN calibration; it does not enter LOSO model fitting. This is calibrated LOSO.

Retrieval TSG-EEG builds its own depth/PCA banks. Comparison baselines use `baseline prepare-visuals`: HIVE uses the authors' parquet embeddings, and RN50 or SynCLR plus B32 and VAE branches; ViEEG uses BiRefNet and H14. See [baselines.md](baselines.md). Reconstruction has its own data preparation and condition bank.

Data preparation writes only below the supplied dataset workspace. Use a fresh output workspace for a fresh preprocessing run. The unit tests check the resampling/cropping operation and numerical parity of MVNN covariance with scikit-learn; these tests are not scientific reproduction results.
