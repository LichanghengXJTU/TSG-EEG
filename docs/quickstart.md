# TSG-EEG quick start

This repository contains the TSG-EEG retrieval method, grid ablations, final reconstruction experiments, and the comparison implementations used in those experiments. The primary method uses **five time windows × five visual depths**. The 3/4/6/10 grids are ablations that reuse the parameters selected for the 5×5 grid.

## Getting started

Run the commands below from the repository root.

1. Read the [method](method.md), [retrieval](retrieval.md), and [reconstruction](reconstruction.md) guides.
2. Follow [data preparation](data.md) to prepare raw EEG, stimulus images, and visual features.
3. Copy `configs/paths.example.json` to `configs/paths.local.json`, enter your local paths, and set `TSGEEG_PATHS_FILE` to that file.
4. Run `tsgeeg assets check` to check the required weights and fixed experiment assets.
5. Start with CPU tests and reference-table recomputation. Run the single-subject, single-seed examples once the real data and GPU environment are available.

```sh
python -m pip install -e '.[test,data]'
python -m pytest -q
tsgeeg retrieval smoke --output outputs/cpu-smoke
tsgeeg report --output outputs/reference-tables
tsgeeg retrieval plan --config configs/retrieval/partial_sub08_within.json
```

Scientific runs use the applicable Linux/CUDA dependencies in `requirements/`. Synthetic CPU tests check implementation behavior. Reference-table recomputation checks aggregation of retained results. Neither establishes that retraining has reproduced the reported scientific metrics.

## Experimental scope

- Retrieval preserves A25/B10/C15, the full NCE denominator, and subject out-of-fold isolation. Strict, NB, and EEGiT results are reported separately; the latter two protocols use official test performance for model selection.
- LOSO includes MVNN calibration using the target subject's training EEG and therefore requires target EEG calibration.
- Reconstruction retains its own joint training procedure and reconstruction heads. Its validation includes generated-image evaluation.
- The independent HIVE reproduction preserves the author's data preparation, training recipe, and random-number rules.
- The release contains the final implementations and parameters. Historical methods, failed prior-training experiments, and server orchestration and recovery records are excluded.

Data, weights, PCA assets, caches, and generated images are excluded from Git. See [reproducibility](reproducibility.md) for required external inputs, completed checks, and outstanding GPU validation. Internal source-location records remain outside this repository.
