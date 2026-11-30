# Retrieval reproduction

TSG-EEG uses 5×5 cells by default. Four HIVE/ViEEG native comparison rows are provided separately; EEGiT and NB designate selection protocols.

## Data and preparation

The default canonical workspace is `${DATA_ROOT}/canonical`. Raw inputs are in its `data/raw/nm000232` directory, prepared EEG in `data/processed/sub-XX`, and stimulus metadata is aligned by image identity. See [data.md](data.md).

```sh
tsgeeg data prepare --data-root external/data/canonical --subjects 8
tsgeeg retrieval prepare-checkpoint --config configs/retrieval/prepare_checkpoint.json --download
tsgeeg visual prepare --config configs/retrieval/prepare_visual.json
```

Provide the declared CLIP H14 checkpoint first. Visual preparation constructs depth features and development/refit PCA banks, and binds them to image identities. It must not receive reconstruction's unnormalized raw PCA targets as a substitute for normalized retrieval features.

## Selected-parameter reproduction

```sh
tsgeeg retrieval plan --config configs/retrieval/partial_sub08_within.json
tsgeeg retrieval train --config configs/retrieval/partial_sub08_within.json
tsgeeg retrieval evaluate --config configs/retrieval/partial_sub08_within.json
```

This is sub08, seed2025, Strict within-subject evaluation using the released selection. It fits A25/B10 and evaluates the full 200-image gallery. It is not a new HPO result.

For a single target LOSO run, prepare all required source subjects and use `partial_sub08_loso.json`. Its dependency graph includes the full-source model, held-source teachers and C15. Choosing one target reduces reported cells, not the OOF scientific dependencies. The runner checks input identities and resumes only compatible checkpoints.

`retrieval run` executes both training and evaluation. `--max-tasks` stops between complete tasks; it does not shorten an epoch budget. `train` only runs training dependencies, and `evaluate` requires those dependencies to exist. Partial-run reports explicitly identify their coverage and never pass the complete 300-cell formal-report gate.

## Full tuning and formal runs

```sh
tsgeeg retrieval plan --config configs/retrieval/development.json
tsgeeg retrieval tune --config configs/retrieval/development.json
tsgeeg retrieval tune --config configs/retrieval/official_hpo.json
tsgeeg retrieval run --config configs/retrieval/formal_from_tuning.json
```

The development grid has three learning rates for each stage and six evaluation eta values: 162 configurations. Development uses seed2024; formal training uses seeds2025–2029. Evaluation eta replay shares trained checkpoints where scientifically valid. Full HPO is intentionally expensive and is not the quick-start path.

| Protocol | Parameter and checkpoint selection |
|---|---|
| Strict | Development concept split and nested subject OOF; the official gallery does not choose the winner |
| NB | Strict hyperparameters; official native-temperature loss selects the readout epoch |
| EEGiT | Declared within-subject rule; LOSO uses official Top-1 to select configuration/readout |

NB and EEGiT official-data selection are nonblind. Their metrics must not be represented as strictly held-out model selection. LOSO includes target-subject training EEG MVNN calibration, while excluding the target from model fitting.

Released selection records are in `configs/selected/retrieval_5x5.json`. New tuning writes a new selection in the requested output directory; point a formal configuration to that selection explicitly when reproducing the full selection process.

## Ablation and numeric results

`configs/ablations` specifies grids 3, 4, 5, 6 and 10. The selected 5×5 settings are transferred to the additional grids without fresh grid-specific HPO. The exact grid geometry and visual bank identity remain part of each task's binding.

```sh
tsgeeg report --output outputs/reference-tables
python analysis/plot_grid.py --output outputs/grid_ablation.png
```

The reference result files contain all 300 primary TSG-EEG cells, 1,500 grid-ablation cells and 1,200 native-baseline cells. Aggregate five seeds within each subject before averaging ten subjects. Missing NB baseline Top-10/MRR entries remain unavailable. The comparison adapters and their precise native training/selection rules are documented in [baselines.md](baselines.md).
