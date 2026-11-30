# External source dependencies

The actual HIVE, ViEEG, EEGiT and NeuroBridge dependencies are pinned by Git revision and file SHA256 in `sources.json` and `locks/`. The repository contains the experiment adapters and compatibility changes used with those dependencies. It does not bundle the upstream source trees or their model weights.

From the repository root:

```sh
python third_party/fetch.py all --destination external/sources
python third_party/fetch.py all --destination external/sources --verify-only
```

An existing checkout is verified, never reset. A wrong revision or modified required file fails verification. Check each upstream project's license and attribution before redistributing its source or assets. No license is assigned to upstream code by this repository.

| Source | Role |
|---|---|
| Brain-HIVE | Native EEG encoder, frozen reconstruction components, diffusion pipeline and evaluator |
| ViEEG | Native paper/release encoder variants |
| EEGiT | Selection protocol hooks, not an additional model row |
| NeuroBridge | Native-temperature selection loss and protocol helpers, not an additional model row |

CLIP, SwAV and pretrained model assets used during evaluation are separately content-bound in `assets/manifest.json`. Their locations are supplied by the user; the asset checker does not download or replace them.
