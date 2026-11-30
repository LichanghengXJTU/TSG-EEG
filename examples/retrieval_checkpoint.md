# Prepare the pinned CLIP H/14 vision checkpoint

Install the `visual` extra. From the repository root, run:

```sh
tsgeeg retrieval prepare-checkpoint --config configs/retrieval/prepare_checkpoint.json --download
```

This downloads only `open_clip_pytorch_model.bin` from
`laion/CLIP-ViT-H-14-laion2B-s32B-b79K` at revision
`1c2b8495b28150b8a4922ee1c8edee224c284c0c`. The model weights are several GB;
allow space for both the complete source and the extracted vision checkpoint.
Omit `--download` to use the same pinned file from the local Hugging Face cache.
Copy `configs/paths.example.json` to `configs/paths.local.json`, edit the roots,
and set `TSGEEG_PATHS_FILE` to that local file before running.

The command writes `${ASSET_ROOT}/models/clip-h14/visual.pt` and a `visual.json`
receipt. It selects the `visual.*` entries, preserves every key, tensor value,
shape and dtype, and verifies tensor hashes after serialization. It records the
actual source and output SHA256 values and refuses to overwrite conflicting
existing artifacts. The asset manifest records the experiment file's reference
SHA256 and its tensor identity. A new PyTorch serialization can have different
file bytes while preserving all tensors; `tsgeeg assets check --group retrieval`
accepts the reference file or an identical tensor manifest. The receipt also
records provenance from the pinned public revision.

Then prepare the canonical EEG/image metadata for the selected subjects and run:

```sh
tsgeeg visual prepare --config configs/retrieval/prepare_visual.json
```

Visual preparation uses the first prepared subject's metadata, validates that
all other prepared subjects have identical image ID order, concepts and paths,
and does not require sub-01. Set `metadata_subject` to an integer from 1 to 10 in
the visual config to choose a prepared subject explicitly. The RGB inventory and
PCA fitting protocol remain identical for every subject.
