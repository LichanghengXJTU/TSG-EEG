"""Extract the unchanged H/14 vision tensors from one pinned HF checkpoint.

The default is offline: use a populated Hugging Face cache. Network access is
explicitly enabled by the CLI's --download flag. No text tower is instantiated.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

import torch

from .io import atomic_json, atomic_torch, digest, file_hash
from .visual import MODEL_ID, MODEL_REVISION

MODEL_FILENAME = "open_clip_pytorch_model.bin"


def _expected_shapes():
    from open_clip.transformer import VisionTransformer
    with torch.device("meta"):
        tower = VisionTransformer(image_size=224, patch_size=14, width=1280, layers=32,
                                  heads=16, mlp_ratio=4.0, output_dim=1024)
    return {"visual." + key: tuple(value.shape) for key, value in tower.state_dict().items()}


def visual_state(state):
    """Keep visual.* keys and their original tensor values and dtypes only."""
    if isinstance(state, Mapping) and isinstance(state.get("state_dict"), Mapping):
        state = state["state_dict"]
    if not isinstance(state, Mapping):
        raise ValueError("Expected an OpenCLIP state dictionary")
    selected = {key: value for key, value in state.items()
                if isinstance(key, str) and key.startswith("visual.")}
    expected = _expected_shapes()
    if set(selected) != set(expected):
        raise ValueError("Checkpoint vision keys do not match the pinned H/14 architecture")
    for key, value in selected.items():
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != expected[key]:
            raise ValueError(f"Checkpoint vision tensor shape mismatch: {key}")
        if value.device.type != "cpu" or not value.is_floating_point():
            raise ValueError(f"Expected floating point CPU vision weights: {key}")
    return selected


def tensor_manifest(state):
    return {key: {"shape": list(value.shape), "dtype": str(value.dtype),
                  "sha256": hashlib.sha256(memoryview(value.detach().contiguous().view(torch.uint8).numpy())).hexdigest()}
            for key, value in sorted(state.items())}


def prepare(output, *, cache_dir=None, download=False):
    """Fetch/cache the fixed revision, filter visual tensors, and seal provenance."""
    from huggingface_hub import hf_hub_download
    output = Path(output).expanduser().resolve()
    receipt_path = output.with_suffix(".json")
    source = Path(hf_hub_download(repo_id=MODEL_ID, revision=MODEL_REVISION,
                  filename=MODEL_FILENAME, cache_dir=cache_dir, local_files_only=not download))
    if output == source.resolve():
        raise ValueError("Output must not replace the original HF checkpoint")
    origin = {"model_id": MODEL_ID, "pinned_source_revision": MODEL_REVISION,
              "source_filename": MODEL_FILENAME, "source_sha256": file_hash(source)}
    if output.exists() or receipt_path.exists():
        if not output.is_file() or not receipt_path.is_file():
            raise ValueError("Incomplete vision checkpoint output; inspect before retry")
        saved = json.loads(receipt_path.read_text())
        content = {k: v for k, v in saved.items() if k != "content_sha256"}
        if (saved.get("schema") != "tsgeeg-clip-visual-checkpoint-v1"
                or saved.get("content_sha256") != digest(content)
                or any(saved.get(key) != value for key, value in origin.items())
                or saved.get("checkpoint_sha256") != file_hash(output)):
            raise ValueError("Existing vision checkpoint provenance/hash mismatch")
        return saved
    state = torch.load(source, map_location="cpu", weights_only=True)
    selected = visual_state(state)
    original_tensors = tensor_manifest(selected)
    atomic_torch(output, selected)
    del state, selected
    # Re-read the saved artifact and compare every tensor's bytes, dtype and shape.
    restored = torch.load(output, map_location="cpu", weights_only=True)
    if tensor_manifest(restored) != original_tensors:
        raise RuntimeError("Visual checkpoint serialization changed tensor values")
    del restored
    receipt = {"schema": "tsgeeg-clip-visual-checkpoint-v1", **origin,
               "checkpoint_sha256": file_hash(output), "tensor_count": len(original_tensors),
               "tensors": original_tensors, "tensor_values_unchanged": True,
               "conversion": "select visual.* keys; preserve keys, tensor bytes, dtypes and shapes",
               "torch_version": str(torch.__version__)}
    receipt["content_sha256"] = digest(receipt)
    atomic_json(receipt_path, receipt)
    return receipt
