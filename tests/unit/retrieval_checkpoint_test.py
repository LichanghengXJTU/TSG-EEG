import json
import sys
from types import SimpleNamespace

import pytest
import torch

from tsgeeg.retrieval import checkpoint
from tsgeeg.retrieval.io import file_hash


def test_pinned_checkpoint_extraction_preserves_tensor_bytes(monkeypatch, tmp_path):
    source = tmp_path / "full.bin"
    tensors = {"visual.weight": torch.arange(12, dtype=torch.float16).reshape(3, 4),
               "visual.bias": torch.tensor([1, 2, 3], dtype=torch.bfloat16),
               "text.weight": torch.zeros(2)}
    torch.save(tensors, source)
    monkeypatch.setattr(checkpoint, "_expected_shapes", lambda: {"visual.weight": (3, 4), "visual.bias": (3,)})
    requests = []
    def download(**kwargs):
        requests.append(kwargs)
        return str(source)
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    output = tmp_path / "vision/visual.pt"
    result = checkpoint.prepare(output, cache_dir=str(tmp_path / "cache"))
    assert requests[0] == {"repo_id": checkpoint.MODEL_ID, "revision": checkpoint.MODEL_REVISION,
                           "filename": checkpoint.MODEL_FILENAME, "cache_dir": str(tmp_path / "cache"), "local_files_only": True}
    saved = torch.load(output, weights_only=True)
    assert set(saved) == {"visual.weight", "visual.bias"}
    assert result["source_sha256"] == file_hash(source)
    assert result["checkpoint_sha256"] == file_hash(output)
    for key in saved:
        assert saved[key].dtype == tensors[key].dtype
        assert torch.equal(saved[key], tensors[key])
    assert json.loads(output.with_suffix(".json").read_text()) == result
    assert checkpoint.prepare(output, download=True) == result
    assert requests[-1]["local_files_only"] is False
    torch.save({"wrong": torch.ones(1)}, output)
    with pytest.raises(ValueError, match="provenance/hash mismatch"):
        checkpoint.prepare(output)


def test_checkpoint_rejects_wrong_architecture_without_writing(monkeypatch, tmp_path):
    monkeypatch.setattr(checkpoint, "_expected_shapes", lambda: {"visual.weight": (3, 4)})
    with pytest.raises(ValueError, match="keys"):
        checkpoint.visual_state({"text.weight": torch.zeros(3, 4)})
    with pytest.raises(ValueError, match="shape"):
        checkpoint.visual_state({"visual.weight": torch.zeros(4, 3)})
    with pytest.raises(ValueError, match="floating point"):
        checkpoint.visual_state({"visual.weight": torch.zeros(3, 4, dtype=torch.int32)})
