import json
from pathlib import Path

import pytest

from tsgeeg.runtime.assets import check_assets, sha256
from tsgeeg.runtime.paths import expand, load_config


def test_unknown_variable_is_actionable():
    with pytest.raises(ValueError, match="Missing path variable TSGEEG_NONEXISTENT_VARIABLE"):
        expand("${TSGEEG_NONEXISTENT_VARIABLE}/model")


def test_paths_resolve_from_paths_file(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_ROOT", raising=False)
    monkeypatch.delenv("TSGEEG_PATHS_FILE", raising=False)
    (tmp_path / "paths.json").write_text(json.dumps({"DATA_ROOT": "data"}))
    (tmp_path / "experiment.json").write_text(json.dumps({"paths_file": "paths.json", "data": "${DATA_ROOT}/eeg"}))
    assert load_config(tmp_path / "experiment.json")["data"] == str(tmp_path / "data/eeg")


def test_assets_check_rejects_changed_or_missing_file(tmp_path):
    asset = tmp_path / "weights.bin"
    asset.write_bytes(b"original")
    manifest = {"assets": [{"id": "test", "kind": "file", "path": str(asset), "sha256": sha256(asset)}]}
    assert check_assets(manifest)["ok"]
    asset.write_bytes(b"changed")
    assert check_assets(manifest)["invalid"] == 1
    asset.unlink()
    result = check_assets(manifest)
    assert not result["ok"] and result["missing"] == 1


def test_no_matching_assets_is_not_success():
    assert not check_assets({"assets": []})["ok"]


def test_visual_checkpoint_accepts_identical_tensors_not_changed_values(tmp_path):
    import torch
    from tsgeeg.retrieval.checkpoint import tensor_manifest
    from tsgeeg.retrieval.io import digest
    original, repacked = tmp_path / "original.pt", tmp_path / "repacked.pt"
    state = {"visual.weight": torch.arange(4, dtype=torch.float32)}
    torch.save(state, original)
    torch.save(state, repacked)
    asset = {"id": "visual", "kind": "file", "path": str(repacked),
             "reference_sha256": sha256(original), "tensor_manifest_sha256": digest(tensor_manifest(state))}
    assert check_assets({"assets": [asset]})["ok"]
    torch.save({"visual.weight": torch.zeros(4)}, repacked)
    assert check_assets({"assets": [asset]})["invalid"] == 1
