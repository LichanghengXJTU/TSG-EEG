"""Public scientific entry points preserve the executed selection and RNG rules."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from tsgeeg.reconstruction.assets import load_config
from tsgeeg.reconstruction.io import read_json
from tsgeeg.reconstruction.noise import noise_seed
from tsgeeg.reconstruction.selection import install_released_selection, verify_locked
from tsgeeg_baselines.hive_reproduction.prepare import average_author_eeg, load_manifest
from tsgeeg_baselines.hive_reproduction.safe_numpy_pickle import data_only_parse

ROOT = Path(__file__).resolve().parents[2]


def test_released_sub08_selector_is_independently_recomputed_and_bound(tmp_path):
    config = load_config(ROOT / "configs/reconstruction/unified.json")
    config["root"] = str(tmp_path)
    value = install_released_selection(config, "tsg_eeg_g63_main", 8)
    assert (value["config_id"], value["selected_epoch"], value["candidate_count"]) == ("c2", 80, 48)
    restored, bindings = verify_locked(config, "tsg_eeg_g63_main", 8)
    assert restored == value and bindings == []
    source = read_json(config["selected"])
    source["selections"]["sub-08/tsg_eeg_g63_main"]["selected_epoch"] = 40
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(source))
    config["selected"] = str(changed)
    with pytest.raises(ValueError, match="selection rule"):
        verify_locked(config, "tsg_eeg_g63_main", 8)


def test_fixed_rng_namespace_matches_executed_numeric_seed():
    # This domain separator is scientific state, independent of package name.
    payload = {"schema": "recon-v2-noise-v1", "phase": "formal", "image_id": "aircraft_carrier_06s", "repeat": 0}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert noise_seed("formal", "aircraft_carrier_06s", 0) == int(digest[:16], 16) & ((1 << 63) - 1)


def test_author_average_keeps_fp16_rounding_and_named_channels():
    import torch
    from tsgeeg.data.preprocess import CHANNELS_63
    rng = np.random.default_rng(41)
    eeg = rng.standard_normal((2, 4, 63, 250)).astype(np.float16)
    actual, indices = average_author_eeg(eeg, CHANNELS_63)
    expected = torch.from_numpy(eeg).mean(1)[:, indices].float().numpy()
    np.testing.assert_array_equal(actual, expected)
    # FP32-first averaging is a different scientific preprocessing operation.
    changed = eeg.astype(np.float32).mean(1)[:, indices]
    assert not np.array_equal(actual, changed)


def test_author_asset_manifest_covers_ten_subjects_without_machine_paths():
    manifest = load_manifest(ROOT / "assets/hive_reproduction_data.json")
    assert set(manifest["subjects"]) == {str(i) for i in range(1, 11)}
    assert manifest["subjects"]["8"]["train"]["sha256"] == "c5997c48df5e1ef976066f63f6d13dc8ed9babaabe8d75a8f2d8592770c018b3"
    for split in ("train", "test"):
        assert len(manifest["visual"][split]["branches"]) == 3


def test_author_parser_rejects_executable_global_without_importing_it():
    with pytest.raises(ValueError):
        data_only_parse(b"cos\nsystem\n(S'echo forbidden'\ntR.")


def test_evaluator_cannot_load_cache_paths_outside_verified_manifest(tmp_path):
    from tsgeeg.reconstruction.assets import prepare_evaluator, validate_evaluator_cache
    config = load_config(ROOT / "configs/reconstruction/unified.json")
    config["eval_cache_json"] = str(tmp_path / "cache.json")
    prepare_evaluator(config)
    cache = validate_evaluator_cache(config)
    cache["clip_checkpoint"] = str(tmp_path / "unverified.pt")
    Path(config["eval_cache_json"]).write_text(json.dumps(cache))
    with pytest.raises(ValueError, match="cache path differs"):
        validate_evaluator_cache(config)


def test_oracle_cli_forwards_explicit_prior_without_route(monkeypatch):
    from tsgeeg.reconstruction import runner, generate
    captured = {}
    monkeypatch.setattr(runner, "require_cuda", lambda device: None)
    monkeypatch.setattr(generate, "generate", lambda *a, **kw: captured.update(args=a, kwargs=kw))
    runner.main(["generate", "--config", str(ROOT / "configs/reconstruction/unified.json"),
                 "--oracle-prior", "hive_h14"])
    assert captured["args"][1] is None
    assert captured["kwargs"]["oracle_prior"] == "hive_h14"
