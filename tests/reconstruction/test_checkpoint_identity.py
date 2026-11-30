"""Wrong-but-internally-consistent checkpoints must never reach generation."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

from tsgeeg.reconstruction.checkpoint_identity import validate_checkpoint_identity
from tsgeeg.reconstruction.generate import checkpoint_path, generation_path
from tsgeeg.reconstruction.io import atomic_json, canonical_sha, read_json, sha
from tsgeeg.reconstruction.protocol import DEV_SEEDS, HORIZON, PCA_SHA256, SCHEMA, protocol_sha, route_config


ROUTE = "tsg_eeg_g63_main"


def fixture(tmp_path, *, formal=False):
    data_root = tmp_path / "prepared"
    config = {"root": str(tmp_path), "schema": SCHEMA, "protocol_sha256": protocol_sha(),
              "data_root": str(data_root), "prepared_root": str(data_root),
              "assets": {"priors": {"hive_h14": {"manifest": {"adapter": {"sha256": "adapter-a"}},
                          "train_visual_sha256": "visual-bank-a"}},
                         "tsg_raw_sha256": "raw-bank-a", "pca_sha256": PCA_SHA256}}
    atomic_json(data_root / "sub-08/receipt.json", {"subject": 8, "data": "original"})
    atomic_json(data_root / "shared/receipt.json", {"shared": "original"})
    atomic_json(data_root / "shared/train_ids.json", ["image_a", "image_b"])
    phase, seed, cid, epoch = ("formal", 2025, "c1", 20) if formal else ("development", 2023, "c0", 1)
    checkpoint = checkpoint_path(tmp_path, ROUTE, 8, phase, seed, cid, epoch)
    checkpoint.mkdir(parents=True)
    (checkpoint / "model.safetensors").write_bytes(b"test checkpoint payload")
    identity = {"route_id": ROUTE, "subject": 8, "phase": phase, "seed": seed,
                "config_id": cid, "protocol_sha256": protocol_sha()}
    binding = {**identity, "candidate": route_config(ROUTE, cid), "horizon": HORIZON,
               "target_epoch": epoch if formal else HORIZON, "steps_per_epoch": 17 if formal else 13,
               "optimizer": {"horizon_epochs": HORIZON}, "teacher_sha256": "frozen-teacher",
               "data_receipt_sha256": sha(data_root / "sub-08/receipt.json"),
               "shared_receipt_sha256": sha(data_root / "shared/receipt.json"),
               "train_ids_sha256": sha(data_root / "shared/train_ids.json"),
               "prior_manifest": deepcopy(config["assets"]["priors"]["hive_h14"]["manifest"]),
               "visual_sha256": "visual-bank-a", "tsg_raw_sha256": "raw-bank-a", "pca_sha256": PCA_SHA256}
    if formal:
        selection = {"complete": True, "route_id": ROUTE, "subject": 8, "phase": "development",
                     "protocol_sha256": protocol_sha(), "candidate_count": 48,
                     "scheduler_horizon": HORIZON, "dev_seeds": list(DEV_SEEDS),
                     "config_id": cid, "selected_epoch": epoch}
        sp = tmp_path / "selections" / ROUTE / "sub-08.json"
        atomic_json(sp, selection)
        binding["selection_sha256"] = sha(sp)
    metadata = {**identity, "epoch": epoch, "binding": binding,
                "binding_sha256": canonical_sha(binding), "teacher_state_sha256": "frozen-teacher",
                "model_sha256": sha(checkpoint / "model.safetensors")}
    trajectory = checkpoint.parent if formal else checkpoint.parent.parent
    atomic_json(trajectory / "binding.json", binding)
    atomic_json(checkpoint / "model.json", metadata)
    if formal:
        atomic_json(trajectory / "completed.json", {"complete": True, "teacher_unchanged": True,
            "scheduler_horizon": HORIZON, "epoch": epoch, "global_step": epoch * 17,
            "binding_sha256": metadata["binding_sha256"], "model_sha256": metadata["model_sha256"]})
    return config, checkpoint, metadata


def replace_consistently(checkpoint, metadata):
    """Represent a valid other model copied into the requested directory."""
    metadata["binding_sha256"] = canonical_sha(metadata["binding"])
    atomic_json(checkpoint / "model.json", metadata)
    atomic_json(checkpoint.parent.parent / "binding.json", metadata["binding"])


def test_correct_development_request_preserves_checkpoint_hashes(tmp_path):
    config, checkpoint, metadata = fixture(tmp_path)
    result = validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                         config_id="c0", epoch=1)
    assert result["model_sha256"] == metadata["model_sha256"]
    assert result["training_binding_sha256"] == metadata["binding_sha256"]


@pytest.mark.parametrize("name", ["sub-08/receipt.json", "shared/receipt.json", "shared/train_ids.json"])
def test_same_identity_but_different_prepared_data_is_rejected(tmp_path, name):
    config, checkpoint, _ = fixture(tmp_path)
    atomic_json(Path(config["prepared_root"]) / name, {"replacement": "independently valid, but different"})
    with pytest.raises(ValueError, match="training data differs"):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                     config_id="c0", epoch=1)


def test_training_and_generation_cannot_point_to_different_prepared_roots(tmp_path):
    config, checkpoint, _ = fixture(tmp_path)
    config["data_root"] = str(tmp_path / "another_prepared")
    with pytest.raises(ValueError, match="prepared-data roots disagree"):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                     config_id="c0", epoch=1)


@pytest.mark.parametrize("damage", ["adapter_manifest", "visual_bank", "raw_bank", "pca"])
def test_same_teacher_with_different_prior_or_targets_is_rejected(tmp_path, damage):
    config, checkpoint, _ = fixture(tmp_path)
    assets = config["assets"]
    if damage == "adapter_manifest":
        assets["priors"]["hive_h14"]["manifest"]["adapter"]["sha256"] = "adapter-b"
    elif damage == "visual_bank":
        assets["priors"]["hive_h14"]["train_visual_sha256"] = "visual-bank-b"
    else:
        assets["tsg_raw_sha256" if damage == "raw_bank" else "pca_sha256"] = "changed-target"
    with pytest.raises(ValueError):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                     config_id="c0", epoch=1)


def test_prior_manifest_path_is_compared_by_content(tmp_path):
    config, checkpoint, _ = fixture(tmp_path)
    prior = config["assets"]["priors"]["hive_h14"]
    path = tmp_path / "prior-manifest.json"
    atomic_json(path, prior["manifest"])
    prior["manifest"] = str(path)
    validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                 config_id="c0", epoch=1)


@pytest.mark.parametrize("key,value", [("subject", 9), ("seed", 2024), ("config_id", "c1"),
                                      ("epoch", 2), ("phase", "formal"), ("route_id", "tsg_eeg_g63_control")])
def test_self_consistent_wrong_request_identity_is_rejected(tmp_path, key, value):
    config, checkpoint, metadata = fixture(tmp_path)
    metadata[key] = value
    if key != "epoch":
        metadata["binding"][key] = value
    if key == "config_id":
        metadata["binding"]["candidate"] = route_config(ROUTE, value)
    replace_consistently(checkpoint, metadata)
    with pytest.raises(ValueError, match=f"identity differs from request: {key}"):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                     config_id="c0", epoch=1)


@pytest.mark.parametrize("damage", ["protocol", "horizon", "trajectory", "weight", "teacher"])
def test_changed_protocol_or_checkpoint_contract_is_rejected(tmp_path, damage):
    config, checkpoint, metadata = fixture(tmp_path)
    if damage == "protocol":
        metadata["protocol_sha256"] = metadata["binding"]["protocol_sha256"] = "another-protocol"
        replace_consistently(checkpoint, metadata)
    elif damage == "horizon":
        metadata["binding"]["horizon"] = metadata["binding"]["target_epoch"] = 25
        metadata["binding"]["optimizer"]["horizon_epochs"] = 25
        replace_consistently(checkpoint, metadata)
    elif damage == "trajectory":
        changed = deepcopy(metadata["binding"])
        changed["seed"] = 2024
        atomic_json(checkpoint.parent.parent / "binding.json", changed)
    elif damage == "weight":
        (checkpoint / "model.safetensors").write_bytes(b"another checkpoint payload")
    else:
        metadata["teacher_state_sha256"] = "another-teacher"
        atomic_json(checkpoint / "model.json", metadata)
    with pytest.raises(ValueError):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "development", 2023,
                                     config_id="c0", epoch=1)


def test_formal_none_identity_resolves_exactly_to_bound_selection(tmp_path):
    config, checkpoint, metadata = fixture(tmp_path, formal=True)
    result = validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "formal", 2025)
    assert (result["config_id"], result["epoch"]) == ("c1", 20)
    assert result["selection_sha256"] == metadata["binding"]["selection_sha256"]
    assert result["checkpoint_metadata_sha256"] == sha(checkpoint / "model.json")


@pytest.mark.parametrize("damage", ["requested_config", "requested_epoch", "selection_sha", "incomplete", "wrong_steps"])
def test_formal_selection_and_terminal_receipt_cannot_be_bypassed(tmp_path, damage):
    config, checkpoint, metadata = fixture(tmp_path, formal=True)
    extra = {}
    if damage == "requested_config":
        extra["config_id"] = "c0"
    elif damage == "requested_epoch":
        extra["epoch"] = 10
    elif damage == "selection_sha":
        p = tmp_path / "selections" / ROUTE / "sub-08.json"
        selected = read_json(p)
        selected["posthoc_change"] = True
        atomic_json(p, selected)
    else:
        p = checkpoint.parent / "completed.json"
        completed = read_json(p)
        completed["complete" if damage == "incomplete" else "global_step"] = False if damage == "incomplete" else 1
        atomic_json(p, completed)
    with pytest.raises(ValueError):
        validate_checkpoint_identity(config, checkpoint, ROUTE, 8, "formal", 2025, **extra)


@pytest.mark.parametrize("already_complete", [False, True])
def test_generate_rejects_wrong_checkpoint_before_data_model_and_fast_return(tmp_path, monkeypatch, already_complete):
    from tsgeeg.reconstruction import generate as module
    config, checkpoint, metadata = fixture(tmp_path)
    metadata["subject"] = metadata["binding"]["subject"] = 9
    replace_consistently(checkpoint, metadata)
    if already_complete:
        output = generation_path(tmp_path, ROUTE, 8, "development", 2023, "c0", 1)
        atomic_json(output / "manifest.json", {"complete": True})
    def forbidden(*args, **kwargs):
        pytest.fail("Wrong checkpoint reached data or model loading")
    monkeypatch.setattr(module, "eeg_panel", forbidden)
    monkeypatch.setattr(module, "Engine", forbidden)
    with pytest.raises(ValueError, match="identity differs from request: subject"):
        module.generate(config, ROUTE, 8, "development", 2023, config_id="c0", epoch=1)
