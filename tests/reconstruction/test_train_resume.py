from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch
from torch import nn

from tsgeeg.reconstruction.io import canonical_sha, read_json
from tsgeeg.reconstruction.models import ReconSystem, seed_everything
from tsgeeg.reconstruction.train import fit, lr_multiplier, make_optimizer, restore_epoch, state_sha


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(4, 1024)
        self.dropout = nn.Dropout(.5)

    def forward(self, **values):
        return self.dropout(self.projection(values["image"]))


def setup():
    seed_everything(23)
    model = ReconSystem("hive_h14_g17", nn.Sequential(nn.Linear(6, 16), nn.Dropout(.2), nn.Linear(16, 1024)),
                        Teacher(), {"image": 4})
    optimizer, scheduler, contract = make_optimizer(model, model.route_id, .0005, 3)
    eeg = torch.randn(6, 6)
    visual = torch.randn(6, 4)
    def batches(epoch):
        return tuple(np.random.default_rng(100 + epoch).permutation(6).reshape(3, 2))
    def load(rows):
        return {"eeg": eeg[rows], "visual": visual[rows]}
    binding = {"route_id": model.route_id, "subject": 8, "phase": "development", "seed": 2023,
               "config_id": "c0", "protocol_sha256": "test", "steps_per_epoch": 3, "training_count": 6,
               "fit_indices_sha256": canonical_sha(list(range(6))), "candidate": {"alpha_mse": 0.}, "horizon": 80}
    return model, optimizer, scheduler, contract, batches, load, binding


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def flatten_tensors(value, prefix=""):
    if isinstance(value, torch.Tensor): return {prefix: value}
    if isinstance(value, dict):
        return {k: v for key, x in value.items() for k, v in flatten_tensors(x, prefix + "/" + str(key)).items()}
    if isinstance(value, (tuple, list)):
        return {k: v for i, x in enumerate(value) for k, v in flatten_tensors(x, prefix + "/" + str(i)).items()}
    return {}


def test_epoch_resume_preserves_model_optimizer_scheduler_rng_and_candidates(tmp_path):
    m, o, s, contract, batches, load, binding = setup()
    full = fit(m, batches, load, o, s, tmp_path / "continuous", binding, target_epoch=3,
               contract=contract, save_epochs=(1, 2, 3))
    expected_model = m.brain_state_dict()
    expected_optimizer = {k: v.clone() for k, v in flatten_tensors(o.state_dict()).items()}
    expected_scheduler = s.state_dict()
    expected_rng_sample = (random.random(), np.random.rand(), torch.rand(8))
    m, o, s, contract, batches, load, binding = setup()
    fit(m, batches, load, o, s, tmp_path / "resumed", binding, target_epoch=3,
        contract=contract, save_epochs=(1, 2, 3), stop_after_epoch=1)
    # A different process has consumed RNG and rebuilt the model; restore
    # must recover the original trajectory, including dropout and moments.
    m, o, s, contract, batches, load, binding = setup()
    torch.rand(11)
    resumed = fit(m, batches, load, o, s, tmp_path / "resumed", binding, target_epoch=3,
                  contract=contract, save_epochs=(1, 2, 3))
    assert resumed == full
    assert state_sha(m.brain_state_dict()) == state_sha(expected_model)
    actual_optimizer = flatten_tensors(o.state_dict())
    assert set(actual_optimizer) == set(expected_optimizer)
    assert all(torch.equal(actual_optimizer[k], expected_optimizer[k]) for k in actual_optimizer)
    assert s.state_dict() == expected_scheduler
    assert (random.random(), np.random.rand()) == expected_rng_sample[:2]
    assert torch.equal(torch.rand(8), expected_rng_sample[2])
    for e in (1, 2, 3):
        p = tmp_path / "resumed" / "candidates" / f"epoch-{e:03d}" / "model.json"
        assert read_json(p)["epoch"] == e
    assert len(list((tmp_path / "resumed" / "rolling").glob("epoch-*"))) == 2


def test_resume_rejects_binding_or_payload_drift(tmp_path):
    m, o, s, contract, batches, load, binding = setup()
    fit(m, batches, load, o, s, tmp_path, binding, target_epoch=3, contract=contract, stop_after_epoch=1)
    changed = dict(binding, seed=2024)
    with pytest.raises(ValueError, match="Cannot resume"):
        restore_epoch(tmp_path, m, o, s, changed)
    latest = read_json(tmp_path / "latest.json")
    payload = tmp_path / latest["checkpoint"] / "state.safetensors"
    content = payload.read_bytes()
    payload.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    with pytest.raises(ValueError, match="checksum"):
        restore_epoch(tmp_path, m, o, s, binding)


def test_same_epoch_horizon_is_retained_when_formal_stops_early():
    assert lr_multiplier(0, 80 * 17, positive=False) == 0
    assert lr_multiplier(0, 80 * 17, positive=True) == .1
    assert lr_multiplier(10, 80 * 17) == 1
    assert lr_multiplier(20 * 17, 80 * 17) > .5
    assert lr_multiplier(80 * 17, 80 * 17) == 0
    assert lr_multiplier(20 * 17, 20 * 17) == 0


def test_training_refuses_duplicate_or_missing_rows(tmp_path):
    m, o, s, contract, batches, load, binding = setup()
    with pytest.raises(ValueError, match="repeated, missing"):
        fit(m, lambda epoch: (np.array([0, 1]), np.array([2, 3]), np.array([4, 4])), load,
            o, s, tmp_path, binding, target_epoch=1, contract=contract)
