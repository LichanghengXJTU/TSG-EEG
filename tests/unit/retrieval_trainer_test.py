"""Small complete optimization trajectories, including interrupted epochs."""
from dataclasses import asdict
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tsgeeg.models.config import ModelConfig
from tsgeeg.retrieval.io import atomic_torch, digest
from tsgeeg.retrieval import trainer


from tsgeeg.retrieval.synthetic import SyntheticBanks, task


@pytest.fixture(autouse=True)
def stable_test_execution(monkeypatch):
    torch.set_num_threads(1)
    # Use a fixed scientific release identity for isolated synthetic trajectories;
    # release mismatch rejection is tested separately below.
    monkeypatch.setattr(trainer, "code_hash", lambda: "test-scientific-release")


def assert_same(left, right):
    if torch.is_tensor(left):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left == right


def resume_payload(root, stage):
    return torch.load(trainer.artifact_dir(root, "tiny-" + stage.lower()) / "resume.pt",
                      map_location="cpu", weights_only=False)


@pytest.mark.parametrize("stage", ["A", "B"])
@pytest.mark.parametrize("pause_after", [1, 3])
def test_baseline_resume_matches_uninterrupted_model_optimizer_scheduler_history(tmp_path, stage, pause_after):
    banks = SyntheticBanks()
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    if stage == "B":
        trainer.fit_baseline(task("A"), banks, full)
        trainer.fit_baseline(task("A"), banks, interrupted)
    trainer.fit_baseline(task(stage), banks, full)
    assert trainer.fit_baseline(task(stage), banks, interrupted, max_steps=pause_after)["state"] == "paused"
    trainer.fit_baseline(task(stage), banks, interrupted)
    a, b = resume_payload(full, stage), resume_payload(interrupted, stage)
    for key in ("model", "optimizer", "scheduler", "history", "rng", "epoch", "batch", "step", "sums", "count"):
        assert_same(a[key], b[key])
    history = json.loads((trainer.artifact_dir(full, "tiny-" + stage.lower()) / "history.json").read_text())
    assert [row["epoch"] for row in history] == [1, 2]
    assert [row["lr_used"] for row in history] == [5e-4, 2.5e-4]


def test_b_updates_only_r_and_checkpoint_binds_a(tmp_path):
    banks = SyntheticBanks()
    trainer.fit_baseline(task("A"), banks, tmp_path)
    trainer.fit_baseline(task("B"), banks, tmp_path)
    a = trainer.load_baseline(tmp_path, "tiny-a", stage="A", epoch=2)
    b = trainer.load_baseline(tmp_path, "tiny-b", epoch=2)
    assert not b.training and not any(p.requires_grad for p in b.parameters())
    for name, value in a.state_dict().items():
        if name == "evidence_vectors":
            assert not torch.equal(value, b.state_dict()[name])
        else:
            assert_same(value, b.state_dict()[name])
    path = trainer.epoch_path(tmp_path, "tiny-a", "A", 2)
    payload = torch.load(path, weights_only=False)
    payload["model"]["prior_logits"][0, 0] += 1
    atomic_torch(path, payload)
    with pytest.raises(ValueError, match="dependency|hash|changed|binding"):
        trainer.load_baseline(tmp_path, "tiny-b", epoch=2)


@pytest.mark.parametrize("change", ["seed", "data", "execution", "code"])
def test_resume_rejects_changed_scope_data_execution_or_code(tmp_path, monkeypatch, change):
    banks, config = SyntheticBanks(), task("A")
    trainer.fit_baseline(config, banks, tmp_path, max_steps=1)
    execution = None
    if change == "seed":
        config["seed"] += 1
    elif change == "data":
        banks.dataset = "changed-input-bytes"
    elif change == "execution":
        execution = {"encoder_microbatch": 1}
    else:
        monkeypatch.setattr(trainer, "code_hash", lambda: "different-scientific-release")
    with pytest.raises(ValueError, match="mismatch"):
        trainer.fit_baseline(config, banks, tmp_path, execution=execution)


def test_b_rejects_a_that_has_seen_excluded_subject(tmp_path):
    trainer.fit_baseline(task("A", (1, 2)), SyntheticBanks((1, 2)), tmp_path)
    with pytest.raises(ValueError, match="scope|source|subject"):
        trainer.fit_baseline(task("B", (1,)), SyntheticBanks((1,)), tmp_path)


def test_checkpoint_rejects_task_metadata_tampering(tmp_path):
    trainer.fit_baseline(task("A"), SyntheticBanks(), tmp_path)
    path = trainer.artifact_dir(tmp_path, "tiny-a") / "task.json"
    payload = json.loads(path.read_text())
    payload["source_subjects"] = [1]
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="binding|identity|scope|task"):
        trainer.load_baseline(tmp_path, "tiny-a", stage="A", epoch=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA encoder precision contract")
def test_cuda_encoder_precision_is_bf16_only_during_a():
    model = trainer.Baseline(task("A")["model_config"]).cuda()
    eeg = torch.randn(3, 4, 250, device="cuda")
    observed = []
    handle = model.eeg_encoder.channel_projection.register_forward_hook(
        lambda _module, _inputs, output: observed.append(output.dtype))
    try:
        for stage, expected in (("A", torch.bfloat16), ("B", torch.float32),
                                ("frozen", torch.float32)):
            model.configure_stage(stage)
            observed.clear()
            with torch.no_grad():
                cells = trainer.encode_cells(model, eeg, {"encoder_microbatch": 2})
            assert cells.dtype == torch.float32
            assert torch.isfinite(cells).all()
            assert len(observed) == 10 and set(observed) == {expected}
    finally:
        handle.remove()
