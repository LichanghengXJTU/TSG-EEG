"""Direct full-gallery NCE, source isolation, exact C recovery and replay."""
import copy
import json
import shutil

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tsgeeg.retrieval import trainer
from tsgeeg.retrieval.io import atomic_torch, file_hash
from tsgeeg.models.tsg import CorrectionHead, cell_correspondences, corrected_log_posterior, factorized_scores
from tsgeeg.retrieval.synthetic import SyntheticBanks, task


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


def c_task():
    spec = task("C")
    spec.update(baseline_task_id="final-b", teacher_pairs=[
        {"heldout_subject": held, "teacher_task_id": f"teacher-without-{held}-b"} for held in (1, 2)])
    return spec


def c_banks():
    return SyntheticBanks((1, 2), n=201, panel_size=200)


@pytest.fixture(scope="module")
def prepared_immutable_dependencies(tmp_path_factory):
    torch.set_num_threads(1)
    root = tmp_path_factory.mktemp("tsg_eeg-c-dependencies")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(trainer, "code_hash", lambda: "test-scientific-release")
        for sources, prefix in (((1, 2), "final"), ((2,), "teacher-without-1"), ((1,), "teacher-without-2")):
            banks = SyntheticBanks(sources, n=201, panel_size=200)
            a, b = task("A", sources), task("B", sources)
            a["task_id"], b["task_id"] = prefix + "-a", prefix + "-b"
            b["baseline_task_id"] = a["task_id"]
            trainer.fit_baseline(a, banks, root)
            trainer.fit_baseline(b, banks, root)
    return root


@pytest.fixture(autouse=True)
def stable_execution(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(trainer, "code_hash", lambda: "test-scientific-release")


def clone_dependencies(original, destination):
    shutil.copytree(original, destination)
    return destination


def read_resume(root):
    return torch.load(trainer.artifact_dir(root, "tiny-c") / "resume.pt", weights_only=False)


def test_full200_nce_matches_direct_both_direction_loss_and_gradient_with_microbatch():
    torch.manual_seed(37)
    head = CorrectionHead(task("C")["model_config"])
    # Nonzero weights test all paths, not only the zero-initialized output layer.
    with torch.no_grad():
        for parameter in head.parameters():
            parameter.normal_(0, 0.08)
    full_head = copy.deepcopy(head)
    z = torch.randn(200, 5, 5, 8)
    logp = torch.randn(200, 25).log_softmax(-1).reshape(200, 5, 5)
    cells = torch.randn(200, 200, 5, 5).tanh()
    gamma = torch.tensor(7.)
    parts, _ = trainer.correction_nce(head, z, logp, gamma, cells,
        eta_train=0.1, source_count=2, execution={"correction_microbatch": 37})
    delta = full_head(z, logp, gamma, cells)
    posterior = corrected_log_posterior(logp, delta, 0.1, 2).exp()
    scores = gamma * torch.einsum("nql,nmql->nm", posterior, cells)
    target = torch.arange(200)
    direct = (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2
    torch.testing.assert_close(parts["total"], direct, rtol=2e-6, atol=2e-6)
    parts["total"].backward()
    direct.backward()
    for actual, expected in zip(head.parameters(), full_head.parameters()):
        assert (actual.grad is None) == (expected.grad is None)
        if actual.grad is not None:
            torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-4, atol=2e-7)


@pytest.mark.parametrize("pause_after", [1, 2])
def test_c_resume_exact_model_optimizer_scheduler_rng_history(tmp_path, prepared_immutable_dependencies, pause_after):
    full = clone_dependencies(prepared_immutable_dependencies, tmp_path / "full")
    interrupted = clone_dependencies(prepared_immutable_dependencies, tmp_path / "interrupted")
    execution = {"correction_microbatch": 73}
    trainer.fit_correction(c_task(), c_banks(), full, execution=execution)
    result = trainer.fit_correction(c_task(), c_banks(), interrupted, execution=execution, max_steps=pause_after)
    assert result["state"] == "paused"
    trainer.fit_correction(c_task(), c_banks(), interrupted, execution=execution)
    first, second = read_resume(full), read_resume(interrupted)
    for key in ("model", "optimizer", "scheduler", "rng", "history", "epoch", "batch", "step", "sums", "count"):
        assert_same(first[key], second[key])
    for epoch in range(3):
        a = torch.load(trainer.epoch_path(full, "tiny-c", "C", epoch), weights_only=False)
        b = torch.load(trainer.epoch_path(interrupted, "tiny-c", "C", epoch), weights_only=False)
        assert_same(a["head"], b["head"])
        assert "mu" not in a and "utility_dependencies" not in a
    assert first["step"] == 4  # Two complete panels including fillers per epoch.


def test_c_one_step_is_equal_source_full_panel_gradient_including_fillers(tmp_path, prepared_immutable_dependencies):
    root = clone_dependencies(prepared_immutable_dependencies, tmp_path / "run")
    banks, spec = c_banks(), c_task()
    execution = {"correction_microbatch": 67}
    trainer.fit_correction(spec, banks, root, execution=execution, max_steps=1)
    actual = read_resume(root)
    # Reconstruct exactly one independently written direct optimizer step.
    mc, tc = trainer._config(spec)
    torch.manual_seed(spec["seed"])
    head = CorrectionHead(mc)
    optimizer = trainer._optimizer(head, tc.lr_c, tc)
    panel = banks.schedule.panel(0, 0)
    assert len(panel.indices) == 200 and panel.filler.any()
    optimizer.zero_grad(set_to_none=True)
    for pair in spec["teacher_pairs"]:
        teacher = trainer.load_baseline(root, pair["teacher_task_id"], epoch=2)
        with torch.no_grad():
            u = trainer.encode_cells(teacher, banks.eeg([pair["heldout_subject"]], panel.indices, "cpu"), {})
            w = teacher.project_visual(torch.tensor(banks.visual[panel.indices]))
            cells = cell_correspondences(u, w)
            z, lp, gamma = teacher.canonical_z(u), teacher.log_p0(u), teacher.effective_gamma()
        delta = trainer.correction_output(head, z, lp, gamma, cells, execution)
        p = corrected_log_posterior(lp, delta, 0.1, 2).exp()
        scores = gamma * torch.einsum("nql,nmql->nm", p, cells)
        target = torch.arange(200)
        loss = 0.5 * (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target))
        (loss / 2).backward()
    optimizer.step()
    for name, value in head.state_dict().items():
        # A common scalar readout bias is a softmax gauge. The mathematically
        # zero gradient has tiny reduction-dependent FP32 residue amplified
        # by Adam; compare identifiable parameters and posterior outputs.
        if name != "output.bias":
            torch.testing.assert_close(actual["model"][name], value, rtol=3e-5, atol=3e-7)
    saved_head = copy.deepcopy(head)
    saved_head.load_state_dict(actual["model"])
    with torch.no_grad():
        expected_p = corrected_log_posterior(lp, head(z, lp, gamma, cells), .1, 2)
        actual_p = corrected_log_posterior(lp, saved_head(z, lp, gamma, cells), .1, 2)
    torch.testing.assert_close(actual_p, expected_p, rtol=1e-6, atol=1e-6)


def test_c_only_updates_head_preserves_dependencies_and_exact_bypass(tmp_path, prepared_immutable_dependencies, monkeypatch):
    root = clone_dependencies(prepared_immutable_dependencies, tmp_path / "run")
    before = {p.relative_to(root): file_hash(p) for p in (root / "artifacts").glob("*/epochs/*.pt")}
    loaded, original = [], trainer.load_baseline
    def observe(*args, **kwargs):
        model = original(*args, **kwargs)
        loaded.append(model)
        return model
    monkeypatch.setattr(trainer, "load_baseline", observe)
    trainer.fit_correction(c_task(), c_banks(), root)
    assert loaded and all(not m.training and all(not p.requires_grad and p.grad is None for p in m.parameters()) for m in loaded)
    assert all(file_hash(root / path) == sha for path, sha in before.items())
    baseline, head = trainer.load_predictor(root, "tiny-c", "C", 2)
    banks, rows = c_banks(), np.arange(7)
    eeg, visual = banks.eeg([3], rows, "cpu"), torch.tensor(banks.visual[rows])
    with torch.no_grad():
        u, w = trainer.encode_cells(baseline, eeg, {}), baseline.project_visual(visual)
        expected = factorized_scores(u, w, baseline.log_p0(u).exp(), baseline.effective_gamma())
    def forbidden(*args, **kwargs):
        raise AssertionError("bypassed head was called")
    monkeypatch.setattr(head, "forward", forbidden)
    for eta, count in ((0., 2), (0.1, 1)):
        result = trainer.predict(baseline, head, eeg, visual, eta=eta, source_count=count, return_details=True)
        torch.testing.assert_close(result["scores"], expected, atol=0, rtol=0)
        assert result["log_posterior"] is result["log_p0"]


@pytest.mark.parametrize("error", ["missing", "wrong_cohort", "teacher_A", "teacher_B", "pca"])
def test_c_rejects_invalid_oof_or_modified_teacher_chain(tmp_path, prepared_immutable_dependencies, error):
    root = clone_dependencies(prepared_immutable_dependencies, tmp_path / "run")
    spec, banks = c_task(), c_banks()
    if error == "missing":
        spec["teacher_pairs"] = spec["teacher_pairs"][:1]
    elif error == "wrong_cohort":
        spec["teacher_pairs"][0]["teacher_task_id"] = "final-b"
    elif error in {"teacher_A", "teacher_B"}:
        stage = error[-1]
        path = trainer.epoch_path(root, "teacher-without-1-" + stage.lower(), stage, 2)
        value = torch.load(path, weights_only=False)
        tensor = value["model"]["prior_logits"] if stage == "A" else value["evidence_vectors"]
        tensor[0, 0] += 0.1
        atomic_torch(path, value)
    else:
        old = banks.binding()
        banks.binding = lambda: {**old, "pca_sha256": "changed-pca"}
    with pytest.raises(ValueError, match="OOF|source|teacher|dependency|changed|hash|PCA|scope|exclude"):
        trainer.fit_correction(spec, banks, root)


def test_c_save_load_all_epochs_evaluation_and_diagnostic_artifacts(tmp_path, prepared_immutable_dependencies):
    root = clone_dependencies(prepared_immutable_dependencies, tmp_path / "run")
    trainer.fit_correction(c_task(), c_banks(), root)
    banks = c_banks()
    banks.validation_panels = (np.arange(5), np.arange(5, 10))
    baseline, head = trainer.load_predictor(root, "tiny-c", "C", 2)
    ids = banks.validation_panels[0]
    expected = trainer.predict(baseline, head, banks.eeg([3], ids, "cpu"), torch.tensor(banks.visual[ids]), eta=.1, source_count=2)
    spec = {"task_id": "eval-c", "checkpoint_task_id": "tiny-c", "stage": "C", "seed": 71,
        "evaluation_subject": 3, "selection_scope": "development", "source_subjects": [1, 2],
        "checkpoint_epochs": [1, 2], "hparams": {"eta": .1}, "selector_routes": ["strict_loso"], "diagnostics": True}
    assert trainer.evaluate(spec, banks, root)["record_count"] == 2
    out = trainer.artifact_dir(root, "eval-c")
    np.testing.assert_array_equal(np.load(out / "C02_scores.npy")[0], expected.numpy())
    assert np.load(out / "C02_posterior.npy").shape == (2, 5, 5, 5)
    ranks = np.load(out / "C02_query_ranks.npy")
    assert ranks.shape == (2, 5) and np.all((ranks >= 1) & (ranks <= 5))
    diagnostics = json.loads((out / "C02_diagnostics.json").read_text())
    assert set(diagnostics["counterfactuals"]) == {"eta_zero", "shuffle_delta", "shuffle_support", "candidate_disabled"}
    assert len(diagnostics["cells"][0]["top1"]) == 25
    before = json.loads((out / "records.json").read_text())
    trainer.evaluate(spec, banks, root)
    assert before == json.loads((out / "records.json").read_text())


def test_eta_replay_uses_once_computed_hash_bound_evidence_and_zero_bypasses(tmp_path, prepared_immutable_dependencies, monkeypatch):
    root = clone_dependencies(prepared_immutable_dependencies, tmp_path / "run")
    trainer.fit_correction(c_task(), c_banks(), root)
    banks = c_banks()
    banks.validation_panels = (np.arange(6),)
    spec = {"task_id": "eval-first", "checkpoint_task_id": "tiny-c", "stage": "C", "seed": 71,
        "evaluation_subject": 3, "selection_scope": "development", "source_subjects": [1, 2],
        "checkpoint_epochs": [2], "hparams": {"eta": .1}, "selector_routes": [], "diagnostics": False}
    original, calls = trainer.correction_output, []
    def observed(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(trainer, "correction_output", observed)
    trainer.evaluate(spec, banks, root)
    assert len(calls) == 1
    calls.clear()
    second = {**spec, "task_id": "eval-second", "hparams": {"eta": .3}}
    trainer.evaluate(second, banks, root)
    assert calls == []
    third = {**spec, "task_id": "eval-zero", "hparams": {"eta": 0.}}
    trainer.evaluate(third, banks, root)
    assert calls == []
    caches = list((root / "evaluation_evidence").glob("*/manifest.json"))
    assert len(caches) == 1
    identity = json.loads(caches[0].read_text())["identity"]
    assert "evaluation_data" in identity["binding"] and "cells_sha256" in identity and "z_sha256" in identity
    assert "eta" not in identity["binding"]
    path = caches[0].with_name("h.npy")
    value = np.load(path)
    value[0, 0, 0] += 1
    np.save(path, value)
    with pytest.raises(ValueError, match="cache changed"):
        trainer.evaluate(second, banks, root)
