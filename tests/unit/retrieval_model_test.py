import math
from dataclasses import asdict

import pytest
import torch
from torch.nn import functional as F

from tsgeeg.models.config import CLIP_LAYERS, WINDOW_SLICES, ModelConfig, TrainConfig
from tsgeeg.retrieval.losses import balanced_symmetric_nce
from tsgeeg.models.grid import GRID_SIZES, grid_for
from tsgeeg.models.tsg import (Baseline, CorrectionHead, cell_correspondences,
                            corrected_log_posterior, factorized_scores)


@pytest.fixture(autouse=True)
def deterministic_small_tests():
    torch.set_num_threads(1)
    torch.manual_seed(1729)


def small_config(**changes):
    values = dict(channels=4, target_dim=8, token_dim=8, attention_heads=2,
                  correction_dim=16, correction_heads=4, correction_ff=32)
    values.update(changes)
    return ModelConfig(**values)


def head_inputs(queries=4, candidates=7, *, dtype=torch.float64, grid_size=5):
    n = grid_size
    z = torch.randn(queries, n, n, 8, dtype=dtype)
    logp = torch.randn(queries, n * n, dtype=dtype).log_softmax(-1).reshape(queries, n, n)
    cells = torch.randn(queries, candidates, n, n, dtype=dtype).tanh()
    return z, logp, cells


def active_head(grid_size=5):
    head = CorrectionHead(small_config(grid_size=grid_size)).double()
    with torch.no_grad():
        head.output.weight.normal_(std=0.1)
    return head


def test_locked_production_architecture_and_parameter_counts():
    base, head = Baseline(), CorrectionHead()
    assert sum(p.numel() for p in base.parameters()) == 1_866_267
    assert sum(p.numel() for p in head.parameters()) == 235_905
    assert CLIP_LAYERS == (6, 11, 16, 24, 32)
    assert WINDOW_SLICES == ((0, 50), (50, 100), (100, 150), (150, 200), (200, 250))
    ModelConfig().validate_production()
    TrainConfig().validate_production()
    with pytest.raises(ValueError, match="production"):
        small_config().validate_production()
    with pytest.raises(ValueError, match="kernel 7"):
        ModelConfig(kernel_size=3)
    with pytest.raises(ValueError, match="eta_train"):
        TrainConfig(eta_train=0)
    with pytest.raises(ValueError, match="eta_train"):
        TrainConfig(eta_train=0.2).validate_production()


def test_window_support_and_kernel_seven_receptive_field():
    model = Baseline(small_config()).eval()
    x = torch.randn(2, 4, 250)
    changed = x.clone()
    changed[:, :, 100:150] += torch.randn(2, 4, 50) * 3
    before, after = model.encode_cells(x), model.encode_cells(changed)
    torch.testing.assert_close(before[:, [0, 1, 3, 4]], after[:, [0, 1, 3, 4]], atol=0, rtol=0)
    assert not torch.allclose(before[:, 2], after[:, 2])
    blocks = model.eeg_encoder.blocks
    assert 1 + sum((b.depthwise.kernel_size[0] - 1) * b.depthwise.dilation[0] for b in blocks) == 43
    torch.testing.assert_close(before.norm(dim=-1), torch.ones(2, 5, 5))


def test_stage_gradient_boundaries_and_frozen_dropout():
    model = Baseline(small_config(dropout=0.2))
    x, visual = torch.randn(3, 4, 250), torch.randn(3, 5, 8)
    balanced_symmetric_nce(model(x, visual)["S"]).backward()
    assert model.eeg_encoder.channel_projection.weight.grad.abs().sum() > 0
    assert model.prior_logits.grad.abs().sum() > 0
    assert model.log_gamma.grad.abs() > 0
    assert model.evidence_vectors.grad is None
    model.zero_grad(set_to_none=True)
    assert model.configure_stage("B") == ("evidence_vectors",)
    model.train()
    assert not model.training and not model.eeg_encoder.training
    first, second = model(x, visual), model(x, visual)
    torch.testing.assert_close(first["U"], second["U"], atol=0, rtol=0)
    balanced_symmetric_nce(first["S"]).backward()
    assert model.evidence_vectors.grad.abs().sum() > 0
    assert all(p.grad is None for name, p in model.named_parameters() if name != "evidence_vectors")
    assert model.configure_stage("frozen") == ()
    model.train()
    assert not any(p.requires_grad for p in model.parameters()) and not model.training


def test_stage_a_excludes_restored_evidence_without_erasing_it():
    base = Baseline(small_config())
    u = F.normalize(torch.randn(3, 5, 5, 8), dim=-1)
    with torch.no_grad():
        base.evidence_vectors.normal_()
        base.prior_logits.normal_()
    stored = base.evidence_vectors.detach().clone()
    prior = base.prior_logits.flatten().log_softmax(-1).reshape(1, 5, 5).expand(3, -1, -1)
    torch.testing.assert_close(base.log_p0(u), prior)
    base.configure_stage("B")
    assert not torch.allclose(base.log_p0(u), prior)
    base.configure_stage("A")
    torch.testing.assert_close(base.evidence_vectors, stored, atol=0, rtol=0)
    torch.testing.assert_close(base.log_p0(u), prior)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_factorized_scores_and_gradients_equal_materialized_scores(n):
    u = F.normalize(torch.randn(3, n, n, 8, dtype=torch.float64), dim=-1).requires_grad_()
    w = F.normalize(torch.randn(4, n, 8, dtype=torch.float64), dim=-1).requires_grad_()
    p = torch.randn(3, n * n, dtype=torch.float64).softmax(-1).reshape(3, n, n).requires_grad_()
    direct = 7.0 * torch.einsum("nmql,nql->nm", cell_correspondences(u, w), p)
    factorized = factorized_scores(u, w, p, 7.0)
    torch.testing.assert_close(direct, factorized, atol=1e-12, rtol=1e-12)
    a = torch.autograd.grad(direct.square().sum(), (u, w, p), retain_graph=True)
    b = torch.autograd.grad(factorized.square().sum(), (u, w, p))
    for left, right in zip(a, b):
        torch.testing.assert_close(left, right, atol=1e-11, rtol=1e-11)


def test_pullback_and_cosines_preserve_per_depth_rotations_and_visual_scale():
    model = Baseline(small_config()).double()
    u = F.normalize(torch.randn(2, 5, 5, 8, dtype=torch.float64), dim=-1)
    visual = torch.randn(3, 5, 8, dtype=torch.float64)
    before = model.canonical_z(u)
    cells = cell_correspondences(u, model.project_visual(visual))
    rotations = torch.linalg.qr(torch.randn(5, 8, 8, dtype=torch.float64)).Q
    rotated = torch.einsum("nqli,loi->nqlo", u, rotations)
    with torch.no_grad():
        for l, layer in enumerate(model.visual_adapters):
            layer.weight.copy_((l + 0.3) * rotations[l] @ layer.weight)
    torch.testing.assert_close(before, model.canonical_z(rotated), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(cells, cell_correspondences(rotated, model.project_visual(visual)), atol=1e-12, rtol=1e-12)
    with torch.no_grad():
        model.visual_adapters[0].weight.zero_()
    with pytest.raises(ValueError, match="nonzero"):
        model.canonical_z(u)


def test_head_features_keep_aligned_candidate_cells_and_absolute_positions():
    head = CorrectionHead(small_config()).double()
    z, logp, cells = head_inputs()
    features = head.token_features(z, logp, 15.0)
    torch.testing.assert_close(features[..., :8], z.reshape(4, 25, 8))
    torch.testing.assert_close(features[..., 8], logp.reshape(4, 25) + math.log(25))
    torch.testing.assert_close(features[..., 9], features.new_full((4, 25), math.log(15) / math.log(100)))
    assert features[0, 0, 10].item() == pytest.approx(0.1)
    assert features[0, -1, 10].item() == pytest.approx(0.9)
    assert features[0, 0, 11].item() == pytest.approx(6 / 32)
    assert features[0, -1, 11].item() == pytest.approx(1.0)
    torch.testing.assert_close(head.candidate_features(cells, 15.0), 15 * cells.flatten(2))


def test_c0_is_identity_and_single_nce_starts_readout_then_candidate_branch():
    head = CorrectionHead(small_config()).double()
    z, logp, cells = (x.requires_grad_() for x in head_inputs(4, 4))
    gamma = torch.tensor(15.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    h = head(z, logp, gamma, cells)
    torch.testing.assert_close(h, torch.zeros_like(h), atol=0, rtol=0)
    corrected = corrected_log_posterior(logp.detach(), h, 0.1, 8)
    torch.testing.assert_close(corrected, logp.detach(), atol=1e-14, rtol=1e-14)
    # The frozen teacher also detaches the scoring path, as Stage C does.
    scores = gamma.detach() * torch.einsum("nmql,nql->nm", cells.detach(), corrected.exp())
    balanced_symmetric_nce(scores).backward()
    assert head.output.weight.grad.abs().sum() > 0
    assert head.candidate_input[0].weight.grad.abs().sum() == 0
    assert z.grad is logp.grad is cells.grad is gamma.grad is None
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    corrected = corrected_log_posterior(logp.detach(), head(z, logp, gamma, cells), 0.1, 8)
    scores = gamma.detach() * torch.einsum("nmql,nql->nm", cells.detach(), corrected.exp())
    balanced_symmetric_nce(scores).backward()
    assert head.input[0].weight.grad.abs().sum() > 0
    assert head.candidate_input[0].weight.grad.abs().sum() > 0
    assert head.candidate_attention.in_proj_weight.grad.abs().sum() > 0
    assert head.attention.linear1.weight.grad.abs().sum() > 0
    assert z.grad is logp.grad is cells.grad is gamma.grad is None


@pytest.mark.parametrize("n", GRID_SIZES)
def test_candidate_permutation_invariance_and_query_independence(n):
    head = active_head(n)
    z, logp, cells = head_inputs(4, 200, grid_size=n)
    original = head(z, logp, 15.0, cells)
    permutation = torch.randperm(200)
    reordered = head(z, logp, 15.0, cells[:, permutation])
    torch.testing.assert_close(original, reordered, atol=1e-12, rtol=1e-12)
    changed_z, changed_logp, changed_cells = z.clone(), logp.clone(), cells.clone()
    changed_z[1:] += 8
    changed_logp[1:] = torch.randn_like(changed_logp[1:]).flatten(1).log_softmax(-1).reshape(3, n, n)
    changed_cells[1:] *= -1
    changed = head(changed_z, changed_logp, 15.0, changed_cells)
    torch.testing.assert_close(original[0], changed[0], atol=0, rtol=0)
    assert not torch.allclose(original[1:], changed[1:])


def test_candidate_branch_is_effective_and_has_an_explicit_nested_ablation():
    head = active_head()
    z, logp, cells = head_inputs()
    full = head(z, logp, 15.0, cells)
    changed = head(z, logp, 15.0, -cells)
    assert not torch.allclose(full, changed)
    disabled = head(z, logp, 15.0, None, candidate_enabled=False)
    original_cell_head = head.output(head.attention(head.input(head.token_features(z, logp, 15.0)))).reshape(4, 5, 5)
    torch.testing.assert_close(disabled, original_cell_head, atol=0, rtol=0)
    torch.testing.assert_close(disabled, head(z, logp, 15.0, cells, candidate_enabled=False), atol=0, rtol=0)
    assert not torch.allclose(disabled, full)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_full_200_gallery_query_microbatch_preserves_complete_nce_and_gradients(n):
    whole, chunked = active_head(n), active_head(n)
    chunked.load_state_dict(whole.state_dict())
    z, logp, cells = head_inputs(200, 200, grid_size=n)

    def run(head, microbatch):
        pieces = []
        for start in range(0, len(z), microbatch):
            stop = start + microbatch
            h = head(z[start:stop], logp[start:stop], 15.0, cells[start:stop])
            p = corrected_log_posterior(logp[start:stop], h, 0.1, 8).exp()
            pieces.append(15 * torch.einsum("nmql,nql->nm", cells[start:stop], p))
        # Crucial: reverse normalization sees every query, after concatenation.
        scores = torch.cat(pieces)
        loss = balanced_symmetric_nce(scores)
        loss.backward()
        return scores.detach(), loss.detach()

    whole_scores, whole_loss = run(whole, 200)
    chunk_scores, chunk_loss = run(chunked, 17)
    torch.testing.assert_close(whole_scores, chunk_scores, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(whole_loss, chunk_loss, atol=1e-12, rtol=1e-12)
    for left, right in zip(whole.parameters(), chunked.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_within_and_eta_zero_are_exact_bypasses_with_unchanged_baseline_gradients(n):
    logits = torch.randn(3, n * n, dtype=torch.float64, requires_grad=True)
    logp = logits.log_softmax(-1).reshape(3, n, n)
    correction = torch.randn_like(logp, requires_grad=True)
    assert corrected_log_posterior(logp, None, 0.1, 1) is logp
    assert corrected_log_posterior(logp, None, 0.0, 9) is logp
    coefficients = torch.randn_like(logp)
    baseline = (logp.exp() * coefficients).sum()
    grad_base = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
    for eta, sources in ((0.1, 1), (0.0, 9)):
        result = corrected_log_posterior(logp, correction, eta, sources)
        grad, head_grad = torch.autograd.grad((result.exp() * coefficients).sum(),
                                            (logits, correction), retain_graph=True, allow_unused=True)
        torch.testing.assert_close(grad, grad_base, atol=0, rtol=0)
        assert head_grad is None


def test_posterior_odds_additive_gauge_scale_equivalence_and_gibbs_optimum():
    _, logp, _ = head_inputs()
    h = torch.randn_like(logp)
    eta = 0.1
    result = corrected_log_posterior(logp, h, eta, 9)
    torch.testing.assert_close(result.exp().sum((-1, -2)), torch.ones(4, dtype=torch.float64))
    torch.testing.assert_close(result, corrected_log_posterior(logp, h + 7, eta, 9))
    torch.testing.assert_close(result, corrected_log_posterior(logp, h / 3, eta * 3, 9))
    torch.testing.assert_close(result[:, 0, 0] - result[:, 3, 2],
                               logp[:, 0, 0] - logp[:, 3, 2] + eta * (h[:, 0, 0] - h[:, 3, 2]))
    alternative = torch.randn(4, 25, dtype=torch.float64).log_softmax(-1).reshape(4, 5, 5)

    def objective(lp):
        return (lp.exp() * (eta * h - lp + logp)).sum((-1, -2))

    gap = objective(result) - objective(alternative)
    kl = (alternative.exp() * (alternative - result)).sum((-1, -2))
    torch.testing.assert_close(gap, kl, atol=1e-12, rtol=1e-12)
    assert bool((gap >= 0).all())


def test_encoder_microbatch_and_bfloat16_numeric_boundaries():
    model = Baseline(small_config()).eval()
    eeg, visual = torch.randn(5, 4, 250), torch.randn(5, 5, 8)
    full, chunked = model.encode_cells(eeg), model.encode_cells(eeg, encoder_microbatch=2)
    torch.testing.assert_close(full, chunked, atol=1e-6, rtol=1e-6)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = model(eeg, visual, materialize_cells=True)
        head = CorrectionHead(small_config())
        h = head(model.canonical_z(output["U"]), output["logP0"], output["gamma"], output["C"])
        corrected = corrected_log_posterior(output["logP0"], h, 0.1, 8)
        loss = balanced_symmetric_nce(output["S"])
    assert all(output[name].dtype == torch.float32 for name in ("U", "W", "P0", "S", "C"))
    assert h.dtype == corrected.dtype == loss.dtype == torch.float32


def test_geometry_validation_rejects_wrong_head_grid_and_unapproved_grid():
    head = CorrectionHead(small_config())
    z, logp, cells = head_inputs(dtype=torch.float32)
    with pytest.raises(ValueError, match="25 canonical"):
        head(torch.randn(4, 10, 10, 8), logp, 15.0, cells)
    with pytest.raises(ValueError, match="correspondences"):
        head(z, logp, 15.0, torch.randn(4, 7, 10, 10))
    with pytest.raises(ValueError, match="query count"):
        head(z, logp, 15.0, cells[:2])
    with pytest.raises(ValueError, match="positive scalar"):
        head(z, logp, float("nan"), cells)
    with pytest.raises(ValueError, match="locked grid"):
        corrected_log_posterior(torch.randn(4, 49), torch.zeros(4, 49), 0.1, 9)
    with pytest.raises(ValueError, match="geometry"):
        corrected_log_posterior(logp, torch.zeros(1, 25), 0.1, 9)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_grid_geometry_physical_positions_uniform_prior_and_gradient_boundaries(n):
    config = small_config(grid_size=n)
    model = Baseline(config).double()
    head = CorrectionHead(config).double()
    eeg = torch.randn(3, 4, 250, dtype=torch.float64)
    visual = torch.randn(3, n, 8, dtype=torch.float64)
    output = model(eeg, visual, materialize_cells=True)
    assert output["U"].shape == (3, n, n, 8)
    assert output["C"].shape == (3, 3, n, n)
    torch.testing.assert_close(output["P0"], torch.full_like(output["P0"], 1 / (n * n)))
    positions = head.positions.reshape(n, n, 2)
    expected_times = torch.tensor(grid_for(n).window_midpoints, dtype=torch.float32).double()
    expected_depths = torch.tensor(config.clip_layers, dtype=torch.float32).double() / 32
    torch.testing.assert_close(positions[:, :, 0], expected_times[:, None].expand(n, n), atol=0, rtol=0)
    torch.testing.assert_close(positions[:, :, 1], expected_depths[None].expand(n, n), atol=0, rtol=0)
    z = model.canonical_z(output["U"])
    features = head.token_features(z, output["logP0"], output["gamma"])
    torch.testing.assert_close(features[..., config.target_dim], torch.zeros(3, n * n, dtype=torch.float64), atol=1e-14, rtol=0)
    balanced_symmetric_nce(output["S"]).backward()
    assert model.eeg_encoder.channel_projection.weight.grad.abs().sum() > 0
    assert model.prior_logits.grad.abs().sum() > 0
    assert model.evidence_vectors.grad is None
    model.zero_grad(set_to_none=True)
    assert model.configure_stage("B") == ("evidence_vectors",)
    balanced_symmetric_nce(model(eeg, visual)["S"]).backward()
    assert model.evidence_vectors.grad.abs().sum() > 0
    assert all(p.grad is None for key, p in model.named_parameters() if key != "evidence_vectors")


@pytest.mark.parametrize("n", GRID_SIZES)
def test_every_grid_window_is_independent_and_uses_absolute_sample_ids(n):
    model = Baseline(small_config(grid_size=n)).eval()
    eeg = torch.randn(2, 4, 250)
    before = model.encode_eeg(eeg)
    for q, (start, stop) in enumerate(model.config.window_slices):
        changed = eeg.clone()
        changed[:, :, start:stop] += 3 * torch.randn(2, 4, stop - start)
        after = model.encode_eeg(changed)
        unaffected = [index for index in range(n) if index != q]
        torch.testing.assert_close(before[:, unaffected], after[:, unaffected], atol=0, rtol=0)
        assert not torch.allclose(before[:, q], after[:, q])
        with pytest.raises(ValueError, match="absolute latency"):
            model.eeg_encoder(eeg[:, :, start:stop], sample_indices=torch.arange(start, stop) + 1,
                              stage_index=q)


@pytest.mark.parametrize("n", GRID_SIZES)
def test_all_grid_c0_and_training_preserve_teacher_detachment(n):
    head = CorrectionHead(small_config(grid_size=n)).double()
    z, logp, cells = (x.requires_grad_() for x in head_inputs(4, 4, grid_size=n))
    gamma = torch.tensor(15., dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.01)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        delta = head(z, logp, gamma, cells)
        if step == 0:
            torch.testing.assert_close(delta, torch.zeros_like(delta), atol=0, rtol=0)
        corrected = corrected_log_posterior(logp.detach(), delta, .1, 8)
        scores = gamma.detach() * torch.einsum("nmql,nql->nm", cells.detach(), corrected.exp())
        balanced_symmetric_nce(scores).backward()
        assert head.output.weight.grad.abs().sum() > 0
        if step:
            assert head.candidate_input[0].weight.grad.abs().sum() > 0
            assert head.attention.linear1.weight.grad.abs().sum() > 0
        assert z.grad is logp.grad is cells.grad is gamma.grad is None
        optimizer.step()
