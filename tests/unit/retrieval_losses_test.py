import math

import pytest
import torch
from torch.nn import functional as F

from tsgeeg.retrieval.losses import balanced_symmetric_nce
from tsgeeg.models.tsg import corrected_log_posterior
from tsgeeg.models.grid import GRID_SIZES


def test_square_nce_is_symmetric_cross_entropy():
    torch.manual_seed(27)
    scores = torch.randn(7, 7, dtype=torch.float64)
    expected = (F.cross_entropy(scores, torch.arange(7)) + F.cross_entropy(scores.T, torch.arange(7))) / 2
    torch.testing.assert_close(balanced_symmetric_nce(scores), expected)


def test_balanced_reverse_is_uniform_positive_kl_with_exact_margin_gradients():
    scores = torch.tensor([[4.0, 0.3], [-1.0, 0.8], [0.7, 2.0], [-0.4, 0.4]],
                          dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 0, 1, 1])
    parts = balanced_symmetric_nce(scores, targets, return_parts=True)
    responsibility = F.one_hot(targets, 2).to(scores.dtype) / 2
    log_v = scores.log_softmax(dim=0)
    kl = (responsibility * (-math.log(2) - log_v)).sum(0).mean()
    torch.testing.assert_close(parts["reverse"], kl)
    gradient = torch.autograd.grad(parts["reverse"], scores, retain_graph=True)[0]
    torch.testing.assert_close(gradient, (scores.softmax(dim=0) - responsibility) / 2)
    # A strong positive may be pushed down: balanced reverse distributes mass.
    assert gradient[0, 0] > 0 and gradient[1, 0] < 0
    no_constant = (-log_v[torch.arange(4), targets]).mean()
    torch.testing.assert_close(parts["reverse"], no_constant - math.log(2))
    no_constant_grad = torch.autograd.grad(no_constant, scores)[0]
    torch.testing.assert_close(gradient, no_constant_grad)


def test_query_replication_keeps_balanced_loss_and_summed_gradients():
    torch.manual_seed(13)
    scores = torch.randn(5, 5, dtype=torch.float64, requires_grad=True)
    baseline = balanced_symmetric_nce(scores)
    expected_grad = torch.autograd.grad(baseline, scores, retain_graph=True)[0]
    replicated = balanced_symmetric_nce(scores.repeat(3, 1), torch.arange(5).repeat(3))
    actual_grad = torch.autograd.grad(replicated, scores)[0]
    torch.testing.assert_close(replicated, baseline)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("grid_size", GRID_SIZES)
def test_direct_nce_posterior_gradient_is_centered_cell_score_gradient(grid_size):
    torch.manual_seed(29)
    n, gamma, eta = 6, 13.0, 0.1
    cell_count = grid_size ** 2
    logp = torch.randn(n, cell_count, dtype=torch.float64).log_softmax(-1)
    h = torch.randn(n, cell_count, dtype=torch.float64, requires_grad=True)
    cells = torch.randn(n, n, cell_count, dtype=torch.float64).tanh()
    p = corrected_log_posterior(logp, h, eta, 8).exp()
    scores = gamma * torch.einsum("ija,ia->ij", cells, p)
    loss = balanced_symmetric_nce(scores)
    score_gradient, actual = torch.autograd.grad(loss, (scores, h))
    g = gamma * torch.einsum("ij,ija->ia", score_gradient, cells)
    expected = eta * p * (g - (p * g).sum(-1, keepdim=True))
    torch.testing.assert_close(actual, expected, atol=1e-14, rtol=1e-13)
    torch.testing.assert_close(actual.sum(-1), torch.zeros(n, dtype=torch.float64), atol=1e-14, rtol=0)
    assert actual.abs().sum() > 0


def test_finite_extreme_logits_and_invalid_nce_inputs():
    scores = torch.tensor([[10000.0, -10000.0], [-10000.0, 10000.0]], requires_grad=True)
    loss = balanced_symmetric_nce(scores)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(scores.grad).all()
    with pytest.raises(ValueError, match="explicit targets"):
        balanced_symmetric_nce(torch.zeros(4, 2))
    with pytest.raises(ValueError, match="positive EEG"):
        balanced_symmetric_nce(torch.zeros(4, 2), [0, 0, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        balanced_symmetric_nce(torch.full((2, 2), float("nan")))
