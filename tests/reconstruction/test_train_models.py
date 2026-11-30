from pathlib import Path
import sys

import pytest
import torch
from torch import nn
from torch.nn import functional as F


from tsgeeg.reconstruction.models import TSGBrain, ReconSystem, configure_determinism, seed_everything, symmetric_nce
from tsgeeg.reconstruction.train import make_optimizer, parameter_groups, state_sha


class Teacher(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.projections = nn.ModuleDict({k: nn.Linear(v, 1024) for k, v in widths.items()})
        self.dropout = nn.Dropout(.5)
        self.norm = nn.LayerNorm(1024)

    def forward(self, **branches):
        return self.norm(self.dropout(sum(self.projections[k](x) for k, x in branches.items())))


class ViEEGBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList([nn.Linear(12, 1024) for _ in range(3)])

    def forward(self, x):
        x = x.flatten(1)
        return tuple(layer(x) for layer in self.projections)


@pytest.fixture(autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_exact_replay_kernel_contract_is_strict_and_does_not_reseed(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    torch.manual_seed(301)
    before = torch.random.get_rng_state().clone()
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(False)
    configure_determinism()
    assert torch.equal(before, torch.random.get_rng_state())
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    with pytest.raises(ValueError, match="CUBLAS_WORKSPACE_CONFIG"):
        configure_determinism()


@pytest.mark.parametrize("route_id", ["tsg_eeg_g63_main", "tsg_eeg_g63_control"])
def test_tsg_eeg_entire_eeg_path_receives_condition_gradient_without_old_fuser(route_id):
    seed_everything(13)
    widths = {"h": 12, "b": 6, "v": 12}
    brain = TSGBrain({"channels": 3, "target_dim": 8, "token_dim": 8, "attention_heads": 2, "dropout": .0})
    model = ReconSystem(route_id, brain, Teacher(widths), widths).train()
    before = state_sha(model.teacher.state_dict())
    eeg = torch.randn(5, 3, 250)
    visual = torch.randn(5, 30)
    losses = model.compute_loss(eeg, visual, raw5=torch.randn(5, 5, 8), alpha_mse=.1)
    losses["loss_condition"].backward()
    for name in ("eeg_encoder", "stage_adapters", "level_adapters", "raw_decoders", "condition_head"):
        params = list(getattr(brain, name).parameters())
        assert params and all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), name
        assert sum(float(p.grad.abs().sum()) for p in params) > 0, name
    for p in (brain.prior_logits, brain.evidence_vectors):
        assert p.grad is not None and float(p.grad.abs().sum()) > 0
    assert all(p.grad is None and not p.requires_grad for p in model.teacher.parameters())
    assert state_sha(model.teacher.state_dict()) == before
    assert not model.teacher.training
    assert not any("fusion" in n or "teacher" in n for n in model.brain_state_dict())
    assert hasattr(model, "logit_scale_cell") == route_id.endswith("_main")
    model.eval()
    assert torch.equal(model.encode_condition(eeg), model.encode_condition(eeg))
    assert model.encode_condition(eeg).dtype == torch.float32


def test_tsg_eeg_mse_is_raw_pre_adapter_mean_not_normalized_loss():
    seed_everything(1)
    widths = {"h": 5}
    model = ReconSystem("tsg_eeg_g63_main", TSGBrain({"channels": 3, "target_dim": 8, "token_dim": 8,
                        "attention_heads": 2, "dropout": 0.}), Teacher(widths), widths).eval()
    eeg, visual, raw = torch.randn(4, 3, 250), torch.randn(4, 5), torch.randn(4, 5, 8)
    z, target = model.encode_condition(eeg), model.image_condition(visual)
    result = model.compute_loss(eeg, visual, raw5=raw, alpha_mse=1.)
    assert torch.equal(result["loss_mse"], F.mse_loss(z, target))
    assert torch.equal(result["loss"], result["loss_condition"] + result["loss_cell"] + result["loss_mse"])


def test_vieeg_frozen_fuser_is_differentiable_on_prediction_only():
    seed_everything(22)
    widths = {"raw": 1024, "foreground": 1024, "mask": 1024}
    model = ReconSystem("vieeg_paper_g63_control", ViEEGBrain(), Teacher(widths), widths).train()
    eeg, visual = torch.randn(6, 3, 4), torch.randn(6, 3, 1024)
    frozen = state_sha(model.teacher.state_dict())
    target = model.image_condition(visual)
    assert not target.requires_grad
    assert torch.equal(target, model.image_condition(visual))
    prediction = model.encode_condition(eeg)
    assert prediction.requires_grad
    prediction.retain_grad()
    loss = symmetric_nce(F.normalize(prediction, dim=-1) @ F.normalize(target, dim=-1).T)
    loss.backward()
    assert prediction.grad is not None
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.brain.parameters())
    assert all(p.grad is None for p in model.teacher.parameters())
    assert state_sha(model.teacher.state_dict()) == frozen


def test_native_vieeg_one_way_joint_objective_and_optimizer_are_preserved():
    seed_everything(8)
    widths = {"raw": 1024, "foreground": 1024, "mask": 1024}
    model = ReconSystem("vieeg_release_g63_main", ViEEGBrain(), Teacher(widths), widths)
    eeg, visual = torch.randn(6, 3, 4), torch.randn(6, 3, 1024)
    p = F.normalize(torch.cat([F.normalize(x, dim=-1) for x in model.brain(eeg.unsqueeze(1))], -1), dim=-1)
    v = F.normalize(torch.cat([F.normalize(visual[:, i], dim=-1) for i in range(3)], -1), dim=-1)
    expected = F.cross_entropy(model.logit_scale.exp() * (p @ v.T), torch.arange(6))
    assert torch.equal(model.compute_loss(eeg, visual)["loss"], expected)
    optimizer, scheduler, contract = make_optimizer(model, model.route_id, .0002, 17)
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.defaults["betas"] == (.5, .999)
    assert scheduler.T_max == 80 and contract["max_grad_norm"] is None


def test_common_grouping_excludes_conv_bias_while_native_tsg_keeps_it():
    model = nn.Sequential(nn.Conv1d(3, 4, 1), nn.LayerNorm(4), nn.Linear(4, 2))
    common = parameter_groups(model)
    native = parameter_groups(model, native_tsg=True)
    assert id(model[0].bias) in {id(p) for p in common[1]["params"]}
    assert id(model[0].bias) in {id(p) for p in native[0]["params"]}
    for p in model[1].parameters():
        assert id(p) in {id(p) for p in common[1]["params"]}


def test_control_temperatures_are_hive_unclamped():
    widths = {"h": 4}
    model = ReconSystem("hive_h14_g17", nn.Linear(4, 1024), Teacher(widths), widths)
    assert float(model.logit_scale.detach()) == pytest.approx(2.6592)
    with torch.no_grad():
        model.logit_scale.fill_(5)
    assert model.logit_scale.exp() > 100
    assert not hasattr(model, "logit_scale_cell")


def test_common_tsg_eeg_internal_l2_is_fp32_between_bf16_projections(monkeypatch):
    from tsgeeg.reconstruction import models
    monkeypatch.setattr(models, 'autocast_for', lambda device, enabled:
        torch.autocast(device_type='cpu', dtype=torch.bfloat16, enabled=enabled))
    seed_everything(17)
    brain = TSGBrain({'channels': 3, 'target_dim': 8, 'token_dim': 8, 'attention_heads': 2, 'dropout': 0.})
    projected_dtypes = []
    hook = brain.level_adapters[0].register_forward_hook(lambda module, inputs, output: projected_dtypes.append(output.dtype))
    output = brain(torch.randn(3, 3, 250), common_precision=True)
    hook.remove()
    assert projected_dtypes == [torch.bfloat16]
    assert output['U'].dtype == torch.float32
    assert output['r'].dtype == torch.bfloat16 and output['z_b'].dtype == torch.bfloat16
    assert torch.allclose(output['U'].norm(dim=-1), torch.ones(3, 5, 5), atol=1e-6, rtol=0)
