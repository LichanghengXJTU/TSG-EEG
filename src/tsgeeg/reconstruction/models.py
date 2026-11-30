"""EEG models for unified reconstruction. Every public condition is before the frozen adapter.

The TSG-EEG image target is the HIVE-H14 teacher. TSG-EEG's five raw targets are used
only by its auxiliary correspondence loss; the condition head predicts the frozen HIVE teacher directly.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .io import canonical_sha, import_sources, read_json, sha
from .protocol import ROUTES


def configure_determinism():
    """Fix CUDA kernel selection for exact checkpoint replay, without reseeding.

    The workspace setting precedes the first CUDA operation. A conflicting
    process environment is an error rather than an unrecorded fallback.
    """
    workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if workspace != ":4096:8":
        raise ValueError("Exact replay requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": workspace,
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def seed_everything(seed):
    configure_determinism()
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_for(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=bool(enabled and device.type == "cuda"))


def symmetric_nce(scores):
    labels = torch.arange(len(scores), device=scores.device)
    return (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels)) * .5


def tsg_symmetric_nce(scores):
    """Preserve the native TSG-EEG reduction for a square, unique-image panel."""
    scores = scores.float()
    positives = scores.diag()
    return .5 * ((torch.logsumexp(scores, 1) - positives).mean()
                 + (torch.logsumexp(scores, 0) - positives).mean())


class TSGBrain(nn.Module):
    def __init__(self, model_config=None):
        super().__init__()
        from tsgeeg.models import ModelConfig, WINDOW_SLICES, SegmentEEGEncoder
        self.config = ModelConfig.from_value(model_config)
        c = self.config
        self.eeg_encoder = SegmentEEGEncoder(c)
        self.stage_adapters = nn.ModuleList([nn.Linear(c.token_dim, c.target_dim, bias=False) for _ in range(5)])
        self.level_adapters = nn.ModuleList([nn.Linear(c.target_dim, c.target_dim, bias=False) for _ in range(5)])
        self.raw_decoders = nn.ModuleList([nn.Linear(c.target_dim, c.target_dim, bias=False) for _ in range(5)])
        self.prior_logits = nn.Parameter(torch.zeros(5, 5))
        self.evidence_vectors = nn.Parameter(torch.zeros(5, c.target_dim))
        self.condition_head = nn.Sequential(nn.Linear(5 * c.target_dim, 1024), nn.LayerNorm(1024, eps=1e-6))
        self.window_slices = WINDOW_SLICES
        for q, (start, stop) in enumerate(WINDOW_SLICES):
            self.register_buffer(f"window_{q}", torch.arange(start, stop, dtype=torch.long))

    def _windows(self, eeg):
        with sdpa_kernel(SDPBackend.MATH), autocast_for(eeg.device, True):
            return torch.stack([self.eeg_encoder(eeg[:, :, start:stop],
                                sample_indices=getattr(self, f"window_{q}"), stage_index=q)
                                for q, (start, stop) in enumerate(self.window_slices)], 1)

    def forward(self, eeg, *, common_precision=False, microbatch=64):
        if eeg.ndim != 3 or eeg.shape[1:] != (self.config.channels, 250) or not len(eeg):
            raise ValueError("TSG-EEG expects EEG [B,channels,250]")
        if eeg.dtype != torch.float32 or microbatch < 1:
            raise ValueError("TSG-EEG EEG must be FP32 and microbatch positive")
        pieces = []
        for x in eeg.split(microbatch):
            if self.training and torch.is_grad_enabled():
                pieces.append(checkpoint(self._windows, x, use_reentrant=False, preserve_rng_state=True))
            else:
                pieces.append(self._windows(x))
        # Native main: BF16 encoder, FP32 head/loss. Common control follows
        # the same whole-model BF16 autocast contract as the HIVE routes.
        with autocast_for(eeg.device, common_precision):
            e = torch.cat(pieces).float()
            adapted = torch.stack([layer(e[:, q]) for q, layer in enumerate(self.stage_adapters)], 1)
            projected = torch.stack([layer(adapted) for layer in self.level_adapters], 2)
            # Every explicit feature L2 normalization uses FP32, including
            # TSG-EEG's internal routing features under the common BF16 forward.
            with torch.autocast(device_type=eeg.device.type, enabled=False):
                u = F.normalize(projected.float(), dim=-1)
            raw = torch.stack([layer(u[:, :, l]) for l, layer in enumerate(self.raw_decoders)], 2)
            gate_logits = self.prior_logits[None] + torch.einsum("nqld,ld->nql", u.detach(), self.evidence_vectors)
            p = gate_logits.flatten(1).softmax(-1).reshape(-1, 5, 5)
            depth_raw = 5 * torch.einsum("nql,nqld->nld", p, raw)
            z = self.condition_head(depth_raw.flatten(1))
        return {"z_b": z, "P": p, "r": raw, "U": u, "depth_raw": depth_raw}


class ReconSystem(nn.Module):
    """A complete trainable EEG path plus a frozen, differentiable teacher.

    Freezing parameters is deliberately distinct from disabling autograd:
    ViEEG control gradients must pass through ``teacher`` on predictions.
    """
    def __init__(self, route_id, brain, teacher, branch_dims, *, logit_scale=None):
        super().__init__()
        self.route_id = route_id
        self.route = ROUTES[route_id]
        self.family = self.route["family"]
        self.common = route_id.endswith("_control") or self.family == "hive"
        self.brain = brain
        self.teacher = teacher.requires_grad_(False).eval().float()
        self.branch_dims = dict(branch_dims)
        initial = 2.6592 if self.common else math.log(1 / .07)
        self.logit_scale = logit_scale if logit_scale is not None else nn.Parameter(torch.tensor(initial))
        if self.common:
            with torch.no_grad():
                self.logit_scale.fill_(2.6592)
        if self.family == "tsg_eeg" and not self.common:
            self.logit_scale_cell = nn.Parameter(torch.tensor(math.log(1 / .07)))

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        return self

    def split_visual(self, visual):
        if isinstance(visual, dict):
            if set(visual) != set(self.branch_dims):
                raise ValueError("Visual branch identities differ from frozen prior")
            return {k: visual[k] for k in self.branch_dims}
        if self.family == "vieeg":
            if visual.ndim != 3 or visual.shape[1:] != (3, 1024):
                raise ValueError("ViEEG visual targets must be [B,3,1024]")
            return {k: visual[:, i] for i, k in enumerate(self.branch_dims)}
        if visual.ndim != 2 or visual.shape[1] != sum(self.branch_dims.values()):
            raise ValueError("HIVE visual targets must concatenate the pinned raw branches")
        pieces = visual.split(tuple(self.branch_dims.values()), dim=-1)
        return dict(zip(self.branch_dims, pieces))

    def _eeg_outputs(self, eeg, *, need_condition=True):
        with autocast_for(eeg.device, self.common):
            if self.family == "tsg_eeg":
                return self.brain(eeg, common_precision=self.common)
            if self.family == "hive":
                return {"z_b": self.brain(eeg)}
            # Native ViEEG has BatchNorm: forward the entire statistical batch.
            branches = self.brain(eeg.unsqueeze(1))
            if len(branches) != 3:
                raise ValueError("ViEEG must return raw/foreground/mask EEG branches")
            with torch.autocast(device_type=eeg.device.type, enabled=False):
                normalized = [F.normalize(b.float(), dim=-1) for b in branches]
            out = {"branches": normalized}
            if need_condition:
                out["z_b"] = self.teacher(**dict(zip(self.branch_dims, normalized)))
            return out

    def encode_condition(self, eeg):
        """Return pre-adapter vectors. Caller chooses train/inference grad mode."""
        z = self._eeg_outputs(eeg)["z_b"]
        if z.ndim != 2 or z.shape != (len(eeg), 1024):
            raise ValueError("Condition must be [B,1024]")
        return z.float()

    @torch.no_grad()
    def image_condition(self, visual):
        branches = self.split_visual(visual)
        device = next(iter(branches.values())).device
        with autocast_for(device, self.common):
            return self.teacher(**branches)

    def compute_loss(self, eeg, visual, *, raw5=None, alpha_mse=0.):
        native_vieeg = self.family == "vieeg" and not self.common
        with autocast_for(eeg.device, self.common):
            output = self._eeg_outputs(eeg, need_condition=not native_vieeg)
            if native_vieeg:
                pred = F.normalize(torch.cat(output["branches"], dim=-1), dim=-1)
                truth = F.normalize(torch.cat([F.normalize(v, dim=-1) for v in self.split_visual(visual).values()], -1), dim=-1)
                scores = self.logit_scale.exp() * (pred @ truth.T)
                loss = F.cross_entropy(scores, torch.arange(len(eeg), device=eeg.device))
                return {"loss": loss, "loss_native": loss}
            truth = self.image_condition(visual).detach()
            z = output["z_b"]
        if self.common:
            # A common BF16 forward does not imply BF16 similarity arithmetic.
            # Normalize, form the full matrix and reduce NCE in FP32 for every
            # common route, including the four reused HIVE main routes.
            with torch.autocast(device_type=eeg.device.type, enabled=False):
                z, truth = z.float(), truth.float()
                scores = self.logit_scale.exp() * (F.normalize(z, dim=-1) @ F.normalize(truth, dim=-1).T)
                loss = symmetric_nce(scores)
                return {"loss": loss, "loss_condition": loss}
        with torch.autocast(device_type=eeg.device.type, enabled=False):
            if raw5 is None or raw5.shape != (len(eeg), 5, self.brain.config.target_dim):
                raise ValueError("Native TSG-EEG requires matching five-depth raw cell targets")
            if not math.isfinite(float(alpha_mse)) or alpha_mse < 0:
                raise ValueError("MSE coefficient must be finite and nonnegative")
            z, truth, raw5 = z.float(), truth.float(), raw5.detach().float()
            scores_z = self.logit_scale.exp().clamp(1, 100) * (F.normalize(z, dim=-1) @ F.normalize(truth, dim=-1).T)
            mixed = (F.normalize(output["r"].float(), dim=-1) * output["P"][..., None]).sum(1)
            scores_cell = self.logit_scale_cell.exp().clamp(1, 100) * torch.einsum("nld,mld->nm", mixed, F.normalize(raw5, dim=-1))
            lz, lc = tsg_symmetric_nce(scores_z), tsg_symmetric_nce(scores_cell)
            mse = F.mse_loss(z, truth, reduction="mean")
            return {"loss": lz + lc + float(alpha_mse) * mse,
                    "loss_condition": lz, "loss_cell": lc, "loss_mse": mse}

    def brain_state_dict(self):
        return {k: v.detach().contiguous().cpu().clone() for k, v in self.state_dict().items()
                if not k.startswith("teacher.")}

    def load_brain_state_dict(self, state):
        if any(k.startswith("teacher.") for k in state):
            raise ValueError("EEG checkpoint cannot overwrite the frozen prior teacher")
        expected = {k: v for k, v in self.state_dict().items() if not k.startswith("teacher.")}
        if set(expected) != set(state):
            raise ValueError("EEG checkpoint parameter/buffer names differ")
        for name, value in state.items():
            if value.shape != expected[name].shape or value.dtype != expected[name].dtype:
                raise ValueError(f"EEG checkpoint tensor geometry/dtype differs: {name}")
        result = self.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(not k.startswith("teacher.") for k in result.missing_keys):
            raise ValueError(f"EEG state mismatch: {result}")


def prior_spec(config, route_id):
    spec = config["assets"]["priors"][ROUTES[route_id]["prior_key"]]
    dims = spec["branch_dims"]
    order = spec.get("branch_order", list(dims))
    if len(order) != len(dims) or set(order) != set(dims):
        raise ValueError("Prior branch order must include each branch once")
    return spec, {k: int(dims[k]) for k in order}


def verify_prior(spec):
    manifest = spec["manifest"]
    if isinstance(manifest, str):
        manifest = read_json(manifest)
    manifest = manifest.get("files", manifest)
    for name, entry in manifest.items():
        path = Path(spec["path"]) / name
        expected = entry["sha256"] if isinstance(entry, dict) else entry
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Prior asset changed: {name}")
        if isinstance(entry, dict) and "bytes" in entry and path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Prior asset size changed: {name}")


def build_model(config, route_id, device="cpu", seed=2024):
    import_sources(config)
    from main.models_adapter import FusionEncoderModel
    route = ROUTES[route_id]
    spec, branches = prior_spec(config, route_id)
    verify_prior(spec)
    prior = FusionEncoderModel.from_pretrained(spec["path"], subfolder="fusion_encoder", local_files_only=True)
    if dict(prior.config.proj_meta) != branches:
        raise ValueError("Prepared branches differ from frozen fusion checkpoint")
    teacher = prior.vision_model
    del prior
    # Frozen loading must not change the stochastic initialization of the EEG.
    seed_everything(seed)
    scale = None
    if route["family"] == "tsg_eeg":
        brain = TSGBrain()
        brain.config.validate_production()
    elif route["family"] == "hive":
        from main.models_clip import BrainCLIPModel, CLIPConfig
        channels = 17 if str(route["montage"]).lower() in ("g17", "17") else 63
        native = BrainCLIPModel(CLIPConfig(hidden_size=1024, intermediate_size=4096, dropout=.1,
                    brain_backbone="brain_mlp", brain_channels=channels, brain_sequence_length=250,
                    logit_scale_init_value=2.6592, proj_meta=branches))
        brain, scale = native.brain_model, native.logit_scale
        # The executed brain_mlp call has no subject input. Bind the explicit
        # default expected by the unmodified external BrainEncoder signature.
        from functools import partial
        brain.forward = partial(brain.forward, subject_ids=None)
        del native
    else:
        from tsgeeg_baselines.methods.vieeg import ViEEGAdapter, ViEEGConfig
        row = "vieeg_paper_birefnet_h14_g63" if "paper" in route_id else "vieeg_release_birefnet_h14_g63"
        adapter = ViEEGAdapter(ViEEGConfig.for_row(row, "within"), config["vieeg_source"], device)
        adapter._initialise(seed)
        brain, scale = adapter.model, adapter.logit_scale
    model = ReconSystem(route_id, brain, teacher, branches, logit_scale=scale).to(device).float()
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("All parameter masters must be FP32")
    return model


def load_model(config, route_id, checkpoint_dir, device="cpu"):
    from safetensors.torch import load_file
    from .train import source_fingerprints, state_sha
    checkpoint_dir = Path(checkpoint_dir)
    receipt = read_json(checkpoint_dir / "model.json")
    if receipt["route_id"] != route_id or sha(checkpoint_dir / "model.safetensors") != receipt["model_sha256"]:
        raise ValueError("Checkpoint route or model digest changed")
    if canonical_sha(receipt["binding"]) != receipt["binding_sha256"]:
        raise ValueError("Checkpoint training binding changed")
    for key in ("route_id", "subject", "phase", "seed", "config_id", "protocol_sha256"):
        if receipt[key] != receipt["binding"][key]:
            raise ValueError(f"Model metadata disagrees with training binding: {key}")
    model = build_model(config, route_id, device, seed=int(receipt["seed"]))
    if state_sha(model.teacher.state_dict()) != receipt["teacher_state_sha256"]:
        raise ValueError("Generation teacher differs from the training teacher")
    if source_fingerprints(config, route_id) != receipt["binding"]["sources"]:
        raise ValueError("Model source code differs from the checkpoint binding")
    model.load_brain_state_dict(load_file(str(checkpoint_dir / "model.safetensors")))
    return model.eval()
