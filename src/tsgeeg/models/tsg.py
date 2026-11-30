"""Locked time/depth grids with the unchanged TSG-EEG scoring and correction rules."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .grid import GRID_SIZES, grid_for


def _latency_encoding(times_ms, dimension):
    half = max(2, dimension // 2)
    periods = torch.logspace(math.log10(8.0), math.log10(2000.0), half, dtype=times_ms.dtype, device=times_ms.device)
    phase = 2 * math.pi * times_ms[:, None] / periods[None]
    value = torch.cat((phase.sin(), phase.cos()), -1)
    return F.pad(value, (0, max(0, dimension - value.shape[-1])))[:, :dimension]


class DepthwiseTemporalResidualBlock(nn.Module):
    def __init__(self, dimension, *, kernel_size=7, dilation=1, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dimension, eps=1e-6)
        self.depthwise = nn.Conv1d(dimension, dimension, kernel_size,
                                   padding=dilation * (kernel_size - 1) // 2,
                                   dilation=dilation, groups=dimension, bias=False)
        self.expand = nn.Linear(dimension, 2 * dimension)
        self.contract = nn.Linear(dimension, dimension)
        self.dropout = nn.Dropout(dropout)

    def forward(self, value):
        residual = self.depthwise(self.norm(value).transpose(1, 2)).transpose(1, 2)
        residual = self.contract(self.dropout(F.glu(self.expand(residual), dim=-1)))
        return value + self.dropout(residual)


class SegmentEEGEncoder(nn.Module):
    """The same local convolution/attention weights are used for every window.

    Absolute latency codes, stage identities and pooling queries retain their
    reference meanings. No operation sees tokens outside the supplied
    independent window; window widths are given by the locked grid.
    """
    stage_count = 5

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.stage_count = config.grid_size
        d = config.token_dim
        self.channel_projection = nn.Linear(config.channels, d, bias=False)
        self.latency_gain = nn.Parameter(torch.ones(()))
        self.stage_identity = nn.Parameter(torch.empty(self.stage_count, d))
        self.blocks = nn.ModuleList([
            DepthwiseTemporalResidualBlock(d, kernel_size=config.kernel_size, dilation=x, dropout=config.dropout)
            for x in config.dilations
        ])
        self.token_norm = nn.LayerNorm(d, eps=1e-6)
        self.pool_queries = nn.Parameter(torch.empty(self.stage_count, 1, d))
        self.pool_attention = nn.MultiheadAttention(d, config.attention_heads, dropout=config.dropout, batch_first=True)
        self.pool_norm = nn.LayerNorm(d, eps=1e-6)
        times_ms = torch.arange(250, dtype=torch.float64) * 4
        self.register_buffer("times_ms", times_ms.float())
        self.register_buffer("latency_encoding", _latency_encoding(times_ms, d).float())
        nn.init.normal_(self.stage_identity, std=0.02)
        nn.init.normal_(self.pool_queries, std=0.02)

    def forward(self, eeg_segment, *, sample_indices, stage_index):
        if type(stage_index) is not int or not 0 <= stage_index < self.stage_count:
            raise ValueError("encoder requires a valid independent window index")
        start, stop = self.config.window_slices[stage_index]
        if eeg_segment.ndim != 3 or eeg_segment.shape[1:] != (self.config.channels, stop - start):
            raise ValueError("encoder requires the locked [B,channels,window_samples] geometry")
        expected = torch.arange(start, stop, device=eeg_segment.device)
        if sample_indices.dtype != torch.long or not torch.equal(sample_indices, expected):
            raise ValueError("window sample identities must retain absolute latency")
        value = self.channel_projection(eeg_segment.transpose(1, 2))
        latency = self.latency_encoding.index_select(0, sample_indices).to(value.dtype)
        value = value + self.latency_gain.to(value.dtype) * latency[None] + self.stage_identity[stage_index].to(value.dtype)[None, None]
        for block in self.blocks:
            value = block(value)
        value = self.token_norm(value)
        query = self.pool_queries[stage_index].to(value.dtype)[None].expand(len(value), -1, -1)
        pooled, _ = self.pool_attention(query, value, value, need_weights=False)
        return self.pool_norm(pooled[:, 0] + query[:, 0])


def _cell_grid(u, w):
    if (u.ndim != 4 or u.shape[1] not in GRID_SIZES or u.shape[2] != u.shape[1]
            or w.ndim != 3 or w.shape[1:] != (u.shape[2], u.shape[-1])):
        raise ValueError("cells must be U[B,N,N,d], W[gallery,N,d] for a locked grid")
    return u.shape[1]


def cell_correspondences(u, w):
    _cell_grid(u, w)
    with torch.autocast(device_type=u.device.type, enabled=False):
        dtype = torch.float64 if u.dtype == torch.float64 or w.dtype == torch.float64 else torch.float32
        # Do not clamp: the same exact dot-product definition is used by the
        # factorized production score and gallery-conditioned posterior.
        return torch.einsum("nqld,mld->nmql", u.to(dtype), w.to(dtype))


def factorized_scores(u, w, p, gamma):
    """gamma * sum_l <sum_q p_ql u_ql,w_l>, without materializing C."""
    n = _cell_grid(u, w)
    if p.shape == (len(u), n * n):
        p = p.reshape(len(u), n, n)
    if p.shape != u.shape[:-1]:
        raise ValueError(f"posterior must contain {n * n} cell weights per EEG")
    with torch.autocast(device_type=u.device.type, enabled=False):
        dtype = torch.float64 if u.dtype == torch.float64 or w.dtype == torch.float64 or p.dtype == torch.float64 else torch.float32
        mixed = (u.to(dtype) * p.to(dtype)[..., None]).sum(dim=1)
        return torch.as_tensor(gamma, device=u.device, dtype=dtype).reshape(()) * torch.einsum("nld,mld->nm", mixed, w.to(dtype))


score_from_cells = factorized_scores


def corrected_log_posterior(log_p0, correction, eta, source_count):
    """Normalize P0 * exp(eta * correction); K=1/eta=0 bypass exactly.

    The learned correction is a discriminative evidence potential. This
    normalization does not assume a normalized observation likelihood.
    """
    if type(source_count) is not int or source_count < 1:
        raise ValueError("source_count must be positive")
    if not math.isfinite(float(eta)) or float(eta) < 0:
        raise ValueError("eta must be finite and nonnegative")
    if source_count == 1 or float(eta) == 0:
        return log_p0
    if log_p0.ndim == 2:
        n = math.isqrt(log_p0.shape[1])
        valid = n in GRID_SIZES and n * n == log_p0.shape[1]
    elif log_p0.ndim == 3:
        n = log_p0.shape[1]
        valid = n in GRID_SIZES and log_p0.shape[2] == n
    else:
        valid = False
    if not valid:
        raise ValueError("logP0 must have N*N cells per query for a locked grid")
    with torch.autocast(device_type=log_p0.device.type, enabled=False):
        dtype = torch.float64 if log_p0.dtype == torch.float64 else torch.float32
        base = log_p0.to(dtype).flatten(1)
        residual = torch.as_tensor(correction, device=base.device, dtype=dtype)
        if residual.shape not in ((len(base), n * n), (len(base), n, n)):
            raise ValueError("correction must match the query/cell geometry")
        logits = base + float(eta) * residual.reshape_as(base)
        return F.log_softmax(logits, -1).reshape_as(log_p0)


class Baseline(nn.Module):
    stage_count = view_count = 5

    def __init__(self, config: ModelConfig | dict | None = None):
        super().__init__()
        self.config = ModelConfig.from_value(config)
        c = self.config
        self.stage_count = self.view_count = c.grid_size
        n = c.grid_size
        self.eeg_encoder = SegmentEEGEncoder(c)
        self.stage_adapters = nn.ModuleList([nn.Linear(c.token_dim, c.target_dim, bias=False) for _ in range(n)])
        self.level_adapters = nn.ModuleList([nn.Linear(c.target_dim, c.target_dim, bias=False) for _ in range(n)])
        self.visual_adapters = nn.ModuleList([nn.Linear(c.target_dim, c.target_dim, bias=False) for _ in range(n)])
        self.prior_logits = nn.Parameter(torch.zeros(n, n))
        self.evidence_vectors = nn.Parameter(torch.zeros(n, c.target_dim))
        self.log_gamma = nn.Parameter(torch.tensor(math.log(c.gamma_init)))
        for q, (start, stop) in enumerate(c.window_slices):
            self.register_buffer(f"stage_{q}_indices", torch.arange(start, stop, dtype=torch.long))
        self.configure_stage("A")

    def effective_gamma(self):
        return self.log_gamma.exp().clamp(*self.config.gamma_bounds)

    def configure_stage(self, stage):
        if stage not in {"A", "B", "frozen"}:
            raise ValueError("baseline stage must be A, B or frozen")
        self.stage = stage
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        if stage == "A":
            for parameter in self.parameters():
                parameter.requires_grad_(True)
            self.evidence_vectors.requires_grad_(False)
            # Never erase r when restoring a checkpoint; Stage A's posterior
            # explicitly excludes evidence and a fresh model initializes r=0.
        elif stage == "B":
            self.evidence_vectors.requires_grad_(True)
        nn.Module.train(self, stage == "A")
        return tuple(name for name, value in self.named_parameters() if value.requires_grad)

    def train(self, mode=True):
        return nn.Module.train(self, bool(mode) and getattr(self, "stage", "A") == "A")

    def encode_eeg(self, eeg):
        if eeg.ndim != 3 or eeg.shape[1:] != (self.config.channels, 250):
            raise ValueError("EEG must be [query,channels,250]")
        return torch.stack([
            self.eeg_encoder(eeg[:, :, start:stop], sample_indices=getattr(self, f"stage_{q}_indices"), stage_index=q)
            for q, (start, stop) in enumerate(self.config.window_slices)
        ], dim=1)

    def project_eeg_cells(self, e):
        if e.ndim != 3 or e.shape[1:] != (self.stage_count, self.config.token_dim):
            raise ValueError("EEG embeddings must be [query,N,token_dim]")
        with torch.autocast(device_type=e.device.type, enabled=False):
            e = e.to(self.prior_logits.dtype)
            adapted = torch.stack([layer(e[:, q]) for q, layer in enumerate(self.stage_adapters)], 1)
            u = torch.stack([layer(adapted) for layer in self.level_adapters], 2)
            return F.normalize(u, dim=-1)

    def encode_cells(self, eeg, *, encoder_microbatch=0):
        if type(encoder_microbatch) is not int or encoder_microbatch < 0:
            raise ValueError("encoder_microbatch must be nonnegative")
        size = encoder_microbatch or len(eeg)
        if size < 1:
            raise ValueError("empty EEG batch")
        return torch.cat([self.project_eeg_cells(self.encode_eeg(chunk)) for chunk in eeg.split(size)], 0)

    def project_visual(self, visual):
        if visual.ndim != 3 or visual.shape[1:] != (self.view_count, self.config.target_dim):
            raise ValueError("visual must be [gallery,N,target_dim]")
        with torch.autocast(device_type=visual.device.type, enabled=False):
            visual = visual.to(self.prior_logits.dtype)
            return F.normalize(torch.stack([layer(visual[:, l]) for l, layer in enumerate(self.visual_adapters)], 1), dim=-1)

    def log_p0(self, u):
        if u.shape[1:] != (self.stage_count, self.view_count, self.config.target_dim):
            raise ValueError("U geometry differs from the baseline")
        with torch.autocast(device_type=u.device.type, enabled=False):
            prior = F.log_softmax(self.prior_logits.flatten(), 0).reshape(self.stage_count, self.view_count)
            evidence = torch.einsum("nqld,ld->nql", u.detach().to(prior.dtype), self.evidence_vectors)
            if self.stage == "A":
                evidence = torch.zeros_like(evidence)
            return F.log_softmax((prior[None] + evidence).flatten(1), -1).reshape(len(u), self.stage_count, self.view_count)

    def canonical_z(self, u):
        if u.shape[1:] != (self.stage_count, self.view_count, self.config.target_dim):
            raise ValueError("U geometry differs from the baseline")
        with torch.autocast(device_type=u.device.type, enabled=False):
            weight = torch.stack([layer.weight for layer in self.visual_adapters])
            norms = weight.square().sum((-2, -1)).sqrt()
            if not bool(torch.isfinite(norms).all()) or not bool((norms > 0).all()):
                raise ValueError("canonical pullback requires finite nonzero visual projections")
            vbar = math.sqrt(self.config.target_dim) * weight / norms[:, None, None]
            return torch.einsum("nqlo,loi->nqli", u.to(weight.dtype), vbar)

    def forward(self, eeg, visual, *, materialize_cells=False, return_correspondence=False, encoder_microbatch=0):
        u = self.encode_cells(eeg, encoder_microbatch=encoder_microbatch)
        w = self.project_visual(visual)
        logp = self.log_p0(u)
        gamma = self.effective_gamma()
        p = logp.exp()
        out = {"U": u, "W": w, "logP0": logp, "P0": p, "gamma": gamma,
               "S": factorized_scores(u, w, p, gamma)}
        if materialize_cells or return_correspondence:
            out["C"] = cell_correspondences(u, w)
        return out


class CorrectionHead(nn.Module):
    """Each query's N*N cells read its complete, unordered gallery.

    Candidate tokens retain all N*N cell scores for the same candidate. Cross
    attention is invariant to candidate order; subsequent cell attention has
    no order/monotonicity mask. No attention crosses EEG query boundaries.
    All teacher features are detached, including candidate correspondences.
    """
    def __init__(self, config: ModelConfig | dict | None = None):
        super().__init__()
        self.config = ModelConfig.from_value(config)
        c = self.config
        n, cells = c.grid_size, c.cell_count
        self.input = nn.Sequential(nn.Linear(c.target_dim + 4, c.correction_dim), nn.GELU())
        self.candidate_input = nn.Sequential(nn.Linear(cells, c.correction_dim), nn.GELU())
        self.candidate_query_norm = nn.LayerNorm(c.correction_dim)
        self.candidate_key_norm = nn.LayerNorm(c.correction_dim)
        self.candidate_attention = nn.MultiheadAttention(
            c.correction_dim, c.correction_heads, dropout=0.0, batch_first=True)
        self.attention = nn.TransformerEncoderLayer(d_model=c.correction_dim, nhead=c.correction_heads,
                        dim_feedforward=c.correction_ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.output = nn.Linear(c.correction_dim, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        times = torch.tensor(grid_for(n).window_midpoints, dtype=torch.float32)
        depths = torch.tensor(c.clip_layers, dtype=torch.float32) / 32
        self.register_buffer("positions", torch.stack((times[:, None].expand(n, n), depths[None].expand(n, n)), -1).reshape(cells, 2))

    def _detached_gamma(self, gamma, device, dtype):
        value = torch.as_tensor(gamma, device=device, dtype=dtype).detach()
        if value.numel() != 1 or not bool(torch.isfinite(value).all()) or not bool((value > 0).all()):
            raise ValueError("gamma must be a finite positive scalar")
        return value.reshape(())

    def token_features(self, z, log_p0, gamma):
        n, cells = self.config.grid_size, self.config.cell_count
        if z.ndim != 4 or z.shape[1:] != (n, n, self.config.target_dim) or log_p0.shape not in ((len(z), cells), (len(z), n, n)):
            raise ValueError(f"head requires all {cells} canonical cells and logP0")
        dtype = self.input[0].weight.dtype
        z = z.detach().to(dtype).reshape(len(z), cells, self.config.target_dim)
        logp = log_p0.detach().to(dtype).reshape(len(z), cells, 1) + math.log(cells)
        gamma = self._detached_gamma(gamma, z.device, dtype)
        g = (gamma.log() / math.log(100)).reshape(1, 1, 1).expand(len(z), cells, 1)
        return torch.cat((z, logp, g, self.positions.to(dtype)[None].expand(len(z), -1, -1)), -1)

    def candidate_features(self, correspondences, gamma):
        """[query,candidate,q,l] -> gamma*C, flattened q-major/l-minor."""
        n = self.config.grid_size
        if correspondences.ndim != 4 or correspondences.shape[2:] != (n, n) or correspondences.shape[1] < 1:
            raise ValueError("candidate correspondences must be [query,gallery>=1,N,N]")
        dtype = self.candidate_input[0].weight.dtype
        cells = correspondences.detach().to(dtype)
        scale = self._detached_gamma(gamma, cells.device, dtype)
        return scale * cells.flatten(2)

    def forward(self, z, log_p0, gamma, correspondences, *, candidate_enabled=True):
        """Return one correction per cell, shaped [query,N,N].

        ``candidate_enabled=False`` is the explicit candidate-branch ablation.
        It does not inspect the gallery. Never skip a zero-initialized readout:
        its first NCE gradient is what starts learning the correction.
        """
        with torch.autocast(device_type=z.device.type, enabled=False):
            value = self.input(self.token_features(z, log_p0, gamma))
            if candidate_enabled:
                candidate = self.candidate_input(self.candidate_features(correspondences, gamma))
                if len(candidate) != len(z):
                    raise ValueError("candidate query count must match canonical cells")
                query = self.candidate_query_norm(value)
                key_value = self.candidate_key_norm(candidate)
                readout, _ = self.candidate_attention(query, key_value, key_value, need_weights=False)
                value = value + readout
            return self.output(self.attention(value)).squeeze(-1).reshape(len(z), self.config.grid_size, self.config.grid_size)
