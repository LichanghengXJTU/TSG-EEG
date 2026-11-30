"""Scientific defaults; small dimensions are available only for local tests."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from .grid import grid_for

# Default exports describe the unchanged default 5x5 geometry only. Consumers
# of an ablation model must use that model's configuration properties.
CLIP_LAYERS = grid_for(5).clip_layers
WINDOW_SLICES = grid_for(5).window_slices


@dataclass(frozen=True)
class ModelConfig:
    channels: int = 63
    target_dim: int = 256
    token_dim: int = 256
    attention_heads: int = 4
    dropout: float = 0.1
    kernel_size: int = 7
    dilations: tuple[int, ...] = (1, 2, 4)
    sampling_hz: int = 250
    time_samples: int = 250
    clip_layers: tuple[int, ...] | None = None
    gamma_init: float = 1.0 / 0.07
    gamma_bounds: tuple[float, float] = (1.0, 100.0)
    correction_dim: int = 128
    correction_heads: int = 4
    correction_ff: int = 256
    grid_size: int = 5

    def __post_init__(self):
        object.__setattr__(self, "dilations", tuple(self.dilations))
        grid = grid_for(self.grid_size)
        object.__setattr__(self, "clip_layers", grid.clip_layers if self.clip_layers is None else tuple(self.clip_layers))
        object.__setattr__(self, "gamma_bounds", tuple(self.gamma_bounds))
        for name in ("channels", "target_dim", "token_dim", "attention_heads", "correction_dim", "correction_heads", "correction_ff"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.token_dim % self.attention_heads or self.correction_dim % self.correction_heads:
            raise ValueError("attention dimensions must be divisible by heads")
        if (self.sampling_hz, self.time_samples, self.kernel_size) != (250, 250, 7):
            raise ValueError("250 Hz, 250 samples and kernel 7 are locked")
        if tuple(self.dilations) != (1, 2, 4) or tuple(self.clip_layers) != grid.clip_layers:
            raise ValueError("dilations/CLIP layer identities differ from the locked model")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        if not (0 < self.gamma_bounds[0] <= self.gamma_init <= self.gamma_bounds[1]):
            raise ValueError("invalid gamma bounds/initialization")

    @property
    def window_slices(self):
        return grid_for(self.grid_size).window_slices

    @property
    def cell_count(self):
        return self.grid_size ** 2

    def validate_production(self):
        if asdict(self) != asdict(ModelConfig(grid_size=self.grid_size)):
            raise ValueError("production model must use the locked G63/256-dimensional architecture")
        return self

    @classmethod
    def from_value(cls, value):
        return value if isinstance(value, cls) else cls(**dict(value or {}))


@dataclass(frozen=True)
class TrainConfig:
    lr_a: float = 5e-4
    lr_b: float = 5e-4
    lr_c: float = 3e-4
    epochs_a: int = 25
    epochs_b: int = 10
    epochs_c: int = 15
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    eta_train: float = 0.1
    eta: float = 0.1

    def __post_init__(self):
        object.__setattr__(self, "betas", tuple(self.betas))
        for name in ("lr_a", "lr_b", "lr_c"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("epochs_a", "epochs_b", "epochs_c"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (self.weight_decay, tuple(self.betas), self.eps) != (0.05, (0.9, 0.999), 1e-8):
            raise ValueError("AdamW weight decay, betas and epsilon are fixed")
        if not math.isfinite(self.eta) or self.eta < 0:
            raise ValueError("eta must be finite and nonnegative")
        if not math.isfinite(self.eta_train) or self.eta_train <= 0:
            raise ValueError("eta_train must be finite and positive")

    def validate_production(self):
        if (self.epochs_a, self.epochs_b, self.epochs_c) != (25, 10, 15):
            raise ValueError("production training budgets must be 25/10/15")
        if self.eta_train != 0.1:
            raise ValueError("production eta_train is fixed at 0.1")
        return self

    @classmethod
    def from_value(cls, value):
        return value if isinstance(value, cls) else cls(**dict(value or {}))
