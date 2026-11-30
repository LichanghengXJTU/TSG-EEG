"""ViEEG adapters for the frozen THINGS-EEG2 benchmark.

This module deliberately does not import ViEEG's repository as a package.  The
upstream repository has a top-level ``datasets`` package which can shadow the
Hugging Face package of the same name.  :class:`ViEEGAdapter` instead loads only
``models/ViEEG/ViEEG.py`` and its one local utility module, without modifying
``sys.path``.

The adapter preserves the released training objective:

* three independent 1024-D EEG branches;
* per-branch L2 normalisation, concatenation, then joint L2 normalisation;
* a learnable log(1 / 0.07) temperature;
* one-way EEG-to-image diagonal cross entropy;
* Adam(beta1=0.5, beta2=0.999), weight decay 0, and cosine decay.

It has no knowledge of the official-test protocol, result files, run manifests,
or audit metadata.  Those responsibilities belong to the benchmark runner.
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


PAPER_ROW = "vieeg_paper_birefnet_h14_g63"
RELEASE_ROW = "vieeg_release_birefnet_h14_g63"
VIEEG_ROWS = (PAPER_ROW, RELEASE_ROW)

_PROTOCOL_ALIASES = {
    "within": "within",
    "within_subject": "within",
    "calibrated_loso": "calibrated_loso",
    "loso": "calibrated_loso",
}

ArrayLike = Union[np.ndarray, torch.Tensor]
VisualInput = Union[ArrayLike, Sequence[ArrayLike]]


@dataclass(frozen=True)
class ViEEGConfig:
    """Frozen native configuration for one ViEEG benchmark row.

    Instantiate with ``ViEEGConfig.for_row(row_id, protocol)`` or directly as
    ``ViEEGConfig(row_id, protocol)``.  Architecture and optimiser fields are
    derived rather than caller-settable so a run cannot accidentally mix the
    paper and release definitions.
    """

    row_id: str
    protocol: str
    batch_size: int = 1000
    eval_batch_size: int = 1000
    num_workers: int = 8

    n_channel: int = field(init=False, default=63)
    time_length: int = field(init=False, default=250)
    hidden_dim: int = field(init=False, default=250)
    visual_dim: int = field(init=False, default=1024)
    n_layer: int = field(init=False, default=1)
    n_head: int = field(init=False)
    dropout_rate: float = field(init=False, default=0.5)
    learning_rate: float = field(init=False)
    weight_decay: float = field(init=False, default=0.0)
    adam_betas: tuple[float, float] = field(init=False, default=(0.5, 0.999))
    max_epochs: int = field(init=False)

    def __post_init__(self) -> None:
        if self.row_id not in VIEEG_ROWS:
            raise ValueError(
                f"Unknown ViEEG row {self.row_id!r}; expected one of {VIEEG_ROWS}."
            )
        try:
            protocol = _PROTOCOL_ALIASES[self.protocol]
        except KeyError as exc:
            raise ValueError(
                "ViEEG protocol must be 'within' or 'calibrated_loso' "
                f"(the alias 'loso' is accepted), got {self.protocol!r}."
            ) from exc
        if self.batch_size != 1000:
            raise ValueError("The frozen ViEEG training batch size is 1000.")
        if self.eval_batch_size <= 0:
            raise ValueError("eval_batch_size must be positive.")
        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")

        object.__setattr__(self, "protocol", protocol)
        if self.row_id == PAPER_ROW:
            object.__setattr__(self, "n_head", 3)
            object.__setattr__(self, "learning_rate", 2e-3)
            object.__setattr__(
                self, "max_epochs", 80 if protocol == "within" else 40
            )
        else:
            object.__setattr__(self, "n_head", 1)
            object.__setattr__(self, "learning_rate", 2e-4)
            object.__setattr__(self, "max_epochs", 80)

        if 36 % self.n_head:
            raise ValueError(
                f"ViEEG attention width 36 is not divisible by {self.n_head} heads."
            )

    @classmethod
    def for_row(
        cls,
        row_id: str,
        protocol: str,
        *,
        eval_batch_size: int = 1000,
        num_workers: int = 8,
    ) -> "ViEEGConfig":
        return cls(
            row_id=row_id,
            protocol=protocol,
            eval_batch_size=eval_batch_size,
            num_workers=num_workers,
        )


@dataclass(frozen=True)
class ViEEGEvalSet:
    """One paired validation set.

    ``visual_indices`` maps EEG rows onto a shared visual bank.  It is useful
    both for concept panels and for LOSO data, where the same 16,540 visual rows
    are paired with several source subjects without materialising copies.
    """

    eeg: ArrayLike
    visual: VisualInput
    visual_indices: Optional[ArrayLike] = None
    name: str = ""


@dataclass(frozen=True)
class ViEEGEpochResult:
    epoch: int
    train_loss: float
    validation_loss: Optional[float]
    validation_losses: Mapping[str, float]


@dataclass(frozen=True)
class ViEEGFitResult:
    epochs: int
    steps: int
    train_seconds: float
    parameter_count: int
    best_epoch: Optional[int]
    best_validation_loss: Optional[float]
    history: tuple[ViEEGEpochResult, ...]


@dataclass(frozen=True)
class _SeedWorker:
    base_seed: int

    def __call__(self, worker_id: int) -> None:
        worker_seed = (self.base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)


def _shape(value: Any, name: str) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is None:
        raise TypeError(f"{name} must be a NumPy array or torch Tensor.")
    return tuple(int(v) for v in shape)


def _normalise_visual_input(
    visual: VisualInput,
    *,
    visual_dim: int,
    name: str,
) -> tuple[ArrayLike, ArrayLike, ArrayLike]:
    """Return visual views in frozen (raw, foreground, mask) order."""

    if isinstance(visual, (tuple, list)):
        if len(visual) != 3:
            raise ValueError(f"{name} must contain exactly three visual views.")
        views = tuple(visual)
    else:
        visual_shape = _shape(visual, name)
        if len(visual_shape) != 3 or visual_shape[1:] != (3, visual_dim):
            raise ValueError(
                f"{name} must have shape [N,3,{visual_dim}], got {visual_shape}."
            )
        views = (visual[:, 0, :], visual[:, 1, :], visual[:, 2, :])

    sizes = []
    for view_index, view in enumerate(views):
        view_shape = _shape(view, f"{name}[{view_index}]")
        if len(view_shape) != 2 or view_shape[1] != visual_dim:
            raise ValueError(
                f"{name}[{view_index}] must have shape [N,{visual_dim}], "
                f"got {view_shape}."
            )
        sizes.append(view_shape[0])
    if len(set(sizes)) != 1:
        raise ValueError(f"The three {name} views have unequal lengths: {sizes}.")
    return views  # type: ignore[return-value]


def _normalise_indices(
    indices: Optional[ArrayLike],
    *,
    eeg_count: int,
    visual_count: int,
    name: str,
) -> Optional[np.ndarray]:
    if indices is None:
        if eeg_count != visual_count:
            raise ValueError(
                f"{name}: {eeg_count} EEG rows require the same number of visual "
                "rows when visual_indices is omitted."
            )
        return None
    if isinstance(indices, torch.Tensor):
        indices = indices.detach().cpu().numpy()
    indices_array = np.asarray(indices)
    if indices_array.ndim != 1 or len(indices_array) != eeg_count:
        raise ValueError(
            f"{name}: visual_indices must have shape [{eeg_count}], "
            f"got {indices_array.shape}."
        )
    if not np.issubdtype(indices_array.dtype, np.integer):
        raise TypeError(f"{name}: visual_indices must be integers.")
    indices_array = indices_array.astype(np.int64, copy=False)
    if len(indices_array) and (
        int(indices_array.min()) < 0 or int(indices_array.max()) >= visual_count
    ):
        raise IndexError(
            f"{name}: visual_indices must lie in [0,{visual_count}), got range "
            f"[{int(indices_array.min())},{int(indices_array.max())}]."
        )
    return indices_array


def _tensor_copy(value: Any) -> torch.Tensor:
    """Create a writable CPU FP32 tensor for DataLoader collation."""

    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", dtype=torch.float32).clone()
    return torch.tensor(np.asarray(value), dtype=torch.float32)


def _cpu_contiguous_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().to(device="cpu").contiguous().clone()
        for name, tensor in model.state_dict().items()
    }


def _require_exact_mapping_keys(
    value: Mapping[str, Any],
    expected: set[str],
    *,
    name: str,
) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"{name} keys do not match: missing={missing}, unexpected={unexpected}."
        )


def _validate_cpu_model_state_dict(
    value: Any,
    model: nn.Module,
    *,
    name: str,
) -> dict[str, torch.Tensor]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    expected = model.state_dict()
    actual_keys = set(value)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"{name} keys do not match: missing={missing}, unexpected={unexpected}."
        )
    result: dict[str, torch.Tensor] = {}
    for key, expected_tensor in expected.items():
        tensor = value[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name}[{key!r}] must be a torch Tensor.")
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"{name}[{key!r}] must be a contiguous CPU tensor.")
        if tensor.shape != expected_tensor.shape or tensor.dtype != expected_tensor.dtype:
            raise ValueError(
                f"{name}[{key!r}] has shape/dtype {tuple(tensor.shape)}/{tensor.dtype}; "
                f"expected {tuple(expected_tensor.shape)}/{expected_tensor.dtype}."
            )
        result[key] = tensor
    return result


class _PairedDataset(Dataset):
    def __init__(
        self,
        eeg: ArrayLike,
        visual: VisualInput,
        *,
        n_channel: int,
        time_length: int,
        visual_dim: int,
        visual_indices: Optional[ArrayLike],
        name: str,
    ) -> None:
        eeg_shape = _shape(eeg, f"{name}.eeg")
        expected_3d = (n_channel, time_length)
        expected_4d = (1, n_channel, time_length)
        if len(eeg_shape) == 3 and eeg_shape[1:] == expected_3d:
            self._add_input_channel = True
        elif len(eeg_shape) == 4 and eeg_shape[1:] == expected_4d:
            self._add_input_channel = False
        else:
            raise ValueError(
                f"{name}.eeg must have shape [N,{n_channel},{time_length}] or "
                f"[N,1,{n_channel},{time_length}], got {eeg_shape}."
            )

        self.eeg = eeg
        self.views = _normalise_visual_input(
            visual, visual_dim=visual_dim, name=f"{name}.visual"
        )
        visual_count = _shape(self.views[0], f"{name}.visual[0]")[0]
        self.visual_indices = _normalise_indices(
            visual_indices,
            eeg_count=eeg_shape[0],
            visual_count=visual_count,
            name=name,
        )

    def __len__(self) -> int:
        return _shape(self.eeg, "eeg")[0]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        eeg = _tensor_copy(self.eeg[index])
        if self._add_input_channel:
            eeg = eeg.unsqueeze(0)
        visual_index = index if self.visual_indices is None else int(
            self.visual_indices[index]
        )
        return (eeg,) + tuple(
            _tensor_copy(view[visual_index]) for view in self.views
        )


_NATIVE_CLASS_CACHE: dict[str, type[nn.Module]] = {}
_MISSING = object()


def _find_native_model_files(source_root: Union[str, Path]) -> tuple[Path, Path]:
    root = Path(source_root).expanduser().resolve()
    if root.is_file():
        candidates = [root.parent]
    else:
        candidates = [
            root,
            root / "models" / "ViEEG",
            root / "ViEEG",
            root / "code" / "paper_2505_12408" / "models" / "ViEEG",
        ]
    for directory in candidates:
        model_file = directory / "ViEEG.py"
        utils_file = directory / "ViEEG_utils.py"
        if model_file.is_file() and utils_file.is_file():
            return model_file.resolve(), utils_file.resolve()
    raise FileNotFoundError(
        "Could not locate ViEEG.py and ViEEG_utils.py below "
        f"{root}. Pass the upstream repository root or its models/ViEEG directory."
    )


def _load_native_vieeg(source_root: Union[str, Path]) -> type[nn.Module]:
    """Load only the upstream ViEEG model without adding its repo to sys.path."""

    model_file, utils_file = _find_native_model_files(source_root)
    cache_key = str(model_file)
    cached = _NATIVE_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    alias_names = ("models", "models.ViEEG", "models.ViEEG.ViEEG_utils")
    previous = {name: sys.modules.get(name, _MISSING) for name in alias_names}
    native_model_name = "_tsgeeg_native_vieeg_model"
    previous_native_model = sys.modules.get(native_model_name, _MISSING)

    try:
        models_package = types.ModuleType("models")
        models_package.__path__ = []  # type: ignore[attr-defined]
        vieeg_package = types.ModuleType("models.ViEEG")
        vieeg_package.__path__ = [str(utils_file.parent)]  # type: ignore[attr-defined]
        sys.modules["models"] = models_package
        sys.modules["models.ViEEG"] = vieeg_package

        utils_spec = importlib.util.spec_from_file_location(
            "models.ViEEG.ViEEG_utils", utils_file
        )
        if utils_spec is None or utils_spec.loader is None:
            raise ImportError(f"Cannot construct an import spec for {utils_file}.")
        utils_module = importlib.util.module_from_spec(utils_spec)
        sys.modules[utils_spec.name] = utils_module
        utils_spec.loader.exec_module(utils_module)

        model_spec = importlib.util.spec_from_file_location(
            native_model_name, model_file
        )
        if model_spec is None or model_spec.loader is None:
            raise ImportError(f"Cannot construct an import spec for {model_file}.")
        model_module = importlib.util.module_from_spec(model_spec)
        sys.modules[native_model_name] = model_module
        model_spec.loader.exec_module(model_module)
        native_class = getattr(model_module, "ViEEG", None)
        if not isinstance(native_class, type) or not issubclass(native_class, nn.Module):
            raise ImportError(f"{model_file} does not export an nn.Module named ViEEG.")
    finally:
        for name, old_module in previous.items():
            if old_module is _MISSING:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old_module  # type: ignore[assignment]
        if previous_native_model is _MISSING:
            sys.modules.pop(native_model_name, None)
        else:
            sys.modules[native_model_name] = previous_native_model  # type: ignore[assignment]

    _NATIVE_CLASS_CACHE[cache_key] = native_class
    return native_class


def _seed_everything(seed: int) -> None:
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # ViEEG is a native FP32 row.  Do not turn on deterministic-kernel mode,
    # but also do not silently replace FP32 matmuls/convolutions with TF32.
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("highest")
    if hasattr(torch.backends, "cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = False


class ViEEGAdapter:
    """Train and score a frozen ViEEG paper-spec or release row."""

    def __init__(
        self,
        config: ViEEGConfig,
        source_root: Union[str, Path],
        device: Union[str, torch.device],
    ) -> None:
        self.config = config
        self.source_root = Path(source_root).expanduser().resolve()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device {self.device} requested but CUDA is unavailable.")
        self._native_class = _load_native_vieeg(self.source_root)
        self._model: Optional[nn.Module] = None
        self._logit_scale: Optional[nn.Parameter] = None
        self._fit_seed: Optional[int] = None
        self._criterion = nn.CrossEntropyLoss()

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("ViEEG has not been fitted yet.")
        return self._model

    @property
    def logit_scale(self) -> nn.Parameter:
        if self._logit_scale is None:
            raise RuntimeError("ViEEG has not been fitted yet.")
        return self._logit_scale

    def _new_model(self) -> nn.Module:
        return self._native_class(
            time_length=self.config.time_length,
            n_channel=self.config.n_channel,
            hidden_dim=self.config.hidden_dim,
            n_layer=self.config.n_layer,
            n_head=self.config.n_head,
            dropout_rate=self.config.dropout_rate,
            device=str(self.device),
        ).to(device=self.device, dtype=torch.float32)

    def _initialise(self, seed: int) -> None:
        # Model initialisation must occur after formal/tuning seed assignment.
        _seed_everything(seed)
        self._model = self._new_model()
        self._logit_scale = nn.Parameter(
            torch.tensor(
                math.log(1.0 / 0.07), device=self.device, dtype=torch.float32
            )
        )

    def _loader(
        self,
        eeg: ArrayLike,
        visual: VisualInput,
        *,
        visual_indices: Optional[ArrayLike],
        batch_size: int,
        shuffle: bool,
        seed: int,
        name: str,
        num_workers: Optional[int] = None,
    ) -> DataLoader:
        dataset = _PairedDataset(
            eeg,
            visual,
            n_channel=self.config.n_channel,
            time_length=self.config.time_length,
            visual_dim=self.config.visual_dim,
            visual_indices=visual_indices,
            name=name,
        )
        if not len(dataset):
            raise ValueError(f"{name} is empty.")
        generator = torch.Generator()
        generator.manual_seed(seed)
        effective_workers = (
            self.config.num_workers if num_workers is None else int(num_workers)
        )
        if effective_workers < 0:
            raise ValueError("num_workers cannot be negative.")
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=effective_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=effective_workers > 0,
            worker_init_fn=_SeedWorker(seed),
            generator=generator,
            drop_last=False,
        )

    @staticmethod
    def _require_finite(value: torch.Tensor, name: str) -> None:
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f"Non-finite values encountered in {name}.")

    def _eeg_joint(self, eeg: torch.Tensor) -> torch.Tensor:
        self._require_finite(eeg, "EEG input")
        raw_eeg, foreground_eeg, mask_eeg = self.model(eeg)
        branches = []
        for name, branch in (
            ("raw EEG branch", raw_eeg),
            ("foreground EEG branch", foreground_eeg),
            ("mask EEG branch", mask_eeg),
        ):
            self._require_finite(branch, name)
            branches.append(F.normalize(branch, p=2, dim=1))
        joint = F.normalize(torch.cat(branches, dim=1), p=2, dim=1)
        self._require_finite(joint, "joint EEG embedding")
        return joint

    def _visual_joint(self, views: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(views) != 3:
            raise ValueError("ViEEG requires three visual views.")
        branches = []
        for index, view in enumerate(views):
            self._require_finite(view, f"visual view {index}")
            if view.ndim != 2 or view.shape[1] != self.config.visual_dim:
                raise ValueError(
                    f"Visual view {index} must have shape [B,{self.config.visual_dim}], "
                    f"got {tuple(view.shape)}."
                )
            branches.append(F.normalize(view, p=2, dim=1))
        joint = F.normalize(torch.cat(branches, dim=1), p=2, dim=1)
        self._require_finite(joint, "joint visual embedding")
        return joint

    def _paired_loss(self, batch: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(batch) != 4:
            raise ValueError(f"Expected EEG plus three visual views, got {len(batch)} items.")
        eeg = batch[0].to(
            device=self.device, dtype=torch.float32, non_blocking=True
        )
        views = [
            view.to(device=self.device, dtype=torch.float32, non_blocking=True)
            for view in batch[1:]
        ]
        eeg_joint = self._eeg_joint(eeg)
        visual_joint = self._visual_joint(views)
        logits = self.logit_scale.exp() * (eeg_joint @ visual_joint.transpose(0, 1))
        self._require_finite(logits, "ViEEG logits")
        target = torch.arange(logits.shape[0], device=self.device, dtype=torch.long)
        # The released objective is intentionally one-way EEG -> image CE.
        return self._criterion(logits, target)

    def _validate_loader(self, loader: DataLoader) -> float:
        self.model.eval()
        losses: list[float] = []
        with torch.no_grad():
            for batch in loader:
                losses.append(float(self._paired_loss(batch).item()))
        if not losses:
            raise ValueError("Validation loader is empty.")
        # Preserve the release trainer's mean-over-batches definition.
        return float(np.mean(losses, dtype=np.float64))

    def validate(
        self,
        eeg: ArrayLike,
        visual: VisualInput,
        *,
        visual_indices: Optional[ArrayLike] = None,
        batch_size: Optional[int] = None,
        seed: int = 2024,
    ) -> float:
        """Return native paired validation loss without changing model state."""

        loader = self._loader(
            eeg,
            visual,
            visual_indices=visual_indices,
            batch_size=batch_size or self.config.eval_batch_size,
            shuffle=False,
            seed=seed,
            name="validation",
            num_workers=0,
        )
        return self._validate_loader(loader)

    def fit(
        self,
        train_eeg: ArrayLike,
        train_visual: VisualInput,
        *,
        seed: int,
        epochs: Optional[int] = None,
        visual_indices: Optional[ArrayLike] = None,
        validation_sets: Optional[Iterable[ViEEGEvalSet]] = None,
    ) -> ViEEGFitResult:
        """Fit from a fresh seeded initialisation.

        Tuning passes all concept panels as ``validation_sets`` and reads
        ``best_epoch``.  Formal refits omit validation and pass the previously
        frozen epoch count.  This method never evaluates an official-test set.
        """

        epochs = self.config.max_epochs if epochs is None else int(epochs)
        if epochs < 1 or epochs > self.config.max_epochs:
            raise ValueError(
                f"epochs must lie in [1,{self.config.max_epochs}], got {epochs}."
            )
        eval_sets = tuple(validation_sets or ())
        names: list[str] = []
        for index, eval_set in enumerate(eval_sets):
            if not isinstance(eval_set, ViEEGEvalSet):
                raise TypeError(
                    "validation_sets must contain ViEEGEvalSet instances."
                )
            names.append(eval_set.name or f"validation_{index:03d}")
        if len(set(names)) != len(names):
            raise ValueError("Validation set names must be unique.")

        self._fit_seed = None
        self._initialise(seed)
        train_loader = self._loader(
            train_eeg,
            train_visual,
            visual_indices=visual_indices,
            batch_size=self.config.batch_size,
            shuffle=True,
            seed=seed,
            name="train",
            num_workers=self.config.num_workers,
        )
        validation_loaders = [
            self._loader(
                eval_set.eeg,
                eval_set.visual,
                visual_indices=eval_set.visual_indices,
                batch_size=self.config.eval_batch_size,
                shuffle=False,
                seed=seed,
                name=name,
                # A LOSO selector can expose 9 subjects x 10 panels.  Spawning
                # eight persistent workers for every tiny panel would create
                # hundreds of processes; training alone uses the frozen eight.
                num_workers=0,
            )
            for name, eval_set in zip(names, eval_sets)
        ]

        optimizer = torch.optim.Adam(
            list(self.model.parameters()) + [self.logit_scale],
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=self.config.adam_betas,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            # Keep the native maximum-epoch cosine trajectory when a formal
            # refit stops at the tuning-selected checkpoint epoch.
            optimizer, T_max=self.config.max_epochs
        )

        history: list[ViEEGEpochResult] = []
        steps = 0
        best_epoch: Optional[int] = None
        best_validation_loss: Optional[float] = None
        started = time.perf_counter()

        for epoch in range(1, epochs + 1):
            self.model.train()
            train_losses: list[float] = []
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self._paired_loss(batch)
                self._require_finite(loss, "ViEEG training loss")
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))
                steps += 1
            if not train_losses:
                raise ValueError("Training loader is empty.")

            validation_loss_map = {
                name: self._validate_loader(loader)
                for name, loader in zip(names, validation_loaders)
            }
            validation_loss = (
                float(np.mean(tuple(validation_loss_map.values()), dtype=np.float64))
                if validation_loss_map
                else None
            )
            if validation_loss is not None and (
                best_validation_loss is None
                or validation_loss < best_validation_loss
            ):
                # Strict inequality implements the frozen earlier-epoch tie break.
                best_validation_loss = validation_loss
                best_epoch = epoch

            history.append(
                ViEEGEpochResult(
                    epoch=epoch,
                    train_loss=float(np.mean(train_losses, dtype=np.float64)),
                    validation_loss=validation_loss,
                    validation_losses=dict(validation_loss_map),
                )
            )
            scheduler.step()

        elapsed = time.perf_counter() - started
        parameter_count = sum(parameter.numel() for parameter in self.model.parameters())
        parameter_count += self.logit_scale.numel()
        self._fit_seed = int(seed)
        return ViEEGFitResult(
            epochs=epochs,
            steps=steps,
            train_seconds=float(elapsed),
            parameter_count=int(parameter_count),
            best_epoch=best_epoch,
            best_validation_loss=best_validation_loss,
            history=tuple(history),
        )

    def export_inference_state(self) -> dict[str, Any]:
        """Return the complete, portable state required for ViEEG scoring."""

        if self._fit_seed is None:
            raise RuntimeError("ViEEG must be fitted or restored before export.")
        scale = self.logit_scale.detach().to(device="cpu").contiguous().clone()
        if scale.shape != torch.Size([]) or scale.dtype != torch.float32:
            raise RuntimeError("ViEEG logit_scale must be a scalar float32 tensor.")
        self._require_finite(scale, "ViEEG logit_scale")
        return {
            "model_state_dict": _cpu_contiguous_state_dict(self.model),
            "logit_scale": scale,
            "seed": self._fit_seed,
        }

    def restore_inference_state(self, state: Mapping[str, Any]) -> None:
        """Strictly restore a state produced by :meth:`export_inference_state`."""

        _require_exact_mapping_keys(
            state,
            {"model_state_dict", "logit_scale", "seed"},
            name="ViEEG inference state",
        )
        seed = state["seed"]
        if type(seed) is not int or seed < 0:
            raise ValueError("ViEEG inference seed must be a non-negative integer.")
        scale = state["logit_scale"]
        if not isinstance(scale, torch.Tensor):
            raise TypeError("ViEEG logit_scale must be a torch Tensor.")
        if scale.device.type != "cpu" or not scale.is_contiguous():
            raise ValueError("ViEEG logit_scale must be a contiguous CPU tensor.")
        if scale.shape != torch.Size([]) or scale.dtype != torch.float32:
            raise ValueError("ViEEG logit_scale must be a scalar float32 tensor.")
        self._require_finite(scale, "ViEEG logit_scale")

        _seed_everything(seed)
        restored_model = self._new_model()
        model_state = _validate_cpu_model_state_dict(
            state["model_state_dict"],
            restored_model,
            name="ViEEG model_state_dict",
        )
        restored_model.load_state_dict(model_state, strict=True)
        restored_scale = nn.Parameter(scale.to(device=self.device).clone())

        self._model = restored_model
        self._logit_scale = restored_scale
        self._fit_seed = seed

    def score(
        self,
        query_eeg: ArrayLike,
        gallery_visual: VisualInput,
        *,
        batch_size: Optional[int] = None,
    ) -> np.ndarray:
        """Return native unscaled cosine scores with shape ``[Q, G]``.

        The release evaluator omits the learned positive temperature during
        retrieval; doing the same preserves its score definition and rankings.
        """

        query_shape = _shape(query_eeg, "query_eeg")
        if len(query_shape) == 3 and query_shape[1:] == (
            self.config.n_channel,
            self.config.time_length,
        ):
            add_input_channel = True
        elif len(query_shape) == 4 and query_shape[1:] == (
            1,
            self.config.n_channel,
            self.config.time_length,
        ):
            add_input_channel = False
        else:
            raise ValueError(
                "query_eeg must have shape "
                f"[Q,{self.config.n_channel},{self.config.time_length}] or "
                f"[Q,1,{self.config.n_channel},{self.config.time_length}], "
                f"got {query_shape}."
            )
        if query_shape[0] == 0:
            raise ValueError("query_eeg is empty.")

        gallery_views = _normalise_visual_input(
            gallery_visual,
            visual_dim=self.config.visual_dim,
            name="gallery_visual",
        )
        gallery_count = _shape(gallery_views[0], "gallery_visual[0]")[0]
        if gallery_count == 0:
            raise ValueError("gallery_visual is empty.")

        self.model.eval()
        with torch.no_grad():
            gallery_tensors = [
                _tensor_copy(view).to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
                for view in gallery_views
            ]
            gallery_joint = self._visual_joint(gallery_tensors)

            scores: list[torch.Tensor] = []
            effective_batch = batch_size or self.config.eval_batch_size
            for start in range(0, query_shape[0], effective_batch):
                stop = min(start + effective_batch, query_shape[0])
                eeg = _tensor_copy(query_eeg[start:stop])
                if add_input_channel:
                    eeg = eeg.unsqueeze(1)
                eeg = eeg.to(
                    device=self.device, dtype=torch.float32, non_blocking=True
                )
                query_joint = self._eeg_joint(eeg)
                scores.append((query_joint @ gallery_joint.transpose(0, 1)).cpu())

        score_matrix = torch.cat(scores, dim=0).numpy().astype(np.float32, copy=False)
        expected_shape = (query_shape[0], gallery_count)
        if score_matrix.shape != expected_shape:
            raise RuntimeError(
                f"ViEEG score shape {score_matrix.shape} != {expected_shape}."
            )
        if not np.isfinite(score_matrix).all():
            raise FloatingPointError("ViEEG score matrix contains non-finite values.")
        return score_matrix


__all__ = [
    "PAPER_ROW",
    "RELEASE_ROW",
    "VIEEG_ROWS",
    "ViEEGAdapter",
    "ViEEGConfig",
    "ViEEGEpochResult",
    "ViEEGEvalSet",
    "ViEEGFitResult",
]
