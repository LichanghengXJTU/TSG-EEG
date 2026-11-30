"""Native Brain-HIVE adapter for the unified THINGS-EEG2 benchmark.

The adapter intentionally imports the released Brain-HIVE model modules from a
caller-supplied source checkout.  It does not import the released Trainer or
data pipeline: benchmark data, legal validation panels, and the final official
gallery are supplied explicitly by the unified runner.

Both frozen HIVE rows use the released ``BrainCLIPModel`` architecture:

* a full-window 17 x 250 ``brain_mlp`` EEG encoder;
* three trainable visual projections whose outputs are summed and refined;
* L2-normalised EEG and image embeddings with a learned logit scale; and
* symmetric diagonal CLIP cross-entropy.

Visual inputs are flat arrays only at this adapter boundary.  They are split
back into the named upstream branches before every model call.  Consequently,
the paper row consumes RN50+B32+VAE (2560 values), while the release row
consumes SynCLR+B32+VAE (2304 values).
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import random
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


PAPER_ROW_ID = "hive_paper_rn50_b32_vae_g17"
RELEASE_ROW_ID = "hive_release_synclr_b32_vae_g17"
# Reconstruction uses an H14 fusion branch; retrieval uses SynCLR.
RECON_RELEASE_ROW_ID = "hive_release_h14_b32_vae_g17"

RN50_KEY = "RN50"
SYNCLR_KEY = "synclr_vit_b_16"
CLIP_B32_KEY = "CLIP-ViT-B-32-laion2B-s34B-b79K"
VAE_KEY = "vae"

EEG_CHANNELS = 17
EEG_SAMPLES = 250
HIDDEN_SIZE = 1024
LOGIT_SCALE_INIT = 2.6592

_ROW_BRANCHES: dict[str, tuple[tuple[str, int], ...]] = {
    PAPER_ROW_ID: (
        (RN50_KEY, 1024),
        (CLIP_B32_KEY, 512),
        (VAE_KEY, 1024),
    ),
    RELEASE_ROW_ID: (
        (SYNCLR_KEY, 768),
        (CLIP_B32_KEY, 512),
        (VAE_KEY, 1024),
    ),
    RECON_RELEASE_ROW_ID: (
        ("CLIP-ViT-H-14-laion2B-s32B-b79K", 1024),
        (CLIP_B32_KEY, 512),
        (VAE_KEY, 1024),
    ),
}

_UPSTREAM_MODULES: dict[Path, tuple[Any, Any]] = {}


@dataclass(frozen=True)
class HiveConfig:
    """Frozen native configuration for one of the two formal HIVE rows."""

    row_id: str
    seed: int
    batch_size: int = 1024
    eval_batch_size: int = 200
    num_workers: int = 8
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    adam_betas: tuple[float, float] = (0.9, 0.995)
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    bf16: bool = True
    vision_intermediate_size: int = 1024
    freeze_vision_model: bool = False
    branch_names: tuple[str, ...] = field(init=False)
    branch_dims: tuple[int, ...] = field(init=False)
    visual_dim: int = field(init=False)
    warmup_steps: int = field(init=False)

    def __post_init__(self) -> None:
        if self.row_id not in _ROW_BRANCHES:
            choices = ", ".join(sorted(_ROW_BRANCHES))
            raise ValueError(f"Unknown HIVE row {self.row_id!r}; expected one of {choices}")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if self.batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch sizes must be positive")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.learning_rate != 5e-4:
            raise ValueError("HIVE learning_rate is frozen at 5e-4")
        if self.weight_decay != 0.05:
            raise ValueError("HIVE weight_decay is frozen at 0.05")
        if tuple(self.adam_betas) != (0.9, 0.995):
            raise ValueError("HIVE AdamW betas are frozen at (0.9, 0.995)")
        if self.max_grad_norm != 1.0:
            raise ValueError("HIVE gradient clipping is frozen at 1.0")
        if self.dropout != 0.1:
            raise ValueError("HIVE dropout is frozen at 0.1")
        if self.vision_intermediate_size < 1:
            raise ValueError("vision_intermediate_size must be positive")
        if type(self.freeze_vision_model) is not bool:
            raise TypeError("freeze_vision_model must be boolean")

        branches = _ROW_BRANCHES[self.row_id]
        object.__setattr__(self, "branch_names", tuple(name for name, _ in branches))
        object.__setattr__(self, "branch_dims", tuple(width for _, width in branches))
        object.__setattr__(self, "visual_dim", sum(width for _, width in branches))
        object.__setattr__(self, "warmup_steps", 10 if self.row_id == PAPER_ROW_ID else 0)


@dataclass(frozen=True)
class HiveEpochStats:
    epoch: int
    mean_loss: float
    steps: int
    examples: int


@dataclass(frozen=True)
class HiveFitResult:
    epochs: int
    steps: int
    train_seconds: float
    trainable_parameters: int
    history: tuple[HiveEpochStats, ...]


@dataclass(frozen=True)
class HiveValidation:
    scores: np.ndarray
    loss: float
    top1: float


def native_clip_loss(logits_per_brain: torch.Tensor) -> torch.Tensor:
    """Released HIVE's symmetric diagonal CLIP objective."""

    if logits_per_brain.ndim != 2:
        raise ValueError(
            "native_clip_loss expects a matrix, got "
            f"shape {tuple(logits_per_brain.shape)}"
        )
    rows, columns = logits_per_brain.shape
    if rows < 1 or rows != columns:
        raise ValueError(
            "native HIVE training requires a non-empty square paired batch, got "
            f"{rows}x{columns}"
        )
    labels = torch.arange(rows, device=logits_per_brain.device)
    brain_to_image = F.cross_entropy(logits_per_brain, labels)
    image_to_brain = F.cross_entropy(logits_per_brain.t(), labels)
    return (brain_to_image + image_to_brain) / 2.0


class HiveAdapter:
    """Train and score one frozen Brain-HIVE row without the upstream Trainer.

    ``fit`` only sees the arrays explicitly passed to it and trains for a fixed
    number of epochs.  Tuning code can use ``on_epoch_end`` with legal dev
    panels, or directly combine ``make_train_loader``, ``make_optimizer``, and
    ``train_epoch``.  The adapter never performs model selection itself.
    """

    def __init__(
        self,
        config: HiveConfig,
        source_root: str | Path,
        device: str | torch.device,
    ) -> None:
        self.config = config
        self.source_root = Path(source_root).expanduser().resolve()
        self.device = torch.device(device)

        _seed_everything(config.seed)
        if self.device.type == "cuda":
            # The released TrainingArguments set tf32=false.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        models_clip, _ = _load_upstream_modules(self.source_root)
        proj_meta = {
            name: width
            for name, width in zip(config.branch_names, config.branch_dims)
        }
        upstream_config = models_clip.CLIPConfig(
            hidden_size=HIDDEN_SIZE,
            intermediate_size=config.vision_intermediate_size,
            logit_scale_init_value=LOGIT_SCALE_INIT,
            dropout=config.dropout,
            brain_backbone="brain_mlp",
            brain_channels=EEG_CHANNELS,
            brain_sequence_length=EEG_SAMPLES,
            brain_embedding_dim=1440,
            proj_meta=proj_meta,
        )
        self.model: nn.Module = models_clip.BrainCLIPModel(upstream_config)
        self.model.to(self.device)
        self._frozen_vision_bound = not config.freeze_vision_model
        if config.freeze_vision_model:
            # Reconstruction follows upstream train_clip.py: the image-side
            # FusionEncoder is copied from the matching diffusion prior and is
            # never optimized with EEG.  Keep the random placeholder frozen
            # until bind_frozen_vision_model() replaces it; train_epoch fails
            # closed if that binding was omitted.
            self.model.vision_model.requires_grad_(False)

    def bind_frozen_vision_model(self, source: nn.Module) -> None:
        """Copy the matching prior's vision fuser and freeze it for EEG fitting."""

        if not self.config.freeze_vision_model:
            raise RuntimeError("this HIVE adapter was not configured for a frozen prior vision model")
        if not isinstance(source, nn.Module):
            raise TypeError("source vision model must be a torch module")
        self.model.vision_model.load_state_dict(source.state_dict(), strict=True)
        self.model.vision_model.to(self.device)
        self.model.vision_model.requires_grad_(False)
        self._frozen_vision_bound = True

    @property
    def trainable_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)

    def make_train_loader(
        self,
        train_eeg: np.ndarray | torch.Tensor,
        train_visual: np.ndarray | torch.Tensor,
        subject_ids: np.ndarray | torch.Tensor | Sequence[int] | None = None,
    ) -> DataLoader:
        eeg = _as_cpu_float_tensor(train_eeg, "train_eeg")
        visual = _as_cpu_float_tensor(train_visual, "train_visual")
        _validate_eeg_shape(eeg, "train_eeg")
        self._validate_visual_shape(visual, "train_visual")
        if eeg.shape[0] != visual.shape[0]:
            raise ValueError(
                "train_eeg and train_visual must contain the same number of rows, "
                f"got {eeg.shape[0]} and {visual.shape[0]}"
            )

        ids = _as_subject_ids(subject_ids, eeg.shape[0])
        dataset = TensorDataset(eeg, visual) if ids is None else TensorDataset(eeg, visual, ids)
        generator = torch.Generator()
        generator.manual_seed(self.config.seed)
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=self.config.num_workers,
            pin_memory=False,
            persistent_workers=False,
            worker_init_fn=_seed_loader_worker,
            generator=generator,
        )

    def make_optimizer(
        self, total_steps: int
    ) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler]:
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        if self.config.warmup_steps > total_steps:
            raise ValueError(
                f"warmup_steps={self.config.warmup_steps} exceeds total_steps={total_steps}"
            )

        decay, no_decay = _native_adamw_parameter_groups(self.model)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.config.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.config.learning_rate,
            betas=self.config.adam_betas,
            eps=self.config.adam_epsilon,
            fused=self.device.type == "cuda",
        )

        def lr_lambda(current_step: int) -> float:
            warmup = self.config.warmup_steps
            if current_step < warmup:
                return float(current_step) / float(max(1, warmup))
            progress = float(current_step - warmup) / float(max(1, total_steps - warmup))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return optimizer, scheduler

    def train_epoch(
        self,
        loader: Iterable[Sequence[torch.Tensor]],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        *,
        epoch: int,
    ) -> HiveEpochStats:
        """Run one native HIVE epoch over paired, randomly shuffled batches."""

        if epoch < 1:
            raise ValueError("epoch is one-based and must be positive")
        if self.config.freeze_vision_model and not self._frozen_vision_bound:
            raise RuntimeError(
                "HIVE reconstruction training requires the matching prior vision model"
            )
        self.model.train()
        weighted_loss = 0.0
        examples = 0
        steps = 0

        for packed_batch in loader:
            if len(packed_batch) == 2:
                eeg_cpu, visual_cpu = packed_batch
                subject_cpu = None
            elif len(packed_batch) == 3:
                eeg_cpu, visual_cpu, subject_cpu = packed_batch
            else:
                raise ValueError("HIVE batches must contain EEG, visual, and optional subject IDs")

            eeg = eeg_cpu.to(self.device, dtype=torch.float32, non_blocking=False)
            visual = visual_cpu.to(self.device, dtype=torch.float32, non_blocking=False)
            subject_ids = (
                None
                if subject_cpu is None
                else subject_cpu.to(self.device, dtype=torch.long, non_blocking=False)
            )
            _require_finite(eeg, "training EEG batch")
            _require_finite(visual, "training visual batch")
            embs = self._split_visual(visual)

            optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                output = self.model(
                    brain_signals=eeg,
                    embs=embs,
                    subject_ids=subject_ids,
                    return_loss=False,
                )
                # Keep the objective explicit at the adapter boundary.  This is
                # algebraically the same clip_loss called by the upstream model.
                loss = native_clip_loss(output.logits_per_brain)

            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("HIVE training loss is non-finite")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.max_grad_norm
            )
            if not bool(torch.isfinite(grad_norm)):
                raise FloatingPointError("HIVE gradient norm is non-finite")
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            batch_size = int(eeg.shape[0])
            weighted_loss += float(loss.detach().float().cpu()) * batch_size
            examples += batch_size
            steps += 1

        if examples == 0:
            raise ValueError("training loader yielded no examples")
        return HiveEpochStats(
            epoch=epoch,
            mean_loss=weighted_loss / examples,
            steps=steps,
            examples=examples,
        )

    def fit(
        self,
        train_eeg: np.ndarray | torch.Tensor,
        train_visual: np.ndarray | torch.Tensor,
        subject_ids: np.ndarray | torch.Tensor | Sequence[int] | None,
        epochs: int,
        *,
        on_epoch_end: Callable[["HiveAdapter", HiveEpochStats], None] | None = None,
    ) -> HiveFitResult:
        """Fit from the adapter's fresh initialisation for exactly ``epochs``."""

        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        loader = self.make_train_loader(train_eeg, train_visual, subject_ids)
        if epochs > 25:
            raise ValueError("HIVE formal/tuning epochs cannot exceed the frozen 25-epoch horizon")
        # A selected epoch is a checkpoint on the original 25-epoch cosine
        # trajectory.  Formal refits stop at that epoch without compressing
        # the learning-rate schedule into a shorter trajectory.
        total_steps = 25 * len(loader)
        optimizer, scheduler = self.make_optimizer(total_steps)

        started = time.perf_counter()
        history: list[HiveEpochStats] = []
        for epoch in range(1, epochs + 1):
            stats = self.train_epoch(
                loader,
                optimizer,
                scheduler,
                epoch=epoch,
            )
            history.append(stats)
            if on_epoch_end is not None:
                on_epoch_end(self, stats)
        elapsed = time.perf_counter() - started

        return HiveFitResult(
            epochs=epochs,
            steps=sum(item.steps for item in history),
            train_seconds=elapsed,
            trainable_parameters=self.trainable_parameters,
            history=tuple(history),
        )

    @torch.inference_mode()
    def score(
        self,
        query_eeg: np.ndarray | torch.Tensor,
        gallery_visual: np.ndarray | torch.Tensor,
        subject_ids: np.ndarray | torch.Tensor | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Return a float32 EEG-query x image-gallery score matrix."""

        eeg = _as_cpu_float_tensor(query_eeg, "query_eeg")
        visual = _as_cpu_float_tensor(gallery_visual, "gallery_visual")
        _validate_eeg_shape(eeg, "query_eeg")
        self._validate_visual_shape(visual, "gallery_visual")
        ids = _as_subject_ids(subject_ids, eeg.shape[0])

        self.model.eval()
        brain_chunks: list[torch.Tensor] = []
        for start in range(0, eeg.shape[0], self.config.eval_batch_size):
            stop = min(start + self.config.eval_batch_size, eeg.shape[0])
            eeg_batch = eeg[start:stop].to(self.device, dtype=torch.float32)
            id_batch = None if ids is None else ids[start:stop].to(self.device)
            _require_finite(eeg_batch, "scoring EEG batch")
            with self._autocast():
                brain = self.model.get_brain_features(
                    eeg_batch,
                    subject_ids=id_batch,
                )
                brain = _native_l2_normalize(brain, "brain embeddings")
            brain_chunks.append(brain)

        image_chunks: list[torch.Tensor] = []
        for start in range(0, visual.shape[0], self.config.eval_batch_size):
            stop = min(start + self.config.eval_batch_size, visual.shape[0])
            visual_batch = visual[start:stop].to(self.device, dtype=torch.float32)
            _require_finite(visual_batch, "scoring visual batch")
            with self._autocast():
                image = self.model.get_image_features(self._split_visual(visual_batch))
                image = _native_l2_normalize(image, "image embeddings")
            image_chunks.append(image)

        brain_embeds = torch.cat(brain_chunks, dim=0)
        image_embeds = torch.cat(image_chunks, dim=0)
        # Keeping the embedding dtype here reproduces the released bf16
        # similarity matmul; multiplication by the FP32 scale yields the final
        # score artifact, which is explicitly stored as float32.
        scores = (brain_embeds @ image_embeds.t()) * self.model.logit_scale.exp()
        scores = scores.float()
        _require_finite(scores, "HIVE score matrix")
        expected = (eeg.shape[0], visual.shape[0])
        if tuple(scores.shape) != expected:
            raise AssertionError(f"HIVE score shape {tuple(scores.shape)} != {expected}")
        return scores.cpu().numpy()

    def validation_scores(
        self,
        validation_eeg: np.ndarray | torch.Tensor,
        validation_visual: np.ndarray | torch.Tensor,
        subject_ids: np.ndarray | torch.Tensor | Sequence[int] | None = None,
    ) -> np.ndarray:
        """Score a caller-supplied legal validation panel."""

        return self.score(validation_eeg, validation_visual, subject_ids)

    def validation_loss(self, scores: np.ndarray | torch.Tensor) -> float:
        tensor = torch.as_tensor(scores, dtype=torch.float32)
        _require_finite(tensor, "validation scores")
        return float(native_clip_loss(tensor).detach().cpu())

    def validate(
        self,
        validation_eeg: np.ndarray | torch.Tensor,
        validation_visual: np.ndarray | torch.Tensor,
        subject_ids: np.ndarray | torch.Tensor | Sequence[int] | None = None,
    ) -> HiveValidation:
        scores = self.validation_scores(validation_eeg, validation_visual, subject_ids)
        if scores.shape[0] != scores.shape[1]:
            raise ValueError(
                "HIVE validation requires paired square EEG/image panels, got "
                f"{scores.shape}"
            )
        diagonal = np.diag(scores)
        # Conservative ties: rank_i equals the count of gallery scores greater
        # than or equal to the matching score, including the match itself.
        ranks = np.sum(scores >= diagonal[:, None], axis=1)
        return HiveValidation(
            scores=scores,
            loss=self.validation_loss(scores),
            top1=float(np.mean(ranks <= 1)),
        )

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Copy model state to CPU for in-memory tuning selection."""

        return _cpu_contiguous_state_dict(self.model)

    def restore(self, state: Mapping[str, torch.Tensor]) -> None:
        self.model.load_state_dict(dict(state), strict=True)
        self.model.to(self.device)

    def export_inference_state(self) -> dict[str, Any]:
        """Return the complete, portable state required for HIVE scoring."""

        return {"model_state_dict": _cpu_contiguous_state_dict(self.model)}

    def restore_inference_state(self, state: Mapping[str, Any]) -> None:
        """Strictly restore a state produced by :meth:`export_inference_state`."""

        _require_exact_mapping_keys(
            state,
            {"model_state_dict"},
            name="HIVE inference state",
        )
        model_state = _validate_cpu_model_state_dict(
            state["model_state_dict"],
            self.model,
            name="HIVE model_state_dict",
        )
        self.model.load_state_dict(model_state, strict=True)
        self.model.to(self.device)
        if getattr(getattr(self, "config", None), "freeze_vision_model", False):
            self.model.vision_model.requires_grad_(False)
            self._frozen_vision_bound = True

    def _validate_visual_shape(self, visual: torch.Tensor, name: str) -> None:
        if visual.ndim != 2 or visual.shape[0] < 1 or visual.shape[1] != self.config.visual_dim:
            raise ValueError(
                f"{name} must have shape [N,{self.config.visual_dim}] for "
                f"{self.config.row_id}, got {tuple(visual.shape)}"
            )

    def _split_visual(self, visual: torch.Tensor) -> dict[str, torch.Tensor]:
        self._validate_visual_shape(visual, "visual batch")
        pieces = torch.split(visual, self.config.branch_dims, dim=-1)
        return {
            name: piece.contiguous()
            for name, piece in zip(self.config.branch_names, pieces)
        }

    def _autocast(self):
        if self.config.bf16 and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()


def _resolve_upstream_main(source_root: Path) -> Path:
    candidates = (source_root / "main", source_root)
    for candidate in candidates:
        if (
            (candidate / "__init__.py").is_file()
            and (candidate / "models_clip.py").is_file()
            and (candidate / "models_brain.py").is_file()
            and (candidate / "layers.py").is_file()
        ):
            return candidate.resolve()
    raise FileNotFoundError(
        "source_root must be the Brain-HIVE checkout or its main package; "
        f"could not find models_clip.py below {source_root}"
    )


def _load_upstream_modules(source_root: Path) -> tuple[Any, Any]:
    main_dir = _resolve_upstream_main(source_root)
    cached = _UPSTREAM_MODULES.get(main_dir)
    if cached is not None:
        return cached

    package_name = f"_tsgeeg_hive_upstream_{len(_UPSTREAM_MODULES)}"
    spec = importlib.util.spec_from_file_location(
        package_name,
        main_dir / "__init__.py",
        submodule_search_locations=[str(main_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not construct an import spec for {main_dir}")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    try:
        spec.loader.exec_module(package)
        models_brain = importlib.import_module(f"{package_name}.models_brain")
        models_clip = importlib.import_module(f"{package_name}.models_clip")
    except Exception:
        for module_name in tuple(sys.modules):
            if module_name == package_name or module_name.startswith(package_name + "."):
                sys.modules.pop(module_name, None)
        raise

    # Released BrainEncoder.forward requires subject_ids positionally even for
    # non-ATM backbones, while BrainCLIPModel intentionally supplies it only to
    # ATM.  Add the missing default in memory and preserve ATM behaviour.
    if not getattr(models_brain.BrainEncoder, "_tsgeeg_subject_compat", False):
        def compatible_forward(
            encoder: nn.Module,
            brain_signals: torch.Tensor,
            subject_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            additional_kwargs: dict[str, torch.Tensor] = {}
            if isinstance(encoder.backbone, models_brain.ATM):
                if subject_ids is None:
                    raise ValueError("ATM requires subject_ids")
                additional_kwargs["subject_ids"] = subject_ids
            return encoder.backbone(brain_signals, **additional_kwargs)

        models_brain.BrainEncoder.forward = compatible_forward
        models_brain.BrainEncoder._tsgeeg_subject_compat = True

    loaded = (models_clip, models_brain)
    _UPSTREAM_MODULES[main_dir] = loaded
    return loaded


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _seed_loader_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _as_cpu_float_tensor(value: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if not value.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {value.dtype}")
        if value.device.type != "cpu":
            raise ValueError(f"{name} must be CPU-backed at the adapter boundary")
        return value.detach()

    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"{name} must have a floating dtype, got {array.dtype}")
    return torch.as_tensor(array)


def _as_subject_ids(
    value: np.ndarray | torch.Tensor | Sequence[int] | None,
    rows: int,
) -> torch.Tensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError("subject_ids must be CPU-backed at the adapter boundary")
        if value.is_floating_point() or value.is_complex():
            raise TypeError("subject_ids must have an integer dtype")
        ids = value.detach().to(dtype=torch.long)
    else:
        array = np.asarray(value)
        if not np.issubdtype(array.dtype, np.integer):
            raise TypeError("subject_ids must have an integer dtype")
        ids = torch.as_tensor(array, dtype=torch.long)
    if ids.ndim != 1 or ids.shape[0] != rows:
        raise ValueError(f"subject_ids must have shape [{rows}], got {tuple(ids.shape)}")
    return ids


def _validate_eeg_shape(eeg: torch.Tensor, name: str) -> None:
    expected = (EEG_CHANNELS, EEG_SAMPLES)
    if eeg.ndim != 3 or eeg.shape[0] < 1 or tuple(eeg.shape[1:]) != expected:
        raise ValueError(f"{name} must have shape [N,17,250], got {tuple(eeg.shape)}")


def _native_l2_normalize(value: torch.Tensor, name: str) -> torch.Tensor:
    result = value / value.norm(p=2, dim=-1, keepdim=True)
    _require_finite(result, name)
    return result


def _require_finite(value: torch.Tensor, name: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"{name} contains non-finite values")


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
        raise TypeError(f"{name} must be a mapping")
    actual = set(value)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(
            f"{name} keys do not match: missing={missing}, unexpected={unexpected}"
        )


def _validate_cpu_model_state_dict(
    value: Any,
    model: nn.Module,
    *,
    name: str,
) -> dict[str, torch.Tensor]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    expected = model.state_dict()
    actual_keys = set(value)
    expected_keys = set(expected)
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise ValueError(
            f"{name} keys do not match: missing={missing}, unexpected={unexpected}"
        )
    result: dict[str, torch.Tensor] = {}
    for key, expected_tensor in expected.items():
        tensor = value[key]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name}[{key!r}] must be a torch Tensor")
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError(f"{name}[{key!r}] must be a contiguous CPU tensor")
        if tensor.shape != expected_tensor.shape or tensor.dtype != expected_tensor.dtype:
            raise ValueError(
                f"{name}[{key!r}] has shape/dtype {tuple(tensor.shape)}/{tensor.dtype}; "
                f"expected {tuple(expected_tensor.shape)}/{expected_tensor.dtype}"
            )
        result[key] = tensor
    return result


def _native_adamw_parameter_groups(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Match Trainer's decay split without importing Trainer."""

    layer_norm_parameter_ids = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.LayerNorm)
        for parameter in module.parameters(recurse=False)
    }
    forbidden = re.compile(r"bias|layernorm|rmsnorm", flags=re.IGNORECASE)
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in layer_norm_parameter_ids or forbidden.search(name):
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    if not decay or not no_decay:
        raise AssertionError("unexpected HIVE AdamW parameter grouping")
    return decay, no_decay


__all__ = [
    "PAPER_ROW_ID",
    "RELEASE_ROW_ID",
    "HiveConfig",
    "HiveEpochStats",
    "HiveFitResult",
    "HiveValidation",
    "HiveAdapter",
    "native_clip_loss",
]
