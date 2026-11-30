from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

from .upstream_contract import EEGIT_COMMIT, EEGIT_FILE_SHA256, N_OFFICIAL
from .io import sha256_file
from .hook_metrics import conservative_target_ranks


@dataclass(frozen=True)
class EEGiTMetrics:
    top1: float
    top5: float
    mrr: float

    def as_dict(self) -> dict[str, float]:
        return {
            "top1": self.top1,
            "top5": self.top5,
            "mrr": self.mrr,
            "eegit_mAP": self.mrr,
        }


_MODULE_CACHE: dict[Path, Any] = {}


def validate_eegit_checkout(root: Path) -> dict[str, str]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"EEGiT source checkout is missing: {root}")
    if not (root / ".git").exists():
        raise ValueError("EEGiT source must be a Git checkout root")
    for relative, expected in EEGIT_FILE_SHA256.items():
        actual = sha256_file(root / relative)
        if actual != expected:
            raise RuntimeError(f"EEGiT file changed: {relative}: {actual} != {expected}")
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(f"EEGiT source is not a readable Git checkout: {root}") from error
    commit = completed.stdout.strip()
    if commit != EEGIT_COMMIT:
        raise RuntimeError(f"EEGiT checkout changed: {commit} != {EEGIT_COMMIT}")
    return {"commit": commit, "main_sha256": EEGIT_FILE_SHA256['main.py']}


def load_eegit_main(root: Path):
    root = root.expanduser().resolve()
    if root in _MODULE_CACHE:
        return _MODULE_CACHE[root]
    validate_eegit_checkout(root)
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    try:
        import cv2  # noqa: F401
    except ImportError:
        # EEGiT's utility module imports OpenCV for unrelated image helpers.
        # The ranking hooks never access it, so avoid a 50 MB runtime-only
        # dependency while keeping the upstream source byte-for-byte intact.
        sys.modules["cv2"] = ModuleType("cv2")
    # The released module chooses a GPU through nvidia-smi at import time even
    # though the ranking hooks do not use that global. Neutralise only this
    # import-time device probe; the four inherited hook methods stay untouched.
    utils = __import__("base.utils", fromlist=["get_device"])
    original_get_device = utils.get_device
    utils.get_device = lambda _value: 0
    module_name = "eegit_upstream_dc402f9_main"
    spec = importlib.util.spec_from_file_location(module_name, root / "main.py")
    if spec is None or spec.loader is None:
        raise ImportError(root / "main.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        utils.get_device = original_get_device
    _MODULE_CACHE[root] = module
    return module


def _score_replay_class(module):
    import pytorch_lightning as pl
    import torch

    upstream = module.PLModel

    class ScoreReplayPLModel(upstream):
        def __init__(self, *, epoch: int, val_path: Path) -> None:
            pl.LightningModule.__init__(self)
            self.register_buffer("_device_anchor", torch.zeros(1), persistent=False)
            self.all_predicted_classes: list[np.ndarray] = []
            self.all_true_labels: list[int] = []
            self.mAP_total: Any = 0
            self.match_similarities: list[float] = []
            self.val_path = str(val_path)
            self.captured: dict[str, float] = {}
            self._trainer = SimpleNamespace(
                callback_metrics={},
                current_epoch=int(epoch),
            )

        def forward(self, batch, sample_posterior: bool = False):
            del sample_posterior
            scores = batch["scores"].to(dtype=torch.float32)
            if tuple(scores.shape) != (N_OFFICIAL, N_OFFICIAL):
                raise ValueError(f"score replay requires 200x200 scores, got {tuple(scores.shape)}")
            # The extra constant coordinate prevents a zero-norm query. The
            # inherited hook normalises each row, so the resulting similarities
            # are a positive row-wise scaling of the original score matrix.
            ones = torch.ones((N_OFFICIAL, 1), dtype=scores.dtype, device=scores.device)
            eeg_z = torch.cat((scores, ones), dim=1)
            img_z = torch.cat(
                (
                    torch.eye(N_OFFICIAL, dtype=scores.dtype, device=scores.device),
                    torch.zeros((N_OFFICIAL, 1), dtype=scores.dtype, device=scores.device),
                ),
                dim=1,
            )
            return eeg_z, img_z, scores.new_zeros(())

        def log(self, name: str, value: Any, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            tensor = torch.as_tensor(value).detach().cpu()
            if tensor.numel() != 1:
                raise ValueError(f"EEGiT hook logged non-scalar {name}: {tuple(tensor.shape)}")
            scalar = float(tensor.item())
            self.captured[name] = scalar
            self._trainer.callback_metrics[name] = torch.tensor(scalar)

    for name in (
        "validation_step",
        "on_validation_epoch_end",
        "test_step",
        "on_test_epoch_end",
    ):
        if getattr(ScoreReplayPLModel, name) is not getattr(upstream, name):
            raise AssertionError(f"score replay overrode upstream EEGiT hook {name}")
    return ScoreReplayPLModel


class EEGiTHookRunner:
    def __init__(self, eegit_root: Path, work_root: Path) -> None:
        self.eegit_root = eegit_root.expanduser().resolve()
        self.work_root = work_root.expanduser().resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.module = load_eegit_main(self.eegit_root)
        self.model_type = _score_replay_class(self.module)

    @staticmethod
    def _batch(scores: np.ndarray):
        import torch

        values = np.asarray(scores, dtype=np.float32)
        if values.shape != (N_OFFICIAL, N_OFFICIAL) or not np.isfinite(values).all():
            raise ValueError(f"invalid score matrix: {values.shape}/{values.dtype}")
        return {
            "idx": torch.arange(N_OFFICIAL, dtype=torch.long),
            "scores": torch.from_numpy(values.copy()),
        }

    def validation(self, scores: np.ndarray, *, epoch: int) -> EEGiTMetrics:
        model = self.model_type(epoch=epoch, val_path=self.work_root / "vallog_eachepoch.json")
        model.validation_step(self._batch(scores), 0)
        model.on_validation_epoch_end()
        return EEGiTMetrics(
            top1=float(model.captured["val_top1_acc"]),
            top5=float(model.captured["val_top5_acc"]),
            mrr=_reciprocal_rank_from_scores(scores),
        )

    def test(self, scores: np.ndarray) -> EEGiTMetrics:
        model = self.model_type(epoch=0, val_path=self.work_root / "unused_validation.json")
        model.test_step(self._batch(scores), 0)
        model.on_test_epoch_end()
        return EEGiTMetrics(
            top1=float(model.captured["test_top1_acc"]),
            top5=float(model.captured["test_top5_acc"]),
            mrr=float(model.captured["mAP"]),
        )


def _reciprocal_rank_from_scores(scores: np.ndarray) -> float:
    values = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-values, axis=1, kind="stable")
    targets = np.arange(len(values))[:, None]
    ranks = np.argmax(order == targets, axis=1) + 1
    return float(np.mean(1.0 / ranks, dtype=np.float64))


def eegit_replay_target_ranks(scores: np.ndarray) -> np.ndarray:
    """Recompute the exact ranks seen by EEGiT's inherited CPU test hook."""
    import torch

    values = np.asarray(scores, dtype=np.float32)
    if values.shape != (N_OFFICIAL, N_OFFICIAL) or not np.isfinite(values).all():
        raise ValueError(f"invalid score matrix: {values.shape}/{values.dtype}")
    with torch.no_grad():
        score_tensor = torch.from_numpy(values.copy())
        eeg_z = torch.cat(
            (score_tensor, torch.ones((N_OFFICIAL, 1), dtype=torch.float32)),
            dim=1,
        )
        img_z = torch.cat(
            (
                torch.eye(N_OFFICIAL, dtype=torch.float32),
                torch.zeros((N_OFFICIAL, 1), dtype=torch.float32),
            ),
            dim=1,
        )
        similarity = (eeg_z / eeg_z.norm(dim=-1, keepdim=True)) @ img_z.T
        order = torch.argsort(-similarity, dim=1)
        targets = torch.arange(N_OFFICIAL, dtype=torch.long)[:, None]
        ranks = torch.argmax((order == targets).to(torch.int64), dim=1) + 1
    return ranks.cpu().numpy().astype(np.int64, copy=False)


def eegit_sequential_mrr(ranks: np.ndarray) -> float:
    """Mirror EEGiT's float32, row-by-row ``mAP_total += 1 / rank``."""
    import torch

    values = np.asarray(ranks, dtype=np.int64)
    if values.shape != (N_OFFICIAL,) or np.any(values < 1) or np.any(values > N_OFFICIAL):
        raise ValueError(f"invalid rank vector: {values.shape}")
    total: Any = 0
    for rank in torch.from_numpy(values.copy()):
        total += 1 / rank
    return float((total / len(values)).item())


def eegit_replay_rank_audit(scores: np.ndarray, hook_mrr: float) -> dict[str, float | int]:
    """Prove rank preservation separately from float32 aggregation precision."""
    native_ranks = conservative_target_ranks(scores)
    replay_ranks = eegit_replay_target_ranks(scores)
    expected_hook_mrr = eegit_sequential_mrr(replay_ranks)
    return {
        "raw_vs_replay_rank_mismatch_queries": int(np.sum(native_ranks != replay_ranks)),
        "expected_eegit_float32_mAP": expected_hook_mrr,
        "hook_vs_expected_mAP_abs_delta": float(abs(float(hook_mrr) - expected_hook_mrr)),
    }


def target_tie_audit(scores: np.ndarray) -> dict[str, int]:
    values = np.asarray(scores, dtype=np.float32)
    diagonal = np.diag(values)
    equal_counts = np.sum(values == diagonal[:, None], axis=1)
    kth = np.partition(values, -5, axis=1)[:, -5]
    top5_boundary_ties = np.sum(np.sum(values == kth[:, None], axis=1) > 1)
    return {
        "queries_with_target_score_ties": int(np.sum(equal_counts > 1)),
        "queries_with_top5_boundary_ties": int(top5_boundary_ties),
    }
