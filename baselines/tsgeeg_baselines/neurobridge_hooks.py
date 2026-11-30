from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .upstream_contract import (
    N_OFFICIAL,
    NEUROBRIDGE_COMMIT,
    NEUROBRIDGE_FILE_SHA256,
)
from .io import sha256_file


_MODULE_CACHE: dict[tuple[Path, str], Any] = {}


def validate_neurobridge_checkout(root: Path, *, require_read_only: bool = True) -> dict[str, Any]:
    root = root.expanduser().resolve()
    hashes: dict[str, str] = {}
    read_only: dict[str, bool] = {}
    for relative, expected in NEUROBRIDGE_FILE_SHA256.items():
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"NeuroBridge file changed: {relative}: {actual} != {expected}")
        hashes[relative] = actual
        writable_bits = path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        read_only[relative] = writable_bits == 0
    completed = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    commit = completed.stdout.strip()
    if commit != NEUROBRIDGE_COMMIT:
        raise RuntimeError(f"NeuroBridge checkout changed: {commit} != {NEUROBRIDGE_COMMIT}")
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ).stdout
    if status:
        raise RuntimeError(f"NeuroBridge checkout is dirty: {status[:500]!r}")
    if require_read_only and not all(read_only.values()):
        raise RuntimeError(f"NeuroBridge key files are not read-only: {read_only}")
    return {
        "commit": commit,
        "file_sha256": hashes,
        "key_files_read_only": read_only,
    }


def _load_module(root: Path, relative: str, name: str):
    root = root.expanduser().resolve()
    key = (root, relative)
    if key in _MODULE_CACHE:
        return _MODULE_CACHE[key]
    validate_neurobridge_checkout(root, require_read_only=False)
    path = root / relative
    module_name = f"neurobridge_upstream_4f59fbb_{name}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    _MODULE_CACHE[key] = module
    return module


@dataclass(frozen=True)
class NeuroBridgeMetrics:
    loss: float
    top1: float
    top5: float
    count_top1: int
    count_top5: int
    count: int
    direct_loss: float
    loss_abs_delta: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "loss": self.loss,
            "top1": self.top1,
            "top5": self.top5,
            "count_top1": self.count_top1,
            "count_top5": self.count_top5,
            "count": self.count,
            "direct_loss": self.direct_loss,
            "loss_abs_delta": self.loss_abs_delta,
        }


class NeuroBridgeEvaluator:
    """Call the pinned upstream loss and retrieval functions without copying them."""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        self.loss_module = _load_module(self.root, "module/loss.py", "loss")
        self.util_module = _load_module(self.root, "module/util.py", "util")
        self._identity = np.eye(N_OFFICIAL, dtype=np.float32)

    @staticmethod
    def _matrix(value: np.ndarray, name: str) -> np.ndarray:
        result = np.asarray(value, dtype=np.float32)
        if result.shape != (N_OFFICIAL, N_OFFICIAL):
            raise ValueError(f"{name} must be 200x200, got {result.shape}")
        if not np.isfinite(result).all():
            raise ValueError(f"{name} contains non-finite values")
        return np.ascontiguousarray(result)

    def loss(self, logits: np.ndarray) -> tuple[float, float, float]:
        import torch
        import torch.nn.functional as F

        values = self._matrix(logits, "selection logits")
        tensor = torch.from_numpy(values.copy())
        identity = torch.eye(N_OFFICIAL, dtype=torch.float32)
        criterion = self.loss_module.ContrastiveLoss(
            init_temperature=1.0,
            alpha=1.0,
            beta=1.0,
            eeg_l2norm=False,
            img_l2norm=False,
            text_l2norm=False,
            learnable=False,
            is_softplus=False,
        )
        with torch.no_grad():
            upstream = criterion(tensor, identity, identity)
            labels = torch.arange(N_OFFICIAL, dtype=torch.long)
            direct = 0.5 * (F.cross_entropy(tensor, labels) + F.cross_entropy(tensor.T, labels))
        upstream_value = float(upstream.item())
        direct_value = float(direct.item())
        delta = abs(upstream_value - direct_value)
        if delta != 0.0:
            raise RuntimeError(f"upstream ContrastiveLoss differs from direct symmetric CE: {delta}")
        return upstream_value, direct_value, delta

    def retrieve(self, scores: np.ndarray) -> dict[str, float | int]:
        values = self._matrix(scores, "retrieval scores")
        row_norms = np.linalg.norm(values, axis=1)
        if np.any(row_norms == 0):
            raise RuntimeError("score-to-identity adapter encountered a zero-norm query row")
        count5, count1, count = self.util_module.retrieve_all(values, self._identity, True)
        if int(count) != N_OFFICIAL:
            raise RuntimeError(f"NeuroBridge retrieve_all returned count={count}")
        return {
            "top1": float(count1 / count),
            "top5": float(count5 / count),
            "count_top1": int(count1),
            "count_top5": int(count5),
            "count": int(count),
        }

    def evaluate(self, logits: np.ndarray, *, ranking_scores: np.ndarray | None = None) -> NeuroBridgeMetrics:
        loss, direct, delta = self.loss(logits)
        retrieval = self.retrieve(logits if ranking_scores is None else ranking_scores)
        return NeuroBridgeMetrics(
            loss=loss,
            top1=float(retrieval["top1"]),
            top5=float(retrieval["top5"]),
            count_top1=int(retrieval["count_top1"]),
            count_top5=int(retrieval["count_top5"]),
            count=int(retrieval["count"]),
            direct_loss=direct,
            loss_abs_delta=delta,
        )


def tie_audit(scores: np.ndarray) -> dict[str, int]:
    values = np.asarray(scores, dtype=np.float32)
    if values.shape != (N_OFFICIAL, N_OFFICIAL) or not np.isfinite(values).all():
        raise ValueError(f"invalid score matrix for tie audit: {values.shape}")
    target = np.diag(values)
    equal_target = values == target[:, None]
    equal_target[np.arange(N_OFFICIAL), np.arange(N_OFFICIAL)] = False
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    return {
        "queries_with_target_score_ties": int(np.count_nonzero(np.any(equal_target, axis=1))),
        "queries_with_top5_boundary_ties": int(np.count_nonzero(sorted_values[:, 4] == sorted_values[:, 5])),
    }
