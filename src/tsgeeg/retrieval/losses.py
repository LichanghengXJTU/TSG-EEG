"""The balanced symmetric NCE used in all three TSG-EEG training stages."""
from __future__ import annotations
import torch


def _targets(scores, targets=None):
    if scores.ndim != 2 or min(scores.shape) < 2 or not torch.is_floating_point(scores):
        raise ValueError("scores must be floating [queries>=2,gallery>=2]")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must be finite")
    if targets is None:
        if scores.shape[0] != scores.shape[1]:
            raise ValueError("rectangular NCE requires explicit targets")
        targets = torch.arange(len(scores), device=scores.device)
    targets = torch.as_tensor(targets, device=scores.device, dtype=torch.long)
    if targets.shape != (scores.shape[0],) or not bool(((targets >= 0) & (targets < scores.shape[1])).all()):
        raise ValueError("invalid query-to-gallery targets")
    counts = torch.bincount(targets, minlength=scores.shape[1])
    if not bool((counts > 0).all()):
        raise ValueError("every gallery image needs a positive EEG")
    return targets, counts


def balanced_symmetric_nce(scores: torch.Tensor, targets=None, *, return_parts=False):
    """Mean forward CE and balanced multi-positive reverse CE (including -log K)."""
    targets, counts = _targets(scores, targets)
    with torch.autocast(device_type=scores.device.type, enabled=False):
        scores = scores.to(torch.float64 if scores.dtype == torch.float64 else torch.float32)
        positives = scores[torch.arange(len(scores), device=scores.device), targets]
        forward = (torch.logsumexp(scores, dim=1) - positives).mean()
        # Fixed reductions avoid CUDA atomic scatter-add ordering differences
        # between uninterrupted and resumed optimization trajectories.
        positive_mask = targets[:, None] == torch.arange(scores.shape[1], device=scores.device)[None]
        sums = (positive_mask.to(scores.dtype) * positives[:, None]).sum(0)
        counts = counts.to(scores.dtype)
        reverse = (torch.logsumexp(scores, dim=0) - sums / counts - counts.log()).mean()
        total = 0.5 * (forward + reverse)
    return {"total": total, "forward": forward, "reverse": reverse} if return_parts else total


balanced_retrieval_loss = balanced_symmetric_nce
