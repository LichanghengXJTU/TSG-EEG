from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StopObservation:
    value: float
    best: float
    wait_count: int
    should_stop: bool
    reason: str | None


class EEGiTTrainLossStopper:
    """Drive Lightning 2.4's own stopping criterion without a Trainer loop."""

    def __init__(self) -> None:
        import pytorch_lightning
        from pytorch_lightning.callbacks import EarlyStopping

        if pytorch_lightning.__version__ != "2.4.0":
            raise RuntimeError(
                f"EEGiT stopping requires pytorch-lightning 2.4.0, got {pytorch_lightning.__version__}"
            )
        self.callback = EarlyStopping(
            monitor="train_loss",
            min_delta=0.001,
            patience=40,
            verbose=False,
            mode="min",
        )

    def update(self, value: float) -> StopObservation:
        import torch

        current = torch.tensor(float(value), dtype=torch.float32)
        should_stop, reason = self.callback._evaluate_stopping_criteria(current)
        return StopObservation(
            value=float(value),
            best=float(self.callback.best_score.detach().cpu()),
            wait_count=int(self.callback.wait_count),
            should_stop=bool(should_stop),
            reason=reason,
        )
