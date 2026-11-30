from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np


def fit_vieeg_controlled(
    adapter: Any,
    train_eeg: Any,
    train_visual: Any,
    *,
    seed: int,
    epochs: int,
    visual_indices: Any,
    on_epoch_end: Callable[[Any, Any], bool],
):
    """Native ViEEG fit loop with one callback/stop decision at epoch end."""

    import torch
    from .methods.vieeg import ViEEGEpochResult, ViEEGFitResult

    if epochs < 1 or epochs > adapter.config.max_epochs:
        raise ValueError(f"epochs must lie in [1,{adapter.config.max_epochs}]")

    adapter._fit_seed = None
    adapter._initialise(seed)
    # The controlled loop owns the same seed identity as the native fit call.
    # Set it before callbacks so a callback can snapshot a portable inference
    # state at an intermediate epoch.
    adapter._fit_seed = int(seed)
    train_loader = adapter._loader(
        train_eeg,
        train_visual,
        visual_indices=visual_indices,
        batch_size=adapter.config.batch_size,
        shuffle=True,
        seed=seed,
        name="train",
        num_workers=adapter.config.num_workers,
    )
    optimizer = torch.optim.Adam(
        list(adapter.model.parameters()) + [adapter.logit_scale],
        lr=adapter.config.learning_rate,
        weight_decay=adapter.config.weight_decay,
        betas=adapter.config.adam_betas,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=adapter.config.max_epochs,
    )

    history = []
    steps = 0
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        adapter.model.train()
        train_losses: list[float] = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = adapter._paired_loss(batch)
            adapter._require_finite(loss, "ViEEG training loss")
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))
            steps += 1
        if not train_losses:
            raise ValueError("ViEEG training loader is empty")
        epoch_result = ViEEGEpochResult(
            epoch=epoch,
            train_loss=float(np.mean(train_losses, dtype=np.float64)),
            validation_loss=None,
            validation_losses={},
        )
        history.append(epoch_result)
        scheduler.step()
        if bool(on_epoch_end(adapter, epoch_result)):
            break

    elapsed = time.perf_counter() - started
    parameter_count = sum(parameter.numel() for parameter in adapter.model.parameters())
    parameter_count += adapter.logit_scale.numel()
    return ViEEGFitResult(
        epochs=len(history),
        steps=steps,
        train_seconds=float(elapsed),
        parameter_count=int(parameter_count),
        best_epoch=None,
        best_validation_loss=None,
        history=tuple(history),
    )
