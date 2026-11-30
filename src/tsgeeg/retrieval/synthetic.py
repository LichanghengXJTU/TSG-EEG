"""Deterministic synthetic checks, with 200 gallery entries and reduced model width.

These arrays contain no participant EEG or images and cannot estimate accuracy.
The shortened epochs and widths are only accepted with engineering_smoke=True.
"""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
from tsgeeg.models import ModelConfig
from .io import digest, atomic_json
from . import trainer

class SyntheticSchedule:
    def __init__(self, n, panel_size):
        self.n, self.panel_size = n, panel_size
        self.panel_count = (n + panel_size - 1) // panel_size

    def panel(self, epoch, panel):
        order = np.random.default_rng(101 + epoch).permutation(self.n)
        # Balanced genuine assignments leave enough distinct filler choices.
        base = np.array_split(order, self.panel_count)[panel]
        available = np.setdiff1d(order, base)
        extra = np.random.default_rng(500 + epoch * 11 + panel).choice(
            available, self.panel_size - len(base), replace=False)
        indices = np.concatenate((base, extra))
        filler = np.arange(len(indices)) >= len(base)
        shuffle = np.random.default_rng(999 + epoch * 13 + panel).permutation(len(indices))
        return SimpleNamespace(indices=indices[shuffle], filler=filler[shuffle])


class SyntheticBanks:
    def __init__(self, sources=(1, 2), *, n=6, panel_size=2, dataset="fixture", grid_size=5):
        self.sources = tuple(sources)
        self.fit_indices = np.arange(n, dtype=np.int64)
        self.image_ids = tuple(f"image-{i:04d}" for i in range(n))
        self.schedule = SyntheticSchedule(n, panel_size)
        self.visual = np.random.default_rng(51).normal(size=(n, grid_size, 8)).astype(np.float32)
        self.dataset = dataset
        self.grid_size = grid_size
        self._eeg = {s: np.random.default_rng(100 + s).normal(size=(n, 4, 250)).astype(np.float32)
                     for s in (1, 2, 3)}

    def eeg(self, subjects, indices, device):
        value = np.concatenate([self._eeg[s][indices] for s in subjects])
        return torch.tensor(value, device=device)

    def batch(self, subjects, indices, device):
        return {"eeg": self.eeg(subjects, indices, device),
                "visual": torch.tensor(self.visual[indices], device=device),
                "targets": torch.arange(len(indices), device=device).repeat(len(subjects))}

    def binding(self):
        return {"dataset": self.dataset, "source_subjects": list(self.sources),
                "data_scope": "development", "pca_sha256": "synthetic-pca",
                "fit_indices_sha256": digest(self.fit_indices.tolist()),
                "input_sha256": {"visual": "synthetic-visual",
                    **{f"eeg/{s}": f"subject-{s}" for s in self.sources}}}


def task(stage, sources=(1, 2), *, grid_size=5):
    config = ModelConfig(channels=4, token_dim=8, target_dim=8, attention_heads=2,
                         correction_dim=16, correction_heads=4, correction_ff=32, grid_size=grid_size)
    result = {"task_id": "tiny-" + stage.lower(), "stage": stage,
              "source_subjects": list(sources), "data_scope": "development", "seed": 71,
              "engineering_smoke": True, "model_config": asdict(config),
              "train_config": {"epochs_a": 2, "epochs_b": 2, "epochs_c": 2}}
    if stage == "B":
        result["baseline_task_id"] = "tiny-a"
    return result



def smoke(output, *, grid_size=5):
    root = Path(output)
    torch.set_num_threads(1)
    for sources, prefix in (((1, 2), "joint"), ((2,), "without-1"), ((1,), "without-2")):
        banks = SyntheticBanks(sources, n=201, panel_size=200, grid_size=grid_size)
        a, b = task("A", sources, grid_size=grid_size), task("B", sources, grid_size=grid_size)
        a["task_id"], b["task_id"] = prefix + "-a", prefix + "-b"
        b["baseline_task_id"] = a["task_id"]
        trainer.fit_baseline(a, banks, root)
        trainer.fit_baseline(b, banks, root)
    banks = SyntheticBanks((1, 2), n=201, panel_size=200, grid_size=grid_size)
    c = task("C", grid_size=grid_size)
    c.update(baseline_task_id="joint-b", teacher_pairs=[
        {"heldout_subject": held, "teacher_task_id": f"without-{held}-b"} for held in (1, 2)])
    trainer.fit_correction(c, banks, root)
    banks.validation_panels = (np.arange(200),)
    evaluation = {"task_id": "synthetic-evaluation", "checkpoint_task_id": c["task_id"],
        "stage": "C", "seed": 71, "evaluation_subject": 3, "selection_scope": "development",
        "source_subjects": [1, 2], "checkpoint_epochs": [2], "hparams": {"eta": .1},
        "selector_routes": [], "diagnostics": True}
    trainer.evaluate(evaluation, banks, root)
    record = json.loads((trainer.artifact_dir(root, "synthetic-evaluation") / "records.json").read_text())[0]
    result = {"state": "complete", "synthetic_only": True, "grid_size": grid_size,
              "gallery_size": 200, "stage_epochs": [2, 2, 2], "metrics": record["metrics"],
              "meaning": "execution check only; not an empirical reproduction"}
    atomic_json(root / "smoke.json", result)
    return result
