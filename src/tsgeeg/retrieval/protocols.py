"""Frozen scientific grid and selection rules; storage is not selection."""
from __future__ import annotations

import itertools
import math
from typing import Any, Iterable, Mapping

from .io import digest

SUBJECTS = tuple(range(1, 11))
FORMAL_SEEDS = tuple(range(2025, 2030))
SEARCH_SEED = 2024
LR_LEVELS = (1e-4, 3e-4, 5e-4)
ETA_LEVELS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
HPARAM_KEYS = ("lr_a", "lr_b", "lr_c", "eta")
STAGE_EPOCHS = {"A": 25, "B": 10, "C": 15}
COARSE_HPARAMS = {"lr_a": 5e-4, "lr_b": 5e-4, "lr_c": 3e-4, "eta": 0.1}
SELECTORS = ("strict_within", "strict_loso", "nb_intra", "nb_inter", "eegit_intra", "eegit_leak")
WITHIN_SELECTORS = frozenset(("strict_within", "nb_intra", "eegit_intra"))
NONBLIND_SELECTORS = frozenset(("nb_intra", "nb_inter", "eegit_leak"))
DATA_CONTRACT = {
    "channels": 63, "time_samples": 250, "train_images": 16540,
    "train_repetitions_averaged": 4, "official_images": 200,
    "official_repetitions_averaged": 80, "development_train_images": 13240,
    "development_train_concepts": 1324, "development_validation_concepts": 165,
    "reserved_concepts": 165, "development_panels": 10,
    "development_gallery_size": 165, "official_gallery_size": 200,
    "development_pca_fit_images": 13240, "refit_pca_fit_images": 16540,
    "mvnn": "target train EEG calibration only; no target EEG in LOSO fitting",
    "epochs": STAGE_EPOCHS, "cell_grid": [5, 5],
    "clip_blocks": [6, 11, 16, 24, 32],
    "time_window_samples": [[50*q, 50*(q+1)] for q in range(5)],
    "training_gallery_size": 200, "eta_train": 0.1,
    "correction_supervision": "single balanced NCE on paired-gallery true subject OOF teachers",
    "checkpoint_retention": "all A1..25, B1..10 and C0..15",
}


# DATA_CONTRACT remains the immutable default 5x5 scientific reference.
def grid_spec(grid_size=5):
    from tsgeeg.models.grid import grid_for
    return dict(grid_for(grid_size).identity)


def model_config_for(grid_size=5):
    from dataclasses import asdict
    from tsgeeg.models.config import ModelConfig
    import json
    return json.loads(json.dumps(asdict(ModelConfig(grid_size=grid_size))))


def data_contract_for(grid_size=5):
    import copy
    from tsgeeg.models.grid import grid_for
    grid = grid_for(grid_size)
    contract = copy.deepcopy(DATA_CONTRACT)
    contract.update(cell_grid=[grid_size, grid_size], clip_blocks=list(grid.clip_layers),
                    time_window_samples=[list(x) for x in grid.window_slices])
    return contract


def validate_hparams(value: Mapping[str, Any]) -> dict[str, float]:
    if set(value) != set(HPARAM_KEYS):
        raise ValueError("Exactly lr_a, lr_b, lr_c and eta must be explicit")
    result = {k: float(value[k]) for k in HPARAM_KEYS}
    for name, number in result.items():
        levels = ETA_LEVELS if name == "eta" else LR_LEVELS
        if not math.isfinite(number) or number not in levels:
            raise ValueError(f"{name} is outside the frozen grid")
    return result


def config_id(hparams: Mapping[str, Any]) -> str:
    return "H-" + digest(validate_hparams(hparams))[:16]


def candidate_grid() -> list[dict[str, Any]]:
    result = []
    for values in itertools.product(LR_LEVELS, LR_LEVELS, LR_LEVELS, ETA_LEVELS):
        hparams = dict(zip(HPARAM_KEYS, values))
        result.append({"config_id": config_id(hparams), "hparams": hparams})
    return result


def within_projection(hparams: Mapping[str, Any]) -> dict[str, float]:
    h = validate_hparams(hparams)
    return {"lr_a": h["lr_a"], "lr_b": h["lr_b"]}


def regime_for(selector: str) -> str:
    if selector not in SELECTORS:
        raise ValueError(f"Unknown selector {selector}")
    return "within" if selector in WITHIN_SELECTORS else "calibrated_loso"


def checkpoint_domain(selector: str, *, strict_epoch: int | None = None) -> tuple[int, ...]:
    regime_for(selector)
    if selector in {"strict_within", "eegit_intra"}:
        return (10,)
    if selector == "strict_loso":
        if type(strict_epoch) is not int or not 1 <= strict_epoch <= 15:
            raise ValueError("Strict LOSO requires a development-locked C1..C15 endpoint")
        return (strict_epoch,)
    return tuple(range(1, 11 if selector == "nb_intra" else 16))


def _lr_key(h: Mapping[str, Any]) -> tuple[float, float, float, float]:
    v = validate_hparams(h)
    return tuple(v[k] for k in HPARAM_KEYS)


def checkpoint_key(selector: str, record: Mapping[str, Any],
                   hparams: Mapping[str, Any], configuration_id: str | None = None) -> tuple:
    """NB consumes native, already temperature-scaled symmetric CE logits."""
    regime_for(selector)
    epoch = int(record["epoch"])
    metrics = record.get("metrics", record)
    if selector in {"strict_within", "eegit_intra"}:
        return (-epoch,)
    suffix = (epoch, *_lr_key(hparams), configuration_id or config_id(hparams))
    if selector in {"nb_intra", "nb_inter"}:
        loss = metrics.get("nb_loss", metrics.get("loss"))
        if loss is None or not math.isfinite(float(loss)):
            raise ValueError("NB requires finite native symmetric CE")
        top1 = float(metrics["top1"])
        if not math.isfinite(top1):
            raise ValueError("Non-finite Top-1")
        return (float(loss), -top1, *suffix)
    top1 = float(metrics["top1"])
    if not math.isfinite(top1):
        raise ValueError("Non-finite Top-1")
    if selector == "eegit_leak":
        return (-top1, *suffix)
    mrr = float(metrics["mrr"])
    if not math.isfinite(mrr):
        raise ValueError("Non-finite MRR")
    return (-mrr, -top1, *suffix)


def select_strict_joint(candidates: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """W is at B10; L is at C1..15. Both exclude the outer target."""
    rows = [dict(c) for c in candidates]
    if not rows:
        raise ValueError("No complete strict joint candidates")
    seen = set()
    for row in rows:
        h = validate_hparams(row["hparams"])
        if row.get("config_id", config_id(h)) != config_id(h):
            raise ValueError("Configuration identity mismatch")
        row["config_id"] = config_id(h)
        epoch = row["epoch"]
        if type(epoch) is not int or not 1 <= epoch <= 15:
            raise ValueError("C0 is diagnostic only; valid selection domain is C1..15")
        identity = row["config_id"], epoch
        if identity in seen:
            raise ValueError("Duplicate configuration/checkpoint candidate")
        seen.add(identity)
        if row.get("selection_scope", "development") != "development":
            raise ValueError("Strict selection cannot use official observations")
        if any(not math.isfinite(float(row["metrics"][k])) for k in
               ("within_mrr", "loso_mrr", "loso_top1")):
            raise ValueError("Non-finite strict selection metric")
    eligible = [r for r in rows if r["metrics"]["within_mrr"] >= .700]
    fallback = not eligible
    if fallback:
        best_w = max(r["metrics"]["within_mrr"] for r in rows)
        eligible = [r for r in rows if r["metrics"]["within_mrr"] == best_w]
    best_l = max(r["metrics"]["loso_mrr"] for r in eligible)
    shortlist = [r for r in eligible if best_l-r["metrics"]["loso_mrr"] <= .002+1e-12]
    def key(r):
        m = r["metrics"]
        return (-m["within_mrr"], -m["loso_mrr"], -m["loso_top1"], r["epoch"],
                *_lr_key(r["hparams"]), r["config_id"])
    winner = dict(min(shortlist, key=key))
    winner["selection_scope"] = "development"
    winner["selection_decision"] = {"fallback": fallback, "within_mrr_floor": .700,
        "loso_mrr_window": .002, "eligible_best_loso_mrr": best_l,
        "candidate_count": len(rows), "candidate_sha256": digest(sorted(rows, key=lambda r: (r["config_id"], r["epoch"])))}
    return winner


select_joint_candidate = select_strict_joint
