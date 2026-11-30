"""Audited 300-route reporting and subject-by-seed paired inference."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from .campaign import verify_seal
from .protocols import (FORMAL_SEEDS, NONBLIND_SELECTORS, SELECTORS, SUBJECTS,
                        checkpoint_key)

METRICS = ("top1", "top5", "top10", "mrr")
PROTOCOL_MAP = {"within": "strict_within", "calibrated_loso": "strict_loso",
    "NB_intra": "nb_intra", "NB_inter": "nb_inter",
    "EEGiT_intra": "eegit_intra", "EEGiT_leak": "eegit_leak"}


def crossed_bootstrap(matrix: Any, *, repetitions: int = 10000, seed: int = 2024):
    value = np.asarray(matrix, dtype=np.float64)
    if value.shape != (10, 5) or not np.isfinite(value).all() or repetitions < 2:
        raise ValueError("Bootstrap requires a complete finite ten-subject/five-seed grid")
    generator = np.random.default_rng(seed)
    subjects = generator.integers(0, 10, (repetitions, 10))
    seeds = generator.integers(0, 5, (repetitions, 5))
    samples = value[subjects[:, :, None], seeds[:, None, :]].mean(axis=(1, 2))
    return {"mean": float(value.mean(axis=1).mean()),
        "ci95_low": float(np.percentile(samples, 2.5)),
        "ci95_high": float(np.percentile(samples, 97.5)),
        "subject_sd": float(value.mean(axis=1).std(ddof=1)),
        "pooled_within_subject_seed_sd": float(np.sqrt(value.var(axis=1, ddof=1).mean()))}


def paired_bootstrap(left: Any, right: Any, **kwargs):
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if a.shape != (10, 5) or b.shape != (10, 5):
        raise ValueError("Paired comparisons require aligned 10x5 matrices")
    return crossed_bootstrap(a-b, **kwargs)


def _metrics(record):
    values = record.get("metrics", record)
    result = {k: float(values[k]) for k in METRICS}
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in result.values()):
        raise ValueError("Retrieval metrics must be finite fractions")
    return result


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _formal_manifest(manifest, *, allow_partial=False):
    verify_seal(manifest)
    if allow_partial and manifest.get("phase") == "formal" and manifest.get("subset"):
        from .campaign import validate_campaign
        validate_campaign(manifest)
        scope = manifest["subset"]
        cells = manifest["cells"]
        identities = {(c["selector"], c["target_subject"], c["seed"]) for c in cells}
        expected = {(s, t, seed) for s in scope["selectors"] for t in scope["subjects"] for seed in scope["seeds"]}
        if not identities or identities != expected or len(cells) != len(expected) or len({c["cell_id"] for c in cells}) != len(cells):
            raise ValueError("Partial reproduction does not cover its declared cells")
        return {c["cell_id"]: c for c in cells}
    if manifest.get("phase") not in {"coarse", "formal"} or manifest.get("cell_count") != 300:
        raise ValueError("A complete 300-cell formal manifest is required")
    cells = manifest["cells"]
    identities = {(c["selector"], c["target_subject"], c["seed"]) for c in cells}
    expected = {(s, t, seed) for s in SELECTORS for t in SUBJECTS for seed in FORMAL_SEEDS}
    if len(cells) != 300 or identities != expected:
        raise ValueError("Formal subject/seed/selector coverage is not exactly 300")
    if len({c["cell_id"] for c in cells}) != 300:
        raise ValueError("Duplicate cell identifiers")
    if any(t.get("save_scores") is not True for t in manifest["tasks"] if t["kind"] == "evaluate"):
        raise ValueError("Formal reporting requires retained evaluation score arrays")
    return {c["cell_id"]: c for c in cells}


def select_formal_receipts(manifest, observations: Iterable[Mapping[str, Any]], *, allow_partial=False):
    """Select routes from evaluation records; each record binds one saved epoch.

    Records identify their evaluate task via evaluation_task_id (or task_id),
    and carry epoch, seed, evaluation_subject, stage, metrics, checkpoint_sha256.
    The native NB loss is metrics.nb_loss (metrics.loss is an accepted alias).
    """
    cells = _formal_manifest(manifest, allow_partial=allow_partial)
    tasks = {t["task_id"]: t for t in manifest["tasks"]}
    histories: dict[str, dict[int, dict]] = {}
    for raw in observations:
        record = dict(raw)
        identity = record.get("evaluation_task_id", record.get("task_id"))
        if identity not in tasks or tasks[identity]["kind"] != "evaluate":
            raise ValueError("Unknown evaluation task")
        task = tasks[identity]
        if (record.get("seed") != task["seed"] or
            record.get("evaluation_subject") != task["evaluation_subject"] or
            record.get("stage") != task["stage"]):
            raise ValueError("Evaluation identity mismatch")
        epoch = record.get("epoch")
        if type(epoch) is not int or epoch not in task["checkpoint_epochs"]:
            raise ValueError("Epoch is outside the declared evaluation domain")
        if not _sha(record.get("checkpoint_sha256")):
            raise ValueError("Evaluation must bind the restored checkpoint SHA256")
        if not _sha(record.get("scores_sha256")):
            raise ValueError("Formal evaluation must bind saved scores SHA256")
        _metrics(record)
        previous = histories.setdefault(identity, {}).setdefault(epoch, record)
        if previous != record:
            raise ValueError("Conflicting evaluation checkpoint records")
    receipts = []
    for cell in cells.values():
        history = histories.get(cell["evaluation_task_id"], {})
        domain = set(cell["checkpoint_epochs"])
        if not domain.issubset(history):
            raise ValueError(f"Incomplete checkpoint selection domain: {cell['cell_id']}")
        record = min((history[e] for e in sorted(domain)),
                     key=lambda r: checkpoint_key(cell["selector"], r, cell["hparams"], cell["config_id"]))
        receipts.append({**cell, "selected_epoch": record["epoch"],
            "subject": cell["target_subject"], "metrics": _metrics(record),
            "checkpoint_sha256": record["checkpoint_sha256"],
            "scores_sha256": record["scores_sha256"],
            "selection_history_epochs": sorted(domain)})
    return receipts


def audit_receipts(manifest, records: Iterable[Mapping[str, Any]]):
    expected = _formal_manifest(manifest)
    receipts = [dict(r) for r in records]
    if len(receipts) != 300 or len({r["cell_id"] for r in receipts}) != 300:
        raise ValueError("Exactly 300 unique selected receipts are required")
    for receipt in receipts:
        if receipt["cell_id"] not in expected:
            raise ValueError("Unknown receipt cell")
        cell = expected[receipt["cell_id"]]
        for key in ("task_id", "evaluation_task_id", "selector", "target_subject", "seed",
                    "stage", "config_id", "hparams", "selection_lock_sha256"):
            if receipt.get(key) != cell.get(key):
                raise ValueError(f"Selected receipt {key} mismatch")
        if receipt.get("selected_epoch") not in cell["checkpoint_epochs"]:
            raise ValueError("Selected checkpoint is outside the declared selector domain")
        if set(receipt.get("selection_history_epochs", ())) != set(cell["checkpoint_epochs"]):
            raise ValueError("Selected receipt lacks complete legal selection history")
        if not _sha(receipt.get("checkpoint_sha256")):
            raise ValueError("Selected checkpoint SHA256 missing")
        if not _sha(receipt.get("scores_sha256")):
            raise ValueError("Selected evaluation scores SHA256 missing")
        receipt["metrics"] = _metrics(receipt)
        receipt["subject"] = cell["target_subject"]
    return receipts


def _matrix(rows, metric):
    lookup = {}
    for row in rows:
        key = (int(row.get("subject", row.get("target_subject"))), int(row["seed"]))
        if key in lookup:
            raise ValueError("Duplicate subject/seed paired cell")
        lookup[key] = float(row["metrics"][metric])
    if set(lookup) != {(s, seed) for s in SUBJECTS for seed in FORMAL_SEEDS}:
        raise ValueError("Incomplete paired baseline or result grid")
    result = np.array([[lookup[s, seed] for seed in FORMAL_SEEDS] for s in SUBJECTS])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite paired metric")
    return result


def load_baseline_csv(path: str | Path, *, row_id="tsg_eeg_g63"):
    """Read original per-seed cells; never manufacture missing NB MRR/Top-10."""
    result = []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("row_id") != row_id:
                continue
            selector = row.get("selector") or PROTOCOL_MAP.get(row.get("protocol"))
            if selector not in SELECTORS:
                raise ValueError("Unknown selector")
            result.append({"selector": selector, "subject": int(row["subject"]),
                "seed": int(row["seed"]), "metrics": {k: float(row[k]) for k in METRICS if row.get(k)}})
    if not result:
        raise ValueError("No original baseline cells matched")
    return result


def summarize_selected_formal(manifest, records, *, baseline_cells=None, repetitions=10000):
    """baseline_cells maps a baseline name to original subject/seed records."""
    cells = audit_receipts(manifest, records)
    results, per_subject, comparisons = [], [], []
    baselines = {} if baseline_cells is None else dict(baseline_cells)
    for selector in SELECTORS:
        group = [r for r in cells if r["selector"] == selector]
        for metric in METRICS:
            matrix = _matrix(group, metric)
            results.append({"selector": selector, "metric": metric,
                            **crossed_bootstrap(matrix, repetitions=repetitions)})
            per_subject.extend({"selector": selector, "metric": metric, "subject": s,
                                "five_seed_mean": float(matrix[i].mean())}
                               for i, s in enumerate(SUBJECTS))
            for name, baseline in baselines.items():
                selected = [r for r in baseline if r["selector"] == selector]
                if not selected or any(metric not in r["metrics"] for r in selected):
                    continue
                comparisons.append({"selector": selector, "metric": metric,
                    "new_minus_baseline": name,
                    "primary_comparison": selector == "strict_loso" and metric == "top1" and name == "tsg_eeg_g63",
                    **paired_bootstrap(matrix, _matrix(selected, metric), repetitions=repetitions)})
    return {"schema_version": 1, "kind": "tsg_eeg_" + manifest["phase"] + "_report", "phase": manifest["phase"], "cell_count": 300,
        "manifest_sha256": manifest["content_sha256"],
        "formal_manifest_sha256": manifest["content_sha256"], "cells": cells,
        "aggregation": "mean five seeds within subject, then macro mean ten subjects",
        "metric_unit": "fraction", "main_results": results, "per_subject": per_subject,
        "paired_comparisons": comparisons,
        "bootstrap": {"kind": "crossed paired subject x seed percentile", "repetitions": repetitions, "seed": 2024},
        "nonblind_selectors": sorted(NONBLIND_SELECTORS),
        "loso_warning": DATA_WARNING,
        "baseline_warning": "Comparator results retain their declared selection and search budgets"}


DATA_WARNING = "Calibrated LOSO: target train EEG may estimate MVNN; never enters model fitting"


def summarize_formal(manifest, observations, **kwargs):
    return summarize_selected_formal(manifest, select_formal_receipts(manifest, observations), **kwargs)
