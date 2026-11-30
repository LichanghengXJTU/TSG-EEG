"""Sequential, resumable local execution of the scientific retrieval DAG."""
from __future__ import annotations

import copy
import fcntl
import json
from pathlib import Path

import torch

from tsgeeg.models.grid import grid_for
from .campaign import (build_development_campaign, build_formal_campaign,
                       build_official_hpo_campaign, seal, select_development,
                       select_official_hpo, validate_campaign,
                       validate_selection_lock, verify_seal)
from .data import CanonicalBanks
from .io import atomic_json, code_hash, digest, file_hash
from .protocols import FORMAL_SEEDS, SELECTORS, SUBJECTS
from .trainer import artifact_dir, evaluate, fit_baseline, fit_correction

DEFAULT_EXECUTION = {"encoder_microbatch": 200, "encoder_checkpoint": False,
                     "correction_microbatch": 100}


def transfer_selection(selection, grid_size):
    """Transfer the exact five-grid choices; never rerun selection per grid."""
    validate_selection_lock(selection)
    if selection["grid_spec"]["grid_size"] != 5:
        raise ValueError("Cell ablations require the 5 x 5 selection lock")
    if grid_size == 5:
        return copy.deepcopy(selection)
    result = copy.deepcopy(selection)
    result["grid_spec"] = grid_for(grid_size).identity
    result["selection_transfer"] = {
        "source_grid": 5, "source_selection_sha256": selection["content_sha256"],
        "per_grid_hpo": False, "policy": "exact subject and selector choices from grid 5"}
    result = seal(result)
    validate_selection_lock(result)
    if result["selections"] != selection["selections"]:
        raise AssertionError("Selection transfer changed selected values")
    return result


def subset_formal(manifest, subjects=SUBJECTS, selectors=SELECTORS):
    """Keep requested result cells and their complete, unmodified dependency DAG."""
    validate_campaign(manifest)
    subjects, selectors = tuple(subjects), tuple(selectors)
    if not subjects or len(set(subjects)) != len(subjects) or not set(subjects) <= set(SUBJECTS):
        raise ValueError("subjects must be unique values in 1..10")
    if not selectors or len(set(selectors)) != len(selectors) or not set(selectors) <= set(SELECTORS):
        raise ValueError("Unknown or duplicate selectors")
    cells = [c for c in manifest["cells"] if c["target_subject"] in subjects and c["selector"] in selectors]
    lookup = {t["task_id"]: t for t in manifest["tasks"]}
    keep = set()
    def include(task_id):
        if task_id in keep:
            return
        keep.add(task_id)
        for dependency in lookup[task_id]["dependencies"]:
            include(dependency)
    for cell in cells:
        include(cell["evaluation_task_id"])
    if len(cells) == 300:
        return manifest
    result = {**manifest, "tasks": [t for t in manifest["tasks"] if t["task_id"] in keep],
              "cells": cells, "cell_count": len(cells), "task_count": len(keep),
              "subset": {"subjects": sorted(subjects), "selectors": list(selectors),
                         "seeds": sorted({c["seed"] for c in cells}),
                         "parent_manifest_sha256": manifest["content_sha256"],
                         "scientific_budget_unchanged": True}}
    from collections import Counter
    result["task_counts"] = dict(Counter(t["kind"] for t in result["tasks"]))
    result["base_fit_count"] = result["task_counts"].get("train_B", 0)
    result["gate_fit_count"] = result["task_counts"].get("train_C", 0)
    result = seal(result)
    validate_campaign(result)
    return result


def build_plan(config):
    """Build development/official HPO or a full-budget formal reproduction."""
    phase, size = config.get("phase", "formal"), int(config.get("grid_size", 5))
    grid_for(size)
    if phase != "formal" and size != 5:
        raise ValueError("Published cell ablations transfer grid-5 selections; no per-grid HPO")
    if phase == "development":
        return build_development_campaign(grid_size=5)
    path = Path(config["selection_lock"])
    if not path.is_file():
        raise FileNotFoundError(f"Selection lock is required: {path}")
    selection = json.loads(path.read_text())
    if phase == "official_hpo":
        return build_official_hpo_campaign(selection, grid_size=5)
    if phase != "formal":
        raise ValueError("phase must be development, official_hpo or formal")
    seeds = config.get("seeds", list(FORMAL_SEEDS))
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= set(FORMAL_SEEDS):
        raise ValueError("Formal seeds must be a nonempty unique subset of 2025..2029")
    selection = transfer_selection(selection, size)
    manifest = build_formal_campaign(selection, seeds=seeds, grid_size=size)
    return subset_formal(manifest, config.get("subjects", SUBJECTS), config.get("selectors", SELECTORS))


def bank_task(task):
    value = copy.deepcopy(task)
    if task["kind"] == "evaluate":
        if task["selection_scope"] == "development":
            value["development_subjects"] = [task["evaluation_subject"]]
        else:
            value["selector_routes"] = [{**r, "selection_scope": "official"} for r in task["selector_routes"]]
    return value


def _verify_outputs(out, task):
    """Reusing completed work still verifies the declared scientific artifacts."""
    receipt = json.loads((out / "receipt.json").read_text())
    if receipt.get("state") != "complete":
        return False
    if task["kind"] == "evaluate":
        records = out / "records.json"
        if file_hash(records) != receipt["records_sha256"]:
            raise ValueError("Evaluation records changed")
        for record in json.loads(records.read_text()):
            prefix = f'{record["stage"]}{record["epoch"]:02d}'
            for name, expected in record.get("artifact_sha256", {}).items():
                suffix = ".json" if name == "diagnostics" else ".npy"
                if file_hash(out / f"{prefix}_{name}{suffix}") != expected:
                    raise ValueError("Evaluation artifact changed")
    else:
        index = json.loads((out / "epoch_index.json").read_text())
        start = 0 if task["stage"] == "C" else 1
        required = {f"{task['stage']}{epoch:02d}.pt" for epoch in range(start, task["epochs"] + 1)}
        if set(index) != required:
            raise ValueError("Training checkpoint index does not cover the complete epoch budget")
        for name, expected in index.items():
            if file_hash(out / "epochs" / name) != expected:
                raise ValueError("Training checkpoint changed")
    return True


def execute(task, *, run_root, benchmark_root, visual_root, device="cuda", execution=None):
    verify_seal(task)
    if task["kind"] not in {"train_A", "train_B", "train_C", "evaluate"}:
        raise ValueError("Unsupported scientific task")
    execution = {**DEFAULT_EXECUTION, **(execution or {})}
    if set(execution) != set(DEFAULT_EXECUTION):
        raise ValueError("Unknown execution setting")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use CPU only for small smoke checks")
    out = artifact_dir(run_root, task["task_id"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "process.lock").open("a+") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        banks = CanonicalBanks(benchmark_root, visual_root, bank_task(task),
                               provenance_cache=Path(run_root) / "hash_cache")
        if task["kind"] == "evaluate" and task["selection_scope"] == "official":
            banks.open_official(task["evaluation_subject"])
        current = {"task": task, "inputs": banks.binding(), "execution": execution,
                   "code_sha256": code_hash(), "torch": torch.__version__, "device": device}
        identity_path = out / "executor_binding.json"
        if identity_path.exists():
            if digest(json.loads(identity_path.read_text())) != digest(current):
                raise ValueError("Existing task binds different code, inputs, device or execution settings")
            if (out / "receipt.json").is_file() and _verify_outputs(out, task):
                return json.loads((out / "receipt.json").read_text())
        else:
            atomic_json(identity_path, current)
        if task["kind"] in {"train_A", "train_B"}:
            return fit_baseline(task, banks, run_root, device=device, execution=execution)
        if task["kind"] == "train_C":
            return fit_correction(task, banks, run_root, device=device, execution=execution)
        return evaluate(task, banks, run_root, device=device, execution=execution)


def ordered_tasks(manifest):
    validate_campaign(manifest)
    lookup = {t["task_id"]: t for t in manifest["tasks"]}
    ordered, done = [], set()
    def visit(task_id):
        if task_id in done:
            return
        for dependency in lookup[task_id]["dependencies"]:
            visit(dependency)
        ordered.append(lookup[task_id])
        done.add(task_id)
    for task in manifest["tasks"]:
        visit(task["task_id"])
    return ordered


def observations(manifest, run_root):
    rows = []
    for task in manifest["tasks"]:
        if task["kind"] == "evaluate":
            out = artifact_dir(run_root, task["task_id"])
            if not _verify_outputs(out, task):
                raise ValueError("Selection requires all declared evaluation checkpoints")
            rows.extend(json.loads((out / "records.json").read_text()))
    return rows


def finish(manifest, run_root, *, strict_lock=None):
    from .reporting import select_formal_receipts, summarize_formal
    root = Path(run_root)
    rows = observations(manifest, root)
    if manifest["phase"] == "development":
        result = select_development(manifest, rows)
        atomic_json(root / "selection_lock.json", result)
    elif manifest["phase"] == "official_hpo":
        if strict_lock is None:
            raise ValueError("Official HPO finishing requires its strict selection lock")
        result = select_official_hpo(manifest, rows, strict_lock)
        atomic_json(root / "selection_lock.json", result)
    elif manifest.get("subset"):
        result = {"kind": "tsgeeg_partial_reproduction", "manifest_sha256": manifest["content_sha256"],
                  "scope": manifest["subset"], "cell_count": manifest["cell_count"],
                  "cells": select_formal_receipts(manifest, rows, allow_partial=True),
                  "aggregation": "individual result cells; not a complete ten-subject five-seed estimate"}
        atomic_json(root / "results.json", result)
    else:
        result = summarize_formal(manifest, rows)
        atomic_json(root / "results.json", result)
    return result


def run(manifest, config, *, max_tasks=None, task_executor=None, mode="all"):
    """Execute complete tasks in dependency order; a stop never shortens epochs."""
    if mode not in {"all", "train", "evaluate"}:
        raise ValueError("mode must be all, train or evaluate")
    if max_tasks is not None and max_tasks < 1:
        raise ValueError("max_tasks must be positive")
    root = Path(config["run_root"])
    for key in ("benchmark_root", "visual_root"):
        if not Path(config[key]).is_dir():
            raise FileNotFoundError(f"Required {key} is missing: {config[key]}")
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Run directory already binds another manifest; use a new run_root")
    atomic_json(manifest_path, manifest)
    execute_task = task_executor or execute
    completed = 0
    tasks = ordered_tasks(manifest)
    with (root / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for task in tasks:
            if mode == "train" and task["kind"] == "evaluate":
                continue
            if mode == "evaluate" and task["kind"] != "evaluate":
                out = artifact_dir(root, task["task_id"])
                if not (out / "receipt.json").is_file() or not _verify_outputs(out, task):
                    raise FileNotFoundError(f"Evaluation requires trained dependency {task['task_id']}; run retrieval train first")
            was_complete = (artifact_dir(root, task["task_id"]) / "receipt.json").is_file()
            result = execute_task(task, run_root=root, benchmark_root=config["benchmark_root"],
                                  visual_root=config["visual_root"], device=config.get("device", "cuda"),
                                  execution=config.get("execution"))
            if result.get("state") != "complete":
                raise RuntimeError("A dependency did not finish; downstream tasks were not run")
            if not was_complete:
                completed += 1
            if max_tasks is not None and completed >= max_tasks:
                state = {"state": "stopped_at_task_boundary", "newly_completed": completed,
                         "manifest_sha256": manifest["content_sha256"]}
                atomic_json(root / "run_status.json", state)
                return state
        if mode == "train":
            state = {"state": "training_complete", "manifest_sha256": manifest["content_sha256"],
                     "next_action": "retrieval evaluate with the same configuration"}
            atomic_json(root / "run_status.json", state)
            return state
        strict = None
        if manifest["phase"] == "official_hpo":
            strict = json.loads(Path(config["selection_lock"]).read_text())
        result = finish(manifest, root, strict_lock=strict)
        atomic_json(root / "run_status.json", {"state": "complete", "manifest_sha256": manifest["content_sha256"]})
        return {"state": "complete", "results_kind": result.get("kind"), "run_root": str(root)}
