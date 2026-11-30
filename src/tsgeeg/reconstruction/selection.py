"""Select only after every predeclared development image panel is complete."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics

from .io import canonical_sha, read_json, sha, write_once
from .protocol import DEV_SEEDS, EPOCHS, HORIZON, ROUTES, protocol_sha, validate_config


def development_root(config, route_id, subject, config_id, seed):
    return Path(config["root"]) / "development" / route_id / f"sub-{int(subject):02d}" / config_id / f"seed-{seed}"


def selection_path(config, route_id, subject):
    return Path(config["root"]) / "selections" / route_id / f"sub-{int(subject):02d}.json"


def choose(rows, route_id, subject):
    """Pure selection, accepting exactly 3 configs x 2 seeds x 8 epochs.

    There is no partial-panel screening, seed cherry-picking or test input.
    ``rows`` are complete, verified evaluation receipts supplied by collect().
    """
    configs = ROUTES[route_id]["configs"]
    expected = {(c["id"], seed, epoch) for c in configs for seed in DEV_SEEDS for epoch in EPOCHS}
    found = {}
    for row in rows:
        key = (row["config_id"], row["seed"], row["epoch"])
        if key in found or key not in expected:
            raise ValueError(f"Duplicate or unexpected development candidate: {key}")
        if (row.get("complete") is not True or row["route_id"] != route_id
                or row["subject"] != int(subject) or row["phase"] != "development"
                or row["num_stimuli"] != 165 or row["num_repeats"] != 2
                or row["protocol_sha256"] != protocol_sha()):
            raise ValueError("Candidate is incomplete or belongs to a different development protocol")
        scores = row["identity"]
        for name in ("clip_165way_top1", "clip_165way_mrr"):
            if not math.isfinite(scores[name]) or not 0 <= scores[name] <= 1:
                raise ValueError(f"Invalid selection score: {name}")
        found[key] = row
    if set(found) != expected:
        raise ValueError(f"Selection requires every complete candidate; missing {sorted(expected - set(found))}")
    candidates = []
    for index, c in enumerate(configs):
        for epoch in EPOCHS:
            entries = [found[(c["id"], seed, epoch)] for seed in DEV_SEEDS]
            candidates.append({"config_id": c["id"], "config_index": index, "epoch": epoch,
                "top1": statistics.mean(r["identity"]["clip_165way_top1"] for r in entries),
                "mrr": statistics.mean(r["identity"]["clip_165way_mrr"] for r in entries)})
    winner = min(candidates, key=lambda c: (-round(c["top1"], 12), -round(c["mrr"], 12),
                                           c["epoch"], c["config_index"]))
    return {"complete": True, "schema": "tsg-reconstruction-development-selection",
            "route_id": route_id, "subject": int(subject), "phase": "development",
            "config_id": winner["config_id"], "selected_epoch": winner["epoch"],
            "scheduler_horizon": HORIZON, "score": {"top1": winner["top1"], "mrr": winner["mrr"]},
            "selection_order": ["Top1 descending", "MRR descending", "earlier epoch", "config order"],
            "round_digits": 12, "dev_seeds": list(DEV_SEEDS), "candidate_count": len(found),
            "protocol_sha256": protocol_sha(), "candidates": candidates}


def collect(config, route_id, subject):
    from .evaluate import verify_summary
    rows, receipts = [], []
    for candidate in ROUTES[route_id]["configs"]:
        for seed in DEV_SEEDS:
            base = development_root(config, route_id, subject, candidate["id"], seed)
            for epoch in EPOCHS:
                evaluation = base / "generation" / f"epoch-{epoch:03d}" / "evaluation" / "summary.json"
                model_dir = base / "training" / "candidates" / f"epoch-{epoch:03d}"
                row, model = verify_summary(evaluation.parent), read_json(model_dir / "model.json")
                if (row["config_id"], row["seed"], row["epoch"]) != (candidate["id"], seed, epoch):
                    raise ValueError("Evaluation receipt identity does not match its candidate directory")
                if (model["route_id"], model["subject"], model["phase"], model["seed"], model["epoch"], model["config_id"]) != (
                        route_id, int(subject), "development", seed, epoch, candidate["id"]):
                    raise ValueError("Checkpoint receipt identity does not match the evaluated candidate")
                digest = sha(model_dir / "model.safetensors")
                if model["model_sha256"] != digest or row["model_sha256"] != digest:
                    raise ValueError("Evaluation is not bound to its immutable candidate model")
                if row["checkpoint_metadata_sha256"] != sha(model_dir / "model.json"):
                    raise ValueError("Evaluation checkpoint metadata binding changed")
                rows.append(row)
                receipts.append({"config_id": candidate["id"], "seed": seed, "epoch": epoch,
                    "summary_path": str(evaluation), "summary_sha256": sha(evaluation),
                    "model_json_sha256": sha(model_dir / "model.json"), "model_sha256": digest})
    selection = choose(rows, route_id, subject)
    selection["receipts"] = receipts
    selection["receipts_sha256"] = canonical_sha(receipts)
    write_once(selection_path(config, route_id, subject), selection)
    return selection


def verify_locked(config, route_id, subject):
    """Recheck all score receipts and reproduce the selection before refit.

    Formal refit never loads development weights; its selected model receipts
    supply only the invariant data/prior/source contract to compare against.
    """
    from .evaluate import verify_summary
    selection = read_json(selection_path(config, route_id, subject))
    if selection.get("selection_source") == "released-development-selection":
        if not config.get("selected"):
            raise ValueError("Refit requires the same explicit released selection file")
        installed = install_released_selection(config, route_id, subject)
        if installed != selection:
            raise ValueError("Released selection changed after binding")
        return selection, []
    receipts = selection["receipts"]
    if canonical_sha(receipts) != selection["receipts_sha256"]:
        raise ValueError("Locked selection receipt list changed")
    rows, selected_bindings = [], []
    for receipt in receipts:
        base = development_root(config, route_id, subject, receipt["config_id"], receipt["seed"])
        summary = base / "generation" / f"epoch-{receipt['epoch']:03d}" / "evaluation" / "summary.json"
        if sha(summary) != receipt["summary_sha256"]:
            raise ValueError("A development score receipt changed after selection")
        rows.append(verify_summary(summary.parent))
        if (receipt["config_id"], receipt["epoch"]) == (selection["config_id"], selection["selected_epoch"]):
            model_path = base / "training" / "candidates" / f"epoch-{receipt['epoch']:03d}" / "model.json"
            if sha(model_path) != receipt["model_json_sha256"]:
                raise ValueError("Selected development model binding changed")
            model = read_json(model_path)
            if model["model_sha256"] != receipt["model_sha256"] or canonical_sha(model["binding"]) != model["binding_sha256"]:
                raise ValueError("Selected model weights/training binding differ from selection")
            selected_bindings.append(model["binding"])
    recomputed = choose(rows, route_id, subject)
    if any(selection.get(key) != value for key, value in recomputed.items()) or len(selected_bindings) != len(DEV_SEEDS):
        raise ValueError("Locked selection is not the result of all declared development candidates")
    return selection, selected_bindings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--route", choices=tuple(ROUTES), required=True)
    parser.add_argument("--subject", type=int, choices=range(1, 11), required=True)
    args = parser.parse_args(argv)
    from .assets import load_config
    collect(validate_config(load_config(args.config)), args.route, args.subject)


if __name__ == "__main__":
    main()


def install_released_selection(config, route_id, subject):
    """Reproduce the declared selector from released development aggregate scores.

    This is a fixed-hyperparameter refit, not a claim that this output directory
    reran the search. Freshly tuned runs continue to verify all local receipts.
    """
    source = Path(config["selected"])
    document = read_json(source)
    if document.get("schema") != "tsg-reconstruction-selected-1" or document.get("protocol_sha256") != protocol_sha():
        raise ValueError("Selected recipe belongs to another scientific protocol")
    key = f"sub-{subject:02d}/{route_id}"
    if key not in document["selections"]:
        raise ValueError(f"No released selection for {key}; run tune for this subject/route")
    item = document["selections"][key]
    candidates = item["candidates"]
    configs = ROUTES[route_id]["configs"]
    expected = {(c["id"], epoch) for c in configs for epoch in EPOCHS}
    found = [(c["config_id"], c["epoch"]) for c in candidates]
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError("Released selection needs every config/epoch aggregate")
    for row in candidates:
        if row["config_index"] != next(i for i, c in enumerate(configs) if c["id"] == row["config_id"]):
            raise ValueError("Selected candidate order changed")
        if any(not math.isfinite(row[k]) or not 0 <= row[k] <= 1 for k in ("top1", "mrr")):
            raise ValueError("Invalid released selection score")
    winner = min(candidates, key=lambda c: (-round(c["top1"], 12), -round(c["mrr"], 12), c["epoch"], c["config_index"]))
    if (item["config_id"], item["selected_epoch"]) != (winner["config_id"], winner["epoch"]):
        raise ValueError("Released configuration does not reproduce its selection rule")
    if item.get("candidate_count") != 48 or item.get("dev_seeds") != list(DEV_SEEDS):
        raise ValueError("Released selection budget differs")
    selected = {**item, "complete": True, "route_id": route_id, "subject": subject,
                "phase": "development", "protocol_sha256": protocol_sha(), "scheduler_horizon": HORIZON,
                "selection_source": "released-development-selection", "selection_file_sha256": sha(source),
                "selected_entry_sha256": canonical_sha(item)}
    write_once(selection_path(config, route_id, subject), selected)
    return selected
