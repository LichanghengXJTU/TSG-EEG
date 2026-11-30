"""Content-bound, deduplicated full-budget OOF training DAGs.

A and B are keyed only by effective learning rates. C is shared across eta,
which changes inference only. Evaluation routes never change training inputs.
"""
from __future__ import annotations

import copy
import itertools
from collections import Counter
from typing import Any, Iterable, Mapping

from .io import digest
from .protocols import (COARSE_HPARAMS, DATA_CONTRACT, FORMAL_SEEDS, SEARCH_SEED,
    SELECTORS, SUBJECTS, STAGE_EPOCHS, candidate_grid, checkpoint_domain,
    checkpoint_key, config_id, regime_for, select_strict_joint, validate_hparams,
    data_contract_for, grid_spec, model_config_for)


def seal(value: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(value))
    result.pop("content_sha256", None)
    result["content_sha256"] = digest(result)
    return result


def verify_seal(value: Mapping[str, Any]) -> None:
    raw = dict(value)
    expected = raw.pop("content_sha256", None)
    if expected != digest(raw):
        raise ValueError("Content seal mismatch")


def _subjects(source: Iterable[int]) -> tuple[int, ...]:
    result = tuple(sorted(source))
    if not result or len(set(result)) != len(result) or not set(result).issubset(SUBJECTS):
        raise ValueError("Invalid source cohort")
    return result


class _Graph:
    def __init__(self, phase: str, grid_size=5):
        self.phase = phase
        self.grid_size = grid_size
        self.grid_spec = grid_spec(grid_size)
        self.model_config = model_config_for(grid_size)
        self.tasks: dict[str, dict[str, Any]] = {}

    def add(self, kind, source, scope, seed, hparams, dependencies=(), **extra):
        if scope not in {"development", "refit"}:
            raise ValueError("Invalid training data scope")
        identity = {"campaign_phase": self.phase, "grid_spec": self.grid_spec, "model_config": self.model_config, "kind": kind, "source_subjects": list(_subjects(source)),
                    "data_scope": scope, "seed": int(seed), "hparams": dict(hparams),
                    "dependencies": list(dependencies), **extra}
        task_id = kind + "-" + digest(identity)[:24]
        node = {"task_id": task_id, **identity}
        previous = self.tasks.setdefault(task_id, node)
        if previous != node:
            raise ValueError("Task identity collision")
        return task_id

    def baseline(self, source, scope, seed, h):
        h = validate_hparams(h)
        a = self.add("train_A", source, scope, seed, {"lr_a": h["lr_a"]},
                     epochs=STAGE_EPOCHS["A"], stage="A")
        return self.add("train_B", source, scope, seed,
                        {k: h[k] for k in ("lr_a", "lr_b")}, [a],
                        epochs=STAGE_EPOCHS["B"], stage="B", baseline_task_id=a)

    def gate(self, source, scope, seed, h):
        source = _subjects(source)
        if len(source) < 2:
            raise ValueError("Within models have no C gate")
        baseline = self.baseline(source, scope, seed, h)
        pairs = []
        for held in source:
            teacher = self.baseline(tuple(s for s in source if s != held), scope, seed, h)
            pairs.append({"heldout_subject": held, "teacher_task_id": teacher})
        return self.add("train_C", source, scope, seed,
            {k: h[k] for k in ("lr_a", "lr_b", "lr_c")},
            [baseline, *(pair["teacher_task_id"] for pair in pairs)],
            epochs=STAGE_EPOCHS["C"], stage="C", baseline_task_id=baseline,
            teacher_pairs=pairs, train_config={"eta_train": 0.1})

    def evaluate(self, checkpoint, target, h, epochs, scope, routes):
        parent = self.tasks[checkpoint]
        stage = parent["stage"]
        effective = ({k: h[k] for k in ("lr_a", "lr_b")} if stage == "B"
                     else validate_hparams(h))
        # Routes and checkpoint domains are merged without duplicating a fit or
        # a score operation for the same cohort/subject/eta.
        identity = {"campaign_phase": self.phase, "grid_spec": self.grid_spec, "model_config": self.model_config, "kind": "evaluate", "source_subjects": parent["source_subjects"],
            "data_scope": parent["data_scope"], "seed": parent["seed"],
            "hparams": effective, "dependencies": [checkpoint],
            "checkpoint_task_id": checkpoint, "stage": stage,
            "evaluation_subject": int(target), "selection_scope": scope,
            "save_scores": self.phase in {"coarse", "formal"},
            "regime": "within" if len(parent["source_subjects"]) == 1 else "calibrated_loso"}
        task_id = "evaluate-" + digest(identity)[:24]
        node = self.tasks.setdefault(task_id, {"task_id": task_id, **identity,
                    "checkpoint_epochs": [], "selector_routes": []})
        node["checkpoint_epochs"] = sorted(set(node["checkpoint_epochs"]) | set(epochs))
        existing = {digest(r): r for r in node["selector_routes"]}
        for route in routes:
            existing[digest(route)] = dict(route)
        node["selector_routes"] = [existing[k] for k in sorted(existing)]
        return task_id

    def finish(self, **extra):
        tasks = [seal(t) for t in self.tasks.values()]
        result = seal({"schema_version": 1, "kind": "tsg_eeg_campaign", "phase": self.phase,
            "data_contract": data_contract_for(self.grid_size), "grid_spec": self.grid_spec, "model_config": self.model_config, "tasks": tasks, "task_count": len(tasks),
            "task_counts": dict(sorted(Counter(t["kind"] for t in tasks).items())),
            "base_fit_count": sum(t["kind"] == "train_B" for t in tasks),
            "gate_fit_count": sum(t["kind"] == "train_C" for t in tasks), **extra})
        validate_campaign(result)
        return result


def _route(selector, outer, evaluation, h, epochs, *, configuration_scope, purpose):
    return {"selector": selector, "target_subject": outer, "evaluation_subject": evaluation,
        "config_id": config_id(h), "hparams": dict(h), "checkpoint_epochs": list(epochs),
        "configuration_selection_scope": configuration_scope, "purpose": purpose}


def build_coarse_campaign(*, seeds=FORMAL_SEEDS, grid_size=5) -> dict[str, Any]:
    """Fixed recipe, official 200-way diagnostics under all six readout rules.

    Official coarse observations never contribute to the later strict HPO lock.
    The LR/eta recipe is fixed; NB/EEGiT checkpoint selection follows their own
    declared nonblind domains while strict coarse endpoints remain B10/C15.
    """
    graph = _Graph("coarse", grid_size)
    h = dict(COARSE_HPARAMS)
    cells = []
    for seed in seeds:
        for target in SUBJECTS:
            for selector in SELECTORS:
                regime = regime_for(selector)
                sources = (target,) if regime == "within" else tuple(s for s in SUBJECTS if s != target)
                checkpoint = (graph.baseline(sources, "refit", seed, h) if regime == "within"
                              else graph.gate(sources, "refit", seed, h))
                epochs = checkpoint_domain(selector, strict_epoch=15)
                route = _route(selector, target, target, h, epochs,
                               configuration_scope="fixed", purpose="coarse")
                evaluation = graph.evaluate(checkpoint, target, h, epochs, "official", [route])
                selected = 10 if selector in {"strict_within", "eegit_intra"} else (
                    15 if selector == "strict_loso" else None)
                cells.append({"cell_id": f"{selector}/sub-{target:02d}/seed-{seed}",
                    **route, "seed": seed, "regime": regime, "task_id": checkpoint,
                    "stage": "B" if regime == "within" else "C",
                    "evaluation_task_id": evaluation, "selected_epoch": selected})
    return graph.finish(cells=cells, cell_count=len(cells), fixed_hparams=h,
        selection_policy="fixed LR/eta; strict B10/C15; NB min native NCE; EEGiT LOSO max official Top-1")


def _grid(configurations=None):
    rows = candidate_grid() if configurations is None else list(configurations)
    values = [validate_hparams(r.get("hparams", r)) for r in rows]
    if not values or len({config_id(h) for h in values}) != len(values):
        raise ValueError("Empty or duplicate configuration grid")
    return values


def build_development_campaign(*, configurations=None, grid_size=5) -> dict[str, Any]:
    graph = _Graph("development", grid_size)
    grid = _grid(configurations)
    for h in grid:
        for subject in SUBJECTS:
            b = graph.baseline((subject,), "development", SEARCH_SEED, h)
            routes = [_route("strict_within", outer, subject, h, [10],
                             configuration_scope="development", purpose="joint_selection")
                      for outer in SUBJECTS if outer != subject]
            graph.evaluate(b, subject, h, [10], "development", routes)
        for excluded in itertools.combinations(SUBJECTS, 2):
            source = tuple(s for s in SUBJECTS if s not in excluded)
            c = graph.gate(source, "development", SEARCH_SEED, h)
            for outer, validation in (excluded, excluded[::-1]):
                routes = [_route("strict_loso", outer, validation, h, range(1, 16),
                                 configuration_scope="development", purpose="joint_selection")]
                graph.evaluate(c, validation, h, range(1, 16), "development", routes)
    return graph.finish(search_seed=SEARCH_SEED,
        configurations=[{"config_id": config_id(h), "hparams": h} for h in grid],
        selection_policy="complete every candidate; no successive halving")


def make_selection_lock(strict_winners: Iterable[Mapping[str, Any]],
                        eegit_winners: Iterable[Mapping[str, Any]] = (), *, grid_size=5) -> dict[str, Any]:
    strict_rows, official_rows = list(strict_winners), list(eegit_winners)
    strict = {int(x["target_subject"]): dict(x) for x in strict_rows}
    official = {int(x["target_subject"]): dict(x) for x in official_rows}
    if len(strict) != len(strict_rows) or len(official) != len(official_rows):
        raise ValueError("Duplicate target selection")
    if set(strict) != set(SUBJECTS) or (official and set(official) != set(SUBJECTS)):
        raise ValueError("Selections require all ten targets")
    rows = []
    for target in SUBJECTS:
        winner = strict[target]
        if winner.get("selection_scope", "development") != "development":
            raise ValueError("Strict winner must come from development")
        h = validate_hparams(winner["hparams"])
        epoch = winner["epoch"]
        checkpoint_domain("strict_loso", strict_epoch=epoch)
        for selector in SELECTORS:
            if selector == "eegit_leak":
                if not official:
                    continue
                source = official[target]
                if source.get("selection_scope", "official") != "official":
                    raise ValueError("EEGiT LOSO HPO uses its explicit official scope")
                checkpoint_domain("strict_loso", strict_epoch=source["epoch"])
                chosen = validate_hparams(source["hparams"])
                scope = "official"
                selected_epoch = None
            else:
                chosen, scope = h, "development"
                selected_epoch = epoch if selector == "strict_loso" else (
                    10 if selector in {"strict_within", "eegit_intra"} else None)
            rows.append({"selector": selector, "target_subject": target,
                "hparams": chosen, "config_id": config_id(chosen),
                "configuration_selection_scope": scope, "seed": SEARCH_SEED,
                "selected_epoch": selected_epoch,
                "configuration_source": "eegit_loso_hpo" if selector == "eegit_leak" else "strict_joint"})
    result = seal({"kind": "tsg_eeg_selection_lock", "schema_version": 1,
                   "search_seed": SEARCH_SEED, "grid_spec": grid_spec(grid_size), "strict_winners": list(strict.values()),
                   "eegit_winners": list(official.values()), "selections": rows})
    validate_selection_lock(result, complete=bool(official))
    return result


def validate_selection_lock(lock, *, complete=True):
    verify_seal(lock)
    if lock.get("grid_spec") != grid_spec(lock.get("grid_spec", {}).get("grid_size", 5)):
        raise ValueError("Selection grid identity mismatch")
    if lock.get("kind") != "tsg_eeg_selection_lock" or lock.get("search_seed") != SEARCH_SEED:
        raise ValueError("Invalid selection lock")
    rows = lock["selections"]
    by_key = {(r["selector"], r["target_subject"]): r for r in rows}
    required = set(SELECTORS if complete else SELECTORS[:-1])
    expected = {(s, t) for s in required for t in SUBJECTS}
    if len(by_key) != len(rows) or not expected.issubset(by_key):
        raise ValueError("Incomplete or duplicate selection routes")
    if set(by_key) - {(s, t) for s in SELECTORS for t in SUBJECTS}:
        raise ValueError("Unknown selection route")
    for target in SUBJECTS:
        strict = by_key["strict_loso", target]
        checkpoint_domain("strict_loso", strict_epoch=strict["selected_epoch"])
        for selector in SELECTORS:
            if (selector, target) not in by_key:
                continue
            row = by_key[selector, target]
            h = validate_hparams(row["hparams"])
            if row["config_id"] != config_id(h) or row["seed"] != SEARCH_SEED:
                raise ValueError("Selection identity mismatch")
            scope = "official" if selector == "eegit_leak" else "development"
            if row["configuration_selection_scope"] != scope:
                raise ValueError("Illegal configuration selection scope")
            if selector != "eegit_leak" and h != strict["hparams"]:
                raise ValueError("NB and EEGiT within must inherit the complete strict configuration")
            if selector in {"strict_within", "eegit_intra"} and row["selected_epoch"] != 10:
                raise ValueError("Within strict/EEGiT endpoint is B10")


def build_official_hpo_campaign(strict_lock, *, configurations=None, grid_size=5):
    validate_selection_lock(strict_lock, complete=False)
    if strict_lock["grid_spec"] != grid_spec(grid_size):
        raise ValueError("Selection grid mismatch")
    graph = _Graph("official_hpo", grid_size)
    grid = _grid(configurations)
    for h in grid:
        for target in SUBJECTS:
            source = tuple(s for s in SUBJECTS if s != target)
            c = graph.gate(source, "refit", SEARCH_SEED, h)
            routes = [_route("eegit_leak", target, target, h, range(1, 16),
                             configuration_scope="official", purpose="eegit_configuration_selection")]
            graph.evaluate(c, target, h, range(1, 16), "official", routes)
    return graph.finish(search_seed=SEARCH_SEED, strict_lock_sha256=strict_lock["content_sha256"],
        configurations=[{"config_id": config_id(h), "hparams": h} for h in grid],
        selection_policy="official Top-1 configuration search; explicitly nonblind")


def build_formal_campaign(selection_lock, *, seeds=FORMAL_SEEDS, grid_size=5):
    validate_selection_lock(selection_lock)
    if selection_lock["grid_spec"] != grid_spec(grid_size):
        raise ValueError("Selection grid mismatch")
    graph = _Graph("formal", grid_size)
    rows = {(r["selector"], r["target_subject"]): r for r in selection_lock["selections"]}
    cells = []
    for seed in seeds:
        for target in SUBJECTS:
            for selector in SELECTORS:
                selection = rows[selector, target]
                h = selection["hparams"]
                regime = regime_for(selector)
                source = (target,) if regime == "within" else tuple(s for s in SUBJECTS if s != target)
                checkpoint = (graph.baseline(source, "refit", seed, h) if regime == "within"
                              else graph.gate(source, "refit", seed, h))
                epochs = checkpoint_domain(selector, strict_epoch=selection["selected_epoch"])
                route = _route(selector, target, target, h, epochs,
                    configuration_scope=selection["configuration_selection_scope"], purpose="formal")
                evaluation = graph.evaluate(checkpoint, target, h, epochs, "official", [route])
                cells.append({"cell_id": f"{selector}/sub-{target:02d}/seed-{seed}", **route,
                    "seed": seed, "regime": regime, "task_id": checkpoint,
                    "evaluation_task_id": evaluation, "stage": "B" if regime == "within" else "C",
                    "selected_epoch": selection["selected_epoch"],
                    "selection_lock_sha256": selection_lock["content_sha256"]})
    return graph.finish(cells=cells, cell_count=len(cells), selection_lock_sha256=selection_lock["content_sha256"])


def _evaluation_histories(manifest, observations):
    """Validate the complete, explicitly declared evaluation domain before selection."""
    import math
    validate_campaign(manifest)
    tasks = {t["task_id"]: t for t in manifest["tasks"] if t["kind"] == "evaluate"}
    histories = {task_id: {} for task_id in tasks}
    for raw in observations:
        row = dict(raw)
        task_id = row.get("evaluation_task_id", row.get("task_id"))
        if task_id not in tasks:
            raise ValueError("Observation does not belong to this selection campaign")
        task = tasks[task_id]
        if (row.get("seed") != task["seed"] or row.get("evaluation_subject") != task["evaluation_subject"]
                or row.get("stage") != task["stage"]):
            raise ValueError("Selection observation identity mismatch")
        epoch = row.get("epoch")
        if type(epoch) is not int or epoch not in task["checkpoint_epochs"]:
            raise ValueError("Selection observation is outside the checkpoint domain")
        if row.get("selection_scope", task["selection_scope"]) != task["selection_scope"]:
            raise ValueError("Observation selection scope mismatch")
        source = row.get("metrics", row)
        metrics = {k: float(source[k]) for k in ("mrr", "top1")}
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in metrics.values()):
            raise ValueError("Invalid candidate retrieval metrics")
        clean = {"epoch": epoch, "metrics": metrics,
                 "checkpoint_sha256": row.get("checkpoint_sha256")}
        previous = histories[task_id].setdefault(epoch, clean)
        if previous != clean:
            raise ValueError("Conflicting candidate evaluation observations")
    for task_id, task in tasks.items():
        if set(histories[task_id]) != set(task["checkpoint_epochs"]):
            raise ValueError("Every candidate must finish every declared evaluation epoch")
    return tasks, histories


def select_development(manifest, observations):
    """Build the strict joint lock from complete legal 8-to-1 development results."""
    if manifest.get("phase") != "development" or manifest.get("search_seed") != SEARCH_SEED:
        raise ValueError("Strict selection requires the seed-2024 development campaign")
    tasks, histories = _evaluation_histories(manifest, observations)
    within, loso = {}, {}
    for task_id, task in tasks.items():
        for route in task["selector_routes"]:
            outer, subject, cid = route["target_subject"], route["evaluation_subject"], route["config_id"]
            for epoch in route["checkpoint_epochs"]:
                metrics = histories[task_id][epoch]["metrics"]
                if route["selector"] == "strict_within":
                    group = within.setdefault((outer, cid), {})
                elif route["selector"] == "strict_loso":
                    group = loso.setdefault((outer, cid, epoch), {})
                else:
                    raise ValueError("Unexpected selector in strict development")
                if subject in group:
                    raise ValueError("Duplicate development contributor")
                group[subject] = metrics
    winners = []
    for target in SUBJECTS:
        candidates = []
        allowed = set(SUBJECTS)-{target}
        for configuration in manifest["configurations"]:
            cid, h = configuration["config_id"], configuration["hparams"]
            w = within.get((target, cid), {})
            if set(w) != allowed:
                raise ValueError("Strict within requires exactly nine legal development subjects")
            w_mean = sum(x["mrr"] for x in w.values())/9
            for epoch in range(1, 16):
                l = loso.get((target, cid, epoch), {})
                if set(l) != allowed:
                    raise ValueError("Strict LOSO requires exactly nine legal development subjects")
                candidates.append({"target_subject": target, "config_id": cid, "hparams": h,
                    "epoch": epoch, "selection_scope": "development", "seed": SEARCH_SEED,
                    "evaluation_subjects": sorted(allowed),
                    "metrics": {"within_mrr": w_mean,
                        "loso_mrr": sum(x["mrr"] for x in l.values())/9,
                        "loso_top1": sum(x["top1"] for x in l.values())/9}})
        winners.append(select_strict_joint(candidates))
    lock = make_selection_lock(winners, grid_size=manifest["grid_spec"]["grid_size"])
    lock.update(development_manifest_sha256=manifest["content_sha256"],
                development_observations_sha256=digest(histories))
    return seal(lock)


def select_official_hpo(manifest, observations, strict_lock):
    """Only EEGiT LOSO may search official labels for configuration selection."""
    validate_selection_lock(strict_lock, complete=False)
    if (manifest.get("phase") != "official_hpo" or manifest.get("search_seed") != SEARCH_SEED
            or manifest.get("strict_lock_sha256") != strict_lock["content_sha256"]):
        raise ValueError("Official HPO is not bound to the completed strict lock")
    tasks, histories = _evaluation_histories(manifest, observations)
    candidates = {target: [] for target in SUBJECTS}
    for task_id, task in tasks.items():
        if task["selection_scope"] != "official":
            raise ValueError("EEGiT LOSO HPO scope must be explicitly official")
        for route in task["selector_routes"]:
            if route["selector"] != "eegit_leak":
                raise ValueError("Official configuration HPO is restricted to EEGiT LOSO")
            for epoch in route["checkpoint_epochs"]:
                candidates[route["target_subject"]].append({"target_subject": route["target_subject"],
                    "config_id": route["config_id"], "hparams": route["hparams"], "epoch": epoch,
                    "metrics": histories[task_id][epoch]["metrics"], "seed": SEARCH_SEED,
                    "selection_scope": "official"})
    winners = []
    expected = {(c["config_id"], e) for c in manifest["configurations"] for e in range(1, 16)}
    for target, rows in candidates.items():
        if len(rows) != len(expected) or {(r["config_id"], r["epoch"]) for r in rows} != expected:
            raise ValueError("Incomplete official HPO configuration/checkpoint grid")
        winners.append(min(rows, key=lambda r: checkpoint_key("eegit_leak", r, r["hparams"], r["config_id"])))
    result = make_selection_lock(strict_lock["strict_winners"], winners, grid_size=manifest["grid_spec"]["grid_size"])
    result.update(strict_lock_sha256=strict_lock["content_sha256"],
        official_manifest_sha256=manifest["content_sha256"], official_observations_sha256=digest(histories))
    return seal(result)


def validate_campaign(manifest):
    verify_seal(manifest)
    size = manifest.get("grid_spec", {}).get("grid_size", 5)
    if (manifest.get("grid_spec") != grid_spec(size) or
            digest(manifest.get("model_config")) != digest(model_config_for(size)) or
            manifest.get("data_contract") != data_contract_for(size)):
        raise ValueError("Campaign grid/model/data contract mismatch")
    tasks = manifest["tasks"]
    lookup = {t["task_id"]: t for t in tasks}
    if len(lookup) != len(tasks):
        raise ValueError("Duplicate physical task")
    for t in tasks:
        verify_seal(t)
        _subjects(t["source_subjects"])
        if t.get("grid_spec") != manifest["grid_spec"] or digest(t.get("model_config")) != digest(manifest["model_config"]):
            raise ValueError("Task grid/model identity mismatch")
        if t["kind"] not in {"train_A", "train_B", "train_C", "evaluate"} or t["data_scope"] not in {"development", "refit"}:
            raise ValueError("Invalid task kind/data scope")
        if t.get("campaign_phase") != manifest["phase"]:
            raise ValueError("Task campaign phase mismatch")
        if manifest.get("phase") == "coarse" and (t["data_scope"] != "refit" or
                (t["kind"] == "evaluate" and t["selection_scope"] != "official")):
            raise ValueError("Coarse uses refit training and official evaluation")
        if any(d not in lookup for d in t["dependencies"]):
            raise ValueError("Unresolved dependency")
        for d in t["dependencies"]:
            dependency = lookup[d]
            if any(dependency[k] != t[k] for k in ("data_scope", "seed", "campaign_phase", "grid_spec", "model_config")):
                raise ValueError("Dependency scope/seed mismatch")
            if any(dependency["hparams"][k] != t["hparams"].get(k) for k in dependency["hparams"]):
                raise ValueError("Dependency learning-rate mismatch")
        if t["kind"].startswith("train_"):
            if t["stage"] != t["kind"][-1] or t["epochs"] != STAGE_EPOCHS[t["stage"]]:
                raise ValueError("Training budget/stage mismatch")
            keys = {"lr_a"} if t["stage"] == "A" else {"lr_a", "lr_b"} if t["stage"] == "B" else {"lr_a", "lr_b", "lr_c"}
            if set(t["hparams"]) != keys:
                raise ValueError("Training task uses an ineffective hyperparameter")
        if t["kind"] == "train_A" and t["dependencies"]:
            raise ValueError("Stage A must start independently")
        if t["kind"] == "train_B":
            parent = lookup[t["baseline_task_id"]]
            if (t["dependencies"] != [parent["task_id"]] or parent["kind"] != "train_A"
                    or parent["source_subjects"] != t["source_subjects"]):
                raise ValueError("Stage B baseline dependency mismatch")
        if t["kind"] == "train_C":
            pairs = t.get("teacher_pairs", [])
            source = set(t["source_subjects"])
            baseline = lookup[t["baseline_task_id"]]
            if (len(source) < 2 or len(pairs) != len(source)
                    or {p["heldout_subject"] for p in pairs} != source
                    or baseline["kind"] != "train_B"
                    or baseline["source_subjects"] != t["source_subjects"]
                    or t["dependencies"] != [baseline["task_id"], *(p["teacher_task_id"] for p in pairs)]):
                raise ValueError("Stage C requires complete true subject OOF teacher pairs")
            for pair in pairs:
                teacher = lookup[pair["teacher_task_id"]]
                if (teacher["kind"] != "train_B"
                        or set(teacher["source_subjects"]) != source - {pair["heldout_subject"]}):
                    raise ValueError("Stage C teacher is not whole-baseline subject OOF")
            if t.get("train_config") != {"eta_train": 0.1}:
                raise ValueError("Stage C eta_train must be fixed at 0.1")
            if "eta" in t["hparams"] or "utility_task_ids" in t:
                raise ValueError("C fits use no replay eta or utility labels")
        if t["kind"] == "evaluate":
            if t.get("save_scores") is not (manifest["phase"] in {"coarse", "formal"}):
                raise ValueError("Evaluation score retention differs from campaign phase")
            parent = lookup[t["checkpoint_task_id"]]
            if (t["dependencies"] != [parent["task_id"]] or parent["kind"] != "train_" + t["stage"]
                    or parent["source_subjects"] != t["source_subjects"]
                    or t["stage"] not in {"B", "C"}):
                raise ValueError("Evaluation checkpoint dependency mismatch")
            for route in t["selector_routes"]:
                h = validate_hparams(route["hparams"])
                if (route["config_id"] != config_id(h)
                        or any(h[k] != value for k, value in t["hparams"].items())):
                    raise ValueError("Evaluation route configuration mismatch")
                if route["evaluation_subject"] != t["evaluation_subject"]:
                    raise ValueError("Evaluation subject mismatch")
                if not set(route["checkpoint_epochs"]).issubset(t["checkpoint_epochs"]):
                    raise ValueError("Route checkpoint domain missing")
                if route["selector"].startswith("strict_"):
                    fixed_coarse = (manifest["phase"] == "coarse" and route["purpose"] == "coarse"
                                    and route["configuration_selection_scope"] == "fixed")
                    if not fixed_coarse and route["configuration_selection_scope"] != "development":
                        raise ValueError("Official data cannot select strict configuration")
                    if route["purpose"] == "joint_selection":
                        if t["selection_scope"] != "development" or route["target_subject"] in t["source_subjects"]:
                            raise ValueError("Strict development target leakage")
                if t["regime"] == "calibrated_loso" and t["evaluation_subject"] in t["source_subjects"]:
                    raise ValueError("LOSO evaluation subject entered fitting")
    visited, active = set(), set()
    def visit(task_id):
        if task_id in active:
            raise ValueError("Cyclic task dependencies")
        if task_id in visited:
            return
        active.add(task_id)
        for dep in lookup[task_id]["dependencies"]:
            visit(dep)
        active.remove(task_id)
        visited.add(task_id)
    for task_id in lookup:
        visit(task_id)


build_coarse_manifest = build_coarse_campaign
build_formal_manifest = build_formal_campaign
