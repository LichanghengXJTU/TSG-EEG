"""Strict formal reports from retained per-image metrics, with paired bootstrap.

No metric is recomputed from PNGs or from a bootstrapped candidate gallery.
The 200-image gallery remains fixed. Only the resulting per-image observations
are resampled. Repeats and mean4 groups are averaged before inferential sampling.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import html
import itertools
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np

from .evaluate import METRICS, identity_rows
from .generate import generation_path
from .io import atomic_json, canonical_sha, read_json, sha
from .protocol import CONTROL_G63, FORMAL_SEEDS, MAIN_G63, ROUTES, SUBJECTS, protocol_sha, validate_config

AGGREGATIONS = ("mean80", "mean4", "shuffle_mean80")
METRIC_NAMES = (*METRICS, *(f"clip_200way_{suffix}" for suffix in ("top1", "top5", "mrr", "mean_rank")))
PRIOR_KEYS = ("hive_h14", "hive_rn50", "vieeg_paper", "vieeg_release")
BOOTSTRAP_REPEATS, BOOTSTRAP_SEED = 10000, 2024
REPORT_SCHEMA = "tsg-reconstruction-formal-report-1"
METRIC_INFO = {
    "eval_pixcorr": {"label": "PixCorr ↑", "direction": "higher", "chance": None, "meaning": "Pearson correlation between pixels of paired images"},
    "eval_ssim": {"label": "SSIM ↑", "direction": "higher", "chance": None, "meaning": "Structural similarity of paired images"},
    "eval_alex2": {"label": "Alex2 ↑", "direction": "higher", "chance": .5, "meaning": "Two-way identification rate from pairwise comparisons within the fixed gallery"},
    "eval_alex5": {"label": "Alex5 ↑", "direction": "higher", "chance": .5, "meaning": "Two-way identification rate from pairwise comparisons within the fixed gallery"},
    "eval_inception": {"label": "Inception ↑", "direction": "higher", "chance": .5, "meaning": "Two-way identification rate from pairwise comparisons within the fixed gallery"},
    "eval_clip": {"label": "CLIP 2-way ↑", "direction": "higher", "chance": .5, "meaning": "Two-way identification rate using Pearson correlation of CLIP features; not 200-way accuracy"},
    "eval_effnet": {"label": "EffNet ↓", "direction": "lower", "chance": None, "meaning": "1 minus the Pearson correlation of paired features"},
    "eval_swav": {"label": "SwAV ↓", "direction": "lower", "chance": None, "meaning": "1 minus the Pearson correlation of paired features"},
    "clip_200way_top1": {"label": "CLIP Top1 ↑", "direction": "higher", "chance": 1 / 200, "meaning": "Proportion with the correct image ranked first in the fixed gallery of 200 ground-truth images"},
    "clip_200way_top5": {"label": "CLIP Top5 ↑", "direction": "higher", "chance": 5 / 200, "meaning": "Proportion with the correct image ranked in the top five in the fixed gallery of 200 ground-truth images"},
    "clip_200way_mrr": {"label": "CLIP MRR ↑", "direction": "higher", "chance": float(np.sum(1 / np.arange(1, 201)) / 200), "meaning": "Mean reciprocal rank of the correct ground-truth image"},
    "clip_200way_mean_rank": {"label": "CLIP mean rank ↓", "direction": "lower", "chance": 100.5, "meaning": "Mean rank of the correct ground-truth image in the fixed 200-image gallery"},
}
TABLES = {"main_g63": MAIN_G63, "common_nce_g63": CONTROL_G63,
          "hive_channels": ("hive_h14_g63", "hive_h14_g17", "hive_rn50_g63", "hive_rn50_g17")}


@dataclass
class Evaluation:
    values: np.ndarray                 # repeat, stimulus, metric
    binding: dict
    manifest: dict
    evidence: dict
    evaluator_identity: str
    ground_truth: list


def _safe_file(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or escaping report input: {name}")
    return path


def load_evaluation(root, ids, *, expected=None):
    """Verify complete evaluator evidence without opening generated PNGs."""
    root = Path(root)
    directory = root / "evaluation"
    binding, manifest = read_json(root / "binding.json"), read_json(root / "manifest.json")
    summary = read_json(directory / "summary.json")
    if (summary.get("complete") is not True or manifest.get("complete") is not True
            or binding.get("ordered_ids") != list(ids) or len(ids) != 200 or len(set(ids)) != 200
            or binding.get("phase") != "formal" or binding.get("repeats") != 10
            or manifest.get("binding_sha256") != canonical_sha(binding)
            or summary.get("generation_manifest_sha256") != sha(root / "manifest.json")):
        raise ValueError("Incomplete, reordered, or changed formal evaluation")
    if any(document.get("protocol_sha256") != protocol_sha() for document in (binding, manifest, summary)):
        raise ValueError("Evaluation uses a different scientific protocol")
    if ((manifest.get("num_stimuli"), manifest.get("num_repeats"), manifest.get("num_images")) != (200, 10, 2000)
            or (summary.get("num_stimuli"), summary.get("num_repeats")) != (200, 10)):
        raise ValueError("Formal scoring requires 200 stimuli and all ten repeats")
    for key, value in (expected or {}).items():
        if binding.get(key) != value:
            raise ValueError(f"Evaluation directory identity differs: {key}")
    for summary_key, binding_key in (("route_id", "route"), ("subject", "subject"), ("seed", "train_seed"),
                                    ("phase", "phase"), ("config_id", "config_id"), ("epoch", "epoch"),
                                    ("aggregation", "aggregation"), ("group", "group"), ("oracle_prior", "oracle_prior"),
                                    ("model_sha256", "model_sha256"), ("checkpoint_metadata_sha256", "checkpoint_sha256")):
        if summary.get(summary_key) != binding.get(binding_key):
            raise ValueError(f"Summary and generation identity differ: {summary_key}")
    rows = manifest.get("images", [])
    pairs = {(row["index"], row["repeat"]) for row in rows}
    if (len(rows) != 2000 or pairs != set(itertools.product(range(200), range(10)))
            or any(row["image_id"] != ids[row["index"]] for row in rows)):
        raise ValueError("Generation manifest is not the complete ordered fixed gallery")
    listed = summary.get("files", [])
    names = [record["path"] for record in listed]
    required = {"provenance.json", *(f"repeat-{i:02d}.json" for i in range(10)),
                *(f"repeat-{i:02d}-per-image.npz" for i in range(10))}
    if len(names) != len(set(names)) or set(names) != required:
        raise ValueError("Evaluation receipt omits or duplicates repeat evidence")
    checksums = {}
    for record in listed:
        path = _safe_file(directory, record["path"])
        checksums[record["path"]] = sha(path)
        if checksums[record["path"]] != record["sha256"]:
            raise ValueError(f"Changed per-image evaluation evidence: {path}")
    provenance = read_json(directory / "provenance.json")
    if (provenance.get("generation_binding_sha256") != canonical_sha(binding)
            or provenance.get("generation_manifest_sha256") != summary["generation_manifest_sha256"]
            or provenance.get("candidate_count") != 200 or provenance.get("num_repeats") != 10
            or provenance.get("protocol_sha256") != protocol_sha()):
        raise ValueError("Evaluator provenance has a different generation/gallery binding")
    ground_truth = provenance.get("ground_truth", [])
    if ([row.get("image_id") for row in ground_truth] != list(ids)
            or [row.get("index") for row in ground_truth] != list(range(200))):
        raise ValueError("Evaluator ground-truth image order differs")
    values = []
    for repeat in range(10):
        record = read_json(directory / f"repeat-{repeat:02d}.json")
        archive_name = f"repeat-{repeat:02d}-per-image.npz"
        if (record.get("repeat") != repeat or record.get("binding_sha256") != canonical_sha(provenance)
                or record.get("arrays_sha256") != checksums[archive_name]):
            raise ValueError("Repeat metrics have an invalid provenance/array binding")
        with np.load(directory / archive_name, allow_pickle=False) as arrays:
            parts = [np.asarray(arrays[name], dtype=np.float64) for name in METRIC_NAMES]
            if any(part.shape != (200,) or not np.isfinite(part).all() for part in parts):
                raise ValueError("Per-image metric is nonfinite or not a fixed-200-gallery vector")
            ranks = np.asarray(arrays["clip_ranks"])
            if ranks.shape != (200,) or np.any((ranks < 1) | (ranks > 200)) or not np.array_equal(ranks, np.rint(ranks)):
                raise ValueError("Invalid fixed-gallery CLIP ranks")
            for key, vector in identity_rows(ranks).items():
                if not np.allclose(arrays[f"clip_200way_{key}"], vector, atol=1e-14, rtol=0):
                    raise ValueError("CLIP identity observations disagree with stored full-gallery ranks")
            if not np.allclose(arrays["eval_clip"], (200 - ranks) / 199, atol=1e-14, rtol=0):
                raise ValueError("CLIP pairwise score disagrees with the stored full-gallery ranks")
        current = np.stack(parts, axis=-1)
        means = {**record["metrics"], **record["identity"]}
        if any(not np.isclose(current[:, j].mean(), means[name], atol=1e-12, rtol=0)
               for j, name in enumerate(METRIC_NAMES)):
            raise ValueError("Repeat summary differs from its retained per-image metrics")
        values.append(current)
    values = np.stack(values)
    summary_means = {**summary["metrics"], **summary["identity"]}
    if any(not np.isclose(values[:, :, j].mean(), summary_means[name], atol=1e-12, rtol=0)
           for j, name in enumerate(METRIC_NAMES)):
        raise ValueError("Evaluation summary differs from all ten retained repeats")
    evaluator_identity = canonical_sha({key: provenance[key] for key in
        ("assets", "ground_truth", "candidate_count", "versions", "implementation_sha256", "determinism")})
    evidence = {"generation_root": str(root.resolve()), "summary_sha256": sha(directory / "summary.json"),
                "binding_sha256": sha(root / "binding.json"), "manifest_sha256": sha(root / "manifest.json"),
                "evaluation_provenance_sha256": sha(directory / "provenance.json")}
    return Evaluation(values, binding, manifest, evidence, evaluator_identity, ground_truth)


def aggregate_evaluations(evaluations, aggregation):
    """Return [image,metric], averaging repeats, then all required groups."""
    expected = 20 if aggregation == "mean4" else 1
    if aggregation not in AGGREGATIONS or len(evaluations) != expected:
        raise ValueError("Missing required mean4 groups or invalid aggregation")
    arrays = [item.values if isinstance(item, Evaluation) else np.asarray(item) for item in evaluations]
    if any(a.shape != (10, 200, len(METRIC_NAMES)) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("Aggregation requires all repeats and all fixed-gallery observations")
    return np.stack([a.mean(axis=0) for a in arrays]).mean(axis=0)


def paired_bootstrap(cube, *, repeats=BOOTSTRAP_REPEATS, seed=BOOTSTRAP_SEED, block_size=64):
    """Return paired means [bootstrap,route,aggregation,metric].

    Input axes are subject, route, aggregation, training-seed, stimulus, metric.
    Sample subjects with replacement and equal weight; sample training seeds
    independently inside each sampled subject slot; sample one shared stimulus
    vector across all slots and methods. For one subject this is the paired
    seed/stimulus bootstrap. Candidate ranks are never recalculated.
    """
    cube = np.asarray(cube, dtype=np.float64)
    if cube.ndim != 6 or not np.isfinite(cube).all() or any(size == 0 for size in cube.shape):
        raise ValueError("Bootstrap requires finite [subject,route,aggregation,seed,stimulus,metric]")
    if repeats < 1 or seed < 0 or block_size < 1:
        raise ValueError("Invalid bootstrap configuration")
    subjects, routes, aggregations, seeds, stimuli, metrics = cube.shape
    matrix = np.ascontiguousarray(cube.transpose(0, 3, 4, 1, 2, 5)).reshape(subjects * seeds * stimuli, -1)
    rng = np.random.Generator(np.random.PCG64(seed))
    result = np.empty((repeats, routes, aggregations, metrics), dtype=np.float64)
    for start in range(0, repeats, block_size):
        count = min(block_size, repeats - start)
        weights = np.empty((count, subjects * seeds * stimuli), dtype=np.float64)
        for b in range(count):
            subject_seed = np.zeros((subjects, seeds), dtype=np.float64)
            for subject in rng.integers(subjects, size=subjects):
                subject_seed[subject] += np.bincount(rng.integers(seeds, size=seeds), minlength=seeds)
            subject_seed /= subjects * seeds
            image_weights = np.bincount(rng.integers(stimuli, size=stimuli), minlength=stimuli) / stimuli
            weights[b] = (subject_seed[:, :, None] * image_weights[None, None, :]).ravel()
        result[start:start + count] = (weights @ matrix).reshape(count, routes, aggregations, metrics)
    return result


def summarize(cube, bootstrap, routes):
    """Five-seed sample SD is distinct from the paired bootstrap interval."""
    cube = np.asarray(cube, dtype=np.float64)
    if cube.shape[1:3] != (len(routes), len(AGGREGATIONS)) or cube.shape[3:] != (5, 200, len(METRIC_NAMES)):
        raise ValueError("Formal summary requires all routes, five seeds, and 200 images")
    # Subject averaging is equal-weight; the five seed values remain explicit.
    per_seed = cube.mean(axis=(0, 4))             # route, aggregation, seed, metric
    subject_means = cube.mean(axis=(3, 4))         # subject, route, aggregation, metric
    quantiles = np.quantile(bootstrap, [.025, .975], axis=0)
    table = {}
    for r, route in enumerate(routes):
        table[route] = {}
        for a, aggregation in enumerate(AGGREGATIONS):
            table[route][aggregation] = {}
            for k, metric in enumerate(METRIC_NAMES):
                entry = {"mean": float(per_seed[r, a, :, k].mean()),
                         "sample_sd_seeds": float(per_seed[r, a, :, k].std(ddof=1)),
                         "per_seed": {str(seed): float(per_seed[r, a, i, k]) for i, seed in enumerate(FORMAL_SEEDS)},
                         "ci95": quantiles[:, r, a, k].tolist()}
                if len(cube) > 1:
                    entry["sample_sd_subjects"] = float(subject_means[:, r, a, k].std(ddof=1))
                table[route][aggregation][metric] = entry
    pairs = set()
    for names in TABLES.values():
        pairs.update(tuple(sorted(pair)) for pair in itertools.combinations(names, 2))
    comparisons = []
    index = {route: i for i, route in enumerate(routes)}

    def compare(left_route, left_aggregation, right_route, right_aggregation, kind):
        left, right = index[left_route], index[right_route]
        la, ra = AGGREGATIONS.index(left_aggregation), AGGREGATIONS.index(right_aggregation)
        samples = bootstrap[:, left, la] - bootstrap[:, right, ra]
        observed = per_seed[left, la].mean(axis=0) - per_seed[right, ra].mean(axis=0)
        bounds = np.quantile(samples, [.025, .975], axis=0)
        comparisons.append({"kind": kind, "left": [left_route, left_aggregation], "right": [right_route, right_aggregation],
            "difference": "left minus right, original metric units",
            "metrics": {metric: {"mean_difference": float(observed[k]), "ci95": bounds[:, k].tolist(),
                                  "direction": METRIC_INFO[metric]["direction"]}
                        for k, metric in enumerate(METRIC_NAMES)}})

    for left, right in sorted(pairs):
        if left in index and right in index:
            for aggregation in AGGREGATIONS:
                compare(left, aggregation, right, aggregation, "paired_method")
    for route in routes:
        compare(route, "mean80", route, "mean4", "paired_trial_count")
        compare(route, "mean80", route, "shuffle_mean80", "paired_eeg_shuffle")
    return table, comparisons


def _model_evidence(config, route, subject, seed):
    root = Path(config["root"])
    selection_path = root / "selections" / route / f"sub-{subject:02d}.json"
    selection = read_json(selection_path)
    path = root / "formal" / route / f"sub-{subject:02d}" / f"seed-{seed}" / "training"
    model, completed = read_json(path / "final/model.json"), read_json(path / "completed.json")
    if (selection.get("complete") is not True or selection.get("candidate_count") != 48
            or selection.get("protocol_sha256") != protocol_sha()
            or (selection.get("subject"), selection.get("route_id")) != (subject, route)
            or completed.get("complete") is not True or completed.get("teacher_unchanged") is not True
            or completed.get("scheduler_horizon") != 80):
        raise ValueError("Formal report requires complete locked development selection and training")
    expected = {"route_id": route, "subject": subject, "phase": "formal", "seed": seed,
                "config_id": selection["config_id"], "epoch": selection["selected_epoch"],
                "protocol_sha256": protocol_sha()}
    if any(model.get(key) != value for key, value in expected.items()):
        raise ValueError("Formal model does not match the locked development winner")
    weights_sha = sha(path / "final/model.safetensors")
    if (model.get("model_sha256") != weights_sha or completed.get("model_sha256") != weights_sha
            or model.get("binding_sha256") != canonical_sha(model["binding"])
            or completed.get("binding_sha256") != model["binding_sha256"]
            or completed.get("epoch") != model["epoch"]
            or completed.get("global_step") != model["epoch"] * model["binding"]["steps_per_epoch"]):
        raise ValueError("Formal model weights/completion binding changed")
    return {"model_sha256": weights_sha, "checkpoint_sha256": sha(path / "final/model.json")}, {
        "route": route, "subject": subject, "seed": seed, "selection_path": str(selection_path),
        "selection_sha256": sha(selection_path), "completed_path": str(path / "completed.json"),
        "completed_sha256": sha(path / "completed.json"), "config_id": model["config_id"], "epoch": model["epoch"]}


def _ground_truth(root, ids):
    paths = {}
    for path in Path(root).rglob("*"):
        if path.is_file() and path.suffix.lower() in (".png", ".jpg", ".jpeg") and path.stem in ids:
            if path.stem in paths:
                raise ValueError(f"Ambiguous gallery ground truth: {path.stem}")
            paths[path.stem] = path
    if set(paths) != set(ids):
        raise ValueError("Gallery requires all 200 ground-truth images")
    return [paths[item] for item in ids]


def _atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def gallery(config, subject, ids, output, retained):
    """All 200 rows, fixed seed2025/repeat0; mean4 uses only retained group0."""
    output = Path(output)
    routes = tuple(ROUTES)
    ground_truth = _ground_truth(config["gt_root"], ids)
    reference_gt = next(iter(retained.values())).ground_truth
    gt_evidence = []
    for index, path in enumerate(ground_truth):
        digest = sha(path)
        if reference_gt[index]["image_id"] != ids[index] or reference_gt[index]["sha256"] != digest:
            raise ValueError("Gallery ground truth differs from the images used to compute metrics")
        gt_evidence.append({"path": str(path.resolve()), "sha256": digest})
    evidence = []
    def image_tag(path, title):
        url = quote(os.path.relpath(path, output.parent), safe="/.")
        return f'<img loading="lazy" width="160" height="160" src="{html.escape(url, quote=True)}" alt="{html.escape(title, quote=True)}">'
    fragments = ["<!doctype html><html lang=en><meta charset=utf-8><title>Fixed 200-image reconstruction gallery</title>",
        "<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}th,td{padding:6px;border:1px solid #ccc}th{position:sticky;top:0;background:#fff}img{object-fit:contain}section{overflow:auto}summary{font-size:20px;margin:20px 0}</style>",
        f"<h1>sub-{subject:02d}: Fixed 200-image gallery</h1><p>All images follow the complete official test order, with training seed 2025 and generation repeat 0; mean4 uses fixed group 0. No images or seeds are cherry-picked. Metrics use all 5 seeds and 10 repeats, and mean4 uses all 20 groups.</p>"]
    for aggregation in AGGREGATIONS:
        fragments.append(f'<details {"open" if aggregation == "mean80" else ""}><summary>{aggregation}</summary><section><table><thead><tr><th>Index / image</th><th>Ground truth</th>')
        fragments.extend(f"<th>{html.escape(route)}</th>" for route in routes)
        fragments.append("</tr></thead><tbody>")
        panels = {}
        for route in routes:
            evaluation = retained[(route, aggregation)]
            if (evaluation.binding.get("train_seed") != 2025 or evaluation.binding.get("route") != route
                    or evaluation.binding.get("aggregation") != aggregation
                    or evaluation.binding.get("group") != (0 if aggregation == "mean4" else None)):
                raise ValueError("Gallery must use the predeclared seed and retained mean4 group")
            records = {row["index"]: row for row in evaluation.manifest["images"] if row["repeat"] == 0}
            root = Path(evaluation.evidence["generation_root"])
            panels[route] = []
            for index in range(200):
                row = records[index]
                path = _safe_file(root, row["path"])
                if sha(path) != row["sha256"]:
                    raise ValueError(f"Retained gallery image changed: {path}")
                panels[route].append(path)
                evidence.append({"path": str(path.resolve()), "sha256": row["sha256"]})
        for index, item in enumerate(ids):
            fragments.append(f"<tr><td>{index:03d}<br>{html.escape(item)}</td><td>{image_tag(ground_truth[index], item)}</td>")
            fragments.extend(f"<td>{image_tag(panels[route][index], item + ' ' + route)}</td>" for route in routes)
            fragments.append("</tr>")
        fragments.append("</tbody></table></section></details>")
    fragments.append("</html>")
    _atomic_text(output, "".join(fragments))
    return {"path": output.name, "sha256": sha(output), "rows": 200, "seed": 2025, "repeat": 0,
            "mean4_group": 0, "retained_images": evidence,
            "ground_truth": gt_evidence}


def _html_report(report, output):
    title = "Equal-weight aggregate across ten subjects" if report["scope"] == "overall" else f"sub-{report['subjects'][0]:02d}"
    text = [f"<!doctype html><html lang=en><meta charset=utf-8><title>{title}: Reconstruction results</title>",
        "<style>body{font:14px system-ui;margin:28px}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:7px;white-space:nowrap}th{background:#eee}section{overflow:auto}small{color:#555}</style>",
        f"<h1>{title}: Complete reconstruction results</h1><p>Each result first averages all generation repeats; mean4 then averages all 20 groups. Tables show the mean ± sample SD (ddof=1) across 5 training seeds, with 95% CIs from 10,000 paired bootstrap resamples. Resampling always uses ranks already computed against the fixed 200-image candidate gallery.</p>",
        "<p>Chance is 50% for CLIP 2-way and 0.5% for CLIP 200-way Top1; these metrics have different meanings. Lower EffNet, SwAV, and mean rank values are better. TSG-EEG is a new variant using the frozen HIVE-H14 prior; ViEEG is the derived reconstruction implementation used in the unified experiments.</p>"]
    if report["scope"] == "overall":
        text.append("<p>The aggregate weights all ten subjects equally. Bootstrap resampling samples subjects and training seeds within subjects, with stimulus samples shared across subjects. The table SD is computed across the five per-seed results, each averaged equally over subjects. The machine-readable results also provide the between-subject SD.</p>")
    else:
        text.append('<p><a href="gallery.html">Complete fixed 200-image gallery</a> · <a href="report.json">Machine-readable results and all paired differences</a></p>')
        if report["subjects"] == [8]:
            text.append("<p>Earlier test results for sub08 had already been inspected. This report retains that disclosure.</p>")
    for table_name, routes in TABLES.items():
        for aggregation in AGGREGATIONS:
            text.append(f"<h2>{table_name} / {aggregation}</h2><section><table><tr><th>Method</th>")
            text.extend(f"<th>{html.escape(METRIC_INFO[name]['label'])}</th>" for name in METRIC_NAMES)
            text.append("</tr>")
            for route in routes:
                text.append(f"<tr><th>{html.escape(route)}</th>")
                for metric in METRIC_NAMES:
                    row = report["results"][route][aggregation][metric]
                    text.append(f"<td>{row['mean']:.4f} ± {row['sample_sd_seeds']:.4f}<br><small>[{row['ci95'][0]:.4f}, {row['ci95'][1]:.4f}]</small></td>")
                text.append("</tr>")
            text.append("</table></section>")
    text.append("<h2>Ground-truth image oracle for each unique prior</h2><p>Each prior is counted once using ground-truth image visual conditioning. These are not EEG method results and have no training-seed SD.</p><section><table><tr><th>Prior</th>")
    text.extend(f"<th>{html.escape(METRIC_INFO[name]['label'])}</th>" for name in METRIC_NAMES)
    text.append("</tr>")
    for prior, values in report["oracle"].items():
        text.append(f"<tr><th>{html.escape(prior)}</th>" + "".join(f"<td>{values[m]['mean']:.4f}</td>" for m in METRIC_NAMES) + "</tr>")
    text.append("</table></section></html>")
    _atomic_text(output, "".join(text))


def _save_cube(path, cube, oracle):
    temporary = Path(path).with_suffix(".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, values=cube, oracle=oracle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _report_identity(config, ids, subjects):
    return {"schema": REPORT_SCHEMA, "complete": True, "protocol_sha256": protocol_sha(),
            "release_sha256": config["release_sha256"], "assets_sha256": config["assets_sha256"],
            "subjects": list(subjects), "ordered_ids": list(ids), "routes": list(ROUTES),
            "aggregations": list(AGGREGATIONS), "formal_seeds": list(FORMAL_SEEDS), "metrics": METRIC_INFO,
            "table_routes": {key: list(value) for key, value in TABLES.items()},
            "aggregation_contract": {"repeat_count": 10, "mean4_group_count": 20,
                 "order": "average repeats and groups per image, then images per seed, then five seeds",
                 "seed_sd_ddof": 1, "candidate_gallery_size": 200},
            "bootstrap": {"repeats": BOOTSTRAP_REPEATS, "seed": BOOTSTRAP_SEED,
                 "rng": "numpy.PCG64", "confidence": .95, "candidate_gallery_fixed": True,
                 "method_and_aggregation_paired": True, "subjects_equal_weight": True,
                 "sampling": "subject slots, seeds nested within slot, shared stimulus draw across subjects/routes/aggregations"},
            "implementation_sha256": sha(__file__)}


def subject_report(config, subject, output=None):
    validate_config(config)
    subject = int(subject)
    if subject not in SUBJECTS:
        raise ValueError("Subject must be one of the ten declared subjects")
    root = Path(config["root"])
    output = Path(output) if output else root / "reports" / f"sub-{subject:02d}"
    data_root = Path(config.get("data_root", config.get("prepared_root")))
    ids = read_json(data_root / "shared/official_ids.json")
    if len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Report requires the canonical complete 200-image gallery")
    cube = np.empty((1, len(ROUTES), 3, 5, 200, len(METRIC_NAMES)), dtype=np.float64)
    evidence, models, retained, evaluator_identities = [], [], {}, set()
    try:
        for r, route in enumerate(ROUTES):
            for s, seed in enumerate(FORMAL_SEEDS):
                model_hashes, model_receipt = _model_evidence(config, route, subject, seed)
                models.append(model_receipt)
                for a, aggregation in enumerate(AGGREGATIONS):
                    evaluations = []
                    for group in (range(20) if aggregation == "mean4" else [None]):
                        location = generation_path(root, route, subject, "formal", seed, aggregation=aggregation, group=group)
                        evaluation = load_evaluation(location, ids, expected={"route": route, "subject": subject,
                            "train_seed": seed, "aggregation": aggregation, "group": group, "oracle_prior": None,
                            "release_sha256": config["release_sha256"], "assets_sha256": config["assets_sha256"], **model_hashes})
                        evaluations.append(evaluation)
                        evidence.append(evaluation.evidence)
                        evaluator_identities.add(evaluation.evaluator_identity)
                        if seed == 2025 and group in (None, 0):
                            retained[(route, aggregation)] = evaluation
                    cube[0, r, a, s] = aggregate_evaluations(evaluations, aggregation)
                print(json.dumps({"subject": subject, "report_verified_route": route, "seed": seed}), flush=True)
        oracles = []
        for prior in PRIOR_KEYS:
            location = root / "oracle" / prior / "formal/generation"
            evaluation = load_evaluation(location, ids, expected={"oracle_prior": prior,
                "release_sha256": config["release_sha256"], "assets_sha256": config["assets_sha256"]})
            if evaluation.binding.get("checkpoint_sha256") is not None or evaluation.binding.get("model_sha256") is not None:
                raise ValueError("Oracle must not be labeled as an EEG checkpoint result")
            oracles.append(evaluation.values.mean(axis=0))
            evidence.append(evaluation.evidence)
            evaluator_identities.add(evaluation.evaluator_identity)
        if len(evaluator_identities) != 1:
            raise ValueError("Compared routes/oracles use different metric models, preprocessing code, backend determinism, or ground truth")
        oracle = np.stack(oracles)
        bootstrap = paired_bootstrap(cube)
        results, comparisons = summarize(cube, bootstrap, tuple(ROUTES))
        output.mkdir(parents=True, exist_ok=True)
        gallery_record = gallery(config, subject, ids, output / "gallery.html", retained)
        _save_cube(output / "per-image.npz", cube, oracle)
        report = {**_report_identity(config, ids, [subject]), "scope": "subject", "results": results,
                  "paired_comparisons": comparisons, "evaluator_identity": next(iter(evaluator_identities)),
                  "oracle": {prior: {metric: {"mean": float(oracle[p, :, k].mean())}
                                      for k, metric in enumerate(METRIC_NAMES)} for p, prior in enumerate(PRIOR_KEYS)},
                  "oracle_keys": list(PRIOR_KEYS), "source_evidence": evidence, "model_evidence": models,
                  "gallery": gallery_record, "per_image": {"path": "per-image.npz", "sha256": sha(output / "per-image.npz"),
                    "axes": ["subject", "route", "aggregation", "seed", "stimulus", "metric"], "metric_order": list(METRIC_NAMES)}}
        _html_report(report, output / "index.html")
        report["html"] = {"path": "index.html", "sha256": sha(output / "index.html")}
        atomic_json(output / "report.json", report)
        atomic_json(output / "status.json", {"complete": True, "report_sha256": sha(output / "report.json")})
        return report
    except (ValueError, KeyError, FileNotFoundError) as error:
        atomic_json(output / "status.json", {"complete": False, "subject": subject, "reason": str(error),
                                           "verified_evaluations": len(evidence)})
        raise


def overall_report(config, output=None):
    """Only complete, bound reports for all ten subjects can enter overall."""
    validate_config(config)
    root = Path(config["root"])
    output = Path(output) if output else root / "reports/overall"
    cubes, reports, receipts, oracle = [], [], [], None
    try:
        for subject in SUBJECTS:
            location = root / "reports" / f"sub-{subject:02d}"
            report, status = read_json(location / "report.json"), read_json(location / "status.json")
            if (report.get("complete") is not True or status.get("complete") is not True
                    or status.get("report_sha256") != sha(location / "report.json")
                    or report.get("scope") != "subject" or report.get("subjects") != [subject]
                    or report.get("protocol_sha256") != protocol_sha()
                    or report.get("release_sha256") != config["release_sha256"]
                    or report.get("assets_sha256") != config["assets_sha256"]
                    or report.get("routes") != list(ROUTES) or report.get("formal_seeds") != list(FORMAL_SEEDS)
                    or report.get("aggregations") != list(AGGREGATIONS)
                    or report["per_image"].get("metric_order") != list(METRIC_NAMES)):
                raise ValueError(f"Subject {subject} report is incomplete or has a different binding")
            path = _safe_file(location, report["per_image"]["path"])
            if sha(path) != report["per_image"]["sha256"]:
                raise ValueError("Completed subject per-image observations changed")
            with np.load(path, allow_pickle=False) as arrays:
                cube, current_oracle = np.asarray(arrays["values"]), np.asarray(arrays["oracle"])
                if cube.shape != (1, len(ROUTES), 3, 5, 200, len(METRIC_NAMES)) or not np.isfinite(cube).all():
                    raise ValueError("Subject report lacks complete per-image observations")
                if oracle is not None and not np.array_equal(oracle, current_oracle):
                    raise ValueError("Shared prior oracle differs across subjects")
                oracle = current_oracle.copy()
            if reports and any(report[key] != reports[0][key] for key in ("ordered_ids", "evaluator_identity", "oracle_keys")):
                raise ValueError("Subjects use different fixed galleries, evaluators, or priors")
            cubes.append(cube)
            reports.append(report)
            receipts.append({"subject": subject, "path": str(location / "report.json"),
                             "sha256": sha(location / "report.json"), "per_image_sha256": sha(path)})
        cube = np.concatenate(cubes, axis=0)
        bootstrap = paired_bootstrap(cube)
        results, comparisons = summarize(cube, bootstrap, tuple(ROUTES))
        output.mkdir(parents=True, exist_ok=True)
        _save_cube(output / "per-image.npz", cube, oracle)
        report = {**_report_identity(config, reports[0]["ordered_ids"], SUBJECTS), "scope": "overall",
                  "results": results, "paired_comparisons": comparisons, "oracle": reports[0]["oracle"],
                  "oracle_keys": list(PRIOR_KEYS), "evaluator_identity": reports[0]["evaluator_identity"],
                  "subject_reports": receipts, "per_image": {"path": "per-image.npz", "sha256": sha(output / "per-image.npz"),
                      "axes": ["subject", "route", "aggregation", "seed", "stimulus", "metric"], "metric_order": list(METRIC_NAMES)}}
        _html_report(report, output / "index.html")
        report["html"] = {"path": "index.html", "sha256": sha(output / "index.html")}
        atomic_json(output / "report.json", report)
        atomic_json(output / "status.json", {"complete": True, "report_sha256": sha(output / "report.json")})
        return report
    except (ValueError, KeyError, FileNotFoundError) as error:
        atomic_json(output / "status.json", {"complete": False, "reason": str(error), "complete_subjects": len(reports)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--subject", type=int, choices=range(1, 11))
    scope.add_argument("--overall", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    from .assets import load_config
    config = load_config(args.config)
    if args.overall:
        overall_report(config, args.output)
    else:
        subject_report(config, args.subject, args.output)


if __name__ == "__main__":
    main()
