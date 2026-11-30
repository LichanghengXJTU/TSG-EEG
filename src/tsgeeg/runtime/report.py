"""Recompute small reference tables from per-subject, per-seed numeric evidence."""
from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

RETRIEVAL_METRICS = ("top1", "top5", "top10", "mrr")
IMAGE_METRICS = tuple("eval_" + name for name in
                      ("pixcorr", "ssim", "alex2", "alex5", "inception", "clip", "effnet", "swav"))
MAIN_ROUTES = {
    "hive_h14_g63": "HIVE-H14", "hive_rn50_g63": "HIVE-RN50",
    "vieeg_paper_g63_main": "ViEEG-paper", "vieeg_release_g63_main": "ViEEG-release",
    "hive_reproduction": "HIVE-repro.†", "tsg_eeg_g63_main": "TSG-EEG (Ours)",
}


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def aggregate(rows, groups, metrics, *, complete=True, allow_missing_metrics=()):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in groups)].append(row)
    output = []
    expected = {(s, seed) for s in range(1, 11) for seed in range(2025, 2030)}
    for key, values in sorted(grouped.items()):
        identities = [(int(v["subject"]), int(v["seed"])) for v in values]
        if len(set(identities)) != len(identities):
            raise ValueError(f"Duplicate subject/seed in {key}")
        if complete and set(identities) != expected:
            raise ValueError(f"Incomplete 10-subject/5-seed coverage in {key}")
        entry = dict(zip(groups, key))
        subjects = sorted({s for s, _ in identities})
        entry.update(subjects=len(subjects), cells=len(values), complete=set(identities) == expected)
        for metric in metrics:
            missing = sum(v.get(metric) in ("", None) for v in values)
            if missing:
                if missing != len(values) or metric not in allow_missing_metrics:
                    raise ValueError(f"Incomplete metric {metric} in {key}")
                entry[metric] = None
                continue
            per_subject = []
            for subject in subjects:
                seeds = [float(v[metric]) for v in values if int(v["subject"]) == subject]
                if not all(math.isfinite(v) for v in seeds):
                    raise ValueError(f"Nonfinite {metric} in {key}")
                per_subject.append(statistics.mean(seeds))
            entry[metric] = statistics.mean(per_subject)
        output.append(entry)
    return output


def reference_tables(directory):
    directory = Path(directory)
    grid = read_csv(directory / "grid_ablation_cells.csv")
    main = read_csv(directory / "retrieval_tsg_eeg_cells.csv")
    if any(row["grid_size"] != "5" for row in main):
        raise ValueError("The main TSG-EEG retrieval reference must be 5x5")
    for row in main:
        row["method"] = "tsg_eeg_5x5"
    baselines = read_csv(directory / "retrieval_baseline_cells.csv")
    recon = [r for r in read_csv(directory / "reconstruction_cells.csv")
             if r["aggregation"] == "mean80" and r["method"] in MAIN_ROUTES]
    recon_summary = aggregate(recon, ["method"], IMAGE_METRICS)
    for row in recon_summary:
        row["label"] = MAIN_ROUTES[row["method"]]
    return {
        "retrieval": aggregate(main + baselines, ["method", "selector"], RETRIEVAL_METRICS,
                               allow_missing_metrics=("top10", "mrr")),
        "grid_ablation": aggregate(grid, ["grid_size", "selector"], RETRIEVAL_METRICS),
        "reconstruction": recon_summary,
    }


def verify_reference(directory):
    tables = reference_tables(directory)
    published = {row["Method"]: row for row in read_csv(Path(directory) / "reconstruction_mean80.csv")}
    for row in tables["reconstruction"]:
        expected = published[row["label"]]
        for metric in IMAGE_METRICS:
            if not math.isclose(row[metric], float(expected[metric]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Reference mean mismatch for {row['label']}/{metric}")
    return tables


def run(args):
    tables = verify_reference(args.reference_dir)
    if args.output:
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    print(json.dumps({"verified": True, "main_grid": 5,
                      "table_rows": {key: len(rows) for key, rows in tables.items()},
                      "meaning": "Recomputed retained numeric results; no new training or generation was performed"}, indent=2))
    return 0


def add_parser(subparsers):
    parser = subparsers.add_parser("report", help="Recompute and verify the released numeric reference tables")
    parser.add_argument("--reference-dir", default="results/per_subject_seed")
    parser.add_argument("--output", help="Directory for newly computed CSV tables")
    parser.set_defaults(func=run)
