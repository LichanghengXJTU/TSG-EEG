"""Descriptive paired comparisons of main and common-NCE training regimes.

Loss, optimizer and precision settings may change together. This analysis is
not a single-factor loss ablation and makes no multiplicity-adjusted claims.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import t

from tsgeeg.runtime.report import read_csv


def compare(rows, subjects, aggregation, metrics):
    results = []
    for family in ("tsg_eeg", "vieeg_paper", "vieeg_release"):
        routes = [family + "_g63_" + suffix for suffix in ("main", "control")]
        subset = {(r["method"], int(r["subject"]), int(r["seed"])): r for r in rows
                  if r["aggregation"] == aggregation and r["method"] in routes}
        for metric in metrics:
            values = np.asarray([[np.mean([float(subset[(route, subject, seed)][metric])
                                           for seed in range(2025, 2030)])
                                  for subject in subjects] for route in routes])
            if not np.isfinite(values).all() or len(subjects) < 2:
                raise ValueError("Paired intervals require at least two complete finite subjects")
            delta = values[1] - values[0]
            half = t.ppf(.975, len(subjects) - 1) * delta.std(ddof=1) / np.sqrt(len(subjects))
            results.append(dict(family=family, aggregation=aggregation, metric=metric,
                                subjects=len(subjects), main_mean=values[0].mean(), common_mean=values[1].mean(),
                                mean_delta=delta.mean(), descriptive_ci95_low=delta.mean()-half,
                                descriptive_ci95_high=delta.mean()+half))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="results/per_subject_seed/reconstruction_cells.csv")
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--aggregation", choices=["mean80", "mean4", "shuffle_mean80"], default="mean80")
    parser.add_argument("--output", default="ablations/reconstruction_objectives/results/paired_regime_comparison.csv")
    args = parser.parse_args()
    if len(set(args.subjects)) != len(args.subjects):
        parser.error("Subjects must be unique")
    rows = compare(read_csv(args.input), args.subjects, args.aggregation,
                   ("clip_200way_top1", "eval_clip", "eval_ssim"))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
