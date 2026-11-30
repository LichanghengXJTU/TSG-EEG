"""Plot retained grid-size results; other grids inherit the 5x5 selection."""
import argparse
from pathlib import Path

from tsgeeg.runtime.report import reference_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", default="results/per_subject_seed")
    parser.add_argument("--output", default="ablations/grid_granularity/results/grid_ablation_curves.png")
    args = parser.parse_args()
    import matplotlib.pyplot as plt
    rows = reference_tables(args.reference_dir)["grid_ablation"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.7), constrained_layout=True)
    for ax, setting in zip(axes, ("within", "loso")):
        selectors = ["strict_within", "nb_intra", "eegit_intra"] if setting == "within" else ["strict_loso", "nb_inter", "eegit_leak"]
        for selector in selectors:
            selected = sorted((r for r in rows if r["selector"] == selector), key=lambda r: int(r["grid_size"]))
            ax.plot([int(r["grid_size"]) for r in selected], [100 * r["top1"] for r in selected], marker="o", label=selector)
        ax.set(xlabel="Grid size (time windows × depths)", ylabel="Top-1 (%)", title=setting, xticks=[3, 4, 5, 6, 10])
        ax.legend(fontsize=8)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
