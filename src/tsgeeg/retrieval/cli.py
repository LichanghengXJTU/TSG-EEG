"""Command-line entrypoints for local retrieval reproduction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tsgeeg.runtime.paths import load_config, relative_to_config
from .io import atomic_json
from . import runner


def read_config(path):
    config = load_config(path)
    for key in ("selection_lock", "benchmark_root", "visual_root", "visual_base_root", "checkpoint", "hf_cache", "run_root"):
        if config.get(key):
            config[key] = str(relative_to_config(config[key], config).resolve())
    return config


def dispatch(args):
    if args.action == "smoke":
        from .synthetic import smoke
        result = smoke(args.output, grid_size=args.grid_size)
    else:
        config = read_config(args.config)
        if args.action == "prepare-checkpoint":
            from .checkpoint import prepare
            if not config.get("checkpoint"):
                raise ValueError("Checkpoint preparation requires checkpoint output path")
            receipt = prepare(config["checkpoint"], cache_dir=config.get("hf_cache"), download=args.download)
            result = {key: value for key, value in receipt.items() if key != "tensors"}
            result["checkpoint"] = config["checkpoint"]
        elif args.action == "prepare":
            from . import visual, visual_bank
            required = ("benchmark_root", "visual_base_root", "visual_root", "checkpoint")
            for key in required:
                if not config.get(key):
                    raise ValueError(f"Visual preparation requires {key}")
            if not Path(config["benchmark_root"]).is_dir() or not Path(config["checkpoint"]).is_file():
                raise FileNotFoundError("Prepare canonical EEG/image metadata and the pinned CLIP vision checkpoint first")
            visual.prepare(config["benchmark_root"], config["visual_base_root"],
                           checkpoint=config["checkpoint"], device=config.get("device", "cuda"),
                           batch_size=config.get("batch_size", 32), scope="all",
                           metadata_subject=config.get("metadata_subject"))
            result = visual_bank.prepare(config["benchmark_root"], config["visual_base_root"],
                                         config["visual_root"], checkpoint=config["checkpoint"],
                                         device=config.get("device", "cuda"),
                                         batch_size=config.get("batch_size", 32), scope="all",
                                         grid_sizes=config.get("grid_sizes", [5]),
                                         metadata_subject=config.get("metadata_subject"))
        else:
            manifest = runner.build_plan(config)
            if args.action == "plan":
                if args.output:
                    atomic_json(args.output, manifest)
                result = {"phase": manifest["phase"], "grid_size": manifest["grid_spec"]["grid_size"],
                          "task_count": manifest["task_count"], "task_counts": manifest["task_counts"],
                          "cell_count": manifest.get("cell_count"), "manifest_sha256": manifest["content_sha256"],
                          "full_epoch_budgets": manifest["data_contract"]["epochs"],
                          "manifest_output": args.output}
            else:
                if args.action == "tune" and manifest["phase"] not in {"development", "official_hpo"}:
                    raise ValueError("tune requires development or explicitly nonblind official_hpo configuration")
                if args.action == "train" and manifest["phase"] != "formal":
                    raise ValueError("train uses a selected formal configuration; use tune for parameter selection")
                mode = "train" if args.action == "train" else "evaluate" if args.action == "evaluate" else "all"
                result = runner.run(manifest, config, max_tasks=args.max_tasks, mode=mode)
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


def add_parser(subparsers):
    parser = subparsers.add_parser("retrieval", help="Prepare, tune, train and evaluate TSG-EEG retrieval locally")
    commands = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("prepare-checkpoint", "Extract unchanged visual weights from the pinned public CLIP checkpoint"),
                              ("prepare", "Build the pinned five-depth and grid visual banks"),
                              ("plan", "Inspect the complete scientific dependency graph"),
                              ("run", "Run or resume a local dependency graph"),
                              ("tune", "Run full nested development HPO or explicit nonblind HPO"),
                              ("train", "Train all selected formal model dependencies"),
                              ("evaluate", "Evaluate existing trained checkpoints and select declared readouts")):
        command = commands.add_parser(action, help=help_text)
        command.add_argument("--config", required=True)
        if action == "prepare-checkpoint":
            command.add_argument("--download", action="store_true", help="Allow downloading the fixed HF revision (default: local cache only)")
        if action == "plan":
            command.add_argument("--output", help="Optionally save the sealed manifest")
        if action in {"run", "tune", "train", "evaluate"}:
            command.add_argument("--max-tasks", type=int, help="Stop after this many new complete tasks without shortening training")
        command.set_defaults(func=dispatch)
    smoke = commands.add_parser("smoke", help="Synthetic CPU A/B/C and 200-way evaluation; no empirical claims")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--grid-size", type=int, choices=(3, 4, 5, 6, 10), default=5)
    smoke.set_defaults(func=dispatch)
    return parser


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_parser(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
