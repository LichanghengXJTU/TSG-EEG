"""Local scientific reconstruction entry point; no fleet or remote execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .protocol import DEV_SEEDS, EPOCHS, ROUTES, FORMAL_SEEDS


def require_cuda(device):
    import torch
    if not str(device).startswith("cuda") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Scientific reconstruction requires exactly one exposed CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Scientific reconstruction requires native BF16 support")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Raw BDF preprocessing; pass preparation flags after this command", add_help=False)
    for command in ("check-assets", "prepare-evaluator", "tune", "train", "select", "generate", "evaluate", "report"):
        p = sub.add_parser(command)
        p.add_argument("--config", type=Path, required=True)
        if command in ("tune", "train", "select", "generate"):
            p.add_argument("--route", choices=tuple(ROUTES), required=command != "generate")
            p.add_argument("--subject", type=int, choices=range(1, 11), default=8)
        if command in ("tune", "train", "generate", "evaluate"):
            p.add_argument("--device", default="cuda:0")
        if command in ("train", "generate"):
            p.add_argument("--seed", type=int, default=2025)
            p.add_argument("--phase", choices=("development", "formal"), default="formal")
            p.add_argument("--config-id", choices=("c0", "c1", "c2"))
        if command == "tune":
            p.add_argument("--dry-run", action="store_true")
        if command == "train":
            p.add_argument("--stop-after-epoch", type=int, help="Operational stop; original scheduler horizon is preserved")
        if command == "generate":
            p.add_argument("--oracle-prior", choices=("hive_h14", "hive_rn50", "vieeg_paper", "vieeg_release"))
            p.add_argument("--epoch", type=int)
            p.add_argument("--aggregation", choices=("mean80", "mean4", "shuffle_mean80"), default="mean80")
            p.add_argument("--group", type=int, choices=range(20))
            p.add_argument("--stop-after", type=int)
        if command == "evaluate":
            p.add_argument("--generation-root", type=Path, required=True)
            p.add_argument("--golden", action="store_true")
        if command == "report":
            p.add_argument("--subject", type=int, choices=range(1, 11))
    args, rest = parser.parse_known_args(argv)
    if args.command == "prepare":
        from .prepare import main as prepare
        return prepare(rest)
    if rest:
        parser.error("unrecognized arguments: " + " ".join(rest))
    if args.command == "generate" and bool(args.route) == bool(args.oracle_prior):
        parser.error("generate needs exactly one of --route or --oracle-prior")
    from .assets import load_config, inspect
    config = load_config(args.config)
    if args.command == "prepare-evaluator":
        from .assets import prepare_evaluator
        value = prepare_evaluator(config)
        print(json.dumps(value, indent=2))
        return 0
    if args.command == "check-assets":
        value = inspect(config)
        print(json.dumps(value, indent=2))
        return 0 if value["all_paths_present"] else 2
    if args.command == "tune" and args.dry_run:
        jobs = [{"route": args.route, "subject": args.subject, "config_id": c["id"], "seed": seed,
                 "training_epochs": 80, "evaluated_epochs": list(EPOCHS), "stimuli": 165, "repeats": 2}
                for c in ROUTES[args.route]["configs"] for seed in DEV_SEEDS]
        print(json.dumps({"training_jobs": jobs, "complete_candidate_evaluations": 48}, indent=2))
        return jobs
    if args.command in ("tune", "train", "generate", "evaluate"):
        require_cuda(args.device)
    if args.command == "select":
        from .selection import collect
        return collect(config, args.route, args.subject)
    if args.command in ("tune", "train"):
        from .train import run
        from .selection import collect, install_released_selection, selection_path
        if args.command == "train":
            if args.phase == "formal" and not selection_path(config, args.route, args.subject).exists():
                if not config.get("selected"):
                    raise ValueError("Formal training needs a completed local tune or explicit released selected recipe")
                install_released_selection(config, args.route, args.subject)
            return run(config, args.route, args.subject, args.phase, args.seed, args.config_id,
                       args.device, args.stop_after_epoch)
        from .generate import generate, generation_path
        from .evaluate import evaluate
        for candidate in ROUTES[args.route]["configs"]:
            for seed in DEV_SEEDS:
                run(config, args.route, args.subject, "development", seed, candidate["id"], args.device)
                for epoch in EPOCHS:
                    generate(config, args.route, args.subject, "development", seed,
                             config_id=candidate["id"], epoch=epoch, device=args.device)
                    root = generation_path(config["root"], args.route, args.subject, "development", seed, candidate["id"], epoch)
                    evaluate(config, root, args.device)
        return collect(config, args.route, args.subject)
    if args.command == "generate":
        from .generate import generate
        return generate(config, args.route, args.subject, args.phase, args.seed, config_id=args.config_id,
                        epoch=args.epoch, aggregation=args.aggregation, group=args.group,
                        device=args.device, stop_after=args.stop_after, oracle_prior=args.oracle_prior)
    if args.command == "evaluate":
        from .evaluate import evaluate
        return evaluate(config, args.generation_root, args.device, golden=args.golden)
    from .report import main as report
    arguments = ["--config", str(args.config)]
    if args.subject is not None:
        arguments += ["--subject", str(args.subject)]
    else:
        arguments += ["--overall"]
    return report(arguments)


if __name__ == "__main__":
    result = main()
    raise SystemExit(result if isinstance(result, int) else 0)
