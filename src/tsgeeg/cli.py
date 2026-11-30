"""Public local command line for TSG-EEG EEG experiments."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        # Reconstruction has a self-contained parser and lazy GPU imports.
        if argv and argv[0] == "reconstruction":
            from .reconstruction.runner import main as reconstruction
            result = reconstruction(argv[1:])
            if isinstance(result, dict) and len(argv) > 1 and argv[1] not in ("check-assets", "tune"):
                print(json.dumps(result, indent=2, default=str))
            return result if isinstance(result, int) else 0
        from . import __version__
        from .runtime import assets, report
        from .data import cli as data_cli
        from .retrieval import cli as retrieval_cli
        from .baselines import cli as baseline_cli
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--version", action="version", version=__version__)
        commands = parser.add_subparsers(dest="command", required=True)
        data_cli.add_parser(commands)
        retrieval_cli.add_parser(commands)
        baseline_cli.add_parser(commands)
        assets.add_parser(commands)
        report.add_parser(commands)
        commands.add_parser("reconstruction", help="Train, validate, generate and evaluate reconstruction")
        visual = commands.add_parser("visual", help="Prepare TSG-EEG multi-depth visual features and PCA")
        prepare = visual.add_subparsers(dest="action", required=True).add_parser("prepare")
        prepare.add_argument("--config", default="configs/retrieval/prepare_visual.json")
        prepare.set_defaults(func=retrieval_cli.dispatch)
        args = parser.parse_args(argv)
        result = args.func(args)
        if args.command in ("data", "baseline"):
            print(json.dumps(result, indent=2, default=str))
        return result if isinstance(result, int) else 0
    except (FileNotFoundError, ValueError, RuntimeError, ImportError) as error:
        print(f"tsgeeg: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
