"""Print or execute the selected full-size sub08/seed2025 reconstruction path."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from tsgeeg.reconstruction.assets import load_config
from tsgeeg.reconstruction.generate import generation_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/reconstruction/unified.json"))
    parser.add_argument("--execute", action="store_true", help="Run real training, generation and evaluation; requires external assets and CUDA")
    args = parser.parse_args()
    config = load_config(args.config)
    root = generation_path(config["root"], "tsg_eeg_g63_main", 8, "formal", 2025)
    common = ["--config", str(args.config)]
    identity = ["--route", "tsg_eeg_g63_main", "--subject", "8", "--seed", "2025"]
    commands = [["train", *common, *identity], ["generate", *common, *identity, "--aggregation", "mean80"],
                ["evaluate", *common, "--generation-root", str(root), "--golden"]]
    for arguments in commands:
        command = [sys.executable, "-m", "tsgeeg", "reconstruction", *arguments]
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
