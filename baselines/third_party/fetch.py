"""Fetch or verify exact upstream source revisions, without editing their code."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def verify(root, spec):
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != spec["revision"]:
        raise ValueError(f"Unexpected source revision at {root}")
    for relative, expected in spec["files"].items():
        file = root / relative
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source content differs: {root.name}/{relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=["hive", "vieeg", "eegit", "neurobridge", "all"])
    parser.add_argument("--destination", default="external/sources")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    specs = json.loads((Path(__file__).parent / "sources.json").read_text())["sources"]
    for name, spec in specs.items():
        if args.name not in (name, "all"):
            continue
        target = Path(args.destination).resolve() / name
        if not target.exists():
            if args.verify_only:
                raise FileNotFoundError(f"Missing source checkout: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "--no-checkout", spec["url"], str(target)], check=True)
            subprocess.run(["git", "-C", str(target), "checkout", "--detach", spec["revision"]], check=True)
        verify(target, spec)
        print(json.dumps({"source": name, "revision": spec["revision"], "verified": True}))


if __name__ == "__main__":
    main()
