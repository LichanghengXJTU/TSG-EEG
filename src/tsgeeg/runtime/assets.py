"""Check required external assets without downloading or substituting them."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from pathlib import Path

from .paths import load_json, load_paths


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_assets(manifest, *, group=None, quick=False):
    records = []
    for asset in manifest["assets"]:
        if group and group not in asset.get("groups", []):
            continue
        path = Path(asset["path"])
        record = {"id": asset["id"], "path": str(path), "status": "ok"}
        if not path.exists():
            record.update(status="missing", preparation=asset.get("preparation", "Provide the declared asset"))
        elif asset["kind"] == "directory" and not path.is_dir():
            record.update(status="invalid", reason="Expected a directory")
        elif asset["kind"] == "file" and not path.is_file():
            record.update(status="invalid", reason="Expected a file")
        elif not quick:
            try:
                if asset.get("sha256") and sha256(path) != asset["sha256"]:
                    raise ValueError("SHA256 mismatch")
                if asset.get("tensor_manifest_sha256"):
                    # torch.save container bytes can differ while every tensor is identical.
                    if sha256(path) != asset.get("reference_sha256"):
                        import torch
                        from tsgeeg.retrieval.checkpoint import tensor_manifest
                        from tsgeeg.retrieval.io import digest
                        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                        if digest(tensor_manifest(state)) != asset["tensor_manifest_sha256"]:
                            raise ValueError("Visual checkpoint tensor identity mismatch")
                for relative, expected in asset.get("files", {}).items():
                    child = path / relative
                    if not child.is_file():
                        raise ValueError(f"Missing component: {relative}")
                    digest = expected if isinstance(expected, str) else expected["sha256"]
                    if sha256(child) != digest:
                        raise ValueError(f"SHA256 mismatch: {relative}")
                if asset.get("shape"):
                    import numpy as np
                    array = np.load(path, mmap_mode="r", allow_pickle=False)
                    if list(array.shape) != asset["shape"] or str(array.dtype) != asset.get("dtype", "float32"):
                        raise ValueError(f"Array shape/dtype mismatch: {array.shape}/{array.dtype}")
            except (OSError, ValueError, KeyError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
                record.update(status="invalid", reason=str(error))
        records.append(record)
    return {"ok": bool(records) and all(r["status"] == "ok" for r in records),
            "verification": "existence_only" if quick else "declared_content_and_shape",
            "checked": len(records), "missing": sum(r["status"] == "missing" for r in records),
            "invalid": sum(r["status"] == "invalid" for r in records), "assets": records}


def run(args):
    variables = load_paths(args.paths)
    result = check_assets(load_json(args.manifest, variables), group=args.group, quick=args.quick)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 2


def add_parser(subparsers):
    parser = subparsers.add_parser("assets", help="Validate external data, weights and source assets")
    actions = parser.add_subparsers(dest="assets_action", required=True)
    check = actions.add_parser("check", help="Report missing assets and verify recorded identities")
    check.add_argument("--manifest", default="assets/manifest.json")
    check.add_argument("--paths", default=os.environ.get("TSGEEG_PATHS_FILE", "configs/paths.example.json"))
    check.add_argument("--group", choices=["retrieval", "baseline", "reconstruction", "hive_reproduction"])
    check.add_argument("--quick", action="store_true", help="Only check existence; do not claim content verification")
    check.set_defaults(func=run)
