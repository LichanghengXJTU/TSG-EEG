"""Explicit local asset manifests; no dependency on a previous experiment."""
from __future__ import annotations

from pathlib import Path
import shutil
import os
import tempfile
import numpy as np

from .io import canonical_sha, read_json, sha, tree_manifest, verify_tree
from .protocol import SCHEMA, PCA_SHA256, protocol_sha


def ids_from(path):
    value = read_json(path)
    ids = value.get("image_ids", value) if isinstance(value, dict) else value
    if not isinstance(ids, list) or len(ids) != len(set(ids)) or not all(isinstance(x, str) for x in ids):
        raise ValueError("Image IDs must be an ordered unique string list")
    return ids


def load_config(path):
    """Resolve the public path file and bind this installed scientific release."""
    from tsgeeg.runtime.paths import load_config as resolve_config, load_json
    config = resolve_config(path)
    manifest_path = config.get("asset_manifest")
    if manifest_path:
        manifest_path = Path(manifest_path)
        if not manifest_path.is_absolute():
            manifest_path = Path(path).resolve().parent / manifest_path
        config["assets"] = load_json(manifest_path, variables=config.get("_paths"))
    if "assets" not in config:
        raise ValueError("Configuration requires asset_manifest or an explicit assets object")
    for name, value in config.get("sources", {}).items():
        config[f"{name}_source"] = value
    config["schema"] = SCHEMA
    config["protocol_sha256"] = protocol_sha()
    package = Path(__file__).parent
    config["release_sha256"] = canonical_sha(tree_manifest(package, {".py"}))
    config["assets_sha256"] = canonical_sha(config["assets"])
    config["prepared_root"] = config["data_root"]
    for key in ("turbo", "clip_source", "gt_root", "development_gt", "eval_cache_json"):
        if key in config["assets"] and key not in config:
            config[key] = config["assets"][key]
    external = config["assets"].get("external", {})
    for key, asset_key in (("turbo", "turbo"), ("clip_source", "clip_source"),
                           ("gt_root", "ground_truth"), ("development_gt", "development_gt"),
                           ("eval_cache_json", "eval_cache")):
        if key not in config and asset_key in external:
            config[key] = external[asset_key]["path"]
    # Relative selected recipes are repository/config-relative, never cwd-relative.
    if config.get("selected") and not Path(config["selected"]).is_absolute():
        config["selected"] = str((Path(path).resolve().parent / config["selected"]).resolve())
    return config


def verify_external(config, names):
    """Check declared bytes before loading source, weights, or ground truth."""
    external = config["assets"].get("external", {})
    for name in names:
        if name not in external:
            raise ValueError(f"Missing declared external asset: {name}")
        item = external[name]
        path = Path(item["path"])
        if "files" in item:
            verify_tree(path, item["files"])
        elif "sha256" in item:
            if not path.is_file() or sha(path) != item["sha256"]:
                raise ValueError(f"External asset missing or changed: {name}")
        else:
            raise ValueError(f"External asset needs a SHA256 or file manifest: {name}")


def inspect(config):
    """List missing local inputs without loading weights or claiming readiness."""
    required = {"data_root": config["data_root"]}
    for key in ("hive_source", "vieeg_source", "clip_source", "turbo", "eval_cache_json", "gt_root", "development_gt"):
        if key in config:
            required[key] = config[key]
    for key, value in config["assets"].get("priors", {}).items():
        for field in ("path", "train_visual", "official_visual"):
            required[f"{key}.{field}"] = value[field]
    for key, value in config["assets"].get("external", {}).items():
        required[f"external.{key}"] = value["path"]
    for key in ("tsg_raw_path", "pca_path"):
        if key in config["assets"]:
            required[key] = config["assets"][key]
    rows = [{"asset": k, "path": str(v), "exists": Path(v).exists()} for k, v in required.items()]
    return {"all_paths_present": all(r["exists"] for r in rows), "content_verified": False, "inputs": rows}


def oracle_panel(config, prior, phase):
    if prior not in config["assets"]["priors"] or phase not in ("development", "formal"):
        raise ValueError("Unknown oracle identity")
    spec = config["assets"]["priors"][prior]
    shared = Path(config["data_root"]) / "shared"
    if phase == "development":
        ids = ids_from(shared / "train_ids.json")
        indices = read_json(shared / "split.json")["development_panel"]
        path, expected = spec["train_visual"], spec["train_visual_sha256"]
        ids = [ids[i] for i in indices]
    else:
        ids = ids_from(shared / "official_ids.json")
        indices = np.arange(200)
        path, expected = spec["official_visual"], spec["official_visual_sha256"]
    if sha(path) != expected:
        raise ValueError("Oracle visual input changed")
    values = np.load(path, mmap_mode="r", allow_pickle=False)[indices]
    rows, order = [], spec["branch_order"]
    for row in values:
        pieces = list(row) if prior.startswith("vieeg") else np.split(row, np.cumsum([spec["branch_dims"][k] for k in order])[:-1])
        rows.append(dict(zip(order, pieces)))
    return ids, rows


def checked_copy(source, target, expected=None):
    source, target = Path(source), Path(target)
    before = sha(source)
    if expected and before != expected:
        raise ValueError(f"Frozen source SHA differs: {source}")
    if target.exists():
        if sha(target) != before:
            raise ValueError(f"Existing asset differs: {target}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".asset-", dir=target.parent)
        os.close(fd)
        shutil.copyfile(source, temporary)
        if sha(temporary) != before or sha(source) != before:
            raise ValueError("Source/copy changed during asset transfer")
        os.replace(temporary, target)
    return {"sha256": before, "bytes": target.stat().st_size}



def evaluator_paths(config):
    """Return the four manifest-bound inputs consumed by the evaluator."""
    external = config["assets"]["external"]
    return {"torch_checkpoints": external["eval_weights"]["path"],
            "clip_checkpoint": external["clip_checkpoint"]["path"],
            "swav_checkpoint": external["swav_checkpoint"]["path"],
            "swav_repo": external["swav_source"]["path"]}


def validate_evaluator_cache(config):
    """Do not allow a cache map to load files outside its checked manifest."""
    cache = read_json(config["eval_cache_json"])
    for name, expected in evaluator_paths(config).items():
        if name not in cache or Path(cache[name]).resolve() != Path(expected).resolve():
            raise ValueError(f"Evaluator cache path differs from asset manifest: {name}")
    return cache


def prepare_evaluator(config):
    """Write only the local path map used by the unchanged offline evaluator."""
    from .io import write_once
    mapping = evaluator_paths(config)
    write_once(config["eval_cache_json"], mapping)
    return {"cache_json": config["eval_cache_json"], "mapping": mapping,
            "assets_verified": False, "note": "Evaluation verifies declared source and weight digests before use."}
