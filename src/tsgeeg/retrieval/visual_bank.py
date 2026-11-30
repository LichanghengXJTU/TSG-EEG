"""Build isolated grid banks while retaining every reference block value exactly.

``prepare`` extracts only blocks 3/9/14/20/28 from the pinned visual tower.
The existing five raw banks, PCA statistics and targets are read-only inputs.
Each new block is fitted once per scope with its fixed block seed, then reused
by every grid. ``verify`` is read-only and checks the full published closure.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch

from . import visual
from .data import BLOCKS, CELL_VISUAL_SCHEMA, concept_split, validate_visual_manifest
from tsgeeg.models.grid import BLOCK_PCA_SEEDS, GRID_SIZES, grid_for
from .io import atomic_json, digest, file_hash

ADDED_BLOCKS = (3, 9, 14, 20, 28)


def isolated_output(output_root, *inputs):
    root = Path(output_root).resolve()
    for value in inputs:
        source = Path(value).resolve()
        if root == source or root.is_relative_to(source) or source.is_relative_to(root):
            raise ValueError("Visual output must be an independent tree, not an input or its ancestor")
    return root


def _json(path):
    return json.loads(Path(path).read_text())


def _no_output_symlinks(root):
    root = Path(root)
    if root.is_symlink() or any(path.is_symlink() for path in root.rglob("*")):
        raise ValueError("Writable visual output cannot contain symlinks")


def _copy_exact(source, target, expected=None):
    source, target = Path(source), Path(target)
    identity = file_hash(source)
    if expected is not None and identity != expected:
        raise ValueError(f"Source SHA differs: {source}")
    if target.exists():
        if target.is_symlink() or file_hash(target) != identity:
            raise ValueError(f"Published asset changed: {target}")
        return identity
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".partial")
    if temporary.is_symlink():
        raise ValueError("Refuse a symlink staging file")
    shutil.copyfile(source, temporary)
    if file_hash(temporary) != identity or file_hash(source) != identity:
        raise ValueError("Source changed during copy")
    os.replace(temporary, target)
    return identity


def _array(path, shape=None):
    result = np.load(path, mmap_mode="r", allow_pickle=False)
    if result.dtype != np.float32 or (shape is not None and tuple(result.shape) != tuple(shape)):
        raise ValueError(f"Wrong visual array shape/dtype: {path}")
    return result


def _source_bank(root, manifest, filename):
    path = Path(root) / filename
    if file_hash(path) != manifest["files"][filename]:
        raise ValueError(f"Reference bank SHA mismatch: {filename}")
    return _array(path)


def build_added_scope(raw, inventory, output_root, scope, *, raw_sha256):
    """One independently seeded PCA per new block; no official fit rows."""
    output_root = Path(output_root)
    _no_output_symlinks(output_root)
    fit, _, _ = concept_split(inventory["concept_ids"])
    if scope == "refit":
        fit = np.arange(len(inventory["image_ids"]))
    elif scope != "development":
        raise ValueError("Unknown PCA scope")
    fit_ids = [inventory["image_ids"][int(i)] for i in fit]
    bank_name = "development.npy" if scope == "development" else "train.npy"
    pca_name = f"pca_{scope}.npz"
    definition = {"scope": scope, "blocks": list(ADDED_BLOCKS), "raw_sha256": raw_sha256,
                  "output_dim": visual.TARGET_DIM, "fit_image_count": len(fit_ids),
                  "fit_image_ids_sha256": digest(fit_ids),
                  "block_seeds": {str(b): BLOCK_PCA_SEEDS[b] for b in ADDED_BLOCKS},
                  "oversampling": visual.PCA_OVERSAMPLING,
                  "power_iterations": visual.PCA_POWER_ITERATIONS,
                  "whitening": False, "l2_normalized": True}
    receipt_path = output_root / f"{scope}.json"
    if receipt_path.exists():
        record = _json(receipt_path)
        if record["definition_sha256"] != digest(definition):
            raise ValueError("Added block PCA fitting identity changed")
        for key in ("bank", "pca"):
            if file_hash(output_root / record[key + "_file"]) != record[key + "_sha256"]:
                raise ValueError("Published added PCA/bank changed")
        return record
    output_root.mkdir(parents=True, exist_ok=True)
    partial = output_root / (bank_name + ".partial")
    bank = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                    shape=(len(raw), len(ADDED_BLOCKS), visual.TARGET_DIM))
    means, components, singular = [], [], []
    for index, block in enumerate(ADDED_BLOCKS):
        visual._event("added_pca_start", scope=scope, block=block)
        mean, basis, values = visual.fit_pca_level(raw[fit, index], output_dim=visual.TARGET_DIM,
                                                  seed=BLOCK_PCA_SEEDS[block])
        bank[:, index] = visual.transform_pca_level(raw[:, index], mean, basis)
        bank.flush()
        means.append(mean); components.append(basis); singular.append(values)
    pca_temp = output_root / (pca_name + ".partial")
    with pca_temp.open("wb") as stream:
        np.savez(stream, means=np.stack(means), components=np.stack(components),
                 singular_values=np.stack(singular), blocks=np.asarray(ADDED_BLOCKS),
                 fit_image_ids=np.asarray(fit_ids), definition_json=np.asarray(json.dumps(definition, sort_keys=True)))
    del bank
    os.replace(partial, output_root / bank_name)
    os.replace(pca_temp, output_root / pca_name)
    record = {**definition, "definition_sha256": digest(definition), "bank_file": bank_name,
              "pca_file": pca_name, "bank_sha256": file_hash(output_root / bank_name),
              "pca_sha256": file_hash(output_root / pca_name)}
    atomic_json(receipt_path, record)
    return record


def _publish_columns(path, blocks, old_array, added_array):
    """Column selection only: no floating point arithmetic on reference targets."""
    shape = (len(old_array), len(blocks), old_array.shape[-1])
    existing = path.exists()
    if existing and path.is_symlink():
        raise ValueError("Grid bank must not overwrite an input symlink")
    target = _array(path, shape) if existing else np.lib.format.open_memmap(
        path.with_name(path.name + ".partial"), mode="w+", dtype=np.float32, shape=shape)
    for destination, block in enumerate(blocks):
        source = old_array[:, BLOCKS.index(block)] if block in BLOCKS else added_array[:, ADDED_BLOCKS.index(block)]
        if existing:
            if not np.array_equal(target[:, destination], source):
                raise ValueError("Existing grid bank differs from its block source")
        else:
            target[:, destination] = source
    if not existing:
        target.flush(); del target
        os.replace(path.with_name(path.name + ".partial"), path)
    return file_hash(path)


def assemble_grids(reference_root, added_root, output_root, inventory, scopes, *, grid_sizes=GRID_SIZES):
    """Publish grid-N folders without re-estimating any existing PCA basis."""
    reference_root, added_root, output_root = map(Path, (reference_root, added_root, output_root))
    isolated_output(output_root, reference_root)
    _no_output_symlinks(output_root)
    reference = _json(reference_root / "manifest.json")
    old_sha = file_hash(reference_root / "manifest.json")
    source_arrays = {}
    for scope in scopes:
        validate_visual_manifest(reference, inventory["image_ids"], inventory["concept_ids"], development=scope == "development")
        filename = "development.npy" if scope == "development" else "train.npy"
        source_arrays[filename] = _source_bank(reference_root, reference, filename)
    if "refit" in scopes:
        source_arrays["official.npy"] = _source_bank(reference_root, reference, "official.npy")
    manifests = {}
    for size in grid_sizes:
        grid = grid_for(size)
        root = output_root / f"grid-{size}"
        if root.is_symlink():
            raise ValueError("Refuse a symlink grid output")
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "manifest.json"
        manifest = _json(manifest_path) if manifest_path.exists() else {
            "schema_version": CELL_VISUAL_SCHEMA, "grid_size": size, "grid_identity": grid.identity,
            "blocks": list(grid.clip_layers), "target_dim": visual.TARGET_DIM,
            "train_image_ids_sha256": reference["train_image_ids_sha256"],
            "concept_ids_sha256": reference["concept_ids_sha256"], "scopes": {}, "files": {},
            "reference_manifest_sha256": old_sha, "visual_identity": reference["visual_identity"],
            "block_seeds": {str(b): BLOCK_PCA_SEEDS[b] for b in grid.clip_layers}}
        if (manifest.get("reference_manifest_sha256") != old_sha
                or manifest.get("grid_identity") != grid.identity):
            raise ValueError("Existing grid bank source/grid identity differs")
        for scope in scopes:
            filename = "development.npy" if scope == "development" else "train.npy"
            original = reference["scopes"][scope]
            old_pca = reference_root / original["pca_file"]
            if file_hash(old_pca) != original["pca_sha256"]:
                raise ValueError("Reference PCA SHA mismatch")
            pca_path = root / f"pca_{scope}.npz"
            if size == 5:
                pca_sha = _copy_exact(old_pca, pca_path, original["pca_sha256"])
                bank_sha = _copy_exact(reference_root / filename, root / filename, reference["files"][filename])
            else:
                need_added = any(block not in BLOCKS for block in grid.clip_layers)
                added = _array(added_root / filename) if need_added else None
                if need_added:
                    added_record = _json(added_root / f"{scope}.json")
                    if (file_hash(added_root / filename) != added_record["bank_sha256"]
                            or file_hash(added_root / added_record["pca_file"]) != added_record["pca_sha256"]):
                        raise ValueError("Added block source differs")
                bank_sha = _publish_columns(root / filename, grid.clip_layers, source_arrays[filename], added)
                with np.load(old_pca, allow_pickle=False) as old:
                    new = np.load(added_root / f"pca_{scope}.npz", allow_pickle=False) if need_added else None
                    try:
                        values = {key: np.stack([old[key][BLOCKS.index(b)] if b in BLOCKS
                                  else new[key][ADDED_BLOCKS.index(b)] for b in grid.clip_layers])
                                  for key in ("means", "components", "singular_values")}
                        values.update(blocks=np.asarray(grid.clip_layers), fit_image_ids=old["fit_image_ids"],
                                      definition_json=np.asarray(json.dumps({"scope": scope, "grid": grid.identity,
                                          "reference_pca_sha256": original["pca_sha256"]}, sort_keys=True)))
                        if pca_path.exists():
                            with np.load(pca_path, allow_pickle=False) as present:
                                if set(present.files) != set(values) or any(not np.array_equal(present[k], v) for k, v in values.items()):
                                    raise ValueError("Published grid PCA differs")
                        else:
                            temporary = pca_path.with_name(pca_path.name + ".partial")
                            with temporary.open("wb") as stream: np.savez(stream, **values)
                            os.replace(temporary, pca_path)
                    finally:
                        if new is not None: new.close()
                pca_sha = file_hash(pca_path)
            record = {"scope": scope, "fit_image_count": original["fit_image_count"],
                      "fit_image_ids_sha256": original["fit_image_ids_sha256"],
                      "pca_file": pca_path.name, "pca_sha256": pca_sha,
                      "bank_file": filename, "bank_sha256": bank_sha}
            manifest["scopes"][scope] = record
            manifest["files"].update({filename: bank_sha, pca_path.name: pca_sha})
        for name in ("train_ids.txt", "official_ids.txt"):
            if name == "official_ids.txt" and "refit" not in scopes: continue
            manifest["files"][name] = _copy_exact(reference_root / name, root / name, reference["files"][name])
        if "refit" in scopes:
            if size == 5:
                identity = _copy_exact(reference_root / "official.npy", root / "official.npy", reference["files"]["official.npy"])
            else:
                added = _array(added_root / "official.npy") if any(b not in BLOCKS for b in grid.clip_layers) else None
                if added is not None:
                    record = _json(added_root / "official.json")
                    if (file_hash(added_root / "official.npy") != record["bank_sha256"]
                            or record["pca_sha256"] != _json(added_root / "refit.json")["pca_sha256"]):
                        raise ValueError("Added official bank/PCA binding differs")
                identity = _publish_columns(root / "official.npy", grid.clip_layers, source_arrays["official.npy"], added)
            manifest.update(official_image_ids_sha256=reference["official_image_ids_sha256"],
                            official_pca_sha256=manifest["scopes"]["refit"]["pca_sha256"])
            manifest["files"]["official.npy"] = identity
        atomic_json(manifest_path, manifest)
        manifests[str(size)] = file_hash(manifest_path)
    return manifests


def prepare(benchmark_root, reference_root, output_root, *, checkpoint=None, device="cuda:0", batch_size=32,
            scope="development", grid_sizes=GRID_SIZES, metadata_subject=None):
    import fcntl
    root = isolated_output(output_root, benchmark_root, reference_root)
    if scope not in {"development", "refit", "all"} or batch_size < 1:
        raise ValueError("Invalid scope or extraction batch size")
    grid_sizes = tuple(grid_for(size).grid_size for size in grid_sizes)
    root.mkdir(parents=True, exist_ok=True)
    _no_output_symlinks(root)
    lock = (root / ".prepare.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        reference_root = Path(reference_root).resolve()
        reference = _json(reference_root / "manifest.json")
        training = visual.image_inventory(benchmark_root, "train", metadata_subject=metadata_subject)
        scopes = ("development", "refit") if scope == "all" else (scope,)
        for phase in scopes:
            validate_visual_manifest(reference, training["image_ids"], training["concept_ids"], development=phase == "development")
        raw_path = reference_root / "raw/training.npy"
        raw_record = _json(reference_root / "raw/training.json")
        if (file_hash(raw_path) != reference["raw_training_sha256"]
                or raw_record["sha256"] != reference["raw_training_sha256"]
                or raw_record["image_inventory_sha256"] != training["image_inventory_sha256"]):
            raise ValueError("Reference raw/image source identity changed")
        checkpoint = Path(checkpoint) if checkpoint else Path(benchmark_root) / "assets/models/clip-h14/visual.pt"
        if file_hash(checkpoint) != reference["visual_identity"]["checkpoint_sha256"]:
            raise ValueError("New blocks must use the exact reference CLIP checkpoint")
        added = root / "added"
        needs_added = any(any(b not in BLOCKS for b in grid_for(size).clip_layers) for size in grid_sizes)
        if needs_added:
            if raw_record.get("compute_dtype") != ("bfloat16" if str(device).startswith("cuda") else "float32"):
                raise ValueError("New raw extraction must preserve the reference compute precision")
            tower, preprocess, identity = visual.load_visual_tower(checkpoint, device)
            if {k:v for k,v in identity.items() if k != "blocks"} != {k:v for k,v in reference["visual_identity"].items() if k != "blocks"}:
                raise ValueError("CLIP preprocessing/version differs from the reference bank")
            raw, record = visual.extract_raw(training, added, "training", tower, preprocess, identity,
                                             device=device, batch_size=batch_size, blocks=ADDED_BLOCKS)
            official_raw = None
            if "refit" in scopes:
                official = visual.image_inventory(benchmark_root, "official", metadata_subject=metadata_subject)
                if digest(list(official["image_ids"])) != reference["official_image_ids_sha256"]:
                    raise ValueError("Official image order differs from reference")
                official_raw, official_record = visual.extract_raw(official, added, "official", tower, preprocess, identity,
                                                     device=device, batch_size=batch_size, blocks=ADDED_BLOCKS)
            del tower; gc.collect()
            if str(device).startswith("cuda"): torch.cuda.empty_cache()
            for phase in scopes:
                build_added_scope(raw, training, added, phase, raw_sha256=record["sha256"])
            if official_raw is not None:
                refit = _json(added / "refit.json")
                with np.load(added / refit["pca_file"], allow_pickle=False) as pca:
                    out = np.stack([visual.transform_pca_level(official_raw[:, i], pca["means"][i], pca["components"][i])
                                    for i in range(len(ADDED_BLOCKS))], axis=1)
                path = added / "official.npy"
                if path.exists():
                    if not np.array_equal(_array(path), out): raise ValueError("Added official targets changed")
                else:
                    with (added / "official.partial").open("wb") as stream: np.save(stream, out, allow_pickle=False)
                    os.replace(added / "official.partial", path)
                atomic_json(added / "official.json", {"bank_sha256": file_hash(path),
                    "pca_sha256": refit["pca_sha256"], "raw_sha256": official_record["sha256"],
                    "image_ids_sha256": digest(list(official["image_ids"]))})
        grids = assemble_grids(reference_root, added, root, training, scopes, grid_sizes=grid_sizes)
        previous = _json(root / "bank_manifest.json") if (root / "bank_manifest.json").exists() else {}
        manifest = {"schema_version": "tsg-eeg-cell-visual-collection-v1", "grid_manifests": {**previous.get("grid_manifests", {}), **grids},
                    "reference_root": str(reference_root), "reference_manifest_sha256": file_hash(reference_root / "manifest.json"),
                    "reference_raw_training_sha256": raw_record["sha256"],
                    "training_inventory_sha256": training["image_inventory_sha256"],
                    "added_files": {str(p.relative_to(root)): file_hash(p) for p in added.rglob("*")
                                    if p.is_file() and ".partial" not in p.name and ".progress" not in p.name},
                    "block_seeds": {str(k):v for k,v in BLOCK_PCA_SEEDS.items()}}
        atomic_json(root / "bank_manifest.json", manifest)
        return verify(root)
    finally:
        lock.close()


def verify(output_root):
    root = Path(output_root)
    collection = _json(root / "bank_manifest.json")
    for name, expected in collection.get("added_files", {}).items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or file_hash(root / path) != expected:
            raise ValueError("Added visual source artifact SHA mismatch")
    checked = {}
    for size, expected in collection["grid_manifests"].items():
        directory = root / f"grid-{int(size)}"
        if file_hash(directory / "manifest.json") != expected:
            raise ValueError("Grid manifest SHA differs from collection")
        manifest = _json(directory / "manifest.json")
        if manifest["grid_identity"] != grid_for(int(size)).identity:
            raise ValueError("Grid geometry differs")
        for name, sha in manifest["files"].items():
            if Path(name).name != name or file_hash(directory / name) != sha:
                raise ValueError("Published grid artifact SHA mismatch")
        checked[size] = {"files": len(manifest["files"]), "scopes": sorted(manifest["scopes"]), "manifest_sha256": expected}
    return {"complete": True, "grids": checked, "reference_values": "copied unchanged; existing PCA never refitted"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "verify"))
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--benchmark-root")
    parser.add_argument("--reference-root")
    parser.add_argument("--checkpoint")
    parser.add_argument("--metadata-subject", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--scope", choices=("development", "refit", "all"), default="development")
    parser.add_argument("--grids", nargs="+", type=int, choices=GRID_SIZES, default=list(GRID_SIZES))
    args = parser.parse_args()
    if args.command == "verify":
        result = verify(args.output_root)
    else:
        if not args.benchmark_root or not args.reference_root:
            parser.error("prepare requires --benchmark-root and --reference-root")
        result = prepare(args.benchmark_root, args.reference_root, args.output_root, checkpoint=args.checkpoint,
                         device=args.device, batch_size=args.batch_size, scope=args.scope, grid_sizes=args.grids,
                         metadata_subject=args.metadata_subject)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
