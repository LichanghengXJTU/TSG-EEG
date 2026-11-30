"""Build versioned five-depth CLIP banks from the existing pinned visual tower.

No network access or pretrained download is used.  Only the requested output
directory is written.  Raw extraction is resumable; each PCA scope uses exact
canonical image IDs and is shared by every subject fold in that scope.

Usage: python -m tsgeeg.retrieval.visual prepare --benchmark-root ROOT --output-root OUT
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import (BLOCKS, N_TRAIN_IMAGES, N_OFFICIAL_IMAGES, VISUAL_SCHEMA,
                   concept_split)
from .io import atomic_json, digest, file_hash

MODEL_ID = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
MODEL_REVISION = "1c2b8495b28150b8a4922ee1c8edee224c284c0c"
HIDDEN_SIZE, RAW_DIM, TARGET_DIM = 1280, 20480, 256
PCA_SEED, PCA_OVERSAMPLING, PCA_POWER_ITERATIONS = 2025, 16, 1
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def _event(event, **values):
    print(json.dumps({"event": event, "time": time.time(), **values}, sort_keys=True), flush=True)


def _metadata_rows(root, partition, metadata_subject=None):
    prepared = sorted((root / "data/processed").glob(f"sub-[0-9][0-9]/{partition}_items.tsv"))
    if not prepared:
        raise FileNotFoundError(f"No prepared subject has {partition}_items.tsv; run data prepare first")
    if metadata_subject is None:
        chosen = prepared[0]
    else:
        if type(metadata_subject) is not int or not 1 <= metadata_subject <= 10:
            raise ValueError("metadata_subject must be an integer from 1 to 10")
        chosen = root / f"data/processed/sub-{metadata_subject:02d}/{partition}_items.tsv"
        if chosen not in prepared:
            raise FileNotFoundError(f"Requested metadata subject is not prepared: sub-{metadata_subject:02d}")
    tables = {}
    for path in prepared:
        with path.open() as stream:
            tables[path] = list(csv.DictReader(stream, delimiter="\t"))
    def scientific_order(rows):
        return [(row["image_id"], int(row["concept_id"]), row["image_path"]) for row in rows]
    expected = scientific_order(tables[chosen])
    for path, rows in tables.items():
        if scientific_order(rows) != expected:
            raise ValueError(f"Prepared subjects have different {partition} image IDs/order/concepts/paths: "
                             f"{chosen.parent.name} and {path.parent.name}")
    return chosen, tables[chosen]


def image_inventory(benchmark_root, partition="train", *, hash_images=True, metadata_subject=None):
    root = Path(benchmark_root).resolve()
    if partition not in {"train", "official"}:
        raise ValueError("partition must be train or official")
    metadata, rows = _metadata_rows(root, partition, metadata_subject)
    expected = N_TRAIN_IMAGES if partition == "train" else N_OFFICIAL_IMAGES
    ids = tuple(row["image_id"] for row in rows)
    concepts = np.asarray([int(row["concept_id"]) for row in rows], dtype=np.int64)
    if len(rows) != expected or len(set(ids)) != expected:
        raise ValueError(f"{partition}: expected {expected} unique metadata images")
    if partition == "train":
        concept_split(concepts)  # validates exact concept multiplicities
    stimuli = root / "data/raw/nm000232/stimuli"
    prefix = "training_images" if partition == "train" else "test_images"
    paths, records = [], []
    for image_id, row in zip(ids, rows):
        relative = Path(row["image_path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != prefix:
            raise ValueError(f"Unexpected image path: {relative}")
        path = stimuli / relative
        if path.stem != image_id or not path.is_file():
            raise ValueError(f"Image ID/path missing or mismatched: {image_id}: {path}")
        paths.append(path)
        record = {"image_id": image_id, "relative_path": str(relative), "bytes": path.stat().st_size}
        if hash_images:
            record["sha256"] = file_hash(path)
        records.append(record)
    # A second inventory catches unnoticed duplicates or extra stimulus images.
    discovered = {p.resolve() for p in (stimuli / prefix).rglob("*")
                  if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if discovered != {p.resolve() for p in paths}:
        raise ValueError(f"{partition} metadata and RGB directory are not one-to-one")
    return {"image_ids": ids, "concept_ids": concepts, "paths": paths,
            "metadata_sha256": file_hash(metadata), "metadata_subject": int(metadata.parent.name[-2:]), "images": records,
            "image_inventory_sha256": digest(records)}


def pool_patch_tokens(tokens, *, hidden_size=HIDDEN_SIZE):
    """Pool post-block/pre-ln_post tokens, excluding CLS, in row/column/D order."""
    if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (257, hidden_size):
        raise ValueError(f"Expected [B,257,{hidden_size}] post-block hidden states")
    patches = tokens[:, 1:].reshape(tokens.shape[0], 16, 16, hidden_size).permute(0, 3, 1, 2)
    pooled = F.adaptive_avg_pool2d(patches, (4, 4))
    return pooled.permute(0, 2, 3, 1).contiguous().reshape(tokens.shape[0], 16 * hidden_size)


def extract_tower_blocks(tower, pixels, blocks=BLOCKS):
    """One visual forward, selecting actual one-based residual block outputs."""
    if tuple(blocks) != tuple(sorted(set(blocks))) or not blocks or blocks[0] < 1:
        raise ValueError("Blocks must be unique increasing one-based indices")
    if len(tower.transformer.resblocks) < blocks[-1]:
        raise ValueError("Requested visual block is absent")
    value = tower._embeds(pixels)
    batch_first = bool(tower.transformer.batch_first)
    if not batch_first:
        value = value.transpose(0, 1).contiguous()
    outputs = []
    for index, block in enumerate(tower.transformer.resblocks, 1):
        value = block(value)
        if index in blocks:
            tokens = value if batch_first else value.transpose(0, 1)
            outputs.append(pool_patch_tokens(tokens, hidden_size=tokens.shape[-1]))
        if index == blocks[-1]:
            break
    return torch.stack(outputs, dim=1)


def load_visual_tower(checkpoint, device="cuda:0"):
    import open_clip
    from open_clip.transformer import VisionTransformer
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    configuration = open_clip.get_model_config("ViT-H-14")
    vision = configuration["vision_cfg"]
    if {k: vision[k] for k in ("image_size", "patch_size", "width", "layers", "head_width")} != {
            "image_size": 224, "patch_size": 14, "width": 1280, "layers": 32, "head_width": 80}:
        raise ValueError("Installed OpenCLIP H/14 architecture has drifted")
    pretrained = open_clip.get_pretrained_cfg("ViT-H-14", "laion2b_s32b_b79k")
    if tuple(pretrained["mean"]) != MEAN or tuple(pretrained["std"]) != STD:
        raise ValueError("Pinned CLIP image normalization has drifted")
    # Construct only the vision tower: no unused text weights or network IO.
    tower = VisionTransformer(image_size=224, patch_size=14, width=1280, layers=32,
                             heads=16, mlp_ratio=4.0, output_dim=1024)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state or any(not key.startswith("visual.") for key in state):
        raise ValueError("Expected the existing visual-only OpenCLIP checkpoint")
    tower.load_state_dict({key.removeprefix("visual."): value for key, value in state.items()}, strict=True)
    del state
    tower.requires_grad_(False).eval().to(device)
    preprocess = open_clip.image_transform(224, is_train=False, mean=MEAN, std=STD,
                                          resize_mode="shortest", interpolation="bicubic")
    identity = {"model_id": MODEL_ID, "pinned_source_revision": MODEL_REVISION,
                "checkpoint_sha256": file_hash(checkpoint), "open_clip_version": open_clip.__version__,
                "model_configuration": configuration, "image_size": 224,
                "preprocess": {"mean": list(MEAN), "std": list(STD), "resize_mode": "shortest", "interpolation": "bicubic"},
                "blocks": list(BLOCKS), "cls_excluded": True, "post_ln_excluded": True,
                "pool_grid": [4, 4], "flatten_order": "pooled_row,pooled_column,hidden_unit"}
    return tower, preprocess, identity


def _image_batch(paths, preprocess, device):
    from PIL import Image, ImageOps
    images = []
    for path in paths:
        with Image.open(path) as opened:
            images.append(preprocess(ImageOps.exif_transpose(opened).convert("RGB")))
    return torch.stack(images).to(device=device)


def _forward(tower, pixels, blocks=None):
    blocks = BLOCKS if blocks is None else tuple(blocks)
    enabled = pixels.device.type == "cuda"
    with torch.inference_mode(), torch.autocast(device_type=pixels.device.type, dtype=torch.bfloat16, enabled=enabled):
        raw = extract_tower_blocks(tower, pixels, blocks=blocks).float()
    if tuple(raw.shape[1:]) != (len(blocks), RAW_DIM) or not bool(torch.isfinite(raw).all()):
        raise ValueError("Nonfinite or malformed raw block features")
    return raw.cpu().numpy()


def extract_raw(inventory, output_root, name, tower, preprocess, identity, *, device, batch_size=32, blocks=None):
    output_root = Path(output_root)
    raw_root = output_root / "raw"
    raw_root.mkdir(parents=True, exist_ok=True)
    final = raw_root / f"{name}.npy"
    receipt = raw_root / f"{name}.json"
    partial = raw_root / f"{name}.partial.npy"
    progress = raw_root / f"{name}.progress.json"
    chosen_blocks = BLOCKS if blocks is None else tuple(blocks)
    if blocks is not None:
        identity = {**identity, "blocks": list(chosen_blocks)}
    definition = {"visual_identity": identity, "image_inventory_sha256": inventory["image_inventory_sha256"],
                  "image_ids_sha256": digest(list(inventory["image_ids"])),
                  "compute_dtype": "bfloat16" if str(device).startswith("cuda") else "float32"}
    signature = digest(definition)
    shape = (len(inventory["paths"]), len(chosen_blocks), RAW_DIM)
    if final.exists() and receipt.exists():
        record = json.loads(receipt.read_text())
        if record.get("definition_sha256") != signature or record.get("sha256") != file_hash(final):
            raise ValueError("Existing raw visual cache has incompatible provenance")
        cached = np.load(final, mmap_mode="r", allow_pickle=False)
        if cached.shape != shape or cached.dtype != np.float32:
            raise ValueError("Existing raw visual cache shape mismatch")
        return cached, record
    if partial.exists() or progress.exists():
        if not partial.exists() or not progress.exists():
            raise ValueError("Incomplete raw resume artifacts; inspect before retry")
        record = json.loads(progress.read_text())
        if record.get("definition_sha256") != signature:
            raise ValueError("Raw resume provenance mismatch")
        start = int(record["completed_rows"])
        raw = np.lib.format.open_memmap(partial, mode="r+")
        if raw.shape != shape or raw.dtype != np.float32 or not 0 <= start <= shape[0]:
            raise ValueError("Raw resume dimensions/offset mismatch")
    else:
        start = 0
        raw = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=shape)
        atomic_json(progress, {"definition_sha256": signature, "completed_rows": 0})
    for first in range(start, shape[0], batch_size):
        last = min(first + batch_size, shape[0])
        pixels = _image_batch(inventory["paths"][first:last], preprocess, device)
        raw[first:last] = (_forward(tower, pixels) if blocks is None
                           else _forward(tower, pixels, blocks=chosen_blocks))
        raw.flush()
        atomic_json(progress, {"definition_sha256": signature, "completed_rows": last})
        if first == start or last == shape[0] or (first // batch_size) % 20 == 0:
            _event("raw_progress", partition=name, completed_rows=last, total_rows=shape[0])
    del raw
    record = {**definition, "definition_sha256": signature, "shape": list(shape), "sha256": file_hash(partial)}
    # Publish the receipt before renaming: an interruption can still resume a
    # complete partial file, without leaving an unbound final file behind.
    atomic_json(receipt, record)
    os.replace(partial, final)
    progress.unlink(missing_ok=True)
    return np.load(final, mmap_mode="r", allow_pickle=False), record


def fit_pca_level(matrix, *, output_dim=TARGET_DIM, seed=PCA_SEED, oversampling=PCA_OVERSAMPLING,
                  power_iterations=PCA_POWER_ITERATIONS):
    """Deterministic float64 randomized PCA; no whitening, train rows only."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("PCA needs finite [fit_images,raw_dimension] data")
    rank = min(matrix.shape[0] - 1, matrix.shape[1])
    if not 1 <= output_dim <= rank or oversampling < 0 or power_iterations < 0:
        raise ValueError("Invalid PCA rank/settings")
    mean = matrix.mean(0)
    centered = matrix - mean
    sketch = min(rank, output_dim + oversampling)
    omega = np.random.default_rng(seed).standard_normal((matrix.shape[1], sketch))
    q, _ = np.linalg.qr(centered @ omega, mode="reduced")
    for _ in range(power_iterations):
        z, _ = np.linalg.qr(centered.T @ q, mode="reduced")
        q, _ = np.linalg.qr(centered @ z, mode="reduced")
    _, singular_values, vt = np.linalg.svd(q.T @ centered, full_matrices=False)
    components = vt[:output_dim].copy()
    anchors = np.argmax(np.abs(components), axis=1)
    signs = np.sign(components[np.arange(output_dim), anchors])
    signs[signs == 0] = 1
    components *= signs[:, None]
    return mean, components, singular_values[:output_dim]


def transform_pca_level(raw, mean, components, *, chunk_rows=1024):
    output = np.empty((len(raw), len(components)), dtype=np.float32)
    for first in range(0, len(raw), chunk_rows):
        last = min(first + chunk_rows, len(raw))
        projected = (np.asarray(raw[first:last], dtype=np.float64) - mean) @ components.T
        norms = np.linalg.norm(projected, axis=1, keepdims=True)
        if not np.isfinite(projected).all() or (norms <= 1e-12).any():
            raise ValueError("PCA produced nonfinite or zero-norm target")
        output[first:last] = (projected / norms).astype(np.float32)
    return output


def build_scope(raw, inventory, output_root, scope, *, raw_sha256):
    output_root = Path(output_root)
    if scope not in {"development", "refit"}:
        raise ValueError("Unknown PCA scope")
    fit, _, _ = concept_split(inventory["concept_ids"])
    if scope == "refit":
        fit = np.arange(len(inventory["image_ids"]))
    fit_ids = [inventory["image_ids"][int(i)] for i in fit]
    pca_path = output_root / f"pca_{scope}.npz"
    bank_path = output_root / ("development.npy" if scope == "development" else "train.npy")
    receipt_path = output_root / f"{scope}.json"
    definition = {"scope": scope, "fit_image_count": len(fit_ids), "fit_image_ids_sha256": digest(fit_ids),
                  "raw_sha256": raw_sha256, "blocks": list(BLOCKS), "output_dim": TARGET_DIM,
                  "seed": PCA_SEED, "oversampling": PCA_OVERSAMPLING, "power_iterations": PCA_POWER_ITERATIONS,
                  "whitening": False, "l2_normalized": True}
    if receipt_path.exists() and bank_path.exists() and pca_path.exists():
        record = json.loads(receipt_path.read_text())
        if record.get("definition_sha256") != digest(definition):
            raise ValueError("Existing PCA scope has incompatible fitting provenance")
        if record["bank_sha256"] != file_hash(bank_path) or record["pca_sha256"] != file_hash(pca_path):
            raise ValueError("Existing PCA scope artifact SHA mismatch")
        return record
    means, components, singular = [], [], []
    partial = bank_path.with_suffix(".partial.npy")
    bank = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                    shape=(len(raw), len(BLOCKS), TARGET_DIM))
    for level, block in enumerate(BLOCKS):
        _event("pca_start", scope=scope, block=block, fit_images=len(fit))
        mean, basis, values = fit_pca_level(raw[fit, level, :], output_dim=TARGET_DIM,
                                          seed=PCA_SEED + 1009 * level)
        bank[:, level] = transform_pca_level(raw[:, level, :], mean, basis)
        bank.flush()
        means.append(mean); components.append(basis); singular.append(values)
        _event("pca_level_done", scope=scope, block=block)
    temporary = pca_path.with_suffix(".partial.npz")
    np.savez(temporary, means=np.stack(means), components=np.stack(components),
             singular_values=np.stack(singular), blocks=np.asarray(BLOCKS),
             fit_image_ids=np.asarray(fit_ids), definition_json=np.asarray(json.dumps(definition, sort_keys=True)))
    os.replace(temporary, pca_path)
    del bank
    os.replace(partial, bank_path)
    record = {**definition, "definition_sha256": digest(definition), "pca_file": pca_path.name,
              "bank_file": bank_path.name, "pca_sha256": file_hash(pca_path), "bank_sha256": file_hash(bank_path)}
    atomic_json(receipt_path, record)
    return record


def apply_official(raw, output_root, scope_record):
    output_root = Path(output_root)
    pca_path = output_root / scope_record["pca_file"]
    if scope_record["scope"] != "refit" or file_hash(pca_path) != scope_record["pca_sha256"]:
        raise ValueError("Official transformation requires the exact refit PCA")
    final = output_root / "official.npy"
    partial = output_root / "official.partial.npy"
    output = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32,
                                      shape=(len(raw), len(BLOCKS), TARGET_DIM))
    with np.load(pca_path, allow_pickle=False) as pca:
        for level in range(len(BLOCKS)):
            output[:, level] = transform_pca_level(raw[:, level], pca["means"][level], pca["components"][level])
    output.flush()
    del output
    os.replace(partial, final)
    return file_hash(final)


def prepare(benchmark_root, output_root, *, checkpoint=None, device="cuda:0", batch_size=32,
            scope="development", preflight_only=False, metadata_subject=None):
    import fcntl
    benchmark_root, output_root = Path(benchmark_root).resolve(), Path(output_root).resolve()
    if output_root == benchmark_root or output_root.is_relative_to(benchmark_root):
        raise ValueError("New visual bank output must be outside the immutable benchmark tree")
    if scope not in {"development", "refit", "all"} or batch_size < 1:
        raise ValueError("Invalid bank scope or extraction batch size")
    output_root.mkdir(parents=True, exist_ok=True)
    lock = (output_root / ".prepare.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    checkpoint = Path(checkpoint) if checkpoint else benchmark_root / "assets/models/clip-h14/visual.pt"
    _event("inventory_start", scope=scope)
    training = image_inventory(benchmark_root, "train", metadata_subject=metadata_subject)
    atomic_json(output_root / "training_inventory.json", {k: v for k, v in training.items() if k not in {"paths", "concept_ids"}})
    tower, preprocess, identity = load_visual_tower(checkpoint, device)
    smoke = _forward(tower, _image_batch(training["paths"][:2], preprocess, device))
    preflight = {"visual_identity": identity, "shape": list(smoke.shape), "finite": bool(np.isfinite(smoke).all()),
                 "smoke_image_ids": list(training["image_ids"][:2]),
                 "training_inventory_sha256": training["image_inventory_sha256"],
                 "training_image_count": len(training["image_ids"])}
    atomic_json(output_root / "preflight.json", preflight)
    _event("preflight_pass", shape=list(smoke.shape), image_ids=preflight["smoke_image_ids"])
    if preflight_only:
        return preflight
    raw, raw_record = extract_raw(training, output_root, "training", tower, preprocess, identity,
                                  device=device, batch_size=batch_size)
    official = raw_official = official_record = None
    if scope in {"refit", "all"}:
        official = image_inventory(benchmark_root, "official", metadata_subject=metadata_subject)
        atomic_json(output_root / "official_inventory.json", {k: v for k, v in official.items() if k not in {"paths", "concept_ids"}})
        raw_official, official_record = extract_raw(official, output_root, "official", tower, preprocess, identity,
                                                   device=device, batch_size=batch_size)
    del tower
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    manifest_path = output_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema_version": VISUAL_SCHEMA, "blocks": list(BLOCKS), "target_dim": TARGET_DIM,
        "train_image_ids_sha256": digest(list(training["image_ids"])),
        "concept_ids_sha256": digest(training["concept_ids"].tolist()), "scopes": {}, "files": {}}
    if manifest["train_image_ids_sha256"] != digest(list(training["image_ids"])):
        raise ValueError("Existing bank manifest identity mismatch")
    manifest["visual_identity"] = identity
    manifest["raw_training_sha256"] = raw_record["sha256"]
    (output_root / "train_ids.txt").write_text("\n".join(training["image_ids"]) + "\n")
    scopes = ("development", "refit") if scope == "all" else (scope,)
    for phase in scopes:
        record = build_scope(raw, training, output_root, phase, raw_sha256=raw_record["sha256"])
        manifest["scopes"][phase] = record
        manifest["files"][record["bank_file"]] = record["bank_sha256"]
        manifest["files"][record["pca_file"]] = record["pca_sha256"]
    if official is not None:
        record = manifest["scopes"]["refit"]
        manifest["files"]["official.npy"] = apply_official(raw_official, output_root, record)
        (output_root / "official_ids.txt").write_text("\n".join(official["image_ids"]) + "\n")
        manifest["official_image_ids_sha256"] = digest(list(official["image_ids"]))
        manifest["official_pca_sha256"] = record["pca_sha256"]
        manifest["raw_official_sha256"] = official_record["sha256"]
    for filename in ("train_ids.txt", "official_ids.txt"):
        if (output_root / filename).exists():
            manifest["files"][filename] = file_hash(output_root / filename)
    atomic_json(manifest_path, manifest)
    _event("bank_complete", scopes=list(manifest["scopes"]), output_root=str(output_root))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--benchmark-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--metadata-subject", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--scope", choices=["development", "refit", "all"], default="development")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    prepare(args.benchmark_root, args.output_root, checkpoint=args.checkpoint, device=args.device,
            batch_size=args.batch_size, scope=args.scope, preflight_only=args.preflight_only,
            metadata_subject=args.metadata_subject)


if __name__ == "__main__":
    main()
