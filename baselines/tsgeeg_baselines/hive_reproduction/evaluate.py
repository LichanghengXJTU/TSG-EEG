"""Evaluate all saved images with the frozen, unmodified HIVE eval_images.

One repeat is one complete 200-image candidate panel. Model-download hooks are
redirected to hash-bound local assets; formulas and preprocessing stay upstream.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from urllib.parse import urlparse
from unittest.mock import patch

METRICS = ("eval_pixcorr", "eval_ssim", "eval_alex2", "eval_alex5",
           "eval_inception", "eval_clip", "eval_effnet", "eval_swav")
SCHEMA = "hive-reproduction-evaluation-v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def resolve_image(root, rel):
    root = Path(root).resolve()
    p = (root / rel).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError(f"Unsafe or absent image: {rel}")
    return p


def validate_generation(root, expected_stimuli=200, expected_repeats=10):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest["num_stimuli"], manifest["num_repeats"], manifest["num_images"]) != (
            expected_stimuli, expected_repeats, expected_stimuli * expected_repeats):
        raise ValueError("Generation manifest cardinality mismatch")
    images = manifest["images"]
    pairs = {(r["index"], r["repeat"]) for r in images}
    expected = {(i, r) for i in range(expected_stimuli) for r in range(expected_repeats)}
    if len(images) != len(expected) or pairs != expected:
        raise ValueError("Duplicate or missing stimulus/repeat")
    if len({str(resolve_image(root, r["path"])) for r in images}) != len(images):
        raise ValueError("Several image records point to the same file")
    ids = {r["index"]: r["image_id"] for r in images}
    if len(set(ids.values())) != expected_stimuli:
        raise ValueError("Duplicate stimulus ID")
    for r in images:
        if ids[r["index"]] != r["image_id"] or sha(resolve_image(root, r["path"])) != r["sha256"]:
            raise ValueError(f"Generation image identity/SHA mismatch: {r}")
    return manifest


def ground_truth_paths(gt_root, image_ids):
    lookup = {}
    for p in Path(gt_root).rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            if p.stem in lookup:
                raise ValueError(f"Ambiguous ground-truth ID {p.stem}")
            lookup[p.stem] = p
    missing = set(image_ids) - lookup.keys()
    if missing:
        raise ValueError(f"Missing ground-truth images: {sorted(missing)}")
    return [lookup[i] for i in image_ids]


def load_tensors(paths):
    import torch
    from PIL import Image
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize(512, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.CenterCrop(512), transforms.ToTensor()])
    out = []
    for p in paths:
        with Image.open(p) as image:
            out.append(transform(image.convert("RGB")))
    return torch.stack(out)


def cache_provenance(cache, source_root, clip_source):
    directory = Path(cache["torch_checkpoints"])
    paths = [directory / n for n in (
        "alexnet-owt-7be5be79.pth", "inception_v3_google-0cc3c7bd.pth",
        "efficientnet_b1-c27df63c.pth")]
    paths += [Path(cache["clip_checkpoint"]), Path(cache["swav_checkpoint"])]
    paths += sorted(p for p in Path(cache["swav_repo"]).rglob("*.py") if p.is_file())
    paths += sorted(p for p in Path(clip_source).rglob("*.py") if p.is_file())
    paths += [Path(source_root) / "main/utils_eval.py"]
    return [{"path": str(p.resolve()), "sha256": sha(p), "bytes": p.stat().st_size} for p in paths]


@contextlib.contextmanager
def offline_models(cache, clip_module):
    """Keep upstream model constructors, resolving their downloads locally."""
    import torch
    import torchvision.models._api as model_api
    original_hub_load = torch.hub.load
    original_clip_load = clip_module.load
    directory = Path(cache["torch_checkpoints"])
    files = {p.name: p for p in directory.iterdir() if p.is_file()}
    files[Path(cache["swav_checkpoint"]).name] = Path(cache["swav_checkpoint"])

    def weights(url, model_dir=None, map_location=None, progress=True,
                check_hash=False, file_name=None, weights_only=False):
        name = file_name or Path(urlparse(url).path).name
        if name not in files:
            raise RuntimeError(f"Offline evaluation: uncached weight {name}")
        if check_hash:
            import re
            match = re.search(r"-([a-f0-9]+)\.", name)
            if match and not sha(files[name]).startswith(match.group(1)):
                raise ValueError(f"Upstream checkpoint hash prefix mismatch: {name}")
        return torch.load(files[name], map_location=map_location, weights_only=weights_only)

    def hub_load(repo_or_dir, model, *args, **kwargs):
        if repo_or_dir != "facebookresearch/swav:main" or model != "resnet50":
            raise RuntimeError(f"Unexpected torch.hub request {repo_or_dir}/{model}")
        kwargs.pop("source", None)
        return original_hub_load(cache["swav_repo"], model, *args, source="local", **kwargs)

    def clip_load(name, device="cpu", jit=False, download_root=None):
        if name != "ViT-L/14":
            raise RuntimeError(f"Unexpected CLIP evaluator: {name}")
        return original_clip_load(cache["clip_checkpoint"], device=device, jit=jit)

    with patch.object(torch.hub, "load_state_dict_from_url", weights), \
            patch.object(model_api, "load_state_dict_from_url", weights), \
            patch.object(torch.hub, "load", hub_load), \
            patch.object(clip_module, "load", clip_load):
        yield


def evaluate_official(module, reals, fakes, device):
    """Capture the very CLIP outputs used by the upstream two-way metric."""
    import numpy as np
    import torch
    captured = []
    original = module.two_way_identification

    def capture(all_brain_recons, all_images, model, preprocess, feature_layer=None,
                return_avg=True, device=torch.device("cpu")):
        if feature_layer is not None:
            return original(all_brain_recons, all_images, model, preprocess,
                            feature_layer, return_avg, device)
        def wrapped(x):
            output = model(x)
            captured.append(output.float().flatten(1).cpu().numpy())
            return output
        return original(all_brain_recons, all_images, wrapped, preprocess,
                        feature_layer, return_avg, device)

    with torch.inference_mode(), patch.object(module, "two_way_identification", capture):
        metrics = module.eval_images(reals, fakes, device=torch.device(device))
    if set(metrics) != set(METRICS) or not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError("Invalid official metric result")
    if len(captured) != 2:
        raise RuntimeError("Expected exactly two official CLIP feature arrays")
    preds, real_features = captured
    n = len(reals)
    matrix = np.corrcoef(real_features, preds)[:n, n:]
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite official CLIP Pearson matrix")
    successes = (matrix < np.diag(matrix)).sum(axis=0)
    ranks = n - successes  # Pessimistic ties, same strict '<' as upstream.
    two_way = float(successes.mean() / (n - 1))
    if abs(two_way - metrics["eval_clip"]) > 1e-12:
        raise ValueError("CLIP identity diagnostic differs from official two-way matrix")
    diagnostics = {
        "candidate_count": n, "geometry": "OpenAI CLIP ViT-L/14 Pearson; same matrix as official two-way",
        "rank_ties": "pessimistic", "semantic_class_accuracy": False,
        "clip_200way_top1": float((ranks == 1).mean()),
        "clip_200way_top5": float((ranks <= 5).mean()),
        "clip_200way_mrr": float((1 / ranks).mean()),
        "clip_200way_mean_rank": float(ranks.mean()), "official_clip_two_way": two_way}
    arrays = {"ground_truth": real_features, "reconstruction": preds,
              "pearson_gt_by_reconstruction": matrix, "ranks": ranks}
    return metrics, diagnostics, arrays


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--clip-source", type=Path, required=True)
    p.add_argument("--generation-root", type=Path, required=True)
    p.add_argument("--gt-root", type=Path, required=True)
    p.add_argument("--cache-json", type=Path, required=True)
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--repeats", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--golden", action="store_true", help="Compare captured evaluator to untouched official eval_images on first selected panel")
    p.add_argument("--expected-stimuli", type=int, default=200, help="Only use smaller values for explicitly separate smoke fixtures")
    p.add_argument("--expected-repeats", type=int, default=10)
    args = p.parse_args(argv)
    import numpy as np
    import torch
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    sys.path[:0] = [str(args.source_root.resolve()), str(args.clip_source.resolve())]
    module = importlib.import_module("main.utils_eval")
    import clip
    cache = json.loads(args.cache_json.read_text())
    manifest = validate_generation(args.generation_root, args.expected_stimuli, args.expected_repeats)
    output = args.output_dir or args.generation_root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    ids = [r["image_id"] for r in sorted(manifest["images"], key=lambda x: x["index"]) if r["repeat"] == 0]
    gt_paths = ground_truth_paths(args.gt_root, ids)
    gt_receipt = [{"index": i, "image_id": ids[i], "path": str(q), "sha256": sha(q)} for i, q in enumerate(gt_paths)]
    binding = {"schema": SCHEMA, "seed": manifest["seed"],
               "manifest_sha256": sha(args.generation_root / "manifest.json"),
               "evaluator_sha256": sha(Path(__file__)),
               "assets": cache_provenance(cache, args.source_root, args.clip_source),
               "ground_truth": gt_receipt, "candidate_count": args.expected_stimuli,
               "num_repeats": args.expected_repeats,
               "versions": {n: importlib.metadata.version(n) for n in ("torch", "torchvision", "numpy", "scipy", "scikit-image", "Pillow")}}
    binding_digest = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    prior_binding = output / "provenance.json"
    if prior_binding.exists() and json.loads(prior_binding.read_text()) != binding:
        raise ValueError("Evaluation provenance changed; use a new output directory")
    atomic_json(prior_binding, binding)
    reals = load_tensors(gt_paths)
    golden_done = False
    with offline_models(cache, clip):
        for repeat in args.repeats:
            if repeat not in range(args.expected_repeats):
                raise ValueError(f"Unexpected repeat {repeat}")
            dest = output / f"repeat-{repeat:02d}.json"
            features = output / f"repeat-{repeat:02d}-clip.npz"
            if dest.exists():
                old = json.loads(dest.read_text())
                if old["binding_sha256"] != binding_digest or sha(features) != old["clip_features_sha256"]:
                    raise ValueError("Completed evaluation receipt changed")
                if not args.golden or golden_done:
                    continue
            records = sorted((r for r in manifest["images"] if r["repeat"] == repeat), key=lambda r: r["index"])
            fakes = load_tensors([resolve_image(args.generation_root, r["path"]) for r in records])
            t0 = time.monotonic()
            metrics, diagnostics, arrays = evaluate_official(module, reals, fakes, args.device)
            if args.golden and not golden_done:
                with torch.inference_mode():
                    untouched = module.eval_images(reals, fakes, device=torch.device(args.device))
                diffs = {k: abs(metrics[k] - untouched[k]) for k in METRICS}
                if max(diffs.values()) > 1e-12:
                    raise ValueError(f"Official evaluator golden mismatch: {diffs}")
                atomic_json(output / "golden.json", {"binding_sha256": binding_digest,
                    "repeat": repeat, "compared_to": "unmodified main.utils_eval.eval_images",
                    "max_absolute_difference": max(diffs.values()), "per_metric_difference": diffs,
                    "passed": True})
                golden_done = True
            tmp = features.with_name(features.name + f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, **arrays)
            os.replace(tmp, features)
            atomic_json(dest, {"schema": SCHEMA, "seed": manifest["seed"], "repeat": repeat,
                "binding_sha256": binding_digest, "metrics": metrics, "identity": diagnostics,
                "clip_features_sha256": sha(features), "image_count": len(records),
                "elapsed_seconds": time.monotonic() - t0})
            print(json.dumps({"event": "evaluated", "seed": manifest["seed"], "repeat": repeat,
                              "metrics": metrics}), flush=True)
            del fakes
            torch.cuda.empty_cache()
    receipts = [output / f"repeat-{r:02d}.json" for r in range(args.expected_repeats)]
    if all(f.exists() for f in receipts):
        rows = [json.loads(f.read_text()) for f in receipts]
        if any(r["binding_sha256"] != binding_digest for r in rows):
            raise ValueError("Mixed evaluation provenance across repeats")
        means = {k: statistics.mean(r["metrics"][k] for r in rows) for k in METRICS}
        identity_keys = ("clip_200way_top1", "clip_200way_top5", "clip_200way_mrr", "clip_200way_mean_rank")
        atomic_json(output / "seed_summary.json", {"schema": SCHEMA, "seed": manifest["seed"],
            "binding_sha256": binding_digest, "num_repeats": len(rows), "num_stimuli": args.expected_stimuli,
            "metrics": means, "identity": {k: statistics.mean(r["identity"][k] for r in rows) for k in identity_keys},
            "repeat_receipts": [{"path": f.name, "sha256": sha(f)} for f in receipts]})


if __name__ == "__main__":
    main()
