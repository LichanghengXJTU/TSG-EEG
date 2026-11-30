"""Cached official HIVE feature models with per-image metrics and golden parity."""
from __future__ import annotations
import argparse
import importlib
import importlib.metadata
import os
from pathlib import Path
import time

import numpy as np

from .io import atomic_json, canonical_sha, import_sources, read_json, sha, write_once
from .protocol import protocol_sha, validate_config
from .generate import verify_record

METRICS = ("eval_pixcorr", "eval_ssim", "eval_alex2", "eval_alex5", "eval_inception",
           "eval_clip", "eval_effnet", "eval_swav")
SUFFIXES = ("top1", "top5", "mrr", "mean_rank")


def pearson_ranks(real, predicted):
    n = len(real)
    matrix = np.corrcoef(real, predicted)[:n, n:]
    if matrix.shape != (n, n) or not np.isfinite(matrix).all():
        raise ValueError("Nonfinite or malformed Pearson gallery matrix")
    successes = (matrix < np.diag(matrix)).sum(axis=0)
    ranks = n - successes
    return matrix, ranks, successes / (n - 1)


def identity_rows(ranks):
    ranks = np.asarray(ranks)
    return {"top1": (ranks == 1).astype(float), "top5": (ranks <= 5).astype(float),
            "mrr": 1.0 / ranks, "mean_rank": ranks.astype(float)}


def generation_manifest(root, require_images=True):
    root = Path(root)
    binding, manifest = read_json(root / "binding.json"), read_json(root / "manifest.json")
    n, repeats = len(binding["ordered_ids"]), binding["repeats"]
    if not manifest.get("complete") or manifest["binding_sha256"] != canonical_sha(binding):
        raise ValueError("Incomplete or modified generation binding")
    if (manifest["num_stimuli"], manifest["num_repeats"], manifest["num_images"]) != (n, repeats, n * repeats):
        raise ValueError("Generation cardinality mismatch")
    if n != (165 if binding["phase"] == "development" else 200):
        raise ValueError("Unexpected candidate gallery size")
    records = [verify_record(root, i, item, manifest["binding_sha256"], repeats, require_images=require_images)
               for i, item in enumerate(binding["ordered_ids"])]
    if records != manifest["stimuli"] or [r for record in records for r in record["images"]] != manifest["images"]:
        raise ValueError("Manifest differs from committed stimulus records")
    return binding, manifest


class Evaluator:
    def __init__(self, config, phase, ids, device="cuda:0"):
        from .assets import verify_external, validate_evaluator_cache
        self.cache = validate_evaluator_cache(config)
        verify_external(config, ("eval_weights", "clip_checkpoint", "swav_checkpoint", "swav_source", "clip_source",
                                 "development_gt" if phase == "development" else "ground_truth"))
        from .models import configure_determinism
        determinism = configure_determinism()
        os.environ["HF_HUB_OFFLINE"] = "1"
        import_sources(config)
        import torch
        import torchvision.models as models
        from torchvision import transforms as T
        from torchvision.models.feature_extraction import create_feature_extractor
        from . import official_metrics as official
        import clip
        self.torch, self.device, self.ids = torch, torch.device(device), ids
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.module = importlib.import_module("main.utils_eval")
        gt_root = config["development_gt"] if phase == "development" else config["gt_root"]
        self.gt_paths = official.ground_truth_paths(gt_root, ids)
        self.gt = official.load_tensors(self.gt_paths).to(self.device).float()
        self.provenance = {"assets": official.cache_provenance(self.cache, config["hive_source"], config["clip_source"]),
                           "determinism": determinism,
                           "ground_truth": [{"index": i, "image_id": ids[i], "sha256": sha(p)}
                                            for i, p in enumerate(self.gt_paths)],
                           "candidate_count": len(ids), "num_repeats": 2 if phase == "development" else 10,
                           "versions": {n: importlib.metadata.version(n) for n in
                                        ("torch", "torchvision", "numpy", "scipy", "scikit-image", "Pillow")}}
        self.official, self.clip = official, clip
        with official.offline_models(self.cache, clip):
            self.networks = {
                "alex": create_feature_extractor(models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1),
                                                  return_nodes=["features.4", "features.11"]),
                "inception": create_feature_extractor(models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1),
                                                       return_nodes=["avgpool"]),
                "effnet": create_feature_extractor(models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.IMAGENET1K_V2),
                                                    return_nodes=["avgpool"]),
                "swav": create_feature_extractor(torch.hub.load("facebookresearch/swav:main", "resnet50"),
                                                  return_nodes=["avgpool"]),
            }
            self.clip_model, _ = clip.load("ViT-L/14", device=self.device)
        for model in self.networks.values():
            model.to(self.device).eval().requires_grad_(False)
        self.clip_model.eval().requires_grad_(False)
        def transform(size, clip_normalize=False):
            mean = [.48145466, .4578275, .40821073] if clip_normalize else [.485, .456, .406]
            std = [.26862954, .26130258, .27577711] if clip_normalize else [.229, .224, .225]
            return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BILINEAR), T.Normalize(mean, std)])
        self.transforms = {"alex": transform(256), "inception": transform(342), "effnet": transform(255),
                           "swav": transform(224), "clip": transform(224, True)}
        self.resize425 = T.Resize(425, interpolation=T.InterpolationMode.BILINEAR)
        with torch.inference_mode():
            self.real_features = self.features(self.gt)
            self.real425 = self.resize425(self.gt).cpu().numpy()

    def features(self, images):
        # Upstream two-way uses per-image preprocessing, distance metrics use a batch.
        out = {}
        for name in ("alex", "inception", "effnet", "swav"):
            transformed = (self.torch.stack([self.transforms[name](x) for x in images])
                           if name in ("alex", "inception") else self.transforms[name](images))
            values = self.networks[name](transformed)
            for key, value in values.items():
                out[f"{name}:{key}"] = value.float().flatten(1).cpu().numpy()
        value = self.clip_model.encode_image(self.torch.stack([self.transforms["clip"](x) for x in images]))
        out["clip"] = value.float().flatten(1).cpu().numpy()
        return out

    def evaluate(self, paths, *, golden=False):
        from scipy.spatial.distance import correlation
        from skimage.color import rgb2gray
        from skimage.metrics import structural_similarity
        fakes = self.official.load_tensors(paths).to(self.device).float()
        with self.torch.inference_mode():
            predicted = self.features(fakes)
            fake425 = self.resize425(fakes).cpu().numpy()
        per_image = {}
        per_image["eval_pixcorr"] = np.asarray([np.corrcoef(a.reshape(-1), b.reshape(-1))[0, 1]
                                                 for a, b in zip(self.real425, fake425)])
        gray_real = rgb2gray(self.real425.transpose(0, 2, 3, 1))
        gray_fake = rgb2gray(fake425.transpose(0, 2, 3, 1))
        per_image["eval_ssim"] = np.asarray([structural_similarity(b, a, multichannel=True,
            gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.)
            for a, b in zip(gray_real, gray_fake)])
        for metric, key in (("eval_alex2", "alex:features.4"), ("eval_alex5", "alex:features.11"),
                            ("eval_inception", "inception:avgpool"), ("eval_clip", "clip")):
            matrix, ranks, success = pearson_ranks(self.real_features[key], predicted[key])
            per_image[metric] = success
            if key == "clip":
                clip_matrix, clip_ranks = matrix, ranks
        for metric, key in (("eval_effnet", "effnet:avgpool"), ("eval_swav", "swav:avgpool")):
            per_image[metric] = np.asarray([correlation(a, b) for a, b in zip(self.real_features[key], predicted[key])])
        identity = identity_rows(clip_ranks)
        if any(not np.isfinite(v).all() for v in list(per_image.values()) + list(identity.values())):
            raise ValueError("Nonfinite per-image metric")
        means = {k: float(v.mean()) for k, v in per_image.items()}
        golden_record = None
        if golden:
            with self.official.offline_models(self.cache, self.clip), self.torch.inference_mode():
                expected = self.module.eval_images(self.gt, fakes, device=self.device)
            differences = {k: abs(means[k] - expected[k]) for k in METRICS}
            if max(differences.values()) > 1e-12:
                raise ValueError(f"Cached evaluator differs from official formulas: {differences}")
            golden_record = {"passed": True, "differences": differences, "tolerance": 1e-12}
        arrays = {**per_image, **{f"clip_{len(paths)}way_{k}": v for k, v in identity.items()},
                  "clip_ground_truth": self.real_features["clip"], "clip_reconstruction": predicted["clip"],
                  "clip_pearson": clip_matrix, "clip_ranks": clip_ranks}
        return means, {f"clip_{len(paths)}way_{k}": float(v.mean()) for k, v in identity.items()}, arrays, golden_record


def verify_summary(directory):
    directory = Path(directory)
    summary = read_json(directory / "summary.json")
    if not summary.get("complete"):
        raise ValueError("Evaluation incomplete")
    for rec in summary["files"]:
        path = directory / rec["path"]
        if not path.is_file() or sha(path) != rec["sha256"]:
            raise ValueError("Evaluation evidence changed")
    return summary


def evaluate(config, generation_root, device="cuda:0", *, golden=False):
    validate_config(config)
    generation_root = Path(generation_root)
    output = generation_root / "evaluation"
    if (output / "summary.json").exists() and not golden:
        old = verify_summary(output)
        provenance = read_json(output / "provenance.json")
        if (old["generation_manifest_sha256"] != sha(generation_root / "manifest.json")
                or old.get("protocol_sha256") != protocol_sha()
                or provenance.get("implementation_sha256") != sha(__file__)
                or provenance.get("protocol_sha256") != protocol_sha()):
            raise ValueError("Scored generation or evaluator/protocol changed")
        return old
    binding, manifest = generation_manifest(generation_root)
    engine = Evaluator(config, binding["phase"], binding["ordered_ids"], device)
    provenance = {**engine.provenance, "schema": "tsg-reconstruction-evaluator", "protocol_sha256": protocol_sha(),
                  "generation_manifest_sha256": sha(generation_root / "manifest.json"),
                  "implementation_sha256": sha(__file__), "generation_binding_sha256": manifest["binding_sha256"]}
    write_once(output / "provenance.json", provenance)
    fingerprint = canonical_sha(provenance)
    results = []
    files = [{"path": "provenance.json", "sha256": sha(output / "provenance.json")}]
    started = time.time()
    for repeat in range(binding["repeats"]):
        dest = output / f"repeat-{repeat:02d}.json"
        archive = output / f"repeat-{repeat:02d}-per-image.npz"
        if dest.exists() and not (golden and repeat == 0):
            result = read_json(dest)
            if result["binding_sha256"] != fingerprint or sha(archive) != result["arrays_sha256"]:
                raise ValueError("Saved repeat evaluation changed")
        else:
            rows = sorted((x for x in manifest["images"] if x["repeat"] == repeat), key=lambda x: x["index"])
            metrics, identity, arrays, golden_record = engine.evaluate([generation_root / x["path"] for x in rows],
                                                                       golden=golden and repeat == 0)
            temporary = archive.with_suffix(".tmp")
            with temporary.open("wb") as f:
                np.savez_compressed(f, **arrays)
                f.flush(); os.fsync(f.fileno())
            os.replace(temporary, archive)
            result = {"repeat": repeat, "binding_sha256": fingerprint, "metrics": metrics,
                      "identity": identity, "arrays_sha256": sha(archive), "golden": golden_record}
            atomic_json(dest, result)
        results.append(result)
        files += [{"path": p.name, "sha256": sha(p)} for p in (dest, archive)]
    summary = {"schema": "tsg-reconstruction-evaluation-summary", "complete": True,
               "protocol_sha256": protocol_sha(), "route_id": binding["route"], "subject": binding["subject"],
               "phase": binding["phase"], "seed": binding["train_seed"], "epoch": binding["epoch"],
               "config_id": binding["config_id"], "aggregation": binding["aggregation"], "group": binding["group"],
               "oracle_prior": binding["oracle_prior"], "model_sha256": binding["model_sha256"],
               "checkpoint_metadata_sha256": binding["checkpoint_sha256"],
               "num_stimuli": manifest["num_stimuli"], "num_repeats": manifest["num_repeats"],
               "generation_manifest_sha256": sha(generation_root / "manifest.json"),
               "metrics": {k: float(np.mean([r["metrics"][k] for r in results])) for k in METRICS},
               "identity": {k: float(np.mean([r["identity"][k] for r in results])) for k in results[0]["identity"]},
               "files": files, "elapsed_seconds": time.time() - started}
    atomic_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--generation-root", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--golden", action="store_true")
    a = p.parse_args(argv)
    from .assets import load_config
    evaluate(load_config(a.config), a.generation_root, a.device, golden=a.golden)


if __name__ == "__main__":
    main()
