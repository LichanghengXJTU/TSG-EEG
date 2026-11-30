"""Offline image-metric loading helpers used by the executed evaluator."""
from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
from urllib.parse import urlparse
from unittest.mock import patch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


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
