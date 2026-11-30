"""EEG-only generation. True-image oracle has a distinct, explicit entry point."""
from __future__ import annotations
import argparse
import fcntl
import importlib.metadata
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np

from .io import (array_sha, atomic_json, canonical_sha, ensure_binding, fsync_directory,
                 import_sources, read_json, sha, verify_tree)
from .noise import make_generators, trace_diffusion_noise, bind_noise, shuffle_indices
from .protocol import ROUTES, SAMPLING, protocol_sha, validate_config


def generation_path(root, route, subject, phase, seed, config_id=None, epoch=None, aggregation="mean80", group=None):
    root = Path(root)
    if phase == "development":
        return root / "development" / route / f"sub-{subject:02d}" / config_id / f"seed-{seed}" / "generation" / f"epoch-{epoch:03d}"
    base = root / "formal" / route / f"sub-{subject:02d}" / f"seed-{seed}" / "generation" / aggregation
    return base / f"group-{group:02d}" if aggregation == "mean4" else base


def checkpoint_path(root, route, subject, phase, seed, config_id=None, epoch=None):
    root = Path(root)
    if phase == "development":
        return root / "development" / route / f"sub-{subject:02d}" / config_id / f"seed-{seed}" / "training/candidates" / f"epoch-{epoch:03d}"
    return root / "formal" / route / f"sub-{subject:02d}" / f"seed-{seed}" / "training/final"


def eeg_panel(config, route_id, subject, phase, aggregation, group=None):
    """No image feature bank or GT is opened by this EEG input loader."""
    root = Path(config.get("prepared_root", config.get("data_root")))
    from .data import PreparedData
    PreparedData(root, subject, ROUTES[route_id]["montage"], verify=True)
    directory = root / f"sub-{subject:02d}" / ROUTES[route_id]["montage"]
    if phase == "development":
        split = read_json(root / "shared/split.json")
        indices = np.asarray(split.get("development_panel", split.get("development_indices", split.get("generation_panel_indices", []))), dtype=np.int64)
        if len(indices) != 165:
            if "validation_panels" in split:
                indices = np.asarray(split["validation_panels"][0], dtype=np.int64)
            else:
                raise ValueError("Shared split must explicitly bind the fixed 165 development IDs")
        all_ids = read_json(root / "shared/train_ids.json")
        ids = [all_ids[i] for i in indices]
        data = np.load(directory / "train_eeg.npy", mmap_mode="r", allow_pickle=False)[indices]
    else:
        ids = read_json(root / "shared/official_ids.json")
        if aggregation == "mean4":
            if group not in range(20):
                raise ValueError("mean4 requires group 0..19")
            data = np.load(directory / "test_mean4.npy", mmap_mode="r", allow_pickle=False)[group]
        elif aggregation in ("mean80", "shuffle_mean80"):
            data = np.load(directory / "test_mean80.npy", mmap_mode="r", allow_pickle=False)
            if aggregation == "shuffle_mean80":
                data = data[shuffle_indices()]
        else:
            raise ValueError("Unknown aggregation")
    expected = (165 if phase == "development" else 200, int(ROUTES[route_id]["montage"][1:]), 250)
    if data.shape != expected or data.dtype != np.float32 or not np.isfinite(data).all():
        raise ValueError("EEG input geometry, dtype, or values differ from protocol")
    if len(ids) != expected[0] or len(set(ids)) != len(ids):
        raise ValueError("Invalid ordered EEG IDs")
    return ids, data


class Engine:
    def __init__(self, config, route_id, checkpoint, device, repeats, *, oracle_prior=None):
        from .models import configure_determinism
        determinism = configure_determinism()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import_sources(config)
        import torch
        from diffusers import StableDiffusionXLPipeline
        from main.models_adapter import FusionEncoderModel, IPProjectionModel, IPAttnAdapterModel
        from .models import load_model
        self.torch, self.device, self.repeats = torch, torch.device(device), repeats
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if self.device.type != "cuda" or repeats not in (2, 10):
            raise ValueError("Fixed CUDA generation requires batch2 or batch10")
        self.route = ROUTES[route_id] if route_id else None
        self.prior_key = oracle_prior or self.route["prior_key"]
        prior = config["assets"]["priors"][self.prior_key]
        verify_tree(prior["path"], prior["manifest"])
        turbo = config["assets"]["external"]["turbo"]
        if Path(turbo["path"]).resolve() != Path(config["turbo"]).resolve():
            raise ValueError("Turbo path differs from its frozen asset manifest")
        verify_tree(config["turbo"], turbo["files"])
        self.brain = None if oracle_prior else load_model(config, route_id, checkpoint, device).eval().requires_grad_(False)
        self.fusion = FusionEncoderModel.from_pretrained(prior["path"], subfolder="fusion_encoder", local_files_only=True)
        self.adapter_dtype = torch.bfloat16 if self.prior_key.startswith("hive") else torch.float32
        self.fusion.requires_grad_(False).eval().to(self.device, self.adapter_dtype)
        self.proj = IPProjectionModel.from_pretrained(prior["path"], subfolder="proj", local_files_only=True)
        self.attn = IPAttnAdapterModel.from_pretrained(prior["path"], subfolder="attn_adapter", local_files_only=True)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(config["turbo"], local_files_only=True)
        self.attn.bind_unet(self.pipe.unet)
        self.proj.requires_grad_(False).eval().to(self.device, torch.bfloat16)
        self.attn.requires_grad_(False).eval().to(self.device, torch.bfloat16)
        self.pipe.to(self.device, torch.bfloat16)
        self.pipe.set_progress_bar_config(disable=True)
        for component in self.pipe.components.values():
            if isinstance(component, torch.nn.Module):
                component.requires_grad_(False).eval()
        if self.pipe.scheduler.__class__.__name__ != SAMPLING["scheduler"]:
            raise ValueError("Turbo scheduler drift")
        if any(p.scale != 1.0 for p in self.attn.attn_processors.values()):
            raise ValueError("IP scale drift")
        if (self.proj.config.embed_dim, self.proj.config.sequence_length, self.proj.config.cross_attention_dim) != (1024, 4, 2048):
            raise ValueError("Expected four 2048D IP tokens from a 1024D condition")
        with torch.inference_mode():
            self.prompt, _, self.pooled, _ = self.pipe.encode_prompt("", device=self.device,
                do_classifier_free_guidance=False, num_images_per_prompt=1)
        self.metadata = {"prior_key": self.prior_key, "adapter_dtype": str(self.adapter_dtype),
                         "determinism": determinism,
                         "scheduler_config": dict(self.pipe.scheduler.config), "sampling": SAMPLING,
                         "prompt_sha256": array_sha(self.prompt.float().cpu().numpy()),
                         "pooled_sha256": array_sha(self.pooled.float().cpu().numpy()),
                         "packages": {n: importlib.metadata.version(n) for n in
                                      ("torch", "diffusers", "transformers", "numpy", "Pillow")},
                         "torch_cuda": torch.version.cuda, "device_name": torch.cuda.get_device_name(self.device)}

    def render(self, value, generators, *, oracle=False):
        torch = self.torch
        with torch.inference_mode():
            if oracle:
                branches = {k: torch.from_numpy(np.asarray(v)[None].copy()).to(self.device, self.adapter_dtype)
                            for k, v in value.items()}
                z = self.fusion.vision_model(**branches)
            else:
                eeg = torch.from_numpy(np.asarray(value)[None].copy()).to(self.device, torch.float32)
                z = self.brain.encode_condition(eeg)
            if list(z.shape) != [1, 1024] or not torch.isfinite(z).all():
                raise ValueError("Invalid pre-adapter condition")
            calls = []
            hook = self.fusion.adapter.register_forward_hook(lambda *unused: calls.append(1))
            try:
                condition = self.fusion.adapter(z.to(self.adapter_dtype))
            finally:
                hook.remove()
            if len(calls) != 1:
                raise ValueError("Adapter must execute exactly once")
            ip = self.proj(condition.to(torch.bfloat16))
            if list(ip.shape) != [1, 4, 2048] or not torch.isfinite(ip).all():
                raise ValueError("Invalid IP condition")
            with trace_diffusion_noise() as trace:
                images = self.pipe(height=512, width=512, generator=generators,
                    prompt_embeds=self.prompt.expand(self.repeats, -1, -1),
                    pooled_prompt_embeds=self.pooled.expand(self.repeats, -1),
                    cross_attention_kwargs={"ip_hidden_states": ip.expand(self.repeats, -1, -1)},
                    num_inference_steps=4, guidance_scale=0., output_type="pil").images
            conditions = {"pre_adapter": z.float().cpu().numpy(), "post_adapter": condition.float().cpu().numpy(),
                          "ip": ip.float().cpu().numpy()}
        if len(images) != self.repeats or any(im.size != (512, 512) for im in images):
            raise ValueError("Wrong generated image count or resolution")
        return images, conditions, trace


def verify_record(output, index, image_id, binding_sha, repeats, *, require_images=True):
    output = Path(output)
    record = read_json(output / "stimuli" / f"{index:04d}" / "record.json")
    if (record["index"], record["image_id"], record["binding_sha256"]) != (index, image_id, binding_sha):
        raise ValueError("Stimulus binding changed")
    if [row["repeat"] for row in record["images"]] != list(range(repeats)):
        raise ValueError("Incomplete repeat record")
    for row in record["files"] + (record["images"] if require_images else []):
        p = (output / row["path"]).resolve()
        if not p.is_relative_to(output.resolve()) or not p.is_file() or sha(p) != row["sha256"]:
            raise ValueError(f"Changed generation artifact: {p}")
    return record


def generate(config, route, subject, phase, seed, *, config_id=None, epoch=None,
             aggregation="mean80", group=None, device="cuda:0", stop_after=None,
             oracle_prior=None):
    validate_config(config)
    root = Path(config["root"])
    repeats = 2 if phase == "development" else 10
    checkpoint = None
    if oracle_prior:
        from .assets import oracle_panel
        ids, inputs = oracle_panel(config, oracle_prior, phase)
        output = root / "oracle" / oracle_prior / phase / "generation"
        input_sha = canonical_sha({"ids": ids, "oracle": config["assets"]["priors"][oracle_prior], "phase": phase})
    else:
        checkpoint = checkpoint_path(root, route, subject, phase, seed, config_id, epoch)
        from .checkpoint_identity import validate_checkpoint_identity
        # Check the requested identity before either loading the model or
        # returning an already completed generation. Path placement alone is
        # not evidence that a checkpoint belongs to this subject/seed/epoch.
        validate_checkpoint_identity(config, checkpoint, route, subject, phase, seed,
                                     config_id=config_id, epoch=epoch)
        ids, inputs = eeg_panel(config, route, subject, phase, aggregation, group)
        output = generation_path(root, route, subject, phase, seed, config_id, epoch, aggregation, group)
        input_sha = array_sha(inputs)
        if phase == "formal":
            selection = read_json(root / "selections" / route / f"sub-{subject:02d}.json")
            if not selection.get("complete"):
                raise ValueError("Formal scoring cannot precede frozen selection")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "manifest.json").exists():
            manifest = read_json(output / "manifest.json")
            if manifest.get("complete"):
                old = read_json(output / "binding.json")
                expected = {"input_sha256": input_sha, "protocol_sha256": protocol_sha(),
                            "release_sha256": config["release_sha256"], "assets_sha256": config["assets_sha256"],
                            "subject": subject, "route": route, "phase": phase, "train_seed": seed,
                            "config_id": config_id, "epoch": epoch, "aggregation": aggregation, "group": group,
                            "oracle_prior": oracle_prior, "ordered_ids": ids, "repeats": repeats,
                            "checkpoint_sha256": sha(checkpoint / "model.json") if checkpoint else None,
                            "model_sha256": sha(checkpoint / "model.safetensors") if checkpoint else None}
                if any(old.get(k) != v for k, v in expected.items()) or manifest["binding_sha256"] != canonical_sha(old):
                    raise ValueError("Completed generation binding changed")
                for i, image_id in enumerate(ids):
                    verify_record(output, i, image_id, manifest["binding_sha256"], repeats)
                return manifest
        engine = Engine(config, route, checkpoint, device, repeats, oracle_prior=oracle_prior)
        binding = {"schema": "tsg-reconstruction-generation", "protocol_sha256": protocol_sha(),
                   "release_sha256": config["release_sha256"], "assets_sha256": config["assets_sha256"],
                   "subject": subject, "route": route, "phase": phase, "train_seed": seed,
                   "config_id": config_id, "epoch": epoch, "aggregation": aggregation, "group": group,
                   "oracle_prior": oracle_prior, "ordered_ids": ids, "input_sha256": input_sha,
                   "repeats": repeats, "engine": engine.metadata,
                   "checkpoint_sha256": sha(checkpoint / "model.json") if checkpoint else None,
                   "model_sha256": sha(checkpoint / "model.safetensors") if checkpoint else None}
        fingerprint = ensure_binding(output, binding)
        records = []
        start = time.time()
        for index, image_id in enumerate(ids):
            dest = output / "stimuli" / f"{index:04d}"
            if (dest / "record.json").exists():
                records.append(verify_record(output, index, image_id, fingerprint, repeats))
                continue
            if stop_after is not None and len(records) >= stop_after:
                break
            generators = make_generators(engine.torch, engine.device, phase, image_id, repeats)
            before = np.stack([g.get_state().cpu().numpy() for g in generators])
            images, conditions, trace = engine.render(inputs[index], generators, oracle=bool(oracle_prior))
            after = np.stack([g.get_state().cpu().numpy() for g in generators])
            noise = bind_noise(root / "assets/noise_bank", phase, image_id, before, after, trace)
            staging_root = output / ".staging"
            staging_root.mkdir(exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix=f"{index:04d}-", dir=staging_root))
            relative = Path("stimuli") / f"{index:04d}"
            np.savez(staging / "rng.npz", before=before, after=after)
            np.savez(staging / "conditions.npz", **conditions)
            rows = []
            from PIL import Image
            for repeat, im in enumerate(images):
                filename = f"repeat-{repeat:02d}.png"
                im.save(staging / filename)
                with Image.open(staging / filename) as reopened:
                    if not np.array_equal(np.asarray(im), np.asarray(reopened)):
                        raise ValueError("PNG read-back changed pixels")
                rows.append({"index": index, "image_id": image_id, "repeat": repeat,
                             "path": str(relative / filename), "sha256": sha(staging / filename)})
            record = {"index": index, "image_id": image_id, "binding_sha256": fingerprint,
                      "images": rows, "noise": noise, "noise_sha256": canonical_sha(noise),
                      "condition_sha256": {k: array_sha(v) for k, v in conditions.items()},
                      "files": [{"path": str(relative / name), "sha256": sha(staging / name)}
                                for name in ("rng.npz", "conditions.npz")]}
            atomic_json(staging / "record.json", record)
            for p in staging.iterdir():
                with p.open("rb") as f:
                    os.fsync(f.fileno())
            fsync_directory(staging)
            dest.parent.mkdir(exist_ok=True)
            os.replace(staging, dest)
            fsync_directory(dest.parent)
            records.append(record)
            atomic_json(output / "progress.json", {"completed_stimuli": len(records), "expected": len(ids),
                        "elapsed_seconds": time.time() - start, "updated_unix": time.time()})
        manifest = {"schema": "tsg-reconstruction-generation-manifest", "complete": len(records) == len(ids),
                    "binding_sha256": fingerprint, "input_sha256": input_sha, "protocol_sha256": protocol_sha(),
                    "num_stimuli": len(ids), "num_repeats": repeats, "num_images": len(records) * repeats,
                    "stimuli": records, "images": [r for rec in records for r in rec["images"]]}
        atomic_json(output / ("manifest.json" if manifest["complete"] else "partial.json"), manifest)
        return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--route", choices=ROUTES)
    p.add_argument("--subject", type=int, choices=range(1, 11), default=8)
    p.add_argument("--phase", choices=("development", "formal"), required=True)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--config-id")
    p.add_argument("--epoch", type=int)
    p.add_argument("--aggregation", choices=("mean80", "mean4", "shuffle_mean80"), default="mean80")
    p.add_argument("--group", type=int)
    p.add_argument("--oracle-prior", choices=("hive_h14", "hive_rn50", "vieeg_paper", "vieeg_release"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--stop-after", type=int)
    a = p.parse_args(argv)
    from .assets import load_config
    generate(load_config(a.config), a.route, a.subject, a.phase, a.seed, config_id=a.config_id,
             epoch=a.epoch, aggregation=a.aggregation, group=a.group, device=a.device,
             stop_after=a.stop_after, oracle_prior=a.oracle_prior)


if __name__ == "__main__":
    main()
