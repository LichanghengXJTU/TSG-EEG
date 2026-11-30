#!/usr/bin/env python3
"""Frozen HIVE recipe, subject-bound EEG-only generation, resumable at complete stimuli.

No image, test visual feature, or reference-image path is accepted by this CLI.
Conditions are computed once with the published adapter, without normalization.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

import numpy as np

PROTOCOL = {
    "name": "HIVE-paper-specified-multisub",
    "num_repeats": 10,
    "resolution": 512,
    "num_inference_steps": 4,
    "guidance_scale": 0.0,
    "ip_scale": 1.0,
    "empty_prompt": "",
    "condition_route": "raw_brain_then_published_adapter_once_then_proj",
    "dtype": "bfloat16",
    "output_type": "pil",
    "scheduler_class": "EulerAncestralDiscreteScheduler",
    "rng": "one_continuous_cuda_generator_per_seed_ordered_stimulus_batch10",
}


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(value.tobytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def tree_manifest(directory, suffixes=None):
    directory = Path(directory)
    rows = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        if suffixes is not None and path.suffix not in suffixes:
            continue
        rows[str(path.relative_to(directory))] = {"sha256": file_sha(path), "bytes": path.stat().st_size}
    if not rows:
        raise RuntimeError(f"Empty model/source asset directory: {directory}")
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source-dir", "eeg-npy", "ids-json", "brain-model", "prior", "turbo", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--subject", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--mode", choices=("generate", "preflight"), default="generate")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--asset-manifest", type=Path, help="Optional verified deployment manifest, recorded by SHA256.")
    parser.add_argument("--stop-after", type=int, help="Operational interruption after this many committed stimuli; protocol is unchanged.")
    return parser.parse_args(argv)


def load_inputs(args):
    receipt_path = args.eeg_npy.parent / "data_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    training = json.loads((args.brain_model.parent / "completed.json").read_text())
    if (receipt["subject"] != args.subject or training["subject"] != args.subject
            or training["seed"] != args.seed):
        raise ValueError("EEG or trained checkpoint belongs to another subject")
    if receipt["splits"]["test"]["eeg_sha256"] != file_sha(args.eeg_npy):
        raise ValueError("EEG differs from subject preparation receipt")
    if receipt["splits"]["test"]["ids_sha256"] != file_sha(args.ids_json):
        raise ValueError("Image ordering differs from subject preparation receipt")
    eeg = np.load(args.eeg_npy, allow_pickle=False)
    payload = json.loads(args.ids_json.read_text())
    ids = payload["image_ids"] if isinstance(payload, dict) else payload
    if eeg.shape != (200, 17, 250) or eeg.dtype != np.float32:
        raise ValueError(f"Expected float32 EEG [200,17,250], found {eeg.dtype} {eeg.shape}")
    if not np.isfinite(eeg).all():
        raise ValueError("EEG contains nonfinite values")
    if not isinstance(ids, list) or len(ids) != 200 or len(set(ids)) != 200:
        raise ValueError("Expected 200 unique ordered image IDs")
    if any(not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", x) or x in (".", "..") for x in ids):
        raise ValueError("Image IDs must be safe filename components, without paths")
    if args.seed not in range(2025, 2030):
        raise ValueError("This frozen experiment permits seeds 2025 through 2029")
    return eeg, ids


class Engine:
    def __init__(self, args):
        # Network fetches are forbidden for formal generation, including evaluation-free imports.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        sys.path.insert(0, str(args.source_dir.resolve()))
        import torch
        from diffusers import StableDiffusionXLPipeline
        from diffusers.training_utils import free_memory, set_seed
        from main.models_clip import BrainCLIPModel
        from main.models_adapter import FusionEncoderModel, IPProjectionModel, IPAttnAdapterModel

        self.torch = torch
        self.subject = args.subject
        self.device = torch.device(args.device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The fixed generation protocol requires CUDA")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        set_seed(args.seed)
        self.brain = BrainCLIPModel.from_pretrained(str(args.brain_model), local_files_only=True)
        expected_brain = {"brain_backbone": "brain_mlp", "brain_channels": 17,
                          "brain_sequence_length": 250, "hidden_size": 1024}
        for key, expected in expected_brain.items():
            if getattr(self.brain.config, key) != expected:
                raise RuntimeError(f"Brain checkpoint {key} does not match the frozen EEG input contract")
        self.fusion = FusionEncoderModel.from_pretrained(str(args.prior), subfolder="fusion_encoder", local_files_only=True)
        self.proj = IPProjectionModel.from_pretrained(str(args.prior), subfolder="proj", local_files_only=True)
        self.pipe = StableDiffusionXLPipeline.from_pretrained(str(args.turbo), local_files_only=True)
        self.attn = IPAttnAdapterModel.from_pretrained(str(args.prior), subfolder="attn_adapter", local_files_only=True)
        self.attn.bind_unet(self.pipe.unet)
        for model in (self.brain, self.fusion, self.proj, self.attn):
            model.requires_grad_(False).eval().to(self.device, torch.bfloat16)
        self.pipe.to(self.device, torch.bfloat16)
        for component in self.pipe.components.values():
            if isinstance(component, torch.nn.Module):
                component.requires_grad_(False).eval()
        self.pipe.set_progress_bar_config(disable=True)
        if self.pipe.scheduler.__class__.__name__ != PROTOCOL["scheduler_class"]:
            raise RuntimeError(f"Unexpected scheduler: {type(self.pipe.scheduler).__name__}")
        for processor in self.attn.attn_processors.values():
            if processor.scale != 1.0:
                raise RuntimeError(f"Published IP scale is {processor.scale}, expected 1.0")
        proj_config = json.loads((args.prior / "proj/config.json").read_text())
        for field in ("embed_dim", "cross_attention_dim", "sequence_length"):
            if field not in proj_config:
                raise RuntimeError(f"Published projection config omits required field {field}")
        self.proj_shape = [1, int(proj_config["sequence_length"]), int(proj_config["cross_attention_dim"])]
        if int(proj_config["embed_dim"]) != 1024:
            raise RuntimeError("Published projection is incompatible with the 1024-dimensional EEG contract")
        if self.proj_shape[2] != self.pipe.unet.config.cross_attention_dim:
            raise RuntimeError("Projection cross-attention dimension disagrees with Turbo UNet")
        # Match the official build_reconstruction.py prompt encoder construction.
        text_pipe = StableDiffusionXLPipeline.from_pretrained(str(args.turbo), unet=None, vae=None, local_files_only=True)
        text_pipe.to(self.device, torch.bfloat16)
        for component in text_pipe.components.values():
            if isinstance(component, torch.nn.Module):
                component.requires_grad_(False).eval()
        with torch.inference_mode():
            self.prompt, _, self.pooled, _ = text_pipe.encode_prompt(
                "", device=self.device, do_classifier_free_guidance=False, num_images_per_prompt=1)
        text_pipe.to("cpu")
        del text_pipe
        free_memory()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.metadata = {
            "proj_config": proj_config,
            "validated_ip_shape": self.proj_shape,
            "scheduler_config": dict(self.pipe.scheduler.config),
            "vae_config": dict(self.pipe.vae.config),
            "cuda_device": torch.cuda.get_device_name(self.device),
            "cuda_capability": list(torch.cuda.get_device_capability(self.device)),
            "torch_cuda": torch.version.cuda,
            "packages": {name: importlib.metadata.version(name) for name in (
                "torch", "transformers", "diffusers", "accelerate", "numpy", "Pillow")},
            "prompt_sha256": array_sha(self.prompt.float().cpu().numpy()),
            "pooled_prompt_sha256": array_sha(self.pooled.float().cpu().numpy()),
        }

    def generator(self, seed):
        return self.torch.Generator(device=self.device).manual_seed(seed)

    def state(self, generator):
        return generator.get_state().cpu().numpy().copy()

    def restore(self, generator, state):
        if state.dtype != np.uint8 or state.ndim != 1:
            raise ValueError("Malformed CUDA generator state")
        generator.set_state(self.torch.from_numpy(state.copy()))

    def render(self, eeg, generator):
        torch = self.torch
        with torch.inference_mode():
            signal = torch.from_numpy(eeg[None].copy()).to(self.device, torch.bfloat16)
            subject_ids = torch.tensor([self.subject], device=self.device)
            zb = self.brain.get_brain_features(signal, subject_ids=subject_ids)
            if list(zb.shape) != [1, 1024]:
                raise RuntimeError(f"Unexpected raw brain shape: {tuple(zb.shape)}")
            zc = self.fusion.adapter(zb)
            ip = self.proj(zc)
            if list(ip.shape) != self.proj_shape:
                raise RuntimeError(f"Projection output {tuple(ip.shape)} differs from published config {self.proj_shape}")
            values = {"z_b": zb.float().cpu().numpy(), "z_c": zc.float().cpu().numpy(), "ip": ip.float().cpu().numpy()}
            if any(not np.isfinite(value).all() for value in values.values()):
                raise RuntimeError("Nonfinite conditioning value")
            images = self.pipe(
                height=512, width=512, generator=generator,
                prompt_embeds=self.prompt.expand(10, -1, -1),
                pooled_prompt_embeds=self.pooled.expand(10, -1),
                cross_attention_kwargs={"ip_hidden_states": ip.expand(10, -1, -1)},
                num_inference_steps=4, guidance_scale=0.0, output_type="pil",
            ).images
        if len(images) != 10 or any(image.size != (512, 512) for image in images):
            raise RuntimeError("Pipeline did not return ten 512x512 PIL images")
        return images, values


def make_binding(args, ids):
    # Hash actual weights as well as configs: changing a checkpoint cannot silently resume.
    result = {
        "schema_version": 1, "seed": args.seed, "subject": args.subject, "protocol": PROTOCOL,
        "prepared_receipt_sha256": file_sha(args.eeg_npy.parent / "data_receipt.json"),
        "eeg_sha256": file_sha(args.eeg_npy), "ordered_ids": ids,
        "source": tree_manifest(args.source_dir, {".py"}),
        "brain_model": tree_manifest(args.brain_model, {".json", ".safetensors", ".bin"}),
        "prior": tree_manifest(args.prior, {".json", ".safetensors", ".bin"}),
        "turbo": tree_manifest(args.turbo, {".json", ".txt", ".safetensors", ".bin", ".model"}),
        "generator_script_sha256": file_sha(Path(__file__)),
    }
    if args.asset_manifest:
        result["deployment_manifest_sha256"] = file_sha(args.asset_manifest)
    return result


def ensure_binding(output, binding):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "binding.json"
    if path.exists():
        if canonical_sha(json.loads(path.read_text())) != canonical_sha(binding):
            raise RuntimeError("Output directory is bound to different inputs/code/assets; refusing resume")
    else:
        if (output / "stimuli").exists():
            raise RuntimeError("Unbound existing stimulus directory; refusing ambiguous resume")
        atomic_json(path, binding)


def verify_record(output, index, image_id, fingerprint):
    path = output / "stimuli" / f"{index:04d}" / "record.json"
    record = json.loads(path.read_text())
    if record["index"] != index or record["image_id"] != image_id or record["binding_sha256"] != fingerprint:
        raise RuntimeError(f"Committed stimulus identity mismatch: {path}")
    if len(record["images"]) != 10 or [x["repeat"] for x in record["images"]] != list(range(10)):
        raise RuntimeError(f"Incomplete repeat group: {path}")
    for row in record["images"] + record["files"]:
        target = output / row["path"]
        if not target.resolve().is_relative_to(output.resolve()) or file_sha(target) != row["sha256"]:
            raise RuntimeError(f"Committed artifact checksum mismatch: {target}")
    return record


def commit_stimulus(engine, output, index, image_id, eeg, generator, fingerprint):
    staging_root = output / ".staging"
    staging_root.mkdir(exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{index:04d}-", dir=staging_root))
    relative_dir = Path("stimuli") / f"{index:04d}"
    before = engine.state(generator)
    started = time.time()
    images, conditions = engine.render(eeg, generator)
    after = engine.state(generator)
    np.save(staging / "rng_before.npy", before, allow_pickle=False)
    np.save(staging / "rng_after.npy", after, allow_pickle=False)
    np.savez(staging / "conditions.npz", **conditions)
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    rows = []
    for repeat, image in enumerate(images):
        filename = f"{image_id}-{repeat}.png"
        image.save(staging / filename)
        with Image.open(staging / filename) as reopened:
            if not engine.torch.equal(to_tensor(image), to_tensor(reopened)):
                raise RuntimeError("PNG read-back differs from the PIL uint8 evaluator input")
        rows.append({"repeat": repeat, "path": str(relative_dir / filename),
                     "sha256": file_sha(staging / filename), "width": 512, "height": 512})
    record = {
        "schema_version": 1, "index": index, "image_id": image_id,
        "binding_sha256": fingerprint, "images": rows,
        "conditions_file": str(relative_dir / "conditions.npz"),
        "condition_storage_dtype": "float32_exact_values_from_bfloat16",
        "condition_sha256": {name: array_sha(value) for name, value in conditions.items()},
        "condition_shapes": {name: list(value.shape) for name, value in conditions.items()},
        "rng_before_sha256": array_sha(before), "rng_after_sha256": array_sha(after),
        "rng_before_file": str(relative_dir / "rng_before.npy"),
        "rng_after_file": str(relative_dir / "rng_after.npy"),
        "png_tensor_parity": True, "elapsed_seconds": time.time() - started,
        "files": [{"path": str(relative_dir / name), "sha256": file_sha(staging / name)}
                  for name in ("conditions.npz", "rng_before.npy", "rng_after.npy")],
    }
    atomic_json(staging / "record.json", record)
    destination = output / relative_dir
    destination.parent.mkdir(exist_ok=True)
    # fsync each artifact and staging directory before the atomic directory commit.
    for path in staging.iterdir():
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
    descriptor = os.open(staging, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)
    os.replace(staging, destination)
    descriptor = os.open(destination.parent, os.O_RDONLY)
    os.fsync(descriptor)
    os.close(descriptor)
    return record


def run_sequence(engine, eeg, ids, output, binding, stop_after=None):
    ensure_binding(output, binding)
    fingerprint = canonical_sha(binding)
    (output / "stimuli").mkdir(exist_ok=True)
    expected_dirs = {f"{index:04d}" for index in range(len(ids))}
    found_dirs = {path.name for path in (output / "stimuli").iterdir()}
    if not found_dirs <= expected_dirs:
        raise RuntimeError("Output contains unexpected stimulus directories")
    # Only uncommitted staging artifacts are disposable; committed groups are immutable.
    staging_root = output / ".staging"
    if staging_root.exists():
        for path in staging_root.iterdir():
            if path.is_dir() and re.match(r"^\d{4}-", path.name):
                shutil.rmtree(path)
            else:
                raise RuntimeError(f"Unexpected staging entry: {path}")
    generator = engine.generator(binding["seed"])
    records = []
    missing_seen = False
    for index, image_id in enumerate(ids):
        destination = output / "stimuli" / f"{index:04d}"
        if destination.exists():
            if missing_seen:
                raise RuntimeError("Committed stimuli are not an ordered prefix")
            record = verify_record(output, index, image_id, fingerprint)
            if array_sha(engine.state(generator)) != record["rng_before_sha256"]:
                raise RuntimeError("Committed RNG stream is not continuous")
            engine.restore(generator, np.load(output / record["rng_after_file"], allow_pickle=False))
        else:
            missing_seen = True
            if stop_after is not None and index >= stop_after:
                break
            record = commit_stimulus(engine, output, index, image_id, eeg[index], generator, fingerprint)
        records.append(record)
        atomic_json(output / "progress.json", {
            "seed": binding["seed"], "subject": binding["subject"], "completed_stimuli": len(records), "total_stimuli": len(ids),
            "completed_images": 10 * len(records), "last_image_id": image_id,
            "updated_unix": time.time(), "peak_cuda_allocated_bytes": engine.torch.cuda.max_memory_allocated(engine.device),
            "peak_cuda_reserved_bytes": engine.torch.cuda.max_memory_reserved(engine.device),
        })
        print(json.dumps({"event": "stimulus_committed", "seed": binding["seed"], "index": index,
                          "image_id": image_id, "completed_images": len(records) * 10}), flush=True)
    result = {
        "schema_version": 1, "complete": len(records) == len(ids), "seed": binding["seed"], "subject": binding["subject"],
        "num_stimuli": len(records), "expected_stimuli": len(ids), "num_repeats": 10,
        "num_images": len(records) * 10, "binding_sha256": fingerprint,
        "protocol": PROTOCOL, "runtime": engine.metadata, "stimuli": records,
        "images": [dict(row, image_id=record["image_id"], index=record["index"])
                   for record in records for row in record["images"]],
    }
    atomic_json(output / "manifest.json", result)
    return result


def preflight(engine, eeg, ids, output, binding):
    """Compare continuous 2-stimulus generation with interrupted/replayed execution."""
    output.mkdir(parents=True, exist_ok=True)
    preflight_binding = dict(binding, preflight=True, ordered_ids=ids[:2])
    reference = run_sequence(engine, eeg[:2], ids[:2], output / "continuous", preflight_binding)
    resumed_output = output / "interrupted"
    run_sequence(engine, eeg[:2], ids[:2], resumed_output, preflight_binding, stop_after=1)
    # Simulate an interrupted group, including advanced RNG saved outside the commit area.
    partial = resumed_output / ".staging" / "0001-simulated_interruption"
    partial.mkdir(parents=True, exist_ok=True)
    (partial / "incomplete.png").write_bytes(b"uncommitted partial group")
    resumed = run_sequence(engine, eeg[:2], ids[:2], resumed_output, preflight_binding)
    comparisons = []
    for expected, actual in zip(reference["stimuli"], resumed["stimuli"]):
        checks = {
            "image_sha256_equal": [x["sha256"] for x in expected["images"]] == [x["sha256"] for x in actual["images"]],
            "condition_sha256_equal": expected["condition_sha256"] == actual["condition_sha256"],
            "rng_before_equal": expected["rng_before_sha256"] == actual["rng_before_sha256"],
            "rng_after_equal": expected["rng_after_sha256"] == actual["rng_after_sha256"],
            "png_tensor_parity": expected["png_tensor_parity"] and actual["png_tensor_parity"],
        }
        comparisons.append({"index": expected["index"], "checks": checks})
    passed = all(all(row["checks"].values()) for row in comparisons) and not partial.exists()
    result = {
        "passed": passed, "checks": comparisons, "partial_group_removed": not partial.exists(),
        "peak_cuda_allocated_bytes": engine.torch.cuda.max_memory_allocated(engine.device),
        "peak_cuda_reserved_bytes": engine.torch.cuda.max_memory_reserved(engine.device),
        "runtime": engine.metadata, "binding_sha256": canonical_sha(binding),
        "cross_host_signature": [{"index": row["index"], "image_id": row["image_id"],
            "conditions": row["condition_sha256"], "png_sha256": [item["sha256"] for item in row["images"]],
            "rng_after_sha256": row["rng_after_sha256"]} for row in reference["stimuli"]],
    }
    atomic_json(output / "preflight.json", result)
    if not passed:
        raise RuntimeError("Generation preflight failed; see preflight.json")
    return result


def main(argv=None):
    args = parse_args(argv)
    eeg, ids = load_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another generation process owns this output directory") from None
        print(json.dumps({"event": "hashing_assets", "seed": args.seed}), flush=True)
        binding = make_binding(args, ids)
        engine = Engine(args)
        binding["runtime_packages"] = engine.metadata["packages"]
        binding["torch_cuda"] = engine.metadata["torch_cuda"]
        if args.mode == "preflight":
            result = preflight(engine, eeg, ids, args.output, binding)
        else:
            result = run_sequence(engine, eeg, ids, args.output, binding, args.stop_after)
        print(json.dumps({"event": "finished", "mode": args.mode, "seed": args.seed,
                          "complete": result.get("complete", result.get("passed")),
                          "num_images": result.get("num_images")}), flush=True)


if __name__ == "__main__":
    main()
