"""Complete EEG training with immutable bindings and epoch-atomic recovery.

Only the configured output tree is written. Development always trains to epoch 80;
formal training starts fresh and stops at the selected epoch while retaining
the 80-epoch learning-rate horizon. Candidate weights and rolling full state
are separate, so every declared generated-image candidate remains available.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import hashlib
import importlib.metadata
import math
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from .io import atomic_json, canonical_sha, ensure_binding, fsync_directory, read_json, sha, tree_manifest, write_once
from .models import build_model, prior_spec, seed_everything
from .protocol import DEV_SEEDS, EPOCHS, FORMAL_SEEDS, HORIZON, PCA_SHA256, ROUTES, protocol_sha, route_config, validate_config
from .selection import development_root, selection_path, verify_locked

STATE_SCHEMA = "tsg-reconstruction-epoch-training-state"


def state_sha(state):
    entries = {}
    for key, value in sorted(state.items()):
        x = value.detach().cpu().contiguous()
        entries[key] = {"shape": list(x.shape), "dtype": str(x.dtype),
                        "sha256": hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()}
    return canonical_sha(entries)


def rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "cpu": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["cpu"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("CUDA RNG device count differs from checkpoint")
        torch.cuda.set_rng_state_all(state["cuda"])


def _encode(value, tensors):
    if isinstance(value, torch.Tensor):
        key = f"t{len(tensors)}"
        tensors[key] = value.detach().cpu().contiguous().clone()
        return {"type": "tensor", "key": key}
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Object arrays are not valid training state")
        return {"type": "array", "dtype": value.dtype.str, "shape": list(value.shape),
                "bytes": base64.b64encode(value.tobytes()).decode("ascii")}
    if isinstance(value, dict):
        return {"type": "dict", "items": [[_encode(k, tensors), _encode(v, tensors)] for k, v in value.items()]}
    if isinstance(value, (tuple, list)):
        return {"type": type(value).__name__, "items": [_encode(v, tensors) for v in value]}
    if isinstance(value, np.generic):
        return _encode(value.item(), tensors)
    if value is None or isinstance(value, (str, int, float, bool)):
        return {"type": "scalar", "value": value}
    raise TypeError(f"Unsupported safe state type: {type(value)}")


def _decode(value, tensors):
    kind = value["type"]
    if kind == "tensor":
        return tensors[value["key"]]
    if kind == "array":
        dtype = np.dtype(value["dtype"])
        if dtype.hasobject:
            raise ValueError("Object arrays are forbidden")
        return np.frombuffer(base64.b64decode(value["bytes"]), dtype=dtype).copy().reshape(value["shape"])
    if kind == "dict":
        return {_decode(k, tensors): _decode(v, tensors) for k, v in value["items"]}
    if kind in ("tuple", "list"):
        values = [_decode(v, tensors) for v in value["items"]]
        return tuple(values) if kind == "tuple" else values
    if kind == "scalar":
        return value["value"]
    raise ValueError(f"Unknown safe state node: {kind}")


def _sync_files(directory):
    for path in Path(directory).iterdir():
        if path.is_file():
            with path.open("rb") as f:
                os.fsync(f.fileno())
    fsync_directory(directory)


def save_epoch(output, model, optimizer, scheduler, binding, *, epoch, global_step, history):
    parent = Path(output) / "rolling"
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / f"epoch-{epoch:03d}"
    if dest.exists():
        raise FileExistsError(dest)
    staging = Path(tempfile.mkdtemp(prefix=".state-", dir=parent))
    value = {"model": model.brain_state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "rng": rng_state(), "epoch": epoch,
             "global_step": global_step, "history": history, "binding": binding}
    tensors = {}
    tree = _encode(value, tensors)
    save_file(tensors, str(staging / "state.safetensors"))
    atomic_json(staging / "state.json", {"schema": STATE_SCHEMA, "tree": tree,
                "tensor_sha256": sha(staging / "state.safetensors")})
    _sync_files(staging)
    os.replace(staging, dest)
    fsync_directory(parent)
    atomic_json(Path(output) / "latest.json", {"checkpoint": str(dest.relative_to(output)), "epoch": epoch,
                "global_step": global_step, "metadata_sha256": sha(dest / "state.json")})
    # Keep two committed full states. Candidate model-only exports are never
    # deleted here. A crash between rename and latest.json is recoverable.
    for old in sorted(parent.glob("epoch-[0-9][0-9][0-9]"))[:-2]:
        if old.is_symlink():
            raise ValueError("Refuse checkpoint cleanup through a symlink")
        shutil.rmtree(old)
    return dest


def restore_epoch(output, model, optimizer, scheduler, binding):
    output = Path(output)
    candidates = sorted((output / "rolling").glob("epoch-[0-9][0-9][0-9]"))
    latest_path = output / "latest.json"
    if not candidates:
        if latest_path.exists():
            raise ValueError("Latest checkpoint receipt exists without committed state")
        return None
    latest = read_json(latest_path) if latest_path.exists() else None
    if latest:
        relative = Path(latest["checkpoint"])
        if relative.is_absolute() or ".." in relative.parts or relative.parent != Path("rolling"):
            raise ValueError("Unsafe resume checkpoint path")
        if sha(output / relative / "state.json") != latest["metadata_sha256"]:
            raise ValueError("Latest checkpoint metadata changed")
    current = candidates[-1]
    meta = read_json(current / "state.json")
    if meta.get("schema") != STATE_SCHEMA or sha(current / "state.safetensors") != meta["tensor_sha256"]:
        raise ValueError("Checkpoint state checksum/schema mismatch")
    state = _decode(meta["tree"], load_file(str(current / "state.safetensors")))
    if state["binding"] != binding:
        raise ValueError("Cannot resume after data, source, prior, seed or optimizer contract changes")
    epoch, step = state["epoch"], state["global_step"]
    if current.name != f"epoch-{epoch:03d}" or step != epoch * binding["steps_per_epoch"]:
        raise ValueError("Resume epoch/optimizer-step accounting mismatch")
    if latest and epoch not in (latest["epoch"], latest["epoch"] + 1):
        raise ValueError("Uncommitted checkpoint sequence contains a gap")
    if len(state["history"]) != epoch or (epoch and state["history"][-1]["epoch"] != epoch):
        raise ValueError("Checkpoint history is incomplete")
    model.load_brain_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"])
    atomic_json(output / "latest.json", {"checkpoint": str(current.relative_to(output)), "epoch": epoch,
                "global_step": step, "metadata_sha256": sha(current / "state.json")})
    atomic_json(output / "history.json", state["history"])
    return state


def optimizer_contract(route_id, lr):
    route = ROUTES[route_id]
    if route["family"] == "vieeg" and route["objective"] == "native":
        return {"optimizer": "Adam", "lr": lr, "betas": [.5, .999], "eps": 1e-8, "weight_decay": 0.,
                "max_grad_norm": None, "scheduler": "epoch_cosine", "horizon_epochs": HORIZON,
                "warmup_steps": 0, "precision": "FP32", "temperature": "learned_log_1_over_.07_unclamped"}
    native_tsg = route["family"] == "tsg_eeg" and route["objective"] == "native"
    return {"optimizer": "AdamW", "lr": lr, "betas": [.9, .995], "eps": 1e-8, "weight_decay": .05,
            "max_grad_norm": 1., "scheduler": "positive_warmup_cosine" if native_tsg else "hive_warmup_cosine",
            "horizon_epochs": HORIZON, "warmup_steps": 10,
            "decay_exclusions": "LayerNorm and Linear.bias" if native_tsg else "HIVE LayerNorm and bias/norm name patterns",
            "precision": "BF16 encoder; FP32 head/loss/masters" if native_tsg else "BF16 forward; FP32 branch/condition normalization, logits, loss, masters and Adam state",
            "image_teacher_precision": "FP32" if native_tsg else "BF16 forward; FP32 condition normalization",
            "temperature": "two_learned_log_1_over_.07_clamped_1_100" if native_tsg else "learned_2.6592_unclamped"}


def parameter_groups(model, *, native_tsg=False):
    excluded = set()
    for module in model.modules():
        if isinstance(module, nn.LayerNorm) or (native_tsg and isinstance(module, nn.Linear)):
            params = module.parameters(recurse=False) if isinstance(module, nn.LayerNorm) else (() if module.bias is None else (module.bias,))
            excluded.update(map(id, params))
    patterns = (r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)")
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        omit = id(parameter) in excluded or (not native_tsg and any(re.search(p, name.lower()) for p in patterns))
        (no_decay if omit else decay).append(parameter)
    return [{"params": decay, "weight_decay": .05}, {"params": no_decay, "weight_decay": 0.}]


def lr_multiplier(step, total_steps, *, positive=False, warmup=10):
    if step < 0 or total_steps <= warmup:
        raise ValueError("Invalid scheduler horizon or step")
    if step < warmup:
        return (step + int(positive)) / warmup
    progress = min(1., (step - warmup) / (total_steps - warmup))
    return .5 * (1. + math.cos(math.pi * progress))


def make_optimizer(model, route_id, lr, steps_per_epoch):
    contract = optimizer_contract(route_id, lr)
    if contract["optimizer"] == "Adam":
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr,
                                     betas=tuple(contract["betas"]), eps=contract["eps"], weight_decay=0.)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=HORIZON)
    else:
        positive = contract["scheduler"] == "positive_warmup_cosine"
        optimizer = torch.optim.AdamW(parameter_groups(model, native_tsg=positive), lr=lr,
                                      betas=tuple(contract["betas"]), eps=contract["eps"])
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,
            lambda step: lr_multiplier(step, HORIZON * steps_per_epoch, positive=positive))
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("Optimizer must cover every trainable parameter exactly once")
    return optimizer, scheduler, contract


def source_fingerprints(config, route_id=None):
    """Bind the installed scientific code and only the requested upstream family."""
    from tsgeeg import models as tsg_models
    family = ROUTES[route_id]["family"] if route_id else None
    result = {"reconstruction": tree_manifest(Path(__file__).parent, {".py"})}
    root = Path(config["hive_source"]) / "main"
    names = ["models_adapter.py", "layers.py"]
    if family in (None, "hive"):
        names += ["models_clip.py", "models_brain.py"]
        result["hive_atm"] = tree_manifest(root / "atm", {".py"})
    result["hive"] = {name: {"sha256": sha(root / name), "bytes": (root / name).stat().st_size} for name in names}
    if family in (None, "tsg_eeg"):
        source = Path(tsg_models.__file__).resolve().parent
        result["tsg_eeg"] = tree_manifest(source, {".py"})
    if family in (None, "vieeg"):
        from tsgeeg_baselines.methods import vieeg
        result["vieeg_adapter"] = {"sha256": sha(vieeg.__file__)}
        result["vieeg"] = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                           for p in vieeg._find_native_model_files(config["vieeg_source"])}
    return result


def training_dir(config, route_id, subject, phase, seed, config_id=None):
    if phase == "development":
        return development_root(config, route_id, subject, config_id, seed) / "training"
    return Path(config["root"]) / "formal" / route_id / f"sub-{subject:02d}" / f"seed-{seed}" / "training"


def export_model(path, model, binding, epoch):
    path = Path(path)
    state = model.brain_state_dict()
    state_digest = state_sha(state)
    metadata = {k: binding[k] for k in ("route_id", "subject", "phase", "seed", "config_id", "protocol_sha256")}
    metadata.update(epoch=epoch, binding=binding, binding_sha256=canonical_sha(binding),
                    state_sha256=state_digest, teacher_state_sha256=state_sha(model.teacher.state_dict()))
    if path.exists():
        old = read_json(path / "model.json")
        if sha(path / "model.safetensors") != old["model_sha256"] or state_sha(load_file(str(path / "model.safetensors"))) != state_digest:
            raise ValueError("Immutable candidate model differs on replay")
        metadata["model_sha256"] = old["model_sha256"]
        if old != metadata:
            raise ValueError("Immutable candidate model metadata differs on replay")
        return old
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".model-", dir=path.parent))
    save_file(state, str(staging / "model.safetensors"))
    metadata["model_sha256"] = sha(staging / "model.safetensors")
    atomic_json(staging / "model.json", metadata)
    _sync_files(staging)
    os.replace(staging, path)
    fsync_directory(path.parent)
    return metadata


def fit(model, batch_indices, load_batch, optimizer, scheduler, output, binding, *, target_epoch,
        contract, save_epochs=EPOCHS, stop_after_epoch=None):
    """Train/resume one bound trajectory. Batches use a stateless epoch RNG."""
    output = Path(output)
    ensure_binding(output, binding)
    frozen_sha = state_sha(model.teacher.state_dict())
    initial_sha = state_sha(model.brain_state_dict())
    state = restore_epoch(output, model, optimizer, scheduler, binding)
    if state is None:
        epoch, step, history = 0, 0, []
        write_once(output / "initialization.json", {"state_sha256": initial_sha, "teacher_sha256": frozen_sha})
        save_epoch(output, model, optimizer, scheduler, binding, epoch=0, global_step=0, history=[])
    else:
        epoch, step, history = state["epoch"], state["global_step"], state["history"]
        initial = read_json(output / "initialization.json")
        if initial["teacher_sha256"] != frozen_sha:
            raise ValueError("Frozen teacher differs from the original training run")
    endpoint = target_epoch if stop_after_epoch is None else min(target_epoch, stop_after_epoch)
    if not 0 <= epoch <= endpoint <= target_epoch <= HORIZON:
        raise ValueError("Invalid training/resume endpoint")
    while epoch < endpoint:
        model.train()
        if model.teacher.training or any(p.requires_grad for p in model.teacher.parameters()):
            raise ValueError("Teacher must remain frozen and in eval mode")
        indices = batch_indices(epoch)
        if len(indices) != binding["steps_per_epoch"]:
            raise ValueError("Epoch batch count changed")
        visited = np.concatenate(indices).astype(np.int64)
        if len(np.unique(visited)) != len(visited) or canonical_sha(sorted(visited.tolist())) != binding["fit_indices_sha256"]:
            raise ValueError("Epoch contains repeated, missing or foreign training rows")
        totals, samples = {}, 0
        started = time.monotonic()
        for rows in indices:
            batch = load_batch(rows)
            if len(rows) < 2:
                raise ValueError("NCE batch must contain at least two images")
            optimizer.zero_grad(set_to_none=True)
            losses = model.compute_loss(batch["eeg"], batch["visual"], raw5=batch.get("raw5"),
                                        alpha_mse=binding["candidate"]["alpha_mse"])
            if not all(bool(torch.isfinite(v)) for v in losses.values()):
                raise FloatingPointError("Nonfinite training loss")
            losses["loss"].backward()
            if contract["max_grad_norm"] is not None:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                               contract["max_grad_norm"], error_if_nonfinite=True)
            elif any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError("Nonfinite native ViEEG gradients")
            optimizer.step()
            if contract["scheduler"] != "epoch_cosine":
                scheduler.step()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.) + float(value.detach()) * len(rows)
            samples += len(rows)
            step += 1
        if samples != binding["training_count"]:
            raise ValueError("An epoch did not visit each true training image once")
        if contract["scheduler"] == "epoch_cosine":
            scheduler.step()
        epoch += 1
        if step != epoch * binding["steps_per_epoch"]:
            raise ValueError("Optimizer update accounting mismatch")
        row = {"epoch": epoch, "global_step": step, "samples": samples,
               "losses": {k: v / samples for k, v in totals.items()}, "next_lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        if state_sha(model.teacher.state_dict()) != frozen_sha:
            raise ValueError("Frozen teacher weights/buffers changed")
        # Export first: after a crash before the state commit the replay must
        # reproduce these exact weights; after the commit they already exist.
        if binding["phase"] == "development" and epoch in save_epochs:
            export_model(output / "candidates" / f"epoch-{epoch:03d}", model, binding, epoch)
        if epoch == target_epoch:
            export_model(output / "final", model, binding, epoch)
        save_epoch(output, model, optimizer, scheduler, binding, epoch=epoch, global_step=step, history=history)
        atomic_json(output / "history.json", history)
        atomic_json(output / "progress.json", {**row, "target_epoch": target_epoch, "horizon": HORIZON,
                    "epoch_seconds": time.monotonic() - started, "binding_sha256": canonical_sha(binding)})
        print({"route": binding["route_id"], "subject": binding["subject"], "seed": binding["seed"], **row}, flush=True)
    if epoch == target_epoch:
        # Repair sidecars if a crash happened after the last durable epoch.
        model_receipt = export_model(output / "final", model, binding, epoch)
        write_once(output / "completed.json", {"complete": True, "epoch": epoch, "global_step": step,
                   "binding_sha256": canonical_sha(binding), "model_sha256": model_receipt["model_sha256"],
                   "teacher_unchanged": True, "scheduler_horizon": HORIZON})
    return history


def run(config, route_id, subject, phase, seed, config_id=None, device="cuda:0", stop_after_epoch=None):
    from .data import EpisodeSchedule, PreparedData
    if (phase == "development" and seed not in DEV_SEEDS) or (phase == "formal" and seed not in FORMAL_SEEDS):
        raise ValueError("Seed is outside the declared phase")
    if phase not in ("development", "formal") or subject not in range(1, 11):
        raise ValueError("Invalid phase/subject")
    selection, development_bindings = None, []
    if phase == "formal":
        selection, development_bindings = verify_locked(config, route_id, subject)
        if not selection.get("complete") or selection["protocol_sha256"] != protocol_sha() or selection["candidate_count"] != 48:
            raise ValueError("Formal training requires the complete locked development selection")
        if selection["route_id"] != route_id or selection["subject"] != subject:
            raise ValueError("Selection route/subject mismatch")
        if config_id is not None and config_id != selection["config_id"]:
            raise ValueError("Formal config cannot override development selection")
        config_id = selection["config_id"]
        target_epoch = selection["selected_epoch"]
        if target_epoch not in EPOCHS:
            raise ValueError("Formal selected epoch was not a declared candidate")
    else:
        target_epoch = HORIZON
    candidate = route_config(route_id, config_id)
    route = ROUTES[route_id]
    data_root = config.get("data_root", config.get("prepared_root"))
    if not data_root:
        raise ValueError("Campaign must name data_root")
    data = PreparedData(data_root, subject, channels=route["montage"])
    eeg = data.eeg("train")
    fit_indices = data.split_indices("fit" if phase == "development" else "formal")
    schedule = EpisodeSchedule(data.image_ids, data.concept_ids, fit_indices, batch_size=1024, seed=seed)
    spec, _ = prior_spec(config, route_id)
    train_ids_sha = sha(data.shared / "train_ids.json")
    if spec["train_ids_sha256"] != train_ids_sha or sha(spec["train_visual"]) != spec["train_visual_sha256"]:
        raise ValueError("Visual cache content/order differs from independently bound training rows")
    visual = np.load(spec["train_visual"], mmap_mode="r", allow_pickle=False)
    if len(visual) != 16540 or visual.dtype != np.float32:
        raise ValueError("Invalid visual cache cardinality/dtype")
    raw5 = None
    if route["family"] == "tsg_eeg":
        assets = config["assets"]
        if sha(assets["tsg_raw_path"]) != assets["tsg_raw_sha256"] or sha(assets["pca_path"]) != PCA_SHA256:
            raise ValueError("TSG-EEG raw targets or development-fitted PCA changed")
        if assets["tsg_raw_ids_sha256"] != train_ids_sha:
            raise ValueError("TSG-EEG five-depth targets are not bound to canonical image order")
        raw5 = np.load(assets["tsg_raw_path"], mmap_mode="r", allow_pickle=False)
        if raw5.shape != (16540, 5, 256) or raw5.dtype != np.float32:
            raise ValueError("TSG-EEG targets must be raw FP32 [16540,5,256]")
    model = build_model(config, route_id, device, seed)
    optimizer, scheduler, contract = make_optimizer(model, route_id, candidate["lr"], len(schedule))
    binding = {"schema": STATE_SCHEMA, "protocol_sha256": protocol_sha(), "route_id": route_id,
        "route": route, "subject": subject, "phase": phase, "seed": seed, "config_id": config_id,
        "candidate": candidate, "target_epoch": target_epoch, "horizon": HORIZON, "steps_per_epoch": len(schedule),
        "training_count": len(fit_indices), "optimizer": contract, "batch_algorithm": schedule.algorithm,
        "fit_indices_sha256": canonical_sha(fit_indices.tolist()), "train_ids_sha256": train_ids_sha,
        "data_receipt_sha256": sha(data.subject_root / "receipt.json"),
        "shared_receipt_sha256": sha(data.shared / "receipt.json"),
        "visual_sha256": spec["train_visual_sha256"],
        "prior_manifest": read_json(spec["manifest"]) if isinstance(spec["manifest"], str) else spec["manifest"],
        "teacher_sha256": state_sha(model.teacher.state_dict()), "sources": source_fingerprints(config, route_id),
        "versions": {n: importlib.metadata.version(n) for n in ("torch", "numpy", "safetensors", "transformers", "diffusers", "einops")}}
    if raw5 is not None:
        binding["tsg_raw_sha256"] = config["assets"]["tsg_raw_sha256"]
        binding["pca_sha256"] = PCA_SHA256
    if selection:
        binding["selection_sha256"] = sha(selection_path(config, route_id, subject))
        invariant_keys = ("route_id", "route", "subject", "protocol_sha256", "candidate", "optimizer", "horizon",
                          "batch_algorithm", "train_ids_sha256", "data_receipt_sha256", "shared_receipt_sha256",
                          "visual_sha256", "prior_manifest", "teacher_sha256", "sources", "versions",
                          "tsg_raw_sha256", "pca_sha256")
        for development_binding in development_bindings:
            for key in invariant_keys:
                if binding.get(key) != development_binding.get(key):
                    raise ValueError(f"Formal refit differs from its selected development contract: {key}")
    output = training_dir(config, route_id, subject, phase, seed, config_id)
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / ".train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    def load_batch(rows):
        batch = {"eeg": torch.from_numpy(np.array(eeg[rows], copy=True)).to(device),
                 "visual": torch.from_numpy(np.array(visual[rows], copy=True)).to(device)}
        if raw5 is not None:
            batch["raw5"] = torch.from_numpy(np.array(raw5[rows], copy=True)).to(device)
        return batch
    try:
        return fit(model, schedule.batches, load_batch, optimizer, scheduler, output, binding,
                   target_epoch=target_epoch, contract=contract, stop_after_epoch=stop_after_epoch)
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--route", choices=tuple(ROUTES), required=True)
    parser.add_argument("--subject", type=int, choices=range(1, 11), required=True)
    parser.add_argument("--phase", choices=("development", "formal"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--config-id", choices=("c0", "c1", "c2"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop-after-epoch", type=int, help="Operational stop; never changes scheduler horizon")
    args = parser.parse_args(argv)
    if not args.device.startswith("cuda") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Production training requires exactly one exposed CUDA device")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Production training requires native BF16 support")
    from .assets import load_config
    config = validate_config(load_config(args.config))
    run(config, args.route, args.subject, args.phase, args.seed,
        args.config_id, args.device, args.stop_after_epoch)


if __name__ == "__main__":
    main()
