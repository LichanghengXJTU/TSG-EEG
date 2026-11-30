"""Frozen ABC training and replay, with complete optimizer-step recovery."""
from __future__ import annotations

from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from tsgeeg.models.config import ModelConfig, TrainConfig
from .io import (ResumeStore, atomic_json, atomic_numpy, atomic_torch, code_hash,
                 cpu_state, digest, file_hash, restore_rng, rng_state, seed_everything)
from .losses import balanced_symmetric_nce
from tsgeeg.models.tsg import (Baseline, CorrectionHead, cell_correspondences,
                    corrected_log_posterior, factorized_scores)


def artifact_dir(run_root, task_id):
    if not task_id or '/' in task_id or '..' in task_id:
        raise ValueError("Invalid task identifier")
    return Path(run_root) / "artifacts" / task_id


def epoch_path(run_root, task_id, stage, epoch):
    return artifact_dir(run_root, task_id) / "epochs" / f"{stage}{epoch:02d}.pt"


def _save_epoch_file(path, payload):
    atomic_torch(path, payload)
    index_path = path.parent.parent / "epoch_index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    index[path.name] = file_hash(path)
    atomic_json(index_path, index)


def _read_epoch_file(path):
    index_path = path.parent.parent / "epoch_index.json"
    if not index_path.exists() or json.loads(index_path.read_text()).get(path.name) != file_hash(path):
        raise ValueError("Checkpoint integrity hash mismatch")
    return torch.load(path, map_location="cpu", weights_only=False)


def _verified_binding(run_root, task_id, payload=None):
    root = artifact_dir(run_root, task_id)
    binding = json.loads((root / "binding.json").read_text())
    task = json.loads((root / "task.json").read_text())
    if binding["task"] != task or task["task_id"] != task_id:
        raise ValueError("Checkpoint task provenance differs from its bound task")
    if payload is not None and digest(binding) != payload["binding_hash"]:
        raise ValueError("Checkpoint binding hash mismatch")
    return binding


def _same_data_scope(parent, current):
    for key in ("data_scope", "fit_indices_sha256", "pca_sha256", "visual_blocks", "grid_spec"):
        if parent.get(key) != current.get(key):
            raise ValueError(f"Dependency data/PCA scope mismatch: {key}")
    for key, sha in parent.get("input_sha256", {}).items():
        if current.get("input_sha256", {}).get(key) != sha:
            raise ValueError(f"Dependency input changed: {key}")


def load_baseline(run_root, task_id, *, stage="B", epoch=None, device="cpu"):
    epoch = (25 if stage == "A" else 10) if epoch is None else epoch
    path = epoch_path(run_root, task_id, stage, epoch)
    payload = _read_epoch_file(path)
    if payload["stage"] != stage or payload["epoch"] != epoch or payload["task_id"] != task_id:
        raise ValueError("Checkpoint identity mismatch")
    binding = _verified_binding(run_root, task_id, payload)
    if stage == "A":
        model = Baseline(payload["model_config"])
        model.load_state_dict(payload["model"], strict=True)
    else:
        a_path = epoch_path(run_root, payload["a_task_id"], "A", payload["a_epoch"])
        if file_hash(a_path) != payload["a_sha256"]:
            raise ValueError("B checkpoint's A dependency changed")
        model = load_baseline(run_root, payload["a_task_id"], stage="A",
                              epoch=payload["a_epoch"], device="cpu")
        parent = _verified_binding(run_root, payload["a_task_id"])
        if parent["task"]["source_subjects"] != binding["task"]["source_subjects"]:
            raise ValueError("A and B source subjects differ")
        _same_data_scope(parent["data"], binding["data"])
        with torch.no_grad():
            model.evidence_vectors.copy_(payload["evidence_vectors"])
    model.to(device)
    model.configure_stage("frozen")
    return model


def encode_cells(model, eeg, execution):
    size = int(execution.get("encoder_microbatch", 64)) or len(eeg)
    chunks = []
    for chunk in eeg.split(size):
        with torch.autocast(device_type=eeg.device.type, dtype=torch.bfloat16,
                            enabled=eeg.device.type == "cuda" and model.stage == "A"):
            if execution.get("encoder_checkpoint", False) and model.stage == "A" and torch.is_grad_enabled():
                chunks.append(checkpoint(model.encode_cells, chunk, use_reentrant=False, preserve_rng_state=True))
            else:
                chunks.append(model.encode_cells(chunk))
    return torch.cat(chunks)


def _optimizer(module, lr, config):
    return torch.optim.AdamW([p for p in module.parameters() if p.requires_grad],
        lr=lr, weight_decay=config.weight_decay, betas=config.betas, eps=config.eps)


def _finite_gradients(module):
    for name, parameter in module.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            raise FloatingPointError(f"Nonfinite gradient: {name}")


def posterior_diagnostics(logp):
    p = logp.detach().flatten(1).exp()
    return {"posterior_entropy": float(-(p * logp.detach().flatten(1)).sum(1).mean()),
            "posterior_gini": float((1 - p.square().sum(1)).mean()),
            "posterior_entropy_normalized": float(-(p * logp.detach().flatten(1)).sum(1).mean() / np.log(p.shape[1])),
            "effective_cells": float(p.square().sum(1).reciprocal().mean()),
            "effective_cell_fraction": float(p.square().sum(1).reciprocal().mean() / p.shape[1])}


def _feature_cache(model, banks, subjects, directory, execution, *, canonical=False, binding=None):
    """Rebuildable active-job cache. Index zero means fit_indices[0], never a filler."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    identity = digest({"binding": binding, "data": banks.binding(), "sources": list(subjects),
                       "fit_indices": banks.fit_indices.tolist(), "canonical": canonical,
                       "execution": execution})
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text())["identity"] != identity:
        raise ValueError("Frozen feature cache binding differs")
    atomic_json(manifest_path, {"identity": identity})
    values = {}
    size = int(execution.get("encoder_microbatch", 64)) or 64
    device = next(model.parameters()).device
    model.eval()
    for subject in subjects:
        path = directory / f"sub-{subject:02d}.npy"
        expected = (len(banks.fit_indices), model.stage_count, model.view_count, model.config.target_dim)
        if not path.exists():
            temporary = path.with_suffix(".building.npy")
            output = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=expected)
            with torch.no_grad():
                for start in range(0, len(banks.fit_indices), size):
                    ids = banks.fit_indices[start:start + size]
                    u = encode_cells(model, banks.eeg([subject], ids, device), execution)
                    value = model.canonical_z(u) if canonical else u
                    output[start:start + len(ids)] = value.cpu().numpy()
            output.flush()
            del output
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        values[subject] = np.load(path, mmap_mode="r", allow_pickle=False)
        if values[subject].shape != expected or values[subject].dtype != np.float32:
            raise ValueError("Frozen feature geometry mismatch")
    return values


def _config(task):
    mc = ModelConfig.from_value(task.get("model_config"))
    tc = TrainConfig.from_value({**task.get("hparams", {}), **task.get("train_config", {})})
    if not task.get("engineering_smoke"):
        mc.validate_production()
        tc.validate_production()
        stage = task.get("stage")
        if stage and "epochs" in task and task["epochs"] != getattr(tc, "epochs_" + stage.lower()):
            raise ValueError("Task budget differs from frozen stage budget")
    return mc, tc


def _binding(task, banks, execution, dependencies):
    return {"task": task, "data": banks.binding(), "execution": execution,
            "dependencies": dependencies, "code_sha256": code_hash(), "torch": torch.__version__}


def _resume_state(module, optimizer, scheduler, epoch, batch, step, sums, count, history,
                  epoch_start_evidence=None):
    return {"model": cpu_state(module), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "rng": rng_state(), "epoch": epoch,
            "batch": batch, "step": step, "sums": sums, "count": count, "history": history,
            "epoch_start_evidence": None if epoch_start_evidence is None else epoch_start_evidence.detach().cpu().clone()}


def fit_baseline(task, banks, run_root, *, device="cpu", execution=None, max_steps=None):
    execution = dict(execution or {})
    mc, tc = _config(task)
    stage = task["stage"]
    if stage not in ("A", "B") or tuple(task["source_subjects"]) != banks.sources:
        raise ValueError("Baseline scope mismatch")
    seed_everything(task["seed"])
    out = artifact_dir(run_root, task["task_id"])
    out.mkdir(parents=True, exist_ok=True)
    dependencies = {}
    if stage == "A":
        model = Baseline(mc).to(device)
    else:
        parent = task["baseline_task_id"]
        a_path = epoch_path(run_root, parent, "A", tc.epochs_a)
        dependencies[parent] = file_hash(a_path)
        model = load_baseline(run_root, parent, stage="A", epoch=tc.epochs_a, device=device)
        parent_binding = _verified_binding(run_root, parent)
        if parent_binding["task"]["source_subjects"] != task["source_subjects"]:
            raise ValueError("A/B source cohort mismatch")
        _same_data_scope(parent_binding["data"], banks.binding())
    model.configure_stage(stage)
    optimizer = _optimizer(model, getattr(tc, "lr_" + stage.lower()), tc)
    epochs = getattr(tc, "epochs_" + stage.lower())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.)
    binding = _binding(task, banks, execution, dependencies)
    store = ResumeStore(out, binding)
    epoch = batch_start = step = count = 0
    sums, history = {}, []
    saved = store.load()
    epoch_start_evidence = None
    if saved:
        model.load_state_dict(saved["model"], strict=True)
        model.configure_stage(stage)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        epoch, batch_start, step = saved["epoch"], saved["batch"], saved["step"]
        optimizer._opt_called = step > 0
        sums, count, history = saved["sums"], saved["count"], saved["history"]
        if saved.get("epoch_start_evidence") is not None:
            epoch_start_evidence = saved["epoch_start_evidence"].to(device)
        restore_rng(saved["rng"])
    atomic_json(out / "binding.json", binding)
    atomic_json(out / "task.json", task)
    cache, positions = None, None
    if stage == "B" and epoch < epochs:
        cache = _feature_cache(model, banks, banks.sources, out / "derived_u", execution,
                               binding=dependencies)
        positions = np.full(len(banks.image_ids), -1, dtype=np.int64)
        positions[banks.fit_indices] = np.arange(len(banks.fit_indices))
    start_step, started = step, time.time()
    while epoch < epochs:
        model.configure_stage(stage)
        lr_used = optimizer.param_groups[0]["lr"]
        previous_r = epoch_start_evidence if epoch_start_evidence is not None else model.evidence_vectors.detach().clone()
        for batch_index in range(batch_start, banks.schedule.panel_count):
            panel = banks.schedule.panel(epoch, batch_index)
            optimizer.zero_grad(set_to_none=True)
            if stage == "A":
                batch = banks.batch(banks.sources, panel.indices, device)
                u = encode_cells(model, batch["eeg"], execution)
                w = model.project_visual(batch["visual"])
                logp = model.log_p0(u)
                parts = balanced_symmetric_nce(factorized_scores(u, w, logp.exp(), model.effective_gamma()),
                                               batch["targets"], return_parts=True)
                parts["total"].backward()
                metrics = {k: float(v.detach()) for k, v in parts.items()}
                metrics.update(posterior_diagnostics(logp))
            else:
                w = model.project_visual(torch.as_tensor(np.asarray(banks.visual[panel.indices]), device=device))
                metrics = {}
                for subject in banks.sources:
                    u = torch.as_tensor(np.asarray(cache[subject][positions[panel.indices]]), device=device)
                    logp = model.log_p0(u)
                    parts = balanced_symmetric_nce(factorized_scores(u, w, logp.exp(), model.effective_gamma()), return_parts=True)
                    (parts["total"] / len(banks.sources)).backward()
                    row = {k: float(v.detach()) for k, v in parts.items()}
                    row.update(posterior_diagnostics(logp))
                    for key, value in row.items():
                        metrics[key] = metrics.get(key, 0.) + value / len(banks.sources)
            _finite_gradients(model)
            optimizer.step()
            step += 1
            for key, value in metrics.items():
                if not np.isfinite(value):
                    raise FloatingPointError(f"Nonfinite training metric {key}")
                sums[key] = sums.get(key, 0.) + value
            count += 1
            atomic_json(out / "status.json", {"state": "running", "stage": stage,
                "epoch": epoch + 1, "batch": batch_index + 1, "step": step,
                "seconds_per_step": (time.time() - started) / max(1, step - start_step), **metrics})
            if step % 20 == 0 or (max_steps is not None and step - start_step >= max_steps):
                store.save(_resume_state(model, optimizer, scheduler, epoch, batch_index + 1, step, sums, count, history, previous_r))
            if max_steps is not None and step - start_step >= max_steps:
                return {"state": "paused", "step": step}
        scheduler.step()
        history.append({"stage": stage, "epoch": epoch + 1, "step": step, "lr_used": lr_used,
            **{k: v / count for k, v in sums.items()},
            "evidence_update_norm": float((model.evidence_vectors.detach() - previous_r).norm()),
            "evidence_norm": float(model.evidence_vectors.detach().norm())})
        payload = {"schema": "tsg-eeg-epoch-v1", "stage": stage, "epoch": epoch + 1,
            "task_id": task["task_id"], "model_config": asdict(mc), "binding_hash": digest(binding)}
        if stage == "A":
            payload["model"] = cpu_state(model)
        else:
            payload.update(evidence_vectors=model.evidence_vectors.detach().cpu().clone(),
                a_task_id=parent, a_epoch=tc.epochs_a, a_sha256=dependencies[parent])
        _save_epoch_file(epoch_path(run_root, task["task_id"], stage, epoch + 1), payload)
        epoch += 1
        epoch_start_evidence = None
        batch_start, sums, count = 0, {}, 0
        atomic_json(out / "history.json", history)
        store.save(_resume_state(model, optimizer, scheduler, epoch, 0, step, sums, count, history))
    if cache is not None:
        del cache
        shutil.rmtree(out / "derived_u")
    receipt = {"state": "complete", "task_id": task["task_id"], "stage": stage,
               "steps": step, "epochs": epochs, "binding_hash": digest(binding),
               "endpoint_sha256": file_hash(epoch_path(run_root, task["task_id"], stage, epochs))}
    atomic_json(out / "receipt.json", receipt)
    atomic_json(out / "status.json", receipt)
    return receipt


def correction_output(head, z, log_p0, gamma, correspondences, execution=None, *, candidate_enabled=True):
    """Chunk only independent queries; every query retains its complete gallery."""
    execution = execution or {}
    size = int(execution.get("correction_microbatch", 100)) or len(z)
    if size < 1 or not len(z):
        raise ValueError("correction query microbatch must be positive")
    values = []
    for start in range(0, len(z), size):
        args = (z[start:start + size], log_p0[start:start + size], gamma,
                correspondences[start:start + size])
        def forward(zz, pp, gg, cc):
            return head(zz, pp, gg, cc, candidate_enabled=candidate_enabled)
        # The concatenated logits still receive ONE full square NCE below.
        # Recompute a query chunk for backward instead of retaining all head activations.
        values.append(checkpoint(forward, *args, use_reentrant=False, preserve_rng_state=True)
                      if torch.is_grad_enabled() else forward(*args))
    return torch.cat(values, 0)


def correction_nce(head, z, log_p0, gamma, correspondences, *, eta_train, source_count, execution=None):
    """The complete paired-panel symmetric NCE; never a row-chunk loss."""
    if correspondences.ndim != 4 or correspondences.shape[0] != correspondences.shape[1]:
        raise ValueError("C training requires a complete paired square gallery")
    delta = correction_output(head, z.detach(), log_p0.detach(), gamma.detach(),
                              correspondences.detach(), execution)
    logp = corrected_log_posterior(log_p0.detach(), delta, eta_train, source_count)
    scores = gamma.detach() * torch.einsum("nql,nmql->nm", logp.exp(), correspondences.detach())
    parts = balanced_symmetric_nce(scores, return_parts=True)
    return parts, logp


def _correction_dependencies(task, banks, run_root, tc, mc):
    if len(banks.sources) < 2 or tuple(task["source_subjects"]) != banks.sources:
        raise ValueError("C requires a matching multisource cohort")
    final = task["baseline_task_id"]
    final_binding = _verified_binding(run_root, final)
    if (final_binding["task"]["source_subjects"] != list(banks.sources)
            or final_binding["task"]["data_scope"] != task["data_scope"]):
        raise ValueError("C final baseline source/PCA scope mismatch")
    _same_data_scope(final_binding["data"], banks.binding())
    # This verifies the entire A -> B chain, including the saved A initialization.
    final_model = load_baseline(run_root, final, epoch=tc.epochs_b, device="cpu")
    if final_model.config != mc:
        raise ValueError("C and final baseline model geometry differ")
    del final_model
    dependencies = {final: file_hash(epoch_path(run_root, final, "B", tc.epochs_b))}
    pairs = task.get("teacher_pairs", [])
    if (len(pairs) != len(banks.sources)
            or {pair["heldout_subject"] for pair in pairs} != set(banks.sources)):
        raise ValueError("C requires exactly one true-OOF teacher per source subject")
    ordered = sorted(pairs, key=lambda row: row["heldout_subject"])
    for pair in ordered:
        subject, teacher = pair["heldout_subject"], pair["teacher_task_id"]
        expected = [s for s in banks.sources if s != subject]
        binding = _verified_binding(run_root, teacher)
        if (binding["task"]["source_subjects"] != expected
                or binding["task"]["data_scope"] != task["data_scope"]):
            raise ValueError("C teacher A/B must exclude its held subject for its whole trajectory")
        _same_data_scope(binding["data"], banks.binding())
        dependencies[teacher] = file_hash(epoch_path(run_root, teacher, "B", tc.epochs_b))
    return final, ordered, dependencies


def fit_correction(task, banks, run_root, *, device="cpu", execution=None, max_steps=None):
    """Train only the posterior head on equal-weight source-minus-held teachers."""
    execution = dict(execution or {})
    mc, tc = _config(task)
    if float(tc.eta_train) != 0.1:
        raise ValueError("TSG-EEG correction training eta is fixed at 0.1")
    final, pairs, dependencies = _correction_dependencies(task, banks, run_root, tc, mc)
    out = artifact_dir(run_root, task["task_id"])
    out.mkdir(parents=True, exist_ok=True)
    binding = _binding(task, banks, execution, dependencies)
    store = ResumeStore(out, binding)
    # Check resume compatibility before building any cache or replacing provenance.
    saved = store.load()
    records, leases = {}, []
    positions = np.full(len(banks.image_ids), -1, dtype=np.int64)
    positions[banks.fit_indices] = np.arange(len(banks.fit_indices))
    try:
        for pair in pairs:
            subject, teacher_id = pair["heldout_subject"], pair["teacher_task_id"]
            teacher = load_baseline(run_root, teacher_id, epoch=tc.epochs_b, device=device)
            if teacher.config != mc or teacher.training or any(p.requires_grad for p in teacher.parameters()):
                raise ValueError("C teacher must be frozen and match the head geometry")
            cache_key = digest({"teacher": teacher_id, "held": subject, "data": banks.binding()})[:24]
            cache_dir = Path(run_root) / "derived" / ("oof-" + cache_key)
            cache_dir.mkdir(parents=True, exist_ok=True)
            lease = (cache_dir / "lease.lock").open("a+")
            fcntl.flock(lease, fcntl.LOCK_SH)
            leases.append(lease)
            with (cache_dir / "build.lock").open("a+") as build:
                fcntl.flock(build, fcntl.LOCK_EX)
                cached = _feature_cache(teacher, banks, [subject], cache_dir / "u", execution,
                    binding={teacher_id: dependencies[teacher_id]})[subject]
                fcntl.flock(build, fcntl.LOCK_UN)
            records[subject] = {"teacher": teacher, "u": cached}
        seed_everything(task["seed"])
        head = CorrectionHead(mc).to(device)
        optimizer = _optimizer(head, tc.lr_c, tc)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc.epochs_c, eta_min=0.)
        epoch = batch_start = step = count = 0
        sums, history = {}, []
        if saved:
            head.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            epoch, batch_start, step = saved["epoch"], saved["batch"], saved["step"]
            optimizer._opt_called = step > 0
            sums, count, history = saved["sums"], saved["count"], saved["history"]
            restore_rng(saved["rng"])
        atomic_json(out / "binding.json", binding)
        atomic_json(out / "task.json", task)

        def save_epoch(number):
            _save_epoch_file(epoch_path(run_root, task["task_id"], "C", number), {
                "schema": "tsg-eeg-epoch-v1", "stage": "C", "epoch": number,
                "task_id": task["task_id"], "model_config": asdict(mc), "head": cpu_state(head),
                "baseline_task_id": final, "baseline_epoch": tc.epochs_b,
                "baseline_sha256": dependencies[final], "teacher_dependencies": dependencies,
                "teacher_pairs": pairs, "source_subjects": list(banks.sources),
                "eta_train": tc.eta_train, "binding_hash": digest(binding)})

        if saved is None:
            save_epoch(0)
        started, start_step = time.time(), step
        while epoch < tc.epochs_c:
            head.train()
            lr_used = optimizer.param_groups[0]["lr"]
            for batch_index in range(batch_start, banks.schedule.panel_count):
                panel = banks.schedule.panel(epoch, batch_index)
                ids = np.asarray(panel.indices)
                local = positions[ids]
                if (len(ids) != 200 and not task.get("engineering_smoke")) or len(np.unique(ids)) != len(ids) or np.any(local < 0):
                    raise ValueError("C requires a complete 200-image legal training panel")
                visual = torch.tensor(np.asarray(banks.visual[ids]), device=device)
                optimizer.zero_grad(set_to_none=True)
                metrics = {}
                # Fillers participate in BOTH directions of each full square NCE.
                # Accumulate complete-source gradients; perform just one optimizer step.
                for subject in banks.sources:
                    row = records[subject]
                    teacher = row["teacher"]
                    with torch.no_grad():
                        u = torch.tensor(np.asarray(row["u"][local]), device=device)
                        w = teacher.project_visual(visual)
                        z, logp0 = teacher.canonical_z(u), teacher.log_p0(u)
                        gamma = teacher.effective_gamma()
                        cells = cell_correspondences(u, w)
                    parts, logp = correction_nce(head, z, logp0, gamma, cells,
                        eta_train=tc.eta_train, source_count=len(banks.sources), execution=execution)
                    (parts["total"] / len(banks.sources)).backward()
                    values = {key: float(value.detach()) for key, value in parts.items()}
                    values.update(posterior_diagnostics(logp))
                    for key, value in values.items():
                        metrics[key] = metrics.get(key, 0.) + value / len(banks.sources)
                _finite_gradients(head)
                optimizer.step()
                step += 1
                count += 1
                for key, value in metrics.items():
                    if not np.isfinite(value):
                        raise FloatingPointError(f"Nonfinite C metric {key}")
                    sums[key] = sums.get(key, 0.) + value
                atomic_json(out / "status.json", {"state": "running", "stage": "C", "epoch": epoch + 1,
                    "batch": batch_index + 1, "step": step, **metrics,
                    "seconds_per_step": (time.time() - started) / max(1, step - start_step)})
                if step % 20 == 0 or (max_steps is not None and step - start_step >= max_steps):
                    store.save(_resume_state(head, optimizer, scheduler, epoch, batch_index + 1, step, sums, count, history))
                if max_steps is not None and step - start_step >= max_steps:
                    return {"state": "paused", "step": step}
            scheduler.step()
            history.append({"stage": "C", "epoch": epoch + 1, "step": step, "lr_used": lr_used,
                            "eta_train": tc.eta_train, **{key: value / count for key, value in sums.items()}})
            save_epoch(epoch + 1)
            epoch += 1
            batch_start, sums, count = 0, {}, 0
            atomic_json(out / "history.json", history)
            store.save(_resume_state(head, optimizer, scheduler, epoch, 0, step, sums, count, history))
        receipt = {"state": "complete", "task_id": task["task_id"], "stage": "C",
            "steps": step, "epochs": tc.epochs_c, "eta_train": tc.eta_train,
            "binding_hash": digest(binding),
            "endpoint_sha256": file_hash(epoch_path(run_root, task["task_id"], "C", tc.epochs_c))}
        atomic_json(out / "receipt.json", receipt)
        atomic_json(out / "status.json", receipt)
        return receipt
    finally:
        records.clear()
        for lease in leases:
            fcntl.flock(lease, fcntl.LOCK_UN)
            lease.close()


def load_predictor(run_root, task_id, stage, epoch, device="cpu"):
    if stage == "B":
        return load_baseline(run_root, task_id, stage="B", epoch=epoch, device=device), None
    if stage != "C":
        raise ValueError("Deployable predictors are B or C")
    payload = _read_epoch_file(epoch_path(run_root, task_id, "C", epoch))
    if (payload["stage"], payload["epoch"], payload["task_id"]) != ("C", epoch, task_id):
        raise ValueError("C checkpoint identity mismatch")
    binding = _verified_binding(run_root, task_id, payload)
    path = epoch_path(run_root, payload["baseline_task_id"], "B", payload["baseline_epoch"])
    if file_hash(path) != payload["baseline_sha256"]:
        raise ValueError("C baseline dependency changed")
    if payload["teacher_dependencies"] != binding["dependencies"] or payload["eta_train"] != 0.1:
        raise ValueError("C OOF dependency or training-temperature contract changed")
    baseline = load_baseline(run_root, payload["baseline_task_id"], epoch=payload["baseline_epoch"], device=device)
    head = CorrectionHead(payload["model_config"]).to(device).eval()
    head.load_state_dict(payload["head"], strict=True)
    return baseline, head


def query_ranks(scores):
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1] or not torch.isfinite(scores).all():
        raise ValueError("Retrieval evaluation requires finite paired square logits")
    return (scores >= scores.diag()[:, None]).sum(1)


def retrieval_metrics(scores):
    ranks = query_ranks(scores)
    return {"mrr": float(ranks.double().reciprocal().mean()),
            **{f"top{k}": float((ranks <= k).float().mean()) for k in (1, 5, 10)},
            "loss": float(balanced_symmetric_nce(scores))}


def _tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    hasher = hashlib.sha256()
    hasher.update(str((str(value.dtype), tuple(value.shape))).encode())
    hasher.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return hasher.hexdigest()


@torch.no_grad()
def _cached_correction(run_root, binding, head, z, log_p0, gamma, cells, execution, *, candidate_enabled):
    """Eta-independent frozen h, sealed to the actual query/gallery and checkpoint.

    Shared leases protect active readers; the build lock gives at most one head
    evaluation for this identity on a host. Eta=0/K=1 never calls this function.
    """
    identity = {"binding": binding, "candidate_enabled": bool(candidate_enabled),
                "z_sha256": _tensor_sha256(z), "log_p0_sha256": _tensor_sha256(log_p0),
                "gamma_sha256": _tensor_sha256(gamma), "cells_sha256": _tensor_sha256(cells)}
    key = digest(identity)
    root = Path(run_root) / "evaluation_evidence" / key
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lease.lock").open("a+") as lease:
        fcntl.flock(lease, fcntl.LOCK_SH)
        with (root / "build.lock").open("a+") as build:
            fcntl.flock(build, fcntl.LOCK_EX)
            manifest, path = root / "manifest.json", root / "h.npy"
            if manifest.exists():
                record = json.loads(manifest.read_text())
                if record["identity"] != identity or record["sha256"] != file_hash(path):
                    raise ValueError("Frozen evaluation evidence cache changed")
                value = np.load(path, allow_pickle=False)
            else:
                h = correction_output(head, z, log_p0, gamma, cells, execution,
                                      candidate_enabled=candidate_enabled)
                value = h.cpu().numpy()
                atomic_numpy(path, value)
                atomic_json(manifest, {"identity": identity, "sha256": file_hash(path)})
            if value.shape != tuple(log_p0.shape) or not np.isfinite(value).all():
                raise ValueError("Frozen evaluation evidence geometry/nonfinite values")
            result = torch.tensor(value, device=z.device)
            fcntl.flock(build, fcntl.LOCK_UN)
        fcntl.flock(lease, fcntl.LOCK_UN)
    return result


def _posterior_structure(logp, config=None):
    config = ModelConfig.from_value(config)
    n = config.grid_size
    p = logp.detach().exp().reshape(len(logp), n, n)
    early = [q for q, (start, stop) in enumerate(config.window_slices) if stop <= 50]
    return {**posterior_diagnostics(logp), "mean_matrix": p.mean(0).cpu().tolist(),
            "early_200ms_mass": float(p[:, early].sum((1, 2)).mean()),
            "time_marginal": p.sum(2).mean(0).cpu().tolist(),
            "depth_marginal": p.sum(1).mean(0).cpu().tolist()}


def _posterior_prediction(baseline, head, u, w, *, eta, source_count, execution=None, mode="full", delta_provider=None):
    if mode not in {"full", "shuffle_delta", "shuffle_support", "candidate_disabled", "disable_candidate"}:
        raise ValueError("Unknown inference diagnostic")
    logp0, gamma = baseline.log_p0(u), baseline.effective_gamma()
    logp, delta = logp0, torch.zeros_like(logp0)
    cells = cell_correspondences(u, w)
    # This is a hard branch before the head, including its gallery processing.
    if head is not None and eta != 0 and source_count > 1:
        support = cells
        if mode == "shuffle_support":
            generator = torch.Generator(device=cells.device).manual_seed(2024)
            support = cells[torch.randperm(len(cells), generator=generator, device=cells.device)]
        candidate_enabled = mode not in {"candidate_disabled", "disable_candidate"}
        z = baseline.canonical_z(u)
        if delta_provider is None:
            delta = correction_output(head, z, logp0, gamma, support, execution,
                                      candidate_enabled=candidate_enabled)
        else:
            delta = delta_provider(head, z, logp0, gamma, support, candidate_enabled)
        if mode == "shuffle_delta":
            generator = torch.Generator(device=delta.device).manual_seed(2024)
            delta = delta[torch.randperm(len(delta), generator=generator, device=delta.device)]
        logp = corrected_log_posterior(logp0, delta, eta, source_count)
    # Keep the identical baseline scoring reduction when eta=0 or K=1.
    scores = factorized_scores(u, w, logp.exp(), gamma)
    return {"scores": scores, "log_p0": logp0, "log_posterior": logp,
            "posterior": logp.exp(), "delta": delta, "cells": cells}


@torch.no_grad()
def predict(baseline, head, eeg, visual, *, eta, source_count, execution=None, mode="full", return_details=False):
    if type(source_count) is not int or source_count < 1:
        raise ValueError("source_count is the positive training-cohort size")
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("eta must be finite and nonnegative")
    u = encode_cells(baseline, eeg, execution or {})
    w = baseline.project_visual(visual)
    result = _posterior_prediction(baseline, head, u, w, eta=eta, source_count=source_count,
                                   execution=execution, mode=mode)
    return result if return_details else result["scores"]


def _cell_statistics(cells):
    flat = cells.flatten(2)
    if flat.shape[0] != flat.shape[1]:
        raise ValueError("Cell diagnostics require a complete paired gallery")
    n = len(flat)
    positive = flat[torch.arange(n, device=flat.device), torch.arange(n, device=flat.device)]
    ranks = (flat >= positive[:, None]).sum(1)
    mask = torch.eye(n, device=flat.device, dtype=torch.bool)[:, :, None]
    hard = flat.masked_fill(mask, -torch.inf).max(1).values
    return {"positive_cosine": positive.mean(0).tolist(),
            "hard_negative_cosine": hard.mean(0).tolist(),
            "margin": (positive - hard).mean(0).tolist(),
            "top1": (ranks <= 1).float().mean(0).tolist(),
            "mrr": ranks.double().reciprocal().mean(0).tolist(),
            "cell_order": "time-major, depth-minor"}, ranks


def evaluate(task, banks, run_root, *, device="cpu", execution=None):
    execution = dict(execution or {})
    out = artifact_dir(run_root, task["task_id"])
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "task.json", task)
    subject, scope = task["evaluation_subject"], task["selection_scope"]
    parent, stage = task["checkpoint_task_id"], task["stage"]
    if scope == "official":
        official_eeg, official_visual = banks.open_official(subject)
        panels = [(torch.tensor(np.asarray(official_eeg), device=device),
                   torch.tensor(np.asarray(official_visual), device=device))]
    elif scope == "development":
        panels = [(banks.eeg([subject], indices, device),
                   torch.tensor(np.asarray(banks.visual[indices]), device=device))
                  for indices in banks.validation_panels]
    else:
        raise ValueError("Unknown evaluation scope")
    parent_binding = _verified_binding(run_root, parent)
    if list(task["source_subjects"]) != parent_binding["task"]["source_subjects"]:
        raise ValueError("Evaluation training-cohort metadata differs from its checkpoint")
    _same_data_scope(parent_binding["data"], banks.binding())
    rows, frozen_panels = [], None
    eta = float(task["hparams"].get("eta", 0.))
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("Evaluation eta must be finite and nonnegative")
    for epoch in task["checkpoint_epochs"]:
        baseline, head = load_predictor(run_root, parent, stage, epoch, device)
        with torch.no_grad():
            # A is fixed throughout B; the final B is fixed throughout C.
            if frozen_panels is None:
                frozen_panels = [(encode_cells(baseline, eeg, execution), baseline.project_visual(visual))
                                 for eeg, visual in panels]
            checkpoint_sha = file_hash(epoch_path(run_root, parent, stage, epoch))
            cache_binding = {"checkpoint_sha256": checkpoint_sha, "checkpoint_task_id": parent,
                "checkpoint_binding": parent_binding, "evaluation_data": banks.binding(),
                "evaluation_subject": subject, "selection_scope": scope,
                "code_sha256": code_hash(), "torch": torch.__version__, "execution": execution}
            def cached_delta(current_head, z, lp, gamma, cells, candidate_enabled):
                return _cached_correction(run_root, cache_binding, current_head, z, lp, gamma, cells,
                                          execution, candidate_enabled=candidate_enabled)
            predictions = [_posterior_prediction(baseline, head, u, w, eta=eta,
                           source_count=len(task["source_subjects"]), execution=execution,
                           delta_provider=cached_delta) for u, w in frozen_panels]
            scores = [value["scores"] for value in predictions]
            metrics = [retrieval_metrics(score) for score in scores]
            prefix = f"{stage}{epoch:02d}"
            score_path = out / f"{prefix}_scores.npy"
            artifact_hashes = {}
            if task.get("save_scores", True):
                arrays = {"scores": [x.cpu().numpy() for x in scores],
                          "posterior": [x["posterior"].cpu().numpy() for x in predictions],
                          "p0": [x["log_p0"].exp().cpu().numpy() for x in predictions],
                          "pi": [baseline.prior_logits.flatten().softmax(0).reshape(baseline.stage_count, baseline.view_count).cpu().numpy() for _ in predictions],
                          "query_ranks": [query_ranks(x).cpu().numpy() for x in scores]}
                for name, values in arrays.items():
                    path = out / f"{prefix}_{name}.npy"
                    atomic_numpy(path, np.stack(values))
                    artifact_hashes[name] = file_hash(path)
            statistics = [_cell_statistics(value["cells"]) for value in predictions]
            diagnostic = {"posterior": [_posterior_structure(x["log_posterior"], baseline.config) for x in predictions],
                          "p0": [_posterior_structure(x["log_p0"], baseline.config) for x in predictions],
                          "prior": baseline.prior_logits.flatten().softmax(0).reshape(baseline.stage_count, baseline.view_count).cpu().tolist(),
                          "cells": [item[0] for item in statistics], "counterfactuals": {}}
            # Fixed-checkpoint interventions only; never train or select using these.
            if head is not None and task.get("diagnostics", scope == "official"):
                for mode in ("eta_zero", "shuffle_delta", "shuffle_support", "candidate_disabled"):
                    values = [_posterior_prediction(baseline, head, u, w, eta=0. if mode == "eta_zero" else eta,
                              source_count=len(task["source_subjects"]), execution=execution,
                              mode="full" if mode == "eta_zero" else mode,
                              delta_provider=cached_delta) for u, w in frozen_panels]
                    diagnostic["counterfactuals"][mode] = [retrieval_metrics(x["scores"]) for x in values]
                    if task.get("save_scores", True):
                        path = out / f"{prefix}_{mode}_scores.npy"
                        atomic_numpy(path, np.stack([x["scores"].cpu().numpy() for x in values]))
                        artifact_hashes[mode + "_scores"] = file_hash(path)
            diagnostic_path = out / f"{prefix}_diagnostics.json"
            atomic_json(diagnostic_path, diagnostic)
            artifact_hashes["diagnostics"] = file_hash(diagnostic_path)
        row = {"evaluation_task_id": task["task_id"], "task_id": task["task_id"],
            "checkpoint_task_id": parent, "epoch": epoch, "stage": stage,
            "seed": task["seed"], "evaluation_subject": subject, "selection_scope": scope,
            "metrics": {key: float(np.mean([r[key] for r in metrics])) for key in metrics[0]},
            "checkpoint_sha256": file_hash(epoch_path(run_root, parent, stage, epoch)),
            "hparams": task["hparams"], "selector_routes": task["selector_routes"],
            "artifact_sha256": artifact_hashes}
        if task.get("save_scores", True):
            row.update(scores_sha256=file_hash(score_path), scores_path=str(score_path))
        rows.append(row)
        atomic_json(out / "records.json", rows)
        atomic_json(out / "status.json", {"state": "running", "epoch": epoch, "metrics": row["metrics"]})
        del baseline, head, predictions, scores
    receipt = {"state": "complete", "task_id": task["task_id"], "record_count": len(rows),
               "records_sha256": file_hash(out / "records.json")}
    atomic_json(out / "receipt.json", receipt)
    atomic_json(out / "status.json", receipt)
    return receipt
