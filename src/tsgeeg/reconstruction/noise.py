"""Noise identities intentionally exclude subject, model, training seed and EEG group."""
from __future__ import annotations
import contextlib
import hashlib
import importlib
from pathlib import Path
from unittest.mock import patch

from .io import array_sha, canonical_sha, write_once


def noise_seed(phase, image_id, repeat):
    # Fixed RNG domain separator: its literal bytes determine the sampled images.
    if phase not in ("development", "formal") or not isinstance(repeat, int) or repeat < 0:
        raise ValueError("Invalid noise identity")
    key = canonical_sha({"schema": "recon-v2-noise-v1", "phase": phase,
                         "image_id": image_id, "repeat": repeat})
    return int(key[:16], 16) & ((1 << 63) - 1)


def make_generators(torch, device, phase, image_id, repeats):
    return [torch.Generator(device=device).manual_seed(noise_seed(phase, image_id, r))
            for r in range(repeats)]


@contextlib.contextmanager
def trace_diffusion_noise():
    """Observe actual initial and Euler ancestral noise without changing any draw."""
    targets = (
        "diffusers.pipelines.stable_diffusion_xl.pipeline_stable_diffusion_xl",
        "diffusers.schedulers.scheduling_euler_ancestral_discrete",
    )
    records = []
    with contextlib.ExitStack() as stack:
        for module_name in targets:
            module = importlib.import_module(module_name)
            original = module.randn_tensor

            def wrapped(*args, _original=original, _module=module_name, **kwargs):
                tensor = _original(*args, **kwargs)
                records.append({"module": _module, "shape": list(tensor.shape),
                                "dtype": str(tensor.dtype),
                                "sha256": array_sha(tensor.detach().float().cpu().numpy())})
                return tensor

            stack.enter_context(patch.object(module, "randn_tensor", wrapped))
        yield records
    if len(records) != 5:
        raise ValueError(f"Expected initial noise and four Euler draws, observed {len(records)}")


def bind_noise(bank, phase, image_id, before, after, trace):
    value = {"schema": "tsg-reconstruction-realized-noise-v1", "phase": phase, "image_id": image_id,
             "repeats": len(before), "seeds": [noise_seed(phase, image_id, r) for r in range(len(before))],
             "before_sha256": array_sha(before), "after_sha256": array_sha(after), "draws": trace}
    name = hashlib.sha256(image_id.encode()).hexdigest() + ".json"
    write_once(Path(bank) / phase / name, value)
    return value


def shuffle_indices(count=200):
    import numpy as np
    if count != 200:
        raise ValueError("The preregistered shuffle is the formal 200-image panel")
    rng = np.random.Generator(np.random.PCG64(424242))
    while True:
        permutation = rng.permutation(count)
        if (permutation != np.arange(count)).all():
            return permutation
