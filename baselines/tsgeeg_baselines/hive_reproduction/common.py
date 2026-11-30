"""Deterministic receipts and data-only training state serialization."""
import base64
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

CHANNELS = 'P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2'.split()
BRANCHES = {'CLIP-ViT-B-32-laion2B-s34B-b79K': 512,
            'CLIP-ViT-H-14-laion2B-s32B-b79K': 1024, 'vae': 1024}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def tensor_sha(x):
    x = x.detach().contiguous().cpu()
    return hashlib.sha256(x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()

def state_sha(state):
    return hashlib.sha256(json.dumps({k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'sha': tensor_sha(v)}
                                     for k, v in sorted(state.items())}, sort_keys=True).encode()).hexdigest()

def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)

def save_tree(stem, value):
    """No executable pickle: preserve dictionary key types, tuples and tensors."""
    stem = Path(stem); tensors = {}
    def enc(x):
        if isinstance(x, torch.Tensor):
            key = f't{len(tensors)}'; tensors[key] = x.detach().contiguous().cpu()
            return {'type': 'tensor', 'key': key}
        if isinstance(x, np.ndarray):
            assert not x.dtype.hasobject
            return {'type': 'ndarray', 'dtype': x.dtype.str, 'shape': list(x.shape),
                    'bytes': base64.b64encode(x.tobytes()).decode()}
        if isinstance(x, dict): return {'type': 'dict', 'items': [[enc(k), enc(v)] for k, v in x.items()]}
        if isinstance(x, (tuple, list)): return {'type': type(x).__name__, 'items': [enc(v) for v in x]}
        if isinstance(x, np.generic): return enc(x.item())
        if x is None or isinstance(x, (str, int, float, bool)): return {'type': 'scalar', 'value': x}
        raise TypeError(type(x))
    tree = enc(value)
    tensor_path = stem.with_suffix('.safetensors')
    save_file(tensors, str(tensor_path))
    atomic_json(stem.with_suffix('.json'), {'tree': tree, 'tensor_sha256': sha(tensor_path)})

def load_tree(stem):
    stem = Path(stem); meta = json.loads(stem.with_suffix('.json').read_text())
    p = stem.with_suffix('.safetensors'); assert sha(p) == meta['tensor_sha256']
    tensors = load_file(str(p))
    def dec(x):
        k = x['type']
        if k == 'tensor': return tensors[x['key']]
        if k == 'ndarray': return np.frombuffer(base64.b64decode(x['bytes']), dtype=x['dtype']).copy().reshape(x['shape'])
        if k == 'dict': return {dec(a): dec(b) for a, b in x['items']}
        if k == 'list': return [dec(a) for a in x['items']]
        if k == 'tuple': return tuple(dec(a) for a in x['items'])
        if k == 'scalar': return x['value']
        raise ValueError(k)
    return dec(meta['tree'])
