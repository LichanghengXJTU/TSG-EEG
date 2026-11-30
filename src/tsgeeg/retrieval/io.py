"""Durable, content-bound artifacts for one independent experiment."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
import random
import struct
import tempfile



def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _sync_directory(path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_numpy(path, value):
    import numpy as np
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.save(stream, value, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def file_hash(path, cache=None):
    path = Path(path)
    stat = path.stat()
    identity = {"path": str(path.resolve()), "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
                "device": stat.st_dev, "inode": stat.st_ino}
    cached = Path(cache) / (digest(identity) + ".json") if cache else None
    if cached and cached.exists():
        saved = json.loads(cached.read_text())
        if saved.get("identity") == identity:
            return saved["sha256"]
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    after = path.stat()
    if (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_dev, after.st_ino) != (
            stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_dev, stat.st_ino):
        raise RuntimeError(f"Input changed while hashing: {path}")
    result = hasher.hexdigest()
    if cached:
        atomic_json(cached, {"identity": identity, "sha256": result})
    return result


def code_hash(root=None):
    root = Path(root) if root else Path(__file__).parents[1]
    return digest({str(p.relative_to(root)): file_hash(p)
                   for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts})


def cpu_state(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume CUDA visibility differs from saved execution")
        torch.cuda.set_rng_state_all(state["cuda"])


def _payload_hash(value):
    """Hash complete logical state independently of torch.save ZIP metadata.

    Tensor devices are intentionally excluded: recovery maps CUDA state to
    CPU before restoring it. Dtypes, shapes, values and all container fields
    are covered; length framing and type tags make their encoding unambiguous.
    """
    import numpy as np
    import torch
    hasher = hashlib.sha256()

    def block(tag, data=b""):
        for part in (tag, data):
            hasher.update(len(part).to_bytes(8, "big"))
            hasher.update(part)

    def visit(item):
        if item is None:
            block(b"none")
        elif isinstance(item, bool):
            block(b"bool", bytes([item]))
        elif isinstance(item, int):
            block(b"int", str(item).encode("ascii"))
        elif isinstance(item, float):
            block(b"float", struct.pack(">d", item))
        elif isinstance(item, str):
            block(b"str", item.encode("utf-8"))
        elif isinstance(item, bytes):
            block(b"bytes", item)
        elif torch.is_tensor(item):
            if item.layout != torch.strided or item.is_quantized:
                raise TypeError("Resume integrity requires dense, unquantized tensors")
            block(b"tensor", str(item.dtype).encode("ascii"))
            visit(tuple(item.shape))
            visit(bool(item.requires_grad))
            array = item.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            block(b"tensor_values", memoryview(array))
        elif isinstance(item, (np.ndarray, np.generic)):
            if item.dtype.hasobject:
                raise TypeError("Resume integrity does not support object arrays")
            block(b"ndarray" if isinstance(item, np.ndarray) else b"numpy_scalar",
                  repr(item.dtype.descr).encode("utf-8"))
            visit(tuple(item.shape))
            block(b"numpy_values", np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            block(b"dict", len(item).to_bytes(8, "big"))
            for key, child in item.items():
                visit(key)
                visit(child)
        elif isinstance(item, (list, tuple)):
            block(b"list" if isinstance(item, list) else b"tuple", len(item).to_bytes(8, "big"))
            for child in item:
                visit(child)
        else:
            raise TypeError(f"Unsupported resume payload type: {type(item).__name__}")

    visit(value)
    return hasher.hexdigest()


class ResumeStore:
    """Two complete optimizer-step boundaries; reject incompatible trajectories."""

    def __init__(self, directory, binding):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.binding = binding
        self.identity = digest(binding)
        self._loaded_previous = False

    def save(self, state):
        newest = self.directory / "resume.pt"
        previous = self.directory / "resume.prev.pt"
        incoming = self.directory / "resume.next.pt"
        if {"schema", "trajectory_hash", "binding", "integrity_sha256"} & state.keys():
            raise ValueError("Resume state cannot overwrite envelope fields")
        payload = {"schema": "tsg-eeg-resume-v1", "trajectory_hash": self.identity,
                   "binding": self.binding, **state}
        payload["integrity_sha256"] = _payload_hash(payload)
        atomic_torch(incoming, payload)
        if newest.exists() and not self._loaded_previous:
            os.replace(newest, previous)
        os.replace(incoming, newest)
        _sync_directory(self.directory)
        self._loaded_previous = False

    def load(self):
        import torch
        errors = []
        for name in ("resume.pt", "resume.prev.pt"):
            path = self.directory / name
            if not path.exists():
                continue
            try:
                value = torch.load(path, map_location="cpu", weights_only=False)
                if not isinstance(value, dict):
                    raise ValueError("Resume payload must be a dictionary")
                expected = value.get("integrity_sha256")
                content = {key: child for key, child in value.items() if key != "integrity_sha256"}
                if not isinstance(expected, str) or expected != _payload_hash(content):
                    raise ValueError("Resume payload integrity checksum mismatch")
            except (OSError, RuntimeError, EOFError, pickle.UnpicklingError, ValueError, IndexError, TypeError) as exc:
                errors.append(str(exc))
                continue
            if (value.get("schema") != "tsg-eeg-resume-v1" or value.get("trajectory_hash") != self.identity
                    or digest(value.get("binding")) != self.identity):
                raise ValueError("Resume scope/config/code/data/execution mismatch")
            self._loaded_previous = name == "resume.prev.pt"
            return value
        if errors:
            raise RuntimeError("No readable complete resume: " + "; ".join(errors))
        return None
