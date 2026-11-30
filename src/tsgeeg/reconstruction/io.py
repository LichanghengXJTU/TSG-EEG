"""Durable artifacts and strict, path-independent scientific bindings."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import uuid


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def fsync_directory(path):
    fd = os.open(Path(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refuse writing through symlink: {path}")
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temp.open("x") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fsync_directory(path.parent)


def write_once(path, value):
    """Atomically install without replacement, including concurrent writers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Immutable target is a symlink: {path}")
    expected = canonical_sha(value)
    if path.exists():
        if canonical_sha(read_json(path)) != expected:
            raise ValueError(f"Immutable artifact differs: {path}")
        return
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.new")
    try:
        with temporary.open("x") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        try:
            os.link(temporary, path)
            fsync_directory(path.parent)
        except FileExistsError:
            if path.is_symlink() or canonical_sha(read_json(path)) != expected:
                raise ValueError(f"Concurrent immutable artifact differs: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def ensure_binding(output, binding):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_once(output / "binding.json", binding)
    return canonical_sha(binding)


def import_sources(config):
    """Admit explicit third-party trees; internal modules use package imports."""
    for key, module in (("hive_source", "main"), ("clip_source", "clip")):
        if not config.get(key):
            continue
        root = Path(config[key]).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Missing third-party source directory: {key}: {root}")
        loaded = sys.modules.get(module)
        if loaded is not None and getattr(loaded, "__file__", None):
            if not Path(loaded.__file__).resolve().is_relative_to(root):
                raise ValueError(f"Conflicting imported third-party module: {module}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))


def tree_manifest(root, suffixes=None):
    root = Path(root)
    return {str(p.relative_to(root)): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(root.rglob("*")) if p.is_file()
            and "__pycache__" not in p.parts
            and (suffixes is None or p.suffix in suffixes)}


def verify_tree(root, manifest):
    root = Path(root).resolve()
    for name, record in manifest.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or escaping artifact: {name}")
        if path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError(f"Changed artifact: {path}")


def array_sha(value):
    import numpy as np
    value = np.ascontiguousarray(value)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(json.dumps(list(value.shape)).encode())
    h.update(value.tobytes())
    return h.hexdigest()
