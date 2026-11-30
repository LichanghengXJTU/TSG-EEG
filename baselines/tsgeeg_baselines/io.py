"""Portable artifact and external-source bindings."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    os.replace(temporary, path)


def verify_source(root, lock):
    if not str(root).strip():
        raise ValueError('Provide an explicit external source checkout path')
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f'External source checkout is missing: {root}')
    if not (root / '.git').exists():
        raise ValueError(f'External source must be a Git checkout root: {root}')
    definition = json.loads(Path(lock).read_text())
    revision = definition['revision']
    if not definition.get('files'):
        raise ValueError('Source lock must enumerate verified files')
    try:
        actual_revision = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True,
                                        text=True, capture_output=True).stdout.strip()
    except subprocess.CalledProcessError as error:
        raise ValueError(f'External source is not a readable Git checkout: {root}') from error
    if actual_revision != revision:
        raise ValueError('External source revision does not match its lock')
    for relative, expected in definition['files'].items():
        path = root / relative
        if Path(relative).is_absolute() or '..' in Path(relative).parts or not path.resolve().is_relative_to(root):
            raise ValueError('External source path escapes the checkout')
        if sha256_file(path) != expected:
            raise ValueError(f'External source file mismatch: {relative}')
    return {'revision': revision, 'files': definition['files'], 'lock_sha256': sha256_file(lock)}


def code_identity():
    root = Path(__file__).parent
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob('*.py'))
            if 'hive_reproduction' not in p.parts}


def seal(value):
    value = dict(value)
    value.pop('content_sha256', None)
    return {**value, 'content_sha256': digest(value)}


def verify_seal(value):
    if seal(value)['content_sha256'] != value.get('content_sha256'):
        raise ValueError('Artifact content binding differs')
