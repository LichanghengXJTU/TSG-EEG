"""Resolve machine-local paths separately from scientific JSON configurations."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

_VARIABLE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand(value: Any, variables: Mapping[str, str] | None = None) -> Any:
    lookup = dict(os.environ)
    lookup.update(variables or {})

    def replace(match):
        key = match.group(1)
        if key not in lookup:
            raise ValueError(f"Missing path variable {key}; set it in the paths JSON or environment")
        return str(lookup[key])

    if isinstance(value, str):
        return _VARIABLE.sub(replace, value)
    if isinstance(value, list):
        return [expand(item, lookup) for item in value]
    if isinstance(value, dict):
        return {key: expand(item, lookup) for key, item in value.items()}
    return value


def load_json(path: str | Path, variables: Mapping[str, str] | None = None) -> Any:
    return expand(json.loads(Path(path).read_text(encoding="utf-8")), variables)


def load_paths(path: str | Path) -> dict[str, str]:
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    result = {}
    for key, value in raw.items():
        if not isinstance(value, str):
            raise ValueError(f"Path variable {key} must be a string")
        resolved = Path(expand(os.environ.get(key, value), result)).expanduser()
        if not resolved.is_absolute():
            resolved = path.parent / resolved
        result[key] = str(resolved.resolve())
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("An experiment configuration must be a JSON object")
    variables = {}
    if raw.get("paths_file"):
        paths_file = Path(os.environ.get("TSGEEG_PATHS_FILE", raw["paths_file"])).expanduser()
        if not paths_file.is_absolute():
            paths_file = path.parent / paths_file
        variables.update(load_paths(paths_file))
    result = expand(raw, variables)
    result["_paths"] = variables
    result["_config_dir"] = str(path.parent)
    return result


def relative_to_config(value: str | Path, config: Mapping[str, Any]) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(config["_config_dir"]) / path
