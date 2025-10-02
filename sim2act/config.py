"""Configuration utilities for sim2act-mujoco.
Usage: from sim2act.config import load_config, merge_overrides
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
from typing import Any, Dict, Mapping
import yaml

ConfigDict = Dict[str, Any]


def _deep_update(base: ConfigDict, overrides: Mapping[str, Any]) -> ConfigDict:
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), Mapping):
            base[key] = _deep_update(dict(base[key]), value)
        else:
            base[key] = value
    return base


def load_config(path: str | Path, overrides: Mapping[str, Any] | None = None) -> ConfigDict:
    """Load YAML config and merge optional overrides."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if overrides:
        config = _deep_update(config, overrides)
    return config


def dump_config(config: Mapping[str, Any]) -> str:
    """Return a pretty JSON string for logging."""
    return json.dumps(config, indent=2, sort_keys=True)


def ensure_relative_path(path: str | Path, repo_root: str | Path) -> Path:
    repo_root = Path(repo_root)
    p = Path(path)
    if p.is_absolute():
        try:
            return p.relative_to(repo_root)
        except ValueError:
            return p
    return p

