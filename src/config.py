"""Configuration loading helpers for SafeSite-VN."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG = "configs/default.yaml"


def _expand(value: str) -> str:
    """Expand ``~`` and environment variables in a path string."""
    return os.path.expanduser(os.path.expandvars(value))


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Load the YAML config and expand ``~``/env vars inside ``paths``."""
    with open(path, encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh)
    paths = cfg.get("paths", {})
    for key, value in paths.items():
        if isinstance(value, str):
            paths[key] = _expand(value)
    cfg["paths"] = paths
    return cfg