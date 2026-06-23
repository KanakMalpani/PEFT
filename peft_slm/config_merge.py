"""Merge multiple YAML config files (later files override earlier)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from peft_slm.config import deep_merge, load_yaml


def merge_config_paths(*paths: str | Path) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    for p in paths:
        cfg = deep_merge(cfg, load_yaml(Path(p)))
    return cfg
