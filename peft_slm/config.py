"""Load YAML config and merge CLI overrides."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(__file__).resolve().parent.parent
    default_path = root / "configs" / "default.yaml"
    cfg = load_yaml(default_path)
    if config_path:
        cfg = deep_merge(cfg, load_yaml(Path(config_path)))
    return cfg


def add_config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config (merged over configs/default.yaml).",
    )


def parse_args_with_config(parser: argparse.ArgumentParser) -> dict[str, Any]:
    add_config_arg(parser)
    args, _ = parser.parse_known_args()
    cfg = load_config(args.config)
    # Re-parse with known defaults applied via env isn't needed; callers merge manually.
    return cfg
