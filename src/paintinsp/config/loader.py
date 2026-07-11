"""Config loader — reads YAML and returns a validated AppConfig singleton."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

from paintinsp.config.schema import AppConfig

_DEFAULT_CONFIG = Path(__file__).parents[3] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate config from YAML file."""
    cfg_path = Path(path) if path else Path(os.environ.get("PAINTINSP_CONFIG", str(_DEFAULT_CONFIG)))

    if not cfg_path.exists():
        # Return default config if file not found
        return AppConfig()

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(**raw)


@lru_cache(maxsize=1)
def get_config(path: str | None = None) -> AppConfig:
    """Return singleton config (cached after first call)."""
    return load_config(path)


def reset_config() -> None:
    """Clear the cached config (useful for tests)."""
    get_config.cache_clear()
