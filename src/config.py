"""Configuration utilities for resolving project paths and loading settings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def get_project_root() -> Path:
    """Return the root directory of the repository.

    Resolves relative to this file's location (`src/config.py` -> project root),
    ensuring cross-platform compatibility regardless of the current working directory.
    """
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load the project YAML configuration file.

    Args:
        config_path: Optional path to the YAML configuration file. Defaults to
            `configs/config.yaml` under the project root.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
    """
    resolved_path = (
        Path(config_path)
        if config_path is not None
        else get_project_root() / "configs" / "config.yaml"
    )
    if not resolved_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    with resolved_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {resolved_path}, got {type(config).__name__}")

    return config


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a relative path against the repository root.

    Args:
        relative_path: Path relative to the project root (or an already absolute path).

    Returns:
        Resolved `pathlib.Path`.
    """
    path_obj = Path(relative_path)
    if path_obj.is_absolute():
        return path_obj
    return get_project_root() / path_obj
