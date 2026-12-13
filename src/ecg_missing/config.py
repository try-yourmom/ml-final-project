from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Load the project YAML configuration."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Config must contain a mapping: {path}")
    return config


def ensure_output_dirs(config: dict[str, Any]) -> None:
    """Create configured output directories if needed."""
    paths = config["paths"]
    for key in ("processed_data", "artifacts", "logs"):
        Path(paths[key]).mkdir(parents=True, exist_ok=True)
    for name in ("models", "figures", "tables"):
        (Path(paths["artifacts"]) / name).mkdir(parents=True, exist_ok=True)
