"""Shared configuration management, seed control, and storage path resolution."""

from __future__ import annotations

import copy
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def set_global_seed(seed: int) -> None:
    """Set deterministic random seeds across Python, NumPy, and PyTorch (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _set_nested_value(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    """Set a value inside a nested dictionary using a dot-separated key path."""
    parts = dotted_key.split(".")
    cursor = data
    for key in parts[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[parts[-1]] = value


def load_yaml_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML configuration file and apply optional dot-notation overrides."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        config: dict[str, Any] = yaml.safe_load(handle) or {}

    if overrides:
        config = copy.deepcopy(config)
        for dotted_key, value in overrides.items():
            _set_nested_value(config, dotted_key, value)

    return config


def load_experiment_config(
    experiment_id: str,
    experiments_yaml: str | Path = "configs/experiments.yaml",
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Resolve an experiment entry (E0-E6) from experiments.yaml into a full config dict."""
    root = Path(repo_root) if repo_root is not None else Path.cwd()
    exp_matrix = load_yaml_config(root / experiments_yaml)

    experiments = exp_matrix.get("experiments", {})
    if experiment_id not in experiments:
        available = ", ".join(sorted(experiments.keys()))
        raise KeyError(f"Unknown experiment_id '{experiment_id}'. Available: {available}")

    entry = experiments[experiment_id]
    base_config_path = root / entry["base_config"]
    resolved = load_yaml_config(base_config_path, overrides=entry.get("overrides"))

    resolved.setdefault("experiment", {})
    resolved["experiment"]["id"] = experiment_id
    resolved["experiment"]["title"] = entry.get("name", experiment_id)
    resolved["experiment"]["description"] = entry.get("description", "")
    resolved["global"] = exp_matrix.get("global", {})
    return resolved


@dataclass(frozen=True)
class StoragePaths:
    """Configurable persistent storage directories (Google Drive on Colab or local workspace)."""

    base_dir: Path
    data_cache_dir: Path
    manifests_dir: Path
    checkpoints_dir: Path
    results_dir: Path

    def ensure_dirs(self) -> None:
        """Create all configured directories if they do not exist."""
        for directory in (
            self.base_dir,
            self.data_cache_dir,
            self.manifests_dir,
            self.checkpoints_dir,
            self.results_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


def resolve_storage_paths(
    use_google_drive: bool = True,
    drive_root: str | Path = "/content/drive/MyDrive/inker_plus",
    fallback_root: str | Path = "/content/inker_plus_storage",
) -> StoragePaths:
    """Resolve persistent storage paths for Colab execution without touching local Windows disk."""
    drive_path = Path(drive_root)
    if use_google_drive and Path("/content/drive/MyDrive").exists():
        base = drive_path
    else:
        base = Path(fallback_root)

    return StoragePaths(
        base_dir=base,
        data_cache_dir=base / "data" / "cache",
        manifests_dir=base / "data" / "manifests",
        checkpoints_dir=base / "checkpoints",
        results_dir=base / "results",
    )
