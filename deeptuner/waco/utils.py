from __future__ import annotations

import os
from typing import Any, Dict, Tuple


def matrix_name(path: str) -> str:
    """Return the stem of a file path (no directory, no extension)."""
    return os.path.splitext(os.path.basename(path))[0]


def build_env(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Build an environment-variable dict from the system config's 'env' section."""
    return {str(k): str(v) for k, v in (cfg.get("env") or {}).items()}


def get_schedules_dir(cfg: Dict[str, Any]) -> str:
    """Return the schedules directory from config, falling back to the legacy key."""
    return cfg.get("schedules_dir") or cfg.get("waco_schedules_dir") or ""


def resolve_path(path: str) -> str:
    """Convert a relative path to absolute using the deeptuner package root."""
    if not path or os.path.isabs(path):
        return path
    import deeptuner
    return os.path.join(os.path.dirname(deeptuner.__file__), path)


def waco_config_paths(cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Return (training_data_path, dataset_path) resolved to absolute paths."""
    waco = cfg.get("waco", {})
    td = waco.get("training_data", {}).get("path")
    ds = waco.get("dataset", {}).get("path")
    if not td or not ds:
        from ..utils.config import ConfigError
        raise ConfigError("waco.training_data.path and waco.dataset.path must be set, "
                          "e.g. ${DEEPTUNER_DATA}/inputs/waco/training_data and .../dataset")
    return resolve_path(td), resolve_path(ds)
