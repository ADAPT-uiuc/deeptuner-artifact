"""Before a Halide run writes to the execution DB: its measurement context, run id and placeholder input key."""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Optional

from ..utils.config import ConfigError
from ..utils.execution_db import ExecutionDatabase, get_global_db
from ..utils.measurement_context import MeasurementContext, file_sha256, run_labels, short_host
from ..utils.run_record import _cpu_model

PROTOCOL = "halide-pinned-1"
INPUT_KEY = "halide:no-input"
GENERATOR, AUTOSCHEDULER = "random_pipeline.generator", "libautoschedule_adams2019.so"
_HOW_TO_BUILD = "build the Halide stack for this host first (docs/halide/setup-from-scratch.md)"


def read_build_info(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """BUILD_INFO.json of the stack this config runs, checked against the two binaries it names."""
    path = ((cfg.get("halide") or {}).get("paths") or {}).get("build_info")
    if not path:
        raise ConfigError("halide.paths.build_info is not set")
    if not os.path.isfile(path):
        raise ConfigError(f"no {path}: {_HOW_TO_BUILD}")
    with open(path) as f:
        info = json.load(f)
    env = (cfg.get("system") or {}).get("env") or {}
    binaries = {GENERATOR: env.get("GENERATOR"),
                AUTOSCHEDULER: os.path.join(str(env.get("AUTOSCHED_BIN")), AUTOSCHEDULER)}
    for name, binary in binaries.items():
        want = (info.get("sha256") or {}).get(name)
        if not want:
            raise ConfigError(f"{path} records no sha256 of {name}: {_HOW_TO_BUILD}")
        if not binary or not os.path.isfile(binary):
            raise ConfigError(f"no {name} at {binary}: {_HOW_TO_BUILD}")
        if file_sha256(binary) != want:
            raise ConfigError(f"{binary} is not the file {path} records: {_HOW_TO_BUILD}")
    return info


def build_id(info: Dict[str, Any]) -> str:
    """Identity of a stack: the generator, the autoscheduler and the two source commits."""
    try:
        parts = {"generator": info["sha256"][GENERATOR], "autoscheduler": info["sha256"][AUTOSCHEDULER],
                 "halide": info["halide"]["commit"], "halide_data": info["halide_data"]["commit"]}
    except (KeyError, TypeError) as e:
        raise ConfigError(f"BUILD_INFO.json lacks {e}: {_HOW_TO_BUILD}") from None
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def measurement_context(cfg: Dict[str, Any], info: Optional[Dict[str, Any]] = None) -> MeasurementContext:
    info = read_build_info(cfg) if info is None else info
    threads = ((cfg.get("halide") or {}).get("training") or {}).get("threads_per_generated_bench")
    if not threads:
        raise ConfigError("halide.training.threads_per_generated_bench is not set")
    platform = re.sub(r"[^a-z0-9]+", "-", str(_cpu_model()).lower()).strip("-")
    return MeasurementContext(platform=platform, host=short_host(), numcore=int(threads),
                              build_id=build_id(info), protocol=PROTOCOL, **run_labels())


def start_measurement(cfg: Dict[str, Any], run_id: str, db: Optional[ExecutionDatabase] = None,
                      info: Optional[Dict[str, Any]] = None) -> None:
    """Called once, before the run's first DB write. `info` stands in for BUILD_INFO.json (tests)."""
    context = measurement_context(cfg, info)
    db = get_global_db() if db is None else db
    db.set_context(context)
    db.declare_input_key("", INPUT_KEY)
    db.set_run(run_id)
