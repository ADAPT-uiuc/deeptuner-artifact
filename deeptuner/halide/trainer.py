"""`train activelearn halide`: a run directory, DB and input copies, then Halide's loop and the run's records."""
from __future__ import annotations

import copy
import glob
import json
import os
import sys
from contextlib import contextmanager
from typing import Any, Dict

from ..training.pipeline import Trainer
from ..utils import execution_db
from ..utils.config import ConfigError
from ..utils.interrupts import RunRefused
from ..utils.run_record import config_file_from_argv, write_run_record
from . import rundir
from .measurement import measurement_context, read_build_info
from .run_records import write_run_records

MIN_PYTHON = (3, 11)


def _check_command(cfg: Dict[str, Any], version=None) -> None:
    """Refuse what the Halide loop does not do, before anything is touched."""
    if tuple(version or sys.version_info)[:2] < MIN_PYTHON:
        raise RunRefused("the Halide port needs Python 3.11 or later; run it in the Halide environment")
    if cfg.get("training_type") != "activelearn":
        raise RunRefused(f"Halide only runs `train activelearn`, not {cfg.get('training_type')!r}")
    if cfg.get("test_model"):
        raise RunRefused("--test is not implemented for Halide: benchmark a run's final weights on the 15 apps "
                         "with `python -m deeptuner.cli app-eval halide --weights W --name N --trials K --db DB "
                         "--out DIR`")
    if cfg.get("resume"):
        raise RunRefused("resuming a Halide run is not implemented")
    training = (cfg.get("halide") or {}).get("training") or {}
    for key in ("resume_from", "replay_run_id"):
        if training.get(key):
            raise RunRefused(f"halide.training.{key} needs an earlier run's corpus and DB, which a run with its "
                             f"own directory and DB does not have")


@contextmanager
def _replaced(obj: Any, name: str, value: Any):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield original
    finally:
        setattr(obj, name, original)


@contextmanager
def _observed(pipeline_module: Any):
    """What the loop does not hand back; yields {'training_s': [...], 'program': space, 'schedule': space}."""
    step_timing = pipeline_module.step_timing
    seen: Dict[str, Any] = {"training_s": []}
    add = step_timing.add

    def timed(step: str, seconds: float) -> None:
        if step == "phase.training":
            seen["training_s"].append(seconds)
        add(step, seconds)

    def keeping(kind: str, cls: Any):
        def build(*args: Any, **kwargs: Any) -> Any:
            seen[kind] = cls(*args, **kwargs)
            return seen[kind]
        return build

    with _replaced(step_timing, "add", timed), \
            _replaced(pipeline_module, "HalideProgramSpace",
                      keeping("program", pipeline_module.HalideProgramSpace)), \
            _replaced(pipeline_module, "HalideScheduleSpace",
                      keeping("schedule", pipeline_module.HalideScheduleSpace)):
        yield seen


def _selectors(seen: Dict[str, Any]) -> Dict[str, Any]:
    """Per kind and policy, the class that ran, and the core class it delegates to if it says so."""
    out: Dict[str, Any] = {}
    for kind in ("program", "schedule"):
        for policy, selector in getattr(seen.get(kind), "selectors", {}).items():
            cls = type(selector)
            out.setdefault(kind, {})[policy] = {
                "class": f"{cls.__module__}.{cls.__qualname__}",
                "core_selector_class": getattr(selector, "core_selector_class", None)}
    return out


def _add_to_run_info(run_dir: str, extra: Dict[str, Any]) -> None:
    path = os.path.join(run_dir, "run_info.json")
    with open(path) as f:
        record = json.load(f)
    record.update(extra)
    with open(path, "w") as f:
        json.dump(record, f, indent=1, default=str)


class HalideTrainer(Trainer):
    def train(self, cfg: Dict[str, Any]) -> None:
        _check_command(cfg)
        cfg = copy.deepcopy({k: v for k, v in cfg.items() if k not in ("training_type", "test_model", "resume")})
        halide = cfg.get("halide") or {}
        paths = halide.get("paths") or {}
        training = halide.get("training") or {}
        if not paths.get("output"):
            raise ConfigError("halide.paths.output is not set")
        if os.environ.get("DEEPTUNER_DB"):
            raise RunRefused("DEEPTUNER_DB is set; a Halide run keeps its own DB in its run directory: unset it")
        if execution_db._global_db is not None:
            raise RuntimeError("an execution DB is already open in this process")
        info = read_build_info(cfg)
        context = measurement_context(cfg, info)

        run_dir = rundir.make_run_dir(paths["output"])
        cfg = rundir.localise(cfg, run_dir)
        env, training = cfg["system"]["env"], cfg["halide"]["training"]
        extra: Dict[str, Any] = {"system": "halide", "build_info": info, "measurement_context": context.as_dict()}
        if rundir.uses_pool(cfg):
            extra["program_pool"] = rundir.copy_pool(paths.get("program_pool"), training["logging"]["log_dir"])
        if training.get("reuse_val_data"):
            extra["validation_set"] = rundir.copy_val_set(paths.get("val_set"), env["VAL_SAMPLES_SAVE_DIR"])
        db_path = os.path.join(run_dir, "execution.db")
        if os.path.exists(db_path):
            raise RunRefused(f"{db_path} already exists; every run starts from an empty DB")
        write_run_record(run_dir, full_config=cfg, extra=extra)
        print(f"Halide run directory: {run_dir}")

        from . import halide_training_pipeline as pipeline_module

        os.environ["DEEPTUNER_DB"] = db_path
        try:
            with _observed(pipeline_module) as seen:
                ok = pipeline_module.train_halide_model(
                    cfg=cfg, training_data_path=env["SAMPLES_SAVE_DIR"], val_data_path=env["VAL_SAMPLES_SAVE_DIR"],
                    training_type="activelearn", config_path=config_file_from_argv(sys.argv))
            run_id = None if execution_db._global_db is None else execution_db._global_db.run_id
        finally:
            os.environ.pop("DEEPTUNER_DB", None)
            execution_db._global_db = None
        _add_to_run_info(run_dir, {"selectors": _selectors(seen)})
        if not ok:
            raise RuntimeError(f"the Halide run failed; see trainlog.txt under {training['logging']['log_dir']}")

        halide_runs = glob.glob(os.path.join(training["logging"]["log_dir"], "run_*"))
        if len(halide_runs) != 1:
            raise RuntimeError(f"expected one run_* directory under {training['logging']['log_dir']}, "
                               f"found {len(halide_runs)}")
        write_run_records(run_dir, db_path, halide_runs[0], run_id, training.get("python_seed"),
                          int(training.get("num_epochs", 20)), seen["training_s"])
        print(f"Run records written to {run_dir}")
