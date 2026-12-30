"""SparseTIR's training pipeline: WACO's with SparseTIR's schedule space, cost model and executor."""
from __future__ import annotations

import os
import traceback
from typing import Any, Dict, Optional

import numpy as np
import torch

from ..training import Trainer
from ..waco.training_pipeline import WacoTrainingPipeline, check_test_setup, create_waco_training_config
from ..waco.cost_model import WacoModelConfig
from ..waco.utils import get_schedules_dir
from .schedule_space import SparseTIRSpmmScheduleSpace, SparseTIRSddmmScheduleSpace
from .cost_model import SparseTIRCostModel
from .executor import SparseTIRLookupExecutor
from .live_executor import SparseTIRLiveExecutor
from ..utils.config import ConfigError
from ..utils.run_record import sha256_file

_SCHEDULE_SPACES = {"spmm": SparseTIRSpmmScheduleSpace, "sddmm": SparseTIRSddmmScheduleSpace}
EXECUTORS = ("lookup", "live")


def executor_kind(system_config: Dict[str, Any]) -> str:
    """system.executor: lookup (the default) reads the recorded tables; live builds and times kernels on this GPU."""
    kind = str(system_config.get("executor") or "lookup")
    if kind not in EXECUTORS:
        raise ConfigError(f"system.executor = {kind!r}; expected one of {list(EXECUTORS)}")
    return kind


def _schedule_space(program: str, waco_cfg: Dict[str, Any]):
    space_cls = _SCHEDULE_SPACES.get(program)
    if space_cls is None:
        raise ValueError(f"no SparseTIR schedule space for program {program!r}; "
                         f"known: {sorted(_SCHEDULE_SPACES)}")
    key = "active_search_space_file"
    named = {os.path.expandvars(str(v)) for v in (waco_cfg.get(key), (waco_cfg.get("active_learning") or {}).get(key),
                                                  (waco_cfg.get("training") or {}).get(key)) if v}
    if len(named) > 1:
        raise ConfigError(f"{key}: the config names {len(named)} different files: {sorted(named)}")
    return space_cls(cfg=dict(waco_cfg, **({key: named.pop()} if named else {})))


class SparseTIRTrainingPipeline(WacoTrainingPipeline):
    """WACO pipeline with SparseTIR schedule space / cost model / executor (lookup or live)."""

    def _live(self) -> bool:
        return executor_kind(self._build_system_config()) == "live"

    def measures_on_training_device(self) -> bool:
        return self._live()

    def _setup_executor(self, mode: str) -> bool:
        if self._live():
            al = self.cfg.get("waco", {}).get("active_learning", {})
            if float(al.get("active_adaptive_timeout_factor") or 0) > 0:
                raise ConfigError("SparseTIR live has no per-kernel budget: active_adaptive_timeout_factor must be 0")
            if al.get("active_pipeline") and int(al.get("active_mini_epochs", 1)) == 0:
                raise ConfigError("SparseTIR live trains after a round's measurement: active_mini_epochs must be "
                                  "at least 1")
        return super()._setup_executor(mode)

    def _batch_config(self) -> Dict[str, Any]:
        if not self._live():
            return super()._batch_config()
        return {"source": "sparsetir_live", "training_type": self.config.training_type}

    def _make_schedule_space(self, program: str, waco_cfg: Dict[str, Any]):
        """The SparseTIR space for this program, set before the base __init__'s bootstrap draws from it."""
        return _schedule_space(program, waco_cfg)

    def create_model(self) -> SparseTIRCostModel:
        prog = self.cfg.get("waco", {}).get("program", "spmm")
        self.logger.info(f"Creating SparseTIR {prog.upper()} cost model...")
        model_cfg = self.cfg.get("waco", {}).get("training", {}).get("model", {})
        model_config = WacoModelConfig(
            embedding_dim=model_cfg.get("embedding_dim", 128),
            hidden_dim=model_cfg.get("hidden_dim", 64),
            in_channels=model_cfg.get("in_channels", 1),
            out_channels=model_cfg.get("out_channels", 1),
            D=model_cfg.get("D", 2),
            inplanes=model_cfg.get("inplanes", 32),
            layer_nums=model_cfg.get("layer_nums", 14),
        )
        self.model = SparseTIRCostModel(model_config, program_name=prog)
        self.model.to(self.device)
        return self.model

    def run_record_extra(self) -> Dict[str, Any]:
        """Lookup: the tables read in place of timing (modelled times). Live: the GPU and the stack that time it."""
        sysc = self._build_system_config()
        space = self.schedule_space.space_file()
        space_file = {"path": space, "sha256": sha256_file(space),
                      "configurations": len(self.schedule_space.all_schedules())}
        if executor_kind(sysc) == "live":
            ex = self._executor or SparseTIRLiveExecutor(sysc)
            return {"executor": "live (timed on this GPU)", "stack": ex.info(),
                    "baseline_config": sysc.get("baseline_config"), "space_file": space_file}
        tables = {}
        for key in ("runtime_csv", "test_csv", "baseline_csv"):
            path = sysc.get(key)
            if path:
                path = os.path.expandvars(str(path))
                tables[key] = {"path": path, "sha256": sha256_file(path)}
        return {"executor": "csv lookup (modelled times)", "lookup_tables": tables,
                "baseline_config": sysc.get("baseline_config"), "space_file": space_file}

    @classmethod
    def fixed_pool(cls, cfg, test_matrices):
        """The rank metrics' pool: the whole sweep with lookup times per test matrix (modelled; NaN: no row)."""
        waco_cfg = cfg.get("waco", {})
        if (waco_cfg.get("testing") or {}).get("f6_pool"):
            raise ConfigError("testing.f6_pool: SparseTIR ranks its whole sweep from the lookup tables; "
                              "a drawn pool is not used")
        return cls.space_times(cfg, test_matrices)

    @classmethod
    def space_times(cls, cfg, inputs):
        """The sweep's lookup times (modelled; NaN: no row), [inputs x configurations], with their description."""
        waco_cfg = cfg.get("waco", {})
        if executor_kind({**waco_cfg, **(cfg.get("system") or {})}) == "live":
            raise ConfigError("SparseTIR: the whole sweep's times come from the recorded tables; under "
                              "system.executor = live make them with `sweep sparsetir` and point a lookup "
                              "config at them")
        space = _schedule_space(waco_cfg.get("program", "spmm"), waco_cfg)
        pool = space.all_schedules()
        lines = [space.encode_line(space.parse_schedule_string(s)) for s in pool]
        ex = SparseTIRLookupExecutor({**waco_cfg, **(cfg.get("system") or {})})
        times = np.full((len(inputs), len(pool)), np.nan)
        for i, m in enumerate(inputs):
            for j, line in enumerate(lines):
                t = ex.lookup(m, line)
                if t is not None:
                    times[i, j] = t
        return pool, times, {"source": "SparseTIR sweep, lookup tables (modelled)",
                             "tables": ex.context("").build_id, "space_file": space.space_file()}

    def draw_f6_pools(self, test_matrices, n, seed):
        raise ConfigError("f6-pool: SparseTIR's pool is its whole sweep; there is nothing to draw")

    def measure_f6_pools(self, pools_path):
        raise ConfigError("f6-pool: SparseTIR's times are lookups; there is nothing to measure")

    def _make_executor(self, system_config: dict):
        if executor_kind(system_config) == "live":
            ex = SparseTIRLiveExecutor(system_config)
            self.logger.info(f"SparseTIR live executor: {ex.program}, {ex.build_workers} build processes, "
                             f"the default {ex.baseline_config} timed beside every batch")
            return ex
        ex = SparseTIRLookupExecutor(system_config)
        self.logger.info(
            f"SparseTIR lookup executor ready: {len(ex._runtime)} (matrix,config) runtimes, "
            f"{len(ex._baseline)} baselines"
            + (f"; the baseline elsewhere is {ex._baseline_config}'s lookup" if ex._baseline_config else ".")
        )
        return ex


def train_sparsetir_model(cfg: Dict[str, Any], training_data_path: str, dataset_path: str,
                          training_type: str = "activelearn", test_model: bool = False,
                          resume: Optional[Dict[str, Any]] = None) -> bool:
    from ..training.active_learning.resume import ResumeSpec, RunInterrupted, RunRefused
    try:
        if test_model:
            check_test_setup(cfg, training_data_path, dataset_path, SparseTIRTrainingPipeline)
        config = create_waco_training_config(cfg, training_type=training_type)
        pipeline = SparseTIRTrainingPipeline(config, training_data_path, dataset_path, cfg,
                                             resume=ResumeSpec.from_dict(resume))
        pipeline.train()
        if test_model:
            pipeline.test_model()
        return True
    except (RunInterrupted, RunRefused):
        raise
    except Exception as e:  # pragma: no cover
        import logging
        logging.error(f"SparseTIR training failed: {e}")
        logging.error(traceback.format_exc())
        return False


class SparseTIRSpmmTrainer(Trainer):
    """Trainer for the SparseTIR SpMM cost model."""

    def train(self, cfg: Dict[str, Any]) -> None:
        cfg = dict(cfg)
        resume = cfg.pop("resume", None)
        training_type = cfg.get("training_type", "activelearn")
        test_model = cfg.get("test_model", False)
        cfg["waco"] = cfg.get("sparsetir", {})
        st = cfg["waco"]
        training_data_path = st.get("training_data", {}).get("path", "")
        dataset_path = st.get("dataset", {}).get("path", "")
        print(f"SparseTIRSpmmTrainer.train() ({training_type})")
        print(f"  training_data: {training_data_path}")
        print(f"  dataset:       {dataset_path}")
        ok = train_sparsetir_model(cfg, training_data_path, dataset_path,
                                   training_type=training_type, test_model=test_model, resume=resume)
        if not ok:
            raise RuntimeError("SparseTIR training or testing failed; the traceback is in the run log")
        print("Training completed successfully!")
