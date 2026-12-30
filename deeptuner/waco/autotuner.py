"""WACO autotuner using OpenTuner for schedule search."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Optional, Tuple

from ..search._opentuner_path import ensure_opentuner_path
ensure_opentuner_path()

try:
    from opentuner import MeasurementInterface, Result
    from opentuner.resultsdb.models import Configuration
    OPENTUNER_AVAILABLE = True
    _opentuner_import_error = None
except ImportError as e:
    OPENTUNER_AVAILABLE = False
    MeasurementInterface = None
    Result = None
    Configuration = None
    _opentuner_import_error = str(e)

from ..spaces import Schedule
from .executor import WacoExecutor
from .schedule_space import WacoSpmmScheduleSpace, WacoSddmmScheduleSpace, WacoSpmvScheduleSpace
from .utils import matrix_name, build_env, get_schedules_dir

log = logging.getLogger(__name__)


if OPENTUNER_AVAILABLE and MeasurementInterface is not None:
    class WacoTuner(MeasurementInterface):
        """OpenTuner MeasurementInterface for WACO schedule search (spmm, sddmm, spmv)."""

        def __init__(self,
                     schedule_space,
                     executor: WacoExecutor,
                     input_path: str,
                     program_name: str = 'spmm',
                     args=None,
                     **kwargs):
            if not OPENTUNER_AVAILABLE:
                raise ImportError(
                    f"OpenTuner is not available. Please install dependencies: "
                    f"pip install future past. Error: {_opentuner_import_error}"
                )

            manipulator = schedule_space.manipulator()
            super().__init__(
                args=args,
                project_name='waco',
                program_name=program_name,
                program_version='1.0',
                manipulator=manipulator,
                **kwargs
            )

            self.schedule_space = schedule_space
            self.executor = executor
            self.matrix_path = input_path
            self.matrix_name = matrix_name(input_path)
            self.waco_binary = executor.build(program_name)
            self.schedules_dir = get_schedules_dir(executor.cfg)
            if not self.schedules_dir:
                raise ValueError("WacoTuner requires 'schedules_dir' in system config")

            self.best_runtime: Optional[float] = None
            self.best_config: Optional[Dict[str, Any]] = None

        def manipulator(self):
            return self.schedule_space.manipulator()

        def run(self, desired_result, input, limit):
            """Run one configuration; return Result with runtime in seconds."""
            cfg = desired_result.configuration.data
            log.debug(f"Evaluating configuration: {cfg}")

            rankorder = cfg.get('rankorder', [])
            if isinstance(self.schedule_space, WacoSddmmScheduleSpace):
                valid_ro = self.schedule_space._filter_rankorder(rankorder, cfg.get('ksplit', 1))
            elif isinstance(self.schedule_space, WacoSpmvScheduleSpace):
                valid_ro = self.schedule_space._filter_rankorder(rankorder)
            else:  # WacoSpmmScheduleSpace (default)
                valid_ro = self.schedule_space._filter_rankorder(rankorder, cfg.get('jsplit', 1))
            if not valid_ro:
                return Result(time=float('inf'))

            schedule = self.schedule_space.config_to_schedule(cfg)
            schedule_file = self.schedule_space.materialize_schedule(
                schedule=schedule,
                input_path=self.matrix_path,
                output_dir=self.schedules_dir
            )

            cmd = [self.waco_binary, self.matrix_path, schedule_file]
            env = os.environ.copy()
            for k, v in (self.executor.cfg.get("env") or {}).items():
                env[str(k)] = str(v)

            timeout_sec = limit if (limit and limit != float('inf')) else 180
            try:
                run_result = self.call_program(cmd, limit=timeout_sec, env=env)
            except Exception:
                return Result(time=float('inf'))

            if run_result.get('timeout', False):
                return Result(time=float('inf'))

            if run_result.get('returncode', 0) != 0:
                return Result(time=float('inf'))

            runtime_sec = run_result.get('time', None)
            stdout = run_result.get('stdout', b'').decode('utf-8', errors='ignore')
            stderr = run_result.get('stderr', b'').decode('utf-8', errors='ignore')

            if stderr and any(kw in stderr.lower() for kw in ['error', 'failed', 'exception', 'abort']):
                return Result(time=float('inf'))

            if runtime_sec is None:
                match = re.search(r'runtime_ms\s*=\s*([\d.eE+-]+)', stdout)
                if not match:
                    match = re.search(r'WACO\s*:\s*([\d.eE+-]+)\s*ms', stdout)
                if match:
                    runtime_ms = float(match.group(1))
                    runtime_sec = float('inf') if runtime_ms >= 1e8 else runtime_ms / 1000.0
                else:
                    runtime_sec = float('inf')

            success = runtime_sec != float('inf') and runtime_sec is not None and runtime_sec > 0
            if success:
                if self.best_runtime is None or runtime_sec < self.best_runtime:
                    self.best_runtime = runtime_sec
                    self.best_config = cfg.copy()
                    log.info(f"New best runtime: {runtime_sec * 1000:.2f} ms")

            try:
                from ..utils.execution_db import use_executor
                exec_db = use_executor(self.executor, self.waco_binary,
                                       {matrix_name(self.matrix_path): self.matrix_path})
                program_name = self._program if hasattr(self, '_program') else 'spmm'
                exec_db.log_execution(
                    system='waco',
                    program=program_name,
                    input=matrix_name(self.matrix_path),
                    schedule=schedule.id,
                    runtime_ms=runtime_sec * 1000.0 if success else None,
                    success=success,
                    error=None if success else "Execution failed or timed out",
                    config={'timeout_sec': timeout_sec, 'limit': limit},
                    device='cpu'
                )
            except Exception as e:
                log.warning(f"Could not log to execution database: {e}")

            return Result(time=runtime_sec if runtime_sec is not None else float('inf'))

        def save_final_config(self, configuration: Configuration):
            """Save best schedule to file and print summary."""
            if configuration and configuration.data:
                cfg = configuration.data
                schedule = self.schedule_space.config_to_schedule(cfg)
                output_file = self.schedule_space.materialize_schedule(
                    schedule=schedule,
                    input_path=self.matrix_path,
                    output_dir=self.schedules_dir
                )
                import shutil
                optimal_file = output_file.replace('.txt', '_optimal.txt')
                shutil.move(output_file, optimal_file)
                output_file = optimal_file

                print(f"Optimal WACO schedule written to: {output_file}")
                print(f"Schedule: {schedule.id}")
                if self.best_runtime:
                    print(f"Best runtime: {self.best_runtime * 1000:.6f} ms")

                try:
                    self.manipulator().save_to_file(
                        configuration.data,
                        f"{self.matrix_name}_optimal_config.json"
                    )
                except Exception:
                    pass
    # Alias for existing imports.
    WacoSpmmTuner = WacoTuner
else:
    class WacoTuner:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                f"OpenTuner is not available. Please install dependencies: "
                f"pip install future past. Error: {_opentuner_import_error}"
            )

    # Alias for existing imports.
    WacoSpmmTuner = WacoTuner
