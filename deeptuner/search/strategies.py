"""Autotuner strategy interface and currently implemented strategies (random, beam, Monte Carlo, OpenTuner, model-guided)."""

from __future__ import annotations

import abc
import os
import socket
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from ..core.executors import ProgramExecutor
from ..spaces import AutoTuner, Schedule, ScheduleSpace
from ..utils import input_name as _input_name


class AutoTunerStrategy(abc.ABC):
    """Base class for search strategies. Subclass and implement run(); use evaluate_schedule() for individual evaluations."""

    def __init__(self,
                 schedule_space: ScheduleSpace,
                 executor: ProgramExecutor,
                 input_path: str,
                 program_name: Optional[str] = None,
                 **kwargs):
        self.schedule_space = schedule_space
        self.executor = executor
        self.input_path = input_path
        self.input_name = self._get_input_name(input_path)
        self.program_name = program_name
        self.best_schedule: Optional[Schedule] = None
        self.best_runtime_ms: Optional[float] = None

        try:
            self.manipulator = schedule_space.manipulator()
        except Exception as e:
            raise ValueError(
                f"ScheduleSpace must implement manipulator() method. Error: {e}"
            )

    @staticmethod
    def _get_input_name(input_path: str) -> str:
        return _input_name(input_path)

    def _maybe_update_best(
        self, runtime_ms: float, schedule: Schedule
    ) -> Tuple[bool, str]:
        """Update best if runtime_ms improves; return (is_new_best, status_label)."""
        is_new_best = self.best_runtime_ms is None or runtime_ms < self.best_runtime_ms
        if is_new_best:
            self.best_runtime_ms = runtime_ms
            self.best_schedule = schedule
        return is_new_best, "NEW BEST" if is_new_best else "OK"

    @abc.abstractmethod
    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        """Run search; return (best_schedule, best_runtime_ms) or (None, None)."""
        raise NotImplementedError

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Get the best configuration found during autotuning."""
        if self.best_schedule:
            return self.schedule_space.schedule_to_config(self.best_schedule)
        return None

    def _format_best_runtime(self) -> str:
        """Format best_runtime_ms for display, returning 'N/A' when not yet set."""
        return f"{self.best_runtime_ms:.2f}" if self.best_runtime_ms is not None else "N/A"

    def _get_schedules_dir(self) -> Optional[str]:
        """Return the schedules directory from executor.cfg, or None."""
        return self.executor.cfg.get('schedules_dir', None)

    def evaluate_schedule(self, schedule: Schedule, timeout_sec: int) -> Tuple[bool, Optional[float]]:
        """Materialize, execute, and log a schedule; return (success, runtime_ms)."""
        self._last_timeout = timeout_sec
        output_dir = self._get_schedules_dir()

        if output_dir is None:
            import warnings
            warnings.warn(
                f"{type(self).__name__}._get_schedules_dir() returned None — "
                f"'schedules_dir' was not found in executor.cfg. "
                f"Falling back to a temporary directory; the executor may not "
                f"find the materialized schedule file and execution will likely fail. "
                f"Override _get_schedules_dir() in your strategy subclass or add "
                f"'schedules_dir' to the system config to fix this.",
                UserWarning,
                stacklevel=2,
            )
            output_dir = tempfile.mkdtemp()

        try:
            config_path = self.schedule_space.materialize_schedule(
                schedule=schedule,
                input_path=self.input_path,
                output_dir=output_dir
            )
        except Exception as e:
            return False, None

        try:
            program_name = (
                self.program_name
                or self.executor.cfg.get('program_name', '')
                or ''
            )
            program_artifact = self.executor.build(program_name)
        except Exception as e:
            return False, None

        try:
            result = self.executor.run(
                program_artifact=program_artifact,
                input_artifact=self.input_path,
                timeout_sec=timeout_sec
            )
        except Exception as e:
            return False, None

        try:
            self._log_to_database(
                schedule=schedule,
                runtime_ms=result.runtime_ms,
                success=result.success,
                error=result.error
            )
        except Exception as e:
            pass

        if result.success and result.runtime_ms is not None:
            return True, result.runtime_ms
        else:
            return False, None

    def _log_to_database(
        self,
        schedule: Schedule,
        runtime_ms: Optional[float],
        success: bool,
        error: Optional[str] = None
    ) -> None:
        """Log an execution result to the global database."""
        try:
            from ..utils.execution_db import use_executor

            system_name = self.executor.cfg.get('system_name', type(self.executor).__name__)
            input_name = _input_name(self.input_path)
            program_name = (
                self.program_name
                or self.executor.cfg.get('program_name', '')
                or system_name
            )
            exec_db = use_executor(self.executor, self.executor.build(program_name),
                                   {input_name: self.input_path})
            exec_db.log_execution(
                system=system_name,
                program=program_name,
                input=input_name,
                schedule=schedule.id,
                runtime_ms=runtime_ms,
                success=success,
                error=error,
                config={
                    'timeout_sec': getattr(self, '_last_timeout', None),
                    'input_path': self.input_path,
                },
                device='cpu',
            )
        except Exception:
            pass


class OpenTunerStrategy(AutoTunerStrategy):
    """OpenTuner-based search. Requires a system-specific MeasurementInterface class."""

    def __init__(self,
                 schedule_space: ScheduleSpace,
                 executor: ProgramExecutor,
                 input_path: str,
                 opentuner_tuner_class: Optional[Any] = None,
                 opentuner_args: Optional[Dict[str, Any]] = None,
                 **kwargs):
        super().__init__(schedule_space, executor, input_path, **kwargs)

        from ._opentuner_path import ensure_opentuner_path  # noqa: F401
        ensure_opentuner_path()
        try:
            from opentuner import default_argparser
        except ImportError as e:
            raise ImportError(
                f"OpenTuner is not available. "
                f"pip install future past. Error: {e}"
            )

        if opentuner_tuner_class is None:
            raise ValueError(
                f"OpenTunerStrategy requires opentuner_tuner_class. "
                f"Pass it via strategy_kwargs or register it with "
                f"registry.register_opentuner_class(system_name, cls)."
            )

        parser = default_argparser()

        _db_dir = tempfile.mkdtemp(prefix='deeptuner_opentuner_')
        _db_path = os.path.join(_db_dir, socket.gethostname() + '.db')

        default_args = [
            '--stop-after', '300',
            '--parallelism', '1',
            '--database', f'sqlite:///{_db_path}',
        ]

        if opentuner_args:
            for key, value in opentuner_args.items():
                if key.startswith('--'):
                    default_args.extend([key, str(value)])
                else:
                    default_args.extend([f'--{key}', str(value)])

        args = parser.parse_args(default_args)

        self.opentuner_tuner = opentuner_tuner_class(
            schedule_space=schedule_space,
            executor=executor,
            input_path=input_path,
            args=args
        )

    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        if 'args' not in self.executor.cfg:
            self.executor.cfg['args'] = {}
        self.executor.cfg['args']['timeout_sec'] = timeout_sec

        try:
            from opentuner.tuningrunmain import init_logging
            init_logging()
        except:
            pass

        print("Starting OpenTuner autotuning...")
        print("-" * 60)
        sys.stdout.flush()

        try:
            from opentuner.tuningrunmain import TuningRunMain
            driver = TuningRunMain(self.opentuner_tuner, self.opentuner_tuner.args)
            driver.main()
            print("-" * 60)
            print("OpenTuner autotuning completed.")
        except KeyboardInterrupt:
            print("\nAutotuning interrupted by user")
        except Exception as e:
            print(f"Error during autotuning: {e}")
            import traceback
            traceback.print_exc()

        if hasattr(self.opentuner_tuner, 'best_config') and self.opentuner_tuner.best_config:
            self.best_schedule = self.schedule_space.config_to_schedule(
                self.opentuner_tuner.best_config
            )
            if hasattr(self.opentuner_tuner, 'best_runtime') and self.opentuner_tuner.best_runtime:
                self.best_runtime_ms = self.opentuner_tuner.best_runtime * 1000.0

        return self.best_schedule, self.best_runtime_ms

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        if hasattr(self, 'opentuner_tuner') and hasattr(self.opentuner_tuner, 'best_config'):
            return self.opentuner_tuner.best_config
        return None


class RandomSearchStrategy(AutoTunerStrategy):
    """Uniform random search over the schedule space."""

    def __init__(self,
                 schedule_space: ScheduleSpace,
                 executor: ProgramExecutor,
                 input_path: str,
                 num_samples: int = 100,
                 **kwargs):
        super().__init__(schedule_space, executor, input_path, **kwargs)
        self.num_samples = num_samples

    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        print(f"Random Search: Evaluating {self.num_samples} random samples...")
        print(f"{'Iteration':<12} {'Runtime (ms)':<15} {'Best (ms)':<15} {'Status':<10}")
        print("-" * 60)

        for i in range(self.num_samples):
            config = self.manipulator.random()
            schedule = self.schedule_space.config_to_schedule(config)
            success, runtime_ms = self.evaluate_schedule(schedule, timeout_sec)

            best_str = self._format_best_runtime()
            if success and runtime_ms is not None:
                _, status = self._maybe_update_best(runtime_ms, schedule)
                print(f"{i+1:<12} {runtime_ms:<15.2f} {best_str:<15} {status:<10}")
            else:
                print(f"{i+1:<12} {'FAILED':<15} {best_str:<15} {'FAILED':<10}")

        print("-" * 60)
        if self.best_schedule:
            print(f"Random Search complete. Best runtime: {self.best_runtime_ms:.2f} ms")
        else:
            print("Random Search complete. No valid schedules found.")

        return self.best_schedule, self.best_runtime_ms


class BeamSearchStrategy(AutoTunerStrategy):
    """Beam search: maintains top-k candidates and expands neighbors iteratively."""

    def __init__(self,
                 schedule_space: ScheduleSpace,
                 executor: ProgramExecutor,
                 input_path: str,
                 beam_width: int = 10,
                 max_iterations: int = 50,
                 **kwargs):
        super().__init__(schedule_space, executor, input_path, **kwargs)
        self.beam_width = beam_width
        self.max_iterations = max_iterations

    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        print(f"Beam Search: Initializing beam with {self.beam_width} random samples...")
        beam = []
        print(f"{'Phase':<15} {'Iteration':<12} {'Runtime (ms)':<15} {'Best (ms)':<15} {'Status':<10}")
        print("-" * 75)

        for i in range(self.beam_width):
            config = self.manipulator.random()
            schedule = self.schedule_space.config_to_schedule(config)
            success, runtime_ms = self.evaluate_schedule(schedule, timeout_sec)
            best_str = self._format_best_runtime()
            if success and runtime_ms is not None:
                beam.append((schedule, runtime_ms))
                _, status = self._maybe_update_best(runtime_ms, schedule)
                print(f"{'Initialization':<15} {i+1:<12} {runtime_ms:<15.2f} {best_str:<15} {status:<10}")
            else:
                print(f"{'Initialization':<15} {i+1:<12} {'FAILED':<15} {best_str:<15} {'FAILED':<10}")

        beam.sort(key=lambda x: x[1])
        beam = beam[:self.beam_width]

        if not beam:
            print("-" * 75)
            print("Beam Search: No valid initial candidates found.")
            return None, None

        if self.best_runtime_ms is None:
            self._maybe_update_best(beam[0][1], beam[0][0])

        print("-" * 75)
        print(f"Beam Search: Initial beam ready. Best: {self.best_runtime_ms:.2f} ms")
        print(f"Beam Search: Running {self.max_iterations} iterations...")
        print("-" * 75)

        eval_count = 0
        for iteration in range(self.max_iterations):
            candidates = []
            for schedule, _ in beam:
                for neighbor in self.schedule_space.neighbors(schedule, k=5):
                    eval_count += 1
                    success, runtime_ms = self.evaluate_schedule(neighbor, timeout_sec)
                    best_str = self._format_best_runtime()
                    if success and runtime_ms is not None:
                        candidates.append((neighbor, runtime_ms))
                        _, status = self._maybe_update_best(runtime_ms, neighbor)
                        print(f"{f'Iter {iteration+1}':<15} {eval_count:<12} {runtime_ms:<15.2f} {best_str:<15} {status:<10}")
                    else:
                        print(f"{f'Iter {iteration+1}':<15} {eval_count:<12} {'FAILED':<15} {best_str:<15} {'FAILED':<10}")

            beam.extend(candidates)
            beam.sort(key=lambda x: x[1])
            beam = beam[:self.beam_width]
            if beam:
                self._maybe_update_best(beam[0][1], beam[0][0])

        print("-" * 75)
        print(f"Beam Search complete. Best runtime: {self.best_runtime_ms:.2f} ms")
        return self.best_schedule, self.best_runtime_ms


class MonteCarloStrategy(AutoTunerStrategy):
    """Random sampling with per-config visit statistics, returning the fastest config observed; not a tree search."""

    def __init__(self,
                 schedule_space: ScheduleSpace,
                 executor: ProgramExecutor,
                 input_path: str,
                 num_simulations: int = 1000,
                 exploration_constant: float = 1.41,  # sqrt(2)
                 **kwargs):
        super().__init__(schedule_space, executor, input_path, **kwargs)
        self.num_simulations = num_simulations
        self.exploration_constant = exploration_constant

    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        print(f"Monte Carlo: Running {self.num_simulations} simulations...")
        print(f"{'Simulation':<12} {'Runtime (ms)':<15} {'Best (ms)':<15} {'Status':<10}")
        print("-" * 60)

        config_stats: Dict[str, Any] = {}

        for sim in range(self.num_simulations):
            config = self.manipulator.random()
            config_str = str(config)
            schedule = self.schedule_space.config_to_schedule(config)
            success, runtime_ms = self.evaluate_schedule(schedule, timeout_sec)

            best_str = self._format_best_runtime()
            if success and runtime_ms is not None:
                if config_str not in config_stats:
                    config_stats[config_str] = {'visits': 0, 'total': 0.0, 'best': float('inf'), 'schedule': schedule}
                stats = config_stats[config_str]
                stats['visits'] += 1
                stats['total'] += runtime_ms
                if runtime_ms < stats['best']:
                    stats['best'] = runtime_ms
                is_new_best, status = self._maybe_update_best(runtime_ms, schedule)
                if (sim + 1) % 10 == 0 or sim == 0 or is_new_best:
                    print(f"{sim+1:<12} {runtime_ms:<15.2f} {best_str:<15} {status:<10}")
            else:
                if (sim + 1) % 10 == 0 or sim == 0:
                    print(f"{sim+1:<12} {'FAILED':<15} {best_str:<15} {'FAILED':<10}")

        if config_stats:
            best_key = min(config_stats, key=lambda k: config_stats[k]['best'])
            self._maybe_update_best(config_stats[best_key]['best'], config_stats[best_key]['schedule'])

        print("-" * 60)
        if self.best_schedule:
            print(f"Monte Carlo complete. Best runtime: {self.best_runtime_ms:.2f} ms")
        else:
            print("Monte Carlo complete. No valid schedules found.")

        return self.best_schedule, self.best_runtime_ms


class ModelGuidedStrategy(AutoTunerStrategy):
    """Search guided by a trained cost model through a CandidateSelector (HNSW by default)."""

    def __init__(
        self,
        schedule_space: ScheduleSpace,
        executor: ProgramExecutor,
        input_path: str,
        model: Any,
        candidate_pool: List[str],
        selector: Optional[Any] = None,
        topk: int = 20,
        embedding_dim: Optional[int] = None,
        input_embedding_fn: Optional[Callable[[str], Optional[np.ndarray]]] = None,
        **kwargs,
    ):
        super().__init__(schedule_space, executor, input_path, **kwargs)
        self.model = model
        self.candidate_pool = candidate_pool
        self.topk = topk
        self.input_embedding_fn = input_embedding_fn
        if selector is not None:
            self.selector = selector
        else:
            from ..training.selectors.hnsw_selector import HNSWSelector
            self.selector = HNSWSelector(embedding_dim=embedding_dim or self._infer_embedding_dim())

    def _infer_embedding_dim(self) -> int:
        """Infer schedule embedding output dimensionality from model."""
        if hasattr(self.model, 'embedding_dim'):
            return self.model.embedding_dim
        if hasattr(self.model, 'schedule_encoder'):
            for module in reversed(list(self.model.schedule_encoder.modules())):
                if hasattr(module, 'out_features'):
                    return module.out_features
        return 128  # fallback when the model does not say

    def _get_input_embedding(self) -> Optional[np.ndarray]:
        if self.input_embedding_fn is None:
            raise ValueError(
                "ModelGuidedStrategy requires input_embedding_fn="
                "<Callable[[str], np.ndarray]>.  "
                "Pass it via strategy_kwargs or use a system-specific subclass."
            )
        return self.input_embedding_fn(self.input_path)

    def _sched_str_to_schedule(self, sched_str: str) -> Optional[Schedule]:
        """Convert an encoded schedule string to a Schedule object."""
        try:
            assignment = self.schedule_space.parse_schedule_string(sched_str)
            return self.schedule_space.config_to_schedule(assignment)
        except Exception:
            return None

    def run(self, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        """Run model-guided search: build index, embed input, select topk, evaluate."""
        print(f"ModelGuidedSearch: building index over {len(self.candidate_pool)} candidates "
              f"[selector={type(self.selector).__name__}]")
        self.selector.build_index(self.model, self.candidate_pool, self.schedule_space)

        input_emb = self._get_input_embedding()
        if input_emb is None:
            print("ModelGuidedSearch: input embedding returned None — aborting.")
            return None, None

        candidates = self.selector.select(
            self.model, input_emb, self.candidate_pool,
            k=self.topk, excluded=set(),
        )

        print(f"ModelGuidedSearch: evaluating {len(candidates)} candidates "
              f"for {self.input_name}")
        print(f"{'Rank':<8} {'Runtime (ms)':<15} {'Best (ms)':<15} {'Status':<10}")
        print("-" * 55)

        for i, sched_str in enumerate(candidates):
            schedule = self._sched_str_to_schedule(sched_str)
            best_str = self._format_best_runtime()
            if schedule is None:
                print(f"{i+1:<8} {'PARSE ERR':<15} {best_str:<15} {'FAILED':<10}")
                continue

            success, runtime_ms = self.evaluate_schedule(schedule, timeout_sec)

            if success and runtime_ms is not None:
                _, status = self._maybe_update_best(runtime_ms, schedule)
                best_str = self._format_best_runtime()
                print(f"{i+1:<8} {runtime_ms:<15.2f} {best_str:<15} {status:<10}")
            else:
                print(f"{i+1:<8} {'FAILED':<15} {best_str:<15} {'FAILED':<10}")

        print("-" * 55)
        if self.best_schedule:
            print(f"ModelGuidedSearch complete. Best runtime: {self.best_runtime_ms:.2f} ms")
        else:
            print("ModelGuidedSearch complete. No valid schedules found.")

        return self.best_schedule, self.best_runtime_ms
