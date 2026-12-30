from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from ..utils.config import Config
from ..core.executors import ExecutionResult
from ..spaces import (
    AutoTuner as AutoTunerBase,
    Schedule,
    ProgramSpace, InputFeeder, ScheduleGenerator,
)
from ..core.registry import registry
from ..utils.logger import CsvLogger
from ..utils.datasets import DatasetProvider


class AutoTuner(AutoTunerBase):
    """Generic autotuner that works with any registered system."""

    def __init__(
        self,
        cfg: Config,
        program_space: Optional[ProgramSpace] = None,
        input_feeder: Optional[InputFeeder] = None,
        schedule_generator: Optional[ScheduleGenerator] = None,
        strategy: str = 'random',
        strategy_kwargs: Optional[Dict[str, Any]] = None,
        program_name: str = '',
        # Override executor/schedule_space
        executor=None,
        schedule_space=None,
    ):
        self.cfg = cfg
        self.system_name = cfg.system.get("name", "unknown")

        if executor is not None and schedule_space is not None:
            self.executor = executor
            self.schedule_space = schedule_space
        else:
            self.executor_class = registry.get_executor(self.system_name)
            self.schedule_space_class = registry.get_schedule_space(self.system_name)
            self.executor = self.executor_class(cfg.system)
            self.schedule_space = self.schedule_space_class.from_config(
                cfg.get_search_space()
            )

        self.program_space = program_space
        self.input_feeder = input_feeder
        self.schedule_generator = schedule_generator

        self._strategy_name = strategy
        self._strategy_kwargs = strategy_kwargs or {}
        self._program_name = program_name or cfg.system.get('program_name', '')
        self._active_strategy = None  # set by run(); exposes get_best_config()

        self.history: List[Tuple[Schedule, ExecutionResult]] = []
        self.best_schedule: Optional[Schedule] = None
        self.best_runtime: Optional[float] = None

    def _build_strategy(self, input_path: str):
        """Instantiate the configured AutoTunerStrategy for a given input path."""
        from .strategies import (
            OpenTunerStrategy,
            RandomSearchStrategy,
            BeamSearchStrategy,
            MonteCarloStrategy,
            ModelGuidedStrategy,
        )

        name = self._strategy_name
        kwargs = self._strategy_kwargs.copy()
        program_name = self._program_name

        common = dict(
            schedule_space=self.schedule_space,
            executor=self.executor,
            input_path=input_path,
            program_name=program_name or None,
        )

        if name == 'random':
            kwargs.setdefault('num_samples', 100)
            return RandomSearchStrategy(**common, **kwargs)

        elif name == 'beam':
            kwargs.setdefault('beam_width', 10)
            kwargs.setdefault('max_iterations', 50)
            return BeamSearchStrategy(**common, **kwargs)

        elif name == 'montecarlo':
            kwargs.setdefault('num_simulations', 1000)
            kwargs.setdefault('exploration_constant', 1.41)
            return MonteCarloStrategy(**common, **kwargs)

        elif name == 'opentuner':
            opentuner_args = kwargs.pop('opentuner_args', {})
            opentuner_tuner_class = kwargs.pop('opentuner_tuner_class', None)

            if opentuner_tuner_class is None:
                base_class = registry.get_opentuner_class(self.system_name)
                _pname = program_name or ''

                class _TunerForProgram(base_class):
                    def __init__(self_, schedule_space, executor, input_path, args, **kw):  # noqa: N805
                        super().__init__(
                            schedule_space=schedule_space, executor=executor,
                            input_path=input_path, program_name=_pname,
                            args=args, **kw,
                        )

                opentuner_tuner_class = _TunerForProgram

            return OpenTunerStrategy(
                **common,
                opentuner_tuner_class=opentuner_tuner_class,
                opentuner_args=opentuner_args,
                **kwargs,
            )

        elif name == 'model_guided':
            model = kwargs.pop('model')
            candidate_pool = kwargs.pop('candidate_pool')
            selector = kwargs.pop('selector', None)
            topk = kwargs.pop('topk', 20)
            embedding_dim = kwargs.pop('embedding_dim', None)
            input_embedding_fn = kwargs.pop('input_embedding_fn', None)
            return ModelGuidedStrategy(
                **common,
                model=model,
                candidate_pool=candidate_pool,
                selector=selector,
                topk=topk,
                embedding_dim=embedding_dim,
                input_embedding_fn=input_embedding_fn,
                **kwargs,
            )

        else:
            raise ValueError(
                f"Unknown strategy '{name}'. "
                f"Valid options: random, beam, montecarlo, opentuner, model_guided"
            )

    def run_single_evaluation(self, input_path: str, schedule: Schedule,
                              logger: Optional[CsvLogger] = None) -> ExecutionResult:
        schedules_dir = self.cfg.system.get("schedules_dir", "/tmp/deeptuner_schedules")
        os.makedirs(schedules_dir, exist_ok=True)
        schedule_file = self.schedule_space.materialize_schedule(
            schedule, input_path, schedules_dir
        )

        timeout = self.cfg.get_timeout_sec()
        result = self.executor.execute(program_path="", input_path=input_path, timeout_sec=timeout)

        try:
            if schedule_file and os.path.exists(schedule_file):
                os.remove(schedule_file)
        except Exception:
            pass

        if logger:
            input_name = os.path.basename(input_path)
            logger.log(input=input_name, schedule=schedule.id,
                       runtime_ms=result.runtime_ms, success=result.success)

        self.history.append((schedule, result))
        if result.success and result.runtime_ms is not None:
            if self.best_runtime is None or result.runtime_ms < self.best_runtime:
                self.best_runtime = result.runtime_ms
                self.best_schedule = schedule

        return result

    def run_sampling_evaluation(self, input_path: str, num_samples: int,
                                out_csv: str) -> None:
        """Run evaluation with random sampling (bypasses strategy dispatch)."""
        logger = CsvLogger(out_csv)
        schedules = self.schedule_space.sample(num_samples)
        for schedule in schedules:
            self.run_single_evaluation(input_path, schedule, logger)

    def run_dataset_evaluation(self, dataset: DatasetProvider, out_csv: str) -> None:
        logger = CsvLogger(out_csv)
        for item in dataset.iter():
            schedule = self.schedule_space.sample(1)[0]
            self.run_single_evaluation(item.path, schedule, logger)

    def run_topk_evaluation(self, input_path: str, out_csv: str) -> None:
        """Run evaluation using top-k schedules from cost model."""
        try:
            trainer_class = registry.get_trainer(self.system_name)
            trainer = trainer_class()
            schedules = trainer.get_topk_schedules(input_path)
        except (ValueError, AttributeError):
            schedules = self.schedule_space.sample(10)

        logger = CsvLogger(out_csv)
        for schedule in schedules:
            self.run_single_evaluation(input_path, schedule, logger)

    def get_best_schedule(self) -> Optional[Schedule]:
        return self.best_schedule

    def get_history(self) -> List[Tuple[Schedule, ExecutionResult]]:
        return self.history.copy()

    def run_loop(
        self,
        iterations: int,
        schedules_per_input: int = 1,
        logger: Optional[CsvLogger] = None,
    ) -> Tuple[Optional[Schedule], Optional[float]]:
        """Run the generic tuning loop using ProgramSpace / InputFeeder / ScheduleGenerator."""
        if self.program_space is None or self.input_feeder is None or self.schedule_generator is None:
            raise RuntimeError(
                "run_loop() requires program_space, input_feeder, and schedule_generator "
                "to be passed to AutoTuner.__init__()."
            )

        for _ in range(iterations):
            program = self.program_space.gen_program()
            input_path = self.input_feeder.gen_input(program)
            schedules = self.schedule_generator.gen_schedule(
                program, input_path, n=schedules_per_input
            )
            for schedule in schedules:
                self.run_single_evaluation(input_path, schedule, logger)

        return self.best_schedule, self.best_runtime

    def run(self, input_path: str, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        """Run autotuning using the configured strategy; return (best_schedule, best_runtime_ms)."""
        if (
            self.program_space is not None
            and self.input_feeder is not None
            and self.schedule_generator is not None
        ):
            program = self.program_space.gen_program()
            input_path = self.input_feeder.gen_input(program)

        strategy = self._build_strategy(input_path)
        self._active_strategy = strategy

        best_schedule, best_runtime_ms = strategy.run(timeout_sec=timeout_sec, **kwargs)

        if best_schedule is not None:
            self.best_schedule = best_schedule
            self.best_runtime = best_runtime_ms

        return self.best_schedule, self.best_runtime

    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Return the best config from the active strategy, or from best_schedule."""
        if self._active_strategy is not None:
            return self._active_strategy.get_best_config()
        return self.best_schedule.assignment if self.best_schedule is not None else None
