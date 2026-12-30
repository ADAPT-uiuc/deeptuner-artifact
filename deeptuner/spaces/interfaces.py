from __future__ import annotations

import abc
import dataclasses
import json
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    import numpy as np


@dataclasses.dataclass
class Schedule:
    """An assignment of a value to every parameter of the search space."""
    id: str
    assignment: Dict[str, Any]


class ScheduleSpace(abc.ABC):
    @classmethod
    @abc.abstractmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "ScheduleSpace":
        raise NotImplementedError

    @abc.abstractmethod
    def manipulator(self) -> Any:
        """Return an OpenTuner ConfigurationManipulator defining the search space."""
        raise NotImplementedError

    @abc.abstractmethod
    def sample(self, n: int, program: Optional[Any] = None, input_path: Optional[str] = None) -> List[Schedule]:
        """Sample n schedules. Implementations may use program and input_path to apply constraints."""
        raise NotImplementedError

    @abc.abstractmethod
    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        raise NotImplementedError

    @abc.abstractmethod
    def is_valid(self, schedule: Schedule) -> bool:
        raise NotImplementedError

    @abc.abstractmethod
    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        """Encode a schedule assignment to a fixed-dimension float32 vector for HNSW indexing."""
        raise NotImplementedError

    @abc.abstractmethod
    def parse_schedule_string(self, schedule_str: str) -> Dict[str, Any]:
        """Parse an encoded schedule string back to an assignment dict (inverse of encode_line)."""
        raise NotImplementedError

    @abc.abstractmethod
    def encode_line(self, assignment: Dict[str, Any]) -> str:
        """Encode an assignment dict to its canonical CSV/deduplication key (inverse of parse_schedule_string)."""
        raise NotImplementedError

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        """Convert an OpenTuner config dict to a Schedule. Default sets id = str(config); override to use encode_line."""
        return Schedule(id=str(config), assignment=config)

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        return schedule.assignment.copy()

    @abc.abstractmethod
    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        """Write the schedule to disk in the executor's format and return the file's path, for the caller to remove."""
        raise NotImplementedError


@dataclasses.dataclass
class Program:
    """A program (computation) to be optimized, identified by id."""
    id: str                   # canonical name, used for cache keys
    artifact: Any = None


class ProgramSpace(abc.ABC):
    """Generates or enumerates the programs to be optimized."""

    @abc.abstractmethod
    def gen_program(self) -> Program:
        """Return the next program to optimize (random or sequential)."""
        raise NotImplementedError

    @abc.abstractmethod
    def list_programs(self) -> List[Program]:
        """Return all available programs (useful for exhaustive sweeps)."""
        raise NotImplementedError


class ProgramGenerator(abc.ABC):
    """Samples new programs from a program search space (e.g. random DAG generation for Halide)."""

    @abc.abstractmethod
    def gen_program(self, n: int = 1) -> List[Program]:
        """Return up to n freshly generated programs."""
        raise NotImplementedError

    def is_valid(self, program: Program) -> bool:
        """True if the generated program is structurally valid (e.g. compiles); True unless overridden."""
        return True


class InputFeeder(abc.ABC):
    """Produces input artifact paths for a given program."""

    @abc.abstractmethod
    def gen_input(self, program: Program) -> str:
        """Return a path to an input artifact for the given program."""
        raise NotImplementedError

    @abc.abstractmethod
    def list_inputs(self, program: Program) -> List[str]:
        """Return all available input paths for the given program."""
        raise NotImplementedError


class ScheduleGenerator(abc.ABC):
    """Generates candidate schedules for a (program, input) pair."""

    @abc.abstractmethod
    def gen_schedule(self, program: Program, input_path: str, n: int = 1) -> List[Schedule]:
        """Return up to n valid schedules for the given (program, input) pair."""
        raise NotImplementedError

    @abc.abstractmethod
    def is_valid(self, schedule: Schedule, program: Program, input_path: str) -> bool:
        """Return True if the schedule is valid for this (program, input) pair."""
        raise NotImplementedError


class AutoTuner(abc.ABC):
    """Interface of a tuning driver; a new search algorithm implements AutoTunerStrategy instead."""

    @abc.abstractmethod
    def run(self, input_path: str, timeout_sec: int, **kwargs) -> Tuple[Optional[Schedule], Optional[float]]:
        """Run autotuning; return (best_schedule, best_runtime_ms) or (None, None)."""
        raise NotImplementedError

    @abc.abstractmethod
    def get_best_config(self) -> Optional[Dict[str, Any]]:
        """Return the best configuration found, or None."""
        raise NotImplementedError

    def save_final_config(self, output_path: str) -> None:
        config = self.get_best_config()
        if config is None:
            raise ValueError("No configuration to save")
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
