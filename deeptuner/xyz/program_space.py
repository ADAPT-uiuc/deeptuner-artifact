from __future__ import annotations

import os
import random
from typing import Any, Dict, List, Optional

from ..spaces import Program, ProgramSpace, ProgramGenerator, InputFeeder, ScheduleGenerator, Schedule
from .schedule_space import XyzSystemScheduleSpace


class XyzSystemProgramGenerator(ProgramGenerator):
    """Samples new programs, for a system that searches over programs; a fixed-program system needs none."""

    def __init__(self, program_space: "XyzSystemProgramSpace", cfg: Optional[Dict[str, Any]] = None):
        self._program_space = program_space
        self._cfg = cfg or {}

    def gen_program(self, n: int = 1) -> List[Program]:
        programs = []
        for _ in range(n):
            candidate = self._program_space.gen_program()
            if self.is_valid(candidate):
                programs.append(candidate)
        return programs


class XyzSystemProgramSpace(ProgramSpace):
    """The programs that can be tuned: one for a fixed kernel; a system searching over programs generates them."""

    VALID_PROGRAMS = ('default',)  # the system's program identifiers

    def __init__(self, program_name: str = 'default'):
        if program_name not in self.VALID_PROGRAMS:
            raise ValueError(
                f"Unknown XYZ program '{program_name}'. Valid: {self.VALID_PROGRAMS}"
            )
        self._program = Program(id=program_name, artifact=program_name)

    def gen_program(self) -> Program:
        return self._program

    def list_programs(self) -> List[Program]:
        return [Program(id=p, artifact=p) for p in self.VALID_PROGRAMS]


class XyzSystemInputFeeder(InputFeeder):
    """Supplies input artifact paths from a text file, cycling round-robin."""

    def __init__(self, training_data_path: str, dataset_path: str, split: str = 'train'):
        self._dataset_path = dataset_path
        self._inputs = self._load(training_data_path, split)
        self._idx = 0

    def gen_input(self, program: Program) -> str:
        if not self._inputs:
            raise RuntimeError("No inputs available in XyzSystemInputFeeder.")
        path = self._inputs[self._idx % len(self._inputs)]
        self._idx += 1
        return path

    def list_inputs(self, program: Program) -> List[str]:
        return list(self._inputs)

    @staticmethod
    def _load(training_data_path: str, split: str) -> List[str]:
        txt_path = os.path.join(training_data_path, f"{split}.txt")
        if not os.path.exists(txt_path):
            return []
        with open(txt_path) as f:
            return [line.strip() for line in f if line.strip()]


class XyzSystemScheduleGenerator(ScheduleGenerator):
    """Generates valid schedules for a (program, input) pair."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self._cfg = cfg or {}
        self._space = XyzSystemScheduleSpace(cfg)

    def gen_schedule(self, program: Program, input_path: str, n: int = 1) -> List[Schedule]:
        return self._space.sample(n, program=program, input_path=input_path)

    def is_valid(self, schedule: Schedule, program: Program, input_path: str) -> bool:
        return self._space.is_valid(schedule)
