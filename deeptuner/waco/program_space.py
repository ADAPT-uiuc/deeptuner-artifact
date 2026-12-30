"""WACO implementations of ProgramSpace, InputFeeder, and ScheduleGenerator."""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional

import numpy as np

from ..spaces import Program, ProgramSpace, InputFeeder, ScheduleGenerator, Schedule
from .schedule_space import WacoSpmmScheduleSpace, WacoSddmmScheduleSpace, WacoSpmvScheduleSpace


class WacoProgramSpace(ProgramSpace):
    """Fixed program space for WACO: spmm, sddmm, or spmv. gen_program() always returns the same program."""

    VALID_PROGRAMS = ('spmm', 'sddmm', 'spmv')

    def __init__(self, program_name: str = 'spmm'):
        if program_name not in self.VALID_PROGRAMS:
            raise ValueError(
                f"Unknown WACO program '{program_name}'. "
                f"Valid options: {self.VALID_PROGRAMS}"
            )
        self._program = Program(id=program_name, artifact=program_name)

    def gen_program(self) -> Program:
        return self._program

    def list_programs(self) -> List[Program]:
        return [Program(id=p, artifact=p) for p in self.VALID_PROGRAMS]


class WacoInputFeeder(InputFeeder):
    """Reads CSR matrix paths from train/validation/test split files; gen_input() cycles round-robin."""

    _SPLIT_FILES = {
        'train':      'train.txt',
        'validation': 'validation.txt',
        'val':        'validation.txt',
        'test':       'test.txt',
    }

    def __init__(self, training_data_path: str, dataset_path: str, split: str = 'train'):
        if split not in self._SPLIT_FILES:
            raise ValueError(f"Unknown split '{split}'. Valid: {list(self._SPLIT_FILES)}")
        self._dataset_path = dataset_path
        self._inputs = self._load(training_data_path, split, dataset_path)
        self._idx = 0

    def gen_input(self, program: Program) -> str:
        if not self._inputs:
            raise RuntimeError("No inputs available in WacoInputFeeder.")
        path = self._inputs[self._idx % len(self._inputs)]
        self._idx += 1
        return path

    def list_inputs(self, program: Program) -> List[str]:
        return list(self._inputs)

    @staticmethod
    def _load(training_data_path: str, split: str, dataset_path: str) -> List[str]:
        fname = WacoInputFeeder._SPLIT_FILES[split]
        txt_path = os.path.join(training_data_path, fname)
        if not os.path.exists(txt_path):
            return []
        with open(txt_path) as f:
            names = [line.strip() for line in f if line.strip()]
        return [os.path.join(dataset_path, f"{n}.csr") for n in names]


class WacoScheduleGenerator(ScheduleGenerator):
    """Generates valid WACO schedules bounded by matrix dimensions. Dispatches to spmm/sddmm/spmv space."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self._waco_cfg = (cfg or {}).get('waco', cfg or {})
        self._space_classes = {
            'spmm':  WacoSpmmScheduleSpace,
            'sddmm': WacoSddmmScheduleSpace,
            'spmv':  WacoSpmvScheduleSpace,
        }
        self._spaces: Dict[str, Any] = {}

    def gen_schedule(self, program: Program, input_path: str, n: int = 1) -> List[Schedule]:
        """Sample up to n schedules valid for (program, input_path)."""
        space = self._get_space(program)
        rows, cols = self._read_dims(input_path)

        if hasattr(space, 'sample_for_matrix'):
            return space.sample_for_matrix(n, rows, cols)
        return space.sample(n)

    def is_valid(self, schedule: Schedule, program: Program, input_path: str) -> bool:
        """Whether the schedule is in the program's space (for this input's shape, in the generators' space)."""
        space = self._get_space(program)
        if getattr(space, 'generator', False):
            return space.is_valid(schedule, shape=self._read_dims(input_path))
        return space.is_valid(schedule) if hasattr(space, 'is_valid') else True

    def _get_space(self, program: Program):
        if program.id not in self._spaces:
            cls = self._space_classes.get(program.id)
            if cls is None:
                raise ValueError(
                    f"No schedule space for WACO program '{program.id}'. "
                    f"Available: {list(self._space_classes)}"
                )
            self._spaces[program.id] = cls(self._waco_cfg)
        return self._spaces[program.id]

    @staticmethod
    def _read_dims(input_path: str):
        """Read (rows, cols) from the first two int32 values of a .csr file."""
        try:
            header = np.fromfile(input_path, count=3, dtype='<i4')
            return int(header[0]), int(header[1])
        except Exception:
            return 1, 1  # safe fallback: no filtering
