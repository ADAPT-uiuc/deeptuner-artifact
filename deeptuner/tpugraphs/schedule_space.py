from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

import numpy as np

from ..spaces import Schedule, ScheduleSpace

try:
    from ..search._opentuner_path import ensure_opentuner_path
    ensure_opentuner_path()
    from opentuner.search.manipulator import ConfigurationManipulator, EnumParameter
    OPENTUNER_AVAILABLE = True
except (ImportError, AttributeError):
    OPENTUNER_AVAILABLE = False
    ConfigurationManipulator = None
    EnumParameter = None


class TPUGraphsScheduleSpace(ScheduleSpace):
    PARAMS: Dict[str, List[Any]] = {
        "tile_size":   [1, 2, 4, 8, 16, 32],
        "vectorize":   [True, False],
        "unroll":      [1, 2, 4],
        "parallelism": [1, 2, 4, 8],
    }

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or {}

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> TPUGraphsScheduleSpace:
        return cls(cfg)

    def manipulator(self):
        if not OPENTUNER_AVAILABLE:
            raise ImportError("OpenTuner is not available")
        m = ConfigurationManipulator()
        for name, values in self.PARAMS.items():
            m.add_parameter(EnumParameter(name, values))
        return m

    def sample(self, n: int, program=None, input_path: Optional[str] = None) -> List[Schedule]:
        schedules = []
        for _ in range(n):
            assignment = {k: random.choice(v) for k, v in self.PARAMS.items()}
            schedules.append(Schedule(id=self.encode_line(assignment), assignment=assignment))
        return schedules

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        # Random samples; no neighborhood is defined.
        return self.sample(k)

    def is_valid(self, schedule: Schedule) -> bool:
        return True

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        vec = []
        for k, values in self.PARAMS.items():
            v = assignment.get(k, values[0])
            vec.append(values.index(v) if v in values else 0)
        return np.array(vec, dtype=np.float32)

    def encode_line(self, assignment: Dict[str, Any]) -> str:
        # The schedule's ID in the database.
        return ",".join(f"{k}={assignment[k]}" for k in sorted(self.PARAMS))

    def parse_schedule_string(self, schedule_str: str) -> Dict[str, Any]:
        lookup = {k: {str(v): v for v in vals} for k, vals in self.PARAMS.items()}
        assignment = {}
        for part in schedule_str.strip().split(","):
            k, _, v = part.partition("=")
            assignment[k] = lookup[k][v] if k in lookup else v
        return assignment

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(config), assignment=config)

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        # No schedule file is written.
        self._current_assignment = schedule.assignment
        return ''
