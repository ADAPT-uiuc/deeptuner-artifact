"""SparseTIR schedule spaces: fixed pools whose canonical config string is the space entry and the lookup key."""
from __future__ import annotations

import os
import random
import numpy as np
from typing import Any, Dict, List, Optional

from ..spaces import Schedule, ScheduleSpace

COLS = ["loop_1", "loop_2", "loop_3", "loop_4", "bind_1", "bind_2", "unroll", "split"]

LOOP_TOKENS = ["0", "fi", "foi", "foo", "j"]           # index 0..4
SPLIT_VALUES = ["1", "8", "32"]                          # index 0..2
_TOK = {t: i for i, t in enumerate(LOOP_TOKENS)}
_SPL = {s: i for i, s in enumerate(SPLIT_VALUES)}
LOOP_VOCAB = len(LOOP_TOKENS) + 1                        # +1 <unk>
SPLIT_VOCAB = len(SPLIT_VALUES) + 1                      # +1 <unk>
VEC_DIM = 8                                              # 7 categorical + 1 split index


def _sparsetir_input(*parts: str) -> str:
    data = os.environ.get("DEEPTUNER_DATA")
    if not data:
        raise FileNotFoundError(
            "DEEPTUNER_DATA is not set: the SparseTIR search spaces live under "
            "${DEEPTUNER_DATA}/inputs/sparsetir. Set it, or give search_space_file in the config.")
    return os.path.join(data, "inputs", "sparsetir", *parts)


def _read_pool(path: str) -> List[str]:
    """Read a fixed search space, one schedule per line; a missing or empty file is an error."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"SparseTIR search space not found: {path}")
    with open(path) as f:
        pool = [ln.strip() for ln in f if ln.strip()]
    if not pool:
        raise ValueError(f"SparseTIR search space is empty: {path}")
    return pool


class _FixedPool:
    """The pool is read on first use, so encoding a schedule (the cost model) needs no file."""

    _space_file: Optional[str]
    _pool_cache: Optional[List[str]] = None
    _pool_set_cache: Optional[set] = None

    def _default_file(self) -> str:
        raise NotImplementedError

    @property
    def _pool(self) -> List[str]:
        if self._pool_cache is None:
            self._pool_cache = _read_pool(self._space_file or self._default_file())
        return self._pool_cache

    def all_schedules(self) -> List[str]:
        """Every configuration of the space, in the space file's order."""
        return list(self._pool)

    def space_file(self) -> str:
        return self._space_file or self._default_file()

    @property
    def _pool_set(self) -> set:
        if self._pool_set_cache is None:
            self._pool_set_cache = set(self._pool)
        return self._pool_set_cache


def _default_space_file() -> str:
    return _sparsetir_input("training_data", "search_spaces", "spmm_search_space.txt")


class SparseTIRSpmmScheduleSpace(_FixedPool, ScheduleSpace):
    """Fixed 324-config SpMM schedule space, backed by the pre-collected search-space file."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or {}
        self._space_file = (self.cfg.get("active_search_space_file")
                            or self.cfg.get("search_space_file"))

    def _default_file(self) -> str:
        return _default_space_file()

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "SparseTIRSpmmScheduleSpace":
        return cls(cfg)

    def manipulator(self) -> Any:
        return None  # fixed pool; no OpenTuner manipulator needed

    def sample(self, n: int, program: Optional[Any] = None, input_path: Optional[str] = None) -> List[Schedule]:
        picks = (random.choices(self._pool, k=n) if n > len(self._pool)
                 else random.sample(self._pool, n))
        return [self._make_schedule(self.parse_schedule_string(s)) for s in picks]

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        cur = self.encode_line(schedule.assignment)
        others = [s for s in self._pool if s != cur]
        random.shuffle(others)
        return [self._make_schedule(self.parse_schedule_string(s)) for s in others[:k]]

    def is_valid(self, schedule: Schedule) -> bool:
        return self.encode_line(schedule.assignment) in self._pool_set

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        a = assignment
        vec = [
            _TOK.get(str(a["loop_1"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["loop_2"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["loop_3"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["loop_4"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["bind_1"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["bind_2"]), len(LOOP_TOKENS)),
            _TOK.get(str(a["unroll"]), len(LOOP_TOKENS)),
            _SPL.get(str(a["split"]), len(SPLIT_VALUES)),
        ]
        return np.asarray(vec, dtype=np.float32)

    def parse_schedule_string(self, schedule_str: str) -> Dict[str, Any]:
        parts = [p.strip() for p in schedule_str.strip().split(",")]
        if len(parts) != len(COLS):
            raise ValueError(f"SparseTIR SpMM schedule must have {len(COLS)} fields, got {len(parts)}: {schedule_str!r}")
        return dict(zip(COLS, parts))

    def encode_line(self, assignment: Dict[str, Any]) -> str:
        return ",".join(str(assignment[c]) for c in COLS)

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        """Write the config-string to <output_dir>/<matrix>.txt for the lookup executor to read."""
        os.makedirs(output_dir, exist_ok=True)
        mname = os.path.splitext(os.path.basename(input_path))[0]
        path = os.path.join(output_dir, f"{mname}.txt")
        with open(path, "w") as f:
            f.write(self.encode_line(schedule.assignment) + "\n")
        return path

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        return self._make_schedule(config)

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        return dict(schedule.assignment)

    def _make_schedule(self, assignment: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(assignment), assignment=assignment)


SDDMM_COLS = ["unroll", "bind", "reorder", "i_split", "j_split", "k_split", "vec_size", "group_size"]
_BOOL = {"False": 0, "True": 1}
_INT = {"1": 0, "2": 1, "4": 2, "8": 3, "16": 4, "32": 5, "64": 6}
BOOL_VOCAB = len(_BOOL) + 1     # +1 <unk>
INT_VOCAB = len(_INT) + 1       # +1 <unk>
SDDMM_VEC_DIM = 8
_SDDMM_ISBOOL = [True, True, True, False, False, False, False, False]


def _sddmm_default_space_file() -> str:
    return _sparsetir_input("training_data_sddmm", "search_spaces", "sddmm_search_space.txt")


class SparseTIRSddmmScheduleSpace(_FixedPool, ScheduleSpace):
    """Fixed 96-config SDDMM schedule space, backed by the pre-collected search-space file."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        self.cfg = cfg or {}
        self._space_file = (self.cfg.get("active_search_space_file")
                            or self.cfg.get("search_space_file"))

    def _default_file(self) -> str:
        return _sddmm_default_space_file()

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "SparseTIRSddmmScheduleSpace":
        return cls(cfg)

    def manipulator(self) -> Any:
        return None

    def sample(self, n: int, program: Optional[Any] = None, input_path: Optional[str] = None) -> List[Schedule]:
        picks = (random.choices(self._pool, k=n) if n > len(self._pool)
                 else random.sample(self._pool, n))
        return [self._make_schedule(self.parse_schedule_string(s)) for s in picks]

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        cur = self.encode_line(schedule.assignment)
        others = [s for s in self._pool if s != cur]
        random.shuffle(others)
        return [self._make_schedule(self.parse_schedule_string(s)) for s in others[:k]]

    def is_valid(self, schedule: Schedule) -> bool:
        return self.encode_line(schedule.assignment) in self._pool_set

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        vec = []
        for c, is_bool in zip(SDDMM_COLS, _SDDMM_ISBOOL):
            v = str(assignment[c])
            if is_bool:
                vec.append(_BOOL.get(v, len(_BOOL)))
            else:
                vec.append(_INT.get(v, len(_INT)))
        return np.asarray(vec, dtype=np.float32)

    def parse_schedule_string(self, schedule_str: str) -> Dict[str, Any]:
        parts = [p.strip() for p in schedule_str.strip().split(",")]
        if len(parts) != len(SDDMM_COLS):
            raise ValueError(f"SDDMM schedule must have {len(SDDMM_COLS)} fields, got {len(parts)}: {schedule_str!r}")
        return dict(zip(SDDMM_COLS, parts))

    def encode_line(self, assignment: Dict[str, Any]) -> str:
        return ",".join(str(assignment[c]) for c in SDDMM_COLS)

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        os.makedirs(output_dir, exist_ok=True)
        mname = os.path.splitext(os.path.basename(input_path))[0]
        path = os.path.join(output_dir, f"{mname}.txt")
        with open(path, "w") as f:
            f.write(self.encode_line(schedule.assignment) + "\n")
        return path

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        return self._make_schedule(config)

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        return dict(schedule.assignment)

    def _make_schedule(self, assignment: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(assignment), assignment=assignment)
