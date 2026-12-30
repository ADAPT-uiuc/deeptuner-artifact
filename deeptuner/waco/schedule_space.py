from __future__ import annotations

import itertools
import math
import random
import numpy as np
from typing import Any, Dict, List, Optional

from ..spaces import Schedule, ScheduleSpace

try:
    from ..search._opentuner_path import ensure_opentuner_path
    ensure_opentuner_path()

    from opentuner.search.manipulator import (
        ConfigurationManipulator, IntegerParameter, PermutationParameter, 
        EnumParameter, PowerOfTwoParameter
    )
    OPENTUNER_AVAILABLE = True
    _opentuner_error = None
except (ImportError, AttributeError) as e:
    OPENTUNER_AVAILABLE = False
    _opentuner_error = str(e)
    ConfigurationManipulator = None
    IntegerParameter = None
    PermutationParameter = None
    EnumParameter = None
    PowerOfTwoParameter = None

from . import generator_space as _gen

SPLIT_TABLE = [1 << p for p in range(26)]
CHUNK_TABLE = [1 << p for p in range(9)]
SPACE_MODES = ("predefined", "random", "generator")


def table_index(table: List[int], value: Any, what: str) -> int:
    """`value`'s index in an embedding table; a value outside it is refused, never rounded."""
    try:
        return table.index(value)
    except ValueError:
        raise ValueError(f"{what} {value!r} is outside the model's table ({table[0]}..{table[-1]}, powers of two)")


def _refuse_matrix_free_sample(space: Any) -> None:
    if getattr(space, "generator", False):
        raise ValueError("the generators' space draws per matrix (its splits depend on the matrix's shape): "
                         "use sample_for_matrix, or generator_space.pool_lines for a pool over matrices")


def space_mode(waco_cfg: Dict[str, Any]) -> str:
    """The space mode: active_search_space_mode of the active_learning section (or of training), default random."""
    training = (waco_cfg or {}).get("training") or {}
    al = (waco_cfg or {}).get("active_learning") or training
    return al.get("active_search_space_mode", training.get("active_search_space_mode", "random"))


class WacoSpmmScheduleSpace(ScheduleSpace):
    """WACO SpMM schedule space: lines "isplit ksplit jsplit r0..r5 i1f i0f k1f k0f paridx parnum parchunk" each."""

    @staticmethod
    def parse_schedule_string(schedule_str: str) -> Dict[str, Any]:
        """Parse "isplit ksplit jsplit r0..r5 i1f i0f k1f k0f paridx parnum parchunk" into a dict."""
        parts = schedule_str.strip().split()
        if len(parts) < 16:
            raise ValueError(f"Invalid schedule string format: expected at least 16 parts, got {len(parts)}")

        isplit = int(parts[0])
        ksplit = int(parts[1])
        jsplit = int(parts[2])
        rankorder = parts[3:9]
        fusion_flags = [int(parts[9]), int(parts[10]), int(parts[11]), int(parts[12])]
        pidx = parts[13]
        pnum = int(parts[14])
        pchunk = int(parts[15])

        return {
            "isplit": isplit,
            "ksplit": ksplit,
            "jsplit": jsplit,
            "r": rankorder,
            "f": fusion_flags,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        """Encode a schedule assignment to a 46-dim float32 vector: 3 splits + 36 rankorder + 4 flags + 3 parallel."""
        split_ = SPLIT_TABLE
        index_ = ['i1', 'i0', 'k1', 'k0', 'j1', 'j0']
        format_ = [0, 1]  # (C, U)
        parnum_ = self.pnum_choices
        parchunk_ = self.pchunk_choices
        parallel_indices_ = self.parallel_indices

        isplit_val = assignment["isplit"]
        ksplit_val = assignment["ksplit"]
        jsplit_val = assignment["jsplit"]

        i0s = table_index(split_, isplit_val, "isplit")
        k0s = table_index(split_, ksplit_val, "ksplit")
        j0s = table_index(split_[:9], jsplit_val, "jsplit")

        rankorder = assignment["r"]
        if not isinstance(rankorder, list) or len(rankorder) != 6:
            raise ValueError(f"Invalid rankorder: expected list of 6 elements, got {rankorder}")

        perm = np.zeros((len(index_), len(index_)))
        try:
            perm[index_.index(rankorder[0]), 0] = 1
            perm[index_.index(rankorder[1]), 1] = 1
            perm[index_.index(rankorder[2]), 2] = 1
            perm[index_.index(rankorder[3]), 3] = 1
            perm[index_.index(rankorder[4]), 4] = 1
            perm[index_.index(rankorder[5]), 5] = 1
        except ValueError as e:
            raise ValueError(f"Invalid rankorder value in {rankorder}: {e}. Expected values: {index_}")
        perm = perm.flatten()

        fusion_flags = assignment["f"]
        if not isinstance(fusion_flags, list) or len(fusion_flags) != 4:
            raise ValueError(f"Invalid fusion flags: expected list of 4 elements, got {fusion_flags}")

        try:
            i1f = format_.index(fusion_flags[0])
            i0f = format_.index(fusion_flags[1])
            k1f = format_.index(fusion_flags[2])
            k0f = format_.index(fusion_flags[3])
        except ValueError as e:
            raise ValueError(f"Invalid fusion flag value in {fusion_flags}: {e}. Expected values: {format_}")

        pidx_val = assignment["pidx"]
        if pidx_val in index_:
            p1 = index_.index(pidx_val)
        else:
            # 'i', 'k', 'j' map to 'i1', 'k1', 'j1'.
            if pidx_val == 'i':
                p1 = index_.index('i1')
            elif pidx_val == 'k':
                p1 = index_.index('k1')
            elif pidx_val == 'j':
                p1 = index_.index('j1')
            else:
                p1 = 0

        try:
            p2 = parnum_.index(assignment["pnum"])
        except ValueError:
            p2 = min(range(len(parnum_)), key=lambda i: abs(parnum_[i] - assignment["pnum"]))

        p3 = table_index(CHUNK_TABLE, assignment["pchunk"], "parchunk")

        concat = np.array([i0s, k0s, j0s,
                          perm,
                          i1f, i0f, k1f, k0f,
                          p1, p2, p3], dtype=object)
        concat = np.hstack(concat)

        return concat.astype(np.float32)

    @staticmethod
    def encode_assignment(assignment: Dict[str, Any]) -> np.ndarray:
        """encode_to_vector with the default choices, for callers without a space instance."""
        tmp = object.__new__(WacoSpmmScheduleSpace)
        tmp.pnum_choices     = [1, 2, 4, 8, 16, 32, 48, 64]
        tmp.pchunk_choices   = [1, 2, 4, 8, 16, 32, 64, 128, 256]
        tmp.parallel_indices = ["i", "i0", "i1", "k", "k0", "k1", "j", "j0", "j1"]
        return tmp.encode_to_vector(assignment)

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.parallel_indices = cfg.get("parallel_indices", ["i", "i0", "i1", "k", "k0", "k1", "j", "j0", "j1"])  # type: ignore
        self.pnum_choices = cfg.get("pnum_choices", [1, 2, 4, 8, 16, 32, 48, 64])
        self.pchunk_choices = cfg.get("pchunk_choices", [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self._manipulator: Optional[Any] = None
        self.generator = space_mode(cfg) == "generator"

    def _filter_rankorder(self, rankorder: List[str], jsplit: int) -> bool:
        """Return True if rankorder satisfies i1<i0, k1<k0, j1<j0, j1>i1, and lastj constraints."""
        try:
            i1_idx = rankorder.index('i1')
            k1_idx = rankorder.index('k1')
            j1_idx = rankorder.index('j1')
            i0_idx = rankorder.index('i0')
            k0_idx = rankorder.index('k0')
            j0_idx = rankorder.index('j0')
        except ValueError:
            return False

        if not (i1_idx < i0_idx and k1_idx < k0_idx and j1_idx < j0_idx):
            return False

        if not (j1_idx > i1_idx):
            return False

        if jsplit < 8:
            if not (j1_idx == 4 and j0_idx == 5):
                return False
        else:
            if j0_idx != 5:
                return False

        return True

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "WacoSpmmScheduleSpace":
        return cls(cfg)

    def manipulator(self) -> Any:
        """Return an OpenTuner ConfigurationManipulator for WACO SpMM parameters."""
        if not OPENTUNER_AVAILABLE:
            error_msg = globals().get('_opentuner_error', 'Unknown error')
            raise ImportError(
                f"OpenTuner is not available. Please ensure opentuner is installed with "
                f"all dependencies (e.g., 'pip install future past'). Error: {error_msg}"
            )

        if self._manipulator is not None:
            return self._manipulator

        manip = ConfigurationManipulator()

        manip.add_parameter(PowerOfTwoParameter('isplit', 1, 32))
        manip.add_parameter(PowerOfTwoParameter('ksplit', 1, 32))
        manip.add_parameter(PowerOfTwoParameter('jsplit', 1, 256))

        rankorder_items = ["i0", "i1", "k0", "k1", "j0", "j1"]
        manip.add_parameter(PermutationParameter('rankorder', rankorder_items))

        manip.add_parameter(IntegerParameter('i1f', 0, 1))
        manip.add_parameter(IntegerParameter('i0f', 0, 1))
        manip.add_parameter(IntegerParameter('k1f', 0, 1))
        manip.add_parameter(IntegerParameter('k0f', 0, 1))

        manip.add_parameter(EnumParameter('paridx', self.parallel_indices))

        manip.add_parameter(EnumParameter('parnum', self.pnum_choices))

        manip.add_parameter(EnumParameter('parchunk', self.pchunk_choices))

        self._manipulator = manip
        return manip

    def _random_schedule(self) -> Schedule:
        isplit = random.choice([1, 2, 4, 8, 16, 32])
        ksplit = random.choice([1, 2, 4, 8, 16, 32])
        jsplit = random.choice([1, 2, 4, 8, 16, 32, 64, 128, 256])
        r = self._generate_valid_rankorder(jsplit)
        f = [random.randint(0, 1) for _ in range(4)]
        valid_pidx = []
        for idx in ["i0", "i1", "k0", "k1", "j0", "j1"]:
            if idx in r:
                valid_pidx.append(idx)
        if any(x in r for x in ["i0", "i1"]):
            valid_pidx.append("i")
        if any(x in r for x in ["k0", "k1"]):
            valid_pidx.append("k")
        if any(x in r for x in ["j0", "j1"]):
            valid_pidx.append("j")

        if not valid_pidx:
            valid_pidx = [r[0]]

        pidx = random.choice(valid_pidx)
        pnum = random.choice(self.pnum_choices)
        pchunk = random.choice(self.pchunk_choices)
        assignment = {
            "isplit": isplit,
            "ksplit": ksplit,
            "jsplit": jsplit,
            "r": r,
            "f": f,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }
        sid = self.encode_line(assignment)
        return Schedule(id=sid, assignment=assignment)

    def _random_schedule_for_matrix(self, num_rows: int, num_cols: int) -> Schedule:
        """A random schedule for a matrix: isplit and ksplit powers of two below the row and column counts."""
        if num_rows <= 0 or num_cols <= 0:
            return self._random_schedule()

        def _strict_power_choices(limit: int, max_pow: int = 16) -> List[int]:
            """Powers of two below `limit` ([1 << p for p in range(int(log2(limit)))]), capped at 2^max_pow."""
            if limit <= 1:
                return [1]
            max_p = max(0, int(math.log2(limit)))
            max_p = min(max_p - 1, max_pow) if max_p > 0 else 0
            return [1 << p for p in range(max_p + 1)]

        isplit_choices = _strict_power_choices(num_rows)
        ksplit_choices = _strict_power_choices(num_cols)
        if not isplit_choices:
            isplit_choices = [1]
        if not ksplit_choices:
            ksplit_choices = [1]

        isplit = random.choice(isplit_choices)
        ksplit = random.choice(ksplit_choices)

        jsplit_choices = [1 << p for p in range(int(math.log2(256)))]  # 1..128
        jsplit = random.choice(jsplit_choices)

        base = ['i1', 'i0', 'k1', 'k0', 'j1', 'j0']
        perms = list(itertools.permutations(base))
        valid_perms = [list(p) for p in perms if self._filter_rankorder(list(p), jsplit)]
        if not valid_perms:
            r = self._generate_valid_rankorder(jsplit)
        else:
            r = random.choice(valid_perms)

        i1f = random.choice([0, 1])
        i0f = random.choice([0, 1])
        k1f = random.choice([0, 1])
        k0f = random.choice([0, 1])
        f = [i1f, i0f, k1f, k0f]

        pidx = 'i1'
        pnum = 48
        pchunk_choices = [1 << p for p in range(9)]  # 1..256
        pchunk = random.choice(pchunk_choices)

        assignment = {
            "isplit": isplit,
            "ksplit": ksplit,
            "jsplit": jsplit,
            "r": r,
            "f": f,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }
        sid = self.encode_line(assignment)
        return Schedule(id=sid, assignment=assignment)

    def sample(self, n: int, program=None, input_path: Optional[str] = None) -> List[Schedule]:
        """Sample n schedules from the space using OpenTuner manipulator if available."""
        _refuse_matrix_free_sample(self)
        if OPENTUNER_AVAILABLE:
                manip = self.manipulator()
                schedules = []
                for _ in range(n):
                    config = manip.random()
                    schedule = self.config_to_schedule(config)
                    schedules.append(schedule)
                return schedules
        else:
            return [self._random_schedule() for _ in range(n)]

    def sample_for_matrix(self, n: int, num_rows: int, num_cols: int) -> List[Schedule]:
        """n schedules for a matrix: generator_space.draw in the generators' space, else _random_schedule_for_matrix."""
        if self.generator:
            return [Schedule(id=self.encode_line(a), assignment=a)
                    for a in (_gen.draw("spmm", num_rows, num_cols, random) for _ in range(n))]
        return [self._random_schedule_for_matrix(num_rows, num_cols) for _ in range(n)]

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        """Generate k neighboring schedules."""
        a = schedule.assignment
        cands = []

        for isplit in [a["isplit"] // 2, a["isplit"] * 2]:
            if 1 <= isplit <= 32:
                b = dict(a)
                b["isplit"] = isplit
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for ksplit in [a["ksplit"] // 2, a["ksplit"] * 2]:
            if 1 <= ksplit <= 32:
                b = dict(a)
                b["ksplit"] = ksplit
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for jsplit in [a["jsplit"] // 2, a["jsplit"] * 2]:
            if 1 <= jsplit <= 256:
                b = dict(a)
                b["jsplit"] = jsplit
                if not self._filter_rankorder(b["r"], b["jsplit"]):
                    b["r"] = self._generate_valid_rankorder(b["jsplit"])
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        f = a["f"]
        for i in range(4):
            new_f = f.copy()
            new_f[i] = 1 - new_f[i]
            b = dict(a)
            b["f"] = new_f
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for pnum in self.pnum_choices:
            if pnum == a["pnum"]:
                continue
            b = dict(a)
            b["pnum"] = pnum
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for pchunk in self.pchunk_choices:
            if pchunk == a["pchunk"]:
                continue
            b = dict(a)
            b["pchunk"] = pchunk
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        random.shuffle(cands)
        return cands[:k]

    def is_valid(self, schedule: Schedule, shape: Optional[tuple] = None) -> bool:
        """Whether a schedule meets WACO's constraints (the generators' space: generator_space.check for `shape`)."""
        a = schedule.assignment
        if self.generator:
            return _gen.check("spmm", a, shape) is None
        r = a.get("r", [])
        jsplit = a.get("jsplit", 1)

        if not (isinstance(a.get("isplit"), int)
            and isinstance(a.get("ksplit"), int)
            and isinstance(a.get("jsplit"), int)
            and len(r) == 6
            and len(set(r)) == 6
            and all(x in {"i0","i1","k0","k1","j0","j1"} for x in r)
            and isinstance(a.get("pnum"), int)
            and isinstance(a.get("pchunk"), int)
                and a.get("pidx") in {"i","i0","i1","k","k0","k1","j","j0","j1"}):
            return False

        if not self._filter_rankorder(r, jsplit):
            return False

        return True

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        """A Schedule from an OpenTuner configuration; a rankorder that fails the filter is replaced by a valid one."""
        jsplit = config.get('jsplit', 1)

        rankorder = config.get('rankorder', ["i0", "i1", "k0", "k1", "j0", "j1"])

        if not self._filter_rankorder(rankorder, jsplit):
            rankorder = self._generate_valid_rankorder(jsplit)

        i1f = config.get('i1f', 0)
        i0f = config.get('i0f', 0)
        k1f = config.get('k1f', 0)
        k0f = config.get('k0f', 0)

        fusion_flags = [i1f, i0f, k1f, k0f]

        assignment = {
            "isplit": config.get('isplit', 1),
            "ksplit": config.get('ksplit', 1),
            "jsplit": jsplit,
            "r": rankorder,
            "f": fusion_flags,
            "pidx": config.get('paridx', 'i1'),
            "pnum": config.get('parnum', 48),
            "pchunk": config.get('parchunk', 1),
        }

        import math
        for key in ['isplit', 'ksplit', 'jsplit']:
            val = assignment[key]
            if val > 0 and (val & (val - 1)) != 0:
                assignment[key] = 2 ** int(round(math.log2(val)))
            elif val <= 0:
                assignment[key] = 1

        if assignment['pnum'] not in self.pnum_choices:
            assignment['pnum'] = min(self.pnum_choices, key=lambda x: abs(x - assignment['pnum']))
        if assignment['pchunk'] not in self.pchunk_choices:
            assignment['pchunk'] = min(self.pchunk_choices, key=lambda x: abs(x - assignment['pchunk']))

        return self._make_schedule(assignment)

    def _generate_valid_rankorder(self, jsplit: int) -> List[str]:
        """Return a random valid rankorder permutation for the given jsplit."""
        all_perms = list(itertools.permutations(["i0", "i1", "k0", "k1", "j0", "j1"]))
        valid_perms = [list(p) for p in all_perms if self._filter_rankorder(list(p), jsplit)]

        if valid_perms:
            return random.choice(valid_perms)
        else:
            if jsplit >= 8:
                return ["i1", "k1", "j1", "i0", "k0", "j0"]
            else:
                return ["i1", "k1", "i0", "k0", "j1", "j0"]

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        """Convert a Schedule object to an OpenTuner configuration dict."""
        assignment = schedule.assignment
        fusion_flags = assignment.get('f', [0, 0, 0, 0])

        config = {
            'isplit': assignment.get('isplit', 1),
            'ksplit': assignment.get('ksplit', 1),
            'jsplit': assignment.get('jsplit', 1),
            'rankorder': assignment.get('r', ["i0", "i1", "k0", "k1", "j0", "j1"]),
            'i1f': fusion_flags[0] if len(fusion_flags) > 0 else 0,
            'i0f': fusion_flags[1] if len(fusion_flags) > 1 else 0,
            'k1f': fusion_flags[2] if len(fusion_flags) > 2 else 0,
            'k0f': fusion_flags[3] if len(fusion_flags) > 3 else 0,
            'paridx': assignment.get('pidx', 'i1'),
            'parnum': assignment.get('pnum', 48),
            'parchunk': assignment.get('pchunk', 1),
        }
        return config

    def _make_schedule(self, assignment: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(assignment), assignment=assignment)

    @staticmethod
    def encode_line(assignment: Dict[str, Any]) -> str:
        isplit = assignment["isplit"]
        ksplit = assignment["ksplit"]
        jsplit = assignment["jsplit"]
        r = assignment["r"]
        f = assignment["f"]
        pidx = assignment["pidx"]
        pnum = assignment["pnum"]
        pchunk = assignment["pchunk"]
        return (
            f"{isplit} {ksplit} {jsplit} "
            f"{r[0]} {r[1]} {r[2]} {r[3]} {r[4]} {r[5]} "
            f"{f[0]} {f[1]} {f[2]} {f[3]} "
            f"{pidx} {pnum} {pchunk}"
        )

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        """Write the schedule to a WACO config file; return the file path."""
        import os
        from .materialize import ensure_dir, write_waco_config_line

        ensure_dir(output_dir)

        matrix_basename = os.path.basename(input_path)

        config_path = write_waco_config_line(
            self,
            schedule,
            output_dir,
            matrix_basename
        )

        return config_path


class WacoSddmmScheduleSpace(ScheduleSpace):
    """WACO SDDMM schedule space: lines "isplit jsplit ksplit r0..r5 i1f i0f j1f j0f paridx parnum parchunk" each."""

    PARIDX_OPTIONS = ['i1', 'i0', 'k1', 'k0', 'j1', 'j0']

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.pchunk_choices = [1, 2, 4, 8, 16, 32]
        self._manipulator: Optional[Any] = None
        self.generator = space_mode(cfg) == "generator"

    def _filter_rankorder(self, rankorder: List[str], ksplit: int) -> bool:
        """Return True if rankorder satisfies i1<i0, k1<k0, j1<j0, and lastk constraints."""
        try:
            i1_idx = rankorder.index('i1')
            k1_idx = rankorder.index('k1')
            j1_idx = rankorder.index('j1')
            i0_idx = rankorder.index('i0')
            k0_idx = rankorder.index('k0')
            j0_idx = rankorder.index('j0')
        except ValueError:
            return False

        if not (i1_idx < i0_idx and k1_idx < k0_idx and j1_idx < j0_idx):
            return False

        if ksplit < 8:
            if not (k1_idx == 4 and k0_idx == 5):
                return False
        else:
            if k0_idx != 5:
                return False

        return True

    def _first(self, rankorder: List[str]) -> str:
        """Return first 'i1' or 'j1' in rankorder (for paridx selection)."""
        for idx in rankorder:
            if idx == 'i1' or idx == 'j1':
                return idx
        return rankorder[0] if rankorder else 'i1'

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "WacoSddmmScheduleSpace":
        return cls(cfg)

    def manipulator(self) -> Any:
        """Return an OpenTuner ConfigurationManipulator for WACO SDDMM parameters."""
        if not OPENTUNER_AVAILABLE:
            error_msg = globals().get('_opentuner_error', 'Unknown error')
            raise ImportError(
                f"OpenTuner is not available. Please ensure opentuner is installed with "
                f"all dependencies (e.g., 'pip install future past'). Error: {error_msg}"
            )

        if self._manipulator is not None:
            return self._manipulator

        manip = ConfigurationManipulator()

        manip.add_parameter(PowerOfTwoParameter('isplit', 1, 32))
        manip.add_parameter(PowerOfTwoParameter('jsplit', 1, 32))
        manip.add_parameter(PowerOfTwoParameter('ksplit', 1, 128))  # max 128 (Embedding(8,32))

        manip.add_parameter(PermutationParameter('rankorder', ["i0", "i1", "k0", "k1", "j0", "j1"]))

        manip.add_parameter(IntegerParameter('i1f', 0, 1))
        manip.add_parameter(IntegerParameter('i0f', 0, 1))
        manip.add_parameter(IntegerParameter('j1f', 0, 1))
        manip.add_parameter(IntegerParameter('j0f', 0, 1))

        manip.add_parameter(EnumParameter('parchunk', self.pchunk_choices))

        self._manipulator = manip
        return manip

    def _random_schedule(self) -> Schedule:
        isplit = random.choice([1, 2, 4, 8, 16, 32])
        jsplit = random.choice([1, 2, 4, 8, 16, 32])
        ksplit = random.choice([1, 2, 4, 8, 16, 32, 64, 128])  # max 128 (8 choices)

        r = self._generate_valid_rankorder(ksplit)

        # The four fusion flags cannot all be 1.
        while True:
            i1f, i0f, j1f, j0f = (random.randint(0, 1) for _ in range(4))
            if not (i1f == 1 and i0f == 1 and j1f == 1 and j0f == 1):
                break

        assignment = {
            "isplit": isplit,
            "jsplit": jsplit,
            "ksplit": ksplit,
            "r": r,
            "f": [i1f, i0f, j1f, j0f],
            "pidx": self._first(r),  # always first 'i1' or 'j1' in rankorder
            "pnum": 48,              # fixed per generator
            "pchunk": random.choice(self.pchunk_choices),
        }
        return Schedule(id=self.encode_line(assignment), assignment=assignment)

    def sample_for_matrix(self, n: int, num_rows: int, num_cols: int) -> List[Schedule]:
        """n draws for the matrix: generator_space.draw on the global stream in the generators' space, else `sample`."""
        if self.generator:
            return [Schedule(id=self.encode_line(a), assignment=a)
                    for a in (_gen.draw("sddmm", num_rows, num_cols, random) for _ in range(n))]
        return self.sample(n)

    def sample(self, n: int, program=None, input_path: Optional[str] = None) -> List[Schedule]:
        """Sample n schedules from the space using OpenTuner manipulator if available."""
        _refuse_matrix_free_sample(self)
        if OPENTUNER_AVAILABLE:
            manip = self.manipulator()
            schedules = []
            for _ in range(n):
                config = manip.random()
                schedule = self.config_to_schedule(config)
                schedules.append(schedule)
            return schedules
        else:
            return [self._random_schedule() for _ in range(n)]

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        """Generate k neighboring schedules."""
        a = schedule.assignment
        cands = []

        for isplit in [a["isplit"] // 2, a["isplit"] * 2]:
            if 1 <= isplit <= 32:
                b = dict(a)
                b["isplit"] = isplit
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for jsplit in [a["jsplit"] // 2, a["jsplit"] * 2]:
            if 1 <= jsplit <= 32:
                b = dict(a)
                b["jsplit"] = jsplit
                if not self._filter_rankorder(b["r"], b["ksplit"]):
                    b["r"] = self._generate_valid_rankorder(b["ksplit"])
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for ksplit in [a["ksplit"] // 2, a["ksplit"] * 2]:
            if 1 <= ksplit <= 128:  # max 128 (Embedding(8,32))
                b = dict(a)
                b["ksplit"] = ksplit
                if not self._filter_rankorder(b["r"], ksplit):
                    b["r"] = self._generate_valid_rankorder(ksplit)
                b["pidx"] = self._first(b["r"])
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        f = a["f"]
        for i in range(4):
            new_f = f.copy()
            new_f[i] = 1 - new_f[i]
            if not (new_f[0] == 1 and new_f[1] == 1 and new_f[2] == 1 and new_f[3] == 1):
                b = dict(a)
                b["f"] = new_f
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        # pnum is fixed to 48, so only parchunk varies.
        for pchunk in self.pchunk_choices:
            if pchunk == a["pchunk"]:
                continue
            b = dict(a)
            b["pchunk"] = pchunk
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        random.shuffle(cands)
        return cands[:k]

    def is_valid(self, schedule: Schedule, shape: Optional[tuple] = None) -> bool:
        """SDDMM's constraints (rankorder filter, flags not all 1); in the generators' space, generator_space.check."""
        a = schedule.assignment
        if self.generator:
            return _gen.check("sddmm", a, shape) is None
        r = a.get("r", [])
        ksplit = a.get("ksplit", 1)
        f = a.get("f", [0, 0, 0, 0])

        if not (isinstance(a.get("isplit"), int)
                and isinstance(a.get("jsplit"), int)
                and isinstance(a.get("ksplit"), int)
                and a.get("ksplit", 256) <= 128          # max 128 (Embedding(8,32))
                and len(r) == 6
                and len(set(r)) == 6
                and all(x in {"i0","i1","k0","k1","j0","j1"} for x in r)
                and len(f) == 4
                and isinstance(a.get("pnum"), int)
                and isinstance(a.get("pchunk"), int)
                and a.get("pchunk") in self.pchunk_choices
                and a.get("pidx") in {"i1", "j1"}):     # constrained to first i1/j1
            return False

        if not self._filter_rankorder(r, ksplit):
            return False

        if f[0] == 1 and f[1] == 1 and f[2] == 1 and f[3] == 1:
            return False

        return True

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        """A Schedule from an OpenTuner configuration; a rankorder that fails the filter is replaced by a valid one."""
        ksplit = config.get('ksplit', 1)

        rankorder = config.get('rankorder', ["i0", "i1", "k0", "k1", "j0", "j1"])
        if not self._filter_rankorder(rankorder, ksplit):
            rankorder = self._generate_valid_rankorder(ksplit)

        i1f = config.get('i1f', 0)
        i0f = config.get('i0f', 0)
        j1f = config.get('j1f', 0)
        j0f = config.get('j0f', 0)
        if i1f == 1 and i0f == 1 and j1f == 1 and j0f == 1:
            j0f = 0

        pchunk = config.get('parchunk', 1)
        if pchunk not in self.pchunk_choices:
            pchunk = min(self.pchunk_choices, key=lambda x: abs(x - pchunk))

        assignment = {
            "isplit": config.get('isplit', 1),
            "jsplit": config.get('jsplit', 1),
            "ksplit": ksplit,
            "r": rankorder,
            "f": [i1f, i0f, j1f, j0f],
            "pidx": self._first(rankorder),  # always derived from rankorder
            "pnum": 48,                       # fixed
            "pchunk": pchunk,
        }

        return self._make_schedule(assignment)

    def _generate_valid_rankorder(self, ksplit: int) -> List[str]:
        """Return a random valid rankorder permutation for the given ksplit."""
        all_perms = list(itertools.permutations(["i0", "i1", "k0", "k1", "j0", "j1"]))
        valid_perms = [list(p) for p in all_perms if self._filter_rankorder(list(p), ksplit)]

        if valid_perms:
            return random.choice(valid_perms)
        else:
            if ksplit >= 8:
                return ["i1", "k1", "j1", "i0", "k0", "j0"]
            else:
                return ["i1", "j1", "i0", "j0", "k1", "k0"]

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        """Convert a Schedule object to an OpenTuner configuration dict."""
        assignment = schedule.assignment
        fusion_flags = assignment.get('f', [0, 0, 0, 0])

        config = {
            'isplit': assignment.get('isplit', 1),
            'jsplit': assignment.get('jsplit', 1),
            'ksplit': assignment.get('ksplit', 1),
            'rankorder': assignment.get('r', ["i0", "i1", "k0", "k1", "j0", "j1"]),
            'i1f': fusion_flags[0] if len(fusion_flags) > 0 else 0,
            'i0f': fusion_flags[1] if len(fusion_flags) > 1 else 0,
            'j1f': fusion_flags[2] if len(fusion_flags) > 2 else 0,
            'j0f': fusion_flags[3] if len(fusion_flags) > 3 else 0,
            'parchunk': assignment.get('pchunk', 1),
        }
        return config

    def _make_schedule(self, assignment: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(assignment), assignment=assignment)

    @staticmethod
    def encode_line(assignment: Dict[str, Any]) -> str:
        """The line "isplit jsplit ksplit rankorder i1f i0f j1f j0f paridx parnum parchunk" for an assignment."""
        isplit = assignment["isplit"]
        jsplit = assignment["jsplit"]
        ksplit = assignment["ksplit"]
        r = assignment["r"]
        f = assignment["f"]
        pidx = assignment["pidx"]
        pnum = assignment["pnum"]
        pchunk = assignment["pchunk"]
        return (
            f"{isplit} {jsplit} {ksplit} "
            f"{r[0]} {r[1]} {r[2]} {r[3]} {r[4]} {r[5]} "
            f"{f[0]} {f[1]} {f[2]} {f[3]} "
            f"{pidx} {pnum} {pchunk}"
        )

    @staticmethod
    def parse_schedule_string(schedule_str: str) -> Dict[str, Any]:
        """Parse "isplit jsplit ksplit r0..r5 i1f i0f j1f j0f paridx parnum parchunk" into a dict."""
        parts = schedule_str.strip().split()
        if len(parts) < 16:
            raise ValueError(f"Invalid SDDMM schedule string: expected at least 16 parts, got {len(parts)}")
        isplit = int(parts[0])
        jsplit = int(parts[1])
        ksplit = int(parts[2])
        rankorder = parts[3:9]
        fusion_flags = [int(parts[9]), int(parts[10]), int(parts[11]), int(parts[12])]
        pidx = parts[13]
        pnum = int(parts[14])
        pchunk = int(parts[15])
        return {
            "isplit": isplit,
            "jsplit": jsplit,
            "ksplit": ksplit,
            "r": rankorder,
            "f": fusion_flags,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        """The 46 values WacoSddmmScheduleEncoderNN reads."""
        split_ = SPLIT_TABLE
        index_ = ['i1', 'i0', 'k1', 'k0', 'j1', 'j0']
        format_ = [0, 1]

        i0s = table_index(split_, assignment["isplit"], "isplit")
        j0s = table_index(split_, assignment["jsplit"], "jsplit")
        k0s = table_index(split_[:8], assignment["ksplit"], "ksplit")

        rankorder = assignment["r"]
        perm = np.zeros((len(index_), len(index_)))
        for col, item in enumerate(rankorder):
            perm[index_.index(item), col] = 1
        perm = perm.flatten()

        fusion_flags = assignment["f"]
        f_enc = [format_.index(v) if v in format_ else 0 for v in fusion_flags]

        pidx_val = assignment["pidx"]
        try:
            p1 = self.PARIDX_OPTIONS.index(pidx_val)
        except ValueError:
            p1 = 0  # fallback to 'i1'

        p2 = 0

        p3 = table_index(CHUNK_TABLE, assignment["pchunk"], "parchunk")

        concat = np.array([i0s, j0s, k0s, *perm, *f_enc, p1, p2, p3], dtype=np.float32)
        return concat

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        """Write the schedule to a WACO SDDMM config file; return the file path."""
        import os
        from .materialize import ensure_dir

        ensure_dir(output_dir)

        matrix_basename = os.path.basename(input_path)
        matrix_name = os.path.splitext(matrix_basename)[0]

        config_path = os.path.join(output_dir, f"{matrix_name}.txt")
        line = self.encode_line(schedule.assignment)

        with open(config_path, "w") as f:
            f.write(line + "\n")

        return config_path


class WacoSpmvScheduleSpace(ScheduleSpace):
    """WACO SpMV schedule space: lines "isplit ksplit r0..r3 i1f i0f k1f k0f paridx parnum parchunk" each."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.parallel_indices = cfg.get("parallel_indices", ["i", "i0", "i1", "k", "k0", "k1"])  # type: ignore
        self.pnum_choices = cfg.get("pnum_choices", [1, 2, 4, 8, 16, 32, 48, 64])
        self.pchunk_choices = cfg.get("pchunk_choices", [1, 2, 4, 8, 16, 32, 64, 128, 256])
        self._manipulator: Optional[Any] = None

    def _filter_rankorder(self, rankorder: List[str]) -> bool:
        """Return True if SpMV rankorder satisfies i1<i0 and k1<k0."""
        try:
            i1_idx = rankorder.index('i1')
            k1_idx = rankorder.index('k1')
            i0_idx = rankorder.index('i0')
            k0_idx = rankorder.index('k0')
        except ValueError:
            return False

        if not (i1_idx < i0_idx and k1_idx < k0_idx):
            return False

        return True

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "WacoSpmvScheduleSpace":
        return cls(cfg)

    def manipulator(self) -> Any:
        """Return an OpenTuner ConfigurationManipulator for WACO SpMV parameters."""
        if not OPENTUNER_AVAILABLE:
            error_msg = globals().get('_opentuner_error', 'Unknown error')
            raise ImportError(
                f"OpenTuner is not available. Please ensure opentuner is installed with "
                f"all dependencies (e.g., 'pip install future past'). Error: {error_msg}"
            )

        if self._manipulator is not None:
            return self._manipulator

        manip = ConfigurationManipulator()

        manip.add_parameter(PowerOfTwoParameter('isplit', 1, 32))
        manip.add_parameter(PowerOfTwoParameter('ksplit', 1, 32))

        rankorder_items = ["i0", "i1", "k0", "k1"]
        manip.add_parameter(PermutationParameter('rankorder', rankorder_items))

        manip.add_parameter(IntegerParameter('i1f', 0, 1))
        manip.add_parameter(IntegerParameter('i0f', 0, 1))
        manip.add_parameter(IntegerParameter('k1f', 0, 1))
        manip.add_parameter(IntegerParameter('k0f', 0, 1))

        manip.add_parameter(EnumParameter('paridx', self.parallel_indices))

        manip.add_parameter(EnumParameter('parnum', self.pnum_choices))

        manip.add_parameter(EnumParameter('parchunk', self.pchunk_choices))

        self._manipulator = manip
        return manip

    def _random_schedule(self) -> Schedule:
        # A split of 1 collapses the split.
        isplit = random.choice([1, 2, 4, 8, 16, 32])
        ksplit = random.choice([1, 2, 4, 8, 16, 32])

        rpool = ["i0", "i1", "k0", "k1"]
        valid_rankorders = [list(p) for p in itertools.permutations(rpool) 
                           if self._filter_rankorder(list(p))]

        if valid_rankorders:
            r = random.choice(valid_rankorders)
        else:
            r = ["i1", "k1", "i0", "k0"]

        f = [random.randint(0, 1) for _ in range(4)]

        # WACO's generator uses 'i1'.
        pidx = random.choice(['i1'] + [idx for idx in r if idx in ['i1', 'i0', 'k1', 'k0']])
        pnum = random.choice(self.pnum_choices)
        pchunk = random.choice(self.pchunk_choices)

        assignment = {
            "isplit": isplit,
            "ksplit": ksplit,
            "r": r,
            "f": f,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }
        sid = self.encode_line(assignment)
        return Schedule(id=sid, assignment=assignment)

    def sample(self, n: int, program=None, input_path: Optional[str] = None) -> List[Schedule]:
        """Sample n schedules from the space using OpenTuner manipulator if available."""
        _refuse_matrix_free_sample(self)
        if OPENTUNER_AVAILABLE:
            manip = self.manipulator()
            schedules = []
            for _ in range(n):
                config = manip.random()
                schedule = self.config_to_schedule(config)
                schedules.append(schedule)
            return schedules
        else:
            return [self._random_schedule() for _ in range(n)]

    def neighbors(self, schedule: Schedule, k: int) -> List[Schedule]:
        """Generate k neighboring schedules."""
        a = schedule.assignment
        cands = []

        for isplit in [a["isplit"] // 2, a["isplit"] * 2]:
            if 1 <= isplit <= 32:
                b = dict(a)
                b["isplit"] = isplit
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for ksplit in [a["ksplit"] // 2, a["ksplit"] * 2]:
            if 1 <= ksplit <= 32:
                b = dict(a)
                b["ksplit"] = ksplit
                if not self._filter_rankorder(b["r"]):
                    b["r"] = self._generate_valid_rankorder()
                cands.append(Schedule(id=self.encode_line(b), assignment=b))

        f = a["f"]
        for i in range(4):
            new_f = f.copy()
            new_f[i] = 1 - new_f[i]
            b = dict(a)
            b["f"] = new_f
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for pnum in self.pnum_choices:
            if pnum == a["pnum"]:
                continue
            b = dict(a)
            b["pnum"] = pnum
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        for pchunk in self.pchunk_choices:
            if pchunk == a["pchunk"]:
                continue
            b = dict(a)
            b["pchunk"] = pchunk
            cands.append(Schedule(id=self.encode_line(b), assignment=b))

        random.shuffle(cands)
        return cands[:k]

    def is_valid(self, schedule: Schedule) -> bool:
        """Whether a schedule meets WACO SpMV's constraints, the rankorder filter included."""
        a = schedule.assignment
        r = a.get("r", [])
        f = a.get("f", [0, 0, 0, 0])

        if not (isinstance(a.get("isplit"), int)
                and isinstance(a.get("ksplit"), int)
                and len(r) == 4
                and len(set(r)) == 4
                and all(x in {"i0","i1","k0","k1"} for x in r)
                and len(f) == 4
                and isinstance(a.get("pnum"), int)
                and isinstance(a.get("pchunk"), int)
                and a.get("pidx") in {"i","i0","i1","k","k0","k1"}):
            return False

        if not self._filter_rankorder(r):
            return False

        return True

    def config_to_schedule(self, config: Dict[str, Any]) -> Schedule:
        """A Schedule from an OpenTuner configuration; a rankorder that fails the filter is replaced by a valid one."""
        rankorder = config.get('rankorder', ["i0", "i1", "k0", "k1"])

        if not self._filter_rankorder(rankorder):
            rankorder = self._generate_valid_rankorder()

        i1f = config.get('i1f', 0)
        i0f = config.get('i0f', 0)
        k1f = config.get('k1f', 0)
        k0f = config.get('k0f', 0)

        fusion_flags = [i1f, i0f, k1f, k0f]

        assignment = {
            "isplit": config.get('isplit', 1),
            "ksplit": config.get('ksplit', 1),
            "r": rankorder,
            "f": fusion_flags,
            "pidx": config.get('paridx', 'i1'),  # Default to 'i1' like reference
            "pnum": config.get('parnum', 48),
            "pchunk": config.get('parchunk', 1),
        }

        import math
        for key in ['isplit', 'ksplit']:
            val = assignment[key]
            if val > 0 and (val & (val - 1)) != 0:
                assignment[key] = 2 ** int(round(math.log2(val)))
            elif val <= 0:
                assignment[key] = 1

        if assignment['pnum'] not in self.pnum_choices:
            assignment['pnum'] = min(self.pnum_choices, key=lambda x: abs(x - assignment['pnum']))
        if assignment['pchunk'] not in self.pchunk_choices:
            assignment['pchunk'] = min(self.pchunk_choices, key=lambda x: abs(x - assignment['pchunk']))

        return self._make_schedule(assignment)

    def _generate_valid_rankorder(self) -> List[str]:
        """Return a random valid 4-element rankorder permutation of [i0, i1, k0, k1]."""
        all_perms = list(itertools.permutations(["i0", "i1", "k0", "k1"]))
        valid_perms = [list(p) for p in all_perms if self._filter_rankorder(list(p))]

        if valid_perms:
            return random.choice(valid_perms)
        else:
            return ["i1", "k1", "i0", "k0"]

    def schedule_to_config(self, schedule: Schedule) -> Dict[str, Any]:
        """Convert a Schedule object to an OpenTuner configuration dict."""
        assignment = schedule.assignment
        fusion_flags = assignment.get('f', [0, 0, 0, 0])

        config = {
            'isplit': assignment.get('isplit', 1),
            'ksplit': assignment.get('ksplit', 1),
            'rankorder': assignment.get('r', ["i0", "i1", "k0", "k1"]),
            'i1f': fusion_flags[0] if len(fusion_flags) > 0 else 0,
            'i0f': fusion_flags[1] if len(fusion_flags) > 1 else 0,
            'k1f': fusion_flags[2] if len(fusion_flags) > 2 else 0,
            'k0f': fusion_flags[3] if len(fusion_flags) > 3 else 0,
            'paridx': assignment.get('pidx', 'i1'),
            'parnum': assignment.get('pnum', 48),
            'parchunk': assignment.get('pchunk', 1),
        }
        return config

    def _make_schedule(self, assignment: Dict[str, Any]) -> Schedule:
        return Schedule(id=self.encode_line(assignment), assignment=assignment)

    @staticmethod
    def encode_line(assignment: Dict[str, Any]) -> str:
        """The line "isplit ksplit rankorder i1f i0f k1f k0f paridx parnum parchunk" for an assignment."""
        isplit = assignment["isplit"]
        ksplit = assignment["ksplit"]
        r = assignment["r"]
        f = assignment["f"]
        pidx = assignment["pidx"]
        pnum = assignment["pnum"]
        pchunk = assignment["pchunk"]
        return (
            f"{isplit} {ksplit} "
            f"{r[0]} {r[1]} {r[2]} {r[3]} "
            f"{f[0]} {f[1]} {f[2]} {f[3]} "
            f"{pidx} {pnum} {pchunk}"
        )

    @staticmethod
    def parse_schedule_string(schedule_str: str) -> Dict[str, Any]:
        """Parse "isplit ksplit r0..r3 i1f i0f k1f k0f paridx parnum parchunk" into a dict."""
        parts = schedule_str.strip().split()
        if len(parts) < 13:
            raise ValueError(f"Invalid SpMV schedule string: expected at least 13 parts, got {len(parts)}")
        isplit = int(parts[0])
        ksplit = int(parts[1])
        rankorder = parts[2:6]
        fusion_flags = [int(parts[6]), int(parts[7]), int(parts[8]), int(parts[9])]
        pidx = parts[10]
        pnum = int(parts[11])
        pchunk = int(parts[12])
        return {
            "isplit": isplit,
            "ksplit": ksplit,
            "r": rankorder,
            "f": fusion_flags,
            "pidx": pidx,
            "pnum": pnum,
            "pchunk": pchunk,
        }

    def encode_to_vector(self, assignment: Dict[str, Any]) -> np.ndarray:
        """Encode a SpMV schedule assignment to a float32 vector: 2 splits + 16 rankorder + 4 flags + 3 parallel."""
        split_ = SPLIT_TABLE
        index_ = ['i1', 'i0', 'k1', 'k0']  # SpMV has only 4 rankorder elements
        format_ = [0, 1]
        parnum_ = self.pnum_choices
        parchunk_ = self.pchunk_choices

        def _split_idx(val):
            try:
                return split_.index(val)
            except ValueError:
                return min(range(len(split_)), key=lambda i: abs(split_[i] - val))

        i0s = _split_idx(assignment["isplit"])
        k0s = _split_idx(assignment["ksplit"])

        rankorder = assignment["r"]
        perm = np.zeros((len(index_), len(index_)))
        for col, item in enumerate(rankorder):
            if item in index_:
                perm[index_.index(item), col] = 1
        perm = perm.flatten()

        fusion_flags = assignment["f"]
        f_enc = [format_.index(v) if v in format_ else 0 for v in fusion_flags]

        pidx_val = assignment["pidx"]
        pidx_map = {'i1': 0, 'i0': 1, 'k1': 2, 'k0': 3, 'i': 0, 'k': 2}
        p1 = pidx_map.get(pidx_val, 0)

        try:
            p2 = parnum_.index(assignment["pnum"])
        except ValueError:
            p2 = min(range(len(parnum_)), key=lambda i: abs(parnum_[i] - assignment["pnum"]))
        try:
            p3 = parchunk_.index(assignment["pchunk"])
        except ValueError:
            p3 = min(range(len(parchunk_)), key=lambda i: abs(parchunk_[i] - assignment["pchunk"]))

        concat = np.array([i0s, k0s, *perm, *f_enc, p1, p2, p3], dtype=np.float32)
        return concat

    def materialize_schedule(self, schedule: Schedule, input_path: str, output_dir: str) -> str:
        """Write the schedule to a WACO SpMV config file; return the file path."""
        import os
        from .materialize import ensure_dir

        ensure_dir(output_dir)

        matrix_basename = os.path.basename(input_path)
        matrix_name = os.path.splitext(matrix_basename)[0]

        config_path = os.path.join(output_dir, f"{matrix_name}.txt")
        line = self.encode_line(schedule.assignment)

        with open(config_path, "w") as f:
            f.write(line + "\n")

        return config_path
