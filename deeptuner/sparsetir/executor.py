"""SparseTIR lookup executor: a (matrix, config string) runtime is read from recorded CSV tables, never timed."""
import csv
import os
from typing import Dict, Optional, Set, Tuple

from ..evaluation import looks
from ..core.executors import ProgramExecutor, ExecutionResult
from ..utils.config import ConfigError
from ..utils.measurement_context import MeasurementContext, file_sha256, run_labels, short_host
from ..waco.utils import matrix_name, get_schedules_dir

_SCHED_COLS = slice(1, 9)  # columns loop_1..split in the results CSVs


def _load_results(path: str, table: Dict[Tuple[str, str], float]) -> None:
    if not path or not os.path.exists(path):
        return
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
        for row in r:
            if not row or len(row) < 10:
                continue
            name = row[0].strip()
            key = ",".join(s.strip() for s in row[_SCHED_COLS])
            try:
                t = float(row[9])
            except (ValueError, IndexError):
                continue
            k = (name, key)
            if k not in table or t < table[k]:
                table[k] = t


def _load_baseline(path: str, table: Dict[str, float]) -> None:
    if not path or not os.path.exists(path):
        return
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r, None)
        for row in r:
            if len(row) >= 2 and row[0].strip().lower() != "name":
                try:
                    table[row[0].strip()] = float(row[1])
                except ValueError:
                    pass


class SparseTIRLookupExecutor(ProgramExecutor):
    """Resolve pre-collected SparseTIR runtimes via CSV lookup instead of GPU execution."""

    def __init__(self, system_config: dict):
        super().__init__(system_config)
        if str(system_config.get("executor") or "lookup") != "lookup":
            raise ConfigError(f"SparseTIR lookup: system.executor = {system_config.get('executor')!r}; this "
                              "command reads the recorded tables (use a config without system.executor)")
        self._runtime: Dict[Tuple[str, str], float] = {}
        for p in (system_config.get("runtime_csv"), system_config.get("test_csv")):
            _load_results(p, self._runtime)
        self._baseline: Dict[str, float] = {}
        _load_baseline(system_config.get("baseline_csv"), self._baseline)
        named = system_config.get("baseline_config")
        self._baseline_config: Optional[str] = ",".join(c.strip() for c in str(named).split(",")) if named else None
        if self._baseline_config is not None:
            if not self._baseline:
                raise ConfigError("SparseTIR lookup: baseline_config is set but baseline_csv gives no rows to check "
                                 f"it against ({system_config.get('baseline_csv')!r})")
            off = [(m, t, self._runtime.get((m, self._baseline_config)))
                   for m, t in sorted(self._baseline.items()) if self._runtime.get((m, self._baseline_config)) != t]
            if off:
                raise ConfigError(f"SparseTIR lookup: baseline_config {self._baseline_config!r} does not give the "
                                 f"baseline table's time on {len(off)} of {len(self._baseline)} matrices, "
                                 f"e.g. {off[:3]}")
        self._queried: Set[Tuple[str, str]] = set()

    def build(self, program_path: str) -> str:
        return program_path  # no binary to build

    def context(self, program_artifact: str) -> MeasurementContext:
        """Lookup times belong to the tables they come from: the tables' hashes are the build."""
        import hashlib
        import json
        tables = {k: file_sha256(self.cfg[k]) for k in ("runtime_csv", "test_csv", "baseline_csv")
                  if self.cfg.get(k) and os.path.exists(self.cfg[k])}
        if not tables:
            raise FileNotFoundError("SparseTIR lookup: no runtime tables to state a measurement context for")
        if self._baseline_config is not None:
            tables["baseline_config"] = self._baseline_config
        digest = hashlib.sha256(json.dumps(tables, sort_keys=True).encode()).hexdigest()
        return MeasurementContext(platform="sparsetir-lookup", host=short_host(), numcore=0,
                                  build_id=digest, protocol="lookup/v1", **run_labels())

    def baseline(self, input_name: str) -> Optional[float]:
        """The input's baseline time: the table's, else the baseline configuration's lookup."""
        t = self._baseline.get(input_name)
        if t is None and self._baseline_config is not None:
            t = self._runtime.get((input_name, self._baseline_config))
        return t

    def lookup(self, input_name: str, config_line: str) -> Optional[float]:
        """A (matrix, config-string) pair's table time, or None; not counted as a measurement."""
        return self._runtime.get((input_name, config_line.strip()))

    @property
    def measurements_used(self) -> int:
        return len(self._queried)

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int,
            timeout_hint_ms: Optional[float] = None) -> ExecutionResult:
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        mname = matrix_name(input_artifact)
        cfg_dir = get_schedules_dir(self.cfg)
        sched_path = os.path.join(cfg_dir, f"{mname}.txt")
        if not os.path.exists(sched_path):
            return ExecutionResult(success=False, runtime_ms=None, stdout="", stderr="",
                                   error=f"no materialized schedule for {mname}")
        with open(sched_path) as f:
            config_str = f.readline().strip()

        key = (mname, config_str)
        self._queried.add(key)
        rt = self._runtime.get(key)
        base = self.baseline(mname)
        if rt is None:
            return ExecutionResult(success=False, runtime_ms=None, stdout="", stderr="",
                                   error=f"no pre-collected runtime for {mname} / {config_str}",
                                   baseline_ms=base)
        return ExecutionResult(success=True, runtime_ms=rt, stdout=f"{config_str} = {rt} ms",
                               stderr="", baseline_ms=base)
