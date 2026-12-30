"""WACO replay executor: labels timed elsewhere, read under the context `system.replay` states; nothing is measured."""
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from ..core.executors import ExecutionResult, ProgramExecutor
from ..utils.config import ConfigError
from ..utils.measurement_context import MeasurementContext, file_sha256, run_labels

REQUIRED = ("name", "program", "table", "table_sha256", "binary_sha256", "platform", "host", "numcore")


class ReplayRefused(RuntimeError):
    """A replay run was asked to measure something."""


def replay_spec(system_config: Dict[str, Any]) -> Dict[str, Any]:
    """The `system.replay` block, checked: every field present, NUMCORE a positive integer."""
    spec = system_config.get("replay")
    if not isinstance(spec, dict):
        raise ConfigError("system.executor = replay needs a system.replay block")
    missing = [k for k in REQUIRED if spec.get(k) in (None, "")]
    if missing:
        raise ConfigError(f"system.replay: missing {missing}")
    unknown = sorted(set(spec) - set(REQUIRED))
    if unknown:
        raise ConfigError(f"system.replay: unknown keys {unknown}; expected {list(REQUIRED)}")
    out = {k: os.path.expandvars(str(spec[k])) if isinstance(spec[k], str) else spec[k] for k in REQUIRED}
    try:
        out["numcore"] = int(out["numcore"])
    except (TypeError, ValueError):
        raise ConfigError(f"system.replay.numcore = {spec['numcore']!r}: expected an integer")
    if out["numcore"] < 1:
        raise ConfigError(f"system.replay.numcore = {out['numcore']}: expected >= 1")
    return out


def replay_context(spec: Dict[str, Any]) -> MeasurementContext:
    """The context of a replayed label table (no file is read: the hashes come from the spec)."""
    build = hashlib.sha256(json.dumps({"table": spec["table_sha256"], "binary": spec["binary_sha256"],
                                       "program": spec["program"]}, sort_keys=True).encode()).hexdigest()
    return MeasurementContext(platform=spec["platform"], host=spec["host"], numcore=spec["numcore"],
                              build_id=build, protocol=f"replay/{spec['name']}", **run_labels())


class WacoReplayExecutor(ProgramExecutor):
    """Serves no measurements of its own: it states the replayed labels' context and refuses to run."""

    def __init__(self, system_config: Dict[str, Any]):
        super().__init__(system_config)
        self.spec = replay_spec(system_config)

    def build(self, program_path: str) -> str:
        """The label table, after checking it holds this program's labels and has its pinned hash."""
        if program_path != self.spec["program"]:
            raise ConfigError(f"system.replay holds {self.spec['program']} labels; this run is {program_path}")
        table = self.spec["table"]
        if not os.path.exists(table):
            raise FileNotFoundError(f"system.replay.table: no file at {table}")
        got = file_sha256(table)
        if got != self.spec["table_sha256"]:
            raise ConfigError(f"system.replay.table {table} has sha256 {got}, not the pinned "
                              f"{self.spec['table_sha256']}")
        return table

    def context(self, program_artifact: str) -> MeasurementContext:
        return replay_context(self.spec)

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int,
            timeout_hint_ms: Optional[float] = None) -> ExecutionResult:
        raise ReplayRefused(f"a replay run never measures; asked to run {input_artifact}")

    def run_batch(self, program_artifact: str, input_artifact: str, schedule_lines: List[str], *args, **kwargs):
        raise ReplayRefused(f"a replay run never measures; asked to time {len(schedule_lines)} schedules "
                            f"on {input_artifact}")
