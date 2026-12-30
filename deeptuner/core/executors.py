from __future__ import annotations

import abc
import dataclasses
import os
import signal
import subprocess
from typing import Any, Dict, List, Optional, Tuple


@dataclasses.dataclass
class ExecutionResult:
    success: bool
    runtime_ms: Optional[float]
    stdout: str
    stderr: str
    error: Optional[str] = None
    baseline_ms: Optional[float] = None
    cache_hit: bool = False                # True when executor reports "[Read from db]"
    cost: Optional[Dict[str, Any]] = None


class ProgramExecutor(abc.ABC):
    def __init__(self, system_config: Dict[str, Any]):
        self.cfg = system_config

    @abc.abstractmethod
    def build(self, program_path: str) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int) -> ExecutionResult:
        raise NotImplementedError

    def context(self, program_artifact: str):
        """The MeasurementContext of this executor's timings: the execution DB's cache key, required for every write."""
        raise NotImplementedError(f"{type(self).__name__} does not state a measurement context")

    def schedule_files_dir(self, schedules_dir: str, program_name: str) -> str:
        """Return the directory where per-input schedule files are stored. Default: schedules_dir unchanged."""
        return schedules_dir

    def prepare_execution(
        self,
        input_path: str,
        program_name: str,
        schedules_dir: str,
        schedule_space_fn=None,
    ) -> None:
        """Optional hook called before run() to write setup files. Default: no-op."""

    def execute(self, program_path: str, input_path: str, timeout_sec: int) -> ExecutionResult:
        artifact = self.build(program_path)
        return self.run(artifact, input_path, timeout_sec)

    def parse_stdout_executions(
        self,
        stdout: str,
        input_name: str,
        program_name: str,
    ) -> "List[Tuple[str, float]]":
        """Parse stdout to extract (schedule_str, runtime_ms) pairs for DB logging. Default: []."""
        return []


def _kill_group(proc: subprocess.Popen) -> None:
    """Kill a process's whole session: a WACO driver's taco and gcc children outlive the driver otherwise."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _run_and_capture(cmd: list[str], env: Dict[str, str] | None, timeout_sec: int,
                     cwd: Optional[str] = None) -> ExecutionResult:
    """Run cmd in its own session and capture stdout and stderr; on timeout the whole process group is killed."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={**os.environ, **(env or {})}, cwd=cwd, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        out, err = proc.communicate()
        return ExecutionResult(
            success=False, runtime_ms=None,
            stdout=out or "", stderr=err or "",
            error=f"timeout after {timeout_sec}s",
        )
    success = proc.returncode == 0
    return ExecutionResult(
        success=success,
        runtime_ms=None,
        stdout=out,
        stderr=err,
        error=None if success else f"returncode={proc.returncode}",
    )
