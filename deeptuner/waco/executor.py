"""WACO ProgramExecutor: locates the pre-built binary and parses WACO stdout."""

import os
import shutil
import tempfile
import time
from typing import Dict, List, Optional
from ..evaluation import looks
from ..core.executors import ProgramExecutor, ExecutionResult, _run_and_capture
from ..utils.measurement_context import MeasurementContext, build_id_from_info, run_labels, short_host, toolchain_path
from .utils import matrix_name, build_env, get_schedules_dir
from .driver import (  # noqa: F401
    BUDGET_RULES, GUARD_MARGIN_S, GUARD_SLACK, HARNESS_ERROR, HARNESS_VERSION, INPUT_ERROR, MAX_CALLS,
    PROTOCOLS, BatchResult, ChunkSpec, DriverMismatch, OutOfStep, ScheduleOutcome, protocol_version,
    run_chunk, verify_output as _verify_telemetry,
)

MODES = ("per_schedule", "batched")


class _DriverDir:
    """A fresh working directory per driver process, removed afterwards: the driver JITs taco_kernel.* into it."""

    def __enter__(self) -> str:
        self.path = tempfile.mkdtemp(prefix="waco-")
        return self.path

    def __exit__(self, *exc) -> None:
        shutil.rmtree(self.path, ignore_errors=True)


def _check_build_info(bin_path: str) -> dict:
    """Refuse a binary built on another host: NUMCORE and -march=native are fixed at build time."""
    import json
    import socket
    info_path = os.path.join(os.path.dirname(bin_path), "BUILD_INFO.json")
    if not os.path.exists(info_path):
        raise FileNotFoundError(
            f"{info_path} missing: rebuild with `python -m deeptuner.cli build waco --numcore N --platform CLASS`")
    with open(info_path) as f:
        info = json.load(f)
    here = socket.gethostname().split(".")[0]
    if info.get("host") != here:
        raise RuntimeError(
            f"{bin_path} was built on {info.get('host')} (NUMCORE={info.get('numcore')}); this is "
            f"{here}. Build the binaries on the host that times them.")
    return info


class WacoExecutor(ProgramExecutor):
    def schedule_files_dir(self, schedules_dir: str, program_name: str) -> str:
        """WACO stores schedule files in schedules_dir/<program_name>/."""
        return os.path.join(schedules_dir, program_name)

    def prepare_execution(self, input_path, program_name, schedules_dir, schedule_space_fn=None):
        """Put the matrix's schedule file in schedules_dir: the program's copy if present, else one sampled schedule."""
        mname = matrix_name(input_path)
        flat_path = os.path.join(schedules_dir, f"{mname}.txt")
        program_path = os.path.join(schedules_dir, program_name, f"{mname}.txt")

        if os.path.exists(program_path):
            shutil.copy2(program_path, flat_path)
            print(f"Using schedule from: {program_path}")
        else:
            print(f"Generating a new {program_name} schedule for {mname}...")
            if schedule_space_fn:
                try:
                    space = schedule_space_fn()
                    schedule = space.sample(1)[0]
                    space.materialize_schedule(
                        schedule=schedule,
                        input_path=input_path,
                        output_dir=schedules_dir,
                    )
                    print(f"Generated schedule: {schedule.id[:50]}...")  # noqa: E501
                except Exception as e:
                    print(f"Warning: Could not generate schedule: {e}")

    def build(self, program_path: str) -> str:
        """Locate the pre-built binary and check it was built on this host, with its toolchain intact."""
        bin_path = self._locate_binary(program_path)
        self._driver_path(bin_path)
        return bin_path

    def _driver_path(self, program_artifact: str) -> str:
        """PATH for the driver, the build's toolchain first: it compiles every kernel it times."""
        paths = self.__dict__.setdefault("_paths", {})
        d = os.path.dirname(os.path.abspath(program_artifact))
        if d not in paths:
            base = build_env(self.cfg).get("PATH", os.environ.get("PATH", ""))
            paths[d] = toolchain_path(_check_build_info(program_artifact), base)
        return paths[d]

    def _locate_binary(self, program_path: str) -> str:
        waco_home = self.cfg.get("env", {}).get("WACO_HOME")
        if waco_home:
            bin_path = os.path.join(waco_home, "executables", program_path)
            if os.path.exists(bin_path):
                return bin_path
        import deeptuner
        package_dir = os.path.dirname(deeptuner.__file__)
        bin_path = os.path.join(package_dir, "systems", "waco", "executables", program_path)
        if not os.path.exists(bin_path):
            raise FileNotFoundError(
                f"WACO {program_path} binary not found. Checked: {bin_path} "
                f"and WACO_HOME/executables. Run: python -m deeptuner.cli build waco"
            )
        return bin_path

    def measurement_protocol(self) -> str:
        """checked (the default) or legacy; unknown values fail."""
        from ..utils.config import ConfigError
        protocol = str(self.cfg.get("measurement_protocol") or "checked")
        if protocol not in PROTOCOLS:
            raise ConfigError(f"system.measurement_protocol = {protocol!r}; expected one of {list(PROTOCOLS)}")
        return protocol

    def budget_rule(self) -> str:
        """work (default under checked) or process (default under legacy); batch_budget_rule is the key's older name."""
        from ..utils.config import ConfigError
        new, old = self.cfg.get("budget_rule"), self.cfg.get("batch_budget_rule")
        if new is not None and old is not None and new != old:
            raise ConfigError(f"system.budget_rule = {new!r} and system.batch_budget_rule = {old!r} disagree")
        rule = new if new is not None else old
        protocol = self.measurement_protocol()
        if rule is None:
            rule = "work" if protocol == "checked" else "process"
        if rule not in BUDGET_RULES:
            raise ConfigError(f"system.budget_rule = {rule!r}; expected one of {list(BUDGET_RULES)}")
        if rule == "work" and protocol != "checked":
            raise ConfigError("system.budget_rule = 'work' needs measurement_protocol: checked (its budget "
                              "reads the check call); re-measure legacy labels with budget_rule: process")
        return rule

    def protocol_version(self) -> str:
        """The protocol as it enters the cache key: output check and timing rule, budget rule, harness version."""
        return protocol_version(self.measurement_protocol(), self.budget_rule())

    def context(self, program_artifact: str) -> MeasurementContext:
        """Platform (the build's CPU), build identity, NUMCORE and protocol of this run's timings."""
        info = _check_build_info(program_artifact)
        if not info.get("platform_class"):
            raise ValueError(f"{os.path.dirname(program_artifact)}/BUILD_INFO.json has no platform_class: "
                             f"rebuild with --platform CLASS")
        return MeasurementContext(
            platform=str(info["platform_class"]), host=short_host(), numcore=int(info["numcore"]),
            build_id=build_id_from_info(info, os.path.basename(program_artifact)),
            protocol=self.protocol_version(), **run_labels())

    def _driver_env(self, program_artifact: str, budget_ms: Optional[int] = None) -> Dict[str, str]:
        """The driver's environment; WACO_BUDGET_MS is always set, so the caller's value never reaches a driver."""
        return {**build_env(self.cfg), "PATH": self._driver_path(program_artifact),
                "WACO_PROTOCOL": self.measurement_protocol(),
                "WACO_BUDGET_MS": str(int(budget_ms)) if budget_ms else ""}

    def measurement_mode(self) -> str:
        """per_schedule (one process per schedule, the legacy mode) or batched; unknown values fail."""
        from ..utils.config import ConfigError
        mode = str(self.cfg.get("measurement_mode") or "per_schedule")
        if mode not in MODES:
            raise ConfigError(f"system.measurement_mode = {mode!r}; expected one of {list(MODES)}")
        self.budget_rule()
        if mode == "batched":
            if not int(self.cfg.get("per_schedule_timeout_ms") or 0):
                raise ConfigError("batched mode needs system.per_schedule_timeout_ms")
            self.batch_chunk_size()
        return mode

    def batch_chunk_size(self) -> int:
        """At most this many schedules per driver process in batched mode; required there."""
        from ..utils.config import ConfigError
        raw = self.cfg.get("batch_chunk_size")
        try:
            size = int(raw)
        except (TypeError, ValueError):
            size = 0
        if isinstance(raw, bool) or size < 1 or str(size) != str(raw).strip():
            raise ConfigError(f"system.batch_chunk_size = {raw!r}; batched mode needs a positive integer")
        return size

    def run_batch(self, program_artifact: str, input_artifact: str, schedule_lines: List[str],
                  timeout_sec: int, timeout_hint_ms: Optional[float] = None) -> BatchResult:
        """Time schedules on one matrix, batch_chunk_size per process at most; the baseline is the first chunk's."""
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        self.measurement_mode()
        size = self.batch_chunk_size()
        outcomes: List[ScheduleOutcome] = []
        baseline: Optional[float] = None
        processes = 0
        t_start = time.monotonic()
        for start in range(0, len(schedule_lines), size):
            part = self._run_chunk(program_artifact, input_artifact, schedule_lines[start:start + size],
                                   timeout_sec, timeout_hint_ms)
            outcomes.extend(part.outcomes)
            processes += part.processes
            if baseline is None:
                baseline = part.baseline_ms
        return BatchResult(outcomes, baseline, processes, time.monotonic() - t_start)

    def chunk_spec(self, schedule_lines: List[str], timeout_sec: float, timeout_hint_ms: Optional[float] = None,
                   per_ms: Optional[int] = None) -> ChunkSpec:
        """The budget, rule and protocol one chunk runs under; the hint can only shorten the budget."""
        per_ms = int(per_ms if per_ms is not None else self.cfg["per_schedule_timeout_ms"])
        effective_ms = per_ms
        if timeout_hint_ms is not None and timeout_hint_ms > 0:
            effective_ms = min(effective_ms, int(timeout_hint_ms))
        return ChunkSpec(lines=tuple(schedule_lines), protocol=self.measurement_protocol(),
                         rule=self.budget_rule(), effective_ms=effective_ms, timeout_sec=timeout_sec)

    def _run_chunk(self, program_artifact: str, input_artifact: str, schedule_lines: List[str],
                   timeout_sec: int, timeout_hint_ms: Optional[float] = None,
                   per_ms: Optional[int] = None) -> BatchResult:
        """Time one chunk in as few processes as the budget allows (deeptuner.waco.driver.Chunk's rules)."""
        spec = self.chunk_spec(schedule_lines, timeout_sec, timeout_hint_ms, per_ms)
        env = {**os.environ, **build_env(self.cfg), "PATH": self._driver_path(program_artifact), **spec.env()}
        t_start = time.monotonic()
        ch = run_chunk(spec, [program_artifact, input_artifact], env)
        return BatchResult(ch.results(), ch.baseline, ch.processes, time.monotonic() - t_start)

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int, timeout_hint_ms: Optional[float] = None) -> ExecutionResult:
        """Run WACO binary. Per-schedule mode when per_schedule_timeout_ms is set, bulk otherwise."""
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        cfg_dir = get_schedules_dir(self.cfg)
        if not cfg_dir:
            raise ValueError("WacoExecutor requires 'schedules_dir' in system config")

        per_ms = int(self.cfg.get("per_schedule_timeout_ms") or 0)
        if per_ms > 0:
            return self._run_per_schedule(program_artifact, input_artifact, cfg_dir, per_ms,
                                          timeout_hint_ms=timeout_hint_ms, timeout_sec=timeout_sec)

        cfg_path = os.path.join(cfg_dir, f"{matrix_name(input_artifact)}.txt")
        cmd = [os.path.abspath(program_artifact), os.path.abspath(input_artifact), os.path.abspath(cfg_path)]
        env = self._driver_env(program_artifact)
        args = self.cfg.get("args") or {}
        t = int(args.get("timeout_sec", timeout_sec))
        with _DriverDir() as wd:
            result = _run_and_capture(cmd, env=env, timeout_sec=t, cwd=wd)
        _verify_telemetry(result.stdout, result.stderr, env["WACO_PROTOCOL"])
        return self._parse_output(result)

    def _run_per_schedule(
        self,
        program_artifact: str,
        input_artifact: str,
        cfg_dir: str,
        per_schedule_timeout_ms: int,
        timeout_hint_ms: Optional[float] = None,
        timeout_sec: int = 180,
    ) -> ExecutionResult:
        """Run each schedule in a driver process of its own, under batched mode's watchdog and budget rule."""
        schedule_file = os.path.join(cfg_dir, f"{matrix_name(input_artifact)}.txt")

        with open(schedule_file) as f:
            schedules = [l.strip() for l in f if l.strip()]

        best_runtime: Optional[float] = None
        baseline_ms: Optional[float] = None
        cost: Optional[Dict[str, float]] = None
        stdout_lines: list[str] = []
        reasons: list[str] = []

        for sched in schedules:
            part = self._run_chunk(program_artifact, input_artifact, [sched], timeout_sec,
                                   timeout_hint_ms, per_ms=per_schedule_timeout_ms)
            o = part.outcomes[0]
            if o.status in ("input_error", "harness_error"):
                return ExecutionResult(success=False, runtime_ms=None, stdout="", stderr="",
                                       error=o.detail, baseline_ms=part.baseline_ms)
            if baseline_ms is None and part.baseline_ms is not None:
                baseline_ms = part.baseline_ms
            if o.status != "ok":
                reasons.append(f"{o.status}: {o.detail}")
                continue
            if o.cost and len(schedules) == 1:
                cost = dict(o.cost)
                cost["overhead_ms"] = max(0.0, part.wall_s * 1000 - cost["compile_ms"] - cost["check_ms"]
                                          - cost["timing_ms"])
            stdout_lines.append(f"Testing Candidate SuperSchedules... {sched} = {o.runtime_ms} ms")
            if best_runtime is None or o.runtime_ms < best_runtime:
                best_runtime = o.runtime_ms

        combined_stdout = "\n".join(stdout_lines)
        if best_runtime is not None:
            combined_stdout += f"\nWACO : {best_runtime} ms"
        if baseline_ms is not None:
            combined_stdout += f"\nFixedCSR : {baseline_ms} ms"
        kinds: Dict[str, int] = {}
        for r in reasons:
            kinds[r.split(":", 1)[0]] = kinds.get(r.split(":", 1)[0], 0) + 1
        summary = ", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))
        if reasons:
            combined_stdout += f"\n[Skipped {len(reasons)} of {len(schedules)} schedules: {summary}]"
        if best_runtime is not None:
            error = None
        elif len(reasons) == 1:
            error = reasons[0]
        elif reasons:
            error = f"all {len(reasons)} schedules failed: {summary}"
        else:
            error = "no schedules"

        return ExecutionResult(
            success=best_runtime is not None,
            runtime_ms=best_runtime,
            stdout=combined_stdout,
            stderr="",
            error=error,
            baseline_ms=baseline_ms,
            cache_hit=False,
            cost=cost if len(schedules) == 1 and best_runtime is not None else None,
        )

    def parse_stdout_executions(self, stdout: str, input_name: str, program_name: str):
        """(schedule, ms) pairs from "<schedule> = <runtime> ms" lines, without those over per_schedule_timeout_ms."""
        max_ms = int(self.cfg.get("per_schedule_timeout_ms") or 0) or None
        results = []
        for line in stdout.splitlines():
            if "Testing Candidate SuperSchedules..." not in line:
                continue
            try:
                schedule_part = line.split("Testing Candidate SuperSchedules...", 1)[1].strip()
                if " = " in schedule_part:
                    schedule_str, runtime_part = schedule_part.rsplit(" = ", 1)
                    runtime_val = float(runtime_part.replace(" ms", "").strip())
                    if max_ms and runtime_val > max_ms:
                        continue
                    results.append((schedule_str.strip(), runtime_val))
            except Exception:
                continue
        return results

    @staticmethod
    def _parse_output(result: ExecutionResult) -> ExecutionResult:
        """Parse "WACO : <ms> ms" (1e+09 is the error sentinel), "FixedCSR : <ms> ms" and "[Read from db]" lines."""
        runtime_ms = None
        baseline_ms = None
        cache_hit = False

        for line in result.stdout.splitlines():
            if line.startswith("WACO : ") and line.endswith(" ms"):
                try:
                    v = float(line.split("WACO : ", 1)[1].split(" ms")[0].strip())
                    if v < 1e8:   # 1e+09 is the WACO error sentinel
                        runtime_ms = v
                except Exception:
                    pass
            elif "FixedCSR" in line and "ms" in line:
                try:
                    baseline_ms = float(line.split(":")[-1].split("ms")[0].strip())
                except Exception:
                    pass
            if "[Read from db]" in line:
                cache_hit = True

        success = result.success and runtime_ms is not None
        error = result.error if not success else None
        for line in (result.stderr or "").splitlines():
            if line.startswith(INPUT_ERROR) or line.startswith(HARNESS_ERROR):
                success, runtime_ms, error = False, None, line.strip()
                break
        return ExecutionResult(
            success=success,
            runtime_ms=runtime_ms,
            stdout=result.stdout,
            stderr=result.stderr,
            error=error,
            baseline_ms=baseline_ms,
            cache_hit=cache_hit,
        )
