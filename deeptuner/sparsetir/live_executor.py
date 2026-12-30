"""Live executor (system.executor: live): live/worker.py under SPARSETIR_PYTHON builds and times the kernels."""
import hashlib
import json
import logging
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..evaluation import looks
from ..core.executors import ProgramExecutor, ExecutionResult
from ..utils.config import ConfigError
from ..utils.measurement_context import MeasurementContext, run_labels, short_host
from ..waco.utils import matrix_name, get_schedules_dir

PROTOCOL = "sparsetir-live/v1"
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live", "worker.py")
PROGRAMS = ("spmm", "sddmm")

log = logging.getLogger(__name__)


@dataclass
class Outcome:
    status: str
    runtime_ms: Optional[float] = None
    detail: str = ""
    cost: Optional[Dict[str, float]] = None
    arrived_at: Optional[str] = None


@dataclass
class Batch:
    outcomes: List[Outcome]
    baseline_ms: Optional[float]
    processes: int
    wall_s: float


class WorkerFailed(RuntimeError):
    """The worker itself failed (the stack, the GPU, the request), not one configuration."""


def _count(value: Any, name: str, least: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ConfigError(f"system.{name} = {value!r}; expected an integer of at least {least}")
    return value


class SparseTIRLiveExecutor(ProgramExecutor):
    """Build and time SparseTIR kernels on the GPU this process sees (CUDA_VISIBLE_DEVICES)."""

    _INFO: Dict[tuple, Dict[str, Any]] = {}         # per stack and GPU, for this process

    def __init__(self, system_config: dict):
        super().__init__(system_config)
        self.program = system_config.get("program")
        if self.program not in PROGRAMS:
            raise ConfigError(f"SparseTIR live: program = {self.program!r}; expected one of {list(PROGRAMS)}")
        named = system_config.get("baseline_config")
        if not named:
            raise ConfigError("SparseTIR live: system.baseline_config is required: the default configuration, "
                              "timed beside every batch")
        self.baseline_config = ",".join(c.strip() for c in str(named).split(","))
        self.python = os.path.expandvars(os.environ.get("SPARSETIR_PYTHON", ""))
        if not self.python or not os.path.exists(self.python):
            raise ConfigError("SparseTIR live: set SPARSETIR_PYTHON to the SparseTIR env's python "
                              f"(it is {self.python!r})")
        self.build_workers = _count(system_config.get("build_workers", len(os.sched_getaffinity(0))),
                                    "build_workers", 0)
        self.timeout_sec = _count(system_config.get("timeout_sec", 360), "timeout_sec", 1)
        self.arch = str(system_config.get("arch") or "device")
        self._baseline: Dict[str, float] = {}
        self._measured: set = set()
        self._warned_shared = False

    def _env(self) -> Dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        tree = os.environ.get("SPARSETIR_PATH")
        if tree:
            if not os.path.isdir(os.path.join(tree, "python")):
                raise ConfigError(f"SPARSETIR_PATH = {tree!r} has no python/ directory")
            env["PYTHONPATH"] = os.path.join(tree, "python")
        env["PYTHONDONTWRITEBYTECODE"] = "1"       # the checkout stays as it was
        return env

    def _command(self, *args: str) -> List[str]:
        return [self.python, "-u", WORKER, *args]

    def info(self) -> Dict[str, Any]:
        """The stack and the GPU, after the worker built and ran one kernel; asked once a process."""
        key = (self.python, self.arch, os.environ.get("SPARSETIR_PATH"), os.environ.get("CUDA_VISIBLE_DEVICES"))
        if key not in self._INFO:
            with tempfile.TemporaryDirectory(prefix="sparsetir-info-") as d:
                out = os.path.join(d, "info.json")
                env = self._env()
                if self.arch != "device":
                    env["SPARSETIR_ARCH"] = self.arch
                try:
                    p = subprocess.run(self._command("info", out), env=env, capture_output=True, text=True,
                                       timeout=max(600, self.timeout_sec))
                except subprocess.TimeoutExpired as e:
                    raise WorkerFailed("the SparseTIR worker's stack check did not finish") from e
                if p.returncode != 0 or not os.path.exists(out):
                    raise WorkerFailed(f"the SparseTIR stack does not work (exit {p.returncode}):\n"
                                       f"{p.stderr[-4000:] or p.stdout[-4000:]}")
                with open(out) as f:
                    self._INFO[key] = json.load(f)
        return self._INFO[key]

    def build(self, program_path: str) -> str:
        return program_path                        # each configuration is built by the worker

    def context(self, program_artifact: str) -> MeasurementContext:
        """The GPU model, the host and the stack: a label is served again only where it would be timed the same way."""
        i = self.info()
        sku = "-".join(i["gpu"]["name"].lower().split())
        identity = {"gpu": i["gpu"]["name"], "driver": i["gpu"]["driver"], "host": short_host(),
                    **{k: i[k] for k in ("arch", "nvcc", "ccbin_version", "libtvm_sha256", "torch", "torch_cuda",
                                         "dgl", "tvm", "numpy", "python", "worker_sha256", "kernels_sha256")},
                    "build_info": i["build_info"]}
        labels = run_labels()
        labels["evidence_type"] = labels["evidence_type"] or f"live_gpu_{sku}"
        return MeasurementContext(platform=sku, host=short_host(), numcore=0, protocol=PROTOCOL,
                                  build_id=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                                  **labels)

    def measurement_mode(self) -> str:
        return "batched"

    def budget_rule(self) -> str:
        return "stall"

    def baseline(self, input_name: str) -> Optional[float]:
        """The default configuration's time on this input, from the last batch that timed it."""
        return self._baseline.get(input_name)

    @property
    def measurements_used(self) -> int:
        return len(self._measured)

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int,
            timeout_hint_ms: Optional[float] = None) -> ExecutionResult:
        name = matrix_name(input_artifact)
        path = os.path.join(get_schedules_dir(self.cfg), f"{name}.txt")
        if not os.path.exists(path):
            return ExecutionResult(success=False, runtime_ms=None, stdout="", stderr="",
                                   error=f"no materialized schedule for {name}")
        with open(path) as f:
            line = f.readline().strip()
        batch = self.run_batch(program_artifact, input_artifact, [line], timeout_sec, timeout_hint_ms)
        o = batch.outcomes[0]
        if o.status != "ok":
            return ExecutionResult(success=False, runtime_ms=None, stdout="", stderr="",
                                   error=f"{o.status}: {o.detail}", baseline_ms=batch.baseline_ms, cost=o.cost)
        return ExecutionResult(success=True, runtime_ms=o.runtime_ms, stdout=f"{line} = {o.runtime_ms} ms",
                               stderr="", baseline_ms=batch.baseline_ms, cost=o.cost)

    def run_batch(self, program_artifact: str, input_artifact: str, schedule_lines: List[str],
                  timeout_sec: int, timeout_hint_ms: Optional[float] = None) -> Batch:
        """Time several configurations on one matrix, and the default beside them."""
        if timeout_hint_ms is not None:
            raise ConfigError("SparseTIR live has no per-kernel budget: active_adaptive_timeout_factor must be 0")
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        name = matrix_name(input_artifact)
        t0 = time.monotonic()
        lines = [line.strip() for line in schedule_lines]
        records, processes = self.measure(input_artifact, lines + [self.baseline_config])
        base = records[self.baseline_config]
        if base.status == "ok":
            self._baseline[name] = base.runtime_ms
        else:
            log.warning("%s: the default configuration failed (%s: %s); no baseline for this batch",
                        name, base.status, base.detail[-300:])
        self._measured.update((name, line) for line in lines)
        return Batch([records[line] for line in lines], base.runtime_ms, processes, time.monotonic() - t0)

    def measure(self, matrix_path: str, lines: List[str]) -> "tuple[Dict[str, Outcome], int]":
        """Every line's outcome on the matrix, and how many worker processes it took."""
        from datetime import datetime
        if not os.path.exists(matrix_path):
            raise FileNotFoundError(f"SparseTIR live: no matrix at {matrix_path}")
        todo = list(dict.fromkeys(lines))
        done: Dict[str, Outcome] = {}
        processes = 0
        scratch = tempfile.mkdtemp(prefix="sparsetir-live-")
        try:
            while todo:
                processes += 1
                req = os.path.join(scratch, f"request{processes}.json")
                out = os.path.join(scratch, f"records{processes}.jsonl")
                with open(req, "w") as f:
                    json.dump({"kernel": self.program, "matrix": os.path.abspath(matrix_path), "configs": todo,
                               "build_workers": self.build_workers, "scratch": os.path.join(scratch, "build"),
                               "arch": self.arch, "seed": 42, "build_timeout_s": self.timeout_sec}, f)
                events, rc, stalled, tail = self._follow(req, out, os.path.join(scratch, f"worker{processes}.log"))
                open_config, ended, gpu = None, None, {}
                before = len(done)
                for e, at in events:
                    kind = e["event"]
                    if kind == "measuring":
                        open_config = e["config"]
                    elif kind == "record":
                        cost = {k: e[k] for k in ("compile_ms", "check_ms", "timing_ms", "repetitions")
                                if e.get(k) is not None}
                        done[e["config"]] = Outcome(e["status"], e.get("time_ms"), e.get("detail", ""),
                                                    cost or None, at)
                        open_config = None
                    elif kind == "gpu_taken":
                        raise WorkerFailed(f"{matrix_name(matrix_path)}: {e['error']}")
                    elif kind == "matrix_failed":
                        for c in todo:
                            done[c] = Outcome("input_error", detail=e["error"], arrived_at=at)
                    elif kind in ("done", "restart"):
                        ended = kind
                    gpu.update({k: e[k] for k in ("gpu_before", "gpu_after") if k in e})
                self._note_gpu(matrix_path, [c for c in todo if c in done], gpu)
                left = [c for c in todo if c not in done]
                if stalled:
                    why = f"timeout: no progress for {self.timeout_sec} s"
                    for c in ([open_config] if open_config in left else left):
                        done[c] = Outcome("timeout", detail=why, arrived_at=datetime.now().astimezone().isoformat())
                elif ended != "done" and left and ended != "restart":
                    if open_config not in left:
                        raise WorkerFailed(f"the SparseTIR worker stopped (exit {rc}) on "
                                           f"{matrix_name(matrix_path)}:\n{tail}")
                    done[open_config] = Outcome("crashed", detail=f"the worker died (exit {rc}): {tail[-800:]}",
                                                arrived_at=datetime.now().astimezone().isoformat())
                elif ended == "done" and left:
                    raise WorkerFailed(f"the SparseTIR worker finished without {len(left)} of its configurations")
                if len(done) == before and left:
                    raise WorkerFailed(f"the SparseTIR worker made no progress on {matrix_name(matrix_path)} "
                                       f"(exit {rc}):\n{tail}")
                todo = [c for c in todo if c not in done]
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        return done, processes

    def _follow(self, req: str, out: str, logpath: str):
        """Run one worker over a request in a session of its own; timeout_sec without an event kills its group."""
        from datetime import datetime
        events: List[tuple] = []
        offset, partial = 0, ""
        with open(logpath, "w") as logf:
            proc = subprocess.Popen(self._command("run", req, out), env=self._env(), stdout=logf,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            last, stalled = time.monotonic(), False
            try:
                while True:
                    rc = proc.poll()
                    if os.path.exists(out):
                        with open(out) as f:
                            f.seek(offset)
                            chunk = f.read()
                            offset = f.tell()
                        if chunk:
                            now = datetime.now().astimezone().isoformat()
                            *whole, partial = (partial + chunk).split("\n")
                            events += [(json.loads(line), now) for line in whole if line]
                            last = time.monotonic()
                    if rc is not None:
                        break
                    if time.monotonic() - last > self.timeout_sec:
                        stalled = True
                        break
                    time.sleep(0.05)
            finally:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        proc.kill()
                    proc.wait()
        with open(logpath, errors="replace") as f:
            tail = f.read()[-4000:]
        return events, proc.returncode, stalled, tail

    def _note_gpu(self, matrix_path: str, timed: List[str], gpu: Dict[str, Any]) -> None:
        """What else was on the GPU beside this batch: warned once, and kept beside the schedules."""
        states = [s for s in gpu.values() if s]
        if not states:
            return
        if not self._warned_shared and any(s.get("other_processes") for s in states):
            self._warned_shared = True
            log.warning("other processes are on the GPU (%s): timings taken beside another job are less "
                        "repeatable", states[0])
        d = get_schedules_dir(self.cfg)
        if d:
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "gpu_state.jsonl"), "a") as f:
                f.write(json.dumps({"matrix": matrix_name(matrix_path), "configs": timed, "time": time.time(),
                                    **gpu}) + "\n")
