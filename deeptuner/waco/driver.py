"""The WACO driver protocol and its watchdog as a state machine fed by events. Standard library only."""
from __future__ import annotations

import copy
import dataclasses
import math
import os
import queue
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple

MACHINE_VERSION = 1

INPUT_ERROR = "WACO input error:"
HARNESS_ERROR = "WACO harness error:"

BUDGET_RULES = ("work", "process")
MAX_CALLS = 60
GUARD_SLACK = 3
GUARD_MARGIN_S = 5.0
PROTOCOLS = ("checked", "legacy")
HARNESS_VERSION = 5

import re  # noqa: E402

_SCHED = re.compile(r"^Testing Candidate SuperSchedules\.\.\. (.*) = ([0-9.eE+-]+|inf|nan) ms$")
_FIXED = re.compile(r"^FixedCSR : ([0-9.eE+-]+) ms")
_CHECK_OK = re.compile(r"^CHECK (\d+) ok (\S+)(?: (\S+))?")
_CHECK_FIXED = re.compile(r"^CHECK fixedcsr ok (\S+)(?: (\S+))?")
_BUDGET = re.compile(r"^BUDGET (\S+)$")
_COMPILED = re.compile(r"^COMPILED (\d+)")
_OVER_BUDGET = re.compile(r"^OVER_BUDGET (\d+) (\S+)")
_WRONG = re.compile(r"^WRONG (\d+) (\d+) (\S+)")
_COMPILE_FAILED = re.compile(r"^COMPILE_FAILED (\d+) ?(.*)$")
_COST = re.compile(r"^COST (\d+|fixedcsr) (\S+) (\S+) (\S+) (\d+) (\S+) (\S+)$")


class DriverMismatch(RuntimeError):
    """The driver did not run the protocol the config asks for (an old binary, or a test mode)."""


class OutOfStep(RuntimeError):
    """The driver timed a schedule other than the one it announced."""


class KillNotTaking(RuntimeError):
    """A killed driver's output stayed open past the wait: something outside its group holds it."""


@dataclasses.dataclass
class ScheduleOutcome:
    """One schedule's result in a batch, with its status."""
    status: str
    runtime_ms: Optional[float] = None
    detail: str = ""
    cost: Optional[Dict[str, float]] = None
    arrived_at: Optional[str] = None

    def as_dict(self) -> Dict:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class BatchResult:
    outcomes: List[ScheduleOutcome]
    baseline_ms: Optional[float]
    processes: int
    wall_s: float


def _cost_fields(m: "re.Match") -> Dict[str, float]:
    """compile_ms, check_ms, timing_ms, repetitions, p25_ms, p75_ms from a COST line."""
    return {"compile_ms": float(m.group(2)), "check_ms": float(m.group(3)), "timing_ms": float(m.group(4)),
            "repetitions": int(m.group(5)), "p25_ms": float(m.group(6)), "p75_ms": float(m.group(7))}


def _announcement(line: str):
    """(protocol, harness version) from a PROTOCOL line."""
    parts = line.split()
    return (parts[1] if len(parts) > 1 else ""), (parts[2] if len(parts) > 2 else "")


def protocol_version(protocol: str, rule: str) -> str:
    """The protocol as it enters the cache key: output check and timing rule, budget rule, harness version."""
    return f"waco/{protocol}/{rule}/h{HARNESS_VERSION}"


@dataclasses.dataclass(frozen=True)
class ChunkSpec:
    """What one chunk runs under. effective_ms is the budget after the timeout hint."""
    lines: Tuple[str, ...]
    protocol: str
    rule: str
    effective_ms: int
    timeout_sec: float

    @property
    def work(self) -> bool:
        return self.rule == "work"

    @property
    def cap_s(self) -> int:
        return max(1, math.ceil(self.effective_ms / 1000))

    @property
    def fixed_limit_s(self) -> float:
        """The fixed part's time limit; under the process rule the cap, past which no schedule would have time left."""
        return float(self.timeout_sec) if self.work else min(float(self.timeout_sec), float(self.cap_s))

    def env(self) -> Dict[str, str]:
        """The driver's protocol and budget; WACO_BUDGET_MS is always set, so the caller's never reaches a driver."""
        return {"WACO_PROTOCOL": self.protocol,
                "WACO_BUDGET_MS": str(int(self.effective_ms)) if self.work else ""}


@dataclasses.dataclass
class _Process:
    t_proc: float
    current: Optional[int] = None        # position in todo of the schedule running now
    deadline: Optional[float] = None
    phase: Optional[str] = None
    limit_s: Optional[float] = None      # the guard of the current phase
    budget_seen: Optional[float] = None  # the budget the driver announced
    fixed_check_s: float = 0.0           # FixedCSR's whole check on this matrix
    fixed_s: Optional[float] = None      # this process's fixed part: start to BEGIN 0
    killed_at: Optional[int] = None
    last_t: Optional[float] = None       # when the last line arrived
    input_error: Optional[str] = None
    announced: Optional[str] = None      # the protocol this process announced
    checked_ok: set = dataclasses.field(default_factory=set)   # positions in todo whose check passed
    begun_at: Dict[int, float] = dataclasses.field(default_factory=dict)


class Chunk:
    """The outcomes of one chunk, decided from its processes' events (spawn, line, expire, exit)."""

    def __init__(self, spec: ChunkSpec):
        self.spec = spec
        n = len(spec.lines)
        self.outcomes: List[Optional[ScheduleOutcome]] = [None] * n
        self.baseline: Optional[float] = None
        self.processes = 0
        self.todo: List[int] = list(range(n))
        self.done = n == 0
        self.p: Optional[_Process] = None
        self._saved = None

    def spawn(self, t: float) -> List[int]:
        """A process starts at monotonic time t; returns the schedules it gets (indices into lines)."""
        if self.done or not self.todo:
            raise RuntimeError("spawn on a finished chunk")
        self._saved = (copy.deepcopy(self.outcomes), self.baseline, list(self.todo))
        self.processes += 1
        self.p = _Process(t_proc=t)
        return list(self.todo)

    def discard(self) -> None:
        """Forget the last process's outcomes (a contention guard saw interference): its schedules are run again."""
        self.outcomes, self.baseline, self.todo = copy.deepcopy(self._saved[0]), self._saved[1], list(self._saved[2])
        self.done = False
        self.p = None

    def unjudged(self) -> None:
        """A guarded process's verdict never came (worker lost): its outcomes stay undecided."""
        p = self.p
        self.discard()
        self.p = p

    def deadline(self) -> Optional[float]:
        """When the watchdog fires if no line arrives first; None once the process is being killed."""
        p = self.p
        if p is None or p.killed_at is not None:
            return None
        if p.deadline is not None:
            return p.deadline
        if p.fixed_s is None:
            return p.t_proc + self.spec.fixed_limit_s   # the fixed part: load, pack, FixedCSR
        return p.last_t + self.spec.timeout_sec

    def expire(self, t: float) -> None:
        """The deadline passed at t with no line: the watchdog's outcome. The caller kills the group."""
        p, spec, todo, out = self.p, self.spec, self.todo, self.outcomes
        if p.current is not None:
            p.killed_at = p.current
            if not spec.work:
                out[todo[p.current]] = ScheduleOutcome(
                    "timeout", detail=f"process budget: over {t - p.t_proc:.1f} s in this process")
            elif p.phase == "check":
                out[todo[p.current]] = ScheduleOutcome(
                    "over_budget", detail=f"killed in its check call after {p.limit_s:.1f} s "
                                          f"(budget {spec.effective_ms} ms)")
            else:
                what = "pack and compile" if p.phase == "setup" else "timed calls"
                out[todo[p.current]] = ScheduleOutcome(
                    "timeout", detail=f"work rule: {what} over {p.limit_s:.1f} s (hang guard)")
        elif p.fixed_s is None:
            detail = (f"process budget: fixed part over {spec.cap_s} s" if spec.fixed_limit_s < spec.timeout_sec
                      else f"fixed part over {spec.timeout_sec:g} s")
            for i in todo:
                if out[i] is None:
                    out[i] = ScheduleOutcome("timeout", detail=detail)
            p.killed_at = len(todo)
        else:
            p.killed_at = -1
        p.deadline = None

    def line(self, t: float, wall: Optional[str], line: str) -> Optional[str]:
        """Feed one output line read at monotonic t; "kill" when the legacy rule's fixed part is over its cap."""
        before = [o is None for o in self.outcomes]
        try:
            return self._line(t, wall, line)
        finally:
            for i, o in enumerate(self.outcomes):
                if before[i] and o is not None and o.arrived_at is None:
                    o.arrived_at = wall

    def _line(self, t: float, wall: Optional[str], line: str) -> Optional[str]:
        p, spec, todo, out = self.p, self.spec, self.todo, self.outcomes
        protocol, work, effective_ms = spec.protocol, spec.work, spec.effective_ms
        if p.killed_at is not None:
            return None
        p.last_t = t
        if line.startswith(INPUT_ERROR) or line.startswith(HARNESS_ERROR):
            p.input_error = line.strip()
        elif line.startswith("PROTOCOL "):
            p.announced, version = _announcement(line)
            if p.announced != protocol:
                raise DriverMismatch(f"the WACO driver ran protocol {p.announced!r}; the config asks for {protocol!r}")
            if version != str(HARNESS_VERSION):
                raise DriverMismatch(f"the WACO driver is harness version {version or 'unknown'!r}; "
                                     f"this executor needs {HARNESS_VERSION}: rebuild the binaries")
        elif _BUDGET.match(line):
            p.budget_seen = float(_BUDGET.match(line).group(1))
            if not work or abs(p.budget_seen - effective_ms) > 1e-6 * effective_ms:
                raise DriverMismatch(f"the WACO driver applies a budget of {p.budget_seen:g} ms; the executor "
                                     f"asked for {effective_ms if work else 'none'}")
        elif _COMPILED.match(line):
            if work and p.current is not None:
                p.phase, p.limit_s = "check", effective_ms / 1000 + 2 * p.fixed_check_s + GUARD_MARGIN_S
                p.deadline = t + p.limit_s
        elif _OVER_BUDGET.match(line):
            m = _OVER_BUDGET.match(line)
            ms = float(m.group(2))
            out[todo[int(m.group(1))]] = ScheduleOutcome("over_budget", ms, f"check call {ms:g} ms > {effective_ms} ms")
            p.current, p.deadline = None, None
        elif _COST.match(line):
            m = _COST.match(line)
            if m.group(1) != "fixedcsr":
                j = int(m.group(1))
                o = out[todo[j]] if j < len(todo) else None
                if o is not None:
                    o.cost = _cost_fields(m)
                    if j in p.begun_at:
                        spent = (t - p.begun_at[j]) * 1000
                        o.cost["overhead_ms"] = max(0.0, spent - o.cost["compile_ms"]
                                                    - o.cost["check_ms"] - o.cost["timing_ms"])
        elif line.startswith("CHECK_PERTURB"):
            raise DriverMismatch("WACO_CHECK_PERTURB is set (a negative control); refusing to record")
        elif _CHECK_FIXED.match(line):
            p.checked_ok.add("fixedcsr")
            p.fixed_check_s = float(_CHECK_FIXED.match(line).group(2) or 0) / 1000
        elif _CHECK_OK.match(line):
            m = _CHECK_OK.match(line)
            p.checked_ok.add(int(m.group(1)))
            if work and p.current is not None:
                check_s = max(float(m.group(3) or effective_ms) / 1000, 0.001)
                p.phase, p.limit_s = "timing", MAX_CALLS * check_s * GUARD_SLACK + GUARD_MARGIN_S
                p.deadline = t + p.limit_s
        elif _WRONG.match(line):
            m = _WRONG.match(line)
            out[todo[int(m.group(1))]] = ScheduleOutcome(
                "wrong_result", detail=f"{m.group(2)} output elements outside the tolerance (worst ratio {m.group(3)})")
            p.current, p.deadline = None, None
        elif _COMPILE_FAILED.match(line):
            m = _COMPILE_FAILED.match(line)
            out[todo[int(m.group(1))]] = ScheduleOutcome("compile_failed", detail=m.group(2) or "")
            p.current, p.deadline = None, None
        elif line.startswith("BEGIN "):
            p.current = int(line.split()[1])
            p.begun_at[p.current] = t
            if p.fixed_s is None:
                p.fixed_s = t - p.t_proc
                if spec.rule == "process" and p.fixed_s >= spec.cap_s:
                    for i in todo:
                        out[i] = ScheduleOutcome(
                            "timeout", detail=f"process budget: fixed part {p.fixed_s:.1f} s >= {spec.cap_s} s")
                    p.killed_at = len(todo)
                    p.deadline = None
                    return "kill"
            if work:
                if p.budget_seen is None:
                    raise DriverMismatch("the WACO driver announced no budget under the work rule: rebuild the binaries")
                p.phase, p.limit_s = "setup", float(spec.timeout_sec)
                p.deadline = t + p.limit_s
            else:
                p.deadline = t + spec.cap_s - p.fixed_s
        elif line.startswith("INVALID "):
            j = int(line.split()[1])
            out[todo[j]] = ScheduleOutcome("invalid", detail="the driver rejected it (catch)")
            p.current, p.deadline = None, None
        else:
            m = _SCHED.match(line)
            if (m or _FIXED.match(line)) and p.announced is None:
                raise DriverMismatch("the WACO driver did not announce a protocol: rebuild the binaries")
            if m and p.current is not None:
                if protocol == "checked" and p.current not in p.checked_ok:
                    raise DriverMismatch(f"schedule {todo[p.current]} was timed without its output check")
                if m.group(1).strip() != spec.lines[todo[p.current]].strip():
                    raise OutOfStep(f"batch out of step: expected {spec.lines[todo[p.current]]!r}, "
                                    f"the driver timed {m.group(1)!r}")
                ms = float(m.group(2))
                out[todo[p.current]] = (ScheduleOutcome("ok", ms) if ms <= effective_ms else
                                        ScheduleOutcome("over_budget", ms, f"kernel {ms} ms > {effective_ms} ms"))
                p.current, p.deadline = None, None
            elif _FIXED.match(line) and self.baseline is None:
                if protocol == "checked" and "fixedcsr" not in p.checked_ok:
                    raise DriverMismatch("FixedCSR was timed without its output check")
                self.baseline = float(_FIXED.match(line).group(1))
        return None

    def exit(self, returncode: int) -> None:
        """The process's output closed and it was reaped with returncode."""
        p, todo, out = self.p, self.todo, self.outcomes
        self.p = None
        if p.input_error is not None:
            status = "harness_error" if p.input_error.startswith(HARNESS_ERROR) else "input_error"
            for i in todo:
                if out[i] is None:
                    out[i] = ScheduleOutcome(status, detail=p.input_error)
            self.done = True
            return
        killed_at = p.killed_at
        if killed_at is None and returncode != 0 and p.current is not None:
            out[todo[p.current]] = ScheduleOutcome("crashed", detail=f"exit {returncode}")
            killed_at = p.current
        if killed_at is None:
            for i in todo:
                if out[i] is None:
                    out[i] = ScheduleOutcome("crashed" if returncode else "no_result",
                                             detail=f"no result line; exit {returncode}")
            self.done = True
            return
        self.todo = [i for i in todo[killed_at + 1:] if out[i] is None]
        self.done = not self.todo

    def running(self) -> Optional[int]:
        """The schedule (index into lines) whose BEGIN arrived and that has no outcome yet."""
        p = self.p
        if p is None or p.current is None or p.killed_at is not None:
            return None
        i = self.todo[p.current]
        return i if self.outcomes[i] is None else None

    def results(self) -> List[ScheduleOutcome]:
        return [o if o is not None else ScheduleOutcome("crashed", detail="not reached") for o in self.outcomes]


def kill_group(proc: subprocess.Popen) -> None:
    """Kill a process's whole session: a driver's taco and gcc children would otherwise keep its output pipe open."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def _wall() -> str:
    return datetime.now().astimezone().isoformat()


Event = Callable[..., None]


def run_chunk(spec: ChunkSpec, argv: List[str], env: Dict[str, str], *,
              workdir_root: Optional[str] = None, on_event: Optional[Event] = None,
              before_process: Optional[Callable[[], Optional[str]]] = None,
              unit: Optional[Callable[[], object]] = None,
              kill_wait_s: Optional[float] = None, chunk: Optional[Chunk] = None,
              prefix: Optional[List[str]] = None) -> Chunk:
    """Run a chunk's processes (argv: [driver, input]), each in a fresh working directory and its own session."""
    emit = on_event or (lambda kind, **kw: None)
    ch = chunk or Chunk(spec)
    while not ch.done:
        if before_process is not None:
            why = before_process()
            if why:
                emit("stop", t=time.monotonic(), wall=_wall(), why=why)
                return ch
        guard = unit() if unit is not None else None
        if guard is not None:
            guard.__enter__()
        try:
            _one_process(ch, spec, argv, env, workdir_root, emit, kill_wait_s, prefix or [], guard is not None)
        finally:
            if guard is not None:
                guard.__exit__(None, None, None)
        if guard is not None:
            ok = bool(getattr(guard, "ok", True))
            emit("judged", t=time.monotonic(), wall=_wall(), ok=ok, why=str(getattr(guard, "why", "")))
            if not ok:
                ch.discard()
    return ch


def _one_process(ch: Chunk, spec: ChunkSpec, argv: List[str], env: Dict[str, str],
                 workdir_root: Optional[str], emit: Event, kill_wait_s: Optional[float],
                 prefix: List[str], judged: bool = False) -> None:
    wd = tempfile.mkdtemp(prefix="waco-", dir=workdir_root)
    path = os.path.join(wd, "schedules.txt")
    t0 = time.monotonic()
    positions = ch.spawn(t0)
    with open(path, "w") as f:
        f.writelines(spec.lines[i].strip() + "\n" for i in positions)
    proc = subprocess.Popen(list(prefix) + [os.path.abspath(argv[0]), os.path.abspath(argv[1]), path],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            env=env, cwd=wd, start_new_session=True)
    emit("spawn", t=t0, wall=_wall(), positions=positions, pid=proc.pid, **({"judged": True} if judged else {}))
    lines: "queue.Queue" = queue.Queue()

    def pump(stream=proc.stdout, q=lines):
        for line in stream:
            q.put((time.monotonic(), _wall(), line.rstrip("\n")))
        q.put((time.monotonic(), _wall(), None))

    pumper = threading.Thread(target=pump, daemon=True)
    pumper.start()

    def cleanup():
        proc.wait()
        pumper.join(5)
        proc.stdout.close()
        shutil.rmtree(wd, ignore_errors=True)

    killed_at_t = None
    try:
        while True:
            dl = ch.deadline()
            if dl is None and killed_at_t is not None and kill_wait_s is not None:
                wait = killed_at_t + kill_wait_s - time.monotonic()
                if wait <= 0:
                    raise KillNotTaking(f"driver pid {proc.pid}: output still open {kill_wait_s:g} s after SIGKILL")
            elif dl is None:
                wait = None
            else:
                wait = max(0.0, dl - time.monotonic())
            try:
                t, wall, line = lines.get(timeout=wait)
            except queue.Empty:
                if ch.deadline() is None:
                    continue
                now = time.monotonic()
                ch.expire(now)
                kill_group(proc)
                killed_at_t = now
                emit("kill", t=now, wall=_wall(), why="deadline")
                continue
            if line is None:
                break
            emit("line", t=t, wall=wall, text=line)
            try:
                act = ch.line(t, wall, line)
            except (DriverMismatch, OutOfStep) as e:
                kill_group(proc)
                emit("kill", t=time.monotonic(), wall=_wall(), why="mismatch", detail=str(e))
                cleanup()
                raise
            if act == "kill":
                kill_group(proc)
                killed_at_t = time.monotonic()
                emit("kill", t=t, wall=wall, why="fixed_part")
    except KillNotTaking:
        proc.stdout.close()
        raise
    cleanup()
    emit("exit", t=time.monotonic(), wall=_wall(), code=proc.returncode)
    ch.exit(proc.returncode)


class ReplayMismatch(RuntimeError):
    """A worker's event log does not justify the outcomes it reports."""


KILL_SLACK_S = 1e-6


def replay(spec: ChunkSpec, events: List[Dict]) -> Tuple[Chunk, Optional[str]]:
    """(chunk, end) from a worker's event log; end is None when the log stops mid-process. Raises ReplayMismatch."""
    ch = Chunk(spec)
    want_kill = False
    verdict_due = False
    for e in events:
        kind = e.get("ev")
        t = e.get("t")
        if kind == "spawn":
            if verdict_due:
                raise ReplayMismatch("a process spawned before the last guarded one was judged")
            if ch.done:
                raise ReplayMismatch("a process spawned after the chunk was done")
            got = ch.spawn(t)
            if list(e.get("positions") or []) != got:
                raise ReplayMismatch(f"process {ch.processes} got {e.get('positions')}; the machine gives {got}")
            want_kill = False
            verdict_due = bool(e.get("judged"))
        elif kind == "line":
            if ch.p is None:
                raise ReplayMismatch("a line outside a process")
            try:
                want_kill = ch.line(t, e.get("wall"), e.get("text", "")) == "kill" or want_kill
            except DriverMismatch:
                return ch, "mismatch"
            except OutOfStep:
                return ch, "out_of_step"
        elif kind == "kill":
            why = e.get("why")
            if why == "deadline":
                dl = ch.deadline()
                if dl is None or t + KILL_SLACK_S < dl:
                    raise ReplayMismatch(f"a deadline kill at {t} before the deadline {dl}")
                ch.expire(t)
            elif why == "fixed_part":
                if not want_kill:
                    raise ReplayMismatch("a fixed-part kill the machine did not ask for")
            elif why == "mismatch":
                raise ReplayMismatch(f"the worker saw a driver mismatch the log does not show: {e.get('detail')}")
            else:
                raise ReplayMismatch(f"unknown kill {why!r}")
        elif kind == "exit":
            if ch.p is None:
                raise ReplayMismatch("an exit outside a process")
            ch.exit(int(e.get("code")))
        elif kind == "judged":
            if not verdict_due or ch.p is not None:
                raise ReplayMismatch("a verdict with no guarded process that exited")
            verdict_due = False
            if not e.get("ok"):
                ch.discard()
        elif kind == "stop":
            if verdict_due:
                raise ReplayMismatch("a stop before the last guarded process was judged")
            return ch, "stop"
    if verdict_due:
        ch.unjudged()
        return ch, None
    return ch, ("done" if ch.done else None)


def verify_output(stdout: str, stderr: str, protocol: str) -> None:
    """Raise DriverMismatch unless the output shows the configured protocol ran."""
    out = stdout.splitlines()
    err = (stderr or "").splitlines()
    results = sum(1 for l in out if _SCHED.match(l))
    fixed = any(_FIXED.match(l) for l in out)
    if not results and not fixed:
        return
    announced = [_announcement(l) for l in out if l.startswith("PROTOCOL ")]
    if not announced:
        raise DriverMismatch("the WACO driver did not announce a protocol: rebuild the binaries")
    if announced[0][0] != protocol:
        raise DriverMismatch(f"the WACO driver ran protocol {announced[0][0]!r}; the config asks for {protocol!r}")
    if announced[0][1] != str(HARNESS_VERSION):
        raise DriverMismatch(f"the WACO driver is harness version {announced[0][1] or 'unknown'!r}; "
                             f"this executor needs {HARNESS_VERSION}: rebuild the binaries")
    if any(l.startswith("CHECK_PERTURB") for l in out):
        raise DriverMismatch("WACO_CHECK_PERTURB is set (a negative control); refusing to record")
    if protocol == "checked":
        if fixed and "CHECK fixedcsr ok" not in "\n".join(err):
            raise DriverMismatch("FixedCSR was timed without its output check")
        checks = sum(1 for l in err if _CHECK_OK.match(l))
        if results > checks:
            raise DriverMismatch(f"{results} schedules timed but {checks} passed the output check")
