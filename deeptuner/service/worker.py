"""The measurement worker: times the requests in one timing host's queue.

    python -m deeptuner.service.worker --root R --host H --build WACO_HOME --stage LOCAL_DIR

Standard library only, plus the host's WACO build and the toolchain it pinned. The worker never opens the
measurement DB: it writes its own files (register.json, status, claims, event logs, commit records) and the
learner verifies and ingests them. One worker per host serves one run at a time and claims its requests in
sequence order, one at a time. The heartbeat means healthy, not alive: it stops when the main loop is more
than 60 s past its own deadline. With --guard, a driver process judged contended is discarded and run again;
when the guard gives up, the worker commits what the attempt decided and exits.

Exit status: 0 idle for --idle-exit-s; 3 the build changed; 4 wedged (a kill did not take);
5 the contention guard gave up.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import shlex
import shutil
import signal
import sys
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from ..utils.measurement_context import (MeasurementContext, build_id_from_info, file_sha256, library_paths,
                                         short_host, toolchain_path)
from ..waco import driver as drv
from . import layout, records

HEALTH_SLACK_S = 60.0
KILL_WAIT_S = 30.0
MACHINE_SHA256 = file_sha256(drv.__file__)

_COMMON_FILES = ("executables/BUILD_INFO.json", "code_generator/taco/build/bin/taco",
                 "code_generator/taco/build/lib/libtaco.so", "code_generator/include/sddmm_patch.py")


def _wall() -> str:
    return datetime.now().astimezone().isoformat()


def _log(msg: str) -> None:
    print(f"{_wall()} worker: {msg}", file=sys.stderr, flush=True)


def _copy_hashed(src: str, dst: str) -> Tuple[str, int]:
    """Copy src to dst (via a temp name), hashing as it copies; returns (sha256, bytes)."""
    import hashlib
    h = hashlib.sha256()
    n = 0
    tmp = dst + f".part{os.getpid()}"
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        for block in iter(lambda: fi.read(1 << 20), b""):
            h.update(block)
            fo.write(block)
            n += len(block)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, dst)
    return h.hexdigest(), n


def read_build_info(build: str) -> Dict[str, Any]:
    """BUILD_INFO.json of a build tree, refused if built on another host: NUMCORE and -march=native are compiled in."""
    path = os.path.join(build, "executables", "BUILD_INFO.json")
    with open(path) as f:
        info = json.load(f)
    if info.get("host") != short_host():
        raise RuntimeError(f"{path}: built on {info.get('host')}; this is {short_host()}. "
                           f"Build the binaries on the host that times them.")
    if not info.get("platform_class"):
        raise RuntimeError(f"{path} has no platform_class: rebuild with --platform CLASS")
    return info


def contexts_for(info: Dict[str, Any], programs: List[str]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{program: {protocol version: context}} for every protocol and budget rule the build serves."""
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for program in programs:
        out[program] = {}
        for protocol in drv.PROTOCOLS:
            for rule in drv.BUDGET_RULES:
                if rule == "work" and protocol != "checked":
                    continue
                ctx = MeasurementContext(platform=str(info["platform_class"]), host=short_host(),
                                         numcore=int(info["numcore"]),
                                         build_id=build_id_from_info(info, program),
                                         protocol=drv.protocol_version(protocol, rule))
                out[program][ctx.protocol] = {k: v for k, v in ctx.as_dict().items()
                                              if k not in ("evidence_type", "experiment")}
    return out


def stage_build(build: str, stage: str, programs: List[str]) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Stage the build on local disk, its binaries and taco checked against BUILD_INFO.json's hashes."""
    info = read_build_info(build)
    if not info.get("libtaco_sha256"):
        raise RuntimeError(f"{build}: BUILD_INFO.json has no libtaco_sha256 (built before taco's RPATH was "
                           f"relative, so a staged taco would load the tree's library): rebuild")
    home = os.path.join(stage, "build-" + records.sha256_hex(json.dumps(info, sort_keys=True).encode())[:16])
    want = {f"executables/{p}": info["binaries"][p] for p in programs}
    want["code_generator/taco/build/bin/taco"] = info["taco_sha256"]
    want["code_generator/taco/build/lib/libtaco.so"] = info["libtaco_sha256"]
    hashes: Dict[str, Any] = {}
    for rel in list(want) + [f for f in _COMMON_FILES if f not in want]:
        src = os.path.join(build, rel)
        dst = os.path.join(home, rel)
        os.makedirs(os.path.dirname(dst), mode=0o700, exist_ok=True)
        digest, _ = _copy_hashed(src, dst)
        if rel in want and digest != want[rel]:
            raise RuntimeError(f"{src}: sha256 {digest[:12]} differs from BUILD_INFO.json's {want[rel][:12]}")
        os.chmod(dst, os.stat(src).st_mode & 0o700)
        hashes[rel] = digest
    lib = library_paths(os.path.join(home, "code_generator/taco/build/bin/taco")).get("libtaco.so")
    if lib is not None and not os.path.realpath(lib).startswith(os.path.realpath(home) + os.sep):
        raise RuntimeError(f"the staged taco loads libtaco.so from {lib}, not from the stage: rebuild")
    return home, info, hashes


class InputCache:
    """Inputs on local disk, named by sha256, within a byte budget (least recently used first out)."""

    def __init__(self, root: str, budget_bytes: int):
        self.root = root
        self.budget = budget_bytes
        os.makedirs(root, mode=0o700, exist_ok=True)

    def get(self, src: str, key: str, name: str) -> Tuple[Optional[str], str]:
        """(local path, sha256) for src; path None when its sha256 is not key."""
        d = os.path.join(self.root, key)
        dst = os.path.join(d, os.path.basename(name))
        ok = dst + ".ok"
        if os.path.exists(ok) and os.path.exists(dst):
            os.utime(ok)
            return dst, key
        os.makedirs(d, mode=0o700, exist_ok=True)
        digest, size = _copy_hashed(src, dst)
        if digest != key:
            shutil.rmtree(d, ignore_errors=True)
            return None, digest
        open(ok, "w").close()
        self._evict(keep=d)
        return dst, digest

    def _evict(self, keep: str) -> None:
        entries = []
        total = 0
        for k in os.listdir(self.root):
            d = os.path.join(self.root, k)
            size = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
            ok = [f for f in os.listdir(d) if f.endswith(".ok")]
            mtime = os.path.getmtime(os.path.join(d, ok[0])) if ok else 0
            entries.append((mtime, d, size))
            total += size
        for _mtime, d, size in sorted(entries):
            if total <= self.budget:
                break
            if d != keep:
                shutil.rmtree(d, ignore_errors=True)
                total -= size


class Journal:
    """One attempt's events: appended to a local file, fsynced at the flush points, shipped to the shared log."""

    def __init__(self, local: str, remote: str):
        self.local = local
        self.remote = remote
        self.n = 0
        self.f = open(local, "ab")
        self.lock = threading.Lock()

    @classmethod
    def resume(cls, local: str, remote: str) -> "Journal":
        j = cls(local, remote)
        events, _ = records.parse_log(open(local, "rb").read())
        j.n = len(events)
        return j

    def add(self, event: Dict[str, Any], flush: bool = False) -> None:
        with self.lock:
            self.f.write(records.log_line(self.n, event))
            self.n += 1
            if flush:
                self.f.flush()
                os.fsync(self.f.fileno())

    def flush(self) -> None:
        with self.lock:
            self.f.flush()
            os.fsync(self.f.fileno())

    def close(self) -> None:
        with self.lock:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()


class Shipper(threading.Thread):
    """Copies journals to the shared filesystem between kernels; an NFS stall blocks it, never the watchdog."""

    def __init__(self, on_trouble):
        super().__init__(daemon=True, name="shipper")
        self.allowed = threading.Event()
        self.allowed.set()
        self.work = threading.Event()
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.files: Dict[str, Tuple[str, int]] = {}   # local -> (remote, bytes shipped)
        self.on_trouble = on_trouble
        self.idle = threading.Event()
        self.idle.set()

    def add(self, local: str, remote: str, shipped: int = 0) -> None:
        with self.lock:
            self.files.setdefault(local, (remote, shipped))
        self.kick()

    def kick(self) -> None:
        self.idle.clear()
        self.work.set()

    def drain(self, local: Optional[str] = None, timeout: Optional[float] = None) -> bool:
        """Ship everything now (or one file), ignoring the gate; True when done."""
        t0 = time.monotonic()
        while True:
            pending = self._pending(local)
            if not pending:
                return True
            for loc in pending:
                if not self._ship(loc):
                    time.sleep(1.0)
            if timeout is not None and time.monotonic() - t0 > timeout:
                return not self._pending(local)

    def _pending(self, local: Optional[str]) -> List[str]:
        with self.lock:
            items = [(k, v) for k, v in self.files.items() if local is None or k == local]
        return [k for k, (_r, done) in items if os.path.getsize(k) > done]

    def _ship(self, local: str) -> bool:
        with self.lock:
            remote, done = self.files[local]
        try:
            with open(local, "rb") as f:
                f.seek(done)
                data = f.read()
            if not data:
                return True
            fd = os.open(remote, os.O_WRONLY | os.O_CREAT, 0o600)
            try:
                records.write_all(fd, data, offset=done)
            finally:
                os.close(fd)
        except OSError as e:
            self.on_trouble(e)
            return False
        with self.lock:
            self.files[local] = (remote, done + len(data))
        self.on_trouble(None)
        return True

    def forget(self, local: str) -> None:
        with self.lock:
            self.files.pop(local, None)

    def run(self) -> None:
        backoff = 1.0
        while not self.stop.is_set():
            self.work.wait(1.0)
            if not self.allowed.is_set():
                continue
            self.work.clear()
            pending = self._pending(None)
            ok = all(self._ship(loc) for loc in pending)
            if not ok:
                self.work.set()
                time.sleep(backoff)
                backoff = min(backoff * 2, 60.0)
            else:
                backoff = 1.0
                if not self._pending(None):
                    self.idle.set()


class Worker:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.q = layout.HostQueue(a.root, a.host).make()
        self.stage = a.stage
        self.data = a.data
        for d in (self.stage, os.path.join(self.stage, "journal"), os.path.join(self.stage, "work")):
            os.makedirs(d, mode=0o700, exist_ok=True)
        self.session = f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}"
        self.lock = threading.Lock()
        self.fields: Dict[str, Any] = {"state": "starting", "run": None, "seq": None, "attempt": None,
                                       "schedule": None, "done": {}}
        self.counter = 0
        self.offset_s: Optional[float] = None
        self.expect_by = time.monotonic() + 3600
        self.chunk: Optional[drv.Chunk] = None
        self.killed_t: Optional[float] = None
        self.wedged = False
        self.gave_up = False
        self.passed: Dict[str, int] = {}
        self.beat_now = threading.Event()
        self.stopping = threading.Event()
        self.trouble: Optional[str] = None
        self.handled: Dict[str, int] = {}
        self.finished: set = set()
        self.served: Optional[str] = None
        self.learner_seen: Dict[str, Tuple[int, float]] = {}
        self.kill_at = self._kill_hook()
        self.guard = None
        self.shipper = Shipper(self._ship_trouble)
        self.status_file: Optional[records.StatusFile] = None

    def _kill_hook(self) -> set:
        """Test hook: DEEPTUNER_WORKER_TEST_KILL_AT=<run>:<seq>:<position>[,...] SIGKILLs the worker at that BEGIN."""
        out = set()
        for item in filter(None, os.environ.get("DEEPTUNER_WORKER_TEST_KILL_AT", "").split(",")):
            run, seq, pos = item.rsplit(":", 2)
            out.add((run, int(seq), int(pos)))
        return out

    def take_lock(self) -> None:
        self.lock_fd = os.open(os.path.join(self.stage, "worker.lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(f"another worker holds {self.stage}/worker.lock") from None

    def recover_journal(self) -> None:
        """Ship an earlier session's journal so a dead attempt's log is complete, and kill its orphaned drivers."""
        jroot = os.path.join(self.stage, "journal")
        for run in sorted(os.listdir(jroot)):
            rq = self.q.run(run)
            for name in sorted(os.listdir(os.path.join(jroot, run))):
                if not name.endswith(".jsonl"):
                    continue
                local = os.path.join(jroot, run, name)
                seq = int(name.split(".")[0])
                self.handled[run] = max(self.handled.get(run, -1), seq)
                self.passed[run] = self.handled[run]
                events, _ = records.parse_log(open(local, "rb").read())
                spawns = [e for e in events if e.get("ev") == "spawn"]
                ended = any(e.get("ev") == "end" for e in events)
                if spawns and not ended:
                    self._reap(spawns[-1].get("pid"), spawns[-1].get("driver"))
                if os.path.exists(local + ".closed"):
                    continue
                try:
                    shipped = len(records.read_fresh(rq.log(seq)))
                except FileNotFoundError:
                    shipped = 0
                self.shipper.add(local, rq.log(seq), shipped)
                self.shipper.drain(local)
                open(local + ".closed", "w").close()
                _log(f"shipped the journal of {run} seq {seq} from an earlier session")

    @staticmethod
    def _reap(pid: Optional[int], driver: Optional[str]) -> None:
        if not pid or not driver:
            return
        try:
            exe = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            return
        if os.path.realpath(exe) == os.path.realpath(driver):
            try:
                os.killpg(pid, signal.SIGKILL)
                _log(f"killed the orphaned driver {pid} of an earlier session")
            except OSError:
                pass

    def start(self) -> None:
        a = self.a
        self.take_lock()
        if a.worker_cpus:
            os.sched_setaffinity(0, _cpus(a.worker_cpus))
        self.shipper.start()
        self.recover_journal()
        self.programs = a.programs or sorted(read_build_info(a.build)["binaries"])
        self.home, self.info, self.hashes = stage_build(a.build, self.stage, self.programs)
        self.driver_path = toolchain_path(self.info, os.environ.get("PATH", ""))
        self.contexts = contexts_for(self.info, self.programs)
        self.inputs = InputCache(os.path.join(self.stage, "inputs"), int(a.input_cache_gb * 2 ** 30))
        if a.guard:
            self.guard = _load_guard(a.hostguard, a.guard, self._guard_log, _overrides(a.guard_override))
        reg = {
            "schema": layout.SCHEMA_REGISTER, "worker": a.host, "session": self.session,
            "host": short_host(), "pid": os.getpid(), "started_at": _wall(),
            "contexts": self.contexts, "build_info": self.info,
            "build_info_sha256": file_sha256(os.path.join(a.build, "executables", "BUILD_INFO.json")),
            "staged": {"files": self.hashes,
                       "libraries": {p: library_paths(os.path.join(self.home, p)) for p in
                                     ["code_generator/taco/build/bin/taco"] + [f"executables/{x}" for x in self.programs]}},
            "mount": _mount_line(self.q.root), "python": sys.version.split()[0],
            "machine_version": drv.MACHINE_VERSION, "machine_sha256": MACHINE_SHA256,
            "cores": {"driver_prefix": a.driver_prefix, "worker": a.worker_cpus,
                      "affinity": sorted(os.sched_getaffinity(0))},
            "guard": self.guard.config() if self.guard is not None else None,
            "timings": {"heartbeat_s": a.heartbeat_s, "poll_s": a.poll_s, "idle_poll_s": a.idle_poll_s,
                        "idle_exit_s": a.idle_exit_s, "learner_silence_s": a.learner_silence_s},
        }
        records.publish(self.q.register, reg, self.q.tmp)
        self.status_file = records.StatusFile(self.q.status)
        threading.Thread(target=self._heartbeat, daemon=True, name="heartbeat").start()
        self.set(state="idle")
        _log(f"session {self.session} registered: programs {self.programs}, staged at {self.home}")

    def set(self, **kw) -> None:
        with self.lock:
            self.fields.update(kw)
        self.beat_now.set()

    def _due(self) -> float:
        ch = self.chunk
        if ch is not None and ch.p is not None:
            dl = ch.deadline()
            if dl is not None:
                return dl
            return (self.killed_t or time.monotonic()) + KILL_WAIT_S
        return self.expect_by

    def healthy(self) -> bool:
        return not self.wedged and time.monotonic() <= self._due() + HEALTH_SLACK_S

    def _heartbeat(self) -> None:
        while not self.stopping.is_set():
            self.beat_now.wait(self.a.heartbeat_s)
            self.beat_now.clear()
            if not self.healthy():
                continue
            self.counter += 1
            self.write_status()

    def write_status(self) -> None:
        with self.lock:
            f = dict(self.fields)
            f["done"] = dict(f["done"])
            f["passed"] = dict(self.passed)
        try:
            free = shutil.disk_usage(self.q.root).free / 2 ** 30
        except OSError:
            free = None
        body = {"schema": layout.SCHEMA_WORKER_STATUS, "worker": self.a.host, "session": self.session,
                "counter": self.counter, **f, "free_gb": round(free, 2) if free is not None else None,
                "offset_s": self.offset_s, "trouble": self.trouble, "wall": _wall()}
        try:
            t = time.time()
            _rec, mtime = self.status_file.write(body)
            self.offset_s = round(mtime - t, 3)
        except OSError as e:
            self.trouble = f"status write: {e}"

    def _ship_trouble(self, e: Optional[OSError]) -> None:
        self.trouble = None if e is None else f"shipping: {e}"

    def _guard_log(self, line: str) -> None:
        _log(line)

    def serve(self) -> int:
        a = self.a
        idle_since = time.monotonic()
        while not self.stopping.is_set():
            self.expect_by = time.monotonic() + max(a.poll_s, a.idle_poll_s) + 600
            if self._build_changed():
                self.set(state="draining")
                _log("the build changed under the worker: draining and exiting")
                return 3
            if self.served is None:
                self.served = self._discover()
                if self.served is None:
                    if time.monotonic() - idle_since > a.idle_exit_s:
                        _log(f"idle {a.idle_exit_s:g} s: exiting")
                        return 0
                    time.sleep(a.idle_poll_s)
                    continue
                _log(f"serving run {self.served}")
                self.set(run=self.served)
            rq = self.q.run(self.served)
            sub = records.read_status(rq.submitted, layout.SCHEMA_SUBMITTED)
            if sub is None:
                time.sleep(a.poll_s)
                continue
            if sub.get("state") == "closed" or self._learner_silent(rq.name, sub):
                _log(f"run {rq.name} {'closed' if sub.get('state') == 'closed' else 'abandoned: its learner is silent'}")
                self.finished.add(rq.name)
                self.served = None
                self.set(run=None, state="idle")
                idle_since = time.monotonic()
                continue
            seq = self._next_seq(rq.name, sub)
            if seq is None:
                time.sleep(a.poll_s)
                continue
            self.handled[rq.name] = seq
            self._attempt(rq, seq, sub)
            with self.lock:
                self.passed[rq.name] = seq
            if self.wedged:
                return 4
            if self.gave_up:
                return 5
            idle_since = time.monotonic()
        return 0

    def _discover(self) -> Optional[str]:
        """The oldest open run whose learner's counter moved since the last look; a new run is listed within 60 s."""
        try:
            names = sorted(os.listdir(self.q.runs_dir))
        except OSError:
            return None
        best = None
        for name in names:
            if name in self.finished:
                continue
            rq = self.q.run(name)
            try:
                run = records.read_record(rq.run_json, layout.SCHEMA_RUN)
            except (FileNotFoundError, records.BadRecord, NotADirectoryError):
                continue
            sub = records.read_status(rq.submitted, layout.SCHEMA_SUBMITTED)
            if sub is None or sub.get("state") == "closed":
                continue
            seen = self.learner_seen.get(name)
            self.learner_seen.setdefault(name, (sub.get("counter"), time.monotonic()))
            if seen is None or seen[0] == sub.get("counter"):
                continue
            if best is None or run.get("created_at", "") < best[0]:
                best = (run.get("created_at", ""), name)
        return best[1] if best else None

    def _learner_silent(self, name: str, sub: Dict[str, Any]) -> bool:
        c = sub.get("counter")
        seen = self.learner_seen.get(name)
        now = time.monotonic()
        if seen is None or seen[0] != c:
            self.learner_seen[name] = (c, now)
            return False
        return now - seen[1] > self.a.learner_silence_s

    def _next_seq(self, run: str, sub: Dict[str, Any]) -> Optional[int]:
        last = self.handled.get(run, -1)
        skip = set(sub.get("cancelled") or []) | set(sub.get("cut") or [])
        seq = last + 1
        while seq <= int(sub.get("highest", -1)):
            if seq not in skip:
                return seq
            self.handled[run] = seq
            with self.lock:
                self.passed[run] = seq
            seq += 1
        return None

    def _build_changed(self) -> bool:
        try:
            with open(os.path.join(self.a.build, "executables", "BUILD_INFO.json")) as f:
                info = json.load(f)
        except (OSError, ValueError):
            return True
        if info != self.info:
            return True
        for p in self.programs:
            rel = f"executables/{p}"
            if file_sha256(os.path.join(self.home, rel)) != self.hashes[rel]:
                return True
        return False

    def _refuse(self, rq: layout.RunQueue, seq: int, req: Optional[Dict[str, Any]], why: str, detail: str) -> None:
        if not records.move(rq.pending(seq), rq.claimed(seq)):
            return
        body = {"schema": layout.SCHEMA_RESULT, "run": rq.name, "seq": seq,
                "request_id": (req or {}).get("request_id"), "attempt": (req or {}).get("attempt"),
                "worker": self._who(), "refused": {"why": why, "detail": detail}, "finished_at": _wall(),
                "machine_version": drv.MACHINE_VERSION, "machine_sha256": MACHINE_SHA256}
        records.publish(rq.result(seq), body, rq.tmp)
        with self.lock:
            self.fields["done"][rq.name] = seq
        self.beat_now.set()
        _log(f"refused {rq.name} seq {seq}: {why}: {detail}")

    def _who(self) -> Dict[str, Any]:
        return {"id": self.a.host, "session": self.session, "host": short_host()}

    def _attempt(self, rq: layout.RunQueue, seq: int, sub: Dict[str, Any]) -> None:
        try:
            req = records.read_record(rq.pending(seq), layout.SCHEMA_REQUEST)
        except FileNotFoundError:
            return      # cancelled before it was reached
        except records.BadRecord as e:
            self._refuse(rq, seq, None, "bad_request", str(e))
            return
        if req.get("run") != rq.name or req.get("seq") != seq:
            self._refuse(rq, seq, req, "bad_request", f"names run {req.get('run')} seq {req.get('seq')}")
            return
        program = req.get("program")
        expect = req.get("expect") or {}
        mine = self.contexts.get(program, {}).get(expect.get("protocol"))
        if mine is None or any(mine.get(k) != expect.get(k) for k in ("platform", "host", "numcore", "build_id", "protocol")):
            self._refuse(rq, seq, req, "context", f"expects {expect}; this worker measures {mine}")
            return
        self.set(state="staging", seq=seq, attempt=req.get("attempt"), schedule=None)
        inp = req["input"]
        local_input, digest = self.inputs.get(os.path.join(self.data, inp["path"]), inp["input_key"], inp["path"])
        if local_input is None:
            self._refuse(rq, seq, req, "input_key", f"{inp['path']} hashes to {digest}, the request says {inp['input_key']}")
            return
        if not records.move(rq.pending(seq), rq.claimed(seq)):
            self.set(state="idle", seq=None, attempt=None)
            return
        claimed_at = _wall()
        jdir = os.path.join(self.stage, "journal", rq.name)
        os.makedirs(jdir, mode=0o700, exist_ok=True)
        local = os.path.join(jdir, layout.seq_name(seq) + ".jsonl")
        if os.path.exists(local):
            os.unlink(local)
        j = Journal(local, rq.log(seq))
        self.shipper.add(local, rq.log(seq))
        j.add({"ev": "claim", "t": time.monotonic(), "wall": claimed_at, "session": self.session,
               "request_id": req.get("request_id"), "attempt": req.get("attempt")})
        j.add({"ev": "stage", "t": time.monotonic(), "wall": _wall(), "input_sha256": digest, "ok": True}, flush=True)
        self.set(state="timing")

        b = req["budget"]
        spec = drv.ChunkSpec(lines=tuple(s["line"] for s in req["schedules"]), protocol=b["protocol"],
                             rule=b["rule"], effective_ms=int(b["effective_ms"]), timeout_sec=float(b["timeout_sec"]))
        driver = os.path.join(self.home, "executables", program)
        env = {**os.environ, "WACO_HOME": self.home, "PATH": self.driver_path, **spec.env()}
        guard_readings: List[Dict[str, Any]] = []
        stop_why: Dict[str, str] = {}
        rejects = {"run": 0, "total": 0}
        kill_at = {p for (r, s_, p) in self.kill_at if r == rq.name and s_ == seq}

        def on_event(kind, **kw):
            ev = {"ev": kind, **kw}
            if kind == "judged":
                if kw.get("ok", True):
                    rejects["run"] = 0
                else:
                    rejects["run"] += 1
                    rejects["total"] += 1
            if kind == "spawn":
                ev["driver"] = driver
                self.killed_t = None
            if kind == "kill":
                self.killed_t = kw.get("t")
            flush = kind in ("spawn", "exit", "kill", "stop", "judged") or (
                kind == "line" and (kw["text"].startswith("BEGIN ") or kw["text"].startswith("Testing Candidate")))
            j.add(ev, flush=flush)
            if kind == "line" and kw["text"].startswith("BEGIN "):
                self.shipper.allowed.set()          # pack and compile: no kernel is checked or timed
                self.shipper.kick()
                pos = int(kw["text"].split()[1])
                with self.lock:
                    self.fields["schedule"] = ch.todo[pos] if pos < len(ch.todo) else None
                if pos in kill_at and ch.processes == 1:
                    self.shipper.drain(local)
                    os.kill(os.getpid(), signal.SIGKILL)
            elif kind == "line" or kind == "spawn":
                self.shipper.allowed.clear()
            elif kind in ("exit", "kill", "stop"):
                self.shipper.allowed.set()

        def before_process():
            self.shipper.allowed.set()
            s = records.read_status(rq.submitted, layout.SCHEMA_SUBMITTED)
            if s is not None and seq in set(s.get("cut") or []):
                stop_why["why"] = "cut"
                return "cut"
            cap = self.a.guard_max_rejects
            if self.guard is not None and cap is not None and rejects["run"] >= cap:
                _log(f"guard: {rq.name} seq {seq}: {rejects['run']} driver processes in a row judged not ok "
                     f"({rejects['total']} in this request): giving up")
                guard_readings.append({"wall": _wall(), "quiet": False, "rejects_in_a_row": rejects["run"]})
                stop_why["why"] = "guard_gave_up"
                return "guard_gave_up"
            if self.guard is not None:
                self.set(state="contended")
                give_up = float((getattr(self.guard, "t", None) or {}).get("give_up_s", 12 * 3600))
                self.expect_by = time.monotonic() + give_up + 3600
                quiet = self.guard.wait_quiet(f"{rq.name} seq {seq}")
                guard_readings.append({"wall": _wall(), "quiet": bool(quiet)})
                self.set(state="timing")
                if not quiet:
                    stop_why["why"] = "guard_gave_up"
                    return "guard_gave_up"
            return None

        unit = self.guard.unit if self.guard is not None else None
        prefix = shlex.split(self.a.driver_prefix) if self.a.driver_prefix else []
        ch = drv.Chunk(spec)
        self.chunk = ch
        t0 = time.monotonic()
        error = None
        try:
            drv.run_chunk(spec, [driver, local_input], env, workdir_root=os.path.join(self.stage, "work"),
                          on_event=on_event, before_process=before_process, unit=unit,
                          kill_wait_s=KILL_WAIT_S, chunk=ch, prefix=prefix)
        except (drv.DriverMismatch, drv.OutOfStep) as e:
            error = f"{type(e).__name__}: {e}"
        except drv.KillNotTaking as e:
            j.add({"ev": "end", "t": time.monotonic(), "wall": _wall(), "why": "wedged", "detail": str(e)}, flush=True)
            self.wedged = True
            self.chunk = None
            _log(f"wedged: {e}")
            return
        finally:
            self.chunk = None
        stopped = not ch.done and error is None
        gave_up = stopped and stop_why.get("why") == "guard_gave_up"
        j.add({"ev": "end", "t": time.monotonic(), "wall": _wall(),
               "why": "stop" if stopped else ("mismatch" if error else "done")}, flush=True)
        j.close()
        self.expect_by = time.monotonic() + 600
        self.shipper.allowed.set()
        self.shipper.drain(local)
        log_bytes = records.read_fresh(rq.log(seq))
        events, consumed = records.parse_log(log_bytes)
        if stopped and not gave_up:
            open(local + ".closed", "w").close()
            self.shipper.forget(local)
            self.set(state="idle", seq=None, attempt=None, schedule=None)
            _log(f"abandoned {rq.name} seq {seq}: cut by the learner")
            return
        body = {"schema": layout.SCHEMA_RESULT, "run": rq.name, "seq": seq,
                "request_id": req.get("request_id"), "attempt": req.get("attempt"),
                "worker": self._who(), "context": mine,
                "context_sha256": records.sha256_hex(records.canonical(mine)),
                "input": {"input_key": inp["input_key"], "sha256": digest, "ok": True},
                "log": {"path": os.path.relpath(rq.log(seq), rq.base), "bytes": consumed,
                        "sha256": records.sha256_hex(log_bytes[:consumed]), "events": len(events)},
                "outcomes": ([o.as_dict() if o is not None else None for o in ch.outcomes] if gave_up
                             else [o.as_dict() for o in ch.results()]),
                "stopped": "guard_gave_up" if gave_up else None, "baseline_ms": ch.baseline,
                "processes": ch.processes, "wall_s": round(time.monotonic() - t0, 3),
                "guard": guard_readings, "claimed_at": claimed_at, "finished_at": _wall(),
                "error": error, "machine_version": drv.MACHINE_VERSION, "machine_sha256": MACHINE_SHA256}
        records.publish(rq.result(seq), body, rq.tmp)
        open(local + ".closed", "w").close()
        self.shipper.forget(local)
        with self.lock:
            self.fields["done"][rq.name] = seq
        if gave_up:
            self.gave_up = True
            self.trouble = "the contention guard gave up: the host stayed busy"
            _log(f"{rq.name} seq {seq}: the contention guard gave up; committed what was decided, exiting")
        self.set(state="idle", seq=None, attempt=None, schedule=None)

    def stop(self) -> None:
        self.stopping.set()
        self.shipper.drain(timeout=60)
        if self.status_file is not None:
            self.set(state="stopped")
            self.counter += 1
            self.write_status()


def _cpus(spec: str) -> set:
    out = set()
    for part in str(spec).split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.update(range(int(lo), int(hi) + 1))
        elif part.strip():
            out.add(int(part))
    return out


def _mount_line(path: str) -> Optional[str]:
    """The /proc/mounts line of the filesystem holding path."""
    try:
        best = None
        real = os.path.realpath(path)
        for line in open("/proc/mounts"):
            mnt = line.split()[1]
            if real == mnt or real.startswith(mnt.rstrip("/") + "/"):
                if best is None or len(mnt) > len(best.split()[1]):
                    best = line.strip()
        return best
    except OSError:
        return None


def _overrides(items: List[str]) -> Dict[str, float]:
    """KEY=VALUE pairs as floats; malformed ones are refused."""
    out: Dict[str, float] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        try:
            out[key.strip()] = float(value)
        except ValueError:
            sep = ""
        if not sep or not key.strip():
            raise SystemExit(f"--guard-override {item!r}: expected KEY=NUMBER")
    return out


def _load_guard(path: str, kind: str, log, overrides: Optional[Dict[str, float]] = None):
    import importlib.util
    spec = importlib.util.spec_from_file_location("hostguard", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    known = set((getattr(mod, "COMMON", None) or {})) | set((getattr(mod, "THRESHOLDS", {}) or {}).get(kind, {}))
    unknown = sorted(set(overrides or {}) - known)
    if unknown:
        raise SystemExit(f"--guard-override: {unknown} are not thresholds of guard kind {kind!r}; known: {sorted(known)}")
    if overrides:
        return mod.Guard(kind, root=os.getpid(), log=log, overrides=dict(overrides))
    return mod.Guard(kind, root=os.getpid(), log=log)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m deeptuner.service.worker", description=__doc__.split("\n\n")[0])
    p.add_argument("--root", default=os.path.join(os.environ.get("DEEPTUNER_DATA", ""), "service"),
                   help="the service root on the shared filesystem (default: $DEEPTUNER_DATA/service)")
    p.add_argument("--host", default=short_host(), help="the timing host's queue name (default: this host)")
    p.add_argument("--build", default=os.environ.get("WACO_HOME"), help="this host's WACO build (default: $WACO_HOME)")
    p.add_argument("--data", default=os.environ.get("DEEPTUNER_DATA"), help="where request input paths are rooted")
    p.add_argument("--stage", required=True, help="a directory on local disk for the staged build, inputs and journal")
    p.add_argument("--programs", type=lambda s: [x for x in s.split(",") if x], default=None)
    p.add_argument("--driver-prefix", default="", help="command prefix for each driver process, e.g. "
                                                       "'numactl --physcpubind=0-7 --membind=0'")
    p.add_argument("--worker-cpus", default="", help="pin the worker itself to these CPUs")
    p.add_argument("--input-cache-gb", type=float, default=20.0)
    p.add_argument("--heartbeat-s", type=float, default=30.0)
    p.add_argument("--poll-s", type=float, default=1.0)
    p.add_argument("--idle-poll-s", type=float, default=30.0)
    p.add_argument("--idle-exit-s", type=float, default=1800.0)
    p.add_argument("--learner-silence-s", type=float, default=1800.0)
    p.add_argument("--guard", choices=("cpu-timed",), default=None, help="pause and judge each driver process "
                                                                         "with the host's contention guard (hostguard.py)")
    p.add_argument("--hostguard", default=None, help="path to hostguard.py (with --guard)")
    p.add_argument("--guard-override", action="append", default=[], metavar="KEY=VALUE",
                   help="a threshold of the guard's kind to replace (repeatable), e.g. unit_mean=2.0; an unknown "
                        "key is refused; recorded in the registration's guard config")
    p.add_argument("--guard-max-rejects", type=int, default=None, metavar="N",
                   help="give up a request (as when the guard gives up: commit what was decided and exit) after N "
                        "driver processes in a row judged not ok; default no cap")
    a = p.parse_args(argv)
    for k in ("root", "build", "data"):
        if not getattr(a, k):
            p.error(f"--{k} is needed (or its environment variable)")
    if a.guard and not a.hostguard:
        p.error("--guard needs --hostguard")
    return a


def main(argv: Optional[List[str]] = None) -> int:
    a = parse_args(argv)
    os.umask(0o077)
    w = Worker(a)
    signal.signal(signal.SIGTERM, lambda *_: w.stopping.set())
    w.start()
    try:
        rc = w.serve()
    finally:
        w.stop()
    return rc


if __name__ == "__main__":
    sys.exit(main())
