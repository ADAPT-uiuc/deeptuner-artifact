"""The learner's side of the service: submits requests, watches the worker, verifies and ingests what it ships."""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..utils.execution_db import NON_BLOCKING_REASONS as NON_BLOCKING
from ..utils.interrupts import MeasurerUnavailable
from ..utils.measurement_context import file_sha256, short_host
from ..waco import driver as drv
from . import layout, records

MACHINE_SHA256 = file_sha256(drv.__file__)
KEEP_LISTED = 256


class NoLiveWorker(MeasurerUnavailable):
    """No worker heartbeat for no_worker_s: the run stops at its last checkpoint, to be resumed."""


def _refused(msg: str) -> Exception:
    from ..utils.execution_db import ServiceRefused
    return ServiceRefused(msg)


def _wall() -> str:
    return datetime.now().astimezone().isoformat()


@dataclasses.dataclass
class Request:
    """One unit of work: one input and at most a chunk of schedules, across its attempts."""
    request_id: str
    content_key: str
    system: str
    program: str
    input_name: str
    input_path: str
    input_rel: str
    input_key: str
    input_bytes: int
    schedules: List[Dict[str, Any]]          # {index, schedule, line, lineage}
    budget: Dict[str, Any]
    record: Optional[Dict[str, Any]]
    outcomes: List[Optional[Dict[str, Any]]] = dataclasses.field(default_factory=list)
    baseline_ms: Optional[float] = None
    processes: int = 0
    wall_s: float = 0.0
    attempt: int = 0
    seq: Optional[int] = None
    consumed: bool = False
    state: str = "open"
    inherited: bool = False                  # rebuilt from the DB by a restarted learner

    def __post_init__(self):
        if not self.outcomes:
            self.outcomes = [None] * len(self.schedules)

    @property
    def done(self) -> bool:
        return all(o is not None for o in self.outcomes)

    def todo(self) -> List[int]:
        return [i for i, o in enumerate(self.outcomes) if o is None]


@dataclasses.dataclass
class Attempt:
    request: Request
    seq: int
    attempt: int
    positions: List[int]
    body: Dict[str, Any]
    session: str
    claimed_by: Optional[str] = None         # worker session seen holding it
    t_submit: float = 0.0
    cut_consumed: int = 0                    # log bytes a cut read
    late_seen: bool = False


def content_key(system: str, program: str, input_key: str, context_sha: str, lines: List[str],
                budget: Dict[str, Any]) -> str:
    return records.sha256_hex(records.canonical({"system": system, "program": program, "input_key": input_key,
                                                 "context": context_sha, "lines": lines, "budget": budget}))


class ServiceClient:
    def __init__(self, root: str, host: str, run: str, db, *, data_root: str, system: str,
                 poll_s: float = 1.0, idle_poll_s: float = 30.0, heartbeat_s: float = 30.0,
                 silence_s: float = 300.0, stall_s: float = 10.0, no_worker_s: float = 1800.0,
                 max_attempts: int = 2, max_outstanding: int = 4000, min_free_gb: float = 10.0,
                 experiment: str = "", log: Callable[[str], None] = print):
        self.hq = layout.HostQueue(root, host)
        self.rq = self.hq.run(run)
        self.run = run
        self.db = db
        self.data_root = os.path.abspath(data_root)
        self.system = system
        self.poll_s, self.idle_poll_s, self.heartbeat_s = poll_s, idle_poll_s, heartbeat_s
        self.silence_s, self.stall_s, self.no_worker_s = silence_s, stall_s, no_worker_s
        self.max_attempts, self.max_outstanding, self.min_free_gb = max_attempts, max_outstanding, min_free_gb
        self.experiment = experiment
        self.log = log
        self.session = f"{short_host()}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.lock = threading.RLock()
        self.counter = 0
        self.highest = -1
        self.next_seq = 0
        self.next_request = 0
        self.cut: List[int] = []
        self.cancelled: List[int] = []
        self.state = "open"
        self.outstanding: Dict[int, Attempt] = {}
        self.requests: Dict[str, Request] = {}
        self.by_key: Dict[str, List[Request]] = {}
        self.pinned: Optional[Dict[str, Any]] = None
        self.pinned_sha: Optional[str] = None
        self.register: Optional[Dict[str, Any]] = None
        self.worker_session: Optional[str] = None
        self.last_status: Optional[Dict[str, Any]] = None
        self.last_counter: Optional[Tuple[str, int]] = None
        self.last_change = time.monotonic()
        self.last_alive = time.monotonic()
        self.inherited: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.stats = {"submitted": 0, "ingested": 0, "cut": 0, "stopped": 0, "late": 0, "dispatched": 0, "dispatch_hits": 0,
                      "inherited_hits": 0,
                      "dispatch_misses": 0, "cancelled": 0, "stalls": 0, "worker_sessions": 0,
                      "latency_claim_s": [], "latency_ingest_s": []}
        self._stop = threading.Event()
        self._sub: Optional[records.StatusFile] = None
        self._input_keys: Dict[str, Tuple[int, int, str]] = {}
        self.cut_attempts: Dict[int, Attempt] = {}

    def open(self, program: str, protocol: str) -> Dict[str, Any]:
        """Pin the worker's registered context, publish the run, start the heartbeat, reconcile an earlier session."""
        try:
            reg = records.read_record(self.hq.register, layout.SCHEMA_REGISTER)
        except FileNotFoundError:
            raise NoLiveWorker(f"no worker has registered at {self.hq.register}") from None
        self._accept_registration(reg)
        ctx = (reg.get("contexts") or {}).get(program, {}).get(protocol)
        if ctx is None:
            raise _refused(f"the worker on {self.hq.host} does not serve {program} under {protocol}")
        self.db.service_pin(program, protocol, self.hq.host, ctx, self.run)
        self.pinned = ctx
        self.pinned_sha = records.sha256_hex(records.canonical(ctx))
        self.program, self.protocol = program, protocol
        reqs, atts = self.db.service_rows(self.run)
        fresh = not os.path.exists(self.rq.run_json)
        if not fresh and not reqs:
            raise _refused(f"{self.rq.run_json} exists but this DB has no request of run {self.run}: "
                           f"another learner's run")
        self.rq.make()
        if fresh:
            records.publish(self.rq.run_json, {
                "schema": layout.SCHEMA_RUN, "run": self.run, "experiment": self.experiment,
                "db_path": os.path.abspath(self.db.db_path), "learner_host": short_host(),
                "learner_session": self.session, "created_at": _wall(), "timing_host": self.hq.host,
                "program": program, "protocol": protocol, "context": ctx, "context_sha256": self.pinned_sha,
            }, self.rq.tmp)
        else:
            self._refuse_live_learner()
        self._sub = records.StatusFile(self.rq.submitted)
        if not fresh:
            self._reconcile(reqs, atts)
        self.write_submitted()
        threading.Thread(target=self._heartbeat, daemon=True, name="learner-heartbeat").start()
        self.log(f"service: run {self.run} on {self.hq.host}, worker session {self.worker_session}, "
                 f"context {ctx}")
        return ctx

    def _accept_registration(self, reg: Dict[str, Any]) -> None:
        if reg.get("machine_sha256") != MACHINE_SHA256 or reg.get("machine_version") != drv.MACHINE_VERSION:
            raise _refused(f"the worker runs driver machine {reg.get('machine_version')} "
                           f"({str(reg.get('machine_sha256'))[:12]}); this learner replays with "
                           f"{drv.MACHINE_VERSION} ({MACHINE_SHA256[:12]}): run both from one commit")
        if self.pinned is not None:
            ctx = (reg.get("contexts") or {}).get(self.program, {}).get(self.protocol)
            if ctx is None or records.sha256_hex(records.canonical(ctx)) != self.pinned_sha:
                raise _refused(f"worker session {reg.get('session')} registered context {ctx}; the run is "
                               f"pinned to {self.pinned}: a new build means a new run with a fresh DB")
        if reg.get("session") != self.worker_session:
            self.stats["worker_sessions"] += 1
        self.register = reg
        self.worker_session = reg.get("session")

    def _refuse_live_learner(self) -> None:
        first = records.read_status(self.rq.submitted, layout.SCHEMA_SUBMITTED)
        if first is None or first.get("state") == "closed":
            return
        time.sleep(2 * self.heartbeat_s + self.poll_s)
        again = records.read_status(self.rq.submitted, layout.SCHEMA_SUBMITTED)
        if again is not None and again.get("counter") != first.get("counter"):
            raise _refused(f"run {self.run} has a live learner session {again.get('learner_session')}")

    def write_submitted(self) -> None:
        with self.lock:
            self.counter += 1
            body = {"schema": layout.SCHEMA_SUBMITTED, "run": self.run, "learner_session": self.session,
                    "counter": self.counter, "highest": self.highest, "cut": self.cut[-KEEP_LISTED:],
                    "cancelled": self.cancelled[-KEEP_LISTED:], "state": self.state, "wall": _wall()}
            self._sub.write(body)

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.heartbeat_s):
            try:
                self.write_submitted()
            except OSError as e:
                self.log(f"service: submitted write failed: {e}")

    def close(self) -> None:
        """Cancel what was never claimed, audit cut attempts for late log lines, mark the run closed."""
        if self._sub is None or self.state == "closed":
            return
        with self.lock:
            for seq, a in sorted(self.outstanding.items()):
                if records.move(self.rq.pending(seq), self.rq.closed(seq)):
                    self._cancelled(a)
            self.state = "closed"
        self.late()
        self._stop.set()
        self.write_submitted()
        self.log(f"service: run {self.run} closed: {self.summary()}")

    def summary(self) -> Dict[str, Any]:
        s = dict(self.stats)
        for k in ("latency_claim_s", "latency_ingest_s"):
            v = sorted(s.pop(k))
            s[k] = {"n": len(v), "median": v[len(v) // 2] if v else None, "max": v[-1] if v else None}
        return s

    def input_key(self, name: str, path: str) -> Tuple[str, int]:
        st = os.stat(path)
        hit = self._input_keys.get(path)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2], st.st_size
        try:
            key = self.db.input_key(name)
        except KeyError:
            key = file_sha256(path)
        self._input_keys[path] = (st.st_size, st.st_mtime_ns, key)
        return key, st.st_size

    def request(self, input_name: str, input_path: str, schedules: List[Dict[str, Any]],
                budget: Dict[str, Any], record: Optional[Dict[str, Any]], consume: bool = True) -> Request:
        """A request for one chunk, reusing an open one of the same content; consume=False only submits ahead."""
        if record is not None:
            from ..utils.execution_db import check_lineage
            for s in schedules:
                check_lineage(s.get("lineage"))
        real = os.path.abspath(input_path)
        if not real.startswith(self.data_root + os.sep):
            real = os.path.realpath(input_path)
        if not real.startswith(self.data_root + os.sep):
            raise _refused(f"{input_path} is not under the data root {self.data_root}: the worker cannot read it")
        key, size = self.input_key(input_name, input_path)
        ck = content_key(self.system, self.program, key, self.pinned_sha, [s["line"] for s in schedules], budget)
        with self.lock:
            for r in self.by_key.get(ck, []):
                if not r.consumed and r.state != "cancelled" and consume:
                    r.consumed = True
                    self.stats["dispatch_hits"] += 1
                    return r
            if consume and record is not None and self.stats["dispatched"]:
                self.stats["dispatch_misses"] += 1
            rid = f"{self.run}/r{self.next_request}"
            self.next_request += 1
            r = Request(rid, ck, self.system, self.program, input_name, input_path,
                        os.path.relpath(real, self.data_root), key, size, schedules, budget, record,
                        consumed=consume)
            if not consume:
                self.stats["dispatched"] += 1
            self.requests[rid] = r
            self.by_key.setdefault(ck, []).append(r)
            self._submit(r, r.todo(), new=True)
        return r

    def _submit(self, r: Request, positions: List[int], new: bool, attempt: Optional[int] = None) -> Attempt:
        if new:
            self._backpressure()    # a resubmission replaces an outstanding attempt
        with self.lock:
            seq = self.next_seq
            self.next_seq += 1
            r.attempt = attempt if attempt is not None else r.attempt + 1
            r.seq = seq
            body = {"schema": layout.SCHEMA_REQUEST, "kind": "measure", "run": self.run,
                    "learner_session": self.session, "seq": seq, "request_id": r.request_id,
                    "attempt": r.attempt, "max_attempts": self.max_attempts, "content_key": r.content_key,
                    "system": r.system, "program": r.program, "expect": self.pinned,
                    "input": {"name": r.input_name, "path": r.input_rel, "input_key": r.input_key,
                              "bytes": r.input_bytes},
                    "schedules": [r.schedules[i] for i in positions], "budget": r.budget,
                    "requested_at": _wall()}
            records.publish(self.rq.pending(seq), body, self.rq.tmp)
            req_row = None
            if new:
                req_row = {"request_id": r.request_id, "run": self.run, "content_key": r.content_key,
                           "system": r.system, "program": r.program, "input": r.input_name,
                           "input_key": r.input_key, "schedules": len(r.schedules),
                           "body_json": json.dumps({"schedules": r.schedules, "budget": r.budget, "record": r.record,
                                                    "input_path": r.input_path, "input_rel": r.input_rel,
                                                    "input_bytes": r.input_bytes}),
                           "created_at": _wall(), "state": "open"}
            self.db.service_add(req_row, {"run": self.run, "seq": seq, "request_id": r.request_id,
                                          "attempt": r.attempt, "positions_json": json.dumps(positions),
                                          "learner_session": self.session, "submitted_at": _wall(),
                                          "state": "pending"})
            a = Attempt(r, seq, r.attempt, list(positions), body, self.session, t_submit=time.monotonic())
            self.outstanding[seq] = a
            self.highest = seq
            self.stats["submitted"] += 1
        self.write_submitted()
        return a

    def _backpressure(self) -> None:
        while True:
            with self.lock:
                n = len(self.outstanding)
            free = shutil_free_gb(self.hq.root)
            if n < self.max_outstanding and (free is None or free >= self.min_free_gb):
                return
            self.poll()
            time.sleep(self.poll_s)

    def settle_inherited(self) -> None:
        """Wait out what an earlier session left with the worker, so its outcomes are served, not measured again."""
        while True:
            with self.lock:
                busy = any(a.request.inherited for a in self.outstanding.values())
            if not busy:
                return
            self.poll()
            time.sleep(self.poll_s)

    def wait(self, reqs: List[Request]) -> None:
        while not all(r.done for r in reqs):
            self.poll()
            if all(r.done for r in reqs):
                return
            time.sleep(self.poll_s)

    def poll(self) -> None:
        """One look at the worker's status: ingest what it finished, cut what it lost."""
        t0 = time.monotonic()
        st = records.read_status(self.hq.status, layout.SCHEMA_WORKER_STATUS)
        t1 = time.monotonic()
        with self.lock:
            if t1 - t0 > self.stall_s:
                self.stats["stalls"] += 1
                self.last_change = t1
                return
            if st is not None:
                mark = (st.get("session"), st.get("counter"))
                if mark != self.last_counter:
                    self.last_counter = mark
                    self.last_change = t1
                    if st.get("state") != "stopped":
                        self.last_alive = t1
                if st.get("session") != self.worker_session:
                    self._new_session(st)
                self.last_status = st
            self._progress(st, t1)

    def _new_session(self, st: Dict[str, Any]) -> None:
        try:
            reg = records.read_record(self.hq.register, layout.SCHEMA_REGISTER)
        except (FileNotFoundError, records.BadRecord):
            return
        if reg.get("session") != st.get("session"):
            return
        old = self.worker_session
        self._accept_registration(reg)
        self.log(f"service: worker session {old} -> {self.worker_session}")
        for seq, a in sorted(self.outstanding.items()):
            if a.claimed_by is not None and a.claimed_by != self.worker_session:
                self._lose(a, f"its worker session {a.claimed_by} ended")

    def _progress(self, st: Optional[Dict[str, Any]], now: float) -> None:
        if not self.outstanding:
            return
        if st is not None and st.get("session") == self.worker_session:
            mine = st.get("run") == self.run
            cur = st.get("seq") if mine else None
            done = int((st.get("done") or {}).get(self.run, -1))
            passed = int((st.get("passed") or {}).get(self.run, -1))
            for seq, a in sorted(self.outstanding.items()):
                if cur is not None and seq == cur and st.get("state") in ("timing", "contended") and a.claimed_by is None:
                    a.claimed_by = st.get("session")
                    self.stats["latency_claim_s"].append(round(now - a.t_submit, 3))
                if seq <= done or (seq <= passed and seq != cur) or (cur is not None and seq < cur):
                    self._finish(a)
        silent = now - self.last_change
        if silent > self.silence_s and self.outstanding:
            held = self.last_status.get("seq") if self.last_status and self.last_status.get("run") == self.run else None
            if held is not None and held in self.outstanding:
                self._lose(self.outstanding[held], f"no heartbeat for {silent:.0f} s")
        if now - self.last_alive > self.no_worker_s:
            last = self.last_status or {}
            raise NoLiveWorker(f"no live worker heartbeat on {self.hq.host} for {now - self.last_alive:.0f} s "
                               f"(its last status: {last.get('state')}, {last.get('trouble')})")

    def _finish(self, a: Attempt) -> None:
        """The worker has passed this attempt: ingest its commit record, or cut it if it has none."""
        try:
            rec = records.read_record(self.rq.result(a.seq), layout.SCHEMA_RESULT)
        except FileNotFoundError:
            self._lose(a, "the worker passed it without a commit record")
            return
        except records.BadRecord as e:
            self._quarantine(self.rq.result(a.seq), f"bad commit record: {e}")
            self._lose(a, "its commit record was bad")
            return
        self._ingest(a, rec)

    def _quarantine(self, path: str, why: str) -> None:
        self.log(f"service: quarantined {path}: {why}")
        records.move(path, self.rq.bad(os.path.basename(path) + f".{int(time.time())}"))

    def _replay(self, a: Attempt) -> Tuple[drv.Chunk, Optional[str], int, str]:
        try:
            data = records.read_fresh(self.rq.log(a.seq))
        except FileNotFoundError:
            data = b""
        events, consumed = records.parse_log(data)
        b = a.body["budget"]
        spec = drv.ChunkSpec(lines=tuple(s["line"] for s in a.body["schedules"]), protocol=b["protocol"],
                             rule=b["rule"], effective_ms=int(b["effective_ms"]), timeout_sec=float(b["timeout_sec"]))
        try:
            ch, end = drv.replay(spec, events)
        except drv.ReplayMismatch as e:
            raise drv.DriverMismatch(f"{self.run} seq {a.seq}: the worker's log does not support it: {e}") from None
        return ch, end, consumed, records.sha256_hex(data[:consumed])

    def _ingest(self, a: Attempt, rec: Dict[str, Any]) -> None:
        r = a.request
        if rec.get("run") != self.run or rec.get("seq") != a.seq or rec.get("request_id") != r.request_id \
                or rec.get("attempt") != a.attempt:
            raise _refused(f"{self.rq.result(a.seq)} names {rec.get('request_id')} attempt {rec.get('attempt')}")
        if rec.get("refused"):
            ref = rec["refused"]
            raise _refused(f"the worker refused {r.request_id} ({r.input_name}): {ref.get('why')}: {ref.get('detail')}")
        if rec.get("context_sha256") != self.pinned_sha:
            raise _refused(f"{r.request_id} was measured under {rec.get('context')}; the run is pinned to {self.pinned}")
        if rec.get("machine_sha256") != MACHINE_SHA256:
            raise _refused(f"{r.request_id} was decided by driver machine {str(rec.get('machine_sha256'))[:12]}")
        ch, end, consumed, digest = self._replay(a)
        log = rec.get("log") or {}
        if consumed < int(log.get("bytes", -1)) or records.sha256_hex(
                records.read_fresh(self.rq.log(a.seq))[:int(log["bytes"])]) != log.get("sha256"):
            self._quarantine(self.rq.result(a.seq), "its log is shorter than or differs from what it commits")
            self._lose(a, "its log does not match its commit record")
            return
        if rec.get("error"):
            if end in ("mismatch", "out_of_step"):
                raise drv.DriverMismatch(f"{r.request_id} ({r.input_name}): {rec['error']}")
            raise drv.DriverMismatch(f"{r.request_id}: the worker reports {rec['error']!r}, its log does not")
        stopped = rec.get("stopped")
        if stopped:
            why = next((e.get("why") for e in records.parse_log(records.read_fresh(self.rq.log(a.seq)))[0]
                        if e.get("ev") == "stop"), None)
            if end != "stop" or why != stopped:
                raise drv.DriverMismatch(f"{r.request_id}: the worker reports a stop ({stopped!r}); its log "
                                         f"ends {end!r} ({why!r})")
            derived = [o.as_dict() if o is not None else None for o in ch.outcomes]
        else:
            derived = [o.as_dict() for o in ch.results()]
        if (end != "done" and not stopped) or derived != rec.get("outcomes") or ch.baseline != rec.get("baseline_ms") \
                or ch.processes != rec.get("processes"):
            raise drv.DriverMismatch(f"{r.request_id} ({r.input_name}): replaying the worker's log gives "
                                     f"{[o['status'] for o in derived]}, baseline {ch.baseline}, {ch.processes} "
                                     f"process(es); it reports {[o.get('status') for o in rec.get('outcomes') or []]}, "
                                     f"baseline {rec.get('baseline_ms')}, {rec.get('processes')}")
        decided = {a.positions[k]: o for k, o in enumerate(derived) if o is not None}
        self._record(a, decided, kind="commit", worker_session=(rec.get("worker") or {}).get("session"),
                     log_bytes=consumed, log_sha=digest)
        rest = [a.positions[k] for k, o in enumerate(derived) if o is None]
        if rest:
            self.stats["stopped"] += 1
            self.log(f"service: {r.request_id} seq {a.seq}: the worker stopped ({stopped}) with {len(rest)} "
                     f"schedule(s) not started: resubmitted")
            self._submit(r, rest, new=False, attempt=a.attempt)
        if r.baseline_ms is None and rec.get("baseline_ms") is not None:
            r.baseline_ms = rec["baseline_ms"]
        r.processes += int(rec.get("processes") or 0)
        r.wall_s += float(rec.get("wall_s") or 0.0)
        self.stats["ingested"] += 1
        self.stats["latency_ingest_s"].append(round(time.monotonic() - a.t_submit, 3))

    def _record(self, a: Attempt, decided: Dict[int, Dict[str, Any]], kind: str, worker_session: Optional[str],
                log_bytes: int, log_sha: str, lost: Optional[Dict[int, Dict[str, Any]]] = None) -> None:
        """Write the attempt's outcomes, worker_lost ones on a last cut, in one transaction, then close its files."""
        r = a.request
        allout = dict(decided)
        allout.update(lost or {})
        entries = []
        if r.record is not None:
            for i, o in sorted(allout.items()):
                s = r.schedules[i]
                lineage = dict(s.get("lineage") or {})
                lineage.setdefault("requested_at", a.body.get("requested_at"))
                lineage["arrived_at"] = o.get("arrived_at")
                entries.append({"schedule": s["schedule"], "status": o["status"], "runtime_ms": o.get("runtime_ms"),
                                "detail": o.get("detail", ""), "cost": o.get("cost"), "lineage": lineage,
                                "config": r.record.get("config"), "device": r.record.get("device", "cpu")})
        for i, o in allout.items():
            r.outcomes[i] = o
            if r.inherited:
                self._inherit(r, i, o)
        state = {"commit": "ingested", "cut": "cut"}[kind]
        ok = self.db.service_ingest(
            r.system, r.program, r.input_name, entries,
            {"request_id": r.request_id, "attempt": a.attempt, "run": self.run, "seq": a.seq, "kind": kind,
             "worker_session": worker_session, "log_bytes": log_bytes, "log_sha256": log_sha,
             "outcomes_json": json.dumps({str(i): o for i, o in sorted(allout.items())})},
            attempt_state=state, request_state=("done" if r.done else None))
        if not ok:
            self.log(f"service: {r.request_id} attempt {a.attempt} was ingested already")
        self._close_files(a)

    def _close_files(self, a: Attempt) -> None:
        if not records.move(self.rq.claimed(a.seq), self.rq.closed(a.seq)):
            records.move(self.rq.pending(a.seq), self.rq.closed(a.seq))
        self.db.service_set(self.run, a.seq, closed=True)
        self.outstanding.pop(a.seq, None)

    def _cancelled(self, a: Attempt) -> None:
        self.cancelled.append(a.seq)
        self.db.service_set(self.run, a.seq, "cancelled", closed=True,
                            request_state="cancelled" if a.request.todo() else None)
        a.request.state = "cancelled"
        self.outstanding.pop(a.seq, None)
        self.stats["cancelled"] += 1

    def _lose(self, a: Attempt, why: str) -> bool:
        """The worker is gone: requeue an unclaimed attempt (True); ingest a claimed one if it committed, else cut it."""
        if records.move(self.rq.pending(a.seq), self.rq.closed(a.seq)):
            self._cancelled(a)
            self.log(f"service: {a.request.request_id} seq {a.seq} was never claimed ({why}): resubmitted")
            a.request.state = "open"
            self._submit(a.request, a.request.todo(), new=False, attempt=a.attempt)
            return True
        try:   # a commit may have landed after all
            rec = records.read_record(self.rq.result(a.seq), layout.SCHEMA_RESULT)
        except (FileNotFoundError, records.BadRecord):
            rec = None
        if rec is not None and not rec.get("refused"):
            self._ingest(a, rec)
            return False
        with self.lock:
            self.cut.append(a.seq)
        self.write_submitted()
        ch, end, consumed, digest = self._replay(a)
        decided: Dict[int, Dict[str, Any]] = {}
        for k, o in enumerate(ch.outcomes):
            if o is not None:
                decided[a.positions[k]] = o.as_dict()
        running = ch.running()
        if running is not None:
            decided[a.positions[running]] = drv.ScheduleOutcome(
                "crashed", detail=f"its worker was lost while it ran (attempt {a.attempt}: {why})").as_dict()
        rest = [i for i in a.positions if i not in decided]
        lost = {}
        if rest and a.attempt >= self.max_attempts:
            lost = {i: drv.ScheduleOutcome("worker_lost", detail=f"no outcome after {a.attempt} attempts").as_dict()
                    for i in rest}
        a.cut_consumed = consumed
        self.cut_attempts[a.seq] = a
        self._record(a, decided, kind="cut", worker_session=a.claimed_by, log_bytes=consumed, log_sha=digest,
                     lost=lost)
        self.stats["cut"] += 1
        self.log(f"service: cut {a.request.request_id} seq {a.seq} ({why}): {len(decided)} decided, "
                 f"{len(rest)} {'worker_lost' if lost else 'to the next attempt'}")
        if rest and not lost:
            self._submit(a.request, rest, new=False)
        return False

    def late(self) -> None:
        """Late results of cut attempts (a commit record or log lines past the cut) go to service_late, never used."""
        rows = []
        for seq, a in sorted(self.cut_attempts.items()):
            if a.late_seen:
                continue
            try:
                rec = records.read_record(self.rq.result(seq), layout.SCHEMA_RESULT)
            except (FileNotFoundError, records.BadRecord):
                rec = None
            base = {"run": self.run, "seq": seq, "request_id": a.request.request_id, "attempt": a.attempt}
            if rec is not None and not rec.get("refused"):
                for k, o in enumerate(rec.get("outcomes") or []):
                    rows.append(dict(base, source="commit", schedule_index=a.positions[k], status=o.get("status"),
                                     runtime_ms=o.get("runtime_ms"), detail=o.get("detail")))
            else:
                ch, _end, consumed, _d = self._replay(a)
                if consumed > a.cut_consumed:
                    for k, o in enumerate(ch.outcomes):
                        if o is not None:
                            rows.append(dict(base, source="log", schedule_index=a.positions[k], status=o.status,
                                             runtime_ms=o.runtime_ms, detail=o.detail))
            a.late_seen = True
        if rows:
            self.db.service_late(rows)
            self.stats["late"] += len(rows)

    def _reconcile(self, reqs: Dict[str, Dict[str, Any]], atts: List[Dict[str, Any]]) -> None:
        """Rebuild the run from the DB: earlier unclaimed attempts are cancelled, claimed ones watched and ingested."""
        if atts:
            self.next_seq = max(x["seq"] for x in atts) + 1
            self.highest = self.next_seq - 1
        self.next_request = len(reqs)
        built: Dict[str, Request] = {}
        for rid, row in reqs.items():
            body = json.loads(row["body_json"])
            r = Request(rid, row["content_key"], row["system"], row["program"], row["input"], body["input_path"],
                        body["input_rel"], row["input_key"], body["input_bytes"], body["schedules"], body["budget"],
                        body.get("record"), consumed=True, state=row["state"], inherited=True)
            built[rid] = r
        for x in atts:
            r = built[x["request_id"]]
            if x["ingested"]:
                try:
                    ing = self.db_outcomes(x["seq"])
                except KeyError:
                    ing = {}
                for i, o in ing.items():
                    r.outcomes[int(i)] = o
                    self._inherit(r, int(i), o)
        for x in atts:
            r = built[x["request_id"]]
            positions = json.loads(x["positions_json"])
            if x["state"] == "pending":
                body = {"budget": r.budget, "schedules": [r.schedules[i] for i in positions],
                        "requested_at": x["submitted_at"]}
                a = Attempt(r, x["seq"], x["attempt"], positions, body, x["learner_session"],
                            t_submit=time.monotonic())
                if records.move(self.rq.pending(x["seq"]), self.rq.closed(x["seq"])):
                    self._cancelled(a)
                else:
                    a.claimed_by = self.worker_session
                    self.outstanding[x["seq"]] = a
                    r.attempt, r.seq = x["attempt"], x["seq"]
            elif x["closed_at"] is None and x["state"] in ("ingested", "cut"):
                if not records.move(self.rq.claimed(x["seq"]), self.rq.closed(x["seq"])):
                    records.move(self.rq.pending(x["seq"]), self.rq.closed(x["seq"]))
                self.db.service_set(self.run, x["seq"], closed=True)
        self.requests.update(built)
        self.log(f"service: reconciled run {self.run}: {len(reqs)} requests, {len(atts)} attempts, "
                 f"{len(self.outstanding)} claimed and watched, {self.stats['cancelled']} cancelled")

    def _inherit(self, r: Request, i: int, o: Dict[str, Any]) -> None:
        """Offer an earlier session's outcome to the loop, except worker_lost: that schedule never ran."""
        s = r.schedules[i].get("schedule")
        if s is not None and o.get("status") not in NON_BLOCKING:
            self.inherited[(r.input_name, s)] = o

    def db_outcomes(self, seq: int) -> Dict[str, Dict[str, Any]]:
        import sqlite3
        with sqlite3.connect(self.db.db_path) as conn:
            row = conn.execute("SELECT outcomes_json FROM service_ingest WHERE run = ? AND seq = ?",
                               (self.run, seq)).fetchone()
        if row is None:
            raise KeyError(seq)
        return json.loads(row[0] or "{}")


def shutil_free_gb(path: str) -> Optional[float]:
    import shutil
    try:
        return shutil.disk_usage(path).free / 2 ** 30
    except OSError:
        return None
