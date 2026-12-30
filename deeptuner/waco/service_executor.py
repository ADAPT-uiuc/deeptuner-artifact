"""WACO through the measurement service: the timing host's worker times each chunk; records carry its context."""
from __future__ import annotations

import atexit
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ..evaluation import looks
from ..service.client import ServiceClient
from ..utils.config import ConfigError
from ..utils.measurement_context import MeasurementContext, run_labels
from .driver import BatchResult, ScheduleOutcome
from .executor import WacoExecutor
from .utils import matrix_name

_FLOATS = ("poll_s", "idle_poll_s", "heartbeat_s", "silence_s", "stall_s", "no_worker_s", "min_free_gb")
_INTS = ("max_attempts", "max_outstanding")
SERVICE_KEYS = {"root", "host", "run", *_FLOATS, *_INTS}
_log = logging.getLogger(__name__)
_CLIENTS: Dict[Tuple[str, str, str], List[Any]] = {}      # (root, host, run) -> [client, references]
_CLIENTS_LOCK = threading.Lock()
_RUN_NAME: Optional[str] = None


def _close_all() -> None:
    """At exit, close every run still open: an executor that never called close() must not leave one on the queue."""
    with _CLIENTS_LOCK:
        held = list(_CLIENTS.values())
        _CLIENTS.clear()
    for client, _ in held:
        client.close()


atexit.register(_close_all)


def _default_run(experiment: str) -> str:
    global _RUN_NAME
    if _RUN_NAME is None:
        _RUN_NAME = f"{experiment or 'run'}-{time.strftime('%Y%m%dT%H%M%S')}-{os.getpid()}"
    return _RUN_NAME


def service_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """system.service, checked: unknown keys and bad values fail."""
    svc = dict(cfg.get("service") or {})
    unknown = sorted(set(svc) - SERVICE_KEYS)
    if unknown:
        raise ConfigError(f"system.service: unknown keys {unknown}; expected some of {sorted(SERVICE_KEYS)}")
    if not svc.get("host"):
        raise ConfigError("system.service.host is needed: the timing host whose queue measures this run")
    data = os.environ.get("DEEPTUNER_DATA")
    svc["root"] = os.path.expandvars(str(svc.get("root") or (os.path.join(data, "service") if data else "")))
    if not svc["root"] or "$" in svc["root"]:
        raise ConfigError("system.service.root is needed (or DEEPTUNER_DATA, for $DEEPTUNER_DATA/service)")
    for k in _FLOATS:
        if k in svc:
            v = svc[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                raise ConfigError(f"system.service.{k} = {v!r}; expected a positive number")
    for k in _INTS:
        if k in svc:
            v = svc[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"system.service.{k} = {v!r}; expected a positive integer")
    return svc


class WacoServiceExecutor(WacoExecutor):
    """run_batch through the timing host's worker; the learner's host runs no driver."""

    records_measurements = True

    def __init__(self, system_config: Dict[str, Any]):
        super().__init__(system_config)
        self.svc = service_settings(system_config)
        self.client: Optional[ServiceClient] = None
        self._key: Optional[Tuple[str, str, str]] = None

    def measurement_mode(self) -> str:
        mode = super().measurement_mode()
        if mode != "batched":
            raise ConfigError("system.executor: service measures in batched mode only "
                              "(batch_chunk_size: 1 with budget_rule: process is the per-process legacy rule)")
        return mode

    def build(self, program_path: str) -> str:
        """No binary here: open the run on the worker's queue, pinned to the worker's context."""
        if self.client is None:
            data = os.environ.get("DEEPTUNER_DATA")
            if not data:
                raise ConfigError("the service needs DEEPTUNER_DATA: request inputs are paths under it")
            labels = run_labels()
            from ..utils.execution_db import get_global_db as _db
            run = self.svc.get("run") or _db().run_id or _default_run(labels["experiment"])
            key = (os.path.abspath(self.svc["root"]), self.svc["host"], run)
            with _CLIENTS_LOCK:
                held = _CLIENTS.get(key)
                if held is not None:
                    if held[0].program != program_path or held[0].protocol != self.protocol_version():
                        raise ConfigError(f"service run {run} is open for {held[0].program} under "
                                          f"{held[0].protocol}; this executor asks for {program_path} under "
                                          f"{self.protocol_version()}: give it another system.service.run")
                    held[1] += 1
                    self.client, self._key = held[0], key
                    return program_path
                from ..utils.execution_db import get_global_db
                opts = {k: self.svc[k] for k in (*_FLOATS, *_INTS) if k in self.svc}
                client = ServiceClient(self.svc["root"], self.svc["host"], run, get_global_db(), data_root=data,
                                       system="waco", experiment=labels["experiment"], log=_log.info, **opts)
                client.open(program_path, self.protocol_version())
                _CLIENTS[key] = [client, 1]
                self.client, self._key = client, key
        return program_path

    def context(self, program_artifact: str) -> MeasurementContext:
        """The worker's context (host, platform, build, NUMCORE, protocol), never this host's."""
        if self.client is None:
            raise RuntimeError("build() opens the service run before context()")
        return MeasurementContext(**self.client.pinned, **run_labels())

    def run(self, program_artifact, input_artifact, timeout_sec, timeout_hint_ms=None):
        raise ConfigError("system.executor: service measures in batched mode only")

    def _budget(self, lines: List[str], timeout_sec: float, timeout_hint_ms: Optional[float]) -> Dict[str, Any]:
        spec = self.chunk_spec(lines, timeout_sec, timeout_hint_ms)
        return {"protocol": spec.protocol, "rule": spec.rule, "effective_ms": spec.effective_ms,
                "timeout_sec": spec.timeout_sec, "per_schedule_timeout_ms": int(self.cfg["per_schedule_timeout_ms"]),
                "hint_ms": timeout_hint_ms, "chunk_size": self.batch_chunk_size()}

    def _requests(self, input_artifact: str, schedule_lines: List[str], timeout_sec: float,
                  timeout_hint_ms: Optional[float], records: Optional[List[Dict[str, Any]]],
                  meta: Optional[Dict[str, Any]], consume: bool):
        """Positions an earlier session of this run measured are served from its ingests; the rest go out in chunks."""
        self.measurement_mode()
        size = self.batch_chunk_size()
        name = (meta or {}).get("input") or matrix_name(input_artifact)
        record = {"config": (meta or {}).get("config"), "device": (meta or {}).get("device", "cpu")} if records else None
        served: Dict[int, Dict[str, Any]] = {}
        todo = []
        if records:
            self.client.settle_inherited()
        for i, line in enumerate(schedule_lines):
            rec = records[i] if records else {}
            key = (name, rec.get("schedule"))
            hit = self.client.inherited.get(key) if records else None
            if hit is not None:
                served[i] = hit
                if consume:
                    del self.client.inherited[key]     # served once; the loop's cache has it after
            else:
                todo.append((line, rec))
        if served and consume:
            self.client.stats["inherited_hits"] += len(served)
        out = []
        for start in range(0, len(todo), size):
            part = todo[start:start + size]
            schedules = [{"index": k, "schedule": rec.get("schedule"), "line": line.strip(),
                          "lineage": rec.get("lineage") or {}} for k, (line, rec) in enumerate(part)]
            out.append(self.client.request(name, input_artifact, schedules,
                                           self._budget([s["line"] for s in schedules], timeout_sec, timeout_hint_ms),
                                           record, consume=consume))
        return out, served

    def run_batch(self, program_artifact: str, input_artifact: str, schedule_lines: List[str],
                  timeout_sec: int, timeout_hint_ms: Optional[float] = None,
                  records: Optional[List[Dict[str, Any]]] = None,
                  meta: Optional[Dict[str, Any]] = None) -> BatchResult:
        """As WacoExecutor.run_batch, through the worker; records and meta let the client write DB rows at ingest."""
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        t0 = time.monotonic()
        reqs, served = self._requests(input_artifact, schedule_lines, timeout_sec, timeout_hint_ms, records, meta, True)
        self.client.wait(reqs)
        measured = iter(o for r in reqs for o in r.outcomes)
        outcomes = [ScheduleOutcome(**(served[i] if i in served else next(measured))) for i in range(len(schedule_lines))]
        baseline = next((r.baseline_ms for r in reqs if r.baseline_ms is not None), None)
        return BatchResult(outcomes, baseline, sum(r.processes for r in reqs), time.monotonic() - t0)

    def submit_ahead(self, input_artifact: str, schedule_lines: List[str], timeout_sec: int,
                     timeout_hint_ms: Optional[float], records: Optional[List[Dict[str, Any]]],
                     meta: Optional[Dict[str, Any]]) -> None:
        """Submit work a later run_batch with the same arguments will ask for (dispatch ahead)."""
        looks.check([input_artifact])   # a sealed input stops here, before it is measured
        self._requests(input_artifact, schedule_lines, timeout_sec, timeout_hint_ms, records, meta, False)

    def close(self) -> None:
        """Release this executor's reference; the last one closes the run."""
        key, self._key = self._key, None
        if key is None:
            return
        with _CLIENTS_LOCK:
            held = _CLIENTS.get(key)
            if held is None:
                return
            held[1] -= 1
            if held[1] > 0:
                return
            del _CLIENTS[key]
        held[0].close()
