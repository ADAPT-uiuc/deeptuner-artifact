"""WACO lookup executor: a test pass read from one recorded matched pass, never timed; a missing row is a miss."""
import hashlib
import json
import os
import sqlite3
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from ..core.executors import ExecutionResult, ProgramExecutor
from ..utils.config import ConfigError
from ..utils.execution_db import _COST
from ..utils.measurement_context import MeasurementContext, run_labels

MISS_STATUS = "unknown"
MISS_DETAIL = "lookup miss: the recorded pass has no row for this pick"


class LookupRefused(ConfigError):
    """The recorded pass cannot serve this evaluation, or a lookup pass was asked to measure."""


def _rows(conn: sqlite3.Connection, eval_id: str, where: str) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """{input: {schedule: row}} of one eval; a pair recorded twice is refused."""
    have = {r[1] for r in conn.execute("PRAGMA table_info(eval_results)")}
    cost = [c for c in _COST if c in have]
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for inp, rank, sched, status, rt, base, detail, at, *costs in conn.execute(
            "SELECT input, rank, schedule, status, runtime_ms, baseline_ms, detail, measured_at"
            + "".join(f", {c}" for c in cost) + " FROM eval_results WHERE eval_id = ? ORDER BY input, rank",
            (eval_id,)):
        by = out.setdefault(inp, {})
        if sched in by:
            raise LookupRefused(f"lookup: {where}: eval {eval_id} holds {inp} / {sched!r} twice")
        by[sched] = {"rank": rank, "status": status, "runtime_ms": rt, "baseline_ms": base, "detail": detail,
                     "measured_at": at, "cost": {c: v for c, v in zip(cost, costs) if v is not None}}
    return out


class RecordedPass:
    """One finished matched pass and its re-measure eval, read once from an eval DB."""

    def __init__(self, db_path: str, eval_id: Optional[str], checkpoint: str):
        self.db = os.path.abspath(db_path)
        if not os.path.isfile(self.db):
            raise LookupRefused(f"lookup: no eval DB at {self.db}")
        if os.path.exists(self.db + "-wal") and os.path.getsize(self.db + "-wal"):
            raise LookupRefused(f"lookup: {self.db} has a write-ahead log beside it, which an immutable read "
                                f"would miss; checkpoint a copy and name that")
        with open(self.db, "rb") as f:
            self.db_sha256 = hashlib.sha256(f.read()).hexdigest()
        conn = sqlite3.connect(f"file:{quote(self.db)}?mode=ro&immutable=1", uri=True)
        try:
            runs = {e: (ph, m, json.loads(x), json.loads(c or "{}"), fin) for e, ph, m, x, c, fin in conn.execute(
                "SELECT eval_id, phase, model, context_json, config_json, finished_at FROM eval_runs")}
            matched = {e: r[3].get("checkpoint") for e, r in runs.items() if r[0] == "matched"}
            if eval_id:
                if eval_id not in matched:
                    raise LookupRefused(f"lookup: {self.db} holds no matched pass {eval_id!r}; its matched "
                                        f"passes: {matched}")
            else:
                hits = [e for e, cp in matched.items() if cp == checkpoint]
                if len(hits) != 1:
                    raise LookupRefused(f"lookup: {self.db} holds {len(hits)} matched passes of checkpoint "
                                        f"{checkpoint!r}; name one as DB:EVAL_ID. Matched passes: {matched}")
                eval_id = hits[0]
            _, self.model, self.context_dict, self.config, finished = runs[eval_id]
            if finished is None:
                raise LookupRefused(f"lookup: the pass {eval_id} in {self.db} is not finished")
            self.eval_id = eval_id
            self.program = conn.execute("SELECT program FROM eval_runs WHERE eval_id = ?", (eval_id,)).fetchone()[0]
            self.rows = _rows(conn, eval_id, self.db)
            again = [e for e, r in runs.items() if r[0] == "remeasure" and r[3].get("of_eval") == eval_id
                     and r[4] is not None]
            self.remeasure_eval = again[0] if len(again) == 1 else None
            self.remeasure_rows = _rows(conn, self.remeasure_eval, self.db) if self.remeasure_eval else {}
        finally:
            conn.close()

    def picks(self) -> Dict[str, List[str]]:
        """Each input's recorded candidates in rank order."""
        return {m: sorted(by, key=lambda s: by[s]["rank"]) for m, by in self.rows.items()}

    def context(self) -> MeasurementContext:
        """Where the times were taken, under a protocol that says they were looked up."""
        c = self.context_dict
        return MeasurementContext(platform=c["platform"], host=c.get("host") or "", numcore=int(c["numcore"]),
                                  build_id=c["build_id"], protocol=f"lookup/{c['protocol']}", **run_labels())


class WacoLookupExecutor(ProgramExecutor):
    """Serves the recorded pass's rows and counts hits and misses; it never runs anything."""

    def __init__(self, system_config: Dict[str, Any], recorded: RecordedPass):
        super().__init__(system_config)
        self.recorded = recorded
        self.hits = {"selection": 0, "remeasure": 0}
        self.missed: Dict[str, Dict[str, List[str]]] = {"selection": {}, "remeasure": {}}

    def build(self, program_path: str) -> str:
        if program_path != self.recorded.program:
            raise LookupRefused(f"lookup: the recorded pass is {self.recorded.program}; this evaluation is "
                                f"{program_path}")
        return self.recorded.db

    def context(self, program_artifact: str) -> MeasurementContext:
        return self.recorded.context()

    def measurement_mode(self) -> Optional[str]:
        """The recorded pass's mode: it decides which FixedCSR time a matrix's speedup is over."""
        return self.recorded.config.get("measurement_mode")

    def budget_rule(self) -> Optional[str]:
        return (self.recorded.config.get("budget") or {}).get("budget_rule")

    def recorded_rows(self, matrix: str, schedules: List[str], remeasure: bool = False) -> Dict[str, Dict[str, Any]]:
        """One row per schedule from the recorded pass (its re-measure rows when `remeasure`)."""
        which = "remeasure" if remeasure else "selection"
        have = (self.recorded.remeasure_rows if remeasure else self.recorded.rows).get(matrix, {})
        out: Dict[str, Dict[str, Any]] = {}
        for s in schedules:
            r = have.get(s)
            if r is None:
                self.missed[which].setdefault(matrix, []).append(s)
                out[s] = {"status": MISS_STATUS, "runtime_ms": None, "detail": MISS_DETAIL, "baseline_ms": None,
                          "cost": None, "measured_at": None}
            else:
                self.hits[which] += 1
                out[s] = {k: r[k] for k in ("status", "runtime_ms", "detail", "baseline_ms", "measured_at")}
                out[s]["cost"] = dict(r["cost"]) or None
        return out

    def counts(self, which: str = "selection") -> Dict[str, Any]:
        missed = self.missed[which]
        return {"hits": self.hits[which], "misses": sum(len(v) for v in missed.values()),
                "matrices_with_miss": sorted(missed), "missed": {m: list(v) for m, v in sorted(missed.items())}}

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int,
            timeout_hint_ms: Optional[float] = None) -> ExecutionResult:
        raise LookupRefused(f"a lookup pass never measures; asked to run {input_artifact}")

    def run_batch(self, program_artifact: str, input_artifact: str, schedule_lines: List[str], *args, **kwargs):
        raise LookupRefused(f"a lookup pass never measures; asked to time {len(schedule_lines)} schedules on "
                            f"{input_artifact}")
