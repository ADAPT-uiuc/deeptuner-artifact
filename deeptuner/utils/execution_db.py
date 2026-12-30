"""SQLite database for storing execution results across systems, programs, inputs, and schedules."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .measurement_context import MeasurementContext, file_sha256

SCHEMA_VERSION = 6

_KEY_COLUMNS = [("input_key", "TEXT"), ("platform", "TEXT"), ("build_id", "TEXT"),
                ("protocol", "TEXT"), ("numcore", "INTEGER")]
_LINEAGE = ("selector", "al_round", "checkpoint", "explore", "requested_at", "arrived_at")
_COST = ("compile_ms", "check_ms", "timing_ms", "overhead_ms", "repetitions", "p25_ms", "p75_ms")
_V2_RESULT_COLUMNS = _KEY_COLUMNS + [
    ("host", "TEXT"), ("evidence_type", "TEXT"), ("experiment", "TEXT"),
    ("selector", "TEXT"), ("al_round", "INTEGER"), ("checkpoint", "TEXT"), ("explore", "INTEGER"),
    ("requested_at", "TEXT"), ("arrived_at", "TEXT"),
    ("compile_ms", "REAL"), ("check_ms", "REAL"), ("timing_ms", "REAL"), ("overhead_ms", "REAL"),
    ("repetitions", "INTEGER"), ("p25_ms", "REAL"), ("p75_ms", "REAL"),
]
_V2_FAILED_COLUMNS = _KEY_COLUMNS + [("reason", "TEXT"), ("host", "TEXT"), ("experiment", "TEXT")]
_KEY_NAMES = ("system", "program", "input_key", "schedule", "platform", "build_id", "protocol", "numcore")
_SERVICE = ("request_id", "attempt", "worker_session", "ingested_at")
_V3_COLUMNS = [("request_id", "TEXT"), ("attempt", "INTEGER"), ("worker_session", "TEXT"), ("ingested_at", "TEXT")]

EXPIRING_REASONS = ("timeout", "over_budget")
FAILURE_REASONS = ("invalid", "compile_failed", "wrong_result", "timeout", "over_budget", "crashed",
                   "no_result", "input_error", "harness_error", "worker_lost")
NON_BLOCKING_REASONS = ("worker_lost",)
EVAL_STATUSES = ("ok", "filtered") + FAILURE_REASONS + ("unknown",)
_V5_FAILED_COLUMNS = [("selector", "TEXT"), ("al_round", "INTEGER"), ("checkpoint", "TEXT"), ("explore", "INTEGER"),
                      ("requested_at", "TEXT"), ("arrived_at", "TEXT"),
                      ("compile_ms", "REAL"), ("check_ms", "REAL"), ("timing_ms", "REAL"), ("overhead_ms", "REAL"),
                      ("repetitions", "INTEGER"), ("p25_ms", "REAL"), ("p75_ms", "REAL"), ("attempts", "INTEGER")]


def failure_reason(error: Optional[str]) -> str:
    """The status word that starts an error string ("timeout: ..."), or "unknown"."""
    word = (error or "").split(":", 1)[0].strip()
    return word if word in FAILURE_REASONS else "unknown"


class NoMeasurementContext(RuntimeError):
    """A measurement was written or looked up before the run stated where and how it measures."""


class ServiceRefused(RuntimeError):
    """The service's records contradict the run (host, build, input, or outcomes its log does not support)."""


def default_db_path() -> str:
    """DEEPTUNER_DB, else a DB per host in the package's data directory: timings are per CPU and keys omit the host."""
    if os.environ.get("DEEPTUNER_DB"):
        return os.environ["DEEPTUNER_DB"]
    import socket
    import deeptuner
    data_dir = os.path.join(os.path.dirname(deeptuner.__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    return os.path.join(data_dir, f"execution_results_{socket.gethostname().split('.')[0]}.db")


class ExecutionDatabase:
    """Measurements keyed by (system, program, input sha256, schedule) and context; unkeyed rows are never served."""

    def __init__(self, db_path: Optional[str] = None):
        if db_path is None:
            db_path = default_db_path()

        self.db_path = db_path
        self._context: Optional[MeasurementContext] = None
        self._input_paths: Dict[str, str] = {}
        self._input_keys: Dict[str, str] = {}
        self._evals: Dict[str, Tuple[str, str, MeasurementContext]] = {}
        self._run_id: Optional[str] = None
        self._init_database()

    def _init_database(self) -> None:
        """Create a new DB at the current schema, or migrate an older one, in one transaction."""
        conn = sqlite3.connect(self.db_path)
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            version = _schema_version(conn)
            if version > SCHEMA_VERSION:
                raise RuntimeError(f"{self.db_path} is at schema {version}; this code knows {SCHEMA_VERSION}")
            if version <= 1:
                self._create_schema_1(conn)
                version = 1
            for v in range(version, SCHEMA_VERSION):
                _MIGRATIONS[v](conn)
            conn.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL)")
            conn.execute("DELETE FROM schema_version")
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @staticmethod
    def _create_schema_1(conn: sqlite3.Connection) -> None:
        """The tables as they were before schema versions; migrations take them from here."""
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS execution_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                system TEXT NOT NULL,
                program TEXT NOT NULL,
                input TEXT NOT NULL,
                schedule TEXT NOT NULL,
                runtime_ms REAL,
                success INTEGER NOT NULL,
                error TEXT,
                config_json TEXT,
                timestamp TEXT NOT NULL,
                device TEXT DEFAULT 'cpu',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        try:
            cursor.execute("ALTER TABLE execution_results ADD COLUMN device TEXT DEFAULT 'cpu'")
        except sqlite3.OperationalError:
            pass

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_system_program
            ON execution_results(system, program)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_system_input
            ON execution_results(system, input)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp
            ON execution_results(timestamp)
        """)
        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_execution
            ON execution_results(system, program, input, schedule, device)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS failed_schedules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                system TEXT NOT NULL,
                program TEXT NOT NULL,
                input TEXT NOT NULL,
                schedule TEXT NOT NULL,
                error TEXT,
                first_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_failed_schedules_unique
            ON failed_schedules(system, program, input, schedule)
        """)
        cursor.execute("""
            UPDATE execution_results
            SET device = 'cpu'
            WHERE device IS NULL
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS active_learning_runs (
                id                      INTEGER PRIMARY KEY AUTOINCREMENT,
                run_timestamp           TEXT NOT NULL,
                completion_reason       TEXT,
                epochs_completed        INTEGER,
                total_time_s            REAL,
                total_collection_s      REAL,
                total_training_s        REAL,
                final_total_samples     INTEGER,
                final_hit_rate          REAL,
                best_speedup            REAL,
                training_type           TEXT,
                num_epochs_config       INTEGER,
                model_save_dir          TEXT,
                samples_per_epoch_json              TEXT,
                hit_rate_per_epoch_json             TEXT,
                speedup_per_epoch_json              TEXT,
                collection_time_per_epoch_json      TEXT,
                training_time_per_epoch_json        TEXT,
                exec_sticky_enabled                 INTEGER,
                exec_sticky_coverage                REAL,
                exec_sticky_from_data_per_epoch_json     TEXT,
                exec_sticky_from_fallback_per_epoch_json TEXT,
                skipped_input_count                 INTEGER,
                skipped_inputs_json                 TEXT,
                created_at              TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_al_runs_timestamp
            ON active_learning_runs(run_timestamp)
        """)
        for col, coldef in [
            ('exec_sticky_enabled',                  'INTEGER'),
            ('exec_sticky_coverage',                 'REAL'),
            ('exec_sticky_from_data_per_epoch_json', 'TEXT'),
            ('exec_sticky_from_fallback_per_epoch_json', 'TEXT'),
            ('skipped_input_count',                  'INTEGER'),
            ('skipped_inputs_json',                  'TEXT'),
        ]:
            try:
                cursor.execute(
                    f"ALTER TABLE active_learning_runs ADD COLUMN {col} {coldef}"
                )
            except sqlite3.OperationalError:
                pass  # column already exists

    def set_context(self, context: MeasurementContext) -> None:
        """Where and how this run measures; every write and cache lookup uses it."""
        self._context = context

    @property
    def context(self) -> Optional[MeasurementContext]:
        return self._context

    def set_run(self, run_id: Optional[str]) -> None:
        """The run that pays for what is written from now on: every result and failure row carries it."""
        self._run_id = run_id

    @property
    def run_id(self) -> Optional[str]:
        return getattr(self, "_run_id", None)

    def _require_context(self) -> MeasurementContext:
        if self._context is None:
            raise NoMeasurementContext(
                "no measurement context: the run must call set_context() with its executor's context "
                "before it writes or looks up measurements")
        return self._context

    def register_inputs(self, paths: Dict[str, str]) -> None:
        """Map input names to files, so each name's key (the file's sha256) can be computed."""
        for name, path in paths.items():
            if self._input_paths.get(name) not in (None, path):
                self._input_keys.pop(name, None)
            self._input_paths[name] = path

    def declare_input_key(self, name: str, key: str) -> None:
        """Give a name its key outright, for a workload with no input file to hash; refused if the name has a file."""
        if not key:
            raise ValueError("an input key must be a non-empty string")
        if name in self._input_paths:
            raise ValueError(f"input {name!r} is registered as the file {self._input_paths[name]}; "
                             f"its key is the file's sha256")
        if self._input_keys.get(name, key) != key:
            raise ValueError(f"input {name!r} already has the key {self._input_keys[name]!r}")
        self._input_keys[name] = key

    def input_key(self, name: str) -> str:
        """sha256 of the input's file, cached in the 'inputs' table by size and mtime."""
        if name in self._input_keys:
            return self._input_keys[name]
        path = self._input_paths.get(name)
        if path is None:
            raise KeyError(f"input {name!r} has no registered path: call register_inputs() first")
        st = os.stat(path)
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT sha256 FROM inputs WHERE name = ? AND path = ? AND bytes = ? AND mtime_ns = ?",
                               (name, path, st.st_size, st.st_mtime_ns)).fetchone()
            if row:
                digest = row[0]
            else:
                digest = file_sha256(path)
                conn.execute("INSERT OR REPLACE INTO inputs (name, path, bytes, mtime_ns, sha256) VALUES (?, ?, ?, ?, ?)",
                             (name, path, st.st_size, st.st_mtime_ns, digest))
                conn.commit()
        self._input_keys[name] = digest
        return digest

    def _keys_for(self, names: Iterable[str]) -> Dict[str, List[str]]:
        by_key: Dict[str, List[str]] = {}
        for n in names:
            by_key.setdefault(self.input_key(n), []).append(n)
        return by_key

    def cached_runtimes(self, system: str, program: str, names: Iterable[str],
                        context: Optional[MeasurementContext] = None,
                        max_id: Optional[int] = None,
                        own_rows: bool = False) -> Dict[Tuple[str, str], float]:
        """{(name, schedule): runtime_ms} for the context's successful rows up to max_id."""
        ctx = context or self._require_context()
        by_key = self._keys_for(names)
        out: Dict[Tuple[str, str], float] = {}
        cap, args = ("", ()) if max_id is None else (" AND id <= ?", (int(max_id),))
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT input_key, input, schedule, runtime_ms FROM execution_results "
                "WHERE system = ? AND program = ? AND success = 1 AND runtime_ms IS NOT NULL "
                "AND platform = ? AND build_id = ? AND protocol = ? AND numcore = ?" + cap,
                (system, program, ctx.platform, ctx.build_id, ctx.protocol, ctx.numcore) + args)
            for key, recorded, schedule, ms in rows:
                for name in by_key.get(key, ()):
                    if own_rows and name != recorded:
                        continue
                    out[(name, schedule)] = float(ms)
        return out

    def high_water(self) -> Dict[str, int]:
        """The highest result and failure row ids now: a mark later reads can be cut at."""
        with sqlite3.connect(self.db_path) as conn:
            r = conn.execute("SELECT COALESCE(MAX(id), 0) FROM execution_results").fetchone()[0]
            f = conn.execute("SELECT COALESCE(MAX(id), 0) FROM failed_schedules").fetchone()[0]
        return {"results": int(r), "failures": int(f)}

    MEASUREMENT_TABLES = ("execution_results", "failed_schedules", "service_requests", "service_attempts",
                          "service_ingest", "eval_runs", "eval_results")

    def row_census(self) -> Dict[str, Any]:
        """Row counts per table, and result and failure rows per run id (None: unclaimed); needs no context."""
        out: Dict[str, Any] = {"tables": {}, "results_by_run": {}, "failures_by_run": {}}
        with sqlite3.connect(self.db_path) as conn:
            for t in self.MEASUREMENT_TABLES:
                out["tables"][t] = int(conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
            for t, key in (("execution_results", "results_by_run"), ("failed_schedules", "failures_by_run")):
                for run, n in conn.execute(f"SELECT run_id, COUNT(*) FROM {t} GROUP BY run_id"):
                    out[key][run] = int(n)
        return out

    def run_outcomes_after(self, system: str, program: str, names: Iterable[str], run_id: str,
                           marks: Dict[str, int]) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """{(name, schedule): outcome} for the run's rows after the marks; a result wins over a failure."""
        ctx = self._require_context()
        by_key = self._keys_for(names)
        cost_cols = ("compile_ms", "check_ms", "timing_ms", "overhead_ms", "repetitions", "p25_ms", "p75_ms")
        out: Dict[Tuple[str, str], Dict[str, Any]] = {}
        sel = ", ".join(cost_cols)
        with sqlite3.connect(self.db_path) as conn:
            fails = conn.execute(
                f"SELECT input_key, schedule, reason, al_round, {sel} FROM failed_schedules "
                "WHERE run_id = ? AND id > ? AND system = ? AND program = ? AND platform = ? AND build_id = ? "
                "AND protocol = ? AND numcore = ?",
                (run_id, int(marks.get("failures", 0)), system, program, ctx.platform, ctx.build_id, ctx.protocol,
                 ctx.numcore)).fetchall()
            oks = conn.execute(
                f"SELECT input_key, schedule, runtime_ms, al_round, {sel} FROM execution_results "
                "WHERE run_id = ? AND id > ? AND system = ? AND program = ? AND success = 1 AND runtime_ms IS NOT NULL "
                "AND platform = ? AND build_id = ? AND protocol = ? AND numcore = ?",
                (run_id, int(marks.get("results", 0)), system, program, ctx.platform, ctx.build_id, ctx.protocol,
                 ctx.numcore)).fetchall()
        for key, schedule, reason, rnd, *cost in fails:
            if reason in NON_BLOCKING_REASONS:
                continue
            c = {k: v for k, v in zip(cost_cols, cost) if v is not None}
            for name in by_key.get(key, ()):
                out[(name, schedule)] = {"status": reason or "failed", "runtime_ms": None, "cost": c or None,
                                         "al_round": rnd}
        for key, schedule, ms, rnd, *cost in oks:
            c = {k: v for k, v in zip(cost_cols, cost) if v is not None}
            for name in by_key.get(key, ()):
                out[(name, schedule)] = {"status": "ok", "runtime_ms": float(ms), "cost": c or None, "al_round": rnd}
        return out

    def failed_pairs(self, system: str, program: str, names: Iterable[str]) -> Set[Tuple[str, str]]:
        """Pairs that failed on this platform and build; an EXPIRING_REASONS failure counts only under its protocol."""
        ctx = self._require_context()
        by_key = self._keys_for(names)
        out: Set[Tuple[str, str]] = set()
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT input_key, schedule, reason, protocol FROM failed_schedules "
                "WHERE system = ? AND program = ? AND platform = ? AND build_id = ? AND numcore = ?",
                (system, program, ctx.platform, ctx.build_id, ctx.numcore))
            for key, schedule, reason, protocol in rows:
                if reason in EXPIRING_REASONS and protocol != ctx.protocol:
                    continue
                if reason in NON_BLOCKING_REASONS:
                    continue
                for name in by_key.get(key, ()):
                    out.add((name, schedule))
        return out

    def record_exists(
        self,
        system: str,
        program: str,
        input: str,
        schedule: str,
        device: str = 'cpu'
    ) -> bool:
        """True if the pattern and schedule were measured in the run's context; `device` is ignored."""
        ctx = self._require_context()
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT 1 FROM execution_results WHERE system = ? AND program = ? AND input_key = ? "
                "AND schedule = ? AND platform = ? AND build_id = ? AND protocol = ? AND numcore = ? LIMIT 1",
                (system, program, self.input_key(input), schedule,
                 ctx.platform, ctx.build_id, ctx.protocol, ctx.numcore)).fetchone()
        return row is not None

    def log_execution(
        self,
        system: str,
        program: str,
        input: str,
        schedule: str,
        runtime_ms: Optional[float],
        success: bool,
        error: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        device: str = 'cpu',
        skip_duplicate: bool = True,
        lineage: Optional[Dict[str, Any]] = None,
        cost: Optional[Dict[str, Any]] = None,
    ) -> Optional[int]:
        """Insert a measurement with the run's context; returns the row id, or None for a duplicate."""
        row = self._result_row(system, program, input, schedule, runtime_ms, success, error, config,
                               device, lineage, cost)
        if skip_duplicate and self.record_exists(system, program, input, schedule, device):
            return None
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with sqlite3.connect(self.db_path) as conn:
            try:
                cur = conn.execute(f"INSERT INTO execution_results ({cols}) VALUES ({marks})", tuple(row.values()))
                record_id = cur.lastrowid
                conn.commit()
            except sqlite3.IntegrityError:
                conn.rollback()
                record_id = None
        return record_id

    def log_executions(self, rows: Iterable[Dict[str, Any]]) -> int:
        """Insert measurements in one transaction under the run's context, skipping held rows; returns the count."""
        built = [self._result_row(r["system"], r["program"], r["input"], r["schedule"], r["runtime_ms"],
                                  r.get("success", True), r.get("error"), r.get("config"), r.get("device", "cpu"),
                                  None, None) for r in rows]
        if not built:
            return 0
        cols = list(built[0])
        sql = f"INSERT OR IGNORE INTO execution_results ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        with sqlite3.connect(self.db_path) as conn:
            before = conn.total_changes
            conn.executemany(sql, [tuple(b[c] for c in cols) for b in built])
            conn.commit()
            return conn.total_changes - before

    def _result_row(self, system, program, input, schedule, runtime_ms, success, error, config, device,
                    lineage, cost, service: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        ctx = self._require_context()
        extra = _checked_fields("lineage", lineage, _LINEAGE)
        extra.update(_checked_fields("cost", cost, _COST))
        extra.update(_checked_fields("service", service, _SERVICE))
        if "explore" in extra and extra["explore"] is not None:
            extra["explore"] = 1 if extra["explore"] else 0
        return {
            "system": system, "program": program, "input": input, "schedule": schedule,
            "runtime_ms": runtime_ms, "success": 1 if success else 0, "error": error,
            "config_json": json.dumps(config) if config else None,
            "timestamp": datetime.now().isoformat(), "device": device,
            "input_key": self.input_key(input), **ctx.key(),
            "host": ctx.host, "evidence_type": ctx.evidence_type, "experiment": ctx.experiment,
            "run_id": self._run_id, **extra,
        }

    _FAILURE_COLUMNS = ("system", "program", "input", "schedule", "error", "first_seen", "last_seen",
                        "input_key", "platform", "build_id", "protocol", "numcore", "reason", "host", "experiment",
                        "request_id", "attempt", "worker_session", "ingested_at", "run_id") + _LINEAGE + _COST + (
                        "attempts",)
    _FAILURE_UPSERT = (
        f"INSERT INTO failed_schedules ({', '.join(_FAILURE_COLUMNS)}) "
        f"VALUES ({', '.join('?' for _ in _FAILURE_COLUMNS)}) "
        "ON CONFLICT(system, program, input_key, schedule, platform, build_id, protocol, numcore) DO UPDATE SET "
        "error=excluded.error, reason=excluded.reason, last_seen=excluded.last_seen, "
        "request_id=COALESCE(excluded.request_id, request_id), attempt=COALESCE(excluded.attempt, attempt), "
        "worker_session=COALESCE(excluded.worker_session, worker_session), "
        "ingested_at=COALESCE(excluded.ingested_at, ingested_at), run_id=COALESCE(run_id, excluded.run_id), "
        + ", ".join(f"{c}=COALESCE({c}, excluded.{c})" for c in _LINEAGE) + ", "
        + ", ".join(f"{c}=CASE WHEN excluded.{c} IS NULL THEN {c} ELSE COALESCE({c}, 0) + excluded.{c} END"
                    for c in ("compile_ms", "check_ms", "timing_ms", "overhead_ms", "repetitions")) + ", "
        "p25_ms=COALESCE(excluded.p25_ms, p25_ms), p75_ms=COALESCE(excluded.p75_ms, p75_ms), "
        "attempts=COALESCE(attempts, 0) + 1"
    )

    def _failure_values(self, system, program, input, schedule, error, reason,
                        service: Optional[Dict[str, Any]] = None, lineage: Optional[Dict[str, Any]] = None,
                        cost: Optional[Dict[str, Any]] = None) -> Tuple[Any, ...]:
        ctx = self._require_context()
        reason = reason or failure_reason(error)
        svc = _checked_fields("service", service, _SERVICE)
        lin = _checked_fields("lineage", lineage, _LINEAGE)
        if lin.get("explore") is not None:
            lin["explore"] = 1 if lin["explore"] else 0
        cst = _checked_fields("cost", cost, _COST)
        timestamp = datetime.now().isoformat()
        return ((system, program, input, schedule, error, timestamp, timestamp,
                 self.input_key(input), ctx.platform, ctx.build_id, ctx.protocol, ctx.numcore,
                 reason, ctx.host, ctx.experiment,
                 svc.get("request_id"), svc.get("attempt"), svc.get("worker_session"), svc.get("ingested_at"),
                 self._run_id)
                + tuple(lin.get(c) for c in _LINEAGE) + tuple(cst.get(c) for c in _COST) + (1,))

    def mark_schedule_failed(
        self,
        system: str,
        program: str,
        input: str,
        schedule: str,
        error: Optional[str] = None,
        reason: Optional[str] = None,
        lineage: Optional[Dict[str, Any]] = None,
        cost: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a failure: its reason (the status word of `error` unless given), context, run, lineage and cost."""
        values = self._failure_values(system, program, input, schedule, error, reason, lineage=lineage, cost=cost)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(self._FAILURE_UPSERT, values)
            conn.commit()

    def _txn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        return conn

    def service_pin(self, program: str, protocol: str, timing_host: str, context: Dict[str, Any],
                    run: str) -> None:
        """Pin the DB to one timing host: the first request records its context; another context is ServiceRefused."""
        body = json.dumps(context, sort_keys=True)
        digest = hashlib.sha256(body.encode()).hexdigest()
        conn = self._txn()
        try:
            hosts = {r[0] for r in conn.execute("SELECT DISTINCT timing_host FROM service_pins")}
            if hosts - {timing_host}:
                raise ServiceRefused(f"{self.db_path} serves timing host {sorted(hosts)}, not {timing_host!r}: "
                                     f"one DB per timing host")
            row = conn.execute("SELECT context_sha256, context_json FROM service_pins WHERE program = ? AND protocol = ?",
                               (program, protocol)).fetchone()
            if row is None:
                conn.execute("INSERT INTO service_pins (program, protocol, timing_host, context_json, context_sha256, run, "
                             "pinned_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (program, protocol, timing_host, body, digest, run, datetime.now().isoformat()))
            elif row[0] != digest:
                raise ServiceRefused(f"{self.db_path} is pinned to {row[1]} for {program} {protocol}; the worker "
                                     f"now measures under {body}: a new build needs a new DB")
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def service_add(self, request: Optional[Dict[str, Any]], attempt: Dict[str, Any]) -> None:
        """Record a new request (when given) and one attempt of it, in one transaction."""
        conn = self._txn()
        try:
            if request is not None:
                cols = ", ".join(request)
                conn.execute(f"INSERT INTO service_requests ({cols}) VALUES ({', '.join('?' for _ in request)})",
                             tuple(request.values()))
            cols = ", ".join(attempt)
            conn.execute(f"INSERT INTO service_attempts ({cols}) VALUES ({', '.join('?' for _ in attempt)})",
                         tuple(attempt.values()))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def service_set(self, run: str, seq: int, state: Optional[str] = None, closed: bool = False,
                    request_state: Optional[str] = None) -> None:
        """Set an attempt's state, and closed_at once its files are in closed/."""
        conn = self._txn()
        try:
            conn.execute("UPDATE service_attempts SET state = COALESCE(?, state), "
                         "closed_at = CASE WHEN ? THEN ? ELSE closed_at END WHERE run = ? AND seq = ?",
                         (state, 1 if closed else 0, datetime.now().isoformat(), run, seq))
            if request_state is not None:
                conn.execute("UPDATE service_requests SET state = ? WHERE request_id = "
                             "(SELECT request_id FROM service_attempts WHERE run = ? AND seq = ?)",
                             (request_state, run, seq))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def service_rows(self, run: str) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
        """({request_id: request row}, [attempt rows by seq]) of a run."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            reqs = {r["request_id"]: dict(r) for r in conn.execute("SELECT * FROM service_requests WHERE run = ?", (run,))}
            atts = [dict(r) for r in conn.execute("SELECT * FROM service_attempts WHERE run = ? ORDER BY seq", (run,))]
            ing = {r[0] for r in conn.execute("SELECT seq FROM service_ingest WHERE run = ?", (run,))}
        for a in atts:
            a["ingested"] = a["seq"] in ing
        return reqs, atts

    def service_late(self, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT INTO service_late (run, seq, request_id, attempt, source, schedule_index, status, runtime_ms, "
                "detail, seen_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(r["run"], r["seq"], r.get("request_id"), r.get("attempt"), r["source"], r.get("schedule_index"),
                  r.get("status"), r.get("runtime_ms"), r.get("detail"), now) for r in rows])
            conn.commit()

    def service_ingest(self, system: str, program: str, input: str, entries: List[Dict[str, Any]],
                       service: Dict[str, Any], attempt_state: str, request_state: Optional[str] = None) -> bool:
        """Write one attempt's results, failures, ingest row and state in one transaction; False if already ingested."""
        now = datetime.now().isoformat()
        tag = {"request_id": service["request_id"], "attempt": service["attempt"],
               "worker_session": service.get("worker_session"), "ingested_at": now}
        rows, fails = [], []
        for e in entries:
            if e["status"] == "ok":
                rows.append(self._result_row(system, program, input, e["schedule"], e["runtime_ms"], True, None,
                                             e.get("config"), e.get("device", "cpu"), e.get("lineage"), e.get("cost"),
                                             service=tag))
            else:
                fails.append(self._failure_values(system, program, input, e["schedule"],
                                                  f"{e['status']}: {e.get('detail', '')}", e["status"], service=tag,
                                                  lineage=e.get("lineage"), cost=e.get("cost")))
        conn = self._txn()
        try:
            if conn.execute("SELECT 1 FROM service_ingest WHERE run = ? AND seq = ?",
                            (service["run"], service["seq"])).fetchone():
                conn.execute("ROLLBACK")
                return False
            for row in rows:
                cols = ", ".join(row)
                conn.execute(f"INSERT OR IGNORE INTO execution_results ({cols}) VALUES ({', '.join('?' for _ in row)})",
                             tuple(row.values()))
            for values in fails:
                conn.execute(self._FAILURE_UPSERT, values)
            conn.execute(
                "INSERT INTO service_ingest (request_id, attempt, run, seq, kind, worker_session, log_bytes, log_sha256, "
                "outcomes_json, ingested_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (service["request_id"], service["attempt"], service["run"], service["seq"], service["kind"],
                 service.get("worker_session"), service.get("log_bytes"), service.get("log_sha256"),
                 service.get("outcomes_json"), now))
            conn.execute("UPDATE service_attempts SET state = ?, worker_session = COALESCE(?, worker_session) "
                         "WHERE run = ? AND seq = ?",
                         (attempt_state, service.get("worker_session"), service["run"], service["seq"]))
            if request_state is not None:
                conn.execute("UPDATE service_requests SET state = ? WHERE request_id = ?",
                             (request_state, service["request_id"]))
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()
        return True

    def open_eval(self, system: str, program: str, phase: str, context: MeasurementContext,
                  config: Optional[Dict[str, Any]] = None, model: Optional[str] = None) -> str:
        """Start an evaluation pass and return its eval_id; context is the evaluating executor's, not the run's."""
        eval_id = f"{phase}-{datetime.now().strftime('%Y%m%dT%H%M%S')}-{os.urandom(4).hex()}"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO eval_runs (eval_id, system, program, phase, model, context_json, config_json, started_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (eval_id, system, program, phase, model, json.dumps(context.as_dict(), sort_keys=True),
                 json.dumps(config, sort_keys=True, default=str) if config else None, datetime.now().isoformat()))
        self._evals[eval_id] = (system, program, context)
        return eval_id

    def evals_of_phase(self, phase: str) -> List[Dict[str, Any]]:
        """Every evaluation pass of a phase: eval_id, config, context, started_at, finished_at."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT eval_id, config_json, context_json, started_at, finished_at FROM eval_runs "
                                "WHERE phase = ? ORDER BY started_at", (phase,)).fetchall()
        return [{"eval_id": e, "config": json.loads(c) if c else {}, "context": json.loads(x),
                 "started_at": s, "finished_at": f} for e, c, x, s, f in rows]

    def reopen_eval(self, eval_id: str, context: MeasurementContext) -> None:
        """Continue an unfinished evaluation pass, under exactly the context it was opened with."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT system, program, context_json, finished_at FROM eval_runs WHERE eval_id = ?",
                               (eval_id,)).fetchone()
        if row is None:
            raise KeyError(f"eval {eval_id!r} not found in {self.db_path}")
        system, program, ctx_json, finished = row
        if finished is not None:
            raise ValueError(f"eval {eval_id} finished at {finished}; it is not continued")
        was, now = json.loads(ctx_json), json.loads(json.dumps(context.as_dict(), sort_keys=True))
        if was != now:
            diff = {k: (was.get(k), now.get(k)) for k in sorted(set(was) | set(now)) if was.get(k) != now.get(k)}
            raise ValueError(f"eval {eval_id} was opened under another measurement context: {diff}")
        self._evals[eval_id] = (system, program, context)

    def eval_pairs(self, eval_id: str) -> List[Tuple[str, str]]:
        """The (input, schedule) pairs an evaluation pass has rows for."""
        with sqlite3.connect(self.db_path) as conn:
            return [(i, sc) for i, sc in conn.execute(
                "SELECT input, schedule FROM eval_results WHERE eval_id = ? ORDER BY id", (eval_id,))]

    def eval_status_counts(self, eval_id: str) -> Dict[str, int]:
        """An evaluation pass's rows by status."""
        with sqlite3.connect(self.db_path) as conn:
            return {st: int(n) for st, n in conn.execute(
                "SELECT status, COUNT(*) FROM eval_results WHERE eval_id = ? GROUP BY status ORDER BY status",
                (eval_id,))}

    def log_eval(self, eval_id: str, input: str, input_path: str, rows: Iterable[Dict[str, Any]]) -> int:
        """Record an input's candidates in one transaction, rank 0 being the model's first choice; returns the count."""
        if eval_id not in self._evals:
            raise KeyError(f"eval {eval_id!r} was not opened by this DB object")
        system, program, ctx = self._evals[eval_id]
        self.register_inputs({input: input_path})
        key = self.input_key(input)
        now = datetime.now().isoformat()
        values = []
        for r in rows:
            unknown = set(r) - {"rank", "schedule", "status", "runtime_ms", "detail", "baseline_ms", "cost", "measured_at"}
            if unknown:
                raise ValueError(f"unknown eval row fields {sorted(unknown)}")
            if r["status"] not in EVAL_STATUSES:
                raise ValueError(f"eval status {r['status']!r}; expected one of {list(EVAL_STATUSES)}")
            if (r["status"] == "ok") != (r.get("runtime_ms") is not None):
                raise ValueError(f"eval row at rank {r['rank']}: status {r['status']} with runtime {r.get('runtime_ms')}")
            cost = _checked_fields("cost", r.get("cost"), _COST)
            values.append((eval_id, system, program, input, key, int(r["rank"]), r["schedule"], r["status"],
                           r.get("runtime_ms"), r.get("detail") or None, r.get("baseline_ms"),
                           ctx.platform, ctx.build_id, ctx.protocol, ctx.numcore, ctx.host, ctx.evidence_type,
                           ctx.experiment, *(cost.get(c) for c in _COST), r.get("measured_at") or now))
        if not values:
            return 0
        cols = ("eval_id, system, program, input, input_key, rank, schedule, status, runtime_ms, detail, "
                "baseline_ms, platform, build_id, protocol, numcore, host, evidence_type, experiment, "
                + ", ".join(_COST) + ", measured_at")
        marks = ", ".join("?" for _ in values[0])
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(f"INSERT INTO eval_results ({cols}) VALUES ({marks})", values)
        return len(values)

    def close_eval(self, eval_id: str, summary: Dict[str, Any]) -> None:
        """Finish an evaluation pass with what it reported (N, the geomeans, what it skipped and why)."""
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("UPDATE eval_runs SET finished_at = ?, summary_json = ? WHERE eval_id = ?",
                               (datetime.now().isoformat(), json.dumps(summary, sort_keys=True, default=str), eval_id))
            if cur.rowcount != 1:
                raise KeyError(f"eval {eval_id!r} not found in {self.db_path}")
        self._evals.pop(eval_id, None)

    def get_failed_schedules(
        self,
        system: str,
        program: Optional[str] = None,
        input: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """A system's failed_schedules rows in every context: for analysis, never a blacklist (see failed_pairs)."""
        query = "SELECT * FROM failed_schedules WHERE system = ?"
        params: List[Any] = [system]
        if program:
            query += " AND program = ?"
            params.append(program)
        if input:
            query += " AND input = ?"
            params.append(input)

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def record_epoch_membership(
        self,
        run_id: str,
        epoch: int,
        corpus: str,
        system: str,
        pairs: List[Tuple[str, str]],
        input: str = "",
    ) -> int:
        """Record the (program, schedule) pairs a round trains on (0 is bootstrap), cache hits included."""
        if not pairs:
            return 0
        with sqlite3.connect(self.db_path) as conn:
            before = conn.total_changes
            conn.executemany(
                "INSERT OR IGNORE INTO sample_epochs (run_id, epoch, corpus, system, program, input, schedule, "
                "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(run_id, epoch, corpus, system, program, input, schedule, datetime.now().isoformat())
                 for program, schedule in pairs])
            conn.commit()
            return conn.total_changes - before

    def get_epoch_membership(self, run_id: str, system: str, epoch: int, corpus: str) -> List[Tuple[str, str]]:
        """A round's (program, schedule) pairs in recorded order: its exact training set, cache hits included."""
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT program, schedule FROM sample_epochs WHERE run_id = ? AND system = ? AND epoch = ? "
                "AND corpus = ? ORDER BY id", (run_id, system, epoch, corpus)).fetchall()
        return [(row[0], row[1]) for row in rows]

    def max_recorded_epoch(self, run_id: str, system: str) -> Optional[int]:
        """The last epoch `run_id` recorded membership for, or None if it has none."""
        with sqlite3.connect(self.db_path) as conn:
            row = conn.execute("SELECT MAX(epoch) FROM sample_epochs WHERE run_id = ? AND system = ?",
                               (run_id, system)).fetchone()
        return row[0] if row and row[0] is not None else None

    def delete_system_data(self, system: str) -> Dict[str, int]:
        """Delete one system's results, failures and round ledger, and no other's; returns rows deleted per table."""
        deleted: Dict[str, int] = {}
        with sqlite3.connect(self.db_path) as conn:
            for table in ("execution_results", "failed_schedules", "sample_epochs"):
                deleted[table] = conn.execute(f"DELETE FROM {table} WHERE system = ?", (system,)).rowcount
            conn.commit()
        return deleted

    def get_system_data(
        self,
        system: str,
        program: Optional[str] = None,
        input: Optional[str] = None,
        success_only: bool = False
    ) -> List[Dict[str, Any]]:
        """A system's execution records in every context: for analysis and export, never a cache."""
        query = "SELECT * FROM execution_results WHERE system = ?"
        params = [system]
        if program:
            query += " AND program = ?"
            params.append(program)
        if input:
            query += " AND input = ?"
            params.append(input)
        if success_only:
            query += " AND success = 1"
        query += " ORDER BY timestamp DESC"

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            record = dict(row)
            try:
                record['config'] = json.loads(record['config_json']) if record.get('config_json') else None
            except json.JSONDecodeError:
                record['config'] = None
            record['success'] = bool(record['success'])
            results.append(record)
        return results

    def get_statistics(self, system: Optional[str] = None) -> Dict[str, Any]:
        """Return aggregate statistics; pass system= to scope to one system, or None for global stats."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            if system:
                cursor.execute("""
                    SELECT
                        COUNT(*) as total,
                        SUM(success) as successful,
                        COUNT(*) - SUM(success) as failed,
                        COUNT(DISTINCT program) as programs,
                        COUNT(DISTINCT input) as inputs,
                        AVG(runtime_ms) as avg_runtime_ms
                    FROM execution_results
                    WHERE system = ? AND success = 1
                """, (system,))
            else:
                cursor.execute("""
                    SELECT
                        COUNT(*) as total,
                        SUM(success) as successful,
                        COUNT(*) - SUM(success) as failed,
                        COUNT(DISTINCT system) as systems,
                        COUNT(DISTINCT program) as programs,
                        COUNT(DISTINCT input) as inputs,
                        AVG(runtime_ms) as avg_runtime_ms
                    FROM execution_results
                    WHERE success = 1
                """)
            row = cursor.fetchone()

        if system:
            return {
                'system': system,
                'total_executions': row[0],
                'successful': row[1],
                'failed': row[2],
                'programs': row[3],
                'inputs': row[4],
                'avg_runtime_ms': row[5] if row[5] else 0.0
            }
        else:
            return {
                'total_executions': row[0],
                'successful': row[1],
                'failed': row[2],
                'systems': row[3],
                'programs': row[4],
                'inputs': row[5],
                'avg_runtime_ms': row[6] if row[6] else 0.0
            }

    def export_to_csv(
        self,
        output_path: str,
        system: Optional[str] = None,
        program: Optional[str] = None,
        success_only: bool = False
    ) -> None:
        """Export execution results to CSV, optionally filtered by system/program/success."""
        if system:
            data = self.get_system_data(system, program=program, success_only=success_only)
        else:
            query = "SELECT * FROM execution_results WHERE 1=1"
            params = []
            if program:
                query += " AND program = ?"
                params.append(program)
            if success_only:
                query += " AND success = 1"
            query += " ORDER BY timestamp DESC"

            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(query, params).fetchall()

            data = [dict(row) for row in rows]
            for record in data:
                if 'matrix' in record and 'input' not in record:
                    record['input'] = record.pop('matrix')

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, 'w', newline='') as f:
            if data:
                fieldnames = list(data[0].keys())
                if 'config_json' in fieldnames:
                    fieldnames.remove('config_json')
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                for record in data:
                    writer.writerow({k: v for k, v in record.items() if k != 'config_json'})

    def record_al_run(self, stats: Dict[str, Any]) -> Optional[int]:
        """Insert an active learning run summary into active_learning_runs. Returns row id."""
        exec_enabled = stats.get('exec_sticky_enabled')
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute("""
                INSERT INTO active_learning_runs (
                    run_timestamp, completion_reason, epochs_completed,
                    total_time_s, total_collection_s, total_training_s,
                    final_total_samples, final_hit_rate, best_speedup,
                    training_type, num_epochs_config, model_save_dir,
                    samples_per_epoch_json, hit_rate_per_epoch_json,
                    speedup_per_epoch_json,
                    collection_time_per_epoch_json, training_time_per_epoch_json,
                    exec_sticky_enabled, exec_sticky_coverage,
                    exec_sticky_from_data_per_epoch_json,
                    exec_sticky_from_fallback_per_epoch_json,
                    skipped_input_count, skipped_inputs_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                stats.get('timestamp', datetime.now().isoformat()),
                stats.get('completion_reason'),
                stats.get('epochs_completed'),
                stats.get('total_time_s'),
                stats.get('total_collection_s'),
                stats.get('total_training_s'),
                stats.get('final_total_samples'),
                stats.get('final_hit_rate'),
                stats.get('best_speedup'),
                stats.get('training_type'),
                stats.get('num_epochs_config'),
                stats.get('model_save_dir'),
                json.dumps(stats.get('samples_per_epoch', [])),
                json.dumps(stats.get('hit_rate_per_epoch', [])),
                json.dumps(stats.get('speedup_per_epoch', [])),
                json.dumps(stats.get('collection_time_per_epoch_s', [])),
                json.dumps(stats.get('training_time_per_epoch_s', [])),
                1 if exec_enabled else (0 if exec_enabled is not None else None),
                stats.get('exec_sticky_coverage'),
                json.dumps(stats.get('exec_sticky_from_data_per_epoch', [])),
                json.dumps(stats.get('exec_sticky_from_fallback_per_epoch', [])),
                stats.get('skipped_input_count', 0),
                json.dumps(stats.get('skipped_inputs', {})),
            ))
            conn.commit()
            return cur.lastrowid

    def get_al_runs(
        self,
        limit: int = 50,
        training_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return recent active learning run summaries, newest first."""
        query = "SELECT * FROM active_learning_runs WHERE 1=1"
        params: List[Any] = []
        if training_type:
            query += " AND training_type = ?"
            params.append(training_type)
        query += " ORDER BY created_at DESC"
        if limit > 0:
            query += f" LIMIT {int(limit)}"

        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()

        results = []
        for row in rows:
            record = dict(row)
            for json_col in (
                'samples_per_epoch_json',
                'hit_rate_per_epoch_json',
                'speedup_per_epoch_json',
                'collection_time_per_epoch_json',
                'training_time_per_epoch_json',
                'exec_sticky_from_data_per_epoch_json',
                'exec_sticky_from_fallback_per_epoch_json',
            ):
                raw = record.pop(json_col, None)
                key = json_col.replace('_json', '')
                try:
                    record[key] = json.loads(raw) if raw else []
                except json.JSONDecodeError:
                    record[key] = []
            if 'exec_sticky_enabled' in record and record['exec_sticky_enabled'] is not None:
                record['exec_sticky_enabled'] = bool(record['exec_sticky_enabled'])
            results.append(record)
        return results

    def get_training_dataset(
        self,
        system: str,
        program: Optional[str] = None,
        min_samples: int = 0
    ) -> Tuple[List[str], List[float]]:
        """Return (schedules, runtimes) for successful executions; raises if fewer than min_samples."""
        data = self.get_system_data(system, program=program, success_only=True)

        if len(data) < min_samples:
            raise ValueError(
                f"Insufficient data for {system}: {len(data)} samples, "
                f"need at least {min_samples}"
            )

        schedules = [record['schedule'] for record in data]
        runtimes = [record['runtime_ms'] for record in data if record['runtime_ms'] is not None]
        valid_data = [(s, r) for s, r in zip(schedules, runtimes) if r is not None]
        schedules, runtimes = zip(*valid_data) if valid_data else ([], [])

        return list(schedules), list(runtimes)


def _tracks_acquisition(conn: sqlite3.Connection) -> bool:
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                    "AND name = 'session_meta'").fetchone() is None:
        return False
    row = conn.execute("SELECT value FROM session_meta WHERE key = 'acquisition'").fetchone()
    return row is not None and row[0] == 'tracked'


def read_acquisitions(db_path: str, table: str = 'training_samples'
                      ) -> List[Tuple[str, str, float, Optional[int], Optional[int], Optional[str]]]:
    """A session DB's rows with first_epoch, selections and first_selector, read-only; refused if untracked."""
    assert table in ('training_samples', 'val_samples'), f"Unknown table: {table}"
    import contextlib
    with contextlib.closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
        if not _tracks_acquisition(conn):
            raise ValueError(f"{db_path}: this session DB does not record the round each pair was first had in")
        return conn.execute(f"SELECT input, schedule, runtime_ms, first_epoch, selections, first_selector "
                            f"FROM {table} ORDER BY input, schedule").fetchall()


class SessionDatabase:
    """A run's samples: `epoch` is the last round that selected a pair, `first_epoch` the first to label it."""

    _ACQUISITION_COLUMNS = (("first_epoch", "INTEGER"), ("selections", "INTEGER"), ("first_selector", "TEXT"))
    _TABLES = ("training_samples", "val_samples")

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._schema_ok = False
        self._init()

    def _init(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            fresh = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' "
                                 "AND name = 'training_samples'").fetchone() is None
            for table in self._TABLES:
                conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                        input    TEXT NOT NULL,
                        schedule TEXT NOT NULL,
                        runtime_ms REAL NOT NULL,
                        epoch    INTEGER,          -- last round that selected it; NULL = pre-existing
                        first_epoch INTEGER,       -- first round it was had in; NULL = pre-existing
                        selections INTEGER,        -- rounds that selected it
                        first_selector TEXT,
                        PRIMARY KEY (input, schedule)
                    )
                """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_train_input "
                "ON training_samples(input)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_val_input "
                "ON val_samples(input)"
            )
            if fresh:
                conn.execute("CREATE TABLE IF NOT EXISTS session_meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT OR IGNORE INTO session_meta VALUES ('acquisition', 'tracked')")
                self._schema_ok = True
            conn.commit()

    def _writable(self, conn: sqlite3.Connection) -> None:
        """Before a write: add the acquisition columns to a DB that predates them (once)."""
        if self._schema_ok:
            return
        for table in self._TABLES:
            have = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
            for col, kind in self._ACQUISITION_COLUMNS:
                if col not in have:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
        conn.execute("CREATE TABLE IF NOT EXISTS session_meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT OR IGNORE INTO session_meta VALUES ('acquisition', 'untracked')")
        self._schema_ok = True

    def tracks_acquisition(self) -> bool:
        """True when every row's first round is known: the DB was created with the columns."""
        with sqlite3.connect(self.db_path) as conn:
            return _tracks_acquisition(conn)

    def acquisitions(self, table: str = 'training_samples'
                     ) -> List[Tuple[str, str, float, Optional[int], Optional[int], Optional[str]]]:
        return read_acquisitions(self.db_path, table)

    def add_train_sample(
        self,
        input_name: str,
        schedule: str,
        runtime_ms: float,
        epoch: Optional[int] = None,
        selector: Optional[str] = None,
    ) -> bool:
        """Upsert a training sample; updates epoch only when the new epoch is later. Returns True if newly inserted."""
        with sqlite3.connect(self.db_path) as conn:
            self._writable(conn)
            existed = conn.execute(
                "SELECT 1 FROM training_samples WHERE input = ? AND schedule = ?",
                (input_name, schedule)).fetchone() is not None
            conn.execute(
                "INSERT INTO training_samples "
                "(input, schedule, runtime_ms, epoch, first_epoch, selections, first_selector) "
                "VALUES (?, ?, ?, ?, ?, 1, ?) "
                "ON CONFLICT(input, schedule) DO UPDATE SET epoch = "
                "  CASE WHEN excluded.epoch IS NOT NULL "
                "            AND (training_samples.epoch IS NULL "
                "                 OR excluded.epoch > training_samples.epoch) "
                "       THEN excluded.epoch "
                "       ELSE training_samples.epoch END, "
                "  selections = training_samples.selections + 1",
                (input_name, schedule, runtime_ms, epoch, epoch, selector),
            )
            conn.commit()
            return not existed

    def add_val_sample(
        self,
        input_name: str,
        schedule: str,
        runtime_ms: float,
        epoch: Optional[int] = None,
        selector: Optional[str] = None,
    ) -> bool:
        """Insert or update a validation sample.  Returns True if newly inserted."""
        with sqlite3.connect(self.db_path) as conn:
            self._writable(conn)
            existed = conn.execute(
                "SELECT 1 FROM val_samples WHERE input = ? AND schedule = ?",
                (input_name, schedule)).fetchone() is not None
            conn.execute(
                "INSERT INTO val_samples "
                "(input, schedule, runtime_ms, epoch, first_epoch, selections, first_selector) "
                "VALUES (?, ?, ?, ?, ?, 1, ?) "
                "ON CONFLICT(input, schedule) DO UPDATE SET epoch = "
                "  CASE WHEN excluded.epoch IS NOT NULL "
                "            AND (val_samples.epoch IS NULL "
                "                 OR excluded.epoch > val_samples.epoch) "
                "       THEN excluded.epoch "
                "       ELSE val_samples.epoch END, "
                "  selections = val_samples.selections + 1",
                (input_name, schedule, runtime_ms, epoch, epoch, selector),
            )
            conn.commit()
            return not existed

    def bulk_add_train_samples(
        self,
        samples: List[Tuple[str, str, float]],
        epoch: Optional[int] = None,
    ) -> int:
        """Bulk-insert (input, schedule, runtime_ms) tuples; epoch=None marks as pre-existing. Returns insert count."""
        with sqlite3.connect(self.db_path) as conn:
            self._writable(conn)
            cur = conn.executemany(
                "INSERT OR IGNORE INTO training_samples "
                "(input, schedule, runtime_ms, epoch, first_epoch, selections) VALUES (?, ?, ?, ?, ?, ?)",
                [(s[0], s[1], s[2], epoch, epoch, 0 if epoch is None else 1) for s in samples],
            )
            conn.commit()
            return cur.rowcount

    def bulk_add_val_samples(
        self,
        samples: List[Tuple[str, str, float]],
        epoch: Optional[int] = None,
    ) -> int:
        """Bulk-insert (input, schedule, runtime_ms) tuples into val_samples."""
        with sqlite3.connect(self.db_path) as conn:
            self._writable(conn)
            cur = conn.executemany(
                "INSERT OR IGNORE INTO val_samples "
                "(input, schedule, runtime_ms, epoch, first_epoch, selections) VALUES (?, ?, ?, ?, ?, ?)",
                [(s[0], s[1], s[2], epoch, epoch, 0 if epoch is None else 1) for s in samples],
            )
            conn.commit()
            return cur.rowcount

    def get_train_samples(
        self,
        input_name: str,
        min_epoch: Optional[int] = None,
        max_runtime_ms: float = 1000.0,
    ) -> List[Tuple[str, float]]:
        """(schedule, runtime_ms) pairs of an input: all rows, or those selected in an epoch >= min_epoch."""
        if min_epoch is None:
            query = (
                "SELECT schedule, runtime_ms FROM training_samples "
                "WHERE input = ? AND runtime_ms < ?"
            )
            params: tuple = (input_name, max_runtime_ms)
        else:
            query = (
                "SELECT schedule, runtime_ms FROM training_samples "
                "WHERE input = ? "
                "AND epoch IS NOT NULL AND epoch >= ? "
                "AND runtime_ms < ?"
            )
            params = (input_name, min_epoch, max_runtime_ms)

        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(query, params).fetchall()

    def get_val_samples(
        self,
        input_name: str,
        min_epoch: Optional[int] = None,
        max_runtime_ms: float = 1000.0,
    ) -> List[Tuple[str, float]]:
        """(schedule, runtime_ms) validation pairs: all rows, or those selected in an epoch >= min_epoch."""
        with sqlite3.connect(self.db_path) as conn:
            if min_epoch is None:
                return conn.execute(
                    "SELECT schedule, runtime_ms FROM val_samples "
                    "WHERE input = ? AND runtime_ms < ?",
                    (input_name, max_runtime_ms),
                ).fetchall()
            else:
                return conn.execute(
                    "SELECT schedule, runtime_ms FROM val_samples "
                    "WHERE input = ? AND epoch IS NOT NULL AND epoch >= ? AND runtime_ms < ?",
                    (input_name, min_epoch, max_runtime_ms),
                ).fetchall()

    def get_schedules_by_max_epoch(
        self,
        input_name: str,
        max_epoch: Optional[int] = None,
        table: str = 'training_samples',
        max_runtime_ms: float = 1000.0,
    ) -> List[Tuple[str, float]]:
        """(schedule, runtime_ms) first had by round max_epoch, with pre-existing rows; an untracked DB uses `epoch`."""
        assert table in ('training_samples', 'val_samples'), f"Unknown table: {table}"
        with sqlite3.connect(self.db_path) as conn:
            if max_epoch is None:
                return conn.execute(
                    f"SELECT schedule, runtime_ms FROM {table} "
                    "WHERE input = ? AND runtime_ms < ?",
                    (input_name, max_runtime_ms),
                ).fetchall()
            else:
                col = self.explored_by()
                return conn.execute(
                    f"SELECT schedule, runtime_ms FROM {table} "
                    "WHERE input = ? AND runtime_ms < ? "
                    f"AND ({col} IS NULL OR {col} <= ?)",
                    (input_name, max_runtime_ms, max_epoch),
                ).fetchall()

    def explored_by(self) -> str:
        """The round a row was explored in: column `first_epoch` when recorded, else `epoch` (its last selection)."""
        return 'first_epoch' if self.tracks_acquisition() else 'epoch'

    def get_all_explored_schedules(
        self,
        max_epoch: Optional[int] = None,
        table: str = 'training_samples',
    ) -> List[str]:
        """The unique schedules explored up to max_epoch (as get_schedules_by_max_epoch), for inputs with no rows."""
        assert table in ('training_samples', 'val_samples'), f"Unknown table: {table}"
        with sqlite3.connect(self.db_path) as conn:
            if max_epoch is None:
                rows = conn.execute(
                    f"SELECT DISTINCT schedule FROM {table}"
                ).fetchall()
            else:
                col = self.explored_by()
                rows = conn.execute(
                    f"SELECT DISTINCT schedule FROM {table} "
                    f"WHERE {col} IS NULL OR {col} <= ?",
                    (max_epoch,),
                ).fetchall()
        return [r[0] for r in rows]

    def inputs(self, table: str) -> Set[str]:
        """Every input with at least one row in `table`, whatever its epoch or runtime."""
        assert table in ('training_samples', 'val_samples'), f"Unknown table: {table}"
        with sqlite3.connect(self.db_path) as conn:
            return {r[0] for r in conn.execute(f"SELECT DISTINCT input FROM {table}")}

    def count_train_samples(self, input_name: str) -> int:
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM training_samples WHERE input = ?",
                (input_name,),
            ).fetchone()[0]


_global_db: Optional[ExecutionDatabase] = None


def _schema_version(conn: sqlite3.Connection) -> int:
    """0 for an empty DB, 1 for one made before schema versions, else the stored version."""
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    if "schema_version" in tables:
        row = conn.execute("SELECT MAX(version) FROM schema_version").fetchone()
        return int(row[0]) if row and row[0] is not None else 1
    return 1 if "execution_results" in tables else 0


def _add_column(conn: sqlite3.Connection, table: str, col: str, coldef: str) -> None:
    if col not in {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {coldef}")


def _migrate_1_to_2(conn: sqlite3.Connection) -> None:
    """Keys, provenance, lineage and cost; keyed unique indexes; the inputs table. Old rows (NULL keys) never match."""
    for col, coldef in _V2_RESULT_COLUMNS:
        _add_column(conn, "execution_results", col, coldef)
    for col, coldef in _V2_FAILED_COLUMNS:
        _add_column(conn, "failed_schedules", col, coldef)
    conn.execute("DROP INDEX IF EXISTS idx_unique_execution")
    conn.execute("DROP INDEX IF EXISTS idx_failed_schedules_unique")
    keys = ", ".join(_KEY_NAMES)
    conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_unique_measurement ON execution_results({keys})")
    conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_failed_unique ON failed_schedules({keys})")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_results_context ON execution_results"
                 "(system, program, platform, build_id, protocol, numcore)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS inputs (
            name TEXT PRIMARY KEY,
            path TEXT NOT NULL,
            bytes INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            sha256 TEXT NOT NULL
        )
    """)


def _migrate_2_to_3(conn: sqlite3.Connection) -> None:
    """The measurement service: request, attempt, session and ingest time on rows; its tables; the pinned context."""
    for table in ("execution_results", "failed_schedules"):
        for col, coldef in _V3_COLUMNS:
            _add_column(conn, table, col, coldef)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS service_pins (
            program TEXT NOT NULL,
            protocol TEXT NOT NULL,
            timing_host TEXT NOT NULL,
            context_json TEXT NOT NULL,
            context_sha256 TEXT NOT NULL,
            run TEXT,
            pinned_at TEXT NOT NULL,
            PRIMARY KEY (program, protocol)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS service_requests (
            request_id TEXT PRIMARY KEY,
            run TEXT NOT NULL,
            content_key TEXT NOT NULL,
            system TEXT NOT NULL,
            program TEXT NOT NULL,
            input TEXT NOT NULL,
            input_key TEXT NOT NULL,
            schedules INTEGER NOT NULL,
            body_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            state TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_service_requests_key ON service_requests(run, content_key)")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS service_attempts (
            run TEXT NOT NULL,
            seq INTEGER NOT NULL,
            request_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            positions_json TEXT NOT NULL,
            learner_session TEXT NOT NULL,
            submitted_at TEXT NOT NULL,
            state TEXT NOT NULL,
            worker_session TEXT,
            closed_at TEXT,
            PRIMARY KEY (run, seq)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS service_ingest (
            request_id TEXT NOT NULL,
            attempt INTEGER NOT NULL,
            run TEXT NOT NULL,
            seq INTEGER NOT NULL,
            kind TEXT NOT NULL,
            worker_session TEXT,
            log_bytes INTEGER,
            log_sha256 TEXT,
            outcomes_json TEXT,
            ingested_at TEXT NOT NULL,
            UNIQUE (run, seq)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS service_late (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run TEXT NOT NULL,
            seq INTEGER NOT NULL,
            request_id TEXT,
            attempt INTEGER,
            source TEXT NOT NULL,
            schedule_index INTEGER,
            status TEXT,
            runtime_ms REAL,
            detail TEXT,
            seen_at TEXT NOT NULL
        )
    """)


def _migrate_3_to_4(conn: sqlite3.Connection) -> None:
    """Evaluation records: a row per pass and per timed candidate, in tables no cache lookup reads."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS eval_runs (
            eval_id TEXT PRIMARY KEY,
            system TEXT NOT NULL,
            program TEXT NOT NULL,
            phase TEXT NOT NULL,
            model TEXT,
            context_json TEXT NOT NULL,
            config_json TEXT,
            started_at TEXT NOT NULL,
            finished_at TEXT,
            summary_json TEXT
        )
    """)
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS eval_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            eval_id TEXT NOT NULL,
            system TEXT NOT NULL,
            program TEXT NOT NULL,
            input TEXT NOT NULL,
            input_key TEXT NOT NULL,
            rank INTEGER NOT NULL,
            schedule TEXT NOT NULL,
            status TEXT NOT NULL,
            runtime_ms REAL,
            detail TEXT,
            baseline_ms REAL,
            platform TEXT NOT NULL,
            build_id TEXT NOT NULL,
            protocol TEXT NOT NULL,
            numcore INTEGER NOT NULL,
            host TEXT,
            evidence_type TEXT,
            experiment TEXT,
            {", ".join(f"{c} {'INTEGER' if c == 'repetitions' else 'REAL'}" for c in _COST)},
            measured_at TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_eval_results_run ON eval_results(eval_id, input, rank)")


def _migrate_4_to_5(conn: sqlite3.Connection) -> None:
    """Spend per run: run id on result and failure rows; lineage, cost, attempts on failures. Old rows keep NULLs."""
    for table in ("execution_results", "failed_schedules"):
        _add_column(conn, table, "run_id", "TEXT")
    for col, coldef in _V5_FAILED_COLUMNS:
        _add_column(conn, "failed_schedules", col, coldef)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_results_run ON execution_results(run_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_failed_run ON failed_schedules(run_id)")


def _migrate_5_to_6(conn: sqlite3.Connection) -> None:
    """The round ledger: `epoch` trains on the round (0 bootstrap, k + 1 after epoch k), scoped by run_id."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sample_epochs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            epoch INTEGER NOT NULL,
            corpus TEXT NOT NULL,
            system TEXT NOT NULL,
            program TEXT NOT NULL,
            input TEXT NOT NULL,
            schedule TEXT NOT NULL,
            recorded_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_sample_epochs_unique "
                 "ON sample_epochs(run_id, epoch, corpus, system, program, input, schedule)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_sample_epochs_round ON sample_epochs(run_id, system, epoch, corpus)")


_MIGRATIONS = {1: _migrate_1_to_2, 2: _migrate_2_to_3, 3: _migrate_3_to_4, 4: _migrate_4_to_5,
               5: _migrate_5_to_6}


def check_lineage(lineage: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The lineage fields a row may carry; unknown ones fail (before a remote measurement, not at its ingest)."""
    return _checked_fields("lineage", lineage, _LINEAGE)


def _checked_fields(what: str, values: Optional[Dict[str, Any]], allowed: Tuple[str, ...]) -> Dict[str, Any]:
    if not values:
        return {}
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {what} fields {sorted(unknown)}; expected some of {list(allowed)}")
    return dict(values)


_CONTEXTS: Dict[Tuple[int, str], MeasurementContext] = {}


def use_executor(executor: Any, program_artifact: str, inputs: Dict[str, str]) -> ExecutionDatabase:
    """The global DB under this executor's context with these inputs registered, for tools outside the pipeline."""
    key = (id(executor), program_artifact)
    if key not in _CONTEXTS:
        _CONTEXTS[key] = executor.context(program_artifact)
    db = get_global_db()
    db.set_context(_CONTEXTS[key])
    db.register_inputs(inputs)
    return db


def get_global_db() -> ExecutionDatabase:
    """Get or create the global execution database instance."""
    global _global_db
    if _global_db is None:
        _global_db = ExecutionDatabase()
    return _global_db
