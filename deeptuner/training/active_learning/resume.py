"""Checkpoint and resume at round boundaries: a resumed session restores round r and re-runs r + 1, same seed."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ...utils.interrupts import RESUMABLE_EXIT, MeasurerUnavailable, RunInterrupted, RunRefused  # noqa: F401

SESSIONS = "sessions.json"
RESUME_DIR = "resume"
LATEST = "LATEST"
INIT = "init.pth"
STATE = "state.pth"
SESSION_DB = "session.db"
BEST = "best_model_speedup.pth"
SCHEMA = 1
COMMAND_KEYS = ("test_model", "resume")
UNFINISHED = ("oom", "cuda_error")
EXTENDABLE = ("max_epochs",)


class ResumeRefused(RunRefused):
    """The run cannot be resumed as asked; nothing was changed."""


@dataclass
class ResumeSpec:
    """What `train ... --resume RUN_DIR` asks for."""
    run_dir: str
    allow_code_change: bool = False
    extend_rounds: Optional[int] = None

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> Optional["ResumeSpec"]:
        if not d:
            return None
        n = d.get("extend_rounds")
        if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            raise ResumeRefused(f"--extend-rounds {n!r}: expected a positive integer")
        return cls(os.path.abspath(str(d["run_dir"])), bool(d.get("allow_code_change")), n)


def now_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts).astimezone().isoformat(timespec="seconds")


def config_sha256(cfg: Optional[Dict[str, Any]]) -> Optional[str]:
    """sha256 of the run's resolved config, without the keys that only steer the command."""
    if cfg is None:
        return None
    body = {k: v for k, v in cfg.items() if k not in COMMAND_KEYS}
    text = json.dumps(body, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def cache_digest(items: Dict[Tuple[str, str], float]) -> str:
    """Order-free digest of a label cache's entries."""
    h = hashlib.sha256()
    for (name, sched), ms in sorted(items.items()):
        h.update(f"{name}\t{sched}\t{float(ms)!r}\n".encode())
    return h.hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fsync_write(path: str, data: bytes) -> None:
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: str, doc: Dict[str, Any]) -> None:
    _fsync_write(path, (json.dumps(doc, indent=1, default=str) + "\n").encode())


def read_json(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def read_sessions(run_dir: str) -> Dict[str, Any]:
    path = os.path.join(run_dir, SESSIONS)
    if not os.path.exists(path):
        return {"schema": SCHEMA, "run_id": None, "sessions": [], "gaps": []}
    return read_json(path)


def write_sessions(run_dir: str, doc: Dict[str, Any]) -> None:
    doc = dict(doc)
    doc["gaps"] = gaps(doc.get("sessions") or [])
    write_json(os.path.join(run_dir, SESSIONS), doc)


def gaps(sessions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The time between one session's end and the next one's start: listed, not counted."""
    out = []
    for a, b in zip(sessions, sessions[1:]):
        if a.get("ended_ts") is None or b.get("started_ts") is None:
            continue
        out.append({"after_session": a["session"], "gap_s": round(float(b["started_ts"]) - float(a["ended_ts"]), 3),
                    "end_estimated": bool(a.get("end_estimated"))})
    return out


def session_wall_s(s: Dict[str, Any]) -> Optional[float]:
    """A session's own wall time: its start-up and its rounds, up to its end."""
    if s.get("wall_s") is not None:
        return float(s["wall_s"])
    if s.get("ended_ts") is None or s.get("train_started_ts") is None:
        return None
    return round(float(s.get("startup_s") or 0.0) + float(s["ended_ts"]) - float(s["train_started_ts"]), 3)


def last_db_row_ts(db_path: str, run_id: str) -> Optional[float]:
    """When the run last wrote a result or failure row, as a Unix time."""
    best: Optional[float] = None
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            for sql in ("SELECT MAX(timestamp) FROM execution_results WHERE run_id = ?",
                        "SELECT MAX(last_seen) FROM failed_schedules WHERE run_id = ?"):
                (v,) = conn.execute(sql, (run_id,)).fetchone()
                if v:
                    try:
                        t = datetime.fromisoformat(str(v)).timestamp()
                    except ValueError:
                        continue
                    best = t if best is None else max(best, t)
    except sqlite3.Error:
        return None
    return best


def close_crashed(s: Dict[str, Any], db_path: Optional[str], run_id: str) -> None:
    """A session without an end record ends at its last checkpoint or last DB row, whichever is later."""
    if s.get("ended_ts") is not None:
        return
    signs = [t for t in (s.get("alive_ts"), last_db_row_ts(db_path, run_id) if db_path else None,
                         s.get("train_started_ts"), s.get("started_ts")) if t is not None]
    end = max(signs) if signs else None
    s.update(ended_ts=end, ended_at=None if end is None else now_iso(end), end_estimated=True,
             ended_by=s.get("ended_by") or "unknown (no end record)")
    s["wall_s"] = session_wall_s(s)


def resume_dir(run_dir: str) -> str:
    return os.path.join(run_dir, RESUME_DIR)


def write_init(run_dir: str, payload: Dict[str, Any]) -> str:
    import torch
    d = resume_dir(run_dir)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, INIT)
    tmp = f"{path}.tmp-{os.getpid()}"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def write_round(run_dir: str, rnd: int, state: Dict[str, Any], session_db: Optional[str],
                best_model: Optional[str]) -> Dict[str, Any]:
    """Write round rnd's checkpoint, then point LATEST at it, then remove older rounds."""
    import torch
    d = resume_dir(run_dir)
    os.makedirs(d, exist_ok=True)
    final = os.path.join(d, f"round_{rnd}")
    tmp = os.path.join(d, f".round_{rnd}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    files: Dict[str, str] = {}
    torch.save(state, os.path.join(tmp, STATE))
    if session_db and os.path.exists(session_db):
        src = sqlite3.connect(session_db)
        dst = sqlite3.connect(os.path.join(tmp, SESSION_DB))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
    if best_model and os.path.exists(best_model):
        shutil.copyfile(best_model, os.path.join(tmp, BEST))
    for name in sorted(os.listdir(tmp)):
        files[name] = sha256_file(os.path.join(tmp, name))
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    pointer = {"schema": SCHEMA, "round": rnd, "dir": os.path.basename(final), "files": files,
               "run_id": state.get("run_id"), "written_at": now_iso()}
    write_json(os.path.join(d, LATEST), pointer)
    for name in os.listdir(d):
        p = os.path.join(d, name)
        if ((name.startswith("round_") and name != os.path.basename(final)) or name.startswith(".round_")) \
                and os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)
    return pointer


def read_latest(run_dir: str) -> Tuple[Dict[str, Any], str]:
    """(LATEST's record, the round's directory), with every file's sha256 checked."""
    d = resume_dir(run_dir)
    path = os.path.join(d, LATEST)
    if not os.path.exists(path):
        raise ResumeRefused(f"{run_dir} has no checkpoint ({os.path.join(RESUME_DIR, LATEST)}): a run "
                            f"interrupted before its first round ended cannot be resumed; start a new one")
    pointer = read_json(path)
    rd = os.path.join(d, pointer["dir"])
    for name, want in (pointer.get("files") or {}).items():
        p = os.path.join(rd, name)
        got = sha256_file(p) if os.path.exists(p) else None
        if got != want:
            raise ResumeRefused(f"checkpoint {rd}: {name} has sha256 {got}, LATEST says {want}")
    if STATE not in (pointer.get("files") or {}):
        raise ResumeRefused(f"checkpoint {rd} has no {STATE}")
    return pointer, rd


def restore_session_db(round_dir: str, session_db: str) -> None:
    """Put the round's copy of the session DB in place, after removing any journal the interrupted session left."""
    for suffix in ("-journal", "-wal", "-shm"):
        try:
            os.remove(session_db + suffix)
        except FileNotFoundError:
            pass
    src = os.path.join(round_dir, SESSION_DB)
    if not os.path.exists(src):
        raise ResumeRefused(f"checkpoint {round_dir} has no {SESSION_DB}")
    tmp = f"{session_db}.tmp-{os.getpid()}"
    shutil.copyfile(src, tmp)
    os.replace(tmp, session_db)


def restore_best(round_dir: str, best_path: str) -> None:
    src = os.path.join(round_dir, BEST)
    if os.path.exists(src):
        tmp = f"{best_path}.tmp-{os.getpid()}"
        shutil.copyfile(src, tmp)
        os.replace(tmp, best_path)
    elif os.path.exists(best_path):
        os.remove(best_path)


@dataclass
class Opened:
    spec: ResumeSpec
    doc: Dict[str, Any]              # sessions.json, the interrupted session closed
    pointer: Dict[str, Any]
    round_dir: str
    round: int
    round_limit: int
    run_id: str
    exact: bool
    code_changed: bool


def _code_differs(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    return (a.get("commit") != b.get("commit")) or bool(a.get("dirty")) or bool(b.get("dirty"))


def open_run(spec: ResumeSpec, *, cfg_sha256: Optional[str], code: Dict[str, Any], training_type: str,
             seed: Optional[int], db_path: Optional[str]) -> Opened:
    """Check that the run in spec.run_dir can be resumed as asked; raise ResumeRefused if not."""
    run_dir = spec.run_dir
    if not os.path.isdir(run_dir):
        raise ResumeRefused(f"--resume {run_dir}: no such run directory")
    if training_type != "activelearn":
        raise ResumeRefused(f"--resume: only active-learning runs resume; this command is {training_type!r}")
    doc = read_sessions(run_dir)
    sessions = doc.get("sessions") or []
    if not sessions:
        raise ResumeRefused(f"{run_dir} has no {SESSIONS}: the run predates checkpoints or never started a round")
    pointer, round_dir = read_latest(run_dir)
    run_id = doc.get("run_id")
    if not run_id or pointer.get("run_id") != run_id:
        raise ResumeRefused(f"{run_dir}: {SESSIONS} names run {run_id}, the checkpoint {pointer.get('run_id')}")
    first, last = sessions[0], sessions[-1]
    if cfg_sha256 != first.get("config_sha256"):
        raise ResumeRefused(f"the config differs from the run's: resolved sha256 {str(cfg_sha256)[:12]}, the run's "
                            f"{str(first.get('config_sha256'))[:12]}; a resumed run keeps its config")
    if last.get("ended_ts") is None and last.get("host") == socket.gethostname() and _pid_alive(last.get("pid")):
        raise ResumeRefused(f"session {last['session']} of this run is still running (pid {last.get('pid')})")
    code_changed = _code_differs(code, last.get("code") or {})
    if code_changed and not spec.allow_code_change:
        raise ResumeRefused(f"the code differs from session {last['session']}'s (commit {str(last.get('code', {}).get('commit'))[:12]}"
                            f"{', dirty' if (last.get('code') or {}).get('dirty') else ''}; now {str(code.get('commit'))[:12]}"
                            f"{', dirty' if code.get('dirty') else ''}): pass --allow-code-change to resume with it")
    stats_path = os.path.join(run_dir, "al_run_stats.json")
    finished = None
    if os.path.exists(stats_path):
        finished = read_json(stats_path).get("completion_reason")
    limit = int(last.get("round_limit"))
    if finished is not None and finished not in UNFINISHED:
        if spec.extend_rounds is None:
            raise ResumeRefused(f"the run finished ({finished}); pass --extend-rounds N to add rounds")
        if finished not in EXTENDABLE:
            raise ResumeRefused(f"the run stopped by {finished}: it met its stopping rule, so it is not extended")
    if spec.extend_rounds is not None:
        if finished is None or finished in UNFINISHED:
            raise ResumeRefused("--extend-rounds: the run has not finished; resume it first, then extend it")
        limit += spec.extend_rounds
    close_crashed(last, db_path, run_id)
    exact = seed is not None and not code_changed
    return Opened(spec, doc, pointer, round_dir, int(pointer["round"]), limit, run_id, exact, code_changed)


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (TypeError, ValueError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def new_session(doc: Dict[str, Any], *, started_ts: float, code: Dict[str, Any], cfg_sha256: Optional[str],
                round_limit: int, resumed_from: Optional[int], spec: Optional[ResumeSpec], exact: bool,
                context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    sessions = doc.setdefault("sessions", [])
    entry = {
        "session": len(sessions) + 1, "started_at": now_iso(started_ts), "started_ts": started_ts,
        "train_started_ts": None, "startup_s": None, "alive_ts": None,
        "ended_at": None, "ended_ts": None, "end_estimated": False, "wall_s": None,
        "host": socket.gethostname(), "pid": os.getpid(), "argv": list(sys.argv),
        "code": {"commit": code.get("commit"), "dirty": code.get("dirty")},
        "config_sha256": cfg_sha256, "context": context,
        "resumed_from_round": resumed_from, "first_round": None if resumed_from is None else resumed_from + 1,
        "last_round": None, "round_limit": round_limit,
        "flags": {"allow_code_change": bool(spec and spec.allow_code_change),
                  "extend_rounds": spec.extend_rounds if spec else None},
        "exact": exact, "inherited_served": 0, "ended_by": None, "detail": None,
    }
    sessions.append(entry)
    return entry


def wall_before(doc: Dict[str, Any], upto: int) -> float:
    """The summed wall time of sessions 1 .. upto - 1."""
    total = 0.0
    for s in (doc.get("sessions") or [])[:upto - 1]:
        w = session_wall_s(s)
        total += float(w or 0.0)
    return total


def keyed_names(names: Iterable[str]) -> List[str]:
    return sorted(set(names))
