"""The clean-start guard (training.clean_start: true): the run trains only on labels it measured itself."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from ...utils.interrupts import RunRefused

RECORD = "clean_start.json"


class CleanStartRefused(RunRefused):
    """A clean start was asked for and the run would not start clean; nothing was measured."""


def check(db: Any, config: Any, run_id: str, resume_init: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The checks made, for the log and the record; raises CleanStartRefused."""
    census = db.row_census()
    pretrained = getattr(config, "pretrained_model_path", None)
    rec: Dict[str, Any] = {
        "db": os.path.abspath(db.db_path), "run_id": run_id, "resumed": resume_init is not None,
        "tables": census["tables"], "pretrained_model_path": pretrained,
        "active_window_size": getattr(config, "active_window_size", None),
    }
    problems: List[str] = []
    if pretrained:
        problems.append(f"pretrained_model_path is set ({pretrained}); a clean start trains from scratch")
    if resume_init is None:
        nonempty = {t: n for t, n in census["tables"].items() if n}
        if nonempty:
            problems.append("the execution DB is not empty (" + ", ".join(f"{t} {n}" for t, n in nonempty.items())
                            + "); a clean start needs a new DB")
    else:
        rec["own_results"] = census["results_by_run"].get(run_id, 0)
        rec["own_failures"] = census["failures_by_run"].get(run_id, 0)
        for what, key in (("result", "results_by_run"), ("failure", "failures_by_run")):
            other = {r: n for r, n in census[key].items() if r != run_id}
            if other:
                problems.append(f"{sum(other.values())} {what} row(s) belong to another run or to none ("
                                + ", ".join(f"{r or 'no run'}: {n}" for r, n in sorted(other.items(), key=str))
                                + ")")
        cached_n, failed_n = int(resume_init.get("cached_n") or 0), len(resume_init.get("failed") or ())
        rec["startup_served"] = {"cached": cached_n, "failures": failed_n}
        if cached_n or failed_n:
            problems.append(f"the run's start-up was served {cached_n} cached measurement(s) and {failed_n} "
                            f"failure(s): it did not start clean")
    rec["passed"] = not problems
    if problems:
        raise CleanStartRefused(f"clean_start: refused for DB {rec['db']}: " + "; ".join(problems))
    return rec


def check_served(cached_n: int, failed_n: int, db_path: str) -> None:
    """The fresh start's cache view: with a clean start nothing may be served or pre-loaded."""
    if cached_n or failed_n:
        raise CleanStartRefused(f"clean_start: the DB {db_path} served {cached_n} cached measurement(s) and "
                                f"{failed_n} failure(s) at start-up; rows were written after the check")


def describe(rec: Dict[str, Any]) -> str:
    """One line for the run's log."""
    rows = ", ".join(f"{t} {n}" for t, n in rec["tables"].items())
    if rec["resumed"]:
        rows += (f"; result and failure rows all this run's ({rec['own_results']} and {rec['own_failures']}); "
                 f"start-up served {rec['startup_served']['cached']} cached, {rec['startup_served']['failures']} failed")
    return (f"Clean start checked: DB {rec['db']}: {rows}; pretrained weights: none; "
            f"nothing to pre-load (active_window_size {rec['active_window_size']})")


def write(run_dir: str, rec: Dict[str, Any]) -> str:
    """Append this session's check to the run's record (one entry per session)."""
    path = os.path.join(run_dir, RECORD)
    doc: Dict[str, Any] = {"checks": []}
    if os.path.exists(path):
        with open(path) as f:
            doc = json.load(f)
    doc["checks"].append(rec)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=2, sort_keys=True)
        f.write("\n")
    os.replace(tmp, path)
    return path
