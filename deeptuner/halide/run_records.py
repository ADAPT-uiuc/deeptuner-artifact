"""al_run_stats.json and session.db of a finished Halide run, as `records` reads them, from the run's own files."""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Any, Dict, List, Optional

from ..utils.execution_db import SessionDatabase


def ledger_samples(db_path: str) -> Dict[str, Any]:
    """Collected (program, schedule, runtime_ms) per corpus and round, read by system: a ledger may hold two run ids."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        runtimes = {(p, s): ms for p, s, ms in conn.execute(
            "SELECT program, schedule, runtime_ms FROM execution_results WHERE system = 'halide' AND success = 1")}
        ledger = conn.execute("SELECT corpus, epoch, program, schedule FROM sample_epochs "
                              "WHERE system = 'halide' ORDER BY epoch, id").fetchall()
    rounds: Dict[str, Dict[int, List[tuple]]] = {}
    unlabelled = 0
    for corpus, epoch, program, schedule in ledger:
        ms = runtimes.get((program, schedule))
        if ms is None:
            unlabelled += 1
            continue
        rounds.setdefault(corpus, {}).setdefault(int(epoch), []).append((program, schedule, ms))
    return {"rounds": rounds, "unlabelled": unlabelled}


def write_session_db(path: str, rounds: Dict[str, Dict[int, List[tuple]]]) -> None:
    session = SessionDatabase(path)
    for corpus, add, bulk in (("train", session.add_train_sample, session.bulk_add_train_samples),
                              ("val", session.add_val_sample, session.bulk_add_val_samples)):
        seen: set = set()
        for epoch, rows in sorted(rounds.get(corpus, {}).items()):
            new = [r for r in rows if r[:2] not in seen]
            if new:
                bulk(new, epoch=epoch)
            for program, schedule, ms in (r for r in rows if r[:2] in seen):
                add(program, schedule, ms, epoch=epoch)
            seen.update(r[:2] for r in rows)


def _hit_rates(timing: Dict[str, Any]) -> List[float]:
    """Per reading, the share of the samples collected since the last one that cost no benchmark."""
    rates = []
    for entry in timing.get("bench_counters_per_epoch") or []:
        delta = entry.get("delta") or {}
        hits = sum(c.get("cache_hits", 0) + c.get("in_round_repeats", 0) for c in delta.values())
        total = hits + sum(c.get("cache_misses", 0) for c in delta.values())
        if total:
            rates.append(hits / total)
    return rates


def write_run_records(run_dir: str, db_path: str, halide_run_dir: str, run_id: Optional[str], seed: Optional[int],
                      num_epochs: int, training_times_s: List[float]) -> Dict[str, Any]:
    """session.db and al_run_stats.json in `run_dir`. `training_times_s` holds one entry per trained round."""
    with open(os.path.join(halide_run_dir, "timing_metrics.json")) as f:
        timing = json.load(f)
    found = ledger_samples(db_path)
    write_session_db(os.path.join(run_dir, "session.db"), found["rounds"])
    phases = timing.get("phase_sec") or {}
    done = len(training_times_s)
    stats = {
        "run_id": run_id, "seed": seed,
        "completion_reason": "max_epochs" if done >= num_epochs else "stopped",
        "epochs_completed": done,
        "training_time_per_epoch_s": training_times_s,
        "total_collection_s": phases.get("data_collection", 0.0),
        "total_training_s": phases.get("training", 0.0),
        "total_time_s": timing.get("total_wall_sec", 0.0),
        "hit_rate_per_epoch": _hit_rates(timing),
        "ledger_pairs_without_label": found["unlabelled"],
    }
    if found["unlabelled"]:
        print(f"WARNING: {found['unlabelled']} collected pairs have no runtime in the DB; "
              f"session.db leaves them out")
    with open(os.path.join(run_dir, "al_run_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    return stats
