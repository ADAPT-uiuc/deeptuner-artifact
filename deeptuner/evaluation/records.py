"""A run's record from its directory alone: rounds, hours, labels, hit rate and share of a reference collection."""
import json
import os
import sqlite3
from typing import Any, Dict, Optional

SAMPLE_TABLES = ("training_samples", "val_samples")
COUNTS = ("all", "train", "programs")


def _labels(session_db: str) -> Dict[str, int]:
    with sqlite3.connect(f"file:{session_db}?mode=ro", uri=True) as conn:
        have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        n = {t: (conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] if t in have else 0)
             for t in SAMPLE_TABLES}
        n["train_programs"] = (conn.execute("SELECT COUNT(DISTINCT input) FROM training_samples").fetchone()[0]
                               if "training_samples" in have else 0)
        return n


def run_record(run_dir: str, reference_labels: Optional[float] = None,
               reference_hours: Optional[float] = None, count: str = "all") -> Dict[str, Any]:
    """Rounds, hours without gaps, labels, hit rate, completion reason; share_pct when reference_labels is given."""
    if count not in COUNTS:
        raise ValueError(f"records: count {count!r}; expected one of {COUNTS}")
    stats_path = os.path.join(run_dir, "al_run_stats.json")
    session_db = os.path.join(run_dir, "session.db")
    for p in (stats_path, session_db):
        if not os.path.exists(p):
            raise FileNotFoundError(f"records: {run_dir} has no {os.path.basename(p)}")
    with open(stats_path) as f:
        st = json.load(f)
    n = _labels(session_db)
    labels = sum(n[t] for t in SAMPLE_TABLES)
    hits = st.get("hit_rate_per_epoch") or []
    rec: Dict[str, Any] = {
        "run_dir": os.path.abspath(run_dir), "run_id": st.get("run_id"), "seed": st.get("seed"),
        "completion_reason": st.get("completion_reason"), "rounds": st.get("epochs_completed"),
        "epochs_trained": len(st.get("training_time_per_epoch_s") or []),
        "collect_h": (st.get("total_collection_s") or 0) / 3600, "train_h": (st.get("total_training_s") or 0) / 3600,
        "total_h": (st.get("total_time_s") or 0) / 3600,
        "labels": labels, "train_labels": n["training_samples"], "validation_labels": n["val_samples"],
        "train_programs": n["train_programs"],
        "counts": count,
        "counted_labels": {"all": labels, "train": n["training_samples"], "programs": n["train_programs"]}[count],
        "hit_rate_last": 100 * hits[-1] if hits else None,
    }
    sp = os.path.join(run_dir, "sessions.json")
    if os.path.exists(sp):
        with open(sp) as f:
            sess = json.load(f)
        rec["sessions"] = len(sess.get("sessions") or [])
        rec["gaps_s"] = sum(float(g.get("gap_s") or 0) for g in sess.get("gaps") or [])
    if reference_labels:
        c = rec["counted_labels"]
        rec["share_pct"] = 100 * c / reference_labels
        rec["fewer"] = reference_labels / c if c else None
    if reference_hours:
        rec["hours_share_pct"] = 100 * (rec["collect_h"] + rec["train_h"]) / reference_hours
    return rec
