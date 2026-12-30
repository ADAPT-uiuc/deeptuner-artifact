"""Curves: a run's checkpoints on the test list, each placed at the run's spend (al_run_stats.json) when taken."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

KINDS = ("bootstrap", "train", "val")


def _point(spend: Sequence[Mapping[str, Any]], upto: Optional[int]) -> Dict[str, Any]:
    p: Dict[str, Any] = {"measurements": 0, "ok": 0, "failed": 0, "machine_s": 0.0, "costed": 0,
                         "by_kind": {k: 0 for k in KINDS}}
    for e in spend:
        if upto is not None and int(e["round"]) > upto:
            continue
        n = int(e["ok"]) + int(e["failed"])
        p["measurements"] += n
        p["ok"] += int(e["ok"])
        p["failed"] += int(e["failed"])
        p["machine_s"] += float(e["machine_s"])
        p["costed"] += int(e["costed"])
        p["by_kind"][e["kind"]] = p["by_kind"].get(e["kind"], 0) + n
    p["machine_s"] = round(p["machine_s"], 3)
    return p


def axes(stats: Mapping[str, Any]) -> Dict[str, Any]:
    """Per round and at the end, a point on the axes: measurements, machine_s, wall_s (legacy records: stage_s)."""
    if "spend" in stats and "rounds" in stats:
        spend = stats["spend"]
        start = float(stats.get("startup_s") or 0.0)
        rounds: Dict[int, Dict[str, Any]] = {}
        for r in stats["rounds"]:
            p = _point(spend, int(r["round"]))
            p.update(round=int(r["round"]), wall_s=round(start + float(r["end_s"]), 3))
            rounds[int(r["round"])] = p
        final = _point(spend, None)
        last = max(rounds) if rounds else None
        final.update(round=last, wall_s=round(start + float(stats.get("total_time_s") or 0.0), 3))
        return {"source": "run", "rounds": rounds, "final": final}

    labels = list(stats.get("samples_per_epoch") or [])
    coll = list(stats.get("collection_time_per_epoch_s") or [])
    train = list(stats.get("training_time_per_epoch_s") or [])
    pipelined = stats.get("pipelined")
    stage_is = "upper_bound" if pipelined else ("sum" if pipelined is not None else "unknown")
    rounds = {}
    t = 0.0
    for r, n in enumerate(labels):
        t += (coll[r] if r < len(coll) else 0.0) + (train[r] if r < len(train) else 0.0)
        rounds[r] = {"round": r, "measurements": int(n), "ok": None, "failed": None, "machine_s": None,
                     "costed": 0, "by_kind": {"train": int(n)}, "wall_s": None, "stage_s": round(t, 3),
                     "stage_s_is": stage_is}
    final = (dict(rounds[max(rounds)]) if rounds else
             {"round": None, "measurements": 0, "wall_s": None, "stage_s": 0.0, "stage_s_is": stage_is})
    run_wall = stats.get("total_time_s")
    return {"source": "legacy", "rounds": rounds, "final": final,
            "run_wall_s": None if run_wall is None else round(float(run_wall), 3)}


def place(label: str, stats: Mapping[str, Any], ax: Mapping[str, Any]) -> Dict[str, Any]:
    """Where a checkpoint sits on the axes: `final`, `val_best` (at `best_epoch`) or `round_<r>`."""
    if label == "final":
        return dict(ax["final"])
    if label == "val_best":
        r = stats.get("best_epoch")
    elif label.startswith("round_"):
        r = int(label[len("round_"):])
    else:
        raise ValueError(f"no place on the curves for checkpoint {label!r}")
    if r is None or int(r) not in ax["rounds"]:
        raise ValueError(f"checkpoint {label!r}: round {r} is not in the run's record")
    return dict(ax["rounds"][int(r)])


def table(stats: Mapping[str, Any], scored: Mapping[str, Mapping[str, Any]],
          remeasured: Mapping[str, Mapping[str, Any]], evals: Mapping[str, Mapping[str, str]]
          ) -> Dict[str, Any]:
    """The curve table: a checkpoint's place on the axes and, per k, each pass's ITT and scored-only geomean with N."""
    ax = axes(stats)
    rows: List[Dict[str, Any]] = []
    for label in scored:
        s, r = scored[label], remeasured.get(label) or {}
        per_k = {}
        for k, v in s["per_k"].items():
            rv = (r.get("per_k") or {}).get(k) or {}
            per_k[k] = {"itt": v["itt"], "scored": v["scored"], "remeasured_itt": rv.get("itt")}
        rows.append({"checkpoint": label, **place(label, stats, ax), "per_k": per_k,
                     "flow": s.get("flow"), **(evals.get(label) or {})})
    rows.sort(key=lambda x: (x["checkpoint"] != "final", x["checkpoint"] != "val_best",
                             x.get("round") if x.get("round") is not None else -1))
    out = {"axes_source": ax["source"], "run_id": stats.get("run_id"), "checkpoints": rows}
    if "run_wall_s" in ax:
        out["run_wall_s"] = ax["run_wall_s"]
    return out
