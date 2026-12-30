"""Scoring an evaluation pass: per-input top-k, intention to treat over every listed input, the flow, intervals."""
from __future__ import annotations

import json
import math
import random
import sqlite3
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

FILL = 1.0
RULES = ("first_batch", "best_row")
NO_CANDIDATE = "no candidate"          # the model proposed nothing to measure
ALL_FILTERED = "all candidates filtered"
NONE_RAN = "no candidate ran"
NO_BASELINE = "no baseline"
WINNER_FAILED = "winner failed on re-measure"


def geomean(xs: Iterable[float]) -> Optional[float]:
    xs = list(xs)
    if not xs or min(xs) <= 0:
        return None
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def rule_for(measurement_mode: Optional[str]) -> str:
    return "first_batch" if measurement_mode == "batched" else "best_row"


def topk(rows: Iterable[Mapping[str, Any]], ks: Sequence[int], rule: str, kexec: int
         ) -> Tuple[Dict[int, Optional[Dict[str, Any]]], Optional[str]]:
    """An input's top-k: best of its first k ok rows by rank (first of equal minima); with the reason for no score."""
    if rule not in RULES:
        raise ValueError(f"unknown baseline rule {rule!r}; known: {RULES}")
    rows = sorted(rows, key=lambda r: r["rank"])
    if not rows:
        return {k: None for k in ks}, NO_CANDIDATE
    timed = [r for r in rows if r["status"] != "filtered"]
    if not timed:
        return {k: None for k in ks}, ALL_FILTERED
    ok = [r for r in timed if r["status"] == "ok" and (r.get("runtime_ms") or 0) > 0][:kexec]
    if not ok:
        return {k: None for k in ks}, NONE_RAN
    if rule == "first_batch":
        base = next((r["baseline_ms"] for r in timed if r.get("baseline_ms") is not None), None)
    else:
        base = min(ok, key=lambda r: r["runtime_ms"]).get("baseline_ms")
    if base is None or base <= 0:
        return {k: None for k in ks}, NO_BASELINE
    out: Dict[int, Optional[Dict[str, Any]]] = {}
    for k in ks:
        win = min(ok[:k], key=lambda r: r["runtime_ms"])
        out[k] = {"speedup": base / win["runtime_ms"], "runtime_ms": win["runtime_ms"], "baseline_ms": base,
                  "rank": win["rank"], "schedule": win.get("schedule")}
    return out, None


VALID_DEPTH = 10
SLOW = ("timeout", "over_budget")
SLOW_VIEWS = ("budget", "skip")        # how a pick that ran past the budget is counted


def ran_over_budget(row: Mapping[str, Any]) -> bool:
    """A pick past the budget: over_budget, or a timeout in its timed calls (not in loading, packing or compiling)."""
    status = row.get("status")
    if status == "over_budget":
        return True
    if status != "timeout":
        return False
    detail = (row.get("detail") or "").strip()
    if detail.startswith("timeout:"):
        detail = detail[len("timeout:"):].strip()
    return "timed calls" in detail or detail.startswith("process budget: over")


def valid_topk(rows: Iterable[Mapping[str, Any]], ks: Sequence[int], depth: int = VALID_DEPTH,
               slow: str = "skip", budget_ms: Optional[float] = None,
               fixedcsr_ms: Optional[float] = None) -> Dict[str, Any]:
    """Top-k over valid picks ranked below depth: the best of the first k with a time; none means FixedCSR, 1x."""
    if slow not in SLOW_VIEWS:
        raise ValueError(f"valid_topk: slow = {slow!r}; expected one of {list(SLOW_VIEWS)}")
    picks = sorted((r for r in rows if r["rank"] < depth), key=lambda r: r["rank"])
    timed: List[Tuple[Mapping[str, Any], float, bool]] = []
    for r in picks:
        if r["status"] == "ok" and (r.get("runtime_ms") or 0) > 0:
            timed.append((r, float(r["runtime_ms"]), False))
        elif slow == "budget" and ran_over_budget(r):
            if not budget_ms or budget_ms <= 0:
                raise ValueError(f"valid_topk: rank {r['rank']} ran past the budget, and no budget is known "
                                 f"to count it at")
            timed.append((r, float(budget_ms), True))
    base = next((r["baseline_ms"] for r in picks if r.get("baseline_ms") is not None), None)
    if base is None:
        base = fixedcsr_ms
    base = base if base is not None and base > 0 else None
    valid = {id(r) for r, _, _ in timed}
    failed = [(r["rank"], r["status"]) for r in picks if id(r) not in valid]
    seen = {r["rank"] for r in picks}
    failed += [(rank, "not measured") for rank in range(depth) if rank not in seen and picks]
    out: Dict[int, Dict[str, Any]] = {}
    for k in ks:
        if not timed:
            out[k] = {"speedup": 1.0, "time_ms": base, "rank": None, "schedule": None, "used": 0,
                      "at_budget": False}
            continue
        win, t, at_budget = min(timed[:k], key=lambda x: x[1])
        out[k] = {"speedup": base / t if base else None, "time_ms": t, "rank": win["rank"],
                  "schedule": win.get("schedule"), "used": min(k, len(timed)), "at_budget": at_budget}
    return {"per_k": out, "fixedcsr_ms": base, "valid": len(timed), "picks": len(picks),
            "failed": sorted(failed), "at_budget": sorted(r["rank"] for r, _, b in timed if b)}


def valid_failures(per_input: Mapping[str, Mapping[str, Any]], listed: Sequence[str],
                   depth: int = VALID_DEPTH) -> Dict[str, Any]:
    """Failed picks over the listed inputs (ranks 1-based), with the reasons and the slow ones apart."""
    out: Dict[str, Any] = {"matrices": len(listed), "rank-1 failed": 0, "any of top-5 failed": 0,
                           "any of top-10 failed": 0, "failed picks": 0, "of picks": len(listed) * depth,
                           "deepest rank used for top-1": 0, "fewer than 5 valid in top-10": 0,
                           "no valid pick in top-10 (FixedCSR)": 0, "rank-1 slow": 0, "by status": {},
                           "picks counted at the budget": 0, "rank-1 counted at the budget": 0}
    for m in listed:
        v = per_input.get(m) or {"failed": [], "valid": 0, "picks": 0}
        ranks = {rank + 1: st for rank, st in v["failed"]}
        out["picks counted at the budget"] += len(v.get("at_budget") or [])
        out["rank-1 counted at the budget"] += 0 in (v.get("at_budget") or [])
        out["failed picks"] += len(ranks)
        out["rank-1 failed"] += 1 in ranks
        out["rank-1 slow"] += ranks.get(1) in SLOW
        out["any of top-5 failed"] += any(r <= 5 for r in ranks)
        out["any of top-10 failed"] += any(r <= 10 for r in ranks)
        out["no valid pick in top-10 (FixedCSR)"] += v["valid"] == 0
        out["fewer than 5 valid in top-10"] += v["valid"] < 5
        if 1 in ranks and v["valid"]:
            out["deepest rank used for top-1"] = max(out["deepest rank used for top-1"],
                                                     next(r for r in range(1, depth + 1) if r not in ranks))
        for st in ranks.values():
            out["by status"][st] = out["by status"].get(st, 0) + 1
    return out


def valid_summary(per_input: Mapping[str, Mapping[str, Any]], listed: Sequence[str], ks: Sequence[int],
                  depth: int = VALID_DEPTH, seed: int = 0, n_boot: int = 2000, slow: str = "skip",
                  budget_ms: Optional[float] = None) -> Dict[str, Any]:
    """Per k: the valid-pick geomean with N, interval and FixedCSR count, over inputs that have a FixedCSR time."""
    empty = {"per_k": {k: {"speedup": 1.0, "used": 0} for k in ks}, "valid": 0, "failed": [], "picks": 0}
    per_k: Dict[str, Any] = {}
    no_base = sorted(m for m in listed if (per_input.get(m) or empty)["valid"]
                     and (per_input.get(m) or empty)["fixedcsr_ms"] is None)
    for k in ks:
        xs = [(per_input.get(m) or empty)["per_k"][k]["speedup"] for m in listed]
        xs = [x for x in xs if x is not None]
        lo, hi = boot_ci(xs, seed, n_boot)
        per_k[str(k)] = {"geomean": geomean(xs), "n": len(xs), "ci95": [lo, hi],
                         "fixedcsr": sum((per_input.get(m) or empty)["per_k"][k]["used"] == 0 for m in listed)}
    return {"rule": "valid picks", "depth": depth, "listed": len(listed), "per_k": per_k, "slow": slow,
            "budget_ms": budget_ms if slow == "budget" else None,
            "no_fixedcsr_time": no_base, "failures": valid_failures(per_input, listed, depth)}


def batch_fixedcsr(row_lists: Iterable[Iterable[Mapping[str, Any]]]) -> Optional[float]:
    """An input's FixedCSR time in a pass: the first positive baseline of its rows, lists in order, each by rank."""
    for rows in row_lists:
        for r in sorted(rows, key=lambda r: r["rank"]):
            b = r.get("baseline_ms")
            if b is not None and b > 0:
                return b
    return None


def slow_views(cfg: Mapping[str, Any]) -> Tuple[str, List[str], Optional[float]]:
    """(headline, scored views, budget_ms) from an eval's config: skip by default, and only skip without a budget."""
    headline = cfg.get("slow")
    budget = (cfg.get("budget") or {}).get("per_schedule_timeout_ms")
    if headline is None:
        return "skip", ["skip"], budget
    if headline not in SLOW_VIEWS:
        raise ValueError(f"eval config: slow = {headline!r}; expected one of {list(SLOW_VIEWS)}")
    if not budget:
        if headline == "budget":
            raise ValueError("slow = budget counts a slow pick at the per-schedule budget, and the pass has none "
                             "(system.per_schedule_timeout_ms); use slow = skip")
        return headline, [headline], None
    return headline, [headline] + [v for v in SLOW_VIEWS if v != headline], budget


def valid_views(rows_by_input: Mapping[str, Sequence[Mapping[str, Any]]], listed: Sequence[str], ks: Sequence[int],
                depth: int, views: Sequence[str], budget_ms: Optional[float],
                fixedcsr: Optional[Mapping[str, Optional[float]]] = None) -> Dict[str, Dict[str, Any]]:
    """{view: {input: valid_topk}} over the listed inputs."""
    fixedcsr = fixedcsr or {}
    return {v: {m: valid_topk(rows_by_input.get(m, []), ks, depth, v, budget_ms, fixedcsr.get(m)) for m in listed}
            for v in views}


def itt(values: Mapping[str, Optional[float]], listed: Sequence[str], fill: float = FILL
        ) -> Tuple[Optional[float], int, int]:
    """Geomean over every listed input, one without a value at `fill`: (geomean, N, how many filled)."""
    xs, filled = [], 0
    for m in listed:
        v = values.get(m)
        if v is None:
            filled += 1
            v = fill
        xs.append(v)
    return geomean(xs), len(xs), filled


def scored_only(values: Mapping[str, Optional[float]], listed: Sequence[str]) -> Tuple[Optional[float], int]:
    xs = [values[m] for m in listed if values.get(m) is not None]
    return geomean(xs), len(xs)


def boot_ci(xs: Sequence[float], seed: int, n_boot: int = 2000, level: float = 0.95
            ) -> Tuple[Optional[float], Optional[float]]:
    """Percentile interval of the geomean, resampling inputs with replacement."""
    if not xs:
        return None, None
    rng = random.Random(seed)
    gs = sorted(geomean(rng.choices(xs, k=len(xs))) for _ in range(n_boot))
    lo = int((1 - level) / 2 * n_boot)
    return gs[lo], gs[n_boot - lo - 1]


def flow(why: Mapping[str, Optional[str]], listed: Sequence[str]) -> Dict[str, int]:
    """How many listed inputs were scored, and how many got no score, by reason (None: scored)."""
    out = {"listed": len(listed), "scored": 0}
    for m in listed:
        w = why.get(m, NO_CANDIDATE)
        if w is None:
            out["scored"] += 1
        else:
            out[w] = out.get(w, 0) + 1
    return out


def summarize(per_input: Mapping[str, Mapping[int, Optional[Dict[str, Any]]]],
              reasons: Mapping[str, Optional[str]], listed: Sequence[str], ks: Sequence[int],
              seed: int = 0, n_boot: int = 2000,
              k_reasons: Optional[Mapping[Tuple[str, int], str]] = None) -> Dict[str, Any]:
    """Per k: ITT (geomean, N, filled, interval), the scored-only geomean with N and the flow of unscored inputs."""
    k_reasons = k_reasons or {}
    per_k = {}
    for k in ks:
        vals = {m: (per_input.get(m, {}).get(k) or {}).get("speedup") for m in listed}
        g, n, filled = itt(vals, listed)
        lo, hi = boot_ci([vals[m] if vals[m] is not None else FILL for m in listed], seed, n_boot)
        gs, ns = scored_only(vals, listed)
        why = {m: None if vals[m] is not None else (reasons.get(m) or k_reasons.get((m, k), NO_CANDIDATE))
               for m in listed}
        per_k[str(k)] = {"itt": {"geomean": g, "n": n, "filled": filled, "ci95": [lo, hi]},
                         "scored": {"geomean": gs, "n": ns}, "flow": flow(why, listed)}
    return {"per_k": per_k, "flow": flow(reasons, listed)}


def _rows(conn: sqlite3.Connection, eval_id: str) -> Dict[str, List[Dict[str, Any]]]:
    by: Dict[str, List[Dict[str, Any]]] = {}
    for inp, rank, sched, status, rt, base, detail in conn.execute(
            "SELECT input, rank, schedule, status, runtime_ms, baseline_ms, detail FROM eval_results "
            "WHERE eval_id = ? ORDER BY input, rank", (eval_id,)):
        by.setdefault(inp, []).append({"rank": rank, "schedule": sched, "status": status,
                                       "runtime_ms": rt, "baseline_ms": base, "detail": detail})
    return by


def _run(conn: sqlite3.Connection, eval_id: str) -> Dict[str, Any]:
    row = conn.execute("SELECT phase, config_json, summary_json FROM eval_runs WHERE eval_id = ?",
                       (eval_id,)).fetchone()
    if row is None:
        raise KeyError(f"no eval {eval_id!r}")
    return {"phase": row[0], "config": json.loads(row[1] or "{}"), "summary": json.loads(row[2] or "{}")}


def score_selection(conn: sqlite3.Connection, eval_id: str, seed: int = 0, n_boot: int = 2000
                    ) -> Dict[str, Any]:
    """A selection pass scored from its eval rows alone: the listed inputs come from its config."""
    run = _run(conn, eval_id)
    cfg = run["config"]
    listed = cfg.get("listed")
    if not listed:
        raise ValueError(f"eval {eval_id}: its config lists no inputs, so it cannot be scored by ITT")
    ks = [int(k) for k in cfg["report_ks"]]
    rows = _rows(conn, eval_id)
    per_input, reasons = {}, {}
    for m in listed:
        per_input[m], reasons[m] = topk(rows.get(m, []), ks, rule_for(cfg.get("measurement_mode")),
                                        int(cfg["topk_execute"]))
    for m, why in run["summary"].get("unscored", {}).items():
        if m in reasons and reasons[m] == NO_CANDIDATE:
            reasons[m] = why
    out = summarize(per_input, reasons, listed, ks, seed, n_boot)
    out.update({"eval_id": eval_id, "per_input": per_input, "reasons": reasons})
    if cfg.get("search"):
        depth = int(cfg["search"]["k"])
        vks = [k for k in ks if k <= depth]
        headline, views, budget = slow_views(cfg)
        per_view = valid_views(rows, listed, vks, depth, views, budget)
        summaries = {v: valid_summary(per_view[v], listed, vks, depth, seed, n_boot, v, budget) for v in views}
        out["valid_picks"] = summaries[headline]
        if cfg.get("slow") is not None:
            out["valid_picks_views"] = summaries
    return out


def score_remeasure(conn: sqlite3.Connection, eval_id: str, seed: int = 0, n_boot: int = 2000
                    ) -> Dict[str, Any]:
    """A re-measure pass: the selection pass's (`of_eval`) top-k winners at re-measured times; a failed one is FILL."""
    run = _run(conn, eval_id)
    sel = score_selection(conn, run["config"]["of_eval"], seed, n_boot)
    listed = run["config"]["listed"]
    ks = [int(k) for k in run["config"]["report_ks"]]
    rows = {m: {r["rank"]: r for r in rs} for m, rs in _rows(conn, eval_id).items()}
    per_input, reasons, k_reasons = {}, {}, {}
    for m in listed:
        reasons[m] = sel["reasons"][m]
        per_input[m] = {}
        for k in ks:
            win = sel["per_input"][m][k] if reasons[m] is None else None
            r = rows.get(m, {}).get(win["rank"]) if win else None
            if win is not None and (r is None or r["status"] != "ok" or not r.get("baseline_ms")
                                    or not (r.get("runtime_ms") or 0) > 0):
                k_reasons[(m, k)] = WINNER_FAILED
                r = None
            per_input[m][k] = None if r is None else {
                "speedup": r["baseline_ms"] / r["runtime_ms"], "runtime_ms": r["runtime_ms"],
                "baseline_ms": r["baseline_ms"], "rank": r["rank"], "schedule": r["schedule"]}
    out = summarize(per_input, reasons, listed, ks, seed, n_boot, k_reasons)
    out.update({"eval_id": eval_id, "of_eval": sel["eval_id"], "per_input": per_input, "reasons": reasons})
    return out


REPLAY_TOPK = ("topk_err", "topk_speedup_mean", "topk_speedup_best", "topk_speedup_vs_fastest")


def score_replay_topk(conn: sqlite3.Connection, eval_id: str) -> Dict[str, Any]:
    """Replay top-k per split, in float32: err = min(picks)/best - 1, with geomean speedups."""
    import numpy as np
    run = _run(conn, eval_id)
    ks = [int(k) for k in run["config"]["report_ks"]]
    rows = _rows(conn, eval_id)
    per_split: Dict[str, Any] = {}
    for split, listed in run["config"]["splits"].items():
        errs = [0.0] * len(ks)
        logs = [[0.0] * len(ks) for _ in range(3)]
        for m in listed:
            picks = rows.get(m)
            if not picks:
                raise ValueError(f"eval {eval_id}: no rows for {m}")
            detail = json.loads(picks[0]["detail"])
            if [r["rank"] for r in picks] != list(range(min(max(ks), detail["n_configs"]))):
                raise ValueError(f"eval {eval_id}: {m} lacks some of its ranks")
            best = np.float32(detail["best"])
            center = np.float32(picks[0]["baseline_ms"])
            values = np.array([r["runtime_ms"] for r in picks], dtype=np.float32)
            for j, k in enumerate(ks):
                top = values[:k]
                low = top.min()
                errs[j] += float(low / best) - 1.0
                for t, ratio in enumerate((center / top.mean(dtype=np.float32), center / low, best / low)):
                    logs[t][j] += math.log(float(ratio))
        n = len(listed)
        per_split[split] = {"n": n, "topk_err": [e / n if n else 0.0 for e in errs]}
        for name, total in zip(REPLAY_TOPK[1:], logs):
            per_split[split][name] = [math.exp(x / n) if n else 1.0 for x in total]
    return {"eval_id": eval_id, "ks": ks, "per_split": per_split}


def replay_topk_differences(scored: Mapping[str, Any], stored: Mapping[str, Any]) -> List[str]:
    """Where a replay pass's stored numbers differ from the ones recomputed from its rows."""
    out: List[str] = []
    for split, mine in scored["per_split"].items():
        theirs = (stored.get("per_split") or {}).get(split) or {}
        if mine["n"] != theirs.get("n"):
            out.append(f"{split} n: recomputed {mine['n']}, stored {theirs.get('n')}")
        for key in REPLAY_TOPK:
            a, b = mine[key], theirs.get(key) or []
            if len(a) != len(b) or any(abs(x - y) > 1e-6 * max(1.0, abs(x)) for x, y in zip(a, b)):
                out.append(f"{split} {key}: recomputed {a}, stored {b}")
    return out


def score_eval(db_path: str, eval_id: str, seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    """Score one eval from the DB, read-only, by its phase; the result adds the phase, config and stored summary."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        run = _run(conn, eval_id)
        if run["phase"] == "f6":
            out = score_f6(run["config"], seed, n_boot)
        elif run["phase"] == "replay-topk":
            out = score_replay_topk(conn, eval_id)
        elif run["phase"] == "remeasure":
            out = score_remeasure(conn, eval_id, seed, n_boot)
        else:
            out = score_selection(conn, eval_id, seed, n_boot)
    out.update({"phase": run["phase"], "config": run["config"], "stored": run["summary"]})
    return out


def score_f6(config: Mapping[str, Any], seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    """Recompute a rank-metrics eval from its saved predictions and times (npz), checked by its config's hashes."""
    import hashlib
    import numpy as np
    from . import rank_metrics
    from .f6_pool import pool_sha256
    path = config.get("npz")
    if not path:
        raise ValueError("f6 eval: its config names no npz")
    with np.load(path, allow_pickle=False) as z:
        pred, times = z["predicted"], z["times"]
        inputs, raw = [str(x) for x in z["inputs"]], z["pool"]
    pool = [[str(x) for x in row] for row in raw] if raw.ndim == 2 else [str(x) for x in raw]
    if raw.ndim == 2 and raw.shape != times.shape:
        raise ValueError(f"f6 eval: {path} has per-input pools of shape {raw.shape} for times {times.shape}")
    if bool(config.get("pool_per_input")) != (raw.ndim == 2):
        raise ValueError(f"f6 eval: the pool in {path} is {raw.ndim}-D, the eval recorded "
                         f"pool_per_input={config.get('pool_per_input')}")
    if pool_sha256(pool) != config.get("pool_sha256"):
        raise ValueError(f"f6 eval: the pool in {path} is not the one the eval recorded")
    if hashlib.sha256(np.ascontiguousarray(times, dtype=np.float64).tobytes()).hexdigest() != config.get("times_sha256"):
        raise ValueError(f"f6 eval: the times in {path} are not the ones the eval recorded")
    listed = list(config.get("listed") or inputs)
    ks = [int(k) for k in config.get("ks") or rank_metrics.KS]
    per = rank_metrics.compute(pred, times, inputs, ks)
    out = rank_metrics.summarize(per, listed, ks, seed, n_boot)
    out["per_input"] = per
    return out


def f6_differences(scored: Mapping[str, Any], stored: Mapping[str, Any]) -> List[str]:
    """Where a rank-metrics eval's stored numbers differ from the recomputed ones (intervals left out)."""
    out: List[str] = []
    for k, mine in scored["per_k"].items():
        theirs = (stored.get("per_k") or {}).get(k) or {}
        for key in ("geomean", "n", "untimed_ahead_mean"):
            if not _same(mine.get(key), theirs.get(key)):
                out.append(f"s_{k} {key}: recomputed {mine.get(key)}, stored {theirs.get(key)}")
    for key in ("mean", "n"):
        a, b = scored["tau_b"].get(key), (stored.get("tau_b") or {}).get(key)
        if not _same(a, b):
            out.append(f"tau_b {key}: recomputed {a}, stored {b}")
    if scored["flow"] != stored.get("flow"):
        out.append(f"flow: recomputed {scored['flow']}, stored {stored.get('flow')}")
    return out


def _same(a: Any, b: Any, rel: float = 1e-9) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=rel, abs_tol=0.0)
    return a == b


def differences(scored: Mapping[str, Any], stored: Mapping[str, Any]) -> List[str]:
    """Where stored and recomputed numbers differ (ITT geomean, N, filled, scored-only, flow), intervals aside."""
    out: List[str] = []
    if not stored.get("per_k"):
        return out
    for k, mine in scored["per_k"].items():
        theirs = stored["per_k"].get(k)
        if theirs is None:
            out.append(f"k={k}: not in the stored summary")
            continue
        for part, key in (("itt", "geomean"), ("itt", "n"), ("itt", "filled"), ("scored", "geomean"),
                          ("scored", "n")):
            a, b = mine[part][key], (theirs.get(part) or {}).get(key)
            if not _same(a, b):
                out.append(f"k={k}: {part} {key} recomputed {a}, stored {b}")
        if mine["flow"] != theirs.get("flow"):
            out.append(f"k={k}: flow recomputed {mine['flow']}, stored {theirs.get('flow')}")
    pairs = [("valid picks", scored.get("valid_picks"), stored.get("valid_picks"))]
    if scored.get("valid_picks_views") or stored.get("valid_picks_views"):
        mine_all, theirs_all = scored.get("valid_picks_views") or {}, stored.get("valid_picks_views") or {}
        if sorted(mine_all) != sorted(theirs_all):
            out.append(f"valid picks views: recomputed {sorted(mine_all)}, stored {sorted(theirs_all)}")
        pairs += [(f"valid picks ({v})", mine_all[v], theirs_all[v]) for v in sorted(set(mine_all) & set(theirs_all))]
    for what, mine_v, theirs_v in pairs:
        if (mine_v is None) != (theirs_v is None):
            out.append(f"{what}: recomputed {'none' if mine_v is None else 'some'}, "
                       f"stored {'none' if theirs_v is None else 'some'}")
            continue
        if mine_v is None:
            continue
        for k, mk in mine_v["per_k"].items():
            tk = theirs_v["per_k"].get(k) or {}
            for key in ("geomean", "n", "fixedcsr"):
                if not _same(mk[key], tk.get(key)):
                    out.append(f"{what} k={k}: {key} recomputed {mk[key]}, stored {tk.get(key)}")
        theirs_f = theirs_v.get("failures") or {}
        if {key: mine_v["failures"].get(key) for key in theirs_f} != theirs_f or not theirs_f:
            out.append(f"{what}: failures recomputed {mine_v['failures']}, stored {theirs_v.get('failures')}")
        if "slow" in theirs_v and mine_v.get("slow") != theirs_v.get("slow"):
            out.append(f"{what}: slow view recomputed {mine_v.get('slow')}, stored {theirs_v.get('slow')}")
    return out
