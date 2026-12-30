"""Acquisition curves (AF, EF): how fast an arm's labels reach each input's fast configurations, versus uniform."""
from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..utils.execution_db import read_acquisitions

UNIFORM_SELECTOR = "RandomSelector"
UNIFORM_SELECTORS = (UNIFORM_SELECTOR, "GeneratorPicker")
PRE = -1


@dataclass
class Arm:
    name: str
    run_dir: str
    rows: List[Tuple[str, str, float, int]]          # input, configuration, ms, first round (PRE)
    rounds: int                                      # rounds the run collected
    run_id: Optional[str] = None
    pre: int = 0
    selectors: Dict[str, int] = field(default_factory=dict)   # first selector -> labels


@dataclass
class Truth:
    source: str
    full: bool                                       # every valid configuration timed
    k: int
    ref: Dict[str, float]                            # input -> reference (fastest) time
    space: Dict[str, np.ndarray]                     # input -> sorted times random draws from
    times: Dict[str, Dict[str, float]] = field(default_factory=dict)   # full only
    top: Dict[str, Set[str]] = field(default_factory=dict)             # full only
    best: Dict[str, str] = field(default_factory=dict)                 # full only
    left_out: Dict[str, List[str]] = field(default_factory=dict)       # reason -> inputs


def read_arm(name: str, run_dir: str) -> Arm:
    """A finished run's training labels and their first rounds; per-round counts must match samples_per_epoch."""
    db = os.path.join(run_dir, "session.db")
    stats_path = os.path.join(run_dir, "al_run_stats.json")
    for p in (db, stats_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"arm {name}: no {os.path.basename(p)} in {run_dir}")
    with open(stats_path) as f:
        stats = json.load(f)
    boot = sum(int(e.get("ok") or 0) for e in stats.get("spend") or [] if e.get("kind") == "bootstrap")
    if boot:
        raise ValueError(f"arm {name}: its bootstrap measured {boot} labels, which the session DB does not hold")
    spe = [int(x) for x in stats.get("samples_per_epoch") or []]
    if not spe:
        raise ValueError(f"arm {name}: {stats_path} has no rounds")
    rows: List[Tuple[str, str, float, int]] = []
    pre_selected = 0
    selectors: Counter = Counter()
    for m, s, ms, first, selections, selector in read_acquisitions(db):
        if first is None:
            rows.append((m, s, float(ms), PRE))
            pre_selected += 1 if (selections or 0) > 0 else 0
        else:
            if not 0 <= int(first) < len(spe):
                raise ValueError(f"arm {name}: ({m}, {s}) was first had in round {first}; the run has "
                                 f"{len(spe)} rounds")
            rows.append((m, s, float(ms), int(first)))
            selectors[selector or "unknown"] += 1
    pre = sum(1 for r in rows if r[3] == PRE)
    by_round = Counter(r[3] for r in rows if r[3] != PRE)
    had = 0
    for r, want in enumerate(spe):
        had += by_round.get(r, 0)
        if not had <= want <= had + pre_selected:
            raise ValueError(f"arm {name}: round {r}: {had} labels first had by then (and {pre_selected} "
                             f"pre rows selected), but the run's record says {want}")
    if spe[-1] != had + pre_selected:
        raise ValueError(f"arm {name}: {had} + {pre_selected} labels against the run's final {spe[-1]}")
    return Arm(name=name, run_dir=run_dir, rows=rows, rounds=len(spe), run_id=stats.get("run_id"),
               pre=pre, selectors=dict(selectors))


def truth_from_space(inputs: Sequence[str], pool: Sequence[str], times: np.ndarray, k: int,
                     source: str) -> Truth:
    """A fully timed space: times[i, j] is pool[j] on inputs[i], NaN if invalid; top k by time, then configuration."""
    t = Truth(source=source, full=True, k=k, ref={}, space={})
    for i, m in enumerate(inputs):
        valid = sorted(((float(v), pool[j]) for j, v in enumerate(times[i]) if not math.isnan(v)))
        if not valid:
            t.left_out.setdefault("no timed configuration", []).append(m)
            continue
        t.times[m] = {s: v for v, s in valid}
        t.ref[m] = valid[0][0]
        t.space[m] = np.array([v for v, _ in valid])
        t.top[m] = {s for _, s in valid[:k]}
        t.best[m] = valid[0][1]
    return t


def truth_from_arms(arms: Mapping[str, Arm], uniform: str, inputs: Sequence[str], k: int) -> Truth:
    """No timed space: an input's reference is the best time any arm had; random draws from the uniform arm's labels."""
    best: Dict[str, float] = {}
    for a in arms.values():
        for m, _s, ms, _r in a.rows:
            best[m] = min(ms, best.get(m, math.inf))
    own: Dict[str, List[float]] = defaultdict(list)
    for m, _s, ms, _r in arms[uniform].rows:
        own[m].append(ms)
    t = Truth(source=f"best time any arm had; random draws from the {uniform} arm's labels",
              full=False, k=k, ref={}, space={})
    for m in inputs:
        if m not in best:
            t.left_out.setdefault("no arm has a label", []).append(m)
            continue
        t.ref[m] = best[m]
        t.space[m] = np.array(sorted(own.get(m, [])))
    return t


class _LogBest:
    """E[log(min of m drawn without replacement)] from a sorted array, memoised."""

    def __init__(self) -> None:
        self._lf = np.zeros(1)
        self._memo: Dict[Tuple[int, int], float] = {}

    def _logfact(self, n: int) -> np.ndarray:
        if len(self._lf) <= n:
            self._lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
        return self._lf

    def __call__(self, key: int, times: np.ndarray, m: int) -> float:
        v = len(times)
        if not 1 <= m <= v:
            raise ValueError(f"{m} drawn from {v}")
        memo = self._memo.get((key, m))
        if memo is not None:
            return memo
        lf = self._logfact(v)
        j = np.arange(1, v - m + 2)                      # rank of the minimum
        logp = (lf[v - j] - lf[m - 1] - lf[v - j - m + 1]) - (lf[v] - lf[m] - lf[v - m])
        out = float(np.sum(np.exp(logp) * np.log(times[: v - m + 1])))
        self._memo[(key, m)] = out
        return out


def curve(arm: Arm, truth: Truth) -> List[Dict[str, Any]]:
    """The arm's point at each boundary (PRE when it had pre rows, then every round)."""
    names = sorted(truth.ref)
    index = {m: i for i, m in enumerate(names)}
    outside = sorted({m for m, *_ in arm.rows if m not in index})
    if outside:
        raise ValueError(f"arm {arm.name}: labels on {len(outside)} inputs outside the truth, "
                         f"e.g. {outside[:3]}")
    if truth.full:
        bad = [(m, s) for m, s, ms, _ in arm.rows
               if s not in truth.times[m] or abs(truth.times[m][s] - ms) > 1e-9 * max(1.0, ms)]
        if bad:
            raise ValueError(f"arm {arm.name}: {len(bad)} labels not in the timed space at the same "
                             f"time, e.g. {bad[:3]}")
    by_round: Dict[int, List[Tuple[str, str, float]]] = defaultdict(list)
    for m, s, ms, r in arm.rows:
        by_round[r].append((m, s, ms))
    bounds = ([PRE] if arm.pre else []) + list(range(arm.rounds))
    count = np.zeros(len(names), dtype=int)
    best = np.full(len(names), math.inf)
    hits = np.zeros(len(names), dtype=int)
    found = np.zeros(len(names), dtype=bool)
    v = np.array([len(truth.space[m]) for m in names])
    kk = np.minimum(truth.k, v)
    logref = np.log(np.array([truth.ref[m] for m in names]))
    logbest = _LogBest()
    out = []
    for b in bounds:
        for m, s, ms in by_round.get(b, []):
            i = index[m]
            count[i] += 1
            best[i] = min(best[i], ms)
            if truth.full:
                hits[i] += s in truth.top[m]
                found[i] |= s == truth.best[m]
        had = count > 0
        lq = logref[had] - np.log(best[had])
        cover = had & (count <= v)
        elq = np.array([logref[i] - logbest(i, truth.space[names[i]], int(count[i]))
                        for i in np.flatnonzero(cover)])
        p: Dict[str, Any] = {
            "round": "pre" if b == PRE else b, "n": int(count.sum()), "inputs": len(names),
            "inputs_labelled": int(had.sum()),
            "q": float(np.exp(lq.mean())) if had.any() else None,
            "q_random": float(np.exp(elq.mean())) if cover.any() else None,
            "q_same": float(np.exp((logref[cover] - np.log(best[cover])).mean())) if cover.any() else None,
            "q_random_inputs": int(cover.sum()),
        }
        if truth.full:
            pm = count / v
            var = np.where(v > 1, kk * pm * (1 - kk / v) * (v - count) / np.maximum(v - 1, 1), 0.0)
            p.update(h=float(hits.sum() / kk.sum()), h_random=float((kk * pm).sum() / kk.sum()),
                     h_random_sd=float(math.sqrt(var.sum()) / kk.sum()),
                     f1=float(found.mean()), f1_random=float(pm.mean()))
        out.append(p)
    return out


def interp(points: Sequence[Tuple[float, float]], x: float, origin: bool) -> Optional[float]:
    """y at x, linear between points; from (0, 0) when `origin`, else None before the first."""
    pts = ([(0.0, 0.0)] if origin else []) + [p for p in points if p[1] is not None]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    if pts and x == pts[0][0]:
        return pts[0][1]
    return None


def reach(points: Sequence[Tuple[float, float]], y: float, origin: bool) -> Tuple[Optional[float], str]:
    """(n where the curve first reaches y, how): `interpolated`, `first` (an upper bound) or (None, `not reached`)."""
    pts = [p for p in points if p[1] is not None]
    if not pts:
        return None, "not reached"
    if not origin and pts[0][1] >= y:
        return float(pts[0][0]), "first"
    pts = ([(0.0, 0.0)] if origin else []) + pts
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if y0 < y <= y1:
            return x0 + (x1 - x0) * (y - y0) / (y1 - y0), "interpolated"
    return None, "not reached"


def compare(arms: Mapping[str, Arm], truth: Truth, uniform: str,
            targets_h: Iterable[float] = (0.25, 0.5, 0.75),
            targets_q: Iterable[float] = (0.8, 0.9, 0.95)) -> Dict[str, Any]:
    """Each arm's curve, EF (value over random's at equal n), AF (ratio of the n reaching a target) and the checks."""
    if uniform not in arms:
        raise ValueError(f"no arm named {uniform} to serve as the uniform arm")
    u = arms[uniform]
    other = {s: c for s, c in u.selectors.items() if s not in UNIFORM_SELECTORS}
    if other:
        raise ValueError(f"the uniform arm {uniform} first had labels from selectors {other}")
    curves = {name: curve(a, truth) for name, a in arms.items()}
    uc = curves[uniform]
    u_q = [(p["n"], p["q"]) for p in uc]
    rand_q = [(p["n"], p["q_random"]) for p in uc]       # random at the uniform arm's own counts
    u_h = [(p["n"], p["h"]) for p in uc] if truth.full else []
    space_size = int(sum(len(x) for x in truth.space.values()))
    for name, cur in curves.items():
        for p in cur:
            p["ef_q_random"] = p["q_same"] / p["q_random"] if p["q_random"] else None
            uq = interp(u_q, p["n"], origin=False)
            p["q_uniform_at_n"] = uq
            p["ef_q_uniform"] = p["q"] / uq if (uq and p["q"] is not None) else None
            if truth.full:
                p["ef_h_random"] = p["h"] / p["h_random"] if p["h_random"] else None
                uh = interp(u_h, p["n"], origin=True)
                p["h_uniform_at_n"] = uh
                p["ef_h_uniform"] = p["h"] / uh if uh else None
    af = []
    for name, cur in curves.items():
        if name == uniform:
            continue
        rows = []
        if truth.full:
            for y in targets_h:
                rows.append(_af_row(name, "h", y, [(p["n"], p["h"]) for p in cur], u_h, True,
                                    (y * space_size, "closed form")))
        for y in targets_q:
            nr, how = reach(rand_q, y, origin=False)
            rows.append(_af_row(name, "q", y, [(p["n"], p["q"]) for p in cur], u_q, False, (nr, how)))
        af += rows
    checks = {"uniform_selectors": dict(u.selectors)}
    if truth.full:
        zs = [(p["h"] - p["h_random"]) / p["h_random_sd"] for p in uc if p["h_random_sd"] > 0]
        checks["uniform_h_z"] = {"min": min(zs) if zs else None, "max": max(zs) if zs else None,
                                 "boundaries": len(zs)}
    return {"truth": {"source": truth.source, "full": truth.full, "k": truth.k, "inputs": len(truth.ref),
                      "space": space_size, "left_out": {r: len(v) for r, v in truth.left_out.items()}},
            "uniform": uniform,
            "arms": {name: {"run_dir": a.run_dir, "run_id": a.run_id, "rounds": a.rounds, "labels": len(a.rows),
                            "pre": a.pre, "selectors": a.selectors, "curve": curves[name]}
                     for name, a in arms.items()},
            "af": af, "checks": checks}


def _af_row(name: str, metric: str, y: float, arm_pts, uni_pts, origin: bool,
            rand: Tuple[Optional[float], str]) -> Dict[str, Any]:
    na, how_a = reach(arm_pts, y, origin)
    nu, how_u = reach(uni_pts, y, origin)
    nr, how_r = rand
    exact = lambda how: how in ("interpolated", "closed form")
    return {"arm": name, "metric": metric, "target": y,
            "n_arm": na, "n_arm_is": how_a, "n_uniform": nu, "n_uniform_is": how_u,
            "n_random": nr, "n_random_is": how_r,
            "af_uniform": nu / na if (na and nu and exact(how_a) and exact(how_u)) else None,
            "af_random": nr / na if (na and nr and exact(how_a) and exact(how_r)) else None}
