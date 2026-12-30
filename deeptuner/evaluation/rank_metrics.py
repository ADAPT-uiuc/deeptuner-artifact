"""Rank metrics on a fixed, fully timed pool per input: s_k = best time / best of the first k timed picks; tau-b."""
from __future__ import annotations

import math
import random
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .scoring import boot_ci, geomean

KS = (1, 5, 10)
NO_TIMED = "no timed configuration"
NOT_EMBEDDED = "not embedded"


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Kendall's tau-b of two equal-length sequences; None when either has no untied pair."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2 or len(y) != n:
        return None
    iu = np.triu_indices(n, 1)
    dx = np.sign(x[:, None] - x[None, :])[iu]
    dy = np.sign(y[:, None] - y[None, :])[iu]
    nx = int(np.count_nonzero(dx))
    ny = int(np.count_nonzero(dy))
    if nx == 0 or ny == 0:
        return None
    return float((dx * dy).sum() / math.sqrt(nx * ny))


def input_metrics(predicted: Sequence[float], times: Sequence[Optional[float]],
                  ks: Sequence[int] = KS) -> Dict[str, Any]:
    """One input's s_k and tau-b; untimed configurations (None or NaN) before a timed pick are skipped and counted."""
    pred = np.asarray(predicted, dtype=float)
    t = np.array([np.nan if v is None else float(v) for v in times], dtype=float)
    n = len(pred)
    out: Dict[str, Any] = {"n_pool": n, "n_timed": int(np.count_nonzero(~np.isnan(t))),
                           "n_scored": int(np.count_nonzero(~np.isnan(pred))),
                           "s": {str(k): None for k in ks}, "untimed_ahead": {str(k): None for k in ks},
                           "tau_b": None, "why": None}
    if out["n_scored"] == 0:
        out["why"] = NOT_EMBEDDED
        return out
    if out["n_timed"] == 0:
        out["why"] = NO_TIMED
        return out
    t_star = float(np.nanmin(t))
    order = np.argsort(np.where(np.isnan(pred), np.inf, pred), kind="stable")
    want = sorted(int(k) for k in ks)
    best, seen, skipped = math.inf, 0, 0
    for j in order:
        if np.isnan(t[j]):
            skipped += 1
            continue
        seen += 1
        best = min(best, float(t[j]))
        while want and want[0] == seen:
            out["s"][str(want[0])] = t_star / best
            out["untimed_ahead"][str(want[0])] = skipped
            want.pop(0)
        if not want:
            break
    for k in want:                          # fewer timed configurations than k: all of them
        out["s"][str(k)] = t_star / best
        out["untimed_ahead"][str(k)] = skipped
    both = ~np.isnan(t) & ~np.isnan(pred)
    out["tau_b"] = kendall_tau_b(pred[both], t[both])
    return out


def mean_ci(xs: Sequence[float], seed: int, n_boot: int = 2000, level: float = 0.95
            ) -> Tuple[Optional[float], Optional[float]]:
    """Percentile interval of the mean, resampling inputs with replacement."""
    if not xs:
        return None, None
    rng = random.Random(seed)
    ms = sorted(sum(s) / len(s) for s in (rng.choices(xs, k=len(xs)) for _ in range(n_boot)))
    lo = int((1 - level) / 2 * n_boot)
    return ms[lo], ms[n_boot - lo - 1]


def summarize(per_input: Mapping[str, Mapping[str, Any]], listed: Sequence[str], ks: Sequence[int] = KS,
              seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    """Over the listed inputs: geomean s_k per k and mean tau-b, each with N and interval; the flow by reason."""
    flow: Dict[str, int] = {"listed": len(listed), "scored": 0}
    for m in listed:
        why = (per_input.get(m) or {}).get("why", NOT_EMBEDDED) if m in per_input else NOT_EMBEDDED
        if why is None:
            flow["scored"] += 1
        else:
            flow[why] = flow.get(why, 0) + 1
    per_k = {}
    for k in ks:
        vals = [per_input[m]["s"][str(k)] for m in listed
                if m in per_input and per_input[m]["s"].get(str(k)) is not None]
        skipped = [per_input[m]["untimed_ahead"][str(k)] for m in listed
                   if m in per_input and per_input[m]["untimed_ahead"].get(str(k)) is not None]
        lo, hi = boot_ci(vals, seed, n_boot)
        per_k[str(k)] = {"geomean": geomean(vals), "n": len(vals), "ci95": [lo, hi],
                         "untimed_ahead_mean": (sum(skipped) / len(skipped)) if skipped else None}
    taus = [per_input[m]["tau_b"] for m in listed if m in per_input and per_input[m]["tau_b"] is not None]
    lo, hi = mean_ci(taus, seed, n_boot)
    timed = [per_input[m]["n_timed"] for m in listed if m in per_input]
    return {"per_k": per_k,
            "tau_b": {"mean": (sum(taus) / len(taus)) if taus else None, "n": len(taus), "ci95": [lo, hi]},
            "n_timed_mean": (sum(timed) / len(timed)) if timed else None, "flow": flow}


def compute(predicted: np.ndarray, times: np.ndarray, inputs: Sequence[str], ks: Sequence[int] = KS
            ) -> Dict[str, Dict[str, Any]]:
    """Per input, from [inputs x pool] arrays of predicted costs and times (NaN where none)."""
    return {m: input_metrics(predicted[i], times[i], ks) for i, m in enumerate(inputs)}
