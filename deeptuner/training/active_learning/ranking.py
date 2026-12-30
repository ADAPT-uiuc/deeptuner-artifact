"""Pairwise ranking loss utilities for MarginRankingLoss-based cost model training."""
from __future__ import annotations

import torch
from typing import Tuple


def make_ranking_pairs(
    predictions: torch.Tensor,
    runtimes: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build all N*(N-1)/2 upper-triangular pairs; return pred1, pred2, true1, true2, sign."""
    iu = torch.triu_indices(predictions.shape[0], predictions.shape[0], 1)
    pred1, pred2 = predictions[iu[0]], predictions[iu[1]]
    true1, true2 = runtimes[iu[0]],   runtimes[iu[1]]
    sign = (true1 - true2).sign()
    return pred1, pred2, true1, true2, sign


def weighted_ranking_loss(
    pred1: torch.Tensor,
    pred2: torch.Tensor,
    sign: torch.Tensor,
    true1: torch.Tensor,
    true2: torch.Tensor,
    criterion,
    criterion_none,
    mode: str = 'none',
    scale: float = 1.0,
) -> torch.Tensor:
    """MarginRankingLoss with per-pair weights: 'confidence' or 'runtime_ratio'."""
    if mode == 'none' or scale == 0.0:
        return criterion(pred1, pred2, sign)

    per_pair = criterion_none(pred1, pred2, sign)  # (N_pairs,)

    if mode == 'confidence':
        raw_w = torch.exp((pred1 + pred2).squeeze(-1) * 0.5 - 1.0)
    elif mode == 'runtime_ratio':
        r1 = true1.squeeze(-1).abs()
        r2 = true2.squeeze(-1).abs()
        raw_w = torch.max(r1, r2) / (torch.min(r1, r2) + 1e-8)
    else:
        return criterion(pred1, pred2, sign)

    weights = (1.0 - scale) + scale * raw_w.detach()
    return (per_pair * weights).sum() / (weights.sum() + 1e-8)


def prequential_scores(predicted, measured):
    """How predicted costs order one input's runtimes; kendall_tau is tau-b. None under two finite pairs."""
    import math
    pts = [(float(p), float(m)) for p, m in zip(predicted, measured)
           if math.isfinite(float(p)) and math.isfinite(float(m))]
    n = len(pts)
    if n < 2:
        return None
    conc = disc = ties_p = ties_m = 0
    for i in range(n):
        for j in range(i + 1, n):
            dp = pts[i][0] - pts[j][0]
            dm = pts[i][1] - pts[j][1]
            if dp == 0 and dm == 0:
                ties_p += 1
                ties_m += 1
            elif dp == 0:
                ties_p += 1
            elif dm == 0:
                ties_m += 1
            elif (dp > 0) == (dm > 0):
                conc += 1
            else:
                disc += 1
    pairs = n * (n - 1) // 2
    denom = math.sqrt((pairs - ties_p) * (pairs - ties_m))
    tau = (conc - disc) / denom if denom > 0 else None
    distinct_m = pairs - ties_m
    pred_tied_distinct_m = distinct_m - conc - disc
    acc = (conc + 0.5 * pred_tied_distinct_m) / distinct_m if distinct_m > 0 else None
    best = min(m for _, m in pts)
    chosen = min(pts, key=lambda t: t[0])[1]
    peak = best / chosen if chosen > 0 else None
    return {"n": n, "kendall_tau": tau, "pairwise_acc": acc, "peak_at_1": peak}


def peak_at_k(predicted, measured, ks=(1, 5, 10)):
    """Per k: best runtime / best of the k predicted fastest; None under two finite pairs or with a runtime <= 0."""
    import math
    import numpy as np
    pts = [(float(p), float(m)) for p, m in zip(predicted, measured)
           if math.isfinite(float(p)) and math.isfinite(float(m))]
    if len(pts) < 2 or min(m for _, m in pts) <= 0:
        return None
    order = np.argsort(np.array([p for p, _ in pts]), kind="stable")
    times = np.array([m for _, m in pts])[order]
    best = float(times.min())
    return {"n": len(pts), **{int(k): best / float(times[:k].min()) for k in ks}}
