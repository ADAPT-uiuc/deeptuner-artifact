"""Ranking metrics for cost models, from one program's predicted and measured runtimes (lower is better in both)."""
from __future__ import annotations

from typing import Optional

import torch


def constant_predictor_loss(true_runtimes: torch.Tensor) -> float:
    """Loss of the best constant predictor, Var(y) for y_i = min(r) / r_i: the floor a validation loss must beat."""
    if true_runtimes.numel() < 2:
        return 0.0
    y = true_runtimes.min() / true_runtimes.double()
    return float(y.var(unbiased=False))


def rank_correlation(a: torch.Tensor, b: torch.Tensor) -> Optional[float]:
    """Spearman correlation, ties at their average rank; None under two entries or for a constant side."""
    if a.numel() < 2 or a.numel() != b.numel():
        return None
    x = _average_ranks(a.double())
    y = _average_ranks(b.double())
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x * x).sum() * (y * y).sum())
    if denom <= 0:
        return None
    return float((x * y).sum() / denom)


def spearman(predictions: torch.Tensor, true_runtimes: torch.Tensor) -> Optional[float]:
    """Rank correlation of predicted and measured runtimes: +1 the exact order, -1 its reverse; None when undefined."""
    return rank_correlation(predictions, true_runtimes)


def pairwise_inversion_rate(predictions: torch.Tensor,
                            true_runtimes: torch.Tensor,
                            threshold: float = 1.0) -> Optional[float]:
    """Share of pairs ordered wrongly (0.5 is chance); near-ties within `threshold` are dropped; None if none left."""
    if predictions.numel() < 2:
        return None
    p = predictions.double()
    r = true_runtimes.double()

    # Upper triangle only: each unordered pair once.
    i, j = torch.triu_indices(len(r), len(r), offset=1)
    ri, rj = r[i], r[j]
    pi, pj = p[i], p[j]

    slower = torch.maximum(ri, rj)
    faster = torch.minimum(ri, rj)
    considered = (faster > 0) & (slower >= threshold * faster) & (ri != rj)
    if not considered.any():
        return None

    truth_says_i_faster = ri < rj
    model_says_i_faster = pi < pj
    wrong = (truth_says_i_faster != model_says_i_faster) & considered
    return float(wrong.sum() / considered.sum())


def regret_at_k(predictions: torch.Tensor, true_runtimes: torch.Tensor,
                k: int) -> float:
    """Fastest of the model's top-k picks over the true best: 1.0 when an optimum is kept; non-increasing in k."""
    if true_runtimes.numel() == 0:
        return 1.0
    best = true_runtimes.min()
    if best <= 0:
        return 1.0
    kept = predictions.argsort()[:max(1, k)]
    return float(true_runtimes[kept].min() / best)


def top1_regret(predictions: torch.Tensor, true_runtimes: torch.Tensor) -> float:
    """regret_at_k at k = 1: how much slower the model's favourite schedule is than the best (1.4 = 40% slower)."""
    return regret_at_k(predictions, true_runtimes, 1)


def _average_ranks(values: torch.Tensor) -> torch.Tensor:
    """Ranks of `values`, tied entries sharing their average rank (written out: scipy is not a dependency)."""
    order = values.argsort()
    ranks = torch.empty_like(values)
    ranks[order] = torch.arange(len(values), dtype=values.dtype,
                                device=values.device)

    ordered = values[order]
    start = 0
    for end in range(1, len(ordered) + 1):
        if end == len(ordered) or ordered[end] != ordered[start]:
            if end - start > 1:
                tied = order[start:end]
                ranks[tied] = ranks[tied].mean()
            start = end
    return ranks
