"""Farthest-point program selection over a fixed pool, by distance between feature rows; no cost model."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch

from .program import ProgramSelector, register_program_selector

_log = logging.getLogger(__name__)

NORMALIZERS = ("mean", "sqrt")


def row_features(vec: torch.Tensor) -> torch.Tensor:
    """One row per part, (parts, *dims) -> (parts, prod(dims)), log1p'd: the counts span orders of magnitude."""
    return torch.log1p(vec.float()).reshape(vec.shape[0], -1)


def pooled_frame(mats: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean and std over all candidates' rows; a dimension with no spread keeps std 1, so it lands at 0 everywhere."""
    every_row = torch.cat(mats, dim=0).double()
    mean = every_row.mean(dim=0)
    std = every_row.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


def embed_rows_raw(vecs: List[torch.Tensor]) -> List[torch.Tensor]:
    """Each candidate's rows, log1p'd and standardized in the pooled frame. In step with `vecs`."""
    if not vecs:
        return []

    mats = [row_features(vec) for vec in vecs]
    mean, std = pooled_frame(mats)
    return [((m.double() - mean) / std).float() for m in mats]


def embed_rows_pca(vecs: List[torch.Tensor], variance: float = 0.99) -> List[torch.Tensor]:
    """embed_rows_raw on principal directions (share `variance` kept) at unit spread: correlated columns count once."""
    if not vecs:
        return []

    var_keep = float(variance)

    mats = [row_features(vec) for vec in vecs]
    mean, std = pooled_frame(mats)
    z = (torch.cat(mats, dim=0).double() - mean) / std

    _, singular, vh = torch.linalg.svd(z, full_matrices=False)
    variance_ = singular ** 2 / max(z.shape[0] - 1, 1)
    total = variance_.sum().clamp(min=1e-12)
    keep = int(torch.searchsorted(
        torch.cumsum(variance_ / total, dim=0),
        torch.tensor(var_keep, dtype=variance_.dtype)).item()) + 1
    keep = max(1, min(keep, int((variance_ > 1e-10).sum())))

    components = vh[:keep]
    scale = 1.0 / torch.sqrt(variance_[:keep].clamp(min=1e-10))

    _log.info("row PCA: %d of %d dimensions carry %.0f%% of the variance "
              "across %d pooled rows",
              keep, z.shape[1], 100 * var_keep, z.shape[0])

    return [((((m.double() - mean) / std) @ components.T) * scale).float()
            for m in mats]


ROW_EMBEDDERS: Dict[str, Callable[[List[torch.Tensor], float], List[torch.Tensor]]] = {
    "pca": embed_rows_pca,
    "raw": lambda vecs, variance=0.99: embed_rows_raw(vecs),
}


def make_row_embedder(name: str) -> Callable[[List[torch.Tensor], float], List[torch.Tensor]]:
    try:
        return ROW_EMBEDDERS[name]
    except KeyError:
        raise ValueError(f"unknown row embedding {name!r}; known: {sorted(ROW_EMBEDDERS)}") from None


def farthest_picks(available: Sequence[str], frame: Dict[str, torch.Tensor], selected: Iterable[str],
                   k: int, norm: str = "mean", rng: Any = random) -> Tuple[List[str], torch.Tensor]:
    """k greedy farthest-point picks and each candidate's starting score; with nothing covered the first is uniform."""
    mats = [frame[h] for h in available]
    rows = torch.cat(mats, dim=0)                              # (M, D)
    counts = torch.tensor([float(m.shape[0]) for m in mats])   # (K,)
    segment = torch.repeat_interleave(
        torch.arange(len(mats)), counts.long()
    )

    if norm not in NORMALIZERS:
        raise ValueError(
            f"unknown norm {norm!r}; "
            f"known: {sorted(NORMALIZERS)}"
        )
    divisor = (counts.clamp(min=1.0) if norm == "mean"
               else counts.clamp(min=1.0).sqrt())

    def scores(row_min: torch.Tensor) -> torch.Tensor:
        total = torch.zeros(len(mats), dtype=row_min.dtype)
        total.index_add_(0, segment, row_min)
        return total / divisor

    covered = [frame[h] for h in selected if h in frame]
    picked: List[str] = []
    taken: set = set()

    if covered:
        row_min = torch.cdist(
            rows, torch.cat(covered, dim=0)).min(dim=1).values
    else:
        seed = rng.randrange(len(available))
        picked = [available[seed]]
        taken.add(seed)
        row_min = torch.cdist(rows, mats[seed]).min(dim=1).values

    base_scores = scores(row_min)

    k = min(k, len(available))
    while len(picked) < k:
        score = scores(row_min)
        for i in taken:
            score[i] = float("-inf")   # never re-pick within this round
        idx = int(torch.argmax(score))
        picked.append(available[idx])
        taken.add(idx)
        row_min = torch.minimum(
            row_min, torch.cdist(rows, mats[idx]).min(dim=1).values
        )

    if k <= 0:
        return [], base_scores
    return picked, base_scores


def uniform_picks(available: Sequence[str], taken: Iterable[str], wanted: int, rng: Any = random,
                  log: Optional[logging.Logger] = None) -> List[str]:
    """`wanted` uniform draws from what `taken` left of `available`; fewer if that is all there is."""
    if wanted <= 0:
        return []

    chosen = set(taken)
    remaining = [h for h in available if h not in chosen]

    n = min(wanted, len(remaining))
    if n < wanted:
        (log or _log).warning(
            "random arm wanted %d programs but only %d candidates remain "
            "after the novelty picks; drawing %d",
            wanted, len(remaining), n,
        )
    if n <= 0:
        return []

    return rng.sample(remaining, n)


@dataclass
class RoundPicks:
    """What one select() did, for the caller's log line."""
    available: List[str]
    far: List[str]
    drawn: List[str]
    base_scores: torch.Tensor


class FarthestProgramSelector(ProgramSelector):
    """Farthest-point picks from a fixed pool, then uniform ones: fit() once, select() per round, no key twice."""

    def __init__(self, embedding: str = "pca", variance: float = 0.99, norm: str = "mean",
                 rng: Any = None, log: Optional[logging.Logger] = None):
        if norm not in NORMALIZERS:
            raise ValueError(f"unknown norm {norm!r}; known: {sorted(NORMALIZERS)}")
        self._embed = make_row_embedder(embedding)
        self.embedding = embedding
        self.variance = float(variance)
        self.norm = norm
        self.rng = random if rng is None else rng
        self.log = log or _log
        self._order: List[str] = []
        self._frame: Optional[Dict[str, torch.Tensor]] = None
        self._selected: Set[str] = set()
        self.last: Optional[RoundPicks] = None

    def fit(self, keys: Sequence[str], features: Sequence[torch.Tensor]) -> None:
        """Fit the frame over the whole pool. Once: a second call is refused."""
        if self._frame is not None:
            raise RuntimeError("the frame is already fit; a pool that changes needs a new selector")
        keys = list(keys)
        if len(keys) != len(features) or len(set(keys)) != len(keys):
            raise ValueError("fit() needs one feature tensor per distinct key")
        mats = self._embed(list(features), self.variance)
        self._order = keys
        self._frame = dict(zip(keys, mats))
        self.log.info("frame ready: %d candidates, %d rows, %d dimensions (%s)",
                      len(keys), self.rows, self.width, self.embedding)

    @property
    def frame(self) -> Dict[str, torch.Tensor]:
        if self._frame is None:
            raise RuntimeError("fit() has not been called")
        return self._frame

    @property
    def width(self) -> int:
        """Dimensions of the frame."""
        return next(iter(self.frame.values())).shape[1] if self.frame else 0

    @property
    def rows(self) -> int:
        """Rows in the frame, over every candidate."""
        return sum(m.shape[0] for m in self.frame.values())

    @property
    def selected(self) -> Set[str]:
        return set(self._selected)

    def mark_selected(self, keys: Iterable[str]) -> None:
        """Count these keys as already handed out (an earlier run's picks, read back by the system)."""
        self._selected.update(keys)

    def select(self, request: Any) -> List[str]:
        frame = self.frame
        excluded = request.excluded
        available = [h for h in self._order
                     if h not in self._selected and h not in excluded]
        if not available:
            self.log.error("no selectable programs remain in a pool of %d; "
                           "this round collects nothing", len(self._order))
            return []

        covered = [h for h in self._order if h in self._selected]
        far, base_scores = farthest_picks(available, frame, covered,
                                          request.num_programs, self.norm, self.rng)
        drawn = uniform_picks(available, far, getattr(request, "num_random_programs", 0),
                              self.rng, self.log)

        picked = far + drawn
        if not picked:
            self.log.error("both arms came back empty for %d available "
                           "programs; this round collects nothing",
                           len(available))
            return []

        self._selected.update(picked)
        self.last = RoundPicks(available, far, drawn, base_scores)
        return picked


register_program_selector("farthest", FarthestProgramSelector)
