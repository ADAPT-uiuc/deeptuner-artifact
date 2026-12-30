"""RandomSelector: uniform picks from the pool; needs no model or index, so it serves as the epoch-0 bootstrap."""
from __future__ import annotations

import random
from typing import Any, List, Set

import numpy as np

from .base import CandidateSelector


class RandomSelector(CandidateSelector):
    """Selects k candidates uniformly at random (without replacement)."""

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)

    def select(
        self,
        model: Any,
        input_embedding: np.ndarray,
        candidate_pool: List[str],
        k: int,
        excluded: Set[str],
    ) -> List[str]:
        available = [s for s in candidate_pool if s not in excluded]
        return self._rng.sample(available, min(k, len(available)))
