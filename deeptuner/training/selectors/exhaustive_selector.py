"""ExhaustiveSelector: scores every candidate with the model and returns the top k; for pools of a few hundred."""
from __future__ import annotations

from typing import Any, List, Set

import numpy as np

from .base import CandidateSelector


class ExhaustiveSelector(CandidateSelector):
    """Top-k by _score(): by default the dot product of the input and schedule embeddings, higher is better."""

    def build_index(self, model, candidate_pool, schedule_space) -> None:
        valid_pool, embeddings, _ = self.embed_schedule_pool(model, candidate_pool, schedule_space)
        self._embeddings: dict[str, np.ndarray] = dict(zip(valid_pool, embeddings))

    def select(
        self,
        model: Any,
        input_embedding: np.ndarray,
        candidate_pool: List[str],
        k: int,
        excluded: Set[str],
    ) -> List[str]:
        scores: list[tuple[float, str]] = []
        for sched_str in candidate_pool:
            if sched_str in excluded:
                continue
            emb = self._embeddings.get(sched_str)
            if emb is None:
                continue
            score = float(np.dot(input_embedding, emb))
            scores.append((score, sched_str))
        scores.sort(reverse=True)
        return [s for _, s in scores[:k]]
