"""Farthest-point selector: maximises schedule coverage in embedding space."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Set

import numpy as np

from .base import CandidateSelector

logger = logging.getLogger(__name__)


class FarthestSelector(CandidateSelector):
    """The schedule nearest the input (inner product), then k-1 picks each farthest (L2) from those already chosen."""

    def __init__(self):
        self._pool_embs: Dict[str, np.ndarray] = {}
        self._valid_pool: List[str] = []

    def build_index(self, model: Any, candidate_pool: List[str], schedule_space: Any) -> None:
        valid_pool, embeddings, _ = self.embed_schedule_pool(model, candidate_pool, schedule_space)
        self._pool_embs = dict(zip(valid_pool, embeddings))
        self._valid_pool = valid_pool
        logger.info("FarthestSelector.build_index: embedded %d/%d schedules", len(valid_pool), len(candidate_pool))

    def select(
        self,
        model: Any,
        input_embedding: np.ndarray,
        candidate_pool: List[str],
        k: int,
        excluded: Set[str],
    ) -> List[str]:
        available = [s for s in self._valid_pool if s not in excluded]
        if not available:
            return []
        if len(available) <= k:
            return available

        emb_matrix = np.stack([self._pool_embs[s] for s in available])  # (N, D)

        ip_scores = emb_matrix @ input_embedding.reshape(-1)  # (N,)
        seed_idx = int(np.argmax(ip_scores))

        selected = [seed_idx]
        min_dists = _sq_dists_to(emb_matrix, emb_matrix[seed_idx])
        min_dists[seed_idx] = -np.inf  # mark as selected

        for _ in range(min(k - 1, len(available) - 1)):
            next_idx = int(np.argmax(min_dists))
            selected.append(next_idx)
            min_dists = np.minimum(min_dists, _sq_dists_to(emb_matrix, emb_matrix[next_idx]))
            min_dists[next_idx] = -np.inf

        return [available[i] for i in selected]


def _sq_dists_to(matrix: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Squared L2 distances from every row in matrix to point."""
    diff = matrix - point
    return np.sum(diff ** 2, axis=1)
