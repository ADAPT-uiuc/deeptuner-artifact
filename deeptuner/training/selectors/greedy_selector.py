"""Greedy top-k selector: scores all pool schedules with the full model, returns top-k by predicted runtime."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Set

import numpy as np
import torch

from .base import CandidateSelector

logger = logging.getLogger(__name__)


class GreedySelector(CandidateSelector):
    """Top-k by predicted runtime (pure exploitation), from the pool's cached embeddings."""

    def __init__(self):
        self._pool_embs: Dict[str, np.ndarray] = {}
        self._valid_pool: List[str] = []

    def build_index(self, model: Any, candidate_pool: List[str], schedule_space: Any) -> None:
        valid_pool, embeddings, _ = self.embed_schedule_pool(model, candidate_pool, schedule_space)
        self._pool_embs = dict(zip(valid_pool, embeddings))
        self._valid_pool = valid_pool
        logger.info("GreedySelector.build_index: embedded %d/%d schedules", len(valid_pool), len(candidate_pool))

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

        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')

        input_t = torch.from_numpy(input_embedding).float().unsqueeze(0).to(device)
        embs = [self._pool_embs[s] for s in available]
        all_preds: List[float] = []

        with torch.no_grad():
            for i in range(0, len(available), 256):
                batch_embs = np.stack(embs[i : i + 256])
                sched_t = torch.from_numpy(batch_embs).float().to(device)
                inp_exp = input_t.expand(len(sched_t), -1)
                combined = model.combiner(inp_exp, sched_t)
                preds = model.runtime_predictor(combined).squeeze(-1).cpu().numpy()
                all_preds.extend(preds.tolist())

        sorted_idx = np.argsort(all_preds)
        return [available[i] for i in sorted_idx[:k]]
