"""Thompson sampling selector: stochastic schedule selection via MC dropout."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Set

import numpy as np
import torch
import torch.nn as nn

from .base import CandidateSelector

logger = logging.getLogger(__name__)


def _enable_dropout(model: Any) -> int:
    """Set all Dropout layers to train mode while leaving the rest in eval. Returns count enabled."""
    count = 0
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
            count += 1
    return count


class ThompsonSelector(CandidateSelector):
    """Top-k by mean prediction over n_passes passes with dropout on; n_passes=1 is pure Thompson sampling."""

    def __init__(self, n_passes: int = 10):
        self.n_passes = n_passes
        self._pool_raw: Dict[str, np.ndarray] = {}
        self._valid_pool: List[str] = []

    def build_index(self, model: Any, candidate_pool: List[str], schedule_space: Any) -> None:
        valid_pool, _, raw_vecs = self.embed_schedule_pool(model, candidate_pool, schedule_space)
        self._pool_raw = dict(zip(valid_pool, raw_vecs))
        self._valid_pool = valid_pool
        logger.info("ThompsonSelector.build_index: stored %d/%d raw vecs", len(valid_pool), len(candidate_pool))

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
        raw_vecs = [self._pool_raw[s] for s in available]
        accumulated = np.zeros(len(available))

        n_dropout = _enable_dropout(model)
        if n_dropout == 0:
            logger.warning(
                "ThompsonSelector: no Dropout layers found in model — "
                "selection will be deterministic (equivalent to GreedySelector). "
                "Add dropout to the model's combiner or predictor to enable stochasticity."
            )
        try:
            with torch.no_grad():
                for _ in range(self.n_passes):
                    pass_preds: List[float] = []
                    for i in range(0, len(available), 256):
                        batch = np.stack(raw_vecs[i : i + 256])
                        sched_raw_t = torch.from_numpy(batch).float().to(device)
                        sched_emb = model.schedule_encoder(sched_raw_t)
                        inp_exp = input_t.expand(len(sched_emb), -1)
                        combined = model.combiner(inp_exp, sched_emb)
                        preds = model.runtime_predictor(combined).squeeze(-1).cpu().numpy()
                        pass_preds.extend(preds.tolist())
                    accumulated += np.array(pass_preds)
        finally:
            model.eval()

        mean_preds = accumulated / self.n_passes
        sorted_idx = np.argsort(mean_preds)
        return [available[i] for i in sorted_idx[:k]]
