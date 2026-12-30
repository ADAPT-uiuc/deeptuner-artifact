"""Stage-novelty selector: programs whose stages are far from every collected stage, plus a uniform random arm."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from ...training.selectors import FarthestProgramSelector, SelectionRequest
from ...training.selectors.farthest_program import NORMALIZERS
from .base import dotted_name
from .embedders import make_stage_embedder
from .topk_farthest_selector import (TopKFarthestInfo,
                                     TopKFarthestProgramSelector)
from ..spaces import Program, short

_NORMALIZERS = NORMALIZERS


@dataclass
class StageNoveltyRandomInfo(TopKFarthestInfo):
    """TopKFarthestInfo plus stage embedding and random arm; `program_embedding` and `refill_below` are ignored."""
    num_random_programs: int = 0

    stage_embedding: str = "pca"

    stage_pca_variance: float = 0.99

    stage_norm: str = "mean"


class StageNoveltyRandomProgramSelector(TopKFarthestProgramSelector):
    """`num_programs` most-unfamiliar picks, then `num_random_programs` random, from the parent's pool."""

    sample_info_cls = StageNoveltyRandomInfo
    core_selector_class = dotted_name(FarthestProgramSelector)

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.log = logging.getLogger("stage_novelty_random_program_selector")
        self._core: Optional[FarthestProgramSelector] = None

    @property
    def _frame(self) -> Optional[Dict[str, torch.Tensor]]:
        """Every pooled program's stages in the shared frame, once it is fit."""
        return self._core.frame if self._core is not None else None

    @property
    def _frame_width(self) -> int:
        return self._core.width if self._core is not None else 0

    def select(self, info: StageNoveltyRandomInfo) -> List[Program]:
        self._ensure_pool(info)

        available = [h for h in self._pool
                     if h not in self._selected
                     and short(h) not in info.excluded]

        if not available:
            self.log.error("no selectable programs remain in a pool of %d; "
                           "this round collects nothing", len(self._pool))
            return []

        core = self._core_selector(info)
        core.mark_selected(self._selected)
        picked = core.select(SelectionRequest(
            num_programs=info.num_programs,
            num_random_programs=info.num_random_programs,
            excluded={h for h in self._pool if short(h) in info.excluded},
        ))
        if not picked:
            return []

        self._selected.update(picked)
        last = core.last
        self._log_round(last.available, core.frame, last.base_scores,
                        last.far, last.drawn, info)
        return [self._pool[h] for h in picked]

    def _core_selector(self,
                       info: StageNoveltyRandomInfo) -> FarthestProgramSelector:
        """The framework's selector, fit once over the whole pool; a refit would move the frame under earlier picks."""
        if self._core is not None:
            return self._core

        make_stage_embedder(info.stage_embedding)
        if info.stage_norm not in _NORMALIZERS:
            raise ValueError(
                f"unknown stage_norm {info.stage_norm!r}; "
                f"known: {sorted(_NORMALIZERS)}"
            )

        order = list(self._pool)
        core = FarthestProgramSelector(embedding=info.stage_embedding,
                                       variance=info.stage_pca_variance,
                                       norm=info.stage_norm,
                                       log=self.log)
        core.fit(order, [self._feats[h] for h in order])
        self._core = core
        self.log.info("stage frame ready: %d programs, %d stages, %d "
                      "dimensions (%s)",
                      len(order), core.rows, core.width,
                      info.stage_embedding)
        return core

    def _add_to_pool(self, programs: List[Program],
                     info: StageNoveltyRandomInfo) -> None:
        """As the parent, and drops the fitted selector when the pool changed."""
        before = len(self._pool)
        super()._add_to_pool(programs, info)
        if len(self._pool) != before:
            self._core = None

    def _refill_if_needed(self, available: List[str],
                          info: StageNoveltyRandomInfo) -> List[str]:
        """Never refills: new programs would rotate the PCA frame under the positions already selected."""
        del info
        return available

    def _log_round(self, available: List[str],
                   frame: Dict[str, torch.Tensor],
                   base_scores: torch.Tensor, far: List[str],
                   drawn: List[str], info: StageNoveltyRandomInfo) -> None:
        """Log each arm's mean novelty against the pool's, the mean stage counts and the pruned share."""
        index = {h: i for i, h in enumerate(available)}
        pool_mean = base_scores.mean().clamp(min=1e-8)

        def arm(picks: List[str]) -> Tuple[float, float, float]:
            if not picks:
                return float('nan'), float('nan'), float('nan')
            mean = base_scores[[index[h] for h in picks]].mean()
            stages = sum(frame[h].shape[0] for h in picks) / len(picks)
            return mean.item(), (mean / pool_mean).item(), stages

        far_score, far_ratio, far_stages = arm(far)
        rand_score, rand_ratio, rand_stages = arm(drawn)
        pool_stages = (sum(frame[h].shape[0] for h in available)
                       / max(len(available), 1))

        pruned_share = sum(1 for h in self._selected
                           if short(h) in info.excluded) / max(len(self._selected), 1)

        self.log.info(
            "epoch %d (%s, stages=%s/%s, dim=%d): picked %d novel + %d random / "
            "%d available | novelty novel %.3f (ratio %.2f), random %.3f "
            "(ratio %.2f) vs pool %.3f | mean stages novel %.1f, random %.1f "
            "vs pool %.1f | selected %d, %.0f%% since pruned",
            info.data_epoch, info.corpus, info.stage_embedding,
            info.stage_norm, self._frame_width,
            len(far), len(drawn), len(available),
            far_score, far_ratio, rand_score, rand_ratio,
            base_scores.mean().item(),
            far_stages, rand_stages, pool_stages,
            len(self._selected), 100 * pruned_share,
        )
