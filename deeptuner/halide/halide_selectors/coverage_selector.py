"""Coverage selector: picks programs for the stage space they cover, the unit the Adams 2019 model reasons about."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Set

import torch

from .embedders import stage_features
from .topk_farthest_selector import (TopKFarthestInfo,
                                     TopKFarthestProgramSelector)
from ..spaces import Program, short

_NORMALIZERS = ("per_stage", "sqrt_stages", "none")


@dataclass
class TopKCoverageInfo(TopKFarthestInfo):
    """TopKFarthestInfo plus how a program's stage gains are combined; `program_embedding` is ignored."""
    coverage_normalize: str = "per_stage"


class TopKCoverageProgramSelector(TopKFarthestProgramSelector):
    """Picks the programs contributing the most uncovered stage-situations."""

    sample_info_cls = TopKCoverageInfo

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.log = logging.getLogger("topk_coverage_program_selector")

    def select(self, info: TopKCoverageInfo) -> List[Program]:
        self._ensure_pool(info)

        available = [h for h in self._pool
                     if h not in self._selected
                     and short(h) not in info.excluded]
        available = self._refill_if_needed(available, info)

        if not available:
            self.log.error("no selectable programs remain in a pool of %d; "
                           "this round collects nothing", len(self._pool))
            return []

        k = min(info.num_programs, len(available))

        frame = self._embed_stage_pool(info)
        picked = self._greedy_coverage_pick(available, frame, info, k)
        self._log_coverage_stats(available, frame, picked, info)
        self._selected.update(picked)

        return [self._pool[h] for h in picked]

    def _embed_stage_pool(self,
                          info: TopKCoverageInfo) -> Dict[str, torch.Tensor]:
        """Each pooled program's stages, (num_stages, D) by hash, standardized in one frame over the whole pool."""
        del info  # the stage representation is not configurable

        order = list(self._pool)
        mats = [stage_features(self._feats[h]) for h in order]

        every_stage = torch.cat(mats, dim=0)
        mean = every_stage.mean(dim=0)
        std = every_stage.std(dim=0)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))

        return {h: (m - mean) / std for h, m in zip(order, mats)}

    def _program_to_stage_distances(self, mats: List[torch.Tensor],
                                    stages: torch.Tensor) -> torch.Tensor:
        """(M, K) distance from each pooled stage to a program's nearest stage. An (M, M) cdist would be ~400 MB."""
        return torch.stack(
            [torch.cdist(stages, m).min(dim=1).values for m in mats], dim=1
        )

    def _greedy_coverage_pick(self, hashes: List[str],
                              frame: Dict[str, torch.Tensor],
                              info: TopKCoverageInfo, k: int) -> List[str]:
        """Greedy facility location: gain(P) = sum over pooled stages s of max(0, dist(s, covered) - dist(s, P))."""
        if info.coverage_normalize not in _NORMALIZERS:
            raise ValueError(
                f"unknown coverage_normalize {info.coverage_normalize!r}; "
                f"known: {sorted(_NORMALIZERS)}"
            )

        mats = [frame[h] for h in hashes]
        stages = torch.cat(mats, dim=0)                            # (M, D)
        counts = torch.tensor([float(m.shape[0]) for m in mats])   # (K,)
        to_program = self._program_to_stage_distances(mats, stages)  # (M, K)

        reference = [frame[h] for h in self._selected if h in frame]
        picked: List[str] = []
        taken: Set[int] = set()

        if reference:
            min_dist = torch.cdist(stages, torch.cat(reference, dim=0)).min(dim=1).values
        else:
            seed = random.randrange(len(hashes))
            picked = [hashes[seed]]
            taken.add(seed)
            min_dist = to_program[:, seed].clone()

        while len(picked) < k:
            gain = (min_dist.unsqueeze(1) - to_program).clamp(min=0.0).sum(dim=0)
            if info.coverage_normalize == "per_stage":
                gain = gain / counts.clamp(min=1.0)
            elif info.coverage_normalize == "sqrt_stages":
                gain = gain / counts.clamp(min=1.0).sqrt()
            for i in taken:
                gain[i] = float("-inf")   # never re-pick within this round

            idx = int(torch.argmax(gain))
            picked.append(hashes[idx])
            taken.add(idx)
            min_dist = torch.minimum(min_dist, to_program[:, idx])

        return picked

    def _log_coverage_stats(self, available: List[str],
                            frame: Dict[str, torch.Tensor],
                            picked: List[str],
                            info: TopKCoverageInfo) -> None:
        """Log by how much the picks cut the pool's distance to the covered set, with the share since pruned."""
        stages = torch.cat([frame[h] for h in available], dim=0)
        reference = [frame[h] for h in self._selected if h in frame]

        if reference:
            before = torch.cdist(stages, torch.cat(reference, dim=0)).min(dim=1).values
        else:
            before = None

        picks = torch.cat([frame[h] for h in picked], dim=0)
        to_picks = torch.cdist(stages, picks).min(dim=1).values
        after = to_picks if before is None else torch.minimum(before, to_picks)

        pruned_share = sum(1 for h in self._selected
                           if short(h) in info.excluded) / max(len(self._selected), 1)

        if before is None:
            self.log.info(
                "epoch %d (%s, normalize=%s): picked %d/%d as the first cover; "
                "mean pool distance to it %.3f | selected %d",
                info.data_epoch, info.corpus, info.coverage_normalize,
                len(picked), len(available), after.mean().item(),
                len(self._selected) + len(picked),
            )
            return

        total = before.sum()
        reduction = ((total - after.sum()) / total.clamp(min=1e-8)).item()
        self.log.info(
            "epoch %d (%s, normalize=%s): picked %d/%d | cut the pool's "
            "uncovered distance by %.1f%% (mean %.3f -> %.3f) | selected %d, "
            "%.0f%% since pruned",
            info.data_epoch, info.corpus, info.coverage_normalize,
            len(picked), len(available), 100 * reduction,
            before.mean().item(), after.mean().item(),
            len(self._selected) + len(picked), 100 * pruned_share,
        )
