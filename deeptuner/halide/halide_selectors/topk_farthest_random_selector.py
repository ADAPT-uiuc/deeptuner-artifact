"""Farthest-point program selection plus a uniformly random arm from the same pool; the budget is additive."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .embedders import make_program_embedder, mixed_blocks
from .topk_farthest_selector import (TopKFarthestInfo,
                                     TopKFarthestProgramSelector)
from ..spaces import Program, short


def _standardize(block: torch.Tensor) -> torch.Tensor:
    """Per-dimension z-score; a dimension with no spread is held at 1 and so drops out of the distance."""
    std = block.std(dim=0)
    std = torch.where(std > 1e-8, std, torch.ones_like(std))
    return (block - block.mean(dim=0)) / std


def _whiten(block: torch.Tensor, variance: float) -> torch.Tensor:
    """Rotate a block onto its principal directions at unit variance, keeping `variance` of it; fit on the pool."""
    std = block.std(dim=0)
    live = std > 1e-8
    if not bool(live.any()):
        return block.new_zeros((block.shape[0], 0))

    columns = block[:, live]
    x = (columns - columns.mean(dim=0)) / std[live]

    u, singular, _ = torch.linalg.svd(x, full_matrices=False)
    spectrum = singular ** 2
    total = spectrum.sum()
    if not bool(total > 0):
        return block.new_zeros((block.shape[0], 0))

    share = torch.cumsum(spectrum, dim=0) / total
    keep = int(torch.searchsorted(
        share, torch.tensor(variance, dtype=share.dtype)).item()) + 1
    keep = max(1, min(keep, x.shape[1]))
    return u[:, :keep] * (x.shape[0] ** 0.5)


@dataclass
class TopKFarthestRandomInfo(TopKFarthestInfo):
    """TopKFarthestInfo plus the size of the random arm and how the embedding's blocks are framed."""
    num_random_programs: int = 0

    embedding_whiten: bool = False
    embedding_whiten_variance: float = 0.99
    embedding_block_weights: Optional[List[float]] = None


class TopKFarthestRandomProgramSelector(TopKFarthestProgramSelector):
    """`num_programs` farthest picks, then `num_random_programs` random ones."""

    sample_info_cls = TopKFarthestRandomInfo

    def __init__(self, cfg):
        super().__init__(cfg)
        self.log = logging.getLogger("topk_farthest_random_program_selector")
        self._frame_widths: List[int] = []
        self._warned_unwhitened = False

    def select(self, info: TopKFarthestRandomInfo) -> List[Program]:
        self._ensure_pool(info)

        available = [h for h in self._pool
                     if h not in self._selected
                     and short(h) not in info.excluded]
        available = self._refill_if_needed(available, info)

        if not available:
            self.log.error("no selectable programs remain in a pool of %d; "
                           "this round collects nothing", len(self._pool))
            return []

        frame = self._embed_pool(info)
        cand_emb = torch.stack([frame[h] for h in available])

        far = self._farthest_arm(available, cand_emb, frame, info)
        drawn = self._random_arm(available, far, info)

        picked = far + drawn
        if not picked:
            self.log.error("both arms came back empty for %d available "
                           "programs; this round collects nothing",
                           len(available))
            return []

        self._selected.update(picked)
        self._log_round(available, cand_emb, far, drawn, info)
        return [self._pool[h] for h in picked]

    def _farthest_arm(self, available: List[str], cand_emb: torch.Tensor,
                      frame: Dict[str, torch.Tensor],
                      info: TopKFarthestRandomInfo) -> List[str]:
        """The parent's greedy pick; skipped at k = 0, where _farthest_point_pick would still return its seed draw."""
        k = min(info.num_programs, len(available))
        if k <= 0:
            return []

        reference = [h for h in self._selected if h in frame]
        ref_emb = (torch.stack([frame[h] for h in reference]) if reference
                   else cand_emb.new_empty((0, cand_emb.shape[1])))

        return self._farthest_point_pick(available, cand_emb, ref_emb, k)

    def _random_arm(self, available: List[str], far: List[str],
                    info: TopKFarthestRandomInfo) -> List[str]:
        """Uniform draws from what the farthest arm did not take; fewer than asked when the pool runs short."""
        wanted = info.num_random_programs
        if wanted <= 0:
            return []

        chosen = set(far)
        remaining = [h for h in available if h not in chosen]

        n = min(wanted, len(remaining))
        if n < wanted:
            self.log.warning(
                "random arm wanted %d programs but only %d candidates remain "
                "after the farthest picks; drawing %d",
                wanted, len(remaining), n,
            )
        if n <= 0:
            return []

        return random.sample(remaining, n)

    def _embed_pool(self, info: TopKFarthestRandomInfo) -> Dict[str, torch.Tensor]:
        """Embed the whole pool, framing each block apart; weights go on after framing, which would divide them out."""
        order = list(self._pool)
        embeddings = make_program_embedder(info.program_embedding)(
            [self._feats[h] for h in order], info,
            [self._pool[h] for h in order],
        )
        if embeddings.numel() == 0:
            self._frame_widths = []
            return dict(zip(order, embeddings))

        blocks = self._frame_blocks(info, embeddings.shape[1])
        weights = self._block_weights(info, len(blocks))

        framed: List[torch.Tensor] = []
        for block, weight in zip(blocks, weights):
            columns = embeddings[:, block]
            columns = (_whiten(columns, info.embedding_whiten_variance)
                       if info.embedding_whiten else _standardize(columns))
            framed.append(columns * weight)

        self._frame_widths = [part.shape[1] for part in framed]
        return dict(zip(order, torch.cat(framed, dim=1)))

    def _frame_blocks(self, info: TopKFarthestRandomInfo,
                      width: int) -> List[slice]:
        """Column groups framed independently: the two halves of `mixed`, else the whole row."""
        if info.program_embedding != "mixed":
            return [slice(0, width)]

        if not info.embedding_whiten and not self._warned_unwhitened:
            self._warned_unwhitened = True
            self.log.warning(
                "program_embedding is 'mixed' but embedding_whiten is false: "
                "the two blocks will be weighted by column count rather than "
                "by information, giving the features block roughly 75% of "
                "the distance. Set embedding_whiten: true unless this is "
                "deliberate."
            )
        return mixed_blocks(width)

    @staticmethod
    def _block_weights(info: TopKFarthestRandomInfo,
                       count: int) -> List[float]:
        """One weight per block, equal by default; raises unless the list's length is the block count."""
        weights = info.embedding_block_weights
        if weights is None:
            return [1.0] * count
        if len(weights) != count:
            raise ValueError(
                f"embedding_block_weights has {len(weights)} entries but "
                f"program_embedding {info.program_embedding!r} frames "
                f"{count} block(s)"
            )
        return [float(weight) for weight in weights]

    def _refill_if_needed(self, available: List[str],
                          info: TopKFarthestRandomInfo) -> List[str]:
        """As the parent, with the default threshold over both arms: 10 x (num_programs + num_random_programs)."""
        threshold = info.refill_below or 10 * (info.num_programs
                                               + info.num_random_programs)
        if len(available) >= threshold:
            return available

        wanted = info.program_pool_size - len(available)
        self.log.info("only %d selectable programs left (threshold %d); "
                      "drawing %d more", len(available), threshold, wanted)
        drawn = self._draw(wanted, info)
        if not drawn:
            return available
        self._add_to_pool(drawn, info)
        self._persist_pool()
        return available + [p.hash for p in drawn if p.hash in self._pool]

    def _log_round(self, available: List[str], cand_emb: torch.Tensor,
                   far: List[str], drawn: List[str],
                   info: TopKFarthestRandomInfo) -> None:
        """Log each arm's mean radius against the pool's (the random arm's ratio is near 1.0) and the pruned share."""
        index = {h: i for i, h in enumerate(available)}
        centroid = cand_emb.mean(dim=0)
        radii = torch.norm(cand_emb - centroid, dim=1)
        pool_mean = radii.mean().clamp(min=1e-8)

        def arm(picks: List[str]) -> Tuple[float, float]:
            if not picks:
                return float('nan'), float('nan')
            mean = radii[[index[h] for h in picks]].mean()
            return mean.item(), (mean / pool_mean).item()

        far_radius, far_ratio = arm(far)
        rand_radius, rand_ratio = arm(drawn)

        pruned_share = sum(1 for h in self._selected
                           if short(h) in info.excluded) / max(len(self._selected), 1)

        frame = "+".join(str(width) for width in self._frame_widths) or "empty"

        self.log.info(
            "epoch %d (%s, embedding=%s, frame=%s%s): picked %d far + %d "
            "random / %d available | radius far %.3f (ratio %.2f), random "
            "%.3f (ratio %.2f) vs pool %.3f | selected %d, %.0f%% since "
            "pruned",
            info.data_epoch, info.corpus, info.program_embedding, frame,
            " whitened" if info.embedding_whiten else "",
            len(far), len(drawn), len(available),
            far_radius, far_ratio, rand_radius, rand_ratio,
            radii.mean().item(),
            len(self._selected), 100 * pruned_share,
        )
