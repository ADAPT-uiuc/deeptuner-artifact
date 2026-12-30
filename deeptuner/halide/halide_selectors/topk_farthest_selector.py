"""Farthest-point selector: each round returns the pooled programs farthest from those it has already chosen."""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set

import torch

from .base import CandidateSelector, ProgramSelector
from .embedders import make_program_embedder
from ..sample_info import SampleInfo
from ..spaces import Program, draw_seed, short
from ..schedule_space_grammar import PipelineConfig, make_stage_grammar
from ...utils.execution_db import get_global_db


@dataclass
class TopKFarthestInfo(SampleInfo):
    """SampleInfo plus this search's knobs."""
    #: How many candidates to hold in the pool.
    program_pool_size: int = 1000
    max_redraws: int = 8
    min_stages: int = 5
    max_stages: int = 20
    refill_below: int = 0
    program_embedding: str = "model"


class TopKFarthestProgramSelector(ProgramSelector, CandidateSelector):
    """Greedy farthest-point sampling: each pick is farthest from the selected set and from this round's picks."""
    sample_info_cls = TopKFarthestInfo

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("topk_farthest_program_selector")

        self.log_dir = Path(cfg['halide']['training']['logging']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "topk_farthest_program_selector_logs.out"
        self._pool_path = self.log_dir / "topk_farthest_pool.json"

        self.stage_grammar = make_stage_grammar()

        self._pool: Dict[str, Program] = {}
        self._feats: Dict[str, torch.Tensor] = {}
        self._selected: Set[str] = set()
        self._seeded_from_db = False

    def _ensure_pool(self, info: TopKFarthestInfo) -> None:
        """Build or reload the candidate pool. Idempotent."""
        if self._pool:
            return

        loaded = self._load_pool()
        if loaded:
            self.log.info("reloaded %d pooled programs from %s",
                          len(loaded), self._pool_path)

        missing = info.program_pool_size - len(loaded)
        drawn = self._draw(missing, info) if missing > 0 else []
        if drawn:
            self.log.info("drew %d fresh programs to fill the pool", len(drawn))

        self._add_to_pool(loaded + drawn, info)
        self._persist_pool()
        self._seed_selected_from_db(info)

        self.log.info(
            "pool ready: %d programs, %d already selected in earlier runs",
            len(self._pool), len(self._selected),
        )

    def build_index(self, candidate_pool: List[Program],
                    info: TopKFarthestInfo) -> None:
        """Featurize `candidate_pool` and adopt it as the pool."""
        self._add_to_pool(candidate_pool, info)
        self._persist_pool()

    def _add_to_pool(self, programs: List[Program],
                     info: TopKFarthestInfo) -> None:
        """Featurize programs not already pooled and add them."""
        fresh = [p for p in programs if p.hash not in self._pool]
        if not fresh:
            return
        featurized, vecs = self.featurize_program_pool(fresh, info)
        for program, vec in zip(featurized, vecs):
            self._pool[program.hash] = program
            self._feats[program.hash] = vec

    def _draw(self, n: int, info: TopKFarthestInfo) -> List[Program]:
        """Draw n distinct, non-excluded programs from the grammar."""
        drawn: List[Program] = []
        seen: Set[str] = set(self._pool)
        for _ in range(n):
            program = self._sample_unexcluded(info, seen)
            if program is None:
                break
            seen.add(program.hash)
            drawn.append(program)
        return drawn

    def _sample_unexcluded(self, info: TopKFarthestInfo,
                           seen: Set[str]) -> Program | None:
        """One program neither excluded nor already drawn; None once max_redraws is spent, which shortens the pool."""
        for attempt in range(info.max_redraws):
            program = self._sample_one(info)
            if short(program.hash) not in info.excluded and program.hash not in seen:
                return program
            self.log.debug(
                "drew excluded or duplicate pipeline %s, redrawing "
                "(attempt %d/%d)", short(program.hash), attempt + 1,
                info.max_redraws,
            )
        self.log.warning(
            "%d consecutive draws were all excluded or duplicates; "
            "the pool ends up one program shorter", info.max_redraws,
        )
        return None

    def _sample_one(self, info: TopKFarthestInfo) -> Program:
        max_stages = random.randint(info.min_stages, info.max_stages)
        pipeline_sample = PipelineConfig.sample(self.stage_grammar,
                                                max_stages=max_stages)
        if self.log.isEnabledFor(logging.DEBUG):
            self.log_path.write_text(pipeline_sample.describe(self.stage_grammar))
        return Program(config=pipeline_sample.serialize(self.stage_grammar),
                       seed=draw_seed(), max_stages=max_stages)

    def _load_pool(self) -> List[Program]:
        if not self._pool_path.exists():
            return []
        try:
            entries = json.loads(self._pool_path.read_text())
        except (OSError, ValueError) as exc:
            self.log.warning("could not read pool file %s (%s); redrawing",
                             self._pool_path, exc)
            return []

        programs: List[Program] = []
        dropped = 0
        for entry in entries:
            program = Program(config=list(entry["config"]),
                              seed=int(entry.get("seed", 0)),
                              max_stages=int(entry.get("max_stages", 20)))
            if program.hash != entry.get("hash"):
                dropped += 1
                continue
            programs.append(program)
        if dropped:
            self.log.warning(
                "dropped %d of %d pooled programs on hash mismatch; they "
                "predate the current program identity and will be redrawn",
                dropped, len(entries),
            )
        return programs

    def _persist_pool(self) -> None:
        entries = [{"hash": h, "config": p.config, "seed": p.seed,
                    "max_stages": p.max_stages}
                   for h, p in self._pool.items()]
        tmp = self._pool_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(entries))
        tmp.replace(self._pool_path)

    def _seed_selected_from_db(self, info: TopKFarthestInfo) -> None:
        """Mark pooled programs that have execution rows as selected, for restarts; the DB stores short hashes."""
        if self._seeded_from_db:
            return
        self._seeded_from_db = True

        try:
            records = get_global_db().get_system_data(system=info.system,
                                                      success_only=True)
        except Exception as exc:
            self.log.warning("could not read execution history (%s); "
                             "starting with an empty selected set", exc)
            return

        by_short = {short(h): h for h in self._pool}
        known = {r['program'] for r in records}
        self._selected |= {by_short[s] for s in known & by_short.keys()}

    def select(self, info: TopKFarthestInfo) -> List[Program]:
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

        frame = self._embed_pool(info)
        cand_emb = torch.stack([frame[h] for h in available])
        reference = [h for h in self._selected if h in frame]
        ref_emb = (torch.stack([frame[h] for h in reference]) if reference
                   else cand_emb.new_empty((0, cand_emb.shape[1])))

        picked = self._farthest_point_pick(available, cand_emb, ref_emb, k)
        self._selected.update(picked)
        self._log_selection_stats(available, cand_emb, picked, info)

        return [self._pool[h] for h in picked]

    def _embed_pool(self, info: TopKFarthestInfo) -> Dict[str, torch.Tensor]:
        """The whole pool, embedded and standardized per dimension, by hash; the frame moves only on a refill."""
        order = list(self._pool)
        embeddings = make_program_embedder(info.program_embedding)(
            [self._feats[h] for h in order], info,
            [self._pool[h] for h in order],
        )

        std = embeddings.std(dim=0)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        return dict(zip(order, (embeddings - embeddings.mean(dim=0)) / std))

    def _farthest_point_pick(self, hashes: List[str], cand_emb: torch.Tensor,
                             ref_emb: torch.Tensor, k: int) -> List[str]:
        """Greedy farthest-point sampling, k picks; min_dist[i] is candidate i's distance to the covered set."""
        if len(ref_emb):
            min_dist = torch.cdist(cand_emb, ref_emb).min(dim=1).values
            picked: List[str] = []
        else:
            seed = random.randrange(len(hashes))
            picked = [hashes[seed]]
            min_dist = torch.norm(cand_emb - cand_emb[seed], dim=1)
            min_dist[seed] = -1.0

        while len(picked) < k:
            idx = int(torch.argmax(min_dist))
            picked.append(hashes[idx])
            min_dist = torch.minimum(
                min_dist, torch.norm(cand_emb - cand_emb[idx], dim=1)
            )
            min_dist[idx] = -1.0   # never re-pick within this round
        return picked

    def _refill_if_needed(self, available: List[str],
                          info: TopKFarthestInfo) -> List[str]:
        """Top the pool up once fewer than the threshold remain selectable; returns the selectable hashes."""
        threshold = info.refill_below or 10 * info.num_programs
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

    def _log_selection_stats(self, available: List[str],
                             embeddings: torch.Tensor, picked: List[str],
                             info: TopKFarthestInfo) -> None:
        """Log the picks' mean radius against the pool's and the share of selected programs since pruned."""
        index = {h: i for i, h in enumerate(available)}
        centroid = embeddings.mean(dim=0)
        radii = torch.norm(embeddings - centroid, dim=1)
        picked_radii = radii[[index[h] for h in picked]]

        pruned_share = sum(1 for h in self._selected
                           if short(h) in info.excluded) / max(len(self._selected), 1)

        self.log.info(
            "epoch %d (%s, embedding=%s): picked %d/%d | mean radius picked "
            "%.3f vs pool %.3f (ratio %.2f) | selected %d, %.0f%% since pruned",
            info.data_epoch, info.corpus, info.program_embedding,
            len(picked), len(available),
            picked_radii.mean().item(), radii.mean().item(),
            (picked_radii.mean() / radii.mean().clamp(min=1e-8)).item(),
            len(self._selected), 100 * pruned_share,
        )
