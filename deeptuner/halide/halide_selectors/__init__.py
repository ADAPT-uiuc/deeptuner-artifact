"""Selector registry: config names resolve here at construction, so a bad name fails at startup."""
from __future__ import annotations

from typing import Any, Dict

from ...training.selectors import register_program_selector
from .base import CandidateSelector, ProgramSelector, ScheduleSelector
from .embedders import (CONFIG_EMBED_DIM, PROGRAM_EMBEDDERS, STAGE_EMBEDDERS,
                        embed_from_config, embed_from_features,
                        embed_from_model, embed_mixed, embed_stages_pca,
                        embed_stages_raw, make_program_embedder,
                        make_stage_embedder, mixed_blocks, stage_features)
from .coverage_selector import (TopKCoverageInfo,
                                TopKCoverageProgramSelector)
from .generator_seed_selector import (GeneratorSeedInfo,
                                      GeneratorSeedProgramSelector)
from .halide_beam_search_selector import (BeamSearchInfo,
                                          HalideBeamSearchScheduleSelector)
from .identity_schedule_selector import HalideIdentityScheduleSelector
from .identity_selector import IdentityProgramSelector
from .random_selector import RandomProgramSelector
from .stage_novelty_selector import (StageNoveltyRandomInfo,
                                     StageNoveltyRandomProgramSelector)
from .top_up_selector import TopUpProgramSelector, TopUpSelectorInfo
from .topk_farthest_selector import TopKFarthestProgramSelector, TopKFarthestInfo
from .topk_farthest_random_selector import (TopKFarthestRandomInfo,
                                            TopKFarthestRandomProgramSelector)

PROGRAM_SELECTORS: Dict[str, type] = {
    "random": RandomProgramSelector,
    "identity": IdentityProgramSelector,
    "topkfarthest": TopKFarthestProgramSelector,
    "topkfarthest_random": TopKFarthestRandomProgramSelector,
    "topkcoverage": TopKCoverageProgramSelector,
    "stage_novelty_random": StageNoveltyRandomProgramSelector,
    "top_up": TopUpProgramSelector,
    "generator_seed": GeneratorSeedProgramSelector,
}

for _name, _cls in PROGRAM_SELECTORS.items():
    register_program_selector(_name, _cls, system="halide")

SCHEDULE_SELECTORS: Dict[str, type] = {
    "halide_beam": HalideBeamSearchScheduleSelector,
    "identity_schedule": HalideIdentityScheduleSelector,
}


def _make(registry: Dict[str, type], kind: str, name: str,
          cfg: Dict[str, Any]) -> Any:
    try:
        selector_cls = registry[name]
    except KeyError:
        raise ValueError(
            f"unknown {kind} selector {name!r}; known: {sorted(registry)}"
        ) from None
    return selector_cls(cfg)


def make_program_selector(name: str, cfg: Dict[str, Any]) -> ProgramSelector:
    return _make(PROGRAM_SELECTORS, "program", name, cfg)


def make_schedule_selector(name: str, cfg: Dict[str, Any]) -> ScheduleSelector:
    return _make(SCHEDULE_SELECTORS, "schedule", name, cfg)


__all__ = [
    "CONFIG_EMBED_DIM",
    "PROGRAM_EMBEDDERS",
    "STAGE_EMBEDDERS",
    "StageNoveltyRandomInfo",
    "StageNoveltyRandomProgramSelector",
    "TopKCoverageInfo",
    "TopKFarthestInfo",
    "TopKFarthestRandomInfo",
    "BeamSearchInfo",
    "CandidateSelector",
    "GeneratorSeedInfo",
    "GeneratorSeedProgramSelector",
    "HalideBeamSearchScheduleSelector",
    "HalideIdentityScheduleSelector",
    "IdentityProgramSelector",
    "PROGRAM_SELECTORS",
    "ProgramSelector",
    "RandomProgramSelector",
    "TopKCoverageProgramSelector",
    "TopKFarthestProgramSelector",
    "TopKFarthestRandomProgramSelector",
    "TopUpProgramSelector",
    "TopUpSelectorInfo",
    "SCHEDULE_SELECTORS",
    "ScheduleSelector",
    "embed_from_config",
    "embed_from_features",
    "embed_from_model",
    "embed_mixed",
    "embed_stages_pca",
    "embed_stages_raw",
    "make_program_embedder",
    "make_stage_embedder",
    "mixed_blocks",
    "stage_features",
    "make_program_selector",
    "make_schedule_selector",
]
