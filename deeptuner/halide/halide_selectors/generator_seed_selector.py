"""Generator-seed selector: a seed and no choice stream; the generator draws the program, as Adams et al. 2019 did."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from .base import ProgramSelector
from ..sample_info import SampleInfo
from ..spaces import Program, short

_MAX_SEED = 2 ** 31 - 1


@dataclass
class GeneratorSeedInfo(SampleInfo):
    """SampleInfo plus the seed arithmetic: seed = seed_offset + round_index * seed_stride + i."""

    max_stages: int = 20
    seed_offset: int = 0
    seed_stride: int = 1_000_000


class GeneratorSeedProgramSelector(ProgramSelector):

    sample_info_cls = GeneratorSeedInfo

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("generator_seed_program_selector")

    def select(self, info: GeneratorSeedInfo) -> List[Program]:
        if info.max_stages < 3:
            raise ValueError(
                f"generator_seed: max_stages must be >= 3 (the generator "
                f"builds max_stages - 2 stages), got {info.max_stages}")
        first = info.seed_offset + info.round_index * info.seed_stride
        programs: List[Program] = []
        skipped = 0
        for i in range(info.seed_stride):
            if len(programs) == info.num_programs:
                break
            seed = first + i
            if seed > _MAX_SEED:
                raise ValueError(
                    f"generator_seed: seed {seed} exceeds the generator's "
                    f"int32 range; lower seed_offset or seed_stride")
            program = Program(config=[], seed=seed, max_stages=info.max_stages)
            if short(program.hash) in info.excluded:
                skipped += 1
                continue
            programs.append(program)
        if len(programs) < info.num_programs:
            raise ValueError(
                f"generator_seed: seed_stride {info.seed_stride} is too small "
                f"for num_programs {info.num_programs} with {skipped} excluded")
        self.log.info(
            "generator_seed: %d programs, seeds %d..%d, max_stages=%d "
            "(%d excluded skipped)", len(programs), programs[0].seed if programs
            else first, programs[-1].seed if programs else first,
            info.max_stages, skipped,
        )
        return programs
