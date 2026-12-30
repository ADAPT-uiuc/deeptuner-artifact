"""Random program selector: fresh pipelines drawn from the grammar, through the framework's RandomProgramSelector."""
from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict, List

from ...training.selectors import (
    RandomProgramSelector as FrameworkRandomProgramSelector, SelectionRequest)
from ...training.selectors.random_program import MAX_REDRAWS as _MAX_REDRAWS
from .base import ProgramSelector, dotted_name
from ..sample_info import SampleInfo
from ..spaces import Program, draw_seed, short
from ..schedule_space_grammar import PipelineConfig, make_stage_grammar

_MIN_MAX_STAGES = 5
_MAX_MAX_STAGES = 20


class RandomProgramSelector(ProgramSelector):

    core_selector_class = dotted_name(FrameworkRandomProgramSelector)

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("random_program_selector")
        self.log.info("random_program_selector::__init__(): Building grammar...")

        self.log_dir = Path(cfg['halide']['training']['logging']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "random_program_selector_logs.out"

        self.stage_grammar = make_stage_grammar()

        self._core = FrameworkRandomProgramSelector(
            draw=self._sample_one, key=lambda program: short(program.hash),
            max_redraws=_MAX_REDRAWS, log=self.log)

    def select(self, info: SampleInfo) -> List[Program]:
        """`info.num_programs` fresh pipelines, none in info.excluded; short if a program's redraws are all excluded."""
        return self._core.select(SelectionRequest(
            num_programs=info.num_programs, excluded=info.excluded))

    def _sample_one(self) -> Program:
        max_stages = random.randint(_MIN_MAX_STAGES, _MAX_MAX_STAGES)
        seed = draw_seed()

        pipeline_sample = PipelineConfig.sample(self.stage_grammar,
                                                max_stages=max_stages)

        description = pipeline_sample.describe(self.stage_grammar)
        self.log_path.write_text(description)
        self.log.info("Pipeline description written to %s", self.log_path)

        choices_list = pipeline_sample.serialize(self.stage_grammar)
        self.log.info("Serialized pipeline to %d integers (max_stages=%d, "
                      "seed=%d)", len(choices_list), max_stages, seed)

        return Program(config=choices_list, seed=seed, max_stages=max_stages)
