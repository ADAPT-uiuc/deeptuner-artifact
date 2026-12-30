"""Program space for Halide: one program selector per sampling policy, and the pipeline-feature encoding."""
from __future__ import annotations

import logging
import os
import struct
import shutil
from pathlib import Path
from typing import Any, Dict, List

from .spaces import (
    PIPELINE_FEATS_FILE_NAME,
    Program,
    ProgramSpace,
    Sample,
    Schedule,
    short,
)
from .halide_dataset import PIPELINE_FEATURES_PER_STAGE, HalideSampleParser
from .sample_info import SampleInfo
from .halide_selectors import ProgramSelector, make_program_selector
from . import step_timing


class HalideProgramSpace(ProgramSpace):

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.log = logging.getLogger("program_space")

        sampling = self.cfg['halide']['training']['sampling']
        self.selectors: Dict[str, ProgramSelector] = {
            policy: make_program_selector(spec['program']['selector'], self.cfg)
            for policy, spec in sampling.items()
        }
        self.log.info("program_space::__init__(): program selectors %s",
                      {p: type(s).__name__ for p, s in self.selectors.items()})

    def selector_for(self, policy: str) -> ProgramSelector:
        """The program selector for sampling policy `policy`; the pipeline reads its `sample_info_cls`."""
        try:
            return self.selectors[policy]
        except KeyError:
            raise ValueError(
                f"no program selector configured for sampling policy "
                f"{policy!r}; known: {sorted(self.selectors)}"
            ) from None

    def sample(self, info: SampleInfo) -> List[Program]:
        """The programs this round's selector chose; may be fewer than info.num_programs."""
        with step_timing.record("select.program"):
            programs = self.selector_for(info.policy).select(info)
        self.log.info("program_space.sample: %d programs (policy %r -> corpus %r)",
                      len(programs), info.policy, info.corpus)
        return programs

    # Encodes pipelines only.
    def encode_to_vector(self, program: Program, executor) -> Any:
        sample = Sample(program=program, schedule=Schedule(search_params=[1, 32, 0]))
        batch_dir = executor.build(sample, "nearestNeighbor")
        if batch_dir is None:
            raise RuntimeError(
                f"could not dump pipeline features for program "
                f"{short(program.hash)}; see the executor log above"
            )
        nn_embedding = os.path.join(batch_dir, PIPELINE_FEATS_FILE_NAME)

        self.append_sample_trailer(in_path=nn_embedding, out_path=nn_embedding, runtime_ms=0.0)

        parsed = HalideSampleParser.parse_pipeline_features_only(nn_embedding)
        return parsed["pipeline_features"]

    def append_sample_trailer(self, in_path, out_path, runtime_ms=0.0):
        if not os.path.samefile(in_path, out_path):
            shutil.copyfile(in_path, out_path)

        if self._has_trailer(out_path):
            return

        with open(out_path, "ab") as f:
            f.write(struct.pack("<fii", runtime_ms, 0, 0))

    @staticmethod
    def _has_trailer(path) -> bool:
        num_floats = os.path.getsize(path) // 4
        return num_floats % PIPELINE_FEATURES_PER_STAGE == 3
