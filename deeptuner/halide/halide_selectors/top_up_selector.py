"""Top-up selector: draws only the programs the corpus lacks, so num_programs is a target and a run can resume."""
from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from .base import ProgramSelector
from .random_selector import RandomProgramSelector
from ..sample_info import SampleInfo
from ..spaces import Program
from ...utils.execution_db import get_global_db


@dataclass
class TopUpSelectorInfo(SampleInfo):
    """SampleInfo plus one knob; `num_programs` is the size the corpus should reach, not how many to return."""

    count_excluded: bool = True


class TopUpProgramSelector(ProgramSelector):

    sample_info_cls = TopUpSelectorInfo

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("top_up_program_selector")
        self._random = RandomProgramSelector(cfg)

    def select(self, info: TopUpSelectorInfo) -> List[Program]:
        existing = self._count_existing(info)
        deficit = info.num_programs - existing
        if deficit <= 0:
            self.log.info(
                "top_up_program_selector: corpus %r already holds %d program(s) "
                "against a target of %d; drawing none",
                info.corpus, existing, info.num_programs,
            )
            return []

        self.log.info(
            "top_up_program_selector: corpus %r holds %d of %d program(s); "
            "drawing %d fresh", info.corpus, existing, info.num_programs, deficit,
        )
        programs = self._random.select(
            dataclasses.replace(info, num_programs=deficit)
        )
        if len(programs) < deficit:
            self.log.warning(
                "top_up_program_selector: asked the random selector for %d "
                "program(s), got %d; the corpus will end this round below its "
                "target of %d", deficit, len(programs), info.num_programs,
            )
        return programs

    def _count_existing(self, info: TopUpSelectorInfo) -> int:
        """Distinct programs in `info.corpus`: benchmarked per the DB and with a batch dir under the corpus root."""
        db = get_global_db()
        records = db.get_system_data(system=info.system, success_only=True)
        hashes = list(dict.fromkeys(r['program'] for r in records))

        root = Path(info.corpus_root)
        count = 0
        num_excluded = 0
        for program_hash in hashes:
            if not (root / f"batch_{program_hash}").is_dir():
                continue
            if program_hash in info.excluded:
                num_excluded += 1
                if not info.count_excluded:
                    continue
            count += 1

        if num_excluded:
            self.log.info(
                "top_up_program_selector: %d of the %d program(s) in corpus %r "
                "are pruned; count_excluded is %s, so they %s toward the target",
                num_excluded, count, info.corpus, info.count_excluded,
                "count" if info.count_excluded else "do not count",
            )
        return count
