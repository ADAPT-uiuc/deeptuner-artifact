"""Identity schedule selector: a program's already-benchmarked schedules, or one replayed round's; no search."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

from .base import ScheduleSelector
from ..halide_dataset import HalideSampleParser
from ..sample_info import SampleInfo
from ..spaces import Program, Sample, Schedule, short
from ...utils.execution_db import get_global_db


class HalideIdentityScheduleSelector(ScheduleSelector):

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("identity_schedule_selector")

    def select(self, program: Program, info: SampleInfo) -> List[Sample]:
        db = get_global_db()
        if info.replay_run_id is not None:
            hashes = [schedule for prog, schedule in db.get_epoch_membership(
                run_id=info.replay_run_id,
                system=info.system,
                epoch=info.data_epoch,
                corpus=info.corpus,
            ) if prog == short(program.hash)]
        else:
            records = db.get_system_data(
                system=info.system,
                program=short(program.hash),
                success_only=True,
            )
            hashes = list(dict.fromkeys(r['schedule'] for r in records))

        samples: List[Sample] = []
        num_unreadable = 0
        for schedule_hash in hashes:
            sdir = ( Path(info.corpus_root)
                    / f"batch_{short(program.hash)}"
                    / f"sample_{short(schedule_hash)}")

            features = HalideSampleParser.parse_schedule_features(
                str(sdir / "random_pipeline.featurization")
            )
            if features is None:
                num_unreadable += 1
                continue

            schedule = Schedule(search_params=[], config=features.tolist())
            samples.append(Sample(program=program, schedule=schedule))

        if num_unreadable and info.replay_run_id is not None:
            self.log.warning(
                "identity_schedule_selector: run %s epoch %d names %d "
                "schedule(s) for pipeline %s with no readable featurization "
                "under %s; the corpus tree does not match the run being "
                "replayed, and this round will differ from it",
                info.replay_run_id, info.data_epoch, num_unreadable,
                short(program.hash), info.corpus_root,
            )
        elif num_unreadable:
            self.log.info(
                "identity_schedule_selector: pipeline %s has %d schedule(s) in "
                "the DB with no readable featurization under %s (most likely "
                "collected for another corpus); returning the other %d",
                short(program.hash), num_unreadable, info.corpus_root,
                len(samples),
            )
        if not samples:
            self.log.warning(
                "identity_schedule_selector: no replayable schedules for "
                "pipeline %s in corpus %r — it will contribute nothing to "
                "this round", short(program.hash), info.corpus,
            )
        return samples
