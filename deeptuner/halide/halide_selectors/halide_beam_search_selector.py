"""Halide's beam search as a schedule selector: select() runs the search; seeds come from a monotonic counter."""
from __future__ import annotations

import logging
import threading
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .base import ScheduleSelector
from ..sample_info import SampleInfo
from ..spaces import Program, Sample, Schedule


@dataclass
class BeamSearchInfo(SampleInfo):
    """SampleInfo plus the search's knobs: explore settings, and the `exploit_*` trio for the greedy probes."""
    schedules_per_program: int = 3
    dropout: int = 1
    beam_size: int = 1

    exploit_searches_per_program: int = 0
    exploit_dropout: int = 100
    exploit_beam_size: int = 32


class HalideBeamSearchScheduleSelector(ScheduleSelector):
    """Beam search in two modes: per (round, program) the first exploit_searches_per_program calls exploit."""

    sample_info_cls = BeamSearchInfo

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.log = logging.getLogger("halide_beam_search_selector")
        self._seed_lock = threading.Lock()
        self._next_seed_value = 0
        self._calls: Dict[tuple, int] = defaultdict(int)

    def _next_seed_and_index(self, key: tuple) -> tuple[int, int]:
        """A fresh seed and the key's call count so far, under one lock so that two threads cannot both read 0."""
        with self._seed_lock:
            seed = self._next_seed_value
            self._next_seed_value += 1
            index = self._calls[key]
            self._calls[key] = index + 1
        return seed, index

    def select(self, program: Program, info: BeamSearchInfo) -> Optional[Sample]:
        seed, index = self._next_seed_and_index((info.data_epoch, program.hash))
        if index < info.exploit_searches_per_program:
            dropout, beam_size = info.exploit_dropout, info.exploit_beam_size
        else:
            dropout, beam_size = info.dropout, info.beam_size
        schedule = Schedule(search_params=[dropout, beam_size, seed])
        sample = Sample(program=program, schedule=schedule)

        sample_dir = info.executor.build(sample, f"sampling:{info.corpus}")
        if sample_dir is None:
            return None
        return sample
