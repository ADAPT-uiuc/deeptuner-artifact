"""Schedule space for Halide: sampling a schedule is running the autoscheduler's search, one selector per policy."""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from .errors import WeightsLoadError
from .sample_info import SampleInfo
from .halide_selectors import (HalideIdentityScheduleSelector, ScheduleSelector,
                               make_schedule_selector)
from .spaces import Program, Sample, Schedule, ScheduleSpace
from . import step_timing


class HalideScheduleSpace(ScheduleSpace):

    def __init__(self, config: Dict[str, Any]):
        self.cfg = config

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        self.log = logging.getLogger("schedule_space")


        sampling = self.cfg['halide']['training']['sampling']
        self.selectors: Dict[str, ScheduleSelector] = {
            policy: make_schedule_selector(spec['schedule']['selector'], self.cfg)
            for policy, spec in sampling.items()
        }
        self.log.info("schedule_space::__init__(): schedule selectors %s",
                      {p: type(s).__name__ for p, s in self.selectors.items()})

    def selector_for(self, policy: str) -> ScheduleSelector:
        """The schedule selector for sampling policy `policy`; the pipeline reads its `sample_info_cls`."""
        try:
            return self.selectors[policy]
        except KeyError:
            raise ValueError(
                f"no schedule selector configured for sampling policy "
                f"{policy!r}; known: {sorted(self.selectors)}"
            ) from None

    def sample(self, programs: List[Program], info: SampleInfo) -> List[Sample]:
        """Search for schedules for `programs`; returns the Samples found: fewer when a search fails, repeats kept."""
        selector = self.selector_for(info.policy)

        def select(program: Program):
            """selector.select, timed; called from the pool, so `select.schedule` sums slot-time across threads."""
            with step_timing.record("select.schedule"):
                return selector.select(program, info)

        if (isinstance(selector, HalideIdentityScheduleSelector)):
            identity_results: List[Sample] = []
            for program in programs:
                try:
                    identity_results.extend(select(program))
                except Exception as e:
                    self.log.warning(
                        "Identity schedule read raised for pipeline %s: %s",
                        program.hash, e,
                    )
            return identity_results


        requests = [
            program
            for program in programs
            for _ in range(info.schedules_per_program)
        ]

        num_cores = self.cfg.get('system', {}).get('num_cores', os.cpu_count() or 1)
        threads_per_generator = self.cfg.get('halide', {}).get('training', {}).get(
            'threads_per_generator', 4
        )
        max_workers = max(1, min(len(requests), num_cores // threads_per_generator))

        results: List[Optional[Sample]] = [None] * len(requests)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_idx = {
                pool.submit(select, program): i
                for i, program in enumerate(requests)
            }
            for fut in as_completed(future_to_idx):
                i = future_to_idx[fut]
                try:
                    results[i] = fut.result()
                except WeightsLoadError:
                    raise
                except Exception as e:
                    self.log.warning(
                        "Schedule search raised for pipeline %s: %s",
                        requests[i].hash, e,
                    )

        samples = [s for s in results if s is not None]
        if len(samples) < len(requests):
            self.log.warning(
                "schedule_space.sample: requested %d schedules, got %d "
                "(the rest are search failures; re-found schedules are kept)",
                len(requests), len(samples),
            )

        self._log_search_mix(samples)
        return samples

    def _log_search_mix(self, samples: List[Sample]) -> None:
        """How this round's searches were parameterized, [dropout, beam] first."""
        if not samples:
            return
        mix: Dict[tuple, int] = {}
        for sample in samples:
            params = sample.schedule.search_params
            if len(params) >= 2:
                mix[(params[0], params[1])] = mix.get((params[0], params[1]), 0) + 1
        if mix:
            self.log.info(
                "schedule_space.sample: %d schedule(s) by search setting — %s",
                len(samples),
                ", ".join(f"dropout={d} beam={b}: {n}"
                          for (d, b), n in sorted(mix.items())),
            )

    def parse_schedule_string(self):
        pass
