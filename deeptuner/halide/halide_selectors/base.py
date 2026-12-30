"""Base classes of the sampling selectors: ProgramSelector, ScheduleSelector and the CandidateSelector mixin."""

from __future__ import annotations

import abc
import logging
from typing import Any, List, Optional, Tuple

import torch

from ...training.selectors.program import (
    ProgramSelector as FrameworkProgramSelector)
from ..sample_info import SampleInfo
from ..spaces import Program, short, Sample

_log = logging.getLogger(__name__)


def dotted_name(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


class ProgramSelector(FrameworkProgramSelector):
    """The framework's program-selector interface, with a SampleInfo as the round's request."""

    sample_info_cls: type = SampleInfo

    core_selector_class: Optional[str] = None

    @abc.abstractmethod
    def select(self, info: SampleInfo) -> List[Program]:
        """Up to info.num_programs programs, none in info.excluded; fewer is allowed and callers tolerate it."""
        raise NotImplementedError


class ScheduleSelector(abc.ABC):
    """Finds one schedule for one program by running the search; called from a thread pool, so thread-safe."""

    sample_info_cls: type = SampleInfo

    @abc.abstractmethod
    def select(self, program: Program, info: SampleInfo) -> Optional[Sample]:
        """A finalized Sample, or None if the search failed; a schedule found before is still returned."""
        raise NotImplementedError


_MAX_FEATURIZE_FAILURE_RATE = 0.1


class CandidateSelector:
    """Pool mixin: featurizing is costly and model-independent, embedding is cheap and redone every epoch."""

    def build_index(self, candidate_pool: List[Program],
                    info: SampleInfo) -> None:
        """Pre-build search structure over candidate_pool. No-op by default."""
        pass

    @staticmethod
    def featurize_program_pool(
        candidate_pool: List[Program],
        info: SampleInfo,
    ) -> Tuple[List[Program], List[torch.Tensor]]:
        """The programs that featurize with their (num_stages, 40, 7) tensors; raises if over a tenth fail."""
        program_space = info.program_space
        executor = info.executor

        programs: List[Program] = []
        vecs: List[torch.Tensor] = []
        failures = 0

        for program in candidate_pool:
            try:
                raw = program_space.encode_to_vector(program, executor)
                vecs.append(torch.as_tensor(raw).permute(2, 0, 1).contiguous())
                programs.append(program)
            except Exception as exc:
                failures += 1
                if failures <= 3:
                    _log.warning(
                        "featurize_program_pool: encode failed for %s: %s",
                        short(program.hash), exc,
                    )

        if failures:
            rate = failures / max(len(candidate_pool), 1)
            if rate > _MAX_FEATURIZE_FAILURE_RATE:
                raise RuntimeError(
                    f"featurize_program_pool: {failures}/{len(candidate_pool)} "
                    f"programs failed to featurize ({rate:.0%}); see the "
                    f"executor log above"
                )
            _log.warning(
                "featurize_program_pool: %d/%d programs failed to featurize",
                failures, len(candidate_pool),
            )

        return programs, vecs

    @staticmethod
    def embed_features(vecs: List[torch.Tensor], model: Any) -> torch.Tensor:
        """(N, D) CPU embeddings under the current weights, rows in step with `vecs`; shapes differ, so no batching."""
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device('cpu')

        embeddings: List[torch.Tensor] = []
        with torch.no_grad():
            for vec in vecs:
                emb = model.create_program_embedding(vec.float().to(device))
                embeddings.append(emb.cpu())

        return torch.stack(embeddings)
