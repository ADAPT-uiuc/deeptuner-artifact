"""Base class for active learning candidate selectors."""
from __future__ import annotations

import abc
import logging
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

_log = logging.getLogger(__name__)


class CandidateSelector(abc.ABC):
    """Selects which schedule candidates to execute next. build_index() once per epoch, select() once per input."""

    def build_index(self, model: Any, candidate_pool: List[str],
                    schedule_space: Any) -> None:
        """Pre-build search structure over candidate_pool. No-op by default."""
        pass

    @staticmethod
    def embed_schedule_pool(
        model: Any,
        candidate_pool: List[str],
        schedule_space: Any,
    ) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
        """Embed all schedules via model.schedule_encoder. Returns (valid_pool, embeddings, raw_vecs)."""
        parsed: List[Tuple[str, np.ndarray]] = []
        parse_failures = 0
        for sched_str in candidate_pool:
            try:
                assignment = schedule_space.parse_schedule_string(sched_str)
                vec = schedule_space.encode_to_vector(assignment)
                parsed.append((sched_str, vec))
            except Exception as _parse_exc:
                parse_failures += 1
                if parse_failures <= 3:
                    _log.debug(
                        "embed_schedule_pool: parse/encode failed for %r: %s",
                        sched_str[:60], _parse_exc
                    )
                continue

        if parse_failures:
            _log.warning(
                "embed_schedule_pool: %d/%d schedules failed parse/encode",
                parse_failures, len(candidate_pool)
            )

        if not parsed:
            _log.warning(
                "embed_schedule_pool: all %d schedules failed parse/encode — "
                "returning empty pool", len(candidate_pool)
            )
            return [], [], []

        # Embedded 128 at a time.
        valid_pool: List[str] = []
        embeddings: List[np.ndarray] = []
        raw_vecs: List[np.ndarray] = []
        batch_size = 128

        try:
            _device = next(model.parameters()).device
        except StopIteration:
            _device = torch.device('cpu')

        with torch.no_grad():
            for i in range(0, len(parsed), batch_size):
                batch = parsed[i : i + batch_size]
                names_batch = [s for s, _ in batch]
                vecs_batch = [v for _, v in batch]
                t = torch.from_numpy(np.stack(vecs_batch)).float().to(_device)
                try:
                    embs = model.schedule_encoder(t).cpu().numpy()
                    valid_pool.extend(names_batch)
                    embeddings.extend(embs)
                    raw_vecs.extend(vecs_batch)
                except Exception as _batch_exc:
                    _log.warning(
                        "embed_schedule_pool: batch embed failed (%s), "
                        "falling back to one-at-a-time", _batch_exc
                    )
                    # Fall back to one-at-a-time if batch fails
                    for name, vec in zip(names_batch, vecs_batch):
                        try:
                            emb = model.schedule_encoder(
                                torch.from_numpy(vec).float().unsqueeze(0).to(_device)
                            ).cpu().numpy()[0]
                            valid_pool.append(name)
                            embeddings.append(emb)
                            raw_vecs.append(vec)
                        except Exception as _single_exc:
                            _log.debug(
                                "embed_schedule_pool: single embed failed for %s (%s)",
                                name, _single_exc
                            )
                            continue
        return valid_pool, embeddings, raw_vecs

    @abc.abstractmethod
    def select(
        self,
        model: Any,
        input_embedding: np.ndarray,
        candidate_pool: List[str],
        k: int,
        excluded: Set[str],
    ) -> List[str]:
        """Return up to k schedule strings to execute for this input; skip any in excluded."""
        raise NotImplementedError
