"""HNSW-based candidate selector. Requires hnswlib_mod (WACO custom build) or standard hnswlib."""
from __future__ import annotations

import logging
import os
import tempfile
from typing import Any, Dict, List, Set

import numpy as np

from .base import CandidateSelector

logger = logging.getLogger(__name__)

from deeptuner.utils.hnsw import hnswlib as _hnswlib


class HNSWSelector(CandidateSelector):
    """Nearest-neighbour selector using HNSW. Requires model.schedule_encoder for input-independent embeddings."""

    def __init__(self, embedding_dim: int, ef_construction: int = 200,
                 M: int = 32, ef_search: int = 0):
        self.dim = embedding_dim
        self.ef_construction = ef_construction
        self.M = M
        self.ef_search = ef_search
        self._index = None
        self._pool: list[str] = []
        self._pool_vecs: Dict[str, np.ndarray] = {}

    def build_index(self, model: Any, candidate_pool: List[str],
                    schedule_space: Any) -> None:
        """Pre-embed all candidates and build the HNSW index."""
        valid_pool, embeddings, raw_vecs = self.embed_schedule_pool(
            model, candidate_pool, schedule_space
        )

        if not embeddings:
            logger.warning(
                "HNSWSelector.build_index: embed_schedule_pool returned 0 embeddings "
                "from pool of %d — index will be None and select() will return []",
                len(candidate_pool),
            )
            self._index = None
            self._pool = []
            self._pool_vecs = {}
            return

        self._pool_vecs = dict(zip(valid_pool, raw_vecs))

        emb_array = np.stack(embeddings).astype(np.float32)

        index_l2 = _hnswlib.Index(space='l2', dim=self.dim)
        index_l2.init_index(
            max_elements=len(emb_array),
            ef_construction=self.ef_construction,
            M=self.M,
        )
        index_l2.add_items(emb_array, list(range(len(emb_array))))

        import tempfile as _tempfile
        with _tempfile.NamedTemporaryFile(suffix='.hnsw.bin', delete=False) as _tf:
            tmp = _tf.name
        try:
            index_l2.save_index(tmp)
            index_ip = _hnswlib.Index(space='ip', dim=self.dim)
            index_ip.load_index(tmp, max_elements=len(emb_array))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

        self._index = index_ip
        self._pool = valid_pool
        logger.info(
            "HNSWSelector.build_index: index built with %d schedules (pool=%d)",
            len(valid_pool), len(candidate_pool),
        )

    def select(
        self,
        model: Any,
        input_embedding: np.ndarray,
        candidate_pool: List[str],
        k: int,
        excluded: Set[str],
    ) -> List[str]:
        if self._index is None or not self._pool:
            logger.warning(
                "HNSWSelector.select: index is None (build_index not called or "
                "returned 0 embeddings) — returning empty candidate list"
            )
            return []

        query_k = min(k + len(excluded), len(self._pool))
        ef = self.ef_search if self.ef_search > 0 else 200
        self._index.set_ef(ef)

        query = input_embedding.reshape(1, -1).astype(np.float32)
        labels, _ = self._index.knn_query(query, k=query_k)

        results: list[str] = []
        for idx in labels[0]:
            if idx < 0 or idx >= len(self._pool):
                continue
            sched = self._pool[idx]
            if sched not in excluded:
                results.append(sched)
            if len(results) >= k:
                break
        return results
