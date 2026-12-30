"""Shared DeepTuner utilities."""
from __future__ import annotations

import os
import random
from typing import Dict, Any, Iterable, List, Optional, TypeVar

T = TypeVar('T')

_MATRIX_EXTENSIONS = ('.csr', '.mtx', '.mm')


def set_seed(seed: Optional[int]) -> None:
    """Seed torch, CUDA, numpy and Python's random; None leaves the run unseeded."""
    if seed is None:
        return
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def derive_seed(seed: Optional[int], *labels: Any) -> Optional[int]:
    """A 32-bit seed for a named use of the run's seed (None stays None): no two rounds or purposes share a stream."""
    if seed is None:
        return None
    import hashlib
    text = "/".join([str(int(seed))] + [str(x) for x in labels])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def input_name(path: str) -> str:
    """Return the stem of a file path (no directory, no extension)."""
    return os.path.splitext(os.path.basename(path))[0]


# Backward-compatible alias
matrix_name = input_name


def resolve_matrix_path(matrix: str, dataset_path: str) -> str:
    """A matrix's absolute path: under dataset_path unless absolute, .csr appended when no .csr/.mtx/.mm extension."""
    path = matrix if os.path.isabs(matrix) else os.path.join(dataset_path, matrix)
    if not path.endswith(_MATRIX_EXTENSIONS):
        path += '.csr'
    return path


def deduplicate_ordered(items: Iterable[T]) -> List[T]:
    """Return a list with duplicates removed, preserving first-seen order."""
    seen: set = set()
    result: List[T] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result
