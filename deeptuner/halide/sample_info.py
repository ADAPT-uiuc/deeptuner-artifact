"""SampleInfo, the carrier passed to a selector's select(); a selector's `sample_info_cls` may subclass it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Set

import torch


@dataclass
class SampleInfo:
    system: Optional[str] = None
    program_selector: str = "random"
    schedule_selector: str = "random"
    input_selector: str = "random"

    policy: str = "train"
    corpus: str = "train"
    corpus_root: str = ""

    num_programs: int = 10

    epoch: int = 0
    data_epoch: int = 0
    round_index: int = 0
    replay_run_id: Optional[str] = None
    model: Any = None
    executor: Any = None
    input_embeddings: Optional[List[torch.Tensor]] = None
    program_space: Any = None

    excluded: Set[str] = field(default_factory=set)
    k: int = 10
