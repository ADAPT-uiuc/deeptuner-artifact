"""SparseTIR cost model: WACO's input encoder, combiner and predictor with a SparseTIR schedule encoder."""
import torch
import torch.nn as nn
from typing import Any, Dict, Optional

from ..models import ScheduleEncoderNN, SchedulePreprocessor
from ..waco.cost_model import WacoCostModel, WacoModelConfig
from .schedule_space import (
    SparseTIRSpmmScheduleSpace, VEC_DIM, LOOP_VOCAB, SPLIT_VOCAB,
    SparseTIRSddmmScheduleSpace, SDDMM_VEC_DIM, BOOL_VOCAB, INT_VOCAB, _SDDMM_ISBOOL,
)


class SparseTIRSchedulePreprocessor(SchedulePreprocessor):
    """Tensor pass-through, or assignment dict to index vector via the program's schedule space."""

    def __init__(self, config: WacoModelConfig, program_name: str = "spmm"):
        self.config = config
        self._space = (SparseTIRSddmmScheduleSpace(cfg={}) if program_name == "sddmm"
                       else SparseTIRSpmmScheduleSpace(cfg={}))

    def transform(self, schedule_data: Any) -> torch.Tensor:
        if isinstance(schedule_data, torch.Tensor):
            return schedule_data
        vec = self._space.encode_to_vector(schedule_data)
        return torch.from_numpy(vec).float()


class SparseTIRSpmmScheduleEncoderNN(ScheduleEncoderNN):
    """[loop_1..4, bind_1, bind_2, unroll, split] indices -> (batch, embedding_dim), one table per field."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config)
        d = 16
        self.emb = nn.ModuleList([nn.Embedding(LOOP_VOCAB, d) for _ in range(7)])
        self.split_emb = nn.Embedding(SPLIT_VOCAB, d)
        self.schedule_embedding = nn.Sequential(
            nn.Linear(d * VEC_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, config.embedding_dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        cols = [self.emb[i](y[:, i].long()) for i in range(7)]
        cols.append(self.split_emb(y[:, 7].long()))
        return self.schedule_embedding(torch.cat(cols, dim=1))


class SparseTIRSddmmScheduleEncoderNN(ScheduleEncoderNN):
    """[unroll, bind, reorder, i_split, j_split, k_split, vec_size, group_size] indices, one table per field."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config)
        d = 16
        self.emb = nn.ModuleList([
            nn.Embedding(BOOL_VOCAB if is_bool else INT_VOCAB, d) for is_bool in _SDDMM_ISBOOL
        ])
        self.schedule_embedding = nn.Sequential(
            nn.Linear(d * SDDMM_VEC_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, config.embedding_dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        cols = [self.emb[i](y[:, i].long()) for i in range(SDDMM_VEC_DIM)]
        return self.schedule_embedding(torch.cat(cols, dim=1))


class SparseTIRCostModel(WacoCostModel):
    """WACO cost model with the SparseTIR (SpMM or SDDMM) schedule encoder + preprocessor swapped in."""

    def __init__(self, config: Optional[WacoModelConfig] = None, program_name: str = "spmm"):
        super().__init__(config, program_name="spmm")
        if program_name == "sddmm":
            self.schedule_encoder = SparseTIRSddmmScheduleEncoderNN(self.config)
        else:
            self.schedule_encoder = SparseTIRSpmmScheduleEncoderNN(self.config)
        self.schedule_preprocessor = SparseTIRSchedulePreprocessor(self.config, program_name)


def create_sparsetir_cost_model(cfg: Optional[Dict[str, Any]] = None, program_name: str = "spmm") -> SparseTIRCostModel:
    config = WacoModelConfig()
    if cfg:
        for k, v in cfg.items():
            if hasattr(config, k):
                setattr(config, k, v)
    return SparseTIRCostModel(config, program_name=program_name)
