"""WACO cost model: sparse-matrix input encoder (ResNet14) + schedule encoder + combiner."""

import os
import torch
import torch.nn as nn
import numpy as np
import MinkowskiEngine as ME
from typing import Any, Dict, Optional
from dataclasses import dataclass

from ..models import (
    CostModel, ModelConfig,
    InputPreprocessor, ProgramPreprocessor, SchedulePreprocessor,
    InputEncoderNN, ProgramEncoderNN, ScheduleEncoderNN,
    Combiner, RuntimePredictor,
)

SPLIT_ENTRIES = 26
TABLE_ROWS = {"current": (SPLIT_ENTRIES, 9), "legacy": (17, 6)}


def table_rows(tables: str):
    """(split rows, SDDMM chunk rows) of a table shape; an unknown shape is an error."""
    if tables not in TABLE_ROWS:
        raise ValueError(f"WACO model tables = {tables!r}; expected one of {sorted(TABLE_ROWS)}")
    return TABLE_ROWS[tables]


class CheckpointRefused(ValueError):
    """A checkpoint written for another shape of the WACO model: it is not loaded, in part or whole."""


def check_state_dict(model: nn.Module, state: Dict[str, Any], source: str = "checkpoint") -> None:
    """Refuse a state dict whose tensors do not match `model`'s, naming the embedding tables that differ."""
    mine = model.state_dict()
    wrong = []
    for k, v in state.items():
        if k in mine and hasattr(v, "shape") and tuple(v.shape) != tuple(mine[k].shape):
            wrong.append(f"{k}: {tuple(v.shape)} in the {source}, {tuple(mine[k].shape)} in the model")
    missing = sorted(set(mine) - set(state))
    extra = sorted(set(state) - set(mine))
    if wrong or missing or extra:
        old = [w for w in wrong if any(f".{t}.weight" in w for t in ("isplit", "ksplit", "jsplit", "parchunk"))]
        why = ("its split or chunk tables differ from the model's (the older split table has 17 rows, "
               "2^0..2^16, and SDDMM's older chunk table 6): a checkpoint written with the older tables loads "
               "into a model built with waco.training.model.tables: legacy, one written with the current tables "
               "(26 split rows, 9 chunk rows) into one built with tables: current; nothing is loaded in part"
               if old else "its tensors do not match the model's")
        raise CheckpointRefused(f"{source} refused: {why}. "
                                + "; ".join(wrong[:6] + [f"missing {missing[:4]}"] * bool(missing)
                                            + [f"unexpected {extra[:4]}"] * bool(extra)))


@dataclass
class WacoModelConfig(ModelConfig):
    """Model configuration after WACO's ResNet14."""
    in_channels: int = 1
    out_channels: int = 1
    D: int = 2           # 2D sparse tensor
    inplanes: int = 32   # INIT_DIM: channels used in every conv layer
    layer_nums: int = 14  # number of conv layers (ResNet14)
    embedding_dim: int = 128
    hidden_dim: int = 64  # predictor hidden size (final layer 1: 128 -> 64)
    tables: str = "current"


class WacoInputPreprocessor(InputPreprocessor):
    """Pass-through: SparseMatrixDataset already builds the ME.SparseTensor."""

    def __init__(self, config: WacoModelConfig):
        self.config = config

    def transform(self, input_data: Any) -> Any:
        return input_data


class WacoSchedulePreprocessor(SchedulePreprocessor):
    """Accepts a Tensor (pass-through) or an assignment dict (encoded to 46-dim float32)."""

    def __init__(self, config: WacoModelConfig, program_name: str = 'spmm'):
        self.config = config
        self.program_name = program_name

    def transform(self, schedule_data: Any) -> torch.Tensor:
        if isinstance(schedule_data, torch.Tensor):
            return schedule_data
        if self.program_name == 'sddmm':
            from .schedule_space import WacoSddmmScheduleSpace
            vec = WacoSddmmScheduleSpace(cfg={}).encode_to_vector(schedule_data)
        else:
            from .schedule_space import WacoSpmmScheduleSpace
            vec = WacoSpmmScheduleSpace.encode_assignment(schedule_data)
        return torch.from_numpy(vec).float()


class WacoInputEncoderNN(InputEncoderNN):
    """WACO's ResNet14.embed_sparse_matrix: 14 MinkowskiConv layers and a shape branch, projected to 128 values."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config)

        D = config.D
        C = config.inplanes   # 32
        N = config.layer_nums  # 14

        self.layers = nn.ModuleList([
            nn.Sequential(
                ME.MinkowskiConvolution(config.in_channels, C, kernel_size=5, stride=1, dimension=D),
                ME.MinkowskiReLU(inplace=True),
            )
        ])
        for _ in range(1, N):
            self.layers.append(nn.Sequential(
                ME.MinkowskiConvolution(C, C, kernel_size=3, stride=2, dimension=D),
                ME.MinkowskiReLU(inplace=True),
            ))

        self.glob_pool = nn.Sequential(
            ME.MinkowskiGlobalAvgPooling(),
            ME.MinkowskiToFeature(),
        )

        # The first 3 shape values: rows, cols, nnz.
        self.feature = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )

        self.matrix_embedding = nn.Sequential(
            nn.Linear(C * N + 32, 256),   # 448 + 32 = 480
            nn.ReLU(),
            nn.Linear(256, config.embedding_dim),
        )

        # Kaiming init, as WACO's weight_initialization.
        for m in self.modules():
            if isinstance(m, ME.MinkowskiConvolution):
                ME.utils.kaiming_normal_(m.kernel, mode='fan_out', nonlinearity='relu')

    def forward(self, sparse_tensor: ME.SparseTensor, shape: torch.Tensor) -> torch.Tensor:
        """A (batch, 128) matrix embedding from the sparse tensor and its (batch, >=3) shape tensor."""
        y = sparse_tensor
        y_list = []
        for layer in self.layers:
            y = layer(y)
            y_list.append(self.glob_pool(y))   # each (batch, 32)

        y_cat = torch.cat(y_list, dim=1)        # (batch, 14*32 = 448)
        feat  = self.feature(shape[:, :3])      # (batch, 32)
        return self.matrix_embedding(torch.cat([y_cat, feat], dim=1))


def _check_rows(encoder: nn.Module, y: torch.Tensor, columns) -> None:
    """Refuse an index past an embedding table; on a GPU the lookup ends the process without naming the schedule."""
    for col, name in columns:
        rows = getattr(encoder, name).num_embeddings
        top = int(y[:, col].max().item()) if y.shape[0] else -1
        if top >= rows:
            raise ValueError(f"a schedule's {name} index {top} is past the model's {rows}-row table "
                             f"(tables: {encoder.config.tables}); the legacy tables hold splits up to 2^16 "
                             "and SDDMM chunks up to 32")


class WacoSpmmScheduleEncoderNN(ScheduleEncoderNN):
    """Encodes the 46 values of WacoSpmmScheduleSpace.encode_to_vector to 128 values."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config)

        split_rows, _ = table_rows(config.tables)
        self._legacy = config.tables != "current"
        self.isplit    = nn.Embedding(split_rows, 32)
        self.ksplit    = nn.Embedding(split_rows, 32)
        self.jsplit    = nn.Embedding(9,  32)   # 0-8: jsplit 1,2,4,8,16,32,64,128,256
        self.formati1  = nn.Embedding(2,  32)
        self.formati0  = nn.Embedding(2,  32)
        self.formatk1  = nn.Embedding(2,  32)
        self.formatk0  = nn.Embedding(2,  32)
        self.parchunk  = nn.Embedding(9,  32)
        self.order     = nn.Linear(36, 32)

        self.schedule_embedding = nn.Sequential(
            nn.Linear(32 * 9, 128),
            nn.ReLU(),
            nn.Linear(128, config.embedding_dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """(batch, 46) to (batch, 128)."""
        if self._legacy:
            _check_rows(self, y, ((0, "isplit"), (1, "ksplit")))
        cat = torch.cat([
            self.isplit(y[:, 0].long()),
            self.ksplit(y[:, 1].long()),
            self.jsplit(y[:, 2].long()),
            self.order(y[:, 3:39]),
            self.formati1(y[:, 39].long()),
            self.formati0(y[:, 40].long()),
            self.formatk1(y[:, 41].long()),
            self.formatk0(y[:, 42].long()),
            self.parchunk(y[:, 45].long()),
        ], dim=1)
        return self.schedule_embedding(cat)


class WacoSddmmScheduleEncoderNN(ScheduleEncoderNN):
    """Encodes the 46 values of WacoSddmmScheduleSpace.encode_to_vector to 128 values."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config)

        split_rows, chunk_rows = table_rows(config.tables)
        self._legacy = config.tables != "current"
        self.isplit    = nn.Embedding(split_rows, 32)
        self.jsplit    = nn.Embedding(split_rows, 32)  # j, not k
        self.ksplit    = nn.Embedding(8,  32)  # 8 choices (1-128)
        self.formati1  = nn.Embedding(2,  32)
        self.formati0  = nn.Embedding(2,  32)
        self.formatj1  = nn.Embedding(2,  32)  # j, not k
        self.formatj0  = nn.Embedding(2,  32)  # j, not k
        self.paridx    = nn.Embedding(6,  32)  # used in SDDMM
        self.parchunk  = nn.Embedding(chunk_rows, 32)
        self.order     = nn.Linear(36, 32)

        self.schedule_embedding = nn.Sequential(
            nn.Linear(32 * 10, 128),           # 10 inputs, not 9
            nn.ReLU(),
            nn.Linear(128, config.embedding_dim),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """(batch, 46) to (batch, 128)."""
        if self._legacy:
            _check_rows(self, y, ((0, "isplit"), (1, "jsplit"), (45, "parchunk")))
        cat = torch.cat([
            self.isplit(y[:, 0].long()),
            self.jsplit(y[:, 1].long()),
            self.ksplit(y[:, 2].long()),
            self.order(y[:, 3:39]),
            self.formati1(y[:, 39].long()),
            self.formati0(y[:, 40].long()),
            self.formatj1(y[:, 41].long()),
            self.formatj0(y[:, 42].long()),
            self.paridx(y[:, 43].long()),
            self.parchunk(y[:, 45].long()),
        ], dim=1)
        return self.schedule_embedding(cat)


# Alias for existing imports.
WacoScheduleEncoderNN = WacoSpmmScheduleEncoderNN

class WacoCombiner(Combiner):
    """ResNet14's final layer 0: Linear(2 * embedding_dim -> embedding_dim) and ReLU."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config, config.embedding_dim, config.embedding_dim)

        self.combiner_net = nn.Sequential(
            nn.Linear(config.embedding_dim * 2, config.embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, input_emb: torch.Tensor, schedule_emb: torch.Tensor) -> torch.Tensor:
        combined = torch.cat([input_emb, schedule_emb], dim=1)
        return self.combiner_net(combined)


class WacoRuntimePredictor(RuntimePredictor):
    """ResNet14's final layers 1-2 (128 -> 64 -> 1); with WacoCombiner, the MLP whose weights hnswlib_mod reads."""

    def __init__(self, config: WacoModelConfig):
        self.config = config
        super().__init__(config, config.embedding_dim)

        self.predictor_net = nn.Sequential(
            nn.Linear(config.embedding_dim, config.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.hidden_dim, config.out_channels),
        )

    def forward(self, combined_emb: torch.Tensor) -> torch.Tensor:
        return self.predictor_net(combined_emb)


class WacoCostModel(CostModel):
    def __init__(self, config: Optional[WacoModelConfig] = None, program_name: str = 'spmm'):
        self.config = config or WacoModelConfig()
        self.program_name = program_name
        super().__init__(self.config)

        self.input_preprocessor    = WacoInputPreprocessor(self.config)
        self.schedule_preprocessor = WacoSchedulePreprocessor(self.config, program_name)
        self.input_encoder         = WacoInputEncoderNN(self.config)
        if program_name == 'sddmm':
            self.schedule_encoder  = WacoSddmmScheduleEncoderNN(self.config)
        else:
            self.schedule_encoder  = WacoSpmmScheduleEncoderNN(self.config)
        self.combiner              = WacoCombiner(self.config)
        self.runtime_predictor     = WacoRuntimePredictor(self.config)

    def predict(
        self,
        sparse_tensor: ME.SparseTensor,
        shape: torch.Tensor,
        sched_feat: Any,
    ) -> float:
        """Predict runtime for a single (matrix, schedule) pair; sched_feat is a 46-dim tensor or assignment dict."""
        schedule_tensor = self.schedule_preprocessor.transform(sched_feat)
        if schedule_tensor.dim() == 1:
            schedule_tensor = schedule_tensor.unsqueeze(0)  # (1, 46)
        input_emb    = self.input_encoder(sparse_tensor, shape)          # (1, 128)
        schedule_emb = self.schedule_encoder(schedule_tensor)            # (1, 128)
        combined_emb = self.combiner(input_emb, schedule_emb)           # (1, 128)
        return self.runtime_predictor(combined_emb).item()

    def _create_input_preprocessor(self) -> InputPreprocessor:
        return WacoInputPreprocessor(self.config)

    def _create_schedule_preprocessor(self) -> SchedulePreprocessor:
        return WacoSchedulePreprocessor(self.config)

    def _get_input_dim(self) -> int:
        return self.config.embedding_dim

    def _get_schedule_dim(self) -> int:
        return self.config.embedding_dim

    def embed_sparse_matrix(self, sparse_tensor: Any, shape: torch.Tensor) -> torch.Tensor:
        """A (batch, 128) matrix embedding from the sparse tensor and its (batch, >=3) shape tensor."""
        return self.input_encoder(sparse_tensor, shape)

    def forward_after_query(self, query_feature: torch.Tensor, schedules: torch.Tensor) -> torch.Tensor:
        """(batch, 1) runtimes of (batch, 46) schedules against a (batch, 128) matrix embedding."""
        schedule_emb = self.schedule_encoder(self.schedule_preprocessor.transform(schedules))
        combined_emb = self.combiner(query_feature, schedule_emb)
        return self.runtime_predictor(combined_emb)


def create_waco_cost_model(cfg: Optional[Dict[str, Any]] = None, program_name: str = 'spmm') -> WacoCostModel:
    """Create a WacoCostModel, optionally overriding ModelConfig fields from cfg."""
    config = WacoModelConfig()
    if cfg:
        for key, value in cfg.items():
            if hasattr(config, key):
                setattr(config, key, value)
    return WacoCostModel(config, program_name=program_name)
