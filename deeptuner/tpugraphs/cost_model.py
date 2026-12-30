from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import (
    CostModel, ModelConfig,
    SchedulePreprocessor, InputPreprocessor, ProgramPreprocessor,
    InputEncoderNN, ScheduleEncoderNN,
    Combiner, RuntimePredictor,
)


@dataclass
class TPUGraphsModelConfig(ModelConfig):

    input_encoder_hidden_dims: list = field(default_factory=lambda: [64])
    input_encoder_input_dim: int = 140  # raw node_feat dim (opcode embedded separately)

    schedule_encoder_hidden_dims: list = field(default_factory=lambda: [64])
    schedule_encoder_input_dim: int = 24

    combiner_hidden_dims: list = field(default_factory=lambda: [64])

    runtime_predictor_hidden_dims: list = field(default_factory=lambda: [64])

    num_layers: int = 3
    op_embed_dim: int = 64
    num_opcodes: int = 120

    device: str = "cuda"
    model_save_dir: str = None      # defaults to deeptuner/systems/<timestamp>/

    late_join: bool = True


class TPUGraphsSchedulePreprocessor(SchedulePreprocessor):
    """A schedule assignment as a fixed-width float32 tensor."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 24 

    def transform(self, schedule: Any) -> torch.Tensor:

        return torch.as_tensor(schedule, dtype=torch.float32)


class TPUGraphsInputPreprocessor(InputPreprocessor):
    """An input artifact as a fixed-width float32 tensor."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 140

    def transform(self, input_data: Any) -> torch.Tensor:
        return torch.as_tensor(input_data, dtype=torch.float32)


class TPUGraphsProgramPreprocessor(ProgramPreprocessor):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 24

    def transform(self, program: Any) -> torch.Tensor:
        raise NotImplementedError


class TPUGraphsInputEncoder(InputEncoderNN):
    def __init__(self, config: TPUGraphsModelConfig):
        super().__init__(config)
        self.hidden_dim = config.input_encoder_hidden_dims[0]
        self.schedule_dim = config.schedule_encoder_input_dim
        self.late_join = getattr(config, 'late_join', False)
        self.op_embedding = nn.Embedding(config.num_opcodes, config.op_embed_dim)

        initial_dim = config.input_encoder_input_dim + config.op_embed_dim
        if not self.late_join:
            initial_dim += self.schedule_dim
        self.gnn_linears = nn.ModuleList()
        for layer_idx in range(config.num_layers):
            layer_in_dim = 2 * initial_dim if layer_idx == 0 else 2 * self.hidden_dim
            self.gnn_linears.append(nn.Linear(layer_in_dim, self.hidden_dim))

        self.output_dim = self.hidden_dim

    def _aggregate(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_schedules, num_nodes, feat_dim = x.shape
        row, col = edge_index.long()
        if row.numel() == 0:
            return torch.zeros_like(x)

        num_edges = row.numel()
        offsets = (
            torch.arange(num_schedules, device=x.device)
            .repeat_interleave(num_edges) * num_nodes
        )
        row_rep = row.repeat(num_schedules) + offsets
        col_rep = col.repeat(num_schedules) + offsets

        x_flat = x.reshape(num_schedules * num_nodes, feat_dim)
        agg = torch.zeros_like(x_flat)
        agg.index_add_(0, row_rep, x_flat[col_rep])
        agg.index_add_(0, col_rep, x_flat[row_rep])
        return agg.reshape(num_schedules, num_nodes, feat_dim)

    def _pool(self, x: torch.Tensor, batch: Optional[torch.Tensor]) -> torch.Tensor:
        if batch is None:
            return x.sum(dim=1)

        num_schedules, num_nodes, hidden_dim = x.shape
        batch = batch.long()
        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        x_flat = x.reshape(num_schedules * num_nodes, hidden_dim)
        batch_rep = batch.repeat(num_schedules)
        schedule_offsets = (
            torch.arange(num_schedules, device=x.device)
            .repeat_interleave(num_nodes) * num_graphs
        )
        pooled = torch.zeros(
            num_schedules * num_graphs,
            hidden_dim,
            device=x.device,
            dtype=x.dtype,
        )
        pooled.index_add_(0, batch_rep + schedule_offsets, x_flat)
        return pooled

    def forward(
        self,
        node_feat: Any,
        node_opcode: Any,
        edge_index: Any,
        schedule_feat: Any = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.late_join and schedule_feat is None:
            raise ValueError("TPUGraphsInputEncoder requires schedule_feat in early-join mode")

        device = self.op_embedding.weight.device
        node_feat = torch.as_tensor(node_feat, dtype=torch.float32, device=device)
        node_opcode = torch.as_tensor(node_opcode, dtype=torch.long, device=device)
        edge_index = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        if batch is not None:
            batch = torch.as_tensor(batch, dtype=torch.long, device=device)

        opcode_emb = self.op_embedding(node_opcode)
        num_nodes = node_feat.size(0)

        if self.late_join:
            # One graph embedding: the GNN sees no schedule.
            x = torch.cat([opcode_emb, node_feat], dim=-1).unsqueeze(0)  # [1, num_nodes, feat_dim]
        else:
            schedule_feat = torch.as_tensor(schedule_feat, dtype=torch.float32, device=device)
            if schedule_feat.dim() == 1:
                schedule_feat = schedule_feat.unsqueeze(0)
            num_schedules = schedule_feat.size(0)
            node_rep = node_feat.unsqueeze(0).expand(num_schedules, num_nodes, -1)
            opcode_rep = opcode_emb.unsqueeze(0).expand(num_schedules, num_nodes, -1)
            if schedule_feat.dim() == 2:
                schedule_rep = schedule_feat.unsqueeze(1).expand(num_schedules, num_nodes, -1)
            else:
                schedule_rep = schedule_feat
            x = torch.cat([opcode_rep, schedule_rep, node_rep], dim=-1)

        for linear in self.gnn_linears:
            y = self._aggregate(x, edge_index)
            y = torch.cat([y, x], dim=-1)
            y = linear(y)
            y = F.leaky_relu(y)
            y = F.normalize(y, p=2, dim=-1)
            x = y

        pooled = self._pool(x, batch)
        if self.late_join:
            return pooled.squeeze(0)  # [hidden_dim]
        return pooled  # [num_schedules, hidden_dim]


class TPUGraphsScheduleEncoder(ScheduleEncoderNN):
    def __init__(self, config: TPUGraphsModelConfig):
        super().__init__(config)
        if getattr(config, 'late_join', False):
            hidden = config.schedule_encoder_hidden_dims[0]
            self.network = nn.Sequential(
                nn.Linear(config.schedule_encoder_input_dim, hidden),
                nn.LeakyReLU(),
            )
            self.output_dim = hidden
        else:
            self.output_dim = config.schedule_encoder_input_dim
            self.network = nn.Identity()

    def forward(self, schedule_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(torch.as_tensor(schedule_tensor, dtype=torch.float32))


class TPUGraphsCombiner(Combiner):
    """Adds the schedule embedding to the input embedding; the network the parent builds is unused."""

    def __init__(
        self,
        config: TPUGraphsModelConfig,
        input_dim: int,
        schedule_dim: int,
        program_dim: int = 0,
    ):
        super().__init__(config, input_dim, schedule_dim, program_dim)
        self.output_dim = input_dim

    def forward(
        self,
        input_emb: torch.Tensor,
        sched_emb: Optional[torch.Tensor],
        program_emb: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del program_emb, batch
        if sched_emb is None:
            return input_emb
        return input_emb.unsqueeze(0) + sched_emb


class TPUGraphsRuntimePredictor(RuntimePredictor):
    def __init__(self, config: TPUGraphsModelConfig, input_dim: int):
        super().__init__(config, input_dim)
        hidden = config.input_encoder_hidden_dims[0]
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, hidden),
            nn.LeakyReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, fused_emb: torch.Tensor) -> torch.Tensor:
        return self.network(fused_emb).squeeze(-1)


class TPUGraphsCostModel(CostModel):
    def __init__(self, config: TPUGraphsModelConfig, system_cfg: Dict[str, Any]):
        self.system_cfg = system_cfg  # must be set before super().__init__()
        self.uses_early_join = not getattr(config, 'late_join', False)
        super().__init__(config)

        self.input_preprocessor    = TPUGraphsInputPreprocessor(system_cfg)
        self.schedule_preprocessor = TPUGraphsSchedulePreprocessor(system_cfg)
        self.input_encoder         = TPUGraphsInputEncoder(config)
        self.schedule_encoder      = TPUGraphsScheduleEncoder(config)
        self.combiner              = TPUGraphsCombiner(
            config,
            self.input_encoder.output_dim,
            self.schedule_encoder.output_dim,
        )
        self.runtime_predictor     = TPUGraphsRuntimePredictor(config, self.combiner.output_dim)

    def _create_input_preprocessor(self) -> TPUGraphsInputPreprocessor:
        return TPUGraphsInputPreprocessor(self.system_cfg)

    def _create_schedule_preprocessor(self) -> TPUGraphsSchedulePreprocessor:
        return TPUGraphsSchedulePreprocessor(self.system_cfg)

    def _get_input_dim(self) -> int:
        return self.input_preprocessor.output_dim

    def _get_schedule_dim(self) -> int:
        return self.schedule_preprocessor.output_dim

    def _create_program_preprocessor(self) -> Optional[TPUGraphsProgramPreprocessor]:
        # None: the program is fixed.
        return None

    def _get_program_dim(self) -> int:
        # 0 disables program encoding.
        return 0

    def embed_input(self, node_feat: Any, node_opcode: Any, edge_index: Any) -> Dict[str, torch.Tensor]:
        """The graph's tensors, cached for schedule scoring."""
        return {
            "node_feat": self.input_preprocessor.transform(node_feat),
            "node_opcode": torch.as_tensor(node_opcode, dtype=torch.long),
            "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
        }

    def get_graph_embedding(self, node_feat: Any, node_opcode: Any, edge_index: Any) -> torch.Tensor:
        """Late-join only: the GNN on the graph alone, a (hidden_dim,) embedding for HNSW queries."""
        preprocessed = self.input_preprocessor.transform(node_feat)
        return self.input_encoder(preprocessed, node_opcode, edge_index)

    def score_schedules(self, input_emb: Dict[str, torch.Tensor], schedules: Any) -> torch.Tensor:
        """Scores of a batch of schedules against a cached input embedding, shape (batch, 1)."""
        schedule_repr = self.schedule_preprocessor.transform(schedules)
        conditioned_emb = self.input_encoder(
            input_emb["node_feat"],
            input_emb["node_opcode"],
            input_emb["edge_index"],
            schedule_feat=schedule_repr,
        )
        combined_emb = self.combiner(conditioned_emb, None)
        return self.runtime_predictor(combined_emb)

    def forward(
        self,
        node_feat: Any,
        node_opcode: Any,
        schedule: Any,
        edge_index: Any,
        program: Any = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del program
        preprocessed = self.input_preprocessor.transform(node_feat)
        schedule_repr = self.schedule_preprocessor.transform(schedule)

        if self.uses_early_join:
            conditioned_emb = self.input_encoder(
                preprocessed, node_opcode, edge_index,
                schedule_feat=schedule_repr, batch=batch,
            )
            combined_emb = self.combiner(conditioned_emb, None)
        else:
            graph_emb = self.input_encoder(preprocessed, node_opcode, edge_index)
            sched_emb = self.schedule_encoder(schedule_repr)
            combined_emb = self.combiner(graph_emb, sched_emb)

        return self.runtime_predictor(combined_emb)


def scatter_reduce_batched(
    x: torch.Tensor, batch: Optional[torch.Tensor], reduction: str = 'sum'
) -> torch.Tensor:
    """Sum or mean pooling of [num_schedules, num_nodes, hidden_dim] by graph id; batch=None pools all nodes."""
    if batch is None:
        if reduction == 'mean':
            return x.mean(dim=1)
        return x.sum(dim=1)

    num_schedules, num_nodes, hidden_dim = x.shape
    batch = batch.long()
    num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
    x_flat = x.reshape(num_schedules * num_nodes, hidden_dim)
    batch_rep = batch.repeat(num_schedules)
    schedule_offsets = (
        torch.arange(num_schedules, device=x.device)
        .repeat_interleave(num_nodes) * num_graphs
    )
    pooled = torch.zeros(
        num_schedules * num_graphs,
        hidden_dim,
        device=x.device,
        dtype=x.dtype,
    )
    pooled.index_add_(0, batch_rep + schedule_offsets, x_flat)
    if reduction == 'mean':
        counts = torch.zeros(num_schedules * num_graphs, device=x.device)
        counts.index_add_(
            0, batch_rep + schedule_offsets,
            torch.ones(num_schedules * num_nodes, device=x.device),
        )
        pooled = pooled / counts.clamp(min=1).unsqueeze(-1)
    return pooled
