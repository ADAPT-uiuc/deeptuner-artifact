from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from ..models import (
    CostModel, ModelConfig,
    SchedulePreprocessor, InputPreprocessor, ProgramPreprocessor,
    InputEncoderNN, ScheduleEncoderNN, ProgramEncoderNN,
    Combiner, RuntimePredictor,
)


@dataclass
class XyzSystemModelConfig(ModelConfig):
    pass


class XyzSystemSchedulePreprocessor(SchedulePreprocessor):
    """Convert a schedule assignment dict to a fixed-dim float32 tensor."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 4  # the schedule encoding's length

    def transform(self, schedule: Any) -> torch.Tensor:
        raise NotImplementedError


class XyzSystemInputPreprocessor(InputPreprocessor):
    """Convert an input artifact to a fixed-dim float32 tensor."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 8  # the input feature vector's length

    def transform(self, input_data: Any) -> torch.Tensor:
        raise NotImplementedError


class XyzSystemProgramPreprocessor(ProgramPreprocessor):
    """Convert a program to a fixed-dim float32 tensor; only for a system whose program varies."""

    def __init__(self, cfg: Dict[str, Any]):
        super().__init__(cfg)
        self.output_dim: int = 4  # the program feature vector's length

    def transform(self, program: Any) -> torch.Tensor:
        raise NotImplementedError


class XyzSystemInputEncoder(InputEncoderNN):
    """Encode input features to a dense embedding; the base class builds a default MLP in self.network."""

    def __init__(self, config: XyzSystemModelConfig):
        super().__init__(config)

    def forward(self, input_data: Any) -> torch.Tensor:
        return self.network(input_data)


class XyzSystemScheduleEncoder(ScheduleEncoderNN):
    """Encode a schedule tensor to a dense embedding; the base class builds a default MLP in self.network."""

    def __init__(self, config: XyzSystemModelConfig):
        super().__init__(config)

    def forward(self, schedule_tensor: torch.Tensor) -> torch.Tensor:
        return self.network(schedule_tensor)


class XyzSystemCombiner(Combiner):
    """Fuse the input, schedule and optional program embeddings; the base builds a default MLP in self.network."""

    def __init__(self, config: XyzSystemModelConfig, input_dim: int, schedule_dim: int, program_dim: int = 0):
        super().__init__(config, input_dim, schedule_dim, program_dim)

    def forward(
        self,
        input_emb: torch.Tensor,
        sched_emb: torch.Tensor,
        program_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        parts = [input_emb, sched_emb]
        if program_emb is not None:
            parts.append(program_emb)
        return self.network(torch.cat(parts, dim=1))


class XyzSystemRuntimePredictor(RuntimePredictor):
    """Map the combined embedding to a scalar runtime prediction; the base builds a default MLP in self.network."""

    def __init__(self, config: XyzSystemModelConfig, input_dim: int):
        super().__init__(config, input_dim)
        # A custom output head replaces self.network.

    def forward(self, fused_emb: torch.Tensor) -> torch.Tensor:
        return self.network(fused_emb)


class XyzSystemCostModel(CostModel):
    """Template cost model: input, schedule and optional program encoders, then Combiner and Predictor."""

    def __init__(self, config: XyzSystemModelConfig, system_cfg: Dict[str, Any]):
        self.system_cfg = system_cfg  # must be set before super().__init__()
        super().__init__(config)

        self.input_preprocessor    = XyzSystemInputPreprocessor(system_cfg)
        self.schedule_preprocessor = XyzSystemSchedulePreprocessor(system_cfg)
        self.input_encoder         = XyzSystemInputEncoder(config)
        self.schedule_encoder      = XyzSystemScheduleEncoder(config)
        self.combiner              = XyzSystemCombiner(
            config,
            self.input_encoder.output_dim,
            self.schedule_encoder.output_dim,
        )
        self.runtime_predictor     = XyzSystemRuntimePredictor(config, self.combiner.output_dim)

    def _create_input_preprocessor(self) -> XyzSystemInputPreprocessor:
        return XyzSystemInputPreprocessor(self.system_cfg)

    def _create_schedule_preprocessor(self) -> XyzSystemSchedulePreprocessor:
        return XyzSystemSchedulePreprocessor(self.system_cfg)

    def _get_input_dim(self) -> int:
        return self.input_preprocessor.output_dim

    def _get_schedule_dim(self) -> int:
        return self.schedule_preprocessor.output_dim

    def _create_program_preprocessor(self) -> Optional[XyzSystemProgramPreprocessor]:
        return None

    def _get_program_dim(self) -> int:
        return 0

    def embed_input(self, input_data: Any) -> torch.Tensor:
        """Encode one input to (1, embedding_dim); get_input_embedding() in the training pipeline uses it."""
        return self.input_encoder(self.input_preprocessor.transform(input_data))

    def score_schedules(self, input_emb: torch.Tensor, schedules: Any) -> torch.Tensor:
        """Score a batch of schedules against a cached input embedding, as (batch, 1)."""
        sched_emb    = self.schedule_encoder(self.schedule_preprocessor.transform(schedules))
        combined_emb = self.combiner(input_emb, sched_emb)
        return self.runtime_predictor(combined_emb)
