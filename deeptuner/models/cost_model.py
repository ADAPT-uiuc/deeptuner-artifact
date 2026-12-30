"""Abstract cost model framework: preprocessors, encoders, combiner, runtime predictor."""

import abc
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Optional, Union
from dataclasses import dataclass


@dataclass
class ModelConfig:
    input_encoder_hidden_dims: list = None
    input_encoder_dropout: float = 0.1
    input_encoder_input_dim: int = None

    program_encoder_hidden_dims: list = None
    program_encoder_dropout: float = 0.1
    program_encoder_input_dim: int = None

    schedule_encoder_hidden_dims: list = None
    schedule_encoder_dropout: float = 0.1
    schedule_encoder_input_dim: int = None

    combiner_hidden_dims: list = None
    combiner_dropout: float = 0.1

    runtime_predictor_hidden_dims: list = None
    runtime_predictor_dropout: float = 0.1

    embedding_dim: int = 128
    activation: str = 'relu'

    def __post_init__(self):
        if self.input_encoder_hidden_dims is None:
            self.input_encoder_hidden_dims = [256, 128]
        if self.schedule_encoder_hidden_dims is None:
            self.schedule_encoder_hidden_dims = [256, 128]
        if self.combiner_hidden_dims is None:
            self.combiner_hidden_dims = [256, 128]
        if self.runtime_predictor_hidden_dims is None:
            self.runtime_predictor_hidden_dims = [128, 64]


class Preprocessor(abc.ABC):
    """Shared base for all preprocessors. Subclass InputPreprocessor, SchedulePreprocessor, or ProgramPreprocessor."""

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg

    @abc.abstractmethod
    def transform(self, data: Any) -> torch.Tensor:
        """Transform a single data item into a fixed-dim float32 tensor."""
        raise NotImplementedError

    def preprocess_batch(self, items: list) -> torch.Tensor:
        return torch.stack([self.transform(item) for item in items])


class SchedulePreprocessor(Preprocessor):
    """Preprocessor for schedule representations. Required by all systems."""

    @abc.abstractmethod
    def transform(self, schedule: Any) -> torch.Tensor:
        """Transform a schedule into a fixed-dim float32 tensor."""
        raise NotImplementedError


class InputPreprocessor(Preprocessor):
    """Preprocessor for input artifact representations (e.g. sparse matrix stats)."""

    @abc.abstractmethod
    def transform(self, input_data: Any) -> torch.Tensor:
        """Transform an input artifact into a fixed-dim float32 tensor."""
        raise NotImplementedError


class ProgramPreprocessor(Preprocessor):
    """Preprocessor for program representations. Only needed when the program varies (e.g. Halide DAGs)."""

    @abc.abstractmethod
    def transform(self, program: Any) -> torch.Tensor:
        """Transform a program representation into a fixed-dim float32 tensor."""
        raise NotImplementedError


class ProgramEncoderNN(nn.Module):
    """Unused when CostModel.program_encoder = None."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        layers = []
        input_dim = cfg.program_encoder_input_dim if cfg.program_encoder_input_dim is not None else cfg.embedding_dim
        for hidden_dim in (cfg.program_encoder_hidden_dims or []):
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU() if cfg.activation == 'relu' else nn.Tanh(),
                nn.Dropout(cfg.program_encoder_dropout),
            ])
            input_dim = hidden_dim
        self.network = nn.Sequential(*layers)
        self.output_dim = input_dim

    def forward(self, program_repr: torch.Tensor) -> torch.Tensor:
        return self.network(program_repr)


class InputEncoderNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        layers = []
        input_dim = cfg.input_encoder_input_dim if cfg.input_encoder_input_dim is not None else cfg.embedding_dim

        for hidden_dim in cfg.input_encoder_hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU() if cfg.activation == 'relu' else nn.Tanh(),
                nn.Dropout(cfg.input_encoder_dropout)
            ])
            input_dim = hidden_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = input_dim

    def forward(self, input_repr: torch.Tensor) -> torch.Tensor:
        return self.network(input_repr)


class ScheduleEncoderNN(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        layers = []
        input_dim = cfg.schedule_encoder_input_dim if cfg.schedule_encoder_input_dim is not None else cfg.embedding_dim

        for hidden_dim in cfg.schedule_encoder_hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU() if cfg.activation == 'relu' else nn.Tanh(),
                nn.Dropout(cfg.schedule_encoder_dropout)
            ])
            input_dim = hidden_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = input_dim

    def forward(self, schedule_repr: torch.Tensor) -> torch.Tensor:
        return self.network(schedule_repr)


class Combiner(nn.Module):
    """Combines input, schedule, and optional program embeddings. program_dim=0 disables the program path."""

    def __init__(self, cfg: ModelConfig, input_dim: int, schedule_dim: int, program_dim: int = 0):
        super().__init__()
        self.cfg = cfg
        self.program_dim = program_dim

        layers = []
        combined_dim = input_dim + schedule_dim + program_dim

        for hidden_dim in cfg.combiner_hidden_dims:
            layers.extend([
                nn.Linear(combined_dim, hidden_dim),
                nn.ReLU() if cfg.activation == 'relu' else nn.Tanh(),
                nn.Dropout(cfg.combiner_dropout),
            ])
            combined_dim = hidden_dim

        self.network = nn.Sequential(*layers)
        self.output_dim = combined_dim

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


class RuntimePredictor(nn.Module):
    def __init__(self, cfg: ModelConfig, input_dim: int):
        super().__init__()
        self.cfg = cfg

        layers = []
        for hidden_dim in cfg.runtime_predictor_hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU() if cfg.activation == 'relu' else nn.Tanh(),
                nn.Dropout(cfg.runtime_predictor_dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, fused_emb: torch.Tensor) -> torch.Tensor:
        return self.network(fused_emb)


class CostModel(nn.Module, abc.ABC):
    """Abstract cost model. Program encoding is opt-in via _create_program_preprocessor() and _get_program_dim()."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg

        self.input_preprocessor    = self._create_input_preprocessor()
        self.schedule_preprocessor = self._create_schedule_preprocessor()
        self.program_preprocessor  = self._create_program_preprocessor()  # None by default

        self.input_encoder    = InputEncoderNN(cfg)
        self.schedule_encoder = ScheduleEncoderNN(cfg)

        program_dim = self._get_program_dim()
        if program_dim > 0:
            self.program_encoder: Optional[ProgramEncoderNN] = ProgramEncoderNN(cfg)
        else:
            self.program_encoder = None

        self.combiner = Combiner(
            cfg,
            self.input_encoder.output_dim,
            self.schedule_encoder.output_dim,
            program_dim=program_dim,
        )
        self.runtime_predictor = RuntimePredictor(cfg, self.combiner.output_dim)

    @abc.abstractmethod
    def _create_input_preprocessor(self) -> InputPreprocessor:
        """Create the input preprocessor for this system."""
        raise NotImplementedError

    @abc.abstractmethod
    def _create_schedule_preprocessor(self) -> SchedulePreprocessor:
        """Create the schedule preprocessor for this system."""
        raise NotImplementedError

    @abc.abstractmethod
    def _get_input_dim(self) -> int:
        """Get the input embedding dimension."""
        raise NotImplementedError

    @abc.abstractmethod
    def _get_schedule_dim(self) -> int:
        """Get the schedule embedding dimension."""
        raise NotImplementedError

    def _create_program_preprocessor(self) -> Optional[ProgramPreprocessor]:
        """Return a ProgramPreprocessor, or None to disable program encoding (default)."""
        return None

    def _get_program_dim(self) -> int:
        """Return the program embedding dimension, or 0 to disable (default)."""
        return 0

    def forward(
        self,
        input_data: Any,
        schedule: Any,
        program: Any = None,
    ) -> torch.Tensor:
        """Predict runtime (B, 1) from input, schedule, and optional program."""
        input_repr    = self.input_preprocessor.transform(input_data)
        schedule_repr = self.schedule_preprocessor.transform(schedule)

        input_emb    = self.input_encoder(input_repr)
        schedule_emb = self.schedule_encoder(schedule_repr)

        if self.program_encoder is not None and program is not None:
            program_repr = self.program_preprocessor.transform(program)
            program_emb  = self.program_encoder(program_repr)
            combined_emb = self.combiner(input_emb, schedule_emb, program_emb)
        else:
            combined_emb = self.combiner(input_emb, schedule_emb)

        return self.runtime_predictor(combined_emb)

    def forward_batch(
        self,
        input_batch: list,
        schedule_batch: list,
        program_batch: Optional[list] = None,
    ) -> torch.Tensor:
        """Batched forward pass; return predicted runtimes (B, 1)."""
        input_repr_batch    = self.input_preprocessor.preprocess_batch(input_batch)
        schedule_repr_batch = self.schedule_preprocessor.preprocess_batch(schedule_batch)

        input_emb_batch    = self.input_encoder(input_repr_batch)
        schedule_emb_batch = self.schedule_encoder(schedule_repr_batch)

        if self.program_encoder is not None and program_batch is not None:
            program_repr_batch = self.program_preprocessor.preprocess_batch(program_batch)
            program_emb_batch  = self.program_encoder(program_repr_batch)
            combined = self.combiner(input_emb_batch, schedule_emb_batch, program_emb_batch)
        else:
            combined = self.combiner(input_emb_batch, schedule_emb_batch)

        return self.runtime_predictor(combined)

    def get_embeddings(
        self,
        input_data: Any,
        schedule: Any,
        program: Any = None,
    ) -> Dict[str, torch.Tensor]:
        """Return intermediate embeddings for analysis (input_repr, schedule_repr, input_emb, schedule_emb, combined_emb)."""
        input_repr    = self.input_preprocessor.transform(input_data)
        schedule_repr = self.schedule_preprocessor.transform(schedule)

        input_emb    = self.input_encoder(input_repr)
        schedule_emb = self.schedule_encoder(schedule_repr)

        result = {
            'input_repr':    input_repr,
            'schedule_repr': schedule_repr,
            'input_emb':     input_emb,
            'schedule_emb':  schedule_emb,
        }

        if self.program_encoder is not None and program is not None:
            program_repr         = self.program_preprocessor.transform(program)
            program_emb          = self.program_encoder(program_repr)
            result['program_repr'] = program_repr
            result['program_emb']  = program_emb
            combined_emb = self.combiner(input_emb, schedule_emb, program_emb)
        else:
            combined_emb = self.combiner(input_emb, schedule_emb)

        result['combined_emb'] = combined_emb
        return result

    def predict(self, input_feat: Dict[str, Any], sched_feat: Dict[str, Any]) -> float:
        prediction_tensor = self.forward(input_feat, sched_feat)
        return prediction_tensor.item() if isinstance(prediction_tensor, torch.Tensor) else float(prediction_tensor)

def create_cost_model(system_name: str, cfg: ModelConfig) -> CostModel:
    try:
        from ..core.registry import get_cost_model_class
        cost_model_class = get_cost_model_class(system_name)
        return cost_model_class(cfg)
    except (KeyError, ValueError) as e:
        raise ValueError(f"Unknown system '{system_name}': {e}") from e
