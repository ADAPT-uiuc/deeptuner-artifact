"""Adams2019 cost model: two heads and a trunk give 32 coefficients a stage; a fixed formula gives the runtime."""

import os
import torch
import torch.nn as nn
import numpy as np
from typing import Any, Dict, Optional, Tuple
from dataclasses import dataclass

from ..models.cost_model import (
    CostModel, ModelConfig, InputPreprocessor, SchedulePreprocessor,
    InputEncoderNN, ScheduleEncoderNN, Combiner,
)


HEAD1_CHANNELS = 8
HEAD1_W = 40    # pipeline feature width
HEAD1_H = 7     # pipeline feature height
HEAD2_CHANNELS = 24
HEAD2_W = 39    # schedule feature width (per-stage)
CONV1_CHANNELS = 32

@dataclass
class HalideModelConfig(ModelConfig):
    head1_channels: int = HEAD1_CHANNELS
    head1_w: int = HEAD1_W
    head1_h: int = HEAD1_H
    head2_channels: int = HEAD2_CHANNELS
    head2_w: int = HEAD2_W
    conv1_channels: int = CONV1_CHANNELS

    embedding_dim: int = CONV1_CHANNELS  # trunk output dim


class HalideInputPreprocessor(InputPreprocessor):
    """No-op: Halide doesn't use separate input features."""

    def __init__(self, config: HalideModelConfig):
        self.config = config

    def transform(self, input_data: Any) -> torch.Tensor:
        return torch.tensor(0.0)


class HalideSchedulePreprocessor(SchedulePreprocessor):
    """Pass-through; expects pipeline_features (num_stages, 40, 7) and schedule_features (batch, 39, num_stages)."""

    def __init__(self, config: HalideModelConfig):
        self.config = config

    def transform(self, schedule_data: Dict[str, Any]) -> Dict[str, Any]:
        return schedule_data


class HalideInputEncoderNN(InputEncoderNN):
    """No-op encoder: Halide folds all features into the schedule encoder."""

    def __init__(self, config: HalideModelConfig):
        # Skip the parent's automatic layer construction
        nn.Module.__init__(self)
        self.config = config
        self.output_dim = 0

    def forward(self, input_repr: torch.Tensor) -> torch.Tensor:
        return input_repr

class HalideScheduleEncoderNN(ScheduleEncoderNN):
    """Adams2019 two heads and trunk; forward returns (batch, num_stages, conv1_channels) coefficients."""

    def __init__(self, config: HalideModelConfig):
        nn.Module.__init__(self)
        self.config = config

        self.head1_h: int = config.head1_h
        self.head1_w: int = config.head1_w

        self.head1_conv = nn.Conv2d(
            1, config.head1_channels,
            kernel_size=(config.head1_h, config.head1_w),
            stride=(config.head1_h, config.head1_w),
            bias=True,
        )

        self.head2_conv = nn.Conv1d(
            config.head2_w, config.head2_channels, kernel_size=1, bias=True
        )

        self.trunk_conv_stage1 = nn.Conv1d(
            config.head1_channels, config.conv1_channels, kernel_size=1, bias=True
        )
        self.trunk_conv_stage2 = nn.Conv1d(
            config.head2_channels, config.conv1_channels, kernel_size=1, bias=False
        )

        self.output_dim = config.conv1_channels

    def _trunk(self, pipeline_features: torch.Tensor,
               schedule_features: torch.Tensor,
               num_stages: int,
               batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(pre_relu, post_relu), both (batch, num_stages, conv1_channels); the loss regularizes the first."""
        squashed_filter = torch.sigmoid(self.head1_conv.weight)

        pf = pipeline_features.contiguous().unsqueeze(1)           # (S, 1, W, H)
        pf = pf.permute(0, 1, 3, 2).contiguous()                  # (S, 1, H, W)

        head1_out = nn.functional.conv2d(
            pf, squashed_filter, self.head1_conv.bias,
            stride=(self.head1_h, self.head1_w),
        )                                                          # (S, C1, 1, 1)
        head1_out = head1_out.squeeze(-1).squeeze(-1)              # (S, C1)

        head1_out = head1_out.unsqueeze(0).expand(batch_size, -1, -1)

        normalized_sf = torch.log1p(schedule_features.contiguous())
        head2_out = self.head2_conv(normalized_sf)                 # (B, C2, S)
        head2_out = torch.relu(head2_out)
        head2_out = head2_out.permute(0, 2, 1).contiguous()        # (B, S, C2)

        h1 = head1_out.permute(0, 2, 1).contiguous()              # (B, C1, S)
        trunk_s1 = self.trunk_conv_stage1(h1)                     # (B, conv1, S)

        h2 = head2_out.permute(0, 2, 1).contiguous()              # (B, C2, S)
        trunk_s2 = self.trunk_conv_stage2(h2)                     # (B, conv1, S)

        conv1_stage2 = trunk_s1 + trunk_s2                        # (B, conv1, S)
        relu1 = torch.relu(conv1_stage2)                          # (B, conv1, S)

        return (conv1_stage2.permute(0, 2, 1).contiguous(),       # (B, S, conv1)
                relu1.permute(0, 2, 1).contiguous())              # (B, S, conv1)

    def forward(self, pipeline_features: torch.Tensor,
                schedule_features: torch.Tensor,
                num_stages: int,
                batch_size: int) -> torch.Tensor:
        """(num_stages, head1_w, head1_h), (batch, head2_w, num_stages) in; (batch, num_stages, conv1_channels) out."""
        return self._trunk(pipeline_features, schedule_features,
                           num_stages, batch_size)[1]

    def forward_with_preactivation(self, pipeline_features: torch.Tensor,
                                   schedule_features: torch.Tensor,
                                   num_stages: int,
                                   batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """(pre_relu, post_relu), training only; unreachable from forward(), so the TorchScript export leaves it out."""
        return self._trunk(pipeline_features, schedule_features,
                           num_stages, batch_size)


class HalideCombiner(Combiner):
    """Pass-through: returns the schedule encoder output directly."""

    def __init__(self, config: HalideModelConfig):
        nn.Module.__init__(self)
        self.config = config
        self.output_dim = config.conv1_channels

    def forward(self, input_emb: torch.Tensor, schedule_emb: torch.Tensor) -> torch.Tensor:
        return schedule_emb


class UnpackedScheduleFeatures:
    """Named (num_stages, batch) views of schedule_features (batch, 39, num_stages)."""

    IDX_NUM_REALIZATIONS = 0
    IDX_NUM_PRODUCTIONS = 1
    IDX_INNER_PARALLELISM = 9
    IDX_OUTER_PARALLELISM = 10
    IDX_BYTES_AT_REALIZATION = 11
    IDX_BYTES_AT_PRODUCTION = 12
    IDX_INLINED_CALLS = 17
    IDX_UNIQUE_BYTES_READ_PER_REALIZATION = 18
    IDX_UNIQUE_LINES_READ_PER_REALIZATION = 19
    IDX_WORKING_SET = 21
    IDX_VECTOR_SIZE = 22
    IDX_NUM_VECTORS = 24
    IDX_NUM_SCALARS = 25
    IDX_SCALAR_LOADS_PER_VECTOR = 26
    IDX_VECTOR_LOADS_PER_VECTOR = 27
    IDX_SCALAR_LOADS_PER_SCALAR = 28
    IDX_BYTES_AT_TASK = 29
    IDX_INNERMOST_BYTES_AT_TASK = 30
    IDX_UNIQUE_BYTES_READ_PER_VECTOR = 31
    IDX_UNIQUE_LINES_READ_PER_VECTOR = 32
    IDX_UNIQUE_BYTES_READ_PER_TASK = 33
    IDX_UNIQUE_LINES_READ_PER_TASK = 34

    def __init__(self, schedule_features: torch.Tensor):
        """schedule_features: (batch, head2_w, num_stages)."""
        self._f = schedule_features.permute(1, 2, 0).contiguous()

    def _get(self, idx: int) -> torch.Tensor:
        """(num_stages, batch)"""
        return self._f[idx]

    @property
    def inlined_calls(self):
        return self._get(self.IDX_INLINED_CALLS)

    @property
    def vector_size(self):
        return self._get(self.IDX_VECTOR_SIZE)

    @property
    def num_vectors(self):
        return self._get(self.IDX_NUM_VECTORS)

    @property
    def num_scalars(self):
        return self._get(self.IDX_NUM_SCALARS)

    @property
    def inner_parallelism(self):
        return self._get(self.IDX_INNER_PARALLELISM)

    @property
    def outer_parallelism(self):
        return self._get(self.IDX_OUTER_PARALLELISM)

    @property
    def num_realizations(self):
        return self._get(self.IDX_NUM_REALIZATIONS)

    @property
    def num_productions(self):
        return self._get(self.IDX_NUM_PRODUCTIONS)

    @property
    def unique_lines_read_per_realization(self):
        return self._get(self.IDX_UNIQUE_LINES_READ_PER_REALIZATION)

    @property
    def unique_bytes_read_per_realization(self):
        return self._get(self.IDX_UNIQUE_BYTES_READ_PER_REALIZATION)

    @property
    def scalar_loads_per_vector(self):
        return self._get(self.IDX_SCALAR_LOADS_PER_VECTOR)

    @property
    def scalar_loads_per_scalar(self):
        return self._get(self.IDX_SCALAR_LOADS_PER_SCALAR)

    @property
    def vector_loads_per_vector(self):
        return self._get(self.IDX_VECTOR_LOADS_PER_VECTOR)

    @property
    def unique_bytes_read_per_vector(self):
        return self._get(self.IDX_UNIQUE_BYTES_READ_PER_VECTOR)

    @property
    def unique_lines_read_per_vector(self):
        return self._get(self.IDX_UNIQUE_LINES_READ_PER_VECTOR)

    @property
    def unique_bytes_read_per_task(self):
        return self._get(self.IDX_UNIQUE_BYTES_READ_PER_TASK)

    @property
    def unique_lines_read_per_task(self):
        return self._get(self.IDX_UNIQUE_LINES_READ_PER_TASK)

    @property
    def bytes_at_task(self):
        return self._get(self.IDX_BYTES_AT_TASK)

    @property
    def innermost_bytes_at_task(self):
        return self._get(self.IDX_INNERMOST_BYTES_AT_TASK)

    @property
    def bytes_at_realization(self):
        return self._get(self.IDX_BYTES_AT_REALIZATION)

    @property
    def bytes_at_production(self):
        return self._get(self.IDX_BYTES_AT_PRODUCTION)

    @property
    def working_set(self):
        return self._get(self.IDX_WORKING_SET)


def compute_cost_from_coefficients(
    coefficients: torch.Tensor,
    schedule_features: torch.Tensor,
    num_stages: int,
    batch_size: int,
    num_cores: int = 1,
) -> torch.Tensor:
    """The cost formula of Halide's cost_model_generator.cpp, differentiable; returns (batch,) runtimes in seconds."""
    features = UnpackedScheduleFeatures(schedule_features)

    relu1 = coefficients.permute(2, 1, 0).contiguous()

    stage_costs = []
    for s in range(num_stages):
        # Each is (batch,).
        inlined     = features.inlined_calls[s]
        vec_size    = features.vector_size[s]
        n_vec       = features.num_vectors[s]
        n_scal      = features.num_scalars[s]
        inner_par   = features.inner_parallelism[s]
        outer_par   = features.outer_parallelism[s]
        n_real      = features.num_realizations[s]
        n_prod      = features.num_productions[s]

        r = relu1[:, s, :].t()  # (batch, C)

        compute_cost = torch.where(
            inlined == 0,
            vec_size * n_vec * r[:, 0] + n_scal * r[:, 1],
            vec_size * n_vec * r[:, 2] + n_scal * r[:, 3],
        )

        num_tasks = torch.clamp_min(inner_par * outer_par, 1.0)
        tasks_per_core = num_tasks / max(float(num_cores), 1.0)
        idle_core_wastage = torch.ceil(tasks_per_core) / torch.clamp_min(tasks_per_core, 1.0)
        compute_cost = compute_cost * idle_core_wastage

        ulr_real  = features.unique_lines_read_per_realization[s]
        ubr_real  = features.unique_bytes_read_per_realization[s]
        sl_vec    = features.scalar_loads_per_vector[s]
        sl_scal   = features.scalar_loads_per_scalar[s]
        vl_vec    = features.vector_loads_per_vector[s]
        ubr_vec   = features.unique_bytes_read_per_vector[s]
        ulr_vec   = features.unique_lines_read_per_vector[s]
        ubr_task  = features.unique_bytes_read_per_task[s]
        ulr_task  = features.unique_lines_read_per_task[s]

        load_cost = (
            n_real  * ulr_real * r[:, 5]  +
            n_real  * ubr_real * r[:, 6]  +
            n_vec   * sl_vec   * r[:, 7]  +
            n_scal  * sl_scal  * r[:, 8]  +
            n_vec   * vl_vec   * r[:, 9]  +
            n_scal  * ubr_vec  * r[:, 10] +
            n_vec   * ubr_vec  * r[:, 11] +
            n_scal  * ulr_vec  * r[:, 12] +
            n_vec   * ulr_vec  * r[:, 13] +
            num_tasks * ubr_task * r[:, 14] +
            num_tasks * ulr_task * r[:, 15]
        )

        bytes_task           = features.bytes_at_task[s]
        innermost_bytes_task = features.innermost_bytes_at_task[s]
        bytes_real           = features.bytes_at_realization[s]
        bytes_prod           = features.bytes_at_production[s]

        lines_written = inner_par * (bytes_task / torch.clamp_min(innermost_bytes_task, 1.0))

        par_mask = (inner_par > 1).float()
        stage0_mask = torch.ones_like(par_mask) * (1.0 if s == 0 else 0.0)

        alpha = (
            par_mask * r[:, 16] +
            (1.0 - par_mask) * stage0_mask * r[:, 17] +
            (1.0 - par_mask) * (1.0 - stage0_mask) * r[:, 18]
        )
        beta = (
            par_mask * r[:, 19] +
            (1.0 - par_mask) * stage0_mask * r[:, 20] +
            (1.0 - par_mask) * (1.0 - stage0_mask) * r[:, 21]
        )

        store_cost = n_real * (lines_written * alpha + bytes_real * beta)

        false_sharing = torch.where(
            inner_par > 1,
            r[:, 22] * (n_vec + n_scal) / torch.clamp_min(innermost_bytes_task, 1.0),
            torch.zeros_like(store_cost),
        )
        store_cost = store_cost + false_sharing

        max_threads = torch.min(
            inner_par,
            4096.0 / torch.clamp_min(innermost_bytes_task, 1.0),
        )
        page_faults = bytes_prod * max_threads * inner_par * outer_par * r[:, 23]
        store_cost = store_cost + page_faults

        malloc_cost = r[:, 24] * n_real

        parallel_launches = n_prod * torch.where(
            inner_par > 1, r[:, 25], torch.zeros_like(n_prod)
        )
        parallel_tasks = n_prod * (inner_par - 1) * r[:, 26]
        parallelism_cost = parallel_tasks + parallel_launches

        ws = features.working_set[s]
        ws_cost = ws * r[:, 27]

        # The store cost counts twice, as in the original.
        stage_cost = compute_cost + store_cost * 2 + load_cost + malloc_cost + parallelism_cost + ws_cost
        stage_costs.append(stage_cost)

    total_cost = torch.stack(stage_costs, dim=0).sum(dim=0)
    return total_cost * 1e-9


PREDICTION_FLOOR = 1e-10

REGULARIZER_WEIGHT = 1e-5


def throughput_loss(
    predictions: torch.Tensor,
    true_runtimes: torch.Tensor,
    pre_relu_coefficients: Optional[torch.Tensor] = None,
    regularizer_weight: float = REGULARIZER_WEIGHT,
    reduction: str = "sum",
) -> torch.Tensor:
    """L2 loss on relative throughput as cost_model_generator.cpp sums it over a batch; runtimes strictly positive."""
    scale = 1.0 / true_runtimes.min()

    p_scaled = predictions * scale
    r_scaled = true_runtimes * scale

    err = (1.0 / torch.clamp_min(p_scaled, PREDICTION_FLOOR) - 1.0 / r_scaled) ** 2

    if pre_relu_coefficients is not None and regularizer_weight != 0.0:
        regularize = torch.clamp_min(-pre_relu_coefficients, 0.0).sum(dim=(1, 2))
        err = err + regularizer_weight * regularize

    if reduction == "sum":
        return err.sum()
    if reduction == "mean":
        return err.mean()
    if reduction == "none":
        return err
    raise ValueError(f"unknown reduction {reduction!r}")


class HalideCostModel(CostModel):
    """Halide cost model (Adams et al. 2019 architecture)."""

    def __init__(self, config: Optional[HalideModelConfig] = None,
                 weights_path: Optional[str] = None,
                 use_random_weights: bool = True):
        """`weights_path` (a .pt checkpoint) wins over `use_random_weights`; with neither, PyTorch's default init."""
        self.config = config or HalideModelConfig()
        nn.Module.__init__(self)

        self.input_preprocessor = HalideInputPreprocessor(self.config)
        self.schedule_preprocessor = HalideSchedulePreprocessor(self.config)

        self.input_encoder = HalideInputEncoderNN(self.config)
        self.schedule_encoder = HalideScheduleEncoderNN(self.config)
        self.combiner = HalideCombiner(self.config)

        if weights_path is not None:
            self.load(weights_path)
        elif use_random_weights:
            self.randomize_weights()

    def _create_input_preprocessor(self) -> InputPreprocessor:
        return HalideInputPreprocessor(self.config)

    def _create_schedule_preprocessor(self) -> SchedulePreprocessor:
        return HalideSchedulePreprocessor(self.config)

    def _get_input_dim(self) -> int:
        return 0  # no input encoder

    def _get_schedule_dim(self) -> int:
        return self.config.conv1_channels

    def forward(self, pipeline_features: torch.Tensor,
                schedule_features: torch.Tensor,
                num_stages: int,
                batch_size: int) -> torch.Tensor:
        """As C++ Adams2019Network::forward: per-stage coefficients (batch, num_stages, conv1_channels)."""
        coefficients = self.schedule_encoder(pipeline_features, schedule_features,
                                            num_stages, batch_size)
        return coefficients

    def forward_with_preactivation(self, pipeline_features: torch.Tensor,
                                   schedule_features: torch.Tensor,
                                   num_stages: int,
                                   batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """forward(), plus the pre-ReLU trunk output the loss regularizes: (pre_relu, coefficients)."""
        return self.schedule_encoder.forward_with_preactivation(
            pipeline_features, schedule_features, num_stages, batch_size
        )

    def create_program_embedding(self, pipeline_features: torch.Tensor) -> torch.Tensor:
        """(conv1_channels,) program embedding: head1 and trunk stage 1 of the trained weights, mean over stages."""
        enc = self.schedule_encoder

        squashed_filter = torch.sigmoid(enc.head1_conv.weight)

        pf = pipeline_features.contiguous().unsqueeze(1)          # (S, 1, W, H)
        pf = pf.permute(0, 1, 3, 2).contiguous()                  # (S, 1, H, W)

        head1_out = nn.functional.conv2d(
            pf, squashed_filter, enc.head1_conv.bias,
            stride=(enc.head1_h, enc.head1_w),
        )                                                          # (S, C1, 1, 1)
        head1_out = head1_out.squeeze(-1).squeeze(-1)             # (S, C1)

        h1 = head1_out.T.unsqueeze(0).contiguous()                # (1, C1, S)
        trunk_out = enc.trunk_conv_stage1(h1)                     # (1, conv1, S)

        return trunk_out.squeeze(0).mean(dim=1)

    def predict_cost(self, pipeline_features: torch.Tensor,
                     schedule_features: torch.Tensor,
                     num_stages: int,
                     batch_size: int,
                     num_cores: int = 1) -> torch.Tensor:
        """forward() then the cost formula: (batch,) predicted runtime in seconds."""
        coefficients = self.forward(
            pipeline_features, schedule_features, num_stages, batch_size
        )
        return compute_cost_from_coefficients(
            coefficients, schedule_features, num_stages, batch_size, num_cores
        )

    def pretrain(self, cfg: Dict[str, Any], training_data_path: Optional[str] = None,
                 dataset_path: Optional[str] = None, test_model: bool = False) -> bool:
        from .halide_training_pipeline import train_halide_model

        if training_data_path is None:
            training_data_path = cfg.get('halide', {}).get('training_data', {}).get('path', '')
        if dataset_path is None:
            dataset_path = cfg.get('halide', {}).get('dataset', {}).get('path', '')

        return train_halide_model(
            cfg=cfg,
            training_data_path=training_data_path,
            dataset_path=dataset_path,
            training_type='pretrain',
            test_model=test_model,
        )

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(self.state_dict(), path)

    def load(self, path: str, map_location: Optional[str] = None) -> None:
        """Load a checkpoint; `program_encoder.*` keys of older checkpoints (never trained) are dropped, not refused."""
        state = torch.load(path, map_location=map_location, weights_only=True)
        legacy = [k for k in state if k.startswith("program_encoder.")]
        for key in legacy:
            del state[key]
        if legacy:
            import logging
            logging.info(
                "load(%s): dropped %d untrained legacy program_encoder key(s)",
                path, len(legacy),
            )
        self.load_state_dict(state)

    def randomize_weights(self) -> None:
        """uniform(-0.5, 0.5) on every parameter, biases included, as Halide's LibTorchWeights::randomize_generic."""
        for name, param in self.named_parameters():
            nn.init.uniform_(param, -0.5, 0.5)

    def finetune(self, records_iter, pretrained_model_path: Optional[str] = None):
        raise NotImplementedError("Finetuning not yet implemented for Halide")


def create_halide_cost_model(
    cfg: Optional[Dict[str, Any]] = None,
    weights_path: Optional[str] = None,
    use_random_weights: bool = True,
) -> HalideCostModel:
    """A HalideCostModel with `cfg`'s HalideModelConfig overrides; unknown keys are ignored."""
    config = HalideModelConfig()
    if cfg:
        for key, value in cfg.items():
            if hasattr(config, key):
                setattr(config, key, value)
    return HalideCostModel(config, weights_path=weights_path,
                           use_random_weights=use_random_weights)
