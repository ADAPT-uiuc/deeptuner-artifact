"""How a set of cost-model weights is scored on a corpus: one entry of PIPELINE_METRICS per measure."""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch

from ..evaluation.metrics import (constant_predictor_loss, pairwise_inversion_rate,
                       regret_at_k, spearman, top1_regret)
from .halide_cost_model import compute_cost_from_coefficients, throughput_loss


def fit_loss(predictions: torch.Tensor, true_runtimes: torch.Tensor) -> float:
    """Halide's throughput loss without the dead-ReLU regularizer, averaged per schedule: comparable across runs."""
    return float(throughput_loss(predictions, true_runtimes,
                                 pre_relu_coefficients=None,
                                 reduction='mean'))


def _floor(predictions: torch.Tensor, true_runtimes: torch.Tensor) -> float:
    """constant_predictor_loss in the two-argument metric form; a property of the corpus, not of the model."""
    return constant_predictor_loss(true_runtimes)


REGRET_DEPTHS = (2, 4, 8, 16)

PipelineMetric = Callable[[torch.Tensor, torch.Tensor], Optional[float]]


def _regret(k: int) -> PipelineMetric:
    """regret_at_k bound to one depth, widened to the metric contract."""
    def metric(predictions: torch.Tensor,
               true_runtimes: torch.Tensor) -> Optional[float]:
        return regret_at_k(predictions, true_runtimes, k)
    return metric


PIPELINE_METRICS: dict[str, PipelineMetric] = {
    'loss': fit_loss,
    'constant_predictor_floor': _floor,
    'spearman': spearman,
    'pairwise_inversion_rate': pairwise_inversion_rate,
    'top1_regret': top1_regret,
    **{f'regret_at_{k}': _regret(k) for k in REGRET_DEPTHS},
}


def _arithmetic_mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _geometric_mean(values: list[float]) -> float:
    """Mean on a log scale, for a ratio metric; values are >= 1 by construction, so there is no log(0)."""
    return math.exp(sum(math.log(v) for v in values) / len(values))


RATIO_METRICS: frozenset[str] = frozenset(
    ('top1_regret', *(f'regret_at_{k}' for k in REGRET_DEPTHS)))

AGGREGATORS: dict[str, Callable[[list[float]], float]] = {}


def predict(model, pipeline_batch, num_cores: int, device='cpu') -> torch.Tensor:
    """Predicted runtimes for every schedule in one pipeline's batch; num_cores must match the search's parallelism."""
    pipeline_features = pipeline_batch.pipeline_features.to(device)
    schedule_features = pipeline_batch.schedule_features.to(device)
    num_stages = pipeline_batch.num_stages
    num_schedules = len(pipeline_batch.runtimes)

    coefficients = model(pipeline_features, schedule_features,
                         num_stages, num_schedules)
    return compute_cost_from_coefficients(
        coefficients, schedule_features, num_stages, num_schedules, num_cores
    )


def score_dataset(model, batches, num_cores: int, device='cpu') -> dict:
    """Every PIPELINE_METRICS entry averaged over the pipelines in `batches`, in eval mode; None where undefined."""
    model.eval()
    collected: dict[str, list[float]] = {name: [] for name in PIPELINE_METRICS}
    num_pipelines = 0
    num_schedules = 0

    with torch.no_grad():
        for pipeline_batch in batches:
            true_runtimes = pipeline_batch.runtimes.to(device)
            predictions = predict(model, pipeline_batch, num_cores, device)

            for name, metric in PIPELINE_METRICS.items():
                value = metric(predictions, true_runtimes)
                if value is not None:
                    collected[name].append(value)

            num_pipelines += 1
            num_schedules += len(true_runtimes)

    scores: dict = {
        name: (AGGREGATORS.get(name, _arithmetic_mean)(values)
               if values else None)
        for name, values in collected.items()}

    if scores['loss'] is None:
        scores['loss'] = 0.0

    scores['pipelines'] = num_pipelines
    scores['schedules'] = num_schedules
    return scores
