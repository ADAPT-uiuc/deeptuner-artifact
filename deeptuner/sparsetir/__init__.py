"""SparseTIR system adapter (SpMM and SDDMM): a lookup executor over recorded tables, and a live one."""

from .schedule_space import SparseTIRSpmmScheduleSpace, SparseTIRSddmmScheduleSpace
from .executor import SparseTIRLookupExecutor
from .live_executor import SparseTIRLiveExecutor
from .cost_model import SparseTIRCostModel, create_sparsetir_cost_model
from .training_pipeline import (
    SparseTIRTrainingPipeline,
    SparseTIRSpmmTrainer,
    train_sparsetir_model,
)

__all__ = [
    "SparseTIRSpmmScheduleSpace",
    "SparseTIRSddmmScheduleSpace",
    "SparseTIRLookupExecutor",
    "SparseTIRLiveExecutor",
    "SparseTIRCostModel",
    "create_sparsetir_cost_model",
    "SparseTIRTrainingPipeline",
    "SparseTIRSpmmTrainer",
    "train_sparsetir_model",
]

_SCHEDULE_SPACES = {"spmm": SparseTIRSpmmScheduleSpace, "sddmm": SparseTIRSddmmScheduleSpace}


def register_program_resolvers():
    from ..core.registry import registry
    registry.register_schedule_space_resolver(
        "sparsetir",
        lambda program_name: _SCHEDULE_SPACES.get(program_name, SparseTIRSpmmScheduleSpace),
    )
