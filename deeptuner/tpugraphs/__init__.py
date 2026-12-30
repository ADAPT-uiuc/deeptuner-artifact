"""TPUGraphs tile: a cost model trained on recorded configurations of a released dataset, chosen round by round."""
import importlib

_EXPORTS = {
    "TPUGraphsLookupExecutor": ".executor",
    "TPUGraphsScheduleSpace": ".schedule_space",
    "TPUGraphsTrainer": ".trainer",
    "TPUGraphsTrainingPipeline": ".training_pipeline",
    "TPUGraphsCostModel": ".cost_model",
    "TPUGraphsProgramGenerator": ".program_space",
    "TPUGraphsProgramSpace": ".program_space",
    "TPUGraphsInputFeeder": ".program_space",
    "TPUGraphsScheduleGenerator": ".program_space",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(_EXPORTS[name], __name__), name)


def register() -> None:
    """Register the trainer and executor, which import without torch, and the cost model where its imports work."""
    from ..core.registry import register_system, registry
    from .executor import TPUGraphsLookupExecutor
    from .trainer import TPUGraphsTrainer

    cost_model_class = None
    try:
        from .cost_model import TPUGraphsCostModel
        cost_model_class = TPUGraphsCostModel
    except ImportError:
        pass
    register_system(system_name="tpugraphs", executor_class=TPUGraphsLookupExecutor,
                    cost_model_class=cost_model_class, trainer_class=TPUGraphsTrainer,
                    adapter_module="deeptuner.tpugraphs")
    registry.register_default_program("tpugraphs", "tile")
