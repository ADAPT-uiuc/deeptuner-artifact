"""The WACO system; names load on first use (PEP 562), so waco.driver imports without numpy, OpenTuner or torch."""
import importlib

_NAMES = {
    "WacoSpmmScheduleSpace": ".schedule_space",
    "WacoSddmmScheduleSpace": ".schedule_space",
    "WacoSpmvScheduleSpace": ".schedule_space",
    "write_waco_config_line": ".materialize",
    "WacoProgramSpace": ".program_space",
    "WacoInputFeeder": ".program_space",
    "WacoScheduleGenerator": ".program_space",
}
_OPTIONAL = {
    "WacoTuner": ".autotuner",          # OpenTuner
    "WacoSpmmTuner": ".autotuner",
    "WacoSpmmTrainer": ".trainer",
    "WacoTrainingPipeline": ".training_pipeline",   # MinkowskiEngine
    "train_waco_model": ".training_pipeline",
}

__all__ = [
    "WacoSpmmScheduleSpace",
    "WacoSddmmScheduleSpace",
    "WacoSpmvScheduleSpace",
    "write_waco_config_line",
    "WacoProgramSpace",
    "WacoInputFeeder",
    "WacoScheduleGenerator",
    "WacoSpmmTrainer",
    "WacoTrainingPipeline",
    "train_waco_model",
]


def _missing(name, error):
    def stub(*args, **kwargs):
        raise ImportError(f"{name} requires MinkowskiEngine. Please install it or use a different command. "
                          f"({error})")
    return stub


def __getattr__(name):
    if name in _NAMES:
        value = getattr(importlib.import_module(_NAMES[name], __name__), name)
    elif name in _OPTIONAL:
        try:
            value = getattr(importlib.import_module(_OPTIONAL[name], __name__), name)
        except ImportError as e:
            value = _missing(name, e) if _OPTIONAL[name] == ".training_pipeline" else None
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def _register():
    from ..core.registry import registry
    from .program_space import WacoProgramSpace, WacoInputFeeder, WacoScheduleGenerator
    from .schedule_space import WacoSpmmScheduleSpace, WacoSddmmScheduleSpace, WacoSpmvScheduleSpace

    spaces = {
        'spmm':  WacoSpmmScheduleSpace,
        'sddmm': WacoSddmmScheduleSpace,
        'spmv':  WacoSpmvScheduleSpace,
    }
    registry.register_schedule_space_resolver(
        'waco',
        lambda program_name: spaces.get(program_name, WacoSpmmScheduleSpace),
    )

    tuner = __getattr__("WacoTuner")
    if tuner is not None:
        registry.register_opentuner_class('waco', tuner)

    registry.register_default_program('waco', 'spmm')
    registry.register_program_space('waco', WacoProgramSpace)
    registry.register_input_feeder('waco', WacoInputFeeder)
    registry.register_schedule_generator('waco', WacoScheduleGenerator)
