"""DeepTuner: a framework for building autotuners with learned cost models. Submodules load on first use (PEP 562)."""
import importlib

__all__ = [
    "core",
    "spaces",
    "search",
    "models",
    "training",
    "utils",
    "service",
    "waco",
    "TrainingConfig",
    "ActiveLearningConfig",
    "SystemDescriptor",
]

_NAMES = {
    "TrainingConfig": ".training.pipeline",
    "ActiveLearningConfig": ".training.pipeline",
    "SystemDescriptor": ".core.registry",
}


def __getattr__(name):
    if name in _NAMES:
        value = getattr(importlib.import_module(_NAMES[name], __name__), name)
        globals()[name] = value
        return value
    if name in __all__:
        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
