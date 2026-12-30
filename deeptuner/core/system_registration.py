"""System registration: a new system defines register_<system>_system() and appends it to _SYSTEM_REGISTRARS."""

from __future__ import annotations

from .registry import register_system


def register_waco_system():
    from ..waco.executor import WacoExecutor
    from ..waco import WacoSpmmScheduleSpace

    cost_model_class = None
    trainer_class = None

    try:
        import numpy
        import torch
        from ..waco.cost_model import WacoCostModel
        from ..waco import WacoSpmmTrainer
        cost_model_class = WacoCostModel
        trainer_class = WacoSpmmTrainer
    except ImportError:
        pass

    register_system(
        system_name="waco",
        executor_class=WacoExecutor,
        schedule_space_class=WacoSpmmScheduleSpace,
        cost_model_class=cost_model_class,
        trainer_class=trainer_class,
        adapter_module="deeptuner.waco"
    )
    from ..waco import _register
    _register()


def register_xyz_system():
    """The template system's registration; a new system copies and adapts it."""
    from ..xyz.executor import XyzSystemExecutor
    from ..xyz.schedule_space import XyzSystemScheduleSpace

    cost_model_class = None
    trainer_class = None

    try:
        import torch
        from ..xyz.cost_model import XyzSystemCostModel
        from ..xyz.trainer import XyzSystemTrainer
        cost_model_class = XyzSystemCostModel
        trainer_class = XyzSystemTrainer
    except ImportError:
        pass

    register_system(
        system_name="xyz_system",
        executor_class=XyzSystemExecutor,
        schedule_space_class=XyzSystemScheduleSpace,
        cost_model_class=cost_model_class,
        trainer_class=trainer_class,
        adapter_module="deeptuner.xyz"
    )


def register_sparsetir_system():
    """Register SparseTIR system components (SpMM; pre-collected-data lookup executor)."""
    from ..sparsetir.executor import SparseTIRLookupExecutor
    from ..sparsetir.schedule_space import SparseTIRSpmmScheduleSpace

    cost_model_class = None
    trainer_class = None
    try:
        import numpy
        import torch
        from ..sparsetir.cost_model import SparseTIRCostModel
        from ..sparsetir.training_pipeline import SparseTIRSpmmTrainer
        cost_model_class = SparseTIRCostModel
        trainer_class = SparseTIRSpmmTrainer
    except ImportError:
        pass

    register_system(
        system_name="sparsetir",
        executor_class=SparseTIRLookupExecutor,
        schedule_space_class=SparseTIRSpmmScheduleSpace,
        cost_model_class=cost_model_class,
        trainer_class=trainer_class,
        adapter_module="deeptuner.sparsetir",
    )


def register_halide_system():
    from ..halide import register
    register()


def register_tpugraphs_system():
    from ..tpugraphs import register
    register()


_SYSTEM_REGISTRARS = [
    register_waco_system,
    register_sparsetir_system,
    register_xyz_system,
    register_halide_system,
    register_tpugraphs_system,
]


def register_all_systems():
    for registrar in _SYSTEM_REGISTRARS:
        try:
            registrar()
        except ImportError as e:
            import sys
            if hasattr(sys, 'argv') and len(sys.argv) > 1 and sys.argv[1] not in ['build']:
                print(f"Warning: Could not register system via {registrar.__name__}: {e}")


register_all_systems()
