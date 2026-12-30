"""Halide: DeepTuner picks the programs to collect; Halide's autoscheduler, under the model so far, picks schedules."""


def register() -> None:
    """The executor and cost model are registered only where their imports work; the trainer always is."""
    from ..core.registry import register_system
    from .trainer import HalideTrainer

    executor_class = cost_model_class = None
    try:
        from .halide_cost_model import HalideCostModel
        from .halide_executor import HalideExecutor
        executor_class, cost_model_class = HalideExecutor, HalideCostModel
    except ImportError:
        pass
    register_system(system_name="halide", executor_class=executor_class, cost_model_class=cost_model_class,
                    trainer_class=HalideTrainer, adapter_module="deeptuner.halide")
