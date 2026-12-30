from .executor import XyzSystemExecutor
from .schedule_space import XyzSystemScheduleSpace
from .trainer import XyzSystemTrainer
from .training_pipeline import XyzSystemTrainingPipeline
from .cost_model import XyzSystemCostModel
from .program_space import (
    XyzSystemProgramGenerator,
    XyzSystemProgramSpace,
    XyzSystemInputFeeder,
    XyzSystemScheduleGenerator,
)

__all__ = [
    "XyzSystemExecutor",
    "XyzSystemScheduleSpace",
    "XyzSystemTrainer",
    "XyzSystemTrainingPipeline",
    "XyzSystemCostModel",
    "XyzSystemProgramGenerator",
    "XyzSystemProgramSpace",
    "XyzSystemInputFeeder",
    "XyzSystemScheduleGenerator",
]


def _register():
    from ..core.registry import registry
    registry.register_executor('xyz_system', XyzSystemExecutor)
    registry.register_trainer('xyz_system', XyzSystemTrainer)
    registry.register_cost_model('xyz_system', XyzSystemCostModel)
    registry.register_schedule_space_resolver(
        'xyz_system',
        lambda prog: XyzSystemScheduleSpace,
    )
    registry.register_default_program('xyz_system', 'default')
    registry.register_program_space('xyz_system', XyzSystemProgramSpace)
    registry.register_input_feeder('xyz_system', XyzSystemInputFeeder)
    registry.register_schedule_generator('xyz_system', XyzSystemScheduleGenerator)


_register()
