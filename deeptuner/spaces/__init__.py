"""Space abstractions: schedule space, program space, input feeder."""
from ..core.executors import ExecutionResult, ProgramExecutor
from .interfaces import (
    Schedule, ScheduleSpace,
    Program, ProgramSpace, ProgramGenerator, InputFeeder, ScheduleGenerator,
    AutoTuner,
)
