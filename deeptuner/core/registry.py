from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Type

from .executors import ProgramExecutor

if TYPE_CHECKING:
    from ..spaces import ScheduleSpace, ProgramSpace, ProgramGenerator, InputFeeder, ScheduleGenerator
    from ..training import Trainer
    from ..models import CostModel

_systems_loaded = False


def _ensure_systems() -> None:
    """Register every system once, on the first lookup; importing deeptuner does not."""
    global _systems_loaded
    if not _systems_loaded:
        _systems_loaded = True
        importlib.import_module(".system_registration", __package__)


@dataclass
class SystemDescriptor:
    """All components needed to register a system in one object."""
    system_name: str
    executor_class: Optional[Type[ProgramExecutor]] = None
    schedule_space_class: Optional[Type[ScheduleSpace]] = None
    # Maps a program name to its schedule space class.
    schedule_space_resolver: Optional[Callable[[str], Type[ScheduleSpace]]] = None
    cost_model_class: Optional[Type[CostModel]] = None
    trainer_class: Optional[Type[Trainer]] = None
    opentuner_class: Optional[Any] = None
    default_program: Optional[str] = None
    adapter_module: Optional[str] = None
    program_space_class: Optional[Type[ProgramSpace]] = None
    program_generator_class: Optional[Type[ProgramGenerator]] = None
    input_feeder_class: Optional[Type[InputFeeder]] = None
    schedule_generator_class: Optional[Type[ScheduleGenerator]] = None


class SystemRegistry:
    def __init__(self):
        self.executors: Dict[str, Type[ProgramExecutor]] = {}
        self.schedule_spaces: Dict[str, Type[ScheduleSpace]] = {}
        self.cost_models: Dict[str, Type[CostModel]] = {}
        self.trainers: Dict[str, Type[Trainer]] = {}
        self.adapters: Dict[str, str] = {}  # system_name -> adapter_module_path
        self.schedule_space_resolvers: Dict[str, Any] = {}
        self.opentuner_classes: Dict[str, Any] = {}
        self.default_programs: Dict[str, str] = {}
        self.program_spaces: Dict[str, Type[ProgramSpace]] = {}
        self.program_generators: Dict[str, Type[ProgramGenerator]] = {}
        self.input_feeders: Dict[str, Type[InputFeeder]] = {}
        self.schedule_generators: Dict[str, Type[ScheduleGenerator]] = {}

    def register_executor(self, system_name: str, executor_class: Type[ProgramExecutor]) -> None:
        self.executors[system_name] = executor_class

    def register_schedule_space(self, system_name: str, space_class: Type[ScheduleSpace]) -> None:
        self.schedule_spaces[system_name] = space_class

    def register_cost_model(self, system_name: str, model_class: Type[CostModel]) -> None:
        self.cost_models[system_name] = model_class

    def register_trainer(self, system_name: str, trainer_class: Type[Trainer]) -> None:
        self.trainers[system_name] = trainer_class

    def register_adapter(self, system_name: str, adapter_module: str) -> None:
        self.adapters[system_name] = adapter_module

    def register_schedule_space_resolver(self, system_name: str, resolver) -> None:
        """resolver: Callable[[program_name: str], Type[ScheduleSpace]]"""
        self.schedule_space_resolvers[system_name] = resolver

    def register_opentuner_class(self, system_name: str, tuner_class) -> None:
        self.opentuner_classes[system_name] = tuner_class

    def register_default_program(self, system_name: str, program_name: str) -> None:
        self.default_programs[system_name] = program_name

    def register_program_space(self, system_name: str, cls: Type[ProgramSpace]) -> None:
        self.program_spaces[system_name] = cls

    def register_program_generator(self, system_name: str, cls: Type[ProgramGenerator]) -> None:
        self.program_generators[system_name] = cls

    def register_input_feeder(self, system_name: str, cls: Type[InputFeeder]) -> None:
        self.input_feeders[system_name] = cls

    def register_schedule_generator(self, system_name: str, cls: Type[ScheduleGenerator]) -> None:
        self.schedule_generators[system_name] = cls

    def get_program_space(self, system_name: str) -> Optional[Type[ProgramSpace]]:
        _ensure_systems()
        return self.program_spaces.get(system_name)

    def get_program_generator(self, system_name: str) -> Optional[Type[ProgramGenerator]]:
        _ensure_systems()
        return self.program_generators.get(system_name)

    def get_input_feeder(self, system_name: str) -> Optional[Type[InputFeeder]]:
        _ensure_systems()
        return self.input_feeders.get(system_name)

    def get_schedule_generator(self, system_name: str) -> Optional[Type[ScheduleGenerator]]:
        _ensure_systems()
        return self.schedule_generators.get(system_name)

    def get_default_program(self, system_name: str) -> str:
        """Falls back to system_name if no default is registered."""
        _ensure_systems()
        return self.default_programs.get(system_name, system_name)

    def get_executor(self, system_name: str) -> Type[ProgramExecutor]:
        _ensure_systems()
        if system_name not in self.executors:
            raise ValueError(f"No executor registered for system: {system_name}")
        return self.executors[system_name]

    def get_schedule_space(self, system_name: str) -> Type[ScheduleSpace]:
        _ensure_systems()
        if system_name not in self.schedule_spaces:
            raise ValueError(f"No schedule space registered for system: {system_name}")
        return self.schedule_spaces[system_name]

    def get_cost_model(self, system_name: str) -> Type[CostModel]:
        _ensure_systems()
        if system_name not in self.cost_models:
            raise ValueError(f"No cost model registered for system: {system_name}")
        return self.cost_models[system_name]

    def get_trainer(self, system_name: str) -> Type[Trainer]:
        _ensure_systems()
        if system_name not in self.trainers:
            raise ValueError(f"No trainer registered for system: {system_name}")
        return self.trainers[system_name]

    def get_schedule_space_for_program(
        self, system_name: str, program_name: str
    ) -> Type[ScheduleSpace]:
        """Falls back to get_schedule_space(system_name) if no resolver is registered."""
        resolver = self.schedule_space_resolvers.get(system_name)
        if resolver is not None:
            return resolver(program_name)
        return self.get_schedule_space(system_name)

    def get_opentuner_class(self, system_name: str):
        _ensure_systems()
        if system_name not in self.opentuner_classes:
            raise ValueError(
                f"No OpenTuner class registered for system '{system_name}'. "
                f"Register it with registry.register_opentuner_class()."
            )
        return self.opentuner_classes[system_name]

    def get_adapter_module(self, system_name: str) -> Any:
        _ensure_systems()
        if system_name not in self.adapters:
            raise ValueError(f"No adapter registered for system: {system_name}")
        return importlib.import_module(self.adapters[system_name])

    def register_system_full(self, descriptor: 'SystemDescriptor') -> None:
        name = descriptor.system_name
        if descriptor.executor_class is not None:
            self.register_executor(name, descriptor.executor_class)
        if descriptor.schedule_space_class is not None:
            self.register_schedule_space(name, descriptor.schedule_space_class)
        if descriptor.schedule_space_resolver is not None:
            self.register_schedule_space_resolver(name, descriptor.schedule_space_resolver)
        if descriptor.cost_model_class is not None:
            self.register_cost_model(name, descriptor.cost_model_class)
        if descriptor.trainer_class is not None:
            self.register_trainer(name, descriptor.trainer_class)
        if descriptor.opentuner_class is not None:
            self.register_opentuner_class(name, descriptor.opentuner_class)
        if descriptor.default_program is not None:
            self.register_default_program(name, descriptor.default_program)
        if descriptor.adapter_module is not None:
            self.register_adapter(name, descriptor.adapter_module)
        if descriptor.program_space_class is not None:
            self.register_program_space(name, descriptor.program_space_class)
        if descriptor.program_generator_class is not None:
            self.register_program_generator(name, descriptor.program_generator_class)
        if descriptor.input_feeder_class is not None:
            self.register_input_feeder(name, descriptor.input_feeder_class)
        if descriptor.schedule_generator_class is not None:
            self.register_schedule_generator(name, descriptor.schedule_generator_class)

    def list_systems(self) -> list[str]:
        _ensure_systems()
        return list(set(self.executors.keys()) | set(self.schedule_spaces.keys()) |
                    set(self.cost_models.keys()) | set(self.trainers.keys()))


registry = SystemRegistry()


def register_system(system_name: str,
                   executor_class: Type[ProgramExecutor] = None,
                   schedule_space_class: Type[ScheduleSpace] = None,
                   cost_model_class: Type[CostModel] = None,
                   trainer_class: Type[Trainer] = None,
                   adapter_module: str = None) -> None:
    """Keyword form; a resolver, an OpenTuner class or a default program needs register_system_full()."""
    if executor_class:
        registry.register_executor(system_name, executor_class)
    if schedule_space_class:
        registry.register_schedule_space(system_name, schedule_space_class)
    if cost_model_class:
        registry.register_cost_model(system_name, cost_model_class)
    if trainer_class:
        registry.register_trainer(system_name, trainer_class)
    if adapter_module:
        registry.register_adapter(system_name, adapter_module)


def get_executor_class(system_name: str) -> Type[ProgramExecutor]:
    return registry.get_executor(system_name)


def get_schedule_space_class(system_name: str) -> Type[ScheduleSpace]:
    return registry.get_schedule_space(system_name)


def get_cost_model_class(system_name: str) -> Type[CostModel]:
    return registry.get_cost_model(system_name)


def get_trainer_class(system_name: str) -> Type[Trainer]:
    return registry.get_trainer(system_name)


def get_registered_systems() -> Dict[str, Any]:
    _ensure_systems()
    return {
        'executors': registry.executors,
        'schedule_spaces': registry.schedule_spaces,
        'cost_models': registry.cost_models,
        'trainers': registry.trainers,
        'adapters': registry.adapters
    }
