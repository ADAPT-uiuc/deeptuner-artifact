"""Program selectors: which programs (a Halide pipeline, a tensor program, a matrix) a round measures."""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class SelectionRequest:
    """What one round asks of a program selector; a system's own record works if it has these fields."""
    num_programs: int = 10
    excluded: Set[str] = field(default_factory=set)
    num_random_programs: int = 0


class ProgramSelector(abc.ABC):
    """Chooses which programs to measure next."""

    @abc.abstractmethod
    def select(self, request: Any) -> List[Any]:
        """Return up to request.num_programs programs, none of them in request.excluded."""
        raise NotImplementedError


_REGISTRY: Dict[Tuple[Optional[str], str], type] = {}


def register_program_selector(name: str, cls: type, system: Optional[str] = None) -> None:
    """Make `cls` nameable from a config; `system` scopes the name to one system's configs."""
    key = (system, name)
    if key in _REGISTRY and _REGISTRY[key] is not cls:
        raise ValueError(f"program selector {name!r} is already registered"
                         + (f" for {system}" if system else "") + f" as {_REGISTRY[key].__name__}")
    _REGISTRY[key] = cls


def program_selector_names(system: Optional[str] = None) -> List[str]:
    """The names a config of `system` may use: its own and the shared ones."""
    return sorted({name for scope, name in _REGISTRY if scope in (None, system)})


def program_selector_class(name: str, system: Optional[str] = None) -> type:
    """Resolve a name, the system's own entry first. An unknown name is an error, never a default."""
    for key in ((system, name), (None, name)):
        if key in _REGISTRY:
            return _REGISTRY[key]
    raise ValueError(f"unknown program selector {name!r}; known: {program_selector_names(system)}")


def make_program_selector(name: str, *args: Any, system: Optional[str] = None, **kwargs: Any) -> ProgramSelector:
    return program_selector_class(name, system)(*args, **kwargs)
