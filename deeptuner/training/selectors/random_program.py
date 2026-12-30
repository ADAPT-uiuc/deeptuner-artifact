"""Uniform program selection: fresh draws from the system's program generator."""
from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional

from .program import ProgramSelector, register_program_selector

_log = logging.getLogger(__name__)

MAX_REDRAWS = 8


class RandomProgramSelector(ProgramSelector):
    """num_programs draws from draw(), skipping excluded ones; key(program) is the form request.excluded holds."""

    def __init__(self, draw: Callable[[], Any], key: Callable[[Any], str] = str,
                 max_redraws: int = MAX_REDRAWS, log: Optional[logging.Logger] = None):
        self._draw = draw
        self._key = key
        self.max_redraws = int(max_redraws)
        self.log = log or _log

    def select(self, request: Any) -> List[Any]:
        programs: List[Any] = []
        for _ in range(request.num_programs):
            program = self._draw_unexcluded(request)
            if program is not None:
                programs.append(program)
        return programs

    def _draw_unexcluded(self, request: Any) -> Any:
        """One program not in request.excluded, or None when the bound is spent."""
        for attempt in range(self.max_redraws):
            program = self._draw()
            if self._key(program) not in request.excluded:
                return program
            self.log.info(
                "random_program_selector: drew excluded (pruned) pipeline %s, "
                "redrawing (attempt %d/%d)",
                self._key(program), attempt + 1, self.max_redraws,
            )
        self.log.warning(
            "random_program_selector: %d consecutive draws were all excluded; "
            "returning one program fewer", self.max_redraws,
        )
        return None


register_program_selector("random", RandomProgramSelector)
