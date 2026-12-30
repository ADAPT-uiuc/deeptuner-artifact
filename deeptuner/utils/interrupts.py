"""Ways a session stops early and can be resumed; imports nothing heavy, as the service's client raises these."""
from __future__ import annotations

RESUMABLE_EXIT = 75
REFUSED_EXIT = 2             # the run was refused before it measured anything


class RunRefused(RuntimeError):
    """The run cannot start as asked (a mismatched resume, a used DB); nothing was measured. Exits REFUSED_EXIT."""


class RunInterrupted(RuntimeError):
    """The session stopped at its last checkpoint (a lost measurer, a signal)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


class MeasurerUnavailable(RuntimeError):
    """No measurer is left to serve the run: it stops at its last checkpoint, to be resumed when one is back."""
