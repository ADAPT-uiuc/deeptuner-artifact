"""Errors that are not ordinary sampling failures; a module of its own so executor and schedule space both import it."""
from __future__ import annotations


class WeightsLoadError(RuntimeError):
    """Halide's cost model did not load the exported weights and would search under random ones; never swallow this."""
