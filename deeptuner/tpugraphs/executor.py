"""Lookup executor: a label is a runtime read from the dataset; nothing is built or run."""
from __future__ import annotations

from typing import Optional

from ..core.executors import ExecutionResult, ProgramExecutor
from ..utils.measurement_context import MeasurementContext, run_labels, short_host

PLATFORM = "tpugraphs-dataset"
PROTOCOL = "tpugraphs-replay-1"
SCHEDULE_PREFIX = "cfg:"


def schedule_name(index: int) -> str:
    """A configuration is named by its row in the program's file."""
    return f"{SCHEDULE_PREFIX}{int(index)}"


class TPUGraphsLookupExecutor(ProgramExecutor):

    def build(self, program_path: str) -> str:
        return program_path

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int = 0) -> ExecutionResult:
        """Look up "cfg:<row>" in a program's .npz; runtime_ms is the recorded runtime over its normalizer, unitless."""
        import numpy as np

        if not program_artifact.startswith(SCHEDULE_PREFIX):
            raise ValueError(f"expected {SCHEDULE_PREFIX}<row>, got {program_artifact!r}")
        row = int(program_artifact[len(SCHEDULE_PREFIX):])
        with np.load(input_artifact) as data:
            runtimes, norms = data["config_runtime"], data["config_runtime_normalizers"]
            if not 0 <= row < len(runtimes):
                return ExecutionResult(False, None, "", "", error=f"invalid: no row {row} in {input_artifact}")
            value = float(np.float32(runtimes[row]) / np.float32(norms[row]))
        return ExecutionResult(True, value, "", "", cache_hit=True)

    def context(self, program_artifact: str = "tile", dataset_id: Optional[str] = None) -> MeasurementContext:
        labels = run_labels()
        return MeasurementContext(platform=PLATFORM, host=short_host(), numcore=0,
                                  build_id=dataset_id or "no-dataset-manifest", protocol=PROTOCOL,
                                  evidence_type="replay", experiment=labels["experiment"])
