from __future__ import annotations

from ..core.executors import ProgramExecutor, ExecutionResult, _run_and_capture


class XyzSystemExecutor(ProgramExecutor):

    def build(self, program_name: str) -> str:
        raise NotImplementedError

    def run(self, program_artifact: str, input_artifact: str, timeout_sec: int) -> ExecutionResult:
        raise NotImplementedError

    def context(self, program_artifact: str):
        raise NotImplementedError

    def prepare_execution(self, input_path, program_name, schedules_dir, schedule_space_fn=None):
        pass
