from __future__ import annotations

import os
from typing import Any, List, Tuple

from .config import Config
from .logger import CsvLogger
from ..core.registry import get_executor_class, get_schedule_space_class


class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def run_topk_eval(self, system_name: str, matrix: str, out_csv: str) -> None:
        system_config = self.cfg.get_system_config(system_name)
        system = {**system_config, **self.cfg.system}
        dataset = system_config.get("dataset", {}) or self.cfg.dataset

        matrix_path = matrix if os.path.isabs(matrix) else os.path.join(dataset.get("path", "."), matrix)
        matrix_base = os.path.basename(matrix_path)

        try:
            executor_class = get_executor_class(system_name)
            schedule_space_class = get_schedule_space_class(system_name)
        except KeyError:
            raise ValueError(f"Unknown system: {system_name}")

        space = schedule_space_class.from_config(self.cfg.get_search_space())
        schedules = [space.encode_line(s.assignment) for s in space.sample(10)]

        ex = executor_class(system)
        logger = CsvLogger(out_csv)
        cfg_dir = system.get("schedules_dir") or system.get(f"{system_name}_schedules_dir")
        if not cfg_dir:
            raise ValueError(f"system.schedules_dir missing for {system_name}")
        timeout = int(system.get("args", {}).get("timeout_sec", 180))

        input_stem = os.path.splitext(matrix_base)[0]
        for line in schedules:
            cfg_path = os.path.join(cfg_dir, f"{input_stem}.txt")
            with open(cfg_path, 'w') as f:
                f.write(line + '\n')

            from ..core.registry import registry
            program_name = system.get("program_name") or registry.get_default_program(system_name)
            res = ex.execute(program_path=program_name, input_path=matrix_path, timeout_sec=timeout)
            logger.log(matrix_base, line, res.runtime_ms, res.success)
