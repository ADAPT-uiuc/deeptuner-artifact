"""WACO-specific CLI commands."""
from __future__ import annotations

import argparse
import os
from typing import Any

from ..utils.config import Config
from ..utils.logger import CsvLogger
from ..utils import resolve_matrix_path, matrix_name as _matrix_name


def cmd_eval_waco(args: Any) -> int:
    """Generate a schedule then run the generic eval."""
    from ..waco.schedule_space import WacoSpmmScheduleSpace, WacoSddmmScheduleSpace, WacoSpmvScheduleSpace
    from ..waco.materialize import write_waco_config_line

    _SPACE_CLASSES = {
        'spmm':  WacoSpmmScheduleSpace,
        'sddmm': WacoSddmmScheduleSpace,
        'spmv':  WacoSpmvScheduleSpace,
    }

    cfg = Config.load(args.config)
    system_config = cfg.get_system_config("waco")
    system_config = {**system_config, **cfg.system}
    dataset = system_config.get("dataset", {})

    matrix = args.matrix
    if not matrix:
        raise SystemExit("--matrix is required")
    matrix_path = resolve_matrix_path(matrix, dataset.get("path", "."))
    mat_name = _matrix_name(matrix_path)

    schedules_dir = system_config.get("schedules_dir") or system_config.get("waco_schedules_dir")
    if not schedules_dir:
        raise SystemExit("schedules_dir (or waco_schedules_dir) must be configured in system section")

    program_name = cfg.raw.get('waco', {}).get('program', 'spmm')
    space_cls = _SPACE_CLASSES.get(program_name, WacoSpmmScheduleSpace)
    print(f"Generating a new {program_name} schedule for {mat_name}...")
    space = space_cls.from_config(cfg.get_search_space())
    schedule = space.sample(1)[0]
    write_waco_config_line(space, schedule, schedules_dir, mat_name)
    print(f"Generated schedule: {schedule.id}")

    wrapped = argparse.Namespace(
        config=args.config,
        system='waco',
        input=args.matrix,
        program=getattr(args, 'program', None),
    )
    from ..cli import cmd_eval
    return cmd_eval(wrapped)


def cmd_eval_waco_dataset(args: Any) -> int:
    """Evaluate WACO over all matrices in the configured dataset."""
    from ..utils.datasets import CSRSuiteSparseDataset
    from .executor import WacoExecutor

    cfg = Config.load(args.config)
    system = cfg.system
    system_name = system.get("name", "waco")
    system_config = cfg.get_system_config(system_name)
    dataset = system_config.get("dataset", {})

    ds = CSRSuiteSparseDataset(dataset.get("path", "."))
    ex = WacoExecutor(system)
    logger = CsvLogger(args.out_csv)
    timeout = int(system.get("args", {}).get("timeout_sec", 180))

    program_name = cfg.raw.get('waco', {}).get('program', 'spmm')
    for item in ds.iter():
        res = ex.execute(program_path=program_name, input_path=item.path, timeout_sec=timeout)
        logger.log(matrix=item.name, schedule="preexisting",
                   runtime_ms=res.runtime_ms, success=res.success)
    return 0
