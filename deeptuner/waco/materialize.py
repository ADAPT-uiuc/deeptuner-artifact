from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ..spaces import Schedule

if TYPE_CHECKING:
    from .schedule_space import WacoSpmmScheduleSpace


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_waco_config_line(space: "WacoSpmmScheduleSpace", schedule: Schedule, out_dir: str, matrix_basename: str) -> str:
    """Write a one-line WACO config file for a specific matrix and return the file path."""
    ensure_dir(out_dir)
    line = space.encode_line(schedule.assignment)
    out_path = os.path.join(out_dir, f"{os.path.splitext(matrix_basename)[0]}.txt")
    with open(out_path, "w") as f:
        f.write(line + "\n")
    return out_path
