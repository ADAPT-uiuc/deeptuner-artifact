from __future__ import annotations

import csv
import os
from typing import Dict, Any


class CsvLogger:
    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not os.path.exists(self.path):
            with open(self.path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "input",
                    "schedule",
                    "runtime_ms",
                    "success",
                ])
                w.writeheader()

    def log(self, input: str, schedule: str, runtime_ms: float | None, success: bool) -> None:
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["input", "schedule", "runtime_ms", "success"])
            w.writerow({
                "input": input,
                "schedule": schedule,
                "runtime_ms": runtime_ms if runtime_ms is not None else "",
                "success": int(success),
            })
