"""Top-1 geomean speedup on the Halide app benchmarks during training: trial 1 of halide-data's top-k benchmark."""
from __future__ import annotations

import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .benchmark_workers import BenchmarkWorker, pin_prefix

DEFAULT_BENCHMARKS = (
    "stencil_chain", "interpolate", "camera_pipe", "hist", "lens_blur",
    "bilateral_grid", "harris", "conv_layer", "iir_blur", "bgu", "unsharp",
    "depthwise_separable_conv", "nl_means", "max_filter", "local_laplacian",
)

_TRIAL, _DROPOUT, _BEAM = 1, 100, 32

_NAME_RE = re.compile(r"^[A-Za-z0-9]+$")

_ANALYZE = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import analyze_benchmarks as a
a.RESULT_DIR = Path("results_benchapp_topk")
a.MODES = [sys.argv[2], sys.argv[3]]
data, cuts = a.collect_data()
a.generate_topk_tables(data, cuts)
"""


class DevBenchmark:
    """Top-1 speedup of one set of weights over a reference mode (reference runtime / this one's)."""

    def __init__(self, block: Dict[str, Any], run_dir: str,
                 worker: BenchmarkWorker, ld_library_path: str = ""):
        self.enabled = bool(block.get('enabled', False))
        self.run_dir = Path(run_dir)
        self.worker = worker
        self.ld_library_path = ld_library_path
        self.log = logging.getLogger("dev_benchmark")
        if not self.enabled:
            return

        if 'halide_data_dir' not in block:
            raise ValueError("halide.training.dev_benchmark.halide_data_dir is required")
        self.halide_data_dir = Path(block['halide_data_dir']).expanduser()
        self.strategy_name = str(block.get('strategy_name', 'Retrained'))
        if not _NAME_RE.match(self.strategy_name):
            raise ValueError(
                f"dev_benchmark.strategy_name {self.strategy_name!r} must be "
                f"letters and digits only: analyze_benchmarks.py splits log "
                f"names on '_' and would read part of it as the mode")
        self.reference_mode = str(block.get('reference_mode', 'halideAdams2019'))
        self.reference_logs_dir = Path(block.get(
            'reference_logs_dir', self.halide_data_dir / 'results_benchapp_topk'))
        self.benchmarks = list(block.get('benchmarks', DEFAULT_BENCHMARKS))
        self.every_n_epochs = max(1, int(block.get('every_n_epochs', 1)))
        self.include_initial = bool(block.get('include_initial', True))
        self.every_n_inner_epochs = max(0, int(block.get('every_n_inner_epochs', 0)))
        self.python = str(block.get('python', sys.executable))

        script = self.halide_data_dir / 'run_benchapp_samples_topk.sh'
        missing = [p for p in (script,
                               self.halide_data_dir / 'analyze_benchmarks.py',
                               self.halide_data_dir / 'get_geomean_throughputs.py')
                   if not p.is_file()]
        missing += [self._reference_log(b) for b in self.benchmarks
                    if not self._reference_log(b).is_file()]
        if missing:
            raise FileNotFoundError(
                "dev_benchmark is enabled but these are missing: "
                + ", ".join(str(p) for p in missing))

        self.results_path = self.run_dir / 'dev_speedup.jsonl'
        self.history: List[Dict[str, Any]] = []
        self._last_evaluated: Optional[int] = None

    def _reference_log(self, bench: str) -> Path:
        return (self.reference_logs_dir
                / f"{bench}_{self.reference_mode}_trial{_TRIAL}.log")

    def due(self, epochs_trained: int, final: bool) -> bool:
        """Whether the weights after `epochs_trained` epochs should be measured."""
        if not self.enabled:
            return False
        if epochs_trained == 0:
            return self.include_initial
        if final:
            return True
        last = self._last_evaluated or 0
        return epochs_trained - last >= self.every_n_epochs

    def inner_due(self, inner_epoch: int, internal_epochs: int) -> bool:
        """Whether to measure after `inner_epoch` (1-based) internal epochs; the round's last is left to `due`."""
        if not self.enabled or not self.every_n_inner_epochs:
            return False
        return (inner_epoch < internal_epochs
                and inner_epoch % self.every_n_inner_epochs == 0)

    def evaluate(self, epochs_trained: int, weights_path: str,
                 inner_epoch: Optional[int] = None,
                 internal_epochs: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Benchmark the weights, record and plot; failures are logged, never raised. `inner_epoch`: mid-round."""
        t0 = time.perf_counter()
        mode = f"customAdams2019{self.strategy_name}E{epochs_trained:03d}"
        dir_name = f"epoch_{epochs_trained:03d}"
        if inner_epoch is not None:
            mode += f"I{inner_epoch:02d}"
            dir_name += f"_ie{inner_epoch:02d}"
        eval_dir = self.run_dir / 'dev_benchmark' / dir_name
        results = eval_dir / 'results_benchapp_topk'
        results.mkdir(parents=True, exist_ok=True)
        self.log.info("Dev benchmark: %s on %d apps as %s",
                      weights_path, len(self.benchmarks), mode)

        env = os.environ.copy()
        if self.ld_library_path:
            env['LD_LIBRARY_PATH'] = self.ld_library_path
        failed = []
        for bench in self.benchmarks:
            reference = results / self._reference_log(bench).name
            if not reference.exists():
                reference.symlink_to(self._reference_log(bench))
            log_path = results / f"{bench}_{mode}_trial{_TRIAL}.log"
            cmd = [*pin_prefix(self.worker), "bash", "run_benchapp_samples_topk.sh",
                   bench, "custom", "adams2019", str(weights_path), str(_TRIAL),
                   str(_DROPOUT), str(_BEAM), mode]
            with open(log_path, 'w') as log_file:
                proc = subprocess.run(cmd, cwd=self.halide_data_dir, env=env,
                                      stdout=log_file, stderr=subprocess.STDOUT)
            if proc.returncode != 0:
                failed.append(bench)
                self.log.warning("Dev benchmark %s exited %d; see %s",
                                 bench, proc.returncode, log_path)

        record: Dict[str, Any] = {
            'epochs_trained': epochs_trained,
            'inner_epoch': inner_epoch,
            'x': (epochs_trained + inner_epoch / internal_epochs
                  if inner_epoch is not None else epochs_trained),
            'mode': mode,
            'weights': str(weights_path),
            'reference_mode': self.reference_mode,
            'failed': failed,
            'geomean_speedup': None,
            'per_benchmark': {},
        }
        try:
            record.update(self._analyze(eval_dir, mode))
        except Exception as e:  # noqa: BLE001
            self.log.error("Dev benchmark analysis failed for %s: %s", mode, e)
        record['wall_sec'] = time.perf_counter() - t0

        if inner_epoch is None:
            self._last_evaluated = epochs_trained
        self.history.append(record)
        with open(self.results_path, 'a') as f:
            f.write(json.dumps(record) + "\n")
        self.plot()
        after = (f"{epochs_trained} epoch(s) + {inner_epoch}/{internal_epochs} "
                 f"internal" if inner_epoch is not None
                 else f"{epochs_trained} epoch(s)")
        self.log.info(
            "Dev benchmark after %s: geomean top-1 speedup over %s = %s "
            "(%d of %d apps measured, %.0f s)", after,
            self.reference_mode, record['geomean_speedup'],
            len(record['per_benchmark']), len(self.benchmarks), record['wall_sec'])
        return record

    def _analyze(self, eval_dir: Path, mode: str) -> Dict[str, Any]:
        subprocess.run([self.python, "-c", _ANALYZE, str(self.halide_data_dir),
                        self.reference_mode, mode],
                       cwd=eval_dir, check=True, capture_output=True, text=True)
        table = eval_dir / 'analysis_results_benchapp' / 'runtime_topk_table.csv'
        out = eval_dir / 'speedup_top1.csv'
        subprocess.run([self.python,
                        str(self.halide_data_dir / 'get_geomean_throughputs.py'),
                        str(table), "-r", self.reference_mode, "-o", str(out)],
                       cwd=eval_dir, check=True, capture_output=True, text=True)

        df = pd.read_csv(out)
        column = f"{mode}@top{_TRIAL}"
        geomean_row = df[df['Benchmark'] == 'geomean']
        per_benchmark = {
            row['Benchmark']: float(row[column])
            for _, row in df[df['Benchmark'] != 'geomean'].iterrows()
            if not pd.isna(row[column])
        }
        geomean = (float(geomean_row[column].iloc[0])
                   if not geomean_row.empty else float('nan'))
        return {
            'geomean_speedup': None if math.isnan(geomean) else geomean,
            'per_benchmark': per_benchmark,
        }

    def plot(self) -> None:
        points = [(r.get('x', r['epochs_trained']), r['geomean_speedup'],
                   r.get('inner_epoch') is None)
                  for r in self.history if r['geomean_speedup'] is not None]
        if not points:
            return
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        points.sort(key=lambda p: p[0])
        xs, ys, _ = zip(*points)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(xs, ys, color='C0', label=self.strategy_name)
        ax.plot([x for x, _, b in points if b], [y for _, y, b in points if b],
                linestyle='none', marker='o', color='C0')
        ax.axhline(1.0, color='gray', linestyle='--',
                   label=f"{self.reference_mode} (reference)")
        ax.set_xlabel('Epochs trained')
        ax.set_ylabel('Geomean top-1 speedup')
        ax.set_title(f"App benchmarks: speedup over {self.reference_mode}")
        ax.grid(alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.run_dir / 'dev_speedup.png', dpi=150)
        plt.close(fig)
