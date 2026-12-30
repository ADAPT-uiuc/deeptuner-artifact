"""Wall-clock timing for the Halide training run, filed per step name; timing-metrics.md documents the keys."""

from __future__ import annotations

import logging
import threading
import time
from bisect import insort
from contextlib import contextmanager

_durations: dict[str, list[float]] = {}
_worker_loads: list[list[float]] = []
_lock = threading.Lock()


def add(step: str, seconds: float) -> None:
    """File a duration that was measured elsewhere under `step`."""
    with _lock:
        insort(_durations.setdefault(step, []), seconds)


@contextmanager
def record(step: str):
    """Time the enclosed block and file it under `step`."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        add(step, time.perf_counter() - t0)


def record_worker_loads(loads: list[float]) -> None:
    """File one benchmark round's per-worker busy seconds; rounds with fewer than two workers are dropped."""
    if len(loads) > 1:
        with _lock:
            _worker_loads.append(sorted(loads))


def worker_balance() -> dict[str, float]:
    """How unevenly the benchmark rounds split across worker slots: busiest minus idlest, per round."""
    with _lock:
        rounds = list(_worker_loads)
    if not rounds:
        return {}
    spreads = [r[-1] - r[0] for r in rounds]
    busy = sum(sum(r) for r in rounds)
    offered = sum(len(r) * r[-1] for r in rounds)
    return {
        "rounds": len(rounds),
        "workers": max(len(r) for r in rounds),
        "min_spread_sec": min(spreads),
        "max_spread_sec": max(spreads),
        "mean_spread_sec": sum(spreads) / len(spreads),
        "wall_sec": sum(r[-1] for r in rounds),
        "busy_sec": busy,
        "idle_sec": offered - busy,
    }


def summary() -> dict[str, dict[str, float]]:
    """Percentiles per step and `slot_sec`, summed across threads, so it exceeds wall time by the concurrency."""
    with _lock:
        snapshot = {k: list(v) for k, v in _durations.items()}

    out: dict[str, dict[str, float]] = {}
    for step, d in snapshot.items():
        if not d:
            continue
        pick = lambda p: d[min(int(p * len(d)), len(d) - 1)]  # noqa: E731
        out[step] = {
            "count": len(d),
            "slot_sec": sum(d),
            "mean_sec": sum(d) / len(d),
            "median_sec": pick(0.50),
            "p90_sec": pick(0.90),
            "p99_sec": pick(0.99),
            "max_sec": d[-1],
        }
    return out


def log_summary(label: str, total_wall_sec: float | None = None) -> None:
    """Log the whole breakdown as of now, under `label`: the numbers of timing_metrics.json in trainlog.txt."""
    steps = summary()
    if not steps:
        return
    h = lambda sec: sec / 3600.0  # noqa: E731

    head = f"Timing after {label}"
    phases = {name[len('phase.'):]: step['slot_sec']
              for name, step in steps.items() if name.startswith('phase.')}
    if total_wall_sec is not None:
        head += (f" — {h(total_wall_sec):.2f} h total, "
                 f"{h(total_wall_sec - sum(phases.values())):.2f} h outside "
                 f"any phase")
    logging.info(head)
    if phases:
        logging.info("  phases: %s", " | ".join(
            f"{name} {h(sec):.2f} h"
            for name, sec in sorted(phases.items(), key=lambda kv: -kv[1])))

    logging.info("  %-16s %7s %8s %9s %9s", "step", "count", "slot-h",
                 "median-s", "p99-s")
    for name, step in sorted(steps.items(), key=lambda kv: -kv[1]['slot_sec']):
        if name.startswith('phase.'):
            continue
        logging.info("  %-16s %7d %8.2f %9.3f %9.3f", name, step['count'],
                     h(step['slot_sec']), step['median_sec'], step['p99_sec'])

    balance = worker_balance()
    if balance:
        logging.info(
            "  bench workers: %d over %d round(s); load spread min %.0f s / "
            "mean %.0f s / max %.0f s; %.2f h idle of %.2f h offered",
            balance['workers'], balance['rounds'], balance['min_spread_sec'],
            balance['mean_spread_sec'], balance['max_spread_sec'],
            h(balance['idle_sec']), h(balance['idle_sec'] + balance['busy_sec']),
        )


def reset() -> None:
    """Drop everything recorded so far (used by tests)."""
    with _lock:
        _durations.clear()
        _worker_loads.clear()
