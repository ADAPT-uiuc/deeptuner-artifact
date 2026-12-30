"""Benchmark worker slots from the config: CPU lists and NUMA memory nodes, checked at startup; default one worker."""

from __future__ import annotations

import dataclasses
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


DEFAULT_THREADS_PER_BENCH = 32

NODE_SYSFS = Path("/sys/devices/system/node")


class BenchmarkTopologyError(RuntimeError):
    """A worker list this machine cannot honour. Raised at startup: an oversubscribed run would return noise."""


@dataclasses.dataclass(frozen=True)
class BenchmarkWorker:
    """One benchmark slot: which CPUs it runs on, whose memory it allocates."""

    index: int
    cpus_spec: str
    cpus: tuple[int, ...]
    mem_node: Optional[int] = None

    @property
    def pins_memory(self) -> bool:
        return self.mem_node is not None

    def describe(self) -> str:
        mem = "no membind" if self.mem_node is None else f"membind {self.mem_node}"
        return (f"worker {self.index}: {len(self.cpus)} cpus "
                f"({self.cpus_spec}), {mem}")


def parse_cpu_list(spec: str) -> List[int]:
    """Expand a taskset -c list, sorted and without duplicates: "0-6:2,9,12-14" -> [0,2,4,6,9,12,13,14]."""
    cpus: set[int] = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        stride = 1
        if ":" in part:
            part, stride_s = part.split(":", 1)
            stride = int(stride_s)
            if stride < 1:
                raise BenchmarkTopologyError(
                    f"cpu list {spec!r} has a non-positive stride")
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1, stride))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def format_cpu_list(cpus: List[int]) -> str:
    """CPUs in the comma/range form taskset and numactl both accept; no strides, which numactl does not document."""
    if not cpus:
        raise BenchmarkTopologyError("empty cpu list")
    ordered = sorted(set(cpus))
    parts: List[str] = []
    start = prev = ordered[0]
    for cpu in ordered[1:]:
        if cpu == prev + 1:
            prev = cpu
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = cpu
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


CPU_SYSFS = Path("/sys/devices/system/cpu")


def thread_siblings(cpu: int) -> List[int]:
    """The logical CPUs sharing a physical core with `cpu`, or [] if unknown."""
    try:
        return parse_cpu_list(
            (CPU_SYSFS / f"cpu{cpu}" / "topology"
             / "thread_siblings_list").read_text().strip())
    except (OSError, ValueError):
        return []


def physical_cores(cpus: Sequence[int]) -> List[Tuple[int, ...]]:
    """Group `cpus` into physical cores by sysfs sibling lists; a CPU with no reported siblings is its own core."""
    seen: Dict[Tuple[int, ...], None] = {}
    for cpu in sorted(set(cpus)):
        siblings = tuple(sorted(thread_siblings(cpu) or [cpu]))
        seen.setdefault(siblings, None)
    return list(seen)


def one_thread_per_core(cpus: Sequence[int]) -> List[int]:
    """One CPU per physical core within `cpus`: SMT siblings share L1, L2 and ports, which makes runtimes vary."""
    keep: List[int] = []
    taken: set[int] = set()
    for cpu in sorted(set(cpus)):
        if cpu in taken:
            continue
        keep.append(cpu)
        taken.update(thread_siblings(cpu) or [cpu])
    return keep


def threads_per_generated_bench(cfg: Dict[str, Any]) -> int:
    """The one thread count behind HL_NUM_THREADS, autoscheduler.parallelism and the training loss's parallelism."""
    return int(
        cfg.get('halide', {}).get('training', {}).get(
            'threads_per_generated_bench', DEFAULT_THREADS_PER_BENCH)
    )


def resolve_benchmark_workers(cfg: Dict[str, Any]) -> List[BenchmarkWorker]:
    """The config's worker list, unvalidated: `benchmark.workers` or the single `benchmark_cpu_list`, never both."""
    training = cfg.get('halide', {}).get('training', {})
    block = training.get('benchmark')
    legacy = training.get('benchmark_cpu_list')

    if block is not None and legacy is not None:
        raise BenchmarkTopologyError(
            "config sets both halide.training.benchmark and "
            "halide.training.benchmark_cpu_list. Keep one: the block is the "
            "multi-worker form, the flat key is the single-worker form."
        )

    if block is None:
        spec = str(legacy if legacy is not None
                   else f"0-{threads_per_generated_bench(cfg) - 1}")
        return [BenchmarkWorker(index=0, cpus_spec=spec,
                                cpus=tuple(parse_cpu_list(spec)),
                                mem_node=None)]

    if not isinstance(block, dict) or 'workers' not in block:
        raise BenchmarkTopologyError(
            "halide.training.benchmark must be a mapping with a 'workers' "
            "list, e.g. benchmark: {workers: [{cpus: '0-110:2', mem_node: 0}]}"
        )
    entries = block['workers']
    if not isinstance(entries, list) or not entries:
        raise BenchmarkTopologyError(
            "halide.training.benchmark.workers must be a non-empty list")

    workers: List[BenchmarkWorker] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or 'cpus' not in entry:
            raise BenchmarkTopologyError(
                f"benchmark worker {i} must be a mapping with a 'cpus' key; "
                f"got {entry!r}")
        unknown = set(entry) - {'cpus', 'mem_node'}
        if unknown:
            raise BenchmarkTopologyError(
                f"benchmark worker {i} has unknown keys {sorted(unknown)}; "
                f"only 'cpus' and 'mem_node' are understood")
        spec = str(entry['cpus'])
        mem_node = entry.get('mem_node')
        workers.append(BenchmarkWorker(
            index=i,
            cpus_spec=spec,
            cpus=tuple(parse_cpu_list(spec)),
            mem_node=None if mem_node is None else int(mem_node),
        ))
    return workers


def validate_benchmark_workers(workers: List[BenchmarkWorker],
                               cfg: Dict[str, Any]) -> None:
    """Raise unless each worker's CPUs and memory node exist, it is wide enough, and no two workers share a CPU."""
    threads = threads_per_generated_bench(cfg)
    online = set(os.sched_getaffinity(0))

    if any(w.pins_memory for w in workers) and shutil.which("numactl") is None:
        raise BenchmarkTopologyError(
            "a benchmark worker asks for mem_node but numactl is not on "
            "PATH. Install numactl, or drop mem_node and accept first-touch "
            "locality (which is not enforced and which numa balancing can "
            "undo mid-benchmark)."
        )

    for w in workers:
        missing = sorted(set(w.cpus) - online)
        if missing:
            raise BenchmarkTopologyError(
                f"{w.describe()} names cpus this process cannot run on: "
                f"{missing[:8]}{'...' if len(missing) > 8 else ''}. "
                f"Available: {len(online)} cpus."
            )
        if len(w.cpus) < threads:
            raise BenchmarkTopologyError(
                f"{w.describe()} has {len(w.cpus)} cpus but "
                f"threads_per_generated_bench is {threads}. The pipeline's "
                f"threads would oversubscribe and every runtime it produces "
                f"would be noise."
            )
        if w.mem_node is not None and not (NODE_SYSFS / f"node{w.mem_node}").is_dir():
            have = sorted(p.name for p in NODE_SYSFS.glob("node[0-9]*")) \
                if NODE_SYSFS.is_dir() else []
            raise BenchmarkTopologyError(
                f"{w.describe()} names a NUMA node this machine does not "
                f"have. Present: {have or 'none (no NUMA sysfs)'}"
            )

    for i, a in enumerate(workers):
        for b in workers[i + 1:]:
            shared = sorted(set(a.cpus) & set(b.cpus))
            if shared:
                raise BenchmarkTopologyError(
                    f"benchmark workers {a.index} and {b.index} share cpus "
                    f"{shared[:8]}{'...' if len(shared) > 8 else ''}. Two "
                    f"benchmarks on one core do not measure anything; this is "
                    f"almost always a typo in one of the cpu lists."
                )


def load_benchmark_workers(cfg: Dict[str, Any]) -> List[BenchmarkWorker]:
    workers = resolve_benchmark_workers(cfg)
    validate_benchmark_workers(workers, cfg)
    return workers


def pin_prefix(worker: Optional[BenchmarkWorker],
               cpu_list: Optional[str] = None,
               mem_node: Optional[int] = None) -> List[str]:
    """argv prefix: `taskset -c` as written, or numactl --membind with --physcpubind, which honours the CPU list."""
    if worker is not None:
        cpu_list = worker.cpus_spec if cpu_list is None else cpu_list
        mem_node = worker.mem_node if mem_node is None else mem_node
    if cpu_list is None:
        raise BenchmarkTopologyError("pin_prefix needs a worker or a cpu_list")

    if mem_node is None:
        return ["taskset", "-c", str(cpu_list)]
    return ["numactl",
            f"--physcpubind={format_cpu_list(parse_cpu_list(str(cpu_list)))}",
            f"--membind={int(mem_node)}",
            "--"]
