# Reading `timing_metrics.json`

Every Halide training run writes `timing_metrics.json` into its run directory
(`pipeline.run_dir`, alongside `trainlog.txt` and `losses.json`) and rewrites
it at the end of every outer epoch. It is cumulative over the whole run, not
per epoch, so the copy on disk is always "the run so far" and the last write is
the run total. A run that dies mid-epoch leaves the previous epoch's reading
behind rather than nothing.

Everything in it is measured as it happens, by `deeptuner/halide/
step_timing.py`. Nothing is inferred from the log.
The source branch's `scripts/profile_halide_run.py` reconstructs roughly the same breakdown from
`trainlog.txt` timestamps and is the way to read a run that predates this file.

The same numbers are also logged, once after bootstrap and once at the end of
every epoch, so a run can be read while it is still going:

```
Timing after epoch 3 — 4.21 h total, 0.15 h outside any phase
  phases: data_collection 3.85 h | training 0.12 h | validation 0.08 h | bookkeeping 0.01 h
  step               count   slot-h  median-s     p99-s
  select.schedule     1420     6.82    17.300    20.300
  generator           1420     6.78    17.200    20.200
  ...
  bench workers: 2 over 2 round(s); load spread min 3 s / mean 106 s / max 210 s; 0.06 h idle of 1.44 h offered
```

`grep -A12 "^Timing after"` on `trainlog.txt` gives the run's whole timing
history, one block per epoch. The bootstrap block exists because bootstrap
plus epoch 0's collection is the longest stretch of a run with nothing
reported: the first `timing_metrics.json` write lands only at the end of
epoch 0.

## Two clocks, and why they differ

**Wall time** is elapsed time: the phases (`phase_sec`) are wall, and they add
up to the run.

**Slot time** is summed across threads. The generator searches run on a pool
of `num_cores // threads_per_generator`, the compiles on another, and the
benchmarks on one thread per benchmark worker, so a step that ran 8-wide for
an hour reports 8 slot-hours. Every entry under `step_timing` is slot time.

That is the point of having both. A phase whose slot time is far above its wall
time is parallel and is limited by how expensive each call is; one whose slot
time is close to its wall time is serial, and the fix is concurrency rather
than per-call cost.

## Top level

| key | meaning |
|---|---|
| `total_wall_sec` | Seconds from the top of `train_halide_model` (before the config is parsed and the pipeline is constructed) to this write. Includes startup, bootstrap and every epoch so far. |
| `phase_sec` | Wall seconds per outer-loop phase. See below. |
| `bench_cache_hits`, `bench_in_round_repeats`, `bench_cache_misses` | Counts, not seconds, keyed by corpus (`train` / `val`). See below. |
| `bench_counters_per_epoch` | The same three counters read once after bootstrap and once per epoch. |
| `step_timing` | Slot seconds and a distribution per step. See below. |
| `benchmark_worker_balance` | How evenly the parallel benchmark rounds split. Empty `{}` on a single-worker run. |

## `phase_sec`: where the wall clock went

The phases do not overlap.

| phase | covers | recorded in |
|---|---|---|
| `data_collection` | One round of collection, start to finish: program selection, schedule search, compile, benchmark, and the epoch-membership write. Includes both of bootstrap's rounds (val and train) and every `on_epoch_end` round. | `_collect` |
| `training` | `train_epoch`: all of its internal epochs, plus the round's pruning pass. | `train_epoch` |
| `validation` | `validate_epoch` plus `evaluate_train_ranking`: the val pass and the same metrics re-measured on the training corpus. | the outer loop |
| `bookkeeping` | `losses.json`, all three figures, the LR step, the snapshot, and the per-epoch bench-counter reading. | the outer loop |
| `dev_benchmark` | Top-1 app-benchmark evaluations of the snapshots (`dev_speedup.jsonl`). Only present when `dev_benchmark.enabled` is set. | `run_dev_benchmark` |
| `paused` | Time spent waiting for an operator's `CONTINUE` or `STOP` between rounds. Only present when `pause_between_rounds` is set; subtract it to compare against an unpaused run. | `wait_between_rounds` |

**What is in `total_wall_sec` but in no phase:** process startup and config
parsing; pipeline construction other than bootstrap (building the model, the
corpus walk, opening the DB, a resume's checkpoint restore); the
`sync_cost_model_with_system()` weight export at the top of every
`on_epoch_end`; and the `timing_metrics.json` write itself. On a real run that
residual is small, and a large one is worth investigating: subtract the
phases from `total_wall_sec` to see it.

## `step_timing`: where the phases went

Each step name maps to a record of every call:

| field | meaning |
|---|---|
| `count` | How many calls were made. |
| `slot_sec` | Total time across all of them, summed over threads. |
| `mean_sec`, `median_sec` | The typical call. A high median is a per-call cost to go after. |
| `p90_sec`, `p99_sec`, `max_sec` | The tail. A median near the mean with a huge `max` is a handful of pathological samples, not a systemic cost. |

### The steps

| step | what one call is |
|---|---|
| `phase.*` | The phases above, recorded through the same mechanism so they can be compared with the steps directly. These are wall, not slot. |
| `generator` | One `random_pipeline.generator` subprocess. Covers both jobs it does: a cost-model-guided schedule search, and a pipeline-features-only dump for program embedding (`build(mode="nearestNeighbor")`). The two are not separated here. |
| `clang` | One compile+link of a `bench` binary (RunGenMain.o is precompiled once at startup and is not in this). |
| `bench` | One `bench` subprocess, end to end, including the `timeout` wrapper and any `numactl`/`taskset` prefix. A benchmark that had to be retried without the input cache counts as two calls, since two processes ran. |
| `bench.measure` | The part of a `bench` call that was RunGen timing the pipeline. |
| `bench.setup` | The rest of that same call. |
| `feat_to_sample` | One `adams2019_featurization_to_sample` call, which joins the featurization with the measured runtime to produce the `.sample` training reads. |
| `select.program` | One `ProgramSelector.select()`: one call per round, choosing the whole round's programs. |
| `select.schedule` | One `ScheduleSelector.select()`: one call per schedule wanted, run on the search pool. |

### Two nestings, so do not add the steps up

`select.schedule` **contains** the `generator` call it makes: searching for a
Halide schedule *is* running the generator. Subtract to get the selector's own
policy cost, which is normally near zero. It is measured
separately because, if it is not near zero, a selector is doing something expensive in
Python on the critical path.

`select.program` likewise contains `generator` time for any embedding-based
selector (topk-farthest, coverage, stage-novelty), because embedding a program
it has not seen means dumping its pipeline features through the generator.

### `bench.measure` vs `bench.setup`

RunGen's own output line reports the best iteration it saw and the total
iteration count across samples, so `measure = best_sec_per_iter x iterations`
and `setup = wall - measure`. `setup` is everything else the process did:
`exec` and dynamic linking, filling or loading the ~166 MB of input buffers,
the bounds query, output allocation, teardown.

Read them as bounds in one direction. `best_sec_per_iter` is the *best*
iteration, not the mean, so `bench.measure` is a lower bound on measurement
time and `bench.setup` is an upper bound on overhead.

`bench.setup` includes filling the input buffers **only when the run is not
using the benchmark input cache** (`cache_input_estimates`). With the cache on,
that fill is exactly what has been subtracted, which makes
`bench.setup` the number to compare between the two arms of that experiment.
`bench.measure` should *not* move between arms: the cache holds the bytes the
fill would have produced, and these pipelines have value-dependent runtimes, so
a shifted `bench.measure` means the cache is not byte-identical and the labels
have moved.

A `bench` call whose stdout has no parsable benchmark line (a timeout, a crash
in the generated code) contributes to `bench` and to neither of these. So
`bench.measure.count` + failures = `bench.count`, and
`bench.measure.slot_sec` + `bench.setup.slot_sec` < `bench.slot_sec` by the
time those failures took.

## `benchmark_worker_balance`

Only populated when `halide.training.benchmark.workers` gives the run more than
one benchmark worker; a single-worker run has no load to balance and reports
`{}`. One reading per round of `_build_and_run_batch`.

Work is partitioned by a hash of the pipeline, not by a queue anyone drains, so
that every schedule of a given pipeline is always measured on the same worker
(see `_partition_by_pipeline` for why that matters more than balance does).
These numbers are what that choice costs.

| key | meaning |
|---|---|
| `rounds` | Multi-worker benchmark rounds recorded. |
| `workers` | Most workers any one round used. |
| `min_spread_sec` | Smallest gap, over all rounds, between the round's busiest and idlest worker. |
| `max_spread_sec` | Largest such gap: the worst round. |
| `mean_spread_sec` | The average gap. |
| `wall_sec` | Total benchmark-phase wall clock: each round's slowest worker, summed. The workers of a round all start together, so the round ends when the slowest one does. |
| `busy_sec` | Total worker-busy time, summed across workers and rounds. This is slot time. |
| `idle_sec` | Slot time the partition wasted: `sum over rounds of (workers x round wall) - busy`. |

`idle_sec / (wall_sec x workers)` is the fraction of the benchmark phase spent
with a worker holding cores it had no work for. Compare `busy_sec / workers`
against `wall_sec` for the same thing stated as "what the phase would have cost
if the split had been perfect".

One inaccuracy worth naming: a worker's busy time is measured around its whole
queue, starting when the thread pool hands it the queue. Pool scheduling is
microseconds against rounds that run for minutes.

## The bench counters (counts, not times)

These live in the same file because what a hit buys is exactly the compile and
benchmark time not spent. Keyed by corpus.

| key | meaning |
|---|---|
| `bench_cache_hits` | Samples whose schedule an earlier round already benchmarked. Reused from disk, trained on, cost no compile or benchmark this round, but still cost the schedule search that re-found them. |
| `bench_in_round_repeats` | Samples two searches in *one* round both landed on. Benchmarked once, counted every time. |
| `bench_cache_misses` | Samples actually compiled and benchmarked. |
| `bench_counters_per_epoch` | One entry per reading: `phase` (`bootstrap` or `epoch`), `epoch`, `cumulative` (the three counters at that point) and `delta` (since the previous reading). The totals above are this list's last `cumulative`; the list is what shows the trend. |

The three sum to the number of samples a round collected. A rising hit fraction
across epochs is the expected shape: it means the search keeps returning to
schedules the cost model already likes.

## What is not measured here

The `bench` process's internals are split two ways and no finer. Separating
input fill from the bounds query, from `exec`, from teardown would need timing
instrumentation inside RunGen itself: its `info()` lines carry no timestamps,
so nothing finer can be recovered from outside the process. The one distinction
available without patching Halide is the `cache_input_estimates` A/B described
above, which isolates the fill.

The source branch's `scripts/bench_overhead_probe.py` runs the same split against a single bench
binary under several input-fill strategies, which is the way to ask the
question without committing a whole training run to it.
