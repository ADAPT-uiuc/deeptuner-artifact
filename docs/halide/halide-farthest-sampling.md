# Reproducing Halide results: farthest sampling, 1.5% data

This trains Halide's Adams2019 cost model from random weights with
DeepTuner's stage-novelty program selection, using about 1.5% of the data
Adams et al. trained on. Set up everything first with
[`setup-from-scratch.md`](setup-from-scratch.md).

## What the run does

The run has 35 rounds (outer epochs). In each round it picks programs, has
Halide's beam search produce schedules for them under the current model,
benchmarks the schedules, and retrains the model on everything collected so
far.

| Setting | Bootstrap (round 0) | Each later round (1 to 34) |
|---|---|---|
| Program selector | `stage_novelty_random` | `stage_novelty_random` |
| Novelty picks (`num_programs`) | 40 | 18 |
| Random picks (`num_random_programs`) | 20 | 2 |
| Schedules per program | 32 explore (beam 1, `random_dropout` 1) + 1 exploit (beam 32, `random_dropout` 100, i.e. none) | same |
| Programs | 60 | 34 x 20 = 680 |

That makes 740 programs, about 1.5% of the 50,000 random pipelines (5 rounds
x 10,000) in Adams et al. 2019.

**The pool.** A fixed pool of 5,000 programs, drawn once from halide-data's
random-pipeline generator, kept in
`${DEEPTUNER_DATA}/inputs/halide/pool_5000/topk_farthest_pool.json`.
- **Embedding:** every stage of every pooled program is embedded by PCA, at
  99% variance (64 dimensions over 70,939 stages).
- **Novelty picks:** each takes the unpicked program whose stages are
  furthest from those of the programs already picked.
- **Random picks:** these come uniformly from the rest of the pool.
- **No refills:** the pool is never refilled and no program is picked twice.

The name `FarthestSampling` is historical: the selector is stage novelty,
not farthest-point sampling.

**Other settings:**
- **Training:** 10 internal epochs per round over all the data so far, using
  Adam at learning rate 1e-4. From round 15 the rate decays by 4% per round.
- **Seeds:** the cost model's torch seed is 1234.
- **Pruning:** the worst-inversion pruner is on, with a grace of 5 rounds and
  at most 10% of pipelines. Pruned pipelines are not picked again.
- **Validation:** a fixed set of 50 random programs (1,235 samples).
- **Target:** training uses `x86-64-linux-avx-avx2-f16c-fma-sse41`, with the
  autoscheduler's parallelism at 28.
- **Final weights:** `model_snapshots/entering_epoch_035/weights_torchscript.pt`
  in the loop's log directory (see "What a run leaves").

On `<host>`, with 2 benchmark workers of 28 cores each and the
benchmark input cache on, a run takes about 4.5 hours.

## The config

[`ae/configs/halide-DT-I.train.yaml`](../../ae/configs/halide-DT-I.train.yaml).
It is the config of the seed sweep below: the original run's config, plus
`python_seed` and the benchmark input cache.

- **Paths:** nothing to edit. `${HALIDE_ROOT}`, `${HALIDE_INSTALL_ROOT}`,
  `${HALIDE_DATA_ROOT}` and `${HALIDE_STACK_HOST}` default to the stack's
  layout under `${DEEPTUNER_DATA}`; export any of them to use another (see
  `setup-from-scratch.md`).
- **Relative paths** (`SAMPLES_SAVE_DIR`, `VAL_SAMPLES_SAVE_DIR`,
  `logging.log_dir`, `model_save_dir`) are inside the run's own directory. A
  path outside it is refused.
- **`halide.paths`** names what the trainer copies into the run directory (the
  program pool and the validation set), where runs go (`output`) and the
  stack's `BUILD_INFO.json`.
- **Seed:** `halide.training.python_seed`; 44 gave the best result so far. For
  another seed, copy the file and change it there. The command refuses
  `--seed`.
- **Unknown keys and selectors are refused**, and so are the framework's
  sampling and active-learning options: Halide's schedules come from its own
  search.

**Keep these exactly as in the file:**
- `TARGET`, `threads_per_generated_bench: 28`, `seed: 1234`, and the pruning
  keys;
- `lr_schedule`, `internal_epochs`, and everything under `schedule`;
- the stage-embedding keys (`stage_embedding`, `stage_pca_variance`,
  `stage_norm`, `max_stages`);
- the two `program_pool_size` values, which must be equal, because bootstrap
  and train share the pool file.

**Safe to change** (they affect only speed):
- **`num_cores` and `threads_per_generator`** size the generator thread pool.
- **`benchmark.workers`** sets where benchmarks run. Keep one worker per NUMA
  node, pinned to physical cores.
  The run checks that the lists exist, are wide enough and do not overlap; it
  does not check that a worker's CPUs are on its `mem_node` or that they are
  distinct physical cores. The lists above (`0-54:2`, `1-55:2`) fit a host
  whose CPU ids alternate between the two nodes. On a host that numbers one
  node's CPUs first, each of those workers would straddle both nodes and its
  runtimes would not be comparable; write block lists there instead, for
  example `0-27` on node 0 and `32-59` on node 1 of a 2 x 32-core host. Check
  with `numactl -H` and `lscpu -e=CPU,CORE,NODE`.
- **`benchmark_input_cache`:** delete it to fill benchmark inputs per
  benchmark, as the original run did. Benchmarks then take about 1.4 s
  longer each.

**Optional:** `dev_benchmark` measures top-1 speedup on the 15 apps after
every round. It only reads the snapshots, so it doesn't change what trains,
but it adds about 6 to 7 minutes per round:

```yaml
    dev_benchmark:
      enabled: true
      halide_data_dir: ${HALIDE_DATA_ROOT}
      strategy_name: FarthestSamplingRepro   # letters and digits only, no "_"
      every_n_epochs: 1
```

It needs the `halideAdams2019` trial-1 logs for all 15 apps in
`${HALIDE_DATA_ROOT}/results_benchapp_topk/` before the run starts: run
`bash run_pinned_topk_benchmark.sh - halideAdams2019 1` in halide-data first. Its worker
0 must name the same cores and node that `run_pinned_topk_benchmark.sh` uses.
`app-eval` moves its logs out of that directory, so make these with the script
itself, and move them away before an `app-eval` pass of `halideAdams2019`.

**Two things to know:**
- **Every run starts clean.** It has its own execution database, training and
  validation corpora and program-pool copy, so `reuse_old_data: false` only
  ever deletes inside the run's directory. A run cannot be resumed, and
  `resume_from` and `replay_run_id` are refused.
- **One run at a time per Halide checkout.** `HL_WEIGHTS_DIR` is a file
  inside the Halide checkout, which every round overwrites.

## Running it

From this repository's root, in the Python environment of
`setup-from-scratch.md`. Start it detached, so that logging out doesn't stop it.

```bash
export DEEPTUNER_DATA=<your data directory>
source $HALIDE_STACK_HOST/env.sh
setsid nohup $HALIDE_STACK_SHARED/venv/bin/halide-py -m deeptuner.cli train activelearn halide \
  --program all --config ae/configs/halide-DT-I.train.yaml > fs_pyseed44.out 2>&1 &
```

`configs/halide_smoke.yaml` is the same pipeline with 3 rounds and very small
counts: run it first to check the stack. Its numbers mean nothing.

## What a run leaves

The command prints the run directory,
`${DEEPTUNER_RUNS}/halide/farthest_sampling/<timestamp>/`
(`DEEPTUNER_RUNS` defaults to `${DEEPTUNER_DATA}/runs`):

| Path | What |
|---|---|
| `logs/run_<timestamp>/` | the loop's own directory: `trainlog.txt`, `val_metrics.jsonl`, `timing_metrics.json`, `model_snapshots/` |
| `execution.db` | every measurement of this run |
| `training_data/`, `val_data/` | the two corpora |
| `run_info.json`, `resolved_config.yaml` | code version, stack build, inputs by hash, selector classes |
| `al_run_stats.json`, `session.db` | written when the run ends; read by `records` |

`python -m deeptuner.cli records <run directory> --count programs --reference-labels N`
reports the run's rounds, hours and programs, and its share of a reference
collection of N programs. A reused validation set adds no labels to it.

**Check in the first minute** that `logs/run_<timestamp>/trainlog.txt` shows:

- `program selectors {'bootstrap': 'StageNoveltyRandomProgramSelector', 'train': 'StageNoveltyRandomProgramSelector', 'val': 'RandomProgramSelector'}`
- `Cost-model initialization seed: 1234`
- `reloaded 5000 pooled programs from .../topk_farthest_pool.json`. If it says
  `drew 5000 fresh programs` instead, the pool file is not in `log_dir`; the trainer copies it there from
  `halide.paths.program_pool`.
- `stage frame ready: 5000 programs, 70939 stages, 64 dimensions (pca)`,
  exactly. The frame depends only on the pool, so any other count means the
  pool or the embedding settings differ.
- `Running generator:` lines with
  `autoscheduler.parallelism=28 autoscheduler.beam_size=1 autoscheduler.random_dropout=1`.

**Every round** logs one line per selector call, for example:

```
epoch 1 (train, stages=pca/mean, dim=64): picked 18 novel + 2 random / 4940 available | novelty novel 4.588 (ratio 15.74), random 1.097 (ratio 3.76) vs pool 0.292 | ... | selected 80, 0% since pruned
```

- **The `available` count** should fall by 20 each round, less any pruned
  pipelines.
- **The novelty ratio** should stay well above 1.
- **Validation metrics** are in `val_metrics.jsonl`: Spearman, inversion rate
  and top-1 regret.
- **Timings** are in `timing_metrics.json`, explained in `timing-metrics.md`
  beside this file.

## Evaluating on the 15 apps

`app-eval` runs halide-data's `run_pinned_topk_benchmark.sh` as it is, once for
all 15 apps, stores every timing and prints Top-1, Top-5 and Top-10 against a
reference pass. It needs AVX-512, `numactl`, `cmake` and the stack's `clang++`,
so `source $HALIDE_STACK_HOST/env.sh` first. It needs no torch.

```bash
# The reference: Halide's shipped weights. Once per machine.
python -m deeptuner.cli app-eval halide --strategy halideAdams2019 --trials 10 \
  --db $DEEPTUNER_DATA/dbs/halide_apps.db --out <new directory>

# A run's final weights.
python -m deeptuner.cli app-eval halide \
  --weights <run directory>/logs/run_<timestamp>/model_snapshots/entering_epoch_035/weights_torchscript.pt \
  --name FarthestSamplingPySeed44 --trials 10 \
  --db $DEEPTUNER_DATA/dbs/halide_apps.db --out <new directory>

# The same tables again, from the stored rows alone.
python -m deeptuner.cli app-eval halide --recorded $DEEPTUNER_DATA/dbs/halide_apps.db \
  --reference halideAdams2019
```

`--strategy manual` benchmarks the apps' hand-written schedules (trial 1 only),
and `--trials 2` is a quick check of the whole path.

**The procedure is halide-data's.** The run is pinned to the first 28 CPUs of
NUMA node 0. Trial 1 searches with beam 32 and no dropout, trials 2 to N with
beam 1 and dropout seed = trial. Each trial is compiled once and timed 5 times,
and its value is the mean. Top-k is the smallest value of trials 1 to k. A
speedup is the reference's Top-k over the pass's Top-k, per app, then the
geomean over apps.

**What the command adds:**
- **Before a pass:** it checks the stack against `BUILD_INFO.json`, that both
  per-trial scripts name this stack (see `setup-from-scratch.md`, section 5) and
  that the loop still runs the 15 apps.
- **One name per pass.** A custom pass's mode is `customAdams2019<NAME><token>`.
  A fixed mode is refused while `results_benchapp_topk/` holds logs of it.
- **A copy of the weights** is benchmarked (`<out>/weights.pt`), and each log's
  weights checksum must match it.
- **Logs** end up in `<out>/logs` with `<out>/SHA256SUMS`.
- **`HL_*` variables** of your shell are dropped; the two that `env.sh` sets are
  set again.
- **Every geomean prints its N** and names the apps it lacks. halide-data's
  script skips a missing app silently. A budget smaller than k shows nothing at
  Top-k.
- **No ratio across machines or builds:** a pass whose host, stack or scripts
  differ from the reference's gets no speedup.

**Two things to know:**
- **The manual pass is not pinned in the same way.** halide-data's baseline
  script does not set `HL_NUM_THREADS`, so the hand-written schedules run with a
  thread pool the size of the whole machine on the 28 pinned cores. It also
  times 8 compiles of the schedule once each, not one compile 5 times.
- **Reused between passes:** the Halide runtime library and each app's
  generator, built by the first pass. Their hashes are stored, and a warning
  says when two compared passes differ. Delete them after rebuilding Halide.

## Seed-sweep results

Without `python_seed`, Python's `random` is unseeded. Two things then change
from run to run: the bootstrap's first pick, and which programs the random arm
draws. The table gives the original config rerun with four values of
`python_seed`.

These are the runs of the source branch, not of this repository. All are on `<host>`; the run directories are the
branch's own.

| Run | `python_seed` | Run directory | Top-1 | Top-5 | Top-10 |
|---|---|---|---|---|---|
| Original FarthestSampling | not set | `run_20260907_182245` | 0.855 | 0.910 | 0.902 |
| Seed 1234 | 1234 | `run_20261202_152757` | 0.727 | 0.840 | 0.833 |
| Seed 42 | 42 | `run_20261203_010653` | 0.691 | 0.795 | 0.801 |
| Seed 43 | 43 | `run_20261203_062122` | 0.729 | 0.798 | 0.797 |
| **Seed 44** | 44 | `run_20261203_113306` | **0.855** | **0.917** | **0.921** |
| For comparison: Adams2019 retrained in DeepTuner (E005) | | `run_20261001_151721` | 0.822 | 0.819 | 0.826 |

- **The numbers** are geomean speedups over Halide's shipped weights on the
  15 apps. Above 1 is faster than the shipped weights.
- **How they were measured:** each run was evaluated with `<N>` = 10 under
  `run_pinned_topk_benchmark.sh`, and each trial counts as the mean of its 5
  timings.
- **Per app:** the top-1 and top-10 values are in
  the source branch's
  `figures/fs_seed_sweep_speedups_vs_shipped.csv`.

What they show:

- **Results depend strongly on the seed.** Top-1 ranges from 0.69 to 0.86
  over the five runs, with the same code and config.
- **The original result is matched only by seed 44.** Seeds 1234, 42 and 43
  average 0.716 at top-1, against 0.855 for the original and for seed 44.
- **Single apps swing most.** `iir_blur` gets 1.63x at top-1 with seeds 42
  and 43, but 0.20x with seed 1234. `hist` is 0.17x with seeds 1234, 42 and
  43, and 0.81x with seed 44. `interpolate` is poor in every run (0.15 to 0.37x).

**Scaling up did not help.** Seed 44 was also run with twice the budget: a
10,000-program pool and 70 rounds, so 1,440 programs, about 2.9% of the data.
That run is `logs_pool10k/run_20261204_130938`, and its learning-rate decay
was 2% per round from round 30. It reached 0.669 at top-1 and 0.718 at
top-10, worse than the 35-round run.
- **Where it lost:** most of the loss was on four apps: `hist`, `harris`,
  `max_filter` and `depthwise_separable_conv`.
- **Validation misled:** its validation metrics were better than the
  35-round run's (Spearman 0.695 against 0.61), so they did not predict the
  app speedups.
- **Figures:** the loss and ranking curves of both runs are in the source
  branch's `figures/`,
  as `fs_pyseed44_ep35_vs_pool10k_ep70_*.png`.

## Differences that will remain

A reproduction matches the procedure, not the exact numbers.

| Source | Effect |
|---|---|
| Benchmark hardware | Runtimes are the training labels. A different CPU, core count or memory system gives different labels and so a different model. This is the largest difference on another machine. Keep `TARGET` and parallelism 28 regardless. |
| Number of benchmark workers | The paper's runs benchmarked on 2 workers at once, one per NUMA node. Runtimes from 1 worker, or from 3 or more, aren't directly comparable. |
| Benchmark noise | Even with the same `python_seed` and machine, timing noise changes the labels slightly. That changes the model, and through pruning, later picks. Runs of one seed differ; `ae/README.md` ("Halide") gives the range. |
| A regenerated validation set | Validation metrics no longer compare with the original run's. Training is unaffected. |
| A regenerated program pool | Different programs and a different PCA frame, so the novelty picks differ from the original run's. |
| torch version | The pinned torch 2.10.0+cpu may initialise the starting weights differently from the original run's. Probably no effect, but not checked. |

**Code changes since the original run** don't alter its behaviour, provided
the config doesn't turn on newer options:
- **Newer training options:** `reset_optimizer_each_round`,
  `train_on_accumulated: false`, `min_schedules_per_pipeline` and
  `holdout_hash_mod`. At their defaults they keep the old behaviour, so leave
  them out of the config.
- **Other changes:** the rest are timing instrumentation, the benchmark
  input cache, and selectors this run doesn't use.
