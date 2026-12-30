# DeepTuner artifact: reference

`README.md` at the repository root gives the steps. This file is the reference for each tier and system. Run every
command from the repository root.

## Setup

```sh
bash ae/env/setup.sh $HOME/dt-env        # the environments, about 7 minutes (ae/env/README.md)
bash ae/env/check.sh $HOME/dt-env
conda activate $HOME/dt-env/deeptuner
bash ae/data/fetch.sh $HOME/dt-data      # downloads and checks the data (SHA-256)
export AE_DATA=$HOME/dt-data
```

The timed modes (tier 1 `full`, tier 2, and tier 3) need one more setup per system:

```sh
# WACO: the kernels. Their thread count is fixed at build time, so set NUMCORE to the machine's physical cores
# (ours: 64).
NUMCORE=64 bash ae/env/build_waco.sh $HOME/dt-env
export WACO_HOME=$PWD/build/waco

# SparseTIR: its own stack (a TVM fork, CUDA 11.6, DGL) for an NVIDIA GPU (ours: an A100).
bash ae/env/build_sparsetir.sh $HOME/sparsetir-stack      # no GPU needed to build
bash ae/env/check_sparsetir.sh $HOME/sparsetir-stack      # runs one kernel on the GPU
export SPARSETIR_PYTHON=$HOME/sparsetir-stack/env/bin/python
```

Halide and TPUGraphs have their own setup ("Halide" and "TPUGraphs" below).

| Disk | |
|---|---|
| the environments | 14 GB |
| the tier 1 data | 8 GB |
| with the training matrices (`--train`) | 71 GB |
| with tier 3's download (`--tier3`) | 309 GB |
| SparseTIR's stack, TPUGraphs' environment, Halide's toolchain | 11 GB, 8.5 GB, 60 GB |

## Tier 1

```sh
bash ae/tier1/run.sh SYSTEM MODE
```

- `SYSTEM`: `waco-spmm`, `waco-sddmm`, `sparsetir-spmm`, `sparsetir-sddmm`, `tpugraphs`, `halide`, or `all`.
- `MODE`: `kick-tires`, `quick`, `quick-infer`, or `full`.

| Mode | What runs on your machine | Expected |
|---|---|---|
| `kick-tires` | The tables and figures are drawn from our recorded numbers (`ae/expected/`). It needs no data and no GPU. | `tables.md` matches Tables 5 and 6 |
| `quick` | Every number is recomputed from our recorded evaluation data. The WACO and SparseTIR models also rank each test matrix's candidates again. Nothing is timed. | every result `exact` |
| `quick-infer` | The models select configurations on your machine, and each one's runtime is our recorded one. Nothing is timed. | within 5% of ours |
| `full` | Each model's test pass is timed on your machine. | per system, below |

| System | `quick` | `quick-infer` | `full` | `full` needs |
|---|---|---|---|---|
| WACO | minutes per model on a GPU (1.5 hours per SpMM model on 8 CPU threads) | as `quick` | 5.5 hours per model; within 5% of ours | the WACO kernels, a 64-core x86-64 CPU |
| SparseTIR | minutes per model on a GPU (2.0 to 2.4 hours per SpMM model on 8 CPU threads) | the `quick` command | 4 to 5 hours per SpMM model and 5 to 11 per SDDMM model (estimated); your GPU's speedups, printed next to ours | the SparseTIR stack, an NVIDIA GPU |
| TPUGraphs | seconds | the `full` command | 2 to 5 minutes per model; within `eval.tolerance_pct` of `ae/systems.yaml` (0.016%) | its environment and data ("TPUGraphs") |
| Halide | seconds | none | 3.8 hours; within 5% of ours | its toolchain ("Halide") |

- **Outputs** go to `ae/out/MODE/` (or `$AE_OUT`): `report.tsv` (every result next to ours, with a verdict),
  `numbers.tsv` (every result with N and its 95% bootstrap interval), the logs of each system and model, and
  `figures/` (the tables and figures redrawn from the run).
- **Resuming.** A finished model is skipped when the command is run again. An interrupted pass starts over.
- **Timed modes.** Keep the machine idle. A speedup over the baseline needs the model's pass and the baseline's,
  both timed on the same machine. A CPU unlike ours (2 x Xeon Platinum 8358) widens WACO's variation.

### Reported numbers

| Name | Meaning |
|---|---|
| `over_baseline.top<k>` | the arm's Top-k speedup relative to the baseline's, geomean over the test inputs (Tables 5 and 6) |
| `labels`, `share_pct`, `fewer` | the labels a run collected, their share of the full dataset's (`reference` in `ae/systems.yaml`), and the full dataset's labels over the run's |
| `rounds`, `collect_h`, `train_h` | the run's rounds, and its hours of data collection and of training |
| `hit_rate_last_pct` | the cache hit rate in the run's last round |

Top-k: the model ranks the candidates, the first k that run correctly are timed, and the fastest one counts. A test
input where no candidate ran counts as 1.0.

## Tier 2

```sh
bash ae/data/fetch.sh $HOME/dt-data --train          # adds the training and validation matrices
bash ae/tier2/run.sh SYSTEM [--smoke]
```

It trains DT-I and then DT-U, measuring each label as it is selected, and evaluates both next to the baseline on
your machine. `--smoke` runs a few rounds on a few inputs. It shows that the tier works.

| System | Time | A label is | After an interruption | Compared with ours |
|---|---|---|---|---|
| WACO | 1 to 2 days per arm | a kernel timed on your CPU | continues from its last finished round | within the tolerances below |
| SparseTIR | up to a day per arm | a kernel built and timed on your GPU | continues from its last finished round | labels, shares, and rounds within the tolerances below; speedups printed next to ours |
| TPUGraphs | 14 to 17 hours per arm | read from the released dataset | the arm starts over | within `tier2_tolerance_pct` of `ae/systems.yaml`; rounds and hours are printed only |
| Halide | 13 hours | a pipeline benchmarked on your CPU | the arm starts over | printed next to ours |

Run-to-run tolerances for WACO and SparseTIR:

| Speedups | Shares | Labels | Rounds | Hours | Hit rate |
|---|---|---|---|---|---|
| 2.5% | 0.5 points | 10% | 1 | 10% | 2 points |

## Tier 3

```sh
bash ae/data/fetch.sh $HOME/dt-data --tier3 DIR      # WACO; implies --train
bash ae/tier3/run.sh SYSTEM [--smoke]
```

It collects the full dataset's labels on your machine, trains the baseline on them, and runs tier 2 against it. The
script covers WACO and SparseTIR. Each step continues where it stopped when the command is run again.

**WACO** (months on a 64-core machine). The tier 3 download (`tier3.tar.zst` and `tier3-matrices.tar.zst`) is taken
from `DIR` when it holds them and from the artifact's Zenodo record otherwise: one schedule file per training and
validation matrix (23,234 per kernel, up to 100 schedules each).

1. Time every schedule of each file on your CPU (`deeptuner.cli schedule-files measure`).
2. Export the timings as labels and import them (`schedule-files export`, `scripts/import_waco_labels.py db`).
   Labels of 1,000 ms or more are left out.
3. Train the baseline (`train pretrain`).
4. Score it on every test matrix, timed on your CPU.
5. Run tier 2 against it.

**SparseTIR** (the sweep takes about 36 hours for SpMM and 6 hours for SDDMM, estimated). It needs only the training
matrices (`--train`).

1. Build and time every configuration (324 for SpMM, 96 for SDDMM) on every training and validation matrix on your
   GPU (`deeptuner.cli sweep`).
2. Train the baseline on those labels.
3. Score it on every test matrix, timed on your GPU.
4. Run tier 2 against it.

TPUGraphs and Halide have no tier 3 script. See their sections.

## Halide

Test inputs are the 15 benchmark applications, 10 trials each. `tables.md` reports speedups over two references:
the retrained baseline (`over_retrained`, the paper's numbers) and the weights that Halide ships (`over_baseline`).

**Setup** (tier 1 `full` and tier 2). It needs 28 physical cores on one NUMA node, AVX-512, and 60 GB of disk.
LLVM is built from source once (2 to 3 hours). `docs/halide/setup-from-scratch.md` lists the host tools.

```sh
export HALIDE_STACK_SHARED=$HOME/halide-stack HALIDE_STACK_HOST=$HOME/halide-stack
HALIDE_TOOLCHAIN=<prefix with GCC 9-12> HALIDE_PYTHON=/usr/bin/python3.12 HALIDE_CONDA=$(which conda) \
  python3 deeptuner/systems/halide/build.py --shared
$HALIDE_STACK_SHARED/venv/bin/halide-py -m deeptuner.cli build halide
source $HALIDE_STACK_HOST/env.sh
```

Keep both variables exported and `env.sh` sourced in the shell that runs the tiers.

**Tier 1**

```sh
bash ae/tier1/run.sh halide quick      # seconds, no toolchain
bash ae/tier1/run.sh halide full       # 3.8 hours
```

- `quick` recomputes the tables from our recorded benchmark sessions. Every result should be `exact`.
- `full` benchmarks one session on your CPU: the shipped weights, the retrained baseline, DT-I, DT-U, and the shipped
  weights again. A pass takes about 45 minutes on 2 x Xeon Gold 6348. We expect speedups within 5% of ours
  (`apps.tolerance_pct` in `ae/systems.yaml`). Run it on an idle machine.
- Halide has no `quick-infer` mode.

**Tier 2**

```sh
bash ae/tier2/run.sh halide [--smoke]
```

- It trains DT-I and then DT-U with live benchmarking, and then benchmarks both with the shipped weights and the
  retrained baseline. The results are printed next to ours.
- Set the CPUs under `halide.training.benchmark.workers` in the arm's configuration (`ae/configs/`) to match
  `numactl -H`, one worker per NUMA node.
- A run cannot be resumed. `--smoke` runs 3 short rounds and 2 trials per application.

**Tier 3** retrains Adams et al.'s cost model from random weights with their 2019 code (five rounds, about a month).
The code is the branch `adams2019-artifact-dt` of `https://github.com/chamikasudusinghe/Halide` (commit `a3cab2c`).
Build it with LLVM 7.0.1 and GCC 9, and run `bash drive_training.sh` in `apps/random_pipeline`. The script's header
describes the run.

## TPUGraphs

The tile task of Google's `tpu_graphs` dataset. A label is a runtime read from the released dataset, so nothing is
compiled or run.

| Arm | Configuration | Per round and program |
|---|---|---|
| DT-I | `configs/tpugraphs_tile_hnsw_5_10_10.yaml` | 10 configurations retrieved with HNSW and 5 uniform ones |
| DT-U | `configs/tpugraphs_tile_hnsw_15_0_10.yaml` | 15 uniform ones |
| baseline | `configs/tpugraphs_tile_all_5_10_1.yaml` | every configuration |

| Name | Meaning |
|---|---|
| `topk_err.top<k>` | the best runtime among the model's k lowest-predicted configurations over the program's best runtime, minus 1; mean over the 676 test programs |
| `over_baseline.top<k>` | the baseline's best runtime among its k configurations over the arm's, geomean over the test programs |
| `labels`, `share_pct` | the distinct training configurations a run read, and their share of the 9,428,873 |
| `rounds`, `total_h` | the run's rounds and its training hours on a shared A100 |

Each arm is one run with seed 42. Its model is the round with the lowest validation Top-1 error.

**Environment** (tier 1 `full` and tier 2). It needs conda on `PATH` and `/usr/bin/g++`, and takes 8.5 GB.

```sh
bash ae/env/build_tpugraphs.sh $HOME/tpugraphs-env      # no GPU needed, 2 to 3 minutes
bash ae/env/check_tpugraphs.sh $HOME/tpugraphs-env
export TPUGRAPHS_PYTHON=$HOME/tpugraphs-env/env/bin/python
```

**Data** (tier 1 `full` and tier 2). The three tile archives from Google (190 MB), resplit and deduplicated (about
800 MB in all, 3 minutes on a local disk).

```sh
export TPUGRAPHS_DATA=$HOME/tpugraphs-data
mkdir -p $TPUGRAPHS_DATA/upstream
for s in train valid test; do
  curl -fL -o $TPUGRAPHS_DATA/upstream/npz_tile_xla_$s.tar \
    http://download.tensorflow.org/data/tpu_graphs/v0/npz_tile_xla_$s.tar
done
(cd $TPUGRAPHS_DATA/upstream && sha256sum -c - <<'SUMS'
a10487a99f33a1a64093507a02be1fe6006fc4480094d36549b00fbec87007d5  npz_tile_xla_test.tar
ef5c9b5a2e14ac5eb0c83e1f6421fe177e53fa72a65268ec58dcefa342fe25de  npz_tile_xla_train.tar
2a56dc731f59f6ffa7d312e8d07aa15307c136dd6bc3bb7bc04dc5fa6d526803  npz_tile_xla_valid.tar
SUMS
)
for s in train valid test; do tar xf $TPUGRAPHS_DATA/upstream/npz_tile_xla_$s.tar -C $TPUGRAPHS_DATA/upstream; done
$TPUGRAPHS_PYTHON -m deeptuner.tpugraphs.split_tile_dataset \
  --src-dir $TPUGRAPHS_DATA/upstream/npz/tile/xla --out-dir $TPUGRAPHS_DATA/tile/xla
$TPUGRAPHS_PYTHON -m deeptuner.tpugraphs.deduplicate_configs \
  --src-dir $TPUGRAPHS_DATA/tile/xla --out-dir $TPUGRAPHS_DATA/tile/xla_dedup
```

The result, `tile/xla_dedup/{train,valid,test}`, holds 5,033, 676, and 676 programs. The `test` split is upstream's
`valid`, since upstream's `test` has no runtimes.

**Tier 1**

```sh
bash ae/tier1/run.sh tpugraphs quick          # seconds; no GPU, no TPUGraphs environment, no dataset
bash ae/tier1/run.sh tpugraphs full           # 2 to 5 minutes per model on 4 CPU threads
bash ae/tier1/run.sh tpugraphs quick-infer    # the full command, compared within 5%
```

- `quick` recomputes each model's numbers from our recorded evaluation. Every result should be `exact`.
- `full` scores every validation and test configuration with each model. We expect the results within
  `eval.tolerance_pct` of `ae/systems.yaml`. On other hardware, near-tied predictions can order differently and
  land outside it. `quick-infer` applies the 5% rule to the same run.
- `export TPUGRAPHS_DEVICE=cpu` scores on the CPU. Keep `AE_OUT` on a local disk.

**Tier 2**

```sh
bash ae/tier2/run.sh tpugraphs [--smoke]
```

- It trains DT-I and then DT-U on a GPU (ours took 15.9 and 14.8 hours on a shared A100), and then scores the
  baseline and both arms on your machine.
- A run cannot be resumed. `--smoke` trains 2 rounds on 32 training, 8 validation, and 8 test programs on the CPU.

**Tier 3** has no script. To retrain the baseline (ours took 5.0 hours for 254 rounds on a shared A100):

```sh
export DEEPTUNER_RUNS=$HOME/tpugraphs-runs
$TPUGRAPHS_PYTHON -m deeptuner.cli train activelearn tpugraphs --config configs/tpugraphs_tile_all_5_10_1.yaml \
  --program tile
```

The sweep over 64 settings (Figures 6 and 7) is the same command with `selection.k_explore`, `selection.k_exploit`,
and `training.mini_epochs` edited. `docs/tpugraphs/README.md` describes the settings.
