# DeepTuner framework

A framework for building autotuners whose cost models are learned. A system's programs, inputs and
configurations are described once as spaces; search, sampling, measurement caching and training
are shared. The cost model chooses which configurations get measured (active learning), and
collection and training can overlap.

Systems in this branch: **WACO** (SpMM, SDDMM; SpMV started), **SparseTIR** (SpMM, SDDMM), **Halide** (random
pipelines; `docs/halide/`) and **TPUGraphs** (the tile task; `docs/tpugraphs/`). The setup and commands below are
WACO's and SparseTIR's. The artifact's scripts for all four are described in `README.md` and
`ae/README.md`.

The Python package is `deeptuner`.

This file describes how the package is set up and run outside the artifact's scripts, how it is organised,
and what a system supplies to it.

## Packages

| Package | Holds |
|---|---|
| `core/` | the executor interface and the system registry |
| `spaces/` | the interfaces for programs, inputs and schedules |
| `models/` | the cost model: preprocessors, encoders, combiner, runtime predictor |
| `training/` | the training pipeline, the active-learning loop (`active_learning/`) and the selectors (`selectors/`) |
| `search/` | strategies that tune one input by timing schedules: random, beam, Monte Carlo, OpenTuner, model-guided |
| `evaluation/` | test passes, Top-k scoring, curves and rank metrics |
| `service/` | measuring on one host while training on another |
| `utils/` | config loading and checks, the measurement DB, the measurement context, run records |
| `waco/`, `sparsetir/`, `halide/`, `tpugraphs/` | the systems |
| `systems/waco/` | WACO's native code: TACO, the code generator, the HNSW library, the build script |
| `xyz/` | a template for a new system |

## Environment

Python 3.8, PyTorch 1.13, MinkowskiEngine 0.5.4 (built for the GPU's compute capability),
`hnswlib_mod` (vendored in `deeptuner/systems/waco/hnswlib`), PyYAML, numpy, pandas.
OpenTuner is optional: only the `autotune` command's OpenTuner strategy imports it (`pip install opentuner`).

```bash
pip install -e deeptuner/systems/waco/hnswlib   # hnswlib_mod
pip install -e .
```

Run from the repository root with these exported:

| Variable | Meaning | Default |
|---|---|---|
| `DEEPTUNER_DATA` | data root: `inputs/`, `dbs/`, `runs/` | none; required by every shipped config |
| `DEEPTUNER_RUNS` | outputs: trained models, schedules, run statistics | `${DEEPTUNER_DATA}/runs` |
| `WACO_HOME` | WACO native tree (TACO, binaries, HNSW library) | `deeptuner/systems/waco` |
| `DEEPTUNER_HOME` | this repository | derived from the package location |
| `DEEPTUNER_DB` | the measurement DB | `deeptuner/data/execution_results_<host>.db` |

Configs use `${VAR}` in paths and are expanded when loaded. An unset variable, an unknown key under
`training` or `active_learning`, or a value outside an option's set (for example `active_selector`)
is a `ConfigError`, not a silent default.

## Inputs expected under `${DEEPTUNER_DATA}/inputs`

```
waco/dataset/                 SuiteSparse matrices as .csr (WACO's format)
waco/training_data/           train.txt, validation.txt, test.txt, total.txt and their statistics
waco/training_data_full/      splits for the full-dataset reference model
waco/search_spaces/           predefined candidate pools, one schedule per line
waco/precollected/            precollected SpMM timings (CSV) for the full-dataset reference
sparsetir/training_data*/     SparseTIR splits and search spaces (SpMM, SDDMM)
sparsetir/examples/spmm/      SparseTIR runtime, test and baseline CSVs (the lookup executor's data)
sparsetir/sddmm/              SDDMM runtime and baseline CSVs
```

## WACO binaries

The WACO executables call TACO (`code_generator/taco/build/bin/taco`) to generate a kernel per
schedule, compile it with `gcc -march=native`, and time it on the CPU. Their thread count is fixed
at compile time; `OMP_NUM_THREADS` does not change it. So the count must be given, and the
binaries are built on the host that times them:

```bash
python -m deeptuner.cli build waco --numcore 32 --platform CLASS
# or export WACO_NUMCORE=32 DEEPTUNER_PLATFORM=CLASS
```

`CLASS` is the host's platform class, a name you give it. Every timing's cache key carries the
class, and labels are reused only within it, so two hosts get the same class only when a host gate
has shown that their timings match. One CPU model is not enough.

The build writes `executables/BUILD_INFO.json` (host, platform class, NUMCORE, compiler, sha256 of
TACO and each binary). The executor refuses binaries built on another host. A failed TACO or kernel build fails
the command; there is no placeholder binary. Each run JITs `taco_kernel.*` into its working
directory, so concurrent runs need separate directories.

HNSW candidate search needs `hnswlib_mod`. Plain `hnswlib` scores by bare inner product, a
different selector; it is used only with `DEEPTUNER_ALLOW_PLAIN_HNSWLIB=1`.

Measurements are cached in an SQLite DB whose keys do not include the host. Use one fresh DB per
CPU, and never evaluate a model from cached results: run each test candidate fresh.

## What a system implements

| Piece | Interface | Methods to implement |
|---|---|---|
| Executor | `ProgramExecutor` (`core/executors.py`) | `build(program_path)`, `run(program_artifact, input_artifact, timeout_sec)` |
| Schedules | `ScheduleSpace` (`spaces/interfaces.py`) | `from_config`, `sample`, `neighbors`, `is_valid`, `encode_to_vector`, `encode_line`, `parse_schedule_string`, `materialize_schedule`, `manipulator` |
| Programs | `ProgramSpace` | `gen_program`, `list_programs` |
| Inputs | `InputFeeder` | `gen_input`, `list_inputs` |
| Schedule source | `ScheduleGenerator` | `gen_schedule`, `is_valid` |
| Cost model | `CostModel` (`models/cost_model.py`) | `_create_input_preprocessor`, `_create_schedule_preprocessor`, `_get_input_dim`, `_get_schedule_dim` |
| Pipeline | `ActiveLearningPipeline` (`training/active_learning/pipeline.py`) | the hooks under "The active-learning loop" |
| Trainer | `Trainer` (`training/pipeline.py`) | `train(cfg)`, the entry point of `deeptuner.cli train` |

- **Executor.** `run` returns an `ExecutionResult`: `success`, `runtime_ms`, `stdout`, `stderr`, `error`,
  `baseline_ms` (a reference timed in the same run), `cache_hit` and `cost`. `context` gives the measurement
  context of its timings. `prepare_execution`, `schedule_files_dir` and `parse_stdout_executions` are optional
  hooks.
- **Schedules.** A `Schedule` is an `id` and an `assignment` of a value to every parameter. `encode_line` and
  `parse_schedule_string` are inverses; the encoded line is the key a schedule is stored and deduplicated under.
  `encode_to_vector` gives the fixed-length vector the model and the HNSW index read. `manipulator` describes the
  space to OpenTuner.
- **Programs.** A system whose programs are drawn from a generator, as Halide's random pipelines are, also
  implements `ProgramGenerator` (`gen_program(n)`).
- **Cost model.** A preprocessor turns an input or a schedule into a tensor. `InputEncoderNN` and
  `ScheduleEncoderNN` embed them, `Combiner` joins the embeddings and `RuntimePredictor` scores the result.
  `ModelConfig` sets the layer sizes, dropout and embedding width. A program encoder is added by overriding
  `_create_program_preprocessor` and `_get_program_dim`. A system may supply its own networks, as WACO does for
  its input encoder.

## Registration

A system is registered under a name with its classes, either piece by piece (`registry.register_executor`,
`register_schedule_space_resolver`, ...) or at once with a `SystemDescriptor` and
`registry.register_system_full` (`core/registry.py`). `core/system_registration.py` calls each system's registrar
on import; a new system adds a `register_<system>_system()` function to `_SYSTEM_REGISTRARS` there.

```sh
python -m deeptuner.cli list-systems
```

## The active-learning loop

`ActiveLearningPipeline` runs the rounds; a system subclasses it and implements:

| Hook | Returns |
|---|---|
| `get_train_inputs()`, `get_val_inputs()` | the input paths labels are collected for |
| `get_schedule_space()` | the schedule space |
| `get_candidate_pool(epoch)` | the encoded schedules a round selects from |
| `get_input_embedding(input_path)` | the input's embedding, the query of an index search |
| `execute_schedule(input_name, input_path, schedule_str, ...)` | `(runtime_ms, reference_ms)` for one schedule |
| `load_training_data()`, `create_model()`, `train_epoch(epoch)`, `validate_epoch(epoch)` | the training side |

Optional: `execute_schedules` (several schedules of one input in one call), `get_candidate_selector`,
`is_schedule_valid_for_input`, `compute_quality` (default: the geomean speedup over the reference).

A round, called an epoch in the configs:

1. **Pool.** `get_candidate_pool` gives the round's candidates. `active_pool_mode` is `fixed` (drawn once) or
   `resample` (drawn every round).
2. **Selection.** Round 0 picks at random. Later rounds ask the selector named by `active_selector` for
   `active_topk_per_matrix` schedules per input, and add random picks in the ratio
   `active_exploration_hnsw : active_exploration_random`.
3. **Measurement.** A pick the measurement DB already holds under the same context is served from it (a cache
   hit); the others are executed. Every label a run uses is recorded in the run's session DB.
4. **Training.** `active_mini_epochs` passes over the labels collected so far (`active_window_size` limits them
   to recent rounds).
5. **Validation and stopping.** The validation inputs are measured the same way. A run stops at `num_epochs`, on
   the validation loss (`patience`, `min_delta`) or on the validation speedup (`active_use_speedup_stopping`,
   `active_early_stop_patience`).

With `active_pipeline: true` a round's measurement runs in a background thread while the model trains on the
earlier rounds' labels. Each round is checkpointed under `<run>/resume/`, and `--resume RUN_DIR` continues an
interrupted run.

### Selectors

| `active_selector` | Picks |
|---|---|
| `hnsw` | nearest neighbours of the input in an HNSW index over the pool's schedule embeddings, scored by the model (`hnswlib_mod`) |
| `greedy` | the lowest predicted runtimes after scoring the whole pool |
| `thompson` | the lowest mean prediction over `active_thompson_passes` passes with dropout on |
| `farthest` | schedules spread farthest apart in the schedule embedding |
| `random` | uniform draws |

A selector subclasses `CandidateSelector` (`training/selectors/base.py`): `build_index` once a round, `select`
once per input. Two further kinds are in the same package: program selectors (`program.py`,
`register_program_selector`), for a system whose rounds choose programs, and per-input selectors
(`per_input.py`), for a system where every input has its own configuration set.

## Measurements and run records

- `utils/execution_db.py` is the measurement DB (SQLite). A record's key holds the system, program, input,
  schedule and the measurement context (`utils/measurement_context.py`): platform class, build, protocol and
  thread count. A label is reused only under an equal context.
- A run directory holds `resolved_config.yaml`, `run_info.json` (`utils/run_record.py`), the session DB, the
  round checkpoints and the final model.
- An unknown key under `training` or `active_learning`, or a value outside an option's set, is a `ConfigError`
  (`utils/config.py`).

## Adding a system

1. Copy `deeptuner/xyz/` and implement its classes: executor, schedule space, program space, cost model,
   training pipeline, trainer.
2. Register it in `core/system_registration.py`.
3. Add a config under `configs/`.
4. Run it:

```sh
python -m deeptuner.cli train activelearn <system> --config configs/<config>.yaml --program <program>
```

## Commands

`python -m deeptuner.cli --help` lists every command. The main ones:

| Command | Does |
|---|---|
| `list-systems` | lists the registered systems |
| `build <system>` | builds a system's native binaries |
| `train activelearn <system>` | collects labels and trains, round by round |
| `train pretrain <system>` | trains on collected labels |
| `eval <system>` | scores a model on test inputs |
| `curves`, `search-eval`, `score` | score a finished run's checkpoints; recompute a pass from its records |
| `records` | prints a finished run's rounds, hours, labels and shares |
| `db` | queries the measurement DB |

```bash
python -m deeptuner.cli list-systems
python -m deeptuner.cli train activelearn <system> --config <config>.yaml --program <program> --test
python -m deeptuner.cli db --help
```

SparseTIR's executor looks runtimes up in precollected CSVs. Its run times are modelled, not
measured; report measurement counts alongside any time it gives.
