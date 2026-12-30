# DeepTuner: A Unified Framework for Building Autotuners with Learned Cost Models

This is the artifact of our ASPLOS 2027 paper. It contains the source code of DeepTuner with its four case studies
(WACO, SparseTIR, TPUGraphs, and Halide), the trained cost models, our recorded evaluation data, and the scripts that
reproduce the paper's main results (Tables 5 and 6, and Figures 4 to 7).

The code is at https://github.com/ADAPT-uiuc/deeptuner-artifact. The data is archived at
https://doi.org/10.5281/zenodo.25781421, and `ae/data/fetch.sh` downloads it.

**The trend to look for**: With 1.48% to 42.7% of each baseline's data, DeepTuner's models (DT-I) are 1.00× to 1.20×
as fast as the baselines at Top-10 (Table 5).

## System Requirements

**Software**
- x86-64 Linux with conda, `make`, `rsync`, `zstd`, and `curl` (tested on Ubuntu 24.04). No system compiler or CUDA
  toolkit is needed, since both come with the environments.
- Docker is optional. It runs the untimed modes on a machine without conda (`ae/env/README.md`).

**Hardware**
- The untimed modes (`kick-tires`, `quick`, and `quick-infer`) run on any x86-64 machine. An NVIDIA GPU with a
  driver for CUDA 11 or newer makes them faster.
- The timed modes (`full`, tier 2, and tier 3) report the speedups of the machine they run on. We recommend an
  otherwise idle machine close to ours:

| System | Needs | We used |
|---|---|---|
| WACO | a 64-core x86-64 CPU | 2 x Xeon Platinum 8358 |
| SparseTIR | an NVIDIA GPU that CUDA 11.6 supports | an A100 |
| TPUGraphs | an NVIDIA GPU, for training only | an A100 |
| Halide | 28 physical cores on one NUMA node, AVX-512 | 2 x Xeon Gold 6348 |

**Disk**
- 14 GB for the environments and 8 GB for the tier 1 data (71 GB with the training matrices, and 309 GB with
  tier 3's download).
- The timed modes add 11 GB for SparseTIR's stack, 8.5 GB for TPUGraphs' environment, and 60 GB for Halide's
  toolchain.

## Artifact Overview

### Scripts

| Command | What it reproduces | Time |
|---|---|---|
| `bash ae/tier1/run.sh all kick-tires` | Tables 5 and 6 and Figures 4 to 7, redrawn from our recorded numbers | seconds |
| `bash ae/tier1/run.sh SYSTEM quick` | the numbers of Tables 5 and 6, recomputed from our recorded evaluation data | 35 minutes for all systems on an A100 |
| `bash ae/tier1/run.sh SYSTEM quick-infer` | the same numbers, from the configurations that the trained models select on your machine and our recorded runtimes | as quick |
| `bash ae/tier1/run.sh SYSTEM full` | the same numbers, from test passes timed on your machine | 5.5 hours per WACO model, 4 to 11 hours per SparseTIR model, 2 to 5 minutes per TPUGraphs model, 3.8 hours for Halide |
| `bash ae/tier2/run.sh SYSTEM` | DT-I and DT-U, trained from scratch and evaluated next to the baseline | 1 to 2 days per WACO arm, up to a day per SparseTIR arm, 14 to 17 hours per TPUGraphs arm, 13 hours for Halide |
| `bash ae/tier3/run.sh SYSTEM` | the baselines, retrained on labels collected on your machine, and then tier 2 against them | months for WACO, several days for SparseTIR, about a month for Halide |

`SYSTEM` is `waco-spmm`, `waco-sddmm`, `sparsetir-spmm`, `sparsetir-sddmm`, `tpugraphs`, `halide`, or `all`.

### Case Studies

| System | Programs | Test inputs | Baseline | Where a label comes from |
|---|---|---|---|---|
| WACO | SpMM, SDDMM | 975 matrices | WACO's cost model, trained on the full collection | a kernel timed on the CPU |
| SparseTIR | SpMM, SDDMM | 715 matrices | the cost model trained on every recorded label | a recorded runtime, or a kernel timed on the GPU in the timed modes |
| TPUGraphs | the tile task | 676 programs | the GNN trained on every training configuration | the released dataset (nothing is measured) |
| Halide | image pipelines | 15 benchmark applications | Adams et al.'s cost model, retrained | a pipeline benchmarked on the CPU |

### Generated Tables and Figures

| File | Paper reference | Content |
|---|---|---|
| `tables.md` | Tables 5 and 6 | Top-10 speedup, data collected, and development hours; Top-1, Top-5, and Top-10 speedups |
| `waco_rq1.pdf` | Figure 4 | WACO's autotuning quality against the data collected |
| `waco_rq3.pdf` | Figure 5 | WACO's development cost per stage |
| `tpugraphs_ablation.pdf` | Figure 6 | Greedy Top-k against HNSW on TPUGraphs |
| `tpugraphs_sensitivity.pdf` | Figure 7 | the parameter sweep on TPUGraphs |
| `report.tsv` | | every result next to ours, with a verdict |
| `numbers.tsv` | | every result with N and its 95% bootstrap interval |

- **DT-I** is DeepTuner with its data acquisition strategy (HNSW retrieval for WACO, SparseTIR, and TPUGraphs, and
  farthest-point program selection for Halide). **DT-U** is DeepTuner with uniform sampling. The **baseline** is the
  model trained on the system's full dataset.
- **Top-k**: the model ranks the candidates, the first k that run correctly are timed, and the fastest one counts.
  Speedups are geomeans over the test inputs, relative to the baseline.
- In `tables.md`, a share marked *estimated* is relative to the time the paper gives for the system's full dataset.

## Step-by-Step Instructions to Reproduce Results

Run every command from the repository root.

### (Step 0) Set Up the Environments and the Data

```sh
git clone https://github.com/ADAPT-uiuc/deeptuner-artifact.git && cd deeptuner-artifact
bash ae/env/setup.sh $HOME/dt-env        # the environments, about 7 minutes
bash ae/env/check.sh $HOME/dt-env        # verifies them
conda activate $HOME/dt-env/deeptuner
bash ae/data/fetch.sh $HOME/dt-data      # downloads the data and verifies it (SHA-256)
export AE_DATA=$HOME/dt-data
```

`ae/env/README.md` lists the requirements, the measured setup times, and the Docker image for the untimed modes.

### (Step 1) Kick the Tires: Redraw the Tables and Figures

```sh
bash ae/tier1/run.sh all kick-tires
bash ae/tier1/run.sh tpugraphs quick
```

Both commands take seconds and need no GPU. The first one redraws the paper's result tables and figures from our
recorded numbers (`ae/expected/`) and writes them to `ae/out/kick-tires/` (`tables.md` and one PDF per figure). The
first two tables in `tables.md` should match Tables 5 and 6. Its third table gives Halide's speedups over both of its
references (`ae/README.md`, "Halide"). The second command recomputes TPUGraphs' numbers from our recorded data and
should report every result as `exact`.

### (Step 2) Quick Evaluation: Recompute the Numbers from Our Recorded Data

```sh
bash ae/tier1/run.sh all quick
```

It recomputes every number from our recorded evaluation data, and nothing is timed. For WACO and SparseTIR, the
trained models also rank each test matrix's candidates again. It takes about 35 minutes on an A100, and hours per
WACO or SparseTIR model on a CPU. Every result in `ae/out/quick/report.tsv` should be `exact`.

```sh
for s in waco-spmm waco-sddmm sparsetir-spmm sparsetir-sddmm; do bash ae/tier1/run.sh $s quick-infer; done
```

It computes the numbers from the configurations that the trained models select on your machine, with our recorded
runtime for each. We expect the results within 5% of ours. Halide has no such mode, since its search writes new
schedules. For TPUGraphs, `quick-infer` is its `full` mode and needs the setup of Step 3.

Each run writes `report.tsv`, `numbers.tsv`, the logs, and the redrawn tables and figures (`figures/`) to
`ae/out/MODE/`, with the new results in place of ours.

### (Step 3) Full Evaluation: Time the Trained Models on Your Machine

Each system needs its own setup, and `ae/README.md` gives the details.

```sh
# WACO: 5.5 hours per model on a 64-core CPU
NUMCORE=64 bash ae/env/build_waco.sh $HOME/dt-env    # set NUMCORE to the machine's physical cores
export WACO_HOME=$PWD/build/waco
bash ae/tier1/run.sh waco-spmm full
bash ae/tier1/run.sh waco-sddmm full

# SparseTIR: 4 to 11 hours per model on an NVIDIA GPU
bash ae/env/build_sparsetir.sh $HOME/sparsetir-stack
bash ae/env/check_sparsetir.sh $HOME/sparsetir-stack
export SPARSETIR_PYTHON=$HOME/sparsetir-stack/env/bin/python
bash ae/tier1/run.sh sparsetir-spmm full
bash ae/tier1/run.sh sparsetir-sddmm full

# TPUGraphs: 2 to 5 minutes per model, after preparing its environment and data (ae/README.md, "TPUGraphs")
bash ae/tier1/run.sh tpugraphs full

# Halide: 3.8 hours, after building its toolchain (ae/README.md, "Halide")
bash ae/tier1/run.sh halide full
```

- We expect speedups within 5% of ours for WACO's SpMM, SDDMM, and for Halide. A CPU unlike ours widens this
  variation.
- SparseTIR's speedups are those of your GPU, so they are printed next to ours.
- TPUGraphs measures nothing, and its tolerance is in `ae/systems.yaml`.
- An interrupted pass starts over when the command is run again, and a finished model is skipped.

### (Optional) Train DeepTuner from Scratch (Tier 2)

```sh
bash ae/data/fetch.sh $HOME/dt-data --train     # adds the training and validation matrices
bash ae/tier2/run.sh SYSTEM [--smoke]
```

It trains DT-I and then DT-U, measuring each label as it is selected (TPUGraphs reads it from the dataset), and
evaluates both next to the baseline. We compare the results within run-to-run tolerances (`ae/README.md`). Halide's
runs vary the most, and the authors of the Halide autoscheduler confirmed to us that some variation between runs is
expected. An interrupted WACO or SparseTIR run continues from its last finished round, and a Halide or TPUGraphs arm
starts over. Adding `--smoke` runs a few rounds on a few inputs, which shows that the tier works.

### (Optional) Retrain the Baselines (Tier 3)

```sh
bash ae/data/fetch.sh $HOME/dt-data --tier3 DIR     # the tier 3 download, from DIR when it is there
bash ae/tier3/run.sh SYSTEM [--smoke]
```

It first collects the full dataset's labels on your machine and trains the baseline on them, and then runs tier 2
against it. The script covers WACO and SparseTIR, and `ae/README.md` gives the steps for TPUGraphs and Halide. The
tier 3 download holds WACO's schedule files, and SparseTIR needs only the training matrices (`--train`).

### (Optional) Customize an Experiment

Each arm is a configuration file that sets the data acquisition strategy, the budgets (k_e and k_r), the mini-epochs
(m), and the stopping rule. These files are in `configs/` and `ae/configs/`. To add a new programming system,
implement the interfaces of the paper's Figure 2. See `FRAMEWORK.md` for the steps.

## Project Structure

```
ae/                 the artifact's scripts (ae/README.md is their reference)
  env/              the environments, WACO's kernels, SparseTIR's stack, TPUGraphs' environment, the Dockerfile
  data/             the data download
  tier1/ tier2/ tier3/   one script per tier
  lib/              the tiers' code
  configs/          each arm's configuration
  systems.yaml      the systems, their models, and their tolerances
  expected/         our recorded numbers
  plots/            the tables and figures
deeptuner/          the framework and the four case studies (FRAMEWORK.md)
configs/            TPUGraphs' configurations and Halide's smoke configuration
docs/               Halide and TPUGraphs guides
scripts/            WACO's host build and label import, Halide's toolchain, TPUGraphs' environment
systems/tpugraphs/  TPUGraphs' hnswlib fork and its data-slice script
```

## License

DeepTuner is released under the Apache License 2.0 (`LICENSE`). `NOTICE` lists the third-party code in this repository
and its licenses.
