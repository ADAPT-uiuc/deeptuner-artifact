# tpugraphs: active-learning cost models for TPUGraphs

In this guide, `data/` is `TPUGRAPHS_DATA` and `checkpoints/` is under the runs directory; `running.md` gives
their defaults and the DeepTuner CLI commands.

A PyTorch cost model for the [TPUGraphs](https://github.com/google-research-datasets/tpu_graphs)
**tile** dataset, trained with the active-learning pipeline (`deeptuner.training.ActiveLearningPipeline`).
Each epoch a selector (greedy, HNSW, ...) picks which configurations to train on instead of using every sample.

| Task | Train | Model | Pipeline |
|---|---|---|---|
| Tile | `train.py` | `cost_model.py` (GraphSAGE) | `training_pipeline.py` |

**Contents:** [1. Setup](#1-setup) | [2. Data](#2-data) | [3. Training by hand](#3-training-by-hand) |
[4. Evaluation](#4-evaluation) | [5. Files](#5-files) | [6. Known issues](#6-known-issues)

All commands assume your shell is in the **directory that contains the `deeptuner/` checkout**
(modules use package-relative imports and run as `python -m deeptuner.tpugraphs.<module>`).

---

## 1. Setup

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.4), torch-geometric 2.7.0, numpy 2.2, scipy, pandas,
matplotlib, PyYAML, tqdm. A CUDA GPU is needed for training (`--device cpu` works for tiny checks only).
`ae/env/build_tpugraphs.sh` builds this environment.

```bash
conda create -n tpugraphs python=3.10 && conda activate tpugraphs
pip install torch==2.5.1 torch-geometric==2.7.0 numpy scipy pandas matplotlib pyyaml tqdm
pip install -e systems/tpugraphs/hnswlib         # custom hnswlib fork (builds a C++ extension: needs g++ and Python headers)
python -c "import hnswlib"                        # sanity check
```

The fork adds `space_ip_layout.h`, an inner-product space over the model's 64-wide flat embedding;
everything else is upstream hnswlib.

## 2. Data

The dataset comes from Google's [tpu_graphs](https://github.com/google-research-datasets/tpu_graphs)
release (see the "Dataset" section of its README). The tile collection is a set of `.tar` archives at
`http://download.tensorflow.org/data/tpu_graphs/v0/`: `npz_tile_xla_{train,valid,test}.tar`. They unpack to
`npz/tile/xla/{train,valid,test}/*.npz`.

**The upstream `test` split cannot be used.** It is the Kaggle competition's hidden test set: file
names are hashes and `config_runtime` is all zeros (844 files). This code therefore never reads upstream
`test`. The dataset is re-split (below) so that the held-out test set is the upstream `valid` split, which
does have runtimes.

### 2.1 Download

```bash
cd deeptuner/tpugraphs/data
BASE=http://download.tensorflow.org/data/tpu_graphs/v0

# tile (about 190 MB: train 159 MB, valid 16 MB, test 16 MB), kept as-is in tile_upstream/
mkdir -p tile_upstream
for s in train valid test; do
  curl -L "$BASE/npz_tile_xla_$s.tar" -o "tile_upstream/npz_tile_xla_$s.tar"
  tar xf "tile_upstream/npz_tile_xla_$s.tar" -C tile_upstream
done
```

`data/` is git-ignored. Afterwards you should have `data/tile_upstream/npz/tile/xla/{train,valid,test}`.

### 2.2 Resplit, then deduplicate

```bash
python -m deeptuner.tpugraphs.split_tile_dataset --dry-run   # check inputs
python -m deeptuner.tpugraphs.split_tile_dataset             # -> data/tile/xla/{train,valid,test}
python -m deeptuner.tpugraphs.deduplicate_configs            # -> data/tile/xla_dedup/{train,valid,test}
```

**Resplit** (`split_tile_dataset.py`, file lists fixed in `tile_xla_split.json`, files copied unchanged):

| local split | files | taken from |
|---|---|---|
| `train` | 5033 | upstream `train` (the rest of it) |
| `valid` | 676 | upstream `train` (676 files, same size as test) |
| `test` | 676 | upstream `valid` (7 held-out program families) |

`valid` shares all of its 60 program families with `train`; `test` contains 7 families that appear in
neither. Upstream `train` (5709 files) is 5033 + 676.

**Deduplicate** (`deduplicate_configs.py`, runs on all three splits, takes several minutes): within each
program, configurations with identical `config_feat` are merged. Runtimes are first divided by
`config_runtime_normalizers`; each duplicate group then drops Tukey-fence outliers (groups of 4 or
more) and takes the mean of what is left, or the median when the group is still skewed (mean and median
differ by 0.5% or more and the skew exceeds 1.0). The output stores the normalized runtime with all
normalizers set to 1. Result: 11,990,823 -> 11,181,908 configs over 6385 programs (808,915 collapsed;
train 10,023,838 -> 9,428,873). `data/tile/xla_dedup` is what the code trains on.

### 2.3 Locations

Use a different location with `--train-dir/--val-dir/--test-dir`. The data scripts (`split_tile_dataset`,
`deduplicate_configs`) operate on `tpugraphs/data` by default (`--src-dir/--out-dir` where offered), so link
or move your data there first.

## 3. Training by hand

```bash
python -m deeptuner.tpugraphs.train --selector greedy --k-explore 10 --k-exploit 20 --mini-epochs 5 --seed 42
python -m deeptuner.tpugraphs.train --selector hnsw   --k-explore 5  --k-exploit 10 --mini-epochs 10 --seed 42
```

Selectors: `random ucb sa diversity all greedy exhaustive thompson farthest epsilon_greedy hnsw knn`; `--help` lists them.
`--resume-from` continues a run (weights + optimizer + epoch); `--pretrained` warm-starts weights only
(epoch restarts at 0). Run naming is `<selector>_<k_explore>_<k_exploit>_<mini_epochs>[_<repeat>]`,
e.g. `hnsw_5_10_10` = HNSW selector, K_explore 5, K_exploit 10, 10 mini-epochs.

Output: `checkpoints/activelearn_training_<timestamp>/` (checkpoints, `final_model.pth`,
`run_config.json`, `model_metadata.json`, `training_summary.txt`, `al_run_stats.json`). A full 500-epoch run
takes hours on one GPU.

## 4. Evaluation

```bash
# Evaluate a checkpoint on val+test (top-k error and speedups); --pretrained takes final_model.pth or checkpoint_epoch_N.pth
python -m deeptuner.tpugraphs.train --eval-only --pretrained <file>.pth --eval-csv out.csv
```

## 5. Files

| Path | Purpose |
|---|---|
| `train.py` | training entry point |
| `training_pipeline.py`, `pipeline_base.py` | the tile pipeline; shared logic in `pipeline_base.py` |
| `cost_model.py` | the model |
| `selection_records.py` | records which configs were selected |
| `split_tile_dataset.py` (+ `tile_xla_split.json`), `deduplicate_configs.py` | data preparation |
| `trainer.py`, `executor.py`, `program_space.py`, `schedule_space.py`, `log_utils.py` | adapters to the framework, logging |
| `systems/tpugraphs/hnswlib/` | vendored hnswlib fork |

## 6. Known issues

- Runs are not bit-reproducible: the selectors use GPU kernels and random sampling that are not fully
  deterministic, even with `--seed`.
- `final_model.pth` is the last epoch. Runs end by `early_stop_loss` (patience 20), so it is near but
  not necessarily at the best validation loss.
