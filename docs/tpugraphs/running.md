# TPUGraphs through the DeepTuner CLI

Nothing is compiled or run: a configuration's label is the runtime the dataset records, so results
are of evidence type `replay`. The rules and data preparation are in `README.md`.

## Setup

| Variable | Default | Holds |
|---|---|---|
| `TPUGRAPHS_DATA` | `$DEEPTUNER_DATA/inputs/tpugraphs` | prepared data, `tile/xla_dedup/{train,valid,test}` |
| `DEEPTUNER_RUNS` | `$DEEPTUNER_DATA/runs` | runs, under `tpugraphs/` |
| `TPUGRAPHS_PYTHON` | `$DEEPTUNER_DATA/build/tpugraphs/env/bin/python` | the environment's interpreter |

Training and evaluation run in the TPUGraphs environment, with the hnswlib fork built from
`systems/tpugraphs/hnswlib`.

## Commands

```sh
python -m deeptuner.cli train activelearn tpugraphs --config configs/tpugraphs_tile_hnsw_5_10_10.yaml --program tile
python -m deeptuner.cli eval tpugraphs --config configs/tpugraphs_tile_hnsw_5_10_10.yaml --pretrained <run>/final_model.pth
python -m deeptuner.cli score --db <output>/eval/<eval run>/execution.db     # recompute an eval from its rows
```

Configs: `hnsw_5_10_10` (DT-I), `hnsw_15_0_10` (DT-U, uniform picks), `all_5_10_1` (all data) and
`smoke`, which needs a slice: `python systems/tpugraphs/make_slice.py $TPUGRAPHS_DATA/tile/xla_dedup
$TPUGRAPHS_DATA/tile/smoke`.

Every value a run uses is in its config; `python -m deeptuner.tpugraphs.train` takes the same values
as flags and runs the same pipeline.

## A run's directory

A training run is `<output>/checkpoints/activelearn_training_<time>/` (`paths.output` of the config) and holds
`resolved_config.yaml`, `run_info.json` (code, dataset manifest, environment, GPU),
`training/round_<n>.json`, `selections/` (the picks of every round), `rounds/` (each round's
weights), `final_model.pth` (last round), `execution.db` (the run's row). Test error is computed
every round; the best checkpoint is chosen by validation loss.
