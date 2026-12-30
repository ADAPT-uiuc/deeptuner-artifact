# Plots and tables

```sh
python ae/plots/make.py --numbers NUMBERS.tsv [--figure-data DIR] [--out OUTDIR] [--systems a,b] [--strict]
```

`make.py` draws the paper's four data plots and writes its two result tables. It holds no plotted or tabulated
value: each one is read from `NUMBERS.tsv` or from a file in `DIR`.

- `NUMBERS.tsv`: the file `ae/compare.py` writes (`ae/out/MODE/numbers.tsv`, `ae/expected/numbers.tsv`).
  Tab-separated, columns `id value n ci95_lo ci95_hi filled where`; lines starting with `#` are comments.
- `DIR` (default `ae/expected/figures`): `values.tsv` and `tpugraphs_sweep.tsv`, described below.
- `OUTDIR` (default `ae/out/figures`): `<figure>.pdf` and `<figure>.png` for each figure drawn, `tables.md`, and
  `figures.json`, which records for each figure and for the tables its status, what was left out and why, and
  every input row read.
- `--systems`: only the figures, panels and table rows of these systems.

A figure, a panel or a table cell whose inputs are missing is left out and named in the output and in
`figures.json` (status `partial` or `skipped`); the exit status is 0, or 1 with `--strict`. A skipped figure's
files from an earlier run are removed from `OUTDIR`. A file that does not
follow its schema stops the run with status 2. Matplotlib (3.7.2 in the env's lock) draws with its own DejaVu
fonts and the Agg backend, so no display and no LaTeX are needed.

## Figure data

Both files are tab-separated with a header line; lines starting with `#` are comments. Every row has
- `source`: free text naming where the value came from;
- `evidence`: one of `measured`, `modelled`, `replay`, `estimated`, `paper`. It is kept with the value in
  `figures.json` and marks the tables' hours; it does not choose a mark's style. The marks are the paper's, fixed
  per figure: in the cost figure the baseline's collection hours are a hollow square with an italic label and
  DeepTuner-U's SDDMM collection hours a hollow diamond; the sweep's reference is a hollow square; every other
  mark is filled.

### `values.tsv`

Columns `id value evidence source`. Single values, with ids in the form `NUMBERS.tsv` uses
(`<system>.<arm>.<quantity>`). A value is read from `NUMBERS.tsv` when it is there and from `values.tsv`
otherwise. A value from `NUMBERS.tsv` counts as `measured` for WACO and Halide and as `replay` for TPUGraphs.

| id | used by |
|---|---|
| `waco-{spmm,sddmm}.baseline.labels` | `waco_rq1`: the full dataset's label count |
| `waco-{spmm,sddmm}.baseline.collect_h`, `.baseline.train_h` | `waco_rq3`: the baseline's collection and training hours |
| `waco-{spmm,sddmm}.DT-I.tune_h`, `.baseline.tune_h` | `waco_rq3`: tuning hours (`.DT-U.tune_h` is drawn when given) |
| `<system>.{DT-I,DT-U}.total_h`, `.hours_share_pct` | the tables' hours for a system whose `NUMBERS.tsv` rows lack them, such as SparseTIR's modelled hours |
| `waco-{spmm,sddmm}.{DT-I,DT-U}.e2e_h`, `.hours_share_pct` | the tables' hours for WACO as the paper counts them: collection, training and the test pass's tuning, and their share of the baseline's collection and training hours for the kernel's full dataset (`baseline.collect_h` plus `baseline.train_h`). Printed in place of `total_h`, the training run's wall time |
| `halide.{DT-I,DT-U}.e2e_h` | the tables' hours for Halide's run: collection, training and tuning the 15 apps. Printed in place of collection plus training |
| `halide.{DT-I,DT-U}.hours_share_pct`, `halide.baseline.e2e_h` | those hours' share of the hours the paper gives for developing the cost model on Halide's full dataset, and those hours |
| `tpugraphs.{DT-I,DT-U}.hours_share_pct`, `tpugraphs.baseline.collect_h` | TPUGraphs' training hours as a share of the machine time the paper estimates for collecting the tile dataset, and that time in hours |

### `tpugraphs_sweep.tsv`

Columns `selector k_explore k_exploit mini_epochs top10_err top10_speedup reading reference evidence source`.
- One row per sweep setting and selector: `selector` is `hnsw` or `greedy`, the three parameters are whole
  numbers, `top10_err` is the setting's Top-10 error on the test programs, and `top10_speedup` its Top-10
  speedup over the reference (the geomean, over the test programs, of the reference's best runtime among
  its 10 picks over the setting's).
- One row with `selector` `reference` for the model trained on the full dataset: its `top10_err` and its
  `top10_speedup` over itself; the three parameters may be empty.
- `reading` names how a setting's repeated runs were reduced to one row, and `reference` names the reference run
  the speedups are relative to. A file holds one reading and one reference: two rows for one setting and
  selector, or two values in either column, are refused.
- `top10_speedup` may be empty. `tpugraphs_ablation` then has its error panel only.

## What each figure reads

| Figure | From `NUMBERS.tsv` | From the figure data |
|---|---|---|
| `waco_rq1` | `waco-*.{DT-I,DT-U}.labels`, `.over_baseline.top10` | `waco-*.baseline.labels` |
| `waco_rq3` | `waco-*.DT-I.collect_h`, `.train_h`; `waco-*.DT-U.collect_h`, `.train_h` when present | `waco-*.baseline.collect_h`, `.train_h`, `.tune_h`; `waco-*.DT-I.tune_h` |
| `tpugraphs_ablation` | | `tpugraphs_sweep.tsv` |
| `tpugraphs_sensitivity` | | `tpugraphs_sweep.tsv` |

- `waco_rq1`: one panel per kernel. The baseline's mark is at 1, its speedup over itself. A label moves under
  its mark when another mark is in its way.
- `waco_rq3`: one marker shape per kernel. The grey bar spans the DeepTuner marks and the baseline's; the number
  over it is the baseline's hours divided by DT-I's, per kernel. Labels list SpMM then SDDMM, or the smallest and
  largest value when a group has more than two marks. A row where the baseline's hours equal DT-I's has one label
  ending in "both" and no bar. The x axis widens until every label fits.
- `tpugraphs_ablation`: a dot per setting that has both selectors' rows, greedy on x and HNSW on y; the square is
  the reference row.
- `tpugraphs_sensitivity`: a dot per row, grouped by one parameter's value in each panel; the bar is the group's
  mean, computed here; the dashed line is the reference row's error. A dot's sideways offset is a hash of its
  setting and carries no value.

Halide and SparseTIR have no figure.

## `tables.md`

Both tables have a row per system and arm (DT-I, DT-U) for every system with a value in `NUMBERS.tsv`.

| Table | Columns | Ids |
|---|---|---|
| Speedup, data and hours | System, Program, Arm, Speedup, Data, E2E, N, 95% interval, Filled | `over_baseline.top10` (with its `n`, `ci95_lo`, `ci95_hi`, `filled`), `share_pct`, `total_h` (or `collect_h` + `train_h`), `hours_share_pct` when present |
| Top-k speedups | System, Program, Arm, Top-1, Top-5, Top-10, N | `over_baseline.top{1,5,10}` with their intervals and `n` |

Hours whose evidence is not `measured` or `replay` are marked with it (`*modelled*`). Under each
table one line per system says what its numbers are: SparseTIR's runtimes are lookups in a recorded sweep unless
the run timed them, and TPUGraphs' are read from the released dataset.

## Kick-tires

```sh
python ae/lib/kick_tires.py [SYSTEM|all]
```

Runs `make.py --strict` on the package's recorded numbers (`ae/expected/numbers.tsv`, `ae/expected/figures/`)
and writes to `$AE_OUT/kick-tires/` (default `ae/out/kick-tires/`). It needs the repository and its env only: no
data download, no GPU, and no model is loaded.
