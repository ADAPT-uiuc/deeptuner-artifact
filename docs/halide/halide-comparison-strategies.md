# Reproducing Halide results: the comparison strategies

The paper compares farthest sampling with three other ways of choosing
training programs: **random**, **naive** and **model-guided**. All four
train the same cost model from the same random initial weights, with the same
budget of 740 programs. They differ in how programs are chosen and, for naive,
in when they are collected. Random also differs in two training settings,
listed in its section.

Set up everything first with [`setup-from-scratch.md`](setup-from-scratch.md),
and read [`halide-farthest-sampling.md`](halide-farthest-sampling.md). This
file describes each strategy by how it differs from that run, and its config
by the changes to make to the farthest-sampling config.

## At a glance

| | Farthest sampling | Random | Naive | Model-guided |
|---|---|---|---|---|
| How programs are chosen | Stage novelty in a fixed 5,000-program pool, plus a few random picks | Fresh random draws from the generator | Fresh random draws from the generator | Farthest-point picks in the cost model's own program embedding, plus a few random picks |
| When programs are collected | 60 at bootstrap, then 20 per round | 60 at bootstrap, then 20 per round | All 740 at bootstrap | 60 at bootstrap, then 20 per round |
| Which model's searches make the schedules | The current model's, every round | The current model's, every round | Only the initial random model's | The current model's, every round |
| Program selector (bootstrap / later rounds) | `stage_novelty_random` / same | `random` / same | `top_up` / `identity` | `topkfarthest_random` / same |
| Uses the 5,000-program pool | yes | no | no | yes |
| Original run on `<host>` | `run_20260907_182245` | `run_20260901_005559` | `run_20260905_014525` | `run_20260908_224719` |
| halide-data label | `FarthestSampling` | `Random` | `Naive` | `ModelGuided` |

Random has its own file,
[`ae/configs/halide-DT-U.train.yaml`](../../ae/configs/halide-DT-U.train.yaml); naive and
model-guided have none here, so write them from the changes below.

All four runs have 35 rounds, retrain on all data collected so far after
every round, and validate on the same 50-program set. Each program gets the
same 32 dropout searches plus one plain beam search, whenever its schedules
are searched for.

## Random

Every round draws brand-new programs straight from halide-data's random-pipeline generator: 60 at
bootstrap, then 20 per round. Each draw picks a pipeline length of 3 to 18
stages at random, then samples the stages. It uses no pool and does not look
at what was picked before or at what the model has learned. Programs the
pruner has thrown out are skipped if drawn again, which almost never happens.

Everything else matches farthest sampling: the current model's searches
produce the schedules, and the model retrains on all the data so far.

**The validation set.** In the original runs this one came first, and was the
only one with `reuse_val_data: false`: at startup it collected 50 random
programs as the validation set, with the initial weights, and the other three
reused them. `ae/configs/halide-DT-U.train.yaml` sets `reuse_val_data: true`, so that
it validates on the same set as the other arm. To collect a new set instead,
set it to `false`; the set is then in that run's `val_data/`, and has to be
packaged (see `setup-from-scratch.md`) before later runs can reuse it.

**Config changes from the farthest-sampling config:**

```yaml
    SAMPLES_SAVE_DIR: training_data
halide:
  training:
    prune_grace_rounds: 2
    reuse_val_data: true           # the original run: false, see above
    model_selection_metric: pairwise_inversion_rate
    sampling:
      bootstrap:
        corpus: train
        program:
          selector: random
          num_programs: 60
        schedule:                  # unchanged
          ...
      train:
        program:
          selector: random
          num_programs: 20
        schedule:                  # unchanged
          ...
```

`prune_grace_rounds: 2` and `model_selection_metric: pairwise_inversion_rate`
are what the original run used. Both were changed for the later runs: to 5
rounds, and to choosing the best snapshot by Spearman correlation.

## Naive

Naive collects all 740
programs in the bootstrap round, with schedules from the **initial, untrained**
model's searches. It then trains for 35 rounds on that same fixed data set,
and never searches again.

The programs are fresh random draws, exactly as in random. The difference is
where the schedules come from: in the other three strategies, each round's
schedules come from the searches of the model trained so far, while in naive
all of them come from the initial model, before any training.

How the config achieves this:
- **Bootstrap** uses `top_up` with `num_programs: 740`. That count is a target
  size for the training corpus, not a batch size: it draws as many fresh random
  programs as the corpus is short of. On a fresh run that is all 740, which takes
  most of a day of generator time. In the source branch its other use was
  finishing a bootstrap that died part-way; here every run starts from an empty
  corpus of its own.
- **Later rounds** use `identity` for programs and `identity_schedule` for
  schedules. These replay what is already collected: every program in the
  training corpus, and every schedule already benchmarked for it. Each
  replayed schedule is recognised as already measured, so nothing is compiled
  or benchmarked again, and a round costs only its training time.
- **Pruning still applies.** A pipeline the pruner throws out is left out of
  every later replay.

**Config changes from the farthest-sampling config:**

```yaml
halide:
  training:
    sampling:
      bootstrap:
        corpus: train
        program:
          selector: top_up
          num_programs: 740
        schedule:                  # unchanged
          ...
      train:
        program:
          selector: identity
          num_programs: 740
        schedule:
          selector: identity_schedule
```

The `train` schedule block has only the selector line: the six search keys
come out, since nothing is searched.

## Model-guided

Model-guided uses the same 5,000-program pool as farthest sampling, and the
same split into far picks and random picks: 40 + 20 at bootstrap, then 18 + 2
per round. What changes is how "far" is measured:
- **Farthest sampling** compares programs stage by stage, using a PCA embedding
  of the stages' raw features that is fixed for the whole run.
- **Model-guided** compares whole programs, using the cost model's own program
  embedding. That is the part of the network that reads a pipeline's features
  before it sees any schedule. Each round's far picks are the programs farthest
  from everything picked so far in that embedding, re-computed with the current
  weights.

**Config changes from the farthest-sampling config:**

```yaml
halide:
  training:
    sampling:
      bootstrap:
        corpus: train
        program:
          selector: topkfarthest_random
          num_programs: 40
          num_random_programs: 20
          program_pool_size: 5000        # must equal train's
          max_redraws: 8
          max_stages: 20
          program_embedding: model
        schedule:                        # unchanged
          ...
      train:
        program:
          selector: topkfarthest_random
          num_programs: 18
          num_random_programs: 2
          program_pool_size: 5000        # must equal bootstrap's
          max_redraws: 8
          max_stages: 20
          program_embedding: model
        schedule:                        # unchanged
          ...
```

The three `stage_*` keys must come out. They belong to the stage-novelty
selector, and this one stops the run with an error when the first round
starts, before anything is collected.

**The pool file is shared.** This selector reads and writes the same
`topk_farthest_pool.json` in `log_dir` as farthest sampling. Copy
The trainer copies
`halide.paths.program_pool` there before the run, as for farthest sampling.

## Settings that apply to all three

- **Use the farthest-sampling config for everything else.** That includes the
  environment, the pruning keys, the learning-rate schedule, the benchmark
  workers, the `val` block and `log_dir`. Apart from the changes listed above,
  the three original configs match it exactly, except for two keys that came
  later:
  - **`benchmark_input_cache`** didn't exist when these runs were made. It
    affects only speed, so keep it.
  - **`python_seed`** didn't exist either: Python's `random` was unseeded in
    all three original runs. It decides which programs random and naive draw,
    and which programs the random arm of model-guided picks. These configs
    inherit `python_seed: 44` from the farthest-sampling config. Keep it, so
    all four strategies run with the same seed.
- **Each run has its own directory, database and corpora,** under its
  `halide.paths.output`. Run them one at a time: they share the Halide
  checkout.
- **Final weights:** `model_snapshots/entering_epoch_035/weights_torchscript.pt`
  in the run directory, as for farthest sampling.

## Running and benchmarking

Start each run as in
[`halide-farthest-sampling.md`](halide-farthest-sampling.md#running-it) with its
own config:

```bash
python -m deeptuner.cli train activelearn halide --program all --config ae/configs/halide-DT-U.train.yaml
```

Then benchmark its final weights with `app-eval` (see
[`halide-farthest-sampling.md`](halide-farthest-sampling.md#evaluating-on-the-15-apps)):

```bash
python -m deeptuner.cli app-eval halide \
  --weights <run directory>/logs/run_<timestamp>/model_snapshots/entering_epoch_035/weights_torchscript.pt \
  --name RandomRepro --trials 10 --db $DEEPTUNER_DATA/dbs/halide_apps.db --out <new directory>
```

Names are letters and digits.
