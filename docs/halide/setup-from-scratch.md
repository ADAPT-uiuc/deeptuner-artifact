# Setting up DeepTuner from scratch

This sets up everything needed to train and evaluate Halide cost models with
DeepTuner (this repository).

**The stack:**
- LLVM 14.0.6 with clang;
- libtorch 2.13.0 (CPU build);
- the libtorch branch of Halide (Halide 16);
- halide-data's random-pipeline generator and benchmark scripts;
- DeepTuner in a Python 3.11 to 3.13 venv.

These versions match the build on `<host>`, where the paper's runs
were done.

One command builds the stack ("The build command" below). Sections 1 to 7
explain what it does, step by step; they are not a second way to build it.

## Directories

The stack has two parts:

| Variable | Holds | Default |
|---|---|---|
| `HALIDE_STACK_SHARED` | what is built once: LLVM, libtorch, the Python venv, ninja | `${DEEPTUNER_DATA}/build/halide` |
| `HALIDE_STACK_HOST` | what is built on each host: Halide, halide-data, `env.sh`, `BUILD_INFO.json` | `${DEEPTUNER_DATA}/build/<short host name>/halide` |

The configs look for Halide and halide-data under `HALIDE_STACK_HOST`. An
exported value wins over the default, for the build and for the runs. To keep
everything in one directory, as the commands in sections 1 to 7 are written:

```bash
export ROOT=$HOME/deeptuner        # any directory with ~60 GB free
mkdir -p $ROOT
export HALIDE_STACK_SHARED=$ROOT HALIDE_STACK_HOST=$ROOT
```

## Machine

- **CPU:** x86-64 with AVX2 for training. Evaluating the way the paper did
  also needs AVX-512.
- **Layout:** the paper's runs used 2 NUMA nodes of 28 cores each (112
  hardware threads), with one benchmark worker pinned to each node. Other
  layouts work, but their runtimes are not directly comparable (see
  "Differences that will remain" in `halide-farthest-sampling.md`).
- **Tools:**
  - `cmake` 3.22 or newer;
  - `git`, `curl`, `unzip`, `make`, `numactl` and `lscpu`;
  - `ninja`, or a `conda` to install it from;
  - `ccache`, optionally.

## What the host has to provide

The build cannot supply these:

- **A system `g++` with its C++ headers** (`libstdc++-<version>-dev`). The app
  generators are compiled against them. Where the newest GCC on the host has no
  headers, the command points clang at the newest one that has.
- **AVX-512**, for the app benchmarks.
- **Python 3.11 to 3.13 with `venv`** for the venv, for example
  `/usr/bin/python3.12`.
- **GCC 9 to 12**, to build LLVM (once).
- **Access to both repositories** of sections 4 and 5 over HTTPS. A clone that
  is already there at the pinned commit is used as it is.

## The build command

From this repository's root. Once, for the shared part (LLVM takes hours):

```bash
HALIDE_TOOLCHAIN=<prefix with GCC 9-12 as bin/gcc and bin/g++> \
HALIDE_PYTHON=/usr/bin/python3.12 \
HALIDE_CONDA=<conda executable> \
  python3 deeptuner/systems/halide/build.py --shared
```

It builds only the parts that are not finished, and refuses when all are.
`HALIDE_CONDA` is needed only to install ninja; `HALIDE_NINJA` names an
existing one instead. The venv does not exist yet at this point, so the command
is run as a file: any Python 3.8+ with PyYAML will do.

Then on each host:

```bash
PY=$HALIDE_STACK_SHARED/venv/bin/halide-py       # or the default directory above
$PY -m deeptuner.cli build halide [--jobs N] [--cpuset 0-7,16-23]
```

- It clones Halide and halide-data at the pinned commits, builds them and the
  15 apps' generators, sets the path lines of halide-data's two per-trial
  scripts, and writes `env.sh` and `BUILD_INFO.json`. It runs no benchmark.
- It then reads the result as a run and `app-eval` will, so a build they cannot
  use fails here. It ends by naming `env.sh` and `BUILD_INFO.json`.
- Run it again after any change: finished work is kept.
- `--jobs` (or `JOBS`) defaults to the CPUs the process may use; `--cpuset` (or
  `CPUSET`) pins the build.
- The scripts it runs are in `scripts/halide/stack/`.


## 1. LLVM 14.0.6 with clang

The command unpacks the release tarball under `$HALIDE_STACK_SHARED/src`, builds
in `build/llvm` there, and records the tarball's hash and the compiler. Keep the
build tree: each host's build record reads it. The original build used GCC 9.5;
GCC 13 or newer fails on LLVM 14's missing `<cstdint>` includes.

```bash
git clone --depth 1 --branch llvmorg-14.0.6 https://github.com/llvm/llvm-project.git $ROOT/llvm-project
cd $ROOT/llvm-project
cmake -G Ninja -S llvm -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$ROOT/llvm-install-v14 \
  -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD="X86;ARM" \
  -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_OPTIMIZED_TABLEGEN=ON
ninja -C build install
```

## 2. libtorch 2.13.0, CPU build, shared with dependencies

Get `libtorch-shared-with-deps-2.13.0+cpu.zip`, either from download.pytorch.org
or from `libtorch-install/` on the server. Then unzip it:

```bash
mkdir -p $ROOT/libtorch-install && cd $ROOT/libtorch-install
unzip libtorch-shared-with-deps-2.13.0+cpu.zip       # creates ./libtorch
cat libtorch/build-version                           # 2.13.0+cpu
```

## 3. An environment file

Every Halide build and every run needs this environment. The command writes it
to `$HALIDE_STACK_HOST/env.sh`, with a `bin/` in front of `PATH` that holds
`clang` wrappers, `cmake`, `numactl` and `lscpu`. Source it in every shell that
runs. By hand:

```bash
export PATH=$ROOT/llvm-install-v14/bin:$ROOT/halide-install-libtorch-mod/bin:$PATH
export LD_LIBRARY_PATH=$ROOT/llvm-install-v14/lib:$ROOT/halide-install-libtorch-mod/lib:$LD_LIBRARY_PATH
export LIBTORCH_ROOT=$ROOT/libtorch-install/libtorch
export HL_USE_LIBTORCH_COST_MODEL=1
export HL_COST_MODEL_TYPE=custom
```

## 4. Halide

Use branch `libtorch-add-custom0-network` of `chamikasudusinghe/Halide`. Its
tip is `f4ea758ad2`: the commit the FarthestSampling run used (`955fafdbb0`),
plus one commit that adds an input cache to RunGen and changes nothing in the
autoscheduler.

Don't use another branch or upstream Halide. This branch predates the upstream
fix `fa3d87cc4` ("Fix inverted may_subtile checks"), so the Adams2019 search
runs with subtiling off. A newer Halide would search a different space from
the one the paper's runs searched.

```bash
git clone -b libtorch-add-custom0-network https://github.com/chamikasudusinghe/Halide.git $ROOT/Halide
cd $ROOT/Halide && git checkout f4ea758ad2
source $ROOT/env.sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DHalide_TARGET=host -DLLVM_DIR=$ROOT/llvm-install-v14/lib/cmake/llvm \
  -DCMAKE_INSTALL_PREFIX=$ROOT/halide-install-libtorch-mod \
  -DWITH_TESTS=OFF -DWITH_TUTORIALS=OFF
ninja -C build install
ln -s libautoschedule_adams2019.so $ROOT/halide-install-libtorch-mod/lib/libauto_schedule.so
```

- **Check the configure step's output.** It must print `Using LIBTORCH_ROOT
  from environment`. If it doesn't, the autoscheduler is built without the
  libtorch cost model.
- **Tests and tutorials are off** only to save build time.

## 5. halide-data

Use branch `controlled_rng` of `chamikasudusinghe/halide-data`; ask the
owners for access if the clone is refused. Its Makefile and
`build_generator.sh` default to the owners' paths, so pass yours. Training
needs only the generator and its runtime:

```bash
git clone -b controlled_rng git@github.com:chamikasudusinghe/halide-data.git $ROOT/halide-data
cd $ROOT/halide-data && source $ROOT/env.sh
BIN=$ROOT/halide-data/build_x86_generator_deeptuner/random_pipeline/bin
make HALIDE_ROOT=$ROOT/Halide HALIDE_INSTALL_ROOT=$ROOT/halide-install-libtorch-mod \
  CXX=$ROOT/llvm-install-v14/bin/clang++ BLD_TOP=$ROOT/halide-data/build_x86_generator_deeptuner \
  $BIN/random_pipeline.generator $BIN/runtime.a
```

**Build the default generator.** This builds `random_pipeline_generator.cpp`.
Don't set `GENERATOR_SRC`: the other generators (`_old`, `_oldops`) are for
retraining the original Adams2019 model, not for DeepTuner's runs.

**For evaluation**, edit the owners' paths in the benchmark scripts. `app-eval`
refuses to run until both name this stack:

- **`run_benchapp_samples_topk.sh` and `run_benchapp_baseline.sh`** set
  `HALIDE_ROOT` and `HALIDE_INSTALL_ROOT` near the top. Set them to
  `$ROOT/Halide` and `$ROOT/halide-install-libtorch-mod`, written out in full.
- **The 15 apps' generators** are built by `run_benchapp_samples_topk.sh` on
  first use, in `$ROOT/Halide/apps/<app>/build`.

## 6. DeepTuner and its Python environment

The command makes `$HALIDE_STACK_SHARED/venv` from
`scripts/halide/stack/requirements-halide.txt`:
- torch 2.10.0+cpu, numpy 2.3.5 and pandas 3.0.1;
- matplotlib 3.10.8 and PyYAML 6.0.3.

It adds `venv/bin/halide-py`, which keeps libtorch off `LD_LIBRARY_PATH` for
Python, where it would otherwise break `import torch`. DeepTuner is run from
this checkout and is not installed into the venv.

## 7. Record the build

A run refuses to start without `$HALIDE_STACK_HOST/BUILD_INFO.json`: its hashes
and commits identify the measurements, and the trainer checks the generator and
the autoscheduler it is about to run against them. The command writes it last,
with the commits, the hashes of the generator and the autoscheduler, the
versions, the compilers and the build flags. To write it again without
rebuilding:

```bash
bash scripts/halide/stack/build_host.sh info     # both variables exported
```

Run the command after any rebuild.

## 8. Data for the runs

The trainer copies both inputs into each run's directory and checks them
against their manifests, so the originals are never written.

**The program pool** is the 5,000 programs, 2.2 MB, that the FarthestSampling
run and the seed sweep drew from. It is in the source branch as
`reproducing-asplos/data/topk_farthest_pool.json`. Put it, with its manifest,
under the data directory:

```bash
D=$DEEPTUNER_DATA/inputs/halide/pool_5000; mkdir -p $D
cp <source checkout>/reproducing-asplos/data/topk_farthest_pool.json $D/
python3 -c 'import hashlib,json,sys; d=sys.argv[1]; json.dump({"sha256": hashlib.sha256(open(d+"/topk_farthest_pool.json","rb").read()).hexdigest(), "programs": 5000}, open(d+"/MANIFEST.json","w"))' $D
```

- **Without it**, the trainer stops. A run that drew its own pool would pick
  from different programs, with a different stage embedding.

**The validation set** is 50 random programs, 1,235 samples. It is not in any
repository; copy it from `<host>`
(`<shared>/data/activetuner_halide/cpu1/run_2/val_data/`) to
`$DEEPTUNER_DATA/inputs/halide/val_50_cpu01/val_data/`, then write its
manifest:

```bash
cd $DEEPTUNER_DATA/inputs/halide/val_50_cpu01
(cd val_data && find . -type f | sed 's|^./||' | LC_ALL=C sort | xargs -d '\n' sha256sum) > SHA256SUMS
python3 -c 'import hashlib,json; json.dump({"tree_sha256": hashlib.sha256(open("SHA256SUMS","rb").read()).hexdigest(), "programs": 50, "samples": 1235}, open("MANIFEST.json","w"))'
```

- **Without it**, set `reuse_val_data: false`, and a fresh set is collected with
  the initial weights. Training is unaffected; validation numbers no longer
  compare with the paper's runs.

Two caches are optional and fill themselves: the pipeline-feature cache
(`NN_SAMPLES_SAVE_DIR`, which saves 5,000 feature dumps when the pool is first
read) and the benchmark input cache (`benchmark_input_cache`), both under
`$HALIDE_STACK_HOST`.

For evaluation, regenerate the `halideAdams2019` reference on your machine with
`app-eval halide --strategy halideAdams2019` (see
`halide-farthest-sampling.md`).

## Next

[`halide-farthest-sampling.md`](halide-farthest-sampling.md) covers the
FarthestSampling run and how to start and check it.
[`halide-comparison-strategies.md`](halide-comparison-strategies.md) covers
the random, naive and model-guided runs.
