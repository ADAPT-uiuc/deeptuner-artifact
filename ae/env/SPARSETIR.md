# The SparseTIR GPU stack

Timing SparseTIR kernels on your GPU needs SparseTIR, a fork of TVM, built with CUDA and LLVM. It
has an env of its own (Python 3.9, PyTorch 1.13.0, DGL 0.9.1, CUDA 11.6), separate from the envs of
`setup.sh`.

## Requirements

- Linux x86-64, `git`, `conda`, and network access to conda's channels, PyPI and GitHub.
- An NVIDIA GPU with compute capability 8.0 or 8.6 (A100, A40, RTX 30 series) and its driver. nvcc
  11.6 cannot compile for newer architectures (H100, L40, RTX 40 series: 8.9 and 9.0). The stack was
  checked on an A100 (8.0) with driver 570.211. Building needs no GPU.
- About 17 GB of disk on a local drive: the env 11 GB, conda's download cache 4.5 GB, the source and
  object files about 1 GB.
- Time: see below.

## Use a local disk

Put PREFIX, and conda's cache (`CONDA_PKGS_DIRS`), on a local disk. The env is about a hundred
thousand small files, and on network storage conda spends most of its time waiting on them. Measured
on one machine with 8 cores:

| Stage | Local disk | Network storage (NFS) |
|---|---|---|
| `env` | 7 min (downloads already cached) | 100 min, about 10 of them downloading |
| `source` (clone and submodules) | not measured | 19 min |
| `build` (8 jobs) | not measured | 28 min, object files on a local disk |
| `install`, `info` | not measured | under 3 min |
| `check_sparsetir.sh` | not measured | 2 min |

If PREFIX has to be on network storage, set `SPARSETIR_BUILD_DIR` to a local directory: the object
files go there and the two libraries are copied into PREFIX.

## The two commands

```sh
ae/env/build_sparsetir.sh PREFIX     # env, source, build, install, BUILD_INFO.json
ae/env/check_sparsetir.sh PREFIX     # builds one SDDMM kernel, checks its result, times it once
```

Then give the live executor the stack's interpreter:

```sh
export SPARSETIR_PYTHON=PREFIX/env/bin/python
```

The interpreter is run by its path, without activating the env: it puts `PREFIX/env/bin` (nvcc and
gcc) on `PATH` itself. The stack refers to PREFIX by absolute path, so build it where it will stay;
a copy elsewhere does not work.

The build runs in stages (`env source build install info`), and each can be run alone by naming it
after PREFIX. `MAX_JOBS` sets the compile jobs (default: the CPU count, at most 8). A rerun keeps the
env, the source tree and the object files it finds.

## BUILD_INFO.json

`PREFIX/BUILD_INFO.json` records the SparseTIR repository and commit, the compiler, the nvcc and
CUDA versions, LLVM and cmake, the sha256 of `libtvm.so` and `libtvm_runtime.so`, the versions of
Python, PyTorch, DGL, TVM, NumPy and SciPy, and every conda and pip package of the env.

## Docker

`Dockerfile.sparsetir` describes the same stack on an `nvidia/cuda` base. It has not been built.
