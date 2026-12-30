# Environment

Creates the Python env and builds WACO's binaries on an x86-64 Linux machine.

## Requirements

- conda, `make`, `rsync`, `bash`; `git` is optional.
- An NVIDIA GPU with a driver for CUDA 11 or newer, and `nvidia-smi`.
- About 21 GB of disk for the envs and conda's package cache (the download is 6.5 GB).
- Network access to conda.anaconda.org, repo.anaconda.com, pypi.org and files.pythonhosted.org.
  No system compiler or CUDA toolkit is used: both come with the envs.

Tested on Ubuntu 24.04, conda 24.5.0, driver 570.211, A100 (compute capability 8.0),
Xeon Gold 6330. No other distribution or GPU has been tried.

## Commands

From the repository root, with any directory as `PREFIX`:

```sh
ae/env/setup.sh PREFIX          # the three envs, MinkowskiEngine, hnswlib_mod, deeptuner
ae/env/build_waco.sh PREFIX     # TACO, spmm, spmv, sddmm into build/waco
ae/env/check.sh PREFIX          # imports, versions, CPU and GPU convolution, registered systems

export PATH=PREFIX/deeptuner/bin:$PATH
export WACO_HOME=$PWD/build/waco
```

`build_waco.sh` reads `NUMCORE` (default `nproc`, which counts hardware threads), `WACO_HOME`
(default `build/waco`) and `DEEPTUNER_PLATFORM` (default: from the CPU model). `setup.sh` reads
`TORCH_CUDA_ARCH_LIST`, `MAX_JOBS` and `ME_SDIST` (a local copy of the MinkowskiEngine 0.5.4
source archive). A rerun of `setup.sh` keeps the envs and the MinkowskiEngine build it finds.

## Measured times

On the machine above, with an empty conda package cache and 8 compile jobs:

| Step | Time |
|---|---|
| `deeptuner` env (download and install) | 7 min 20 s |
| the two toolchain envs | 20 s |
| pip packages | 15 s |
| MinkowskiEngine | 2 min 50 s |
| `hnswlib_mod` and `deeptuner` | 30 s |
| `build_waco.sh`, NUMCORE 8 | 1 min 35 s |
| `check.sh` | 6 s |

The first row depends on the network. With the packages already cached, `setup.sh` takes 4 min 25 s.

## Docker

`Dockerfile` puts the same envs in an image, for tier 1's `kick-tires`, `quick` and `quick-infer` modes on a machine
without conda. The data stays outside the image. From the repository root:

```sh
docker build -f ae/env/Dockerfile -t deeptuner-ae .
docker run --rm --gpus all deeptuner-ae                     # ae/env/check.sh
docker run --rm --gpus all -v $AE_DATA:/data:ro -v $PWD/ae/out:/out deeptuner-ae ae/tier1/run.sh waco-spmm quick
```

The build took 29 minutes and the image is 24 GB (Docker 29.10, one A100).
`--gpus all` needs NVIDIA's container toolkit; without it the modes run on the CPU, slower. The files in `ae/out`
belong to root. TPUGraphs' `quick-infer` needs an env the image does not hold. Timed modes are run on the host.

## Known traps

- **GPU architecture.** MinkowskiEngine holds kernels only for the architectures it was built for.
  `setup.sh` reads them from `nvidia-smi`. Without a GPU on the build machine, set
  `TORCH_CUDA_ARCH_LIST` (`8.0` for an A100). After a change of GPU, remove `PREFIX/deeptuner`
  and rerun.
- **GPUs newer than compute capability 8.7.** The compiler here is CUDA 11.6, so the build asks
  for `8.6+PTX`. torch 1.13 itself predates these GPUs. Untested.
- **Linking on merged-`/usr` distributions.** The env's Python links extensions with
  `--sysroot=/`, which can fail with `cannot find /lib64/libpthread.so.0`. `setup.sh` sets the
  link commands itself; a manual `pip install -e` of `hnswlib_mod` may hit this.
- **`cusolverDn.h: No such file or directory`** when compiling against this torch means
  `libcusolver-dev` is missing. `deeptuner.explicit.txt` includes it.
- **MinkowskiEngine 0.5.4 does not compile unchanged** with this torch and CUDA.
  `patch_minkowski.py` makes the two changes.
- **The WACO binaries belong to one machine and one thread count.** They are compiled with
  `-march=native` and a fixed NUMCORE; `OMP_NUM_THREADS` does not change it. `hnswlib_mod` is also
  `-march=native` and is built inside the checkout, so machines with different CPUs need their own
  checkouts.
- **Licences.** The CUDA packages are under NVIDIA's CUDA EULA, and some packages come from
  Anaconda's channels, under Anaconda's terms.
- `pip check` reports `mkl-fft 1.3.8 requires mkl, which is not installed`. The import works.
- OpenTuner is not part of this env; the search strategies that need it do not run.

## Files

| File | What it pins |
|---|---|
| `deeptuner.explicit.txt` | every conda package of the Python env, by URL and md5 |
| `requirements-pip.txt` | the packages added with pip |
| `deeptuner-tc.explicit.txt` | gcc 11.4.0 and python 3.8.19, which compile WACO and its kernels |
| `deeptuner-cmake.explicit.txt` | cmake 3.28.3 |
| `patch_minkowski.py` | the two MinkowskiEngine source changes |
