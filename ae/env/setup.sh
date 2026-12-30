#!/usr/bin/env bash
# Create the Python env and the two WACO toolchain envs under PREFIX.
# usage: ae/env/setup.sh PREFIX
#   PREFIX/deeptuner        python 3.8, torch 1.13.0 (CUDA 11), MinkowskiEngine 0.5.4 (built here), hnswlib_mod
#                           and deeptuner (editable, from this checkout)
#   PREFIX/deeptuner-tc     gcc 11.4.0 and python 3.8.19, which build WACO and compile its kernels
#   PREFIX/deeptuner-cmake  cmake 3.28.3
# Environment (optional):
#   TORCH_CUDA_ARCH_LIST  GPU architectures for MinkowskiEngine (default: read from nvidia-smi)
#   MAX_JOBS              parallel compile jobs for MinkowskiEngine (default: nproc, at most 8)
#   ME_SDIST              a local MinkowskiEngine-0.5.4.tar.gz, in place of the download
# A rerun keeps the envs and the MinkowskiEngine build it finds, and redoes the rest.
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
mkdir -p "$1"
prefix="$(cd "$1" && pwd)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
conda="${CONDA_EXE:-$(command -v conda || true)}"
[ -n "$conda" ] || { echo "conda not found: put it on PATH or set CONDA_EXE" >&2; exit 1; }

me_url=https://files.pythonhosted.org/packages/21/5c/c543c4bc5fbe73ac3e38465b3da4f24a61f7a4ac5baec867e582e94aa551/MinkowskiEngine-0.5.4.tar.gz
me_sha256=b1879c00d0b0b1d30ba622cce239886a7e3c78ee9da1064cdfe2f64c2ab15f94

arch="${TORCH_CUDA_ARCH_LIST:-}"
if [ -z "$arch" ]; then
    caps="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)" || {
        echo "cannot read the GPU's compute capability; set TORCH_CUDA_ARCH_LIST (e.g. 8.0)" >&2; exit 1; }
    arch="$(echo "$caps" | awk '{ print ($1 + 0 > 8.7) ? "8.6+PTX" : $1 }' | sort -u | paste -sd ';')"
fi
echo "GPU architectures for MinkowskiEngine: $arch"

step() { echo; echo "== $1 (+${SECONDS}s)"; }

for name in deeptuner deeptuner-tc deeptuner-cmake; do
    step "conda env $name"
    if [ -f "$prefix/$name/conda-meta/history" ]; then
        echo "kept the existing $prefix/$name"
    else
        "$conda" create -y -q -p "$prefix/$name" --file "$here/$name.explicit.txt"
    fi
done

env="$prefix/deeptuner"

export PATH="$env/bin:$PATH"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
export CC="$env/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$env/bin/x86_64-conda-linux-gnu-g++"
export LDSHARED="$CC -shared -pthread -L$env/lib -Wl,-rpath=$env/lib"
export LDCXXSHARED="$CXX -shared -pthread -L$env/lib -Wl,-rpath=$env/lib"

step "pip packages"
python -m pip install -q --no-deps -r "$here/requirements-pip.txt"

step "MinkowskiEngine 0.5.4"
if python -c 'import MinkowskiEngine' 2>/dev/null; then
    echo "kept the existing build (remove $env to rebuild for another GPU)"
else
    mkdir -p "$prefix/src"
    work="$(mktemp -d "$prefix/src/me.XXXXXX")"
    sdist="${ME_SDIST:-$work/MinkowskiEngine-0.5.4.tar.gz}"
    [ -n "${ME_SDIST:-}" ] || python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' "$me_url" "$sdist"
    echo "$me_sha256  $sdist" | sha256sum -c --quiet
    tar -xzf "$sdist" -C "$work"
    python "$here/patch_minkowski.py" "$work/MinkowskiEngine-0.5.4"
    jobs="$(nproc)"
    [ "$jobs" -le 8 ] || jobs=8
    log="$work/build.log"
    echo "compiling; log in $log"
    (
        cd "$work/MinkowskiEngine-0.5.4"
        CUDA_HOME="$env" TORCH_CUDA_ARCH_LIST="$arch" MAX_JOBS="${MAX_JOBS:-$jobs}" \
            python setup.py install --force_cuda --blas=openblas --blas_include_dirs="$env/include" \
            --single-version-externally-managed --record="$work/installed.txt"
    ) > "$log" 2>&1 || { tail -n 40 "$log" >&2; echo "MinkowskiEngine build failed: $log" >&2; exit 1; }
fi

step "hnswlib_mod"

rm -rf "$repo/deeptuner/systems/waco/hnswlib/build"
python -m pip install -q --no-deps --no-build-isolation -e "$repo/deeptuner/systems/waco/hnswlib"

step "deeptuner"
python -m pip install -q --no-deps --no-build-isolation -e "$repo"

step "versions"
python -m pip check || echo "(pip check reports the above)"
python - <<'PY'
import sys
import numpy, torch, MinkowskiEngine, hnswlib_mod, deeptuner
print("python", sys.version.split()[0])
print("torch", torch.__version__, "CUDA", torch.version.cuda)
print("numpy", numpy.__version__)
print("MinkowskiEngine", MinkowskiEngine.__version__)
print("hnswlib_mod", hnswlib_mod.__file__)
print("deeptuner", deeptuner.__file__)
PY
"$prefix/deeptuner-tc/bin/gcc" --version | sed -n 1p
"$prefix/deeptuner-tc/bin/python" --version
"$prefix/deeptuner-cmake/bin/cmake" --version | sed -n 1p
step "done; next: ae/env/build_waco.sh $prefix"
