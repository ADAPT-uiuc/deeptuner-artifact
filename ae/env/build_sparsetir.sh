#!/usr/bin/env bash
# Build the SparseTIR GPU stack under PREFIX: a conda env, and SparseTIR (a fork of TVM) from source with
# CUDA and LLVM. No GPU is needed to build.
# usage: ae/env/build_sparsetir.sh PREFIX [STAGE...]
#   PREFIX/env              python 3.9, PyTorch 1.13.0, DGL 0.9.1, CUDA 11.6 with nvcc, gcc 11.4.0, cmake 3.25,
#                           LLVM 13.0.0 (sparsetir.explicit.txt); env/bin/python is SPARSETIR_PYTHON
#   PREFIX/src/sparsetir    uwsampl/sparsetir at the pinned commit; build/ holds libtvm.so
#   PREFIX/BUILD_INFO.json  commit, compiler, CUDA and nvcc versions, sha256 of the libraries, packages
# Stages, all by default and in this order: env source build install info. A rerun keeps the env, the source
# tree and the compiled objects it finds.
# Environment (optional):
#   CONDA_EXE            the conda to use (default: conda on PATH)
#   CONDA_PKGS_DIRS      where conda keeps its downloads
#   MAX_JOBS             parallel compile jobs (default: nproc, at most 8)
#   SPARSETIR_BUILD_DIR  where object files go (default: PREFIX/src/sparsetir/build), for a local disk when
#                        PREFIX is on network storage; the two libraries are copied into PREFIX
#   SPARSETIR_REPO       a git URL or mirror to clone from
set -euo pipefail

[ $# -ge 1 ] || { echo "usage: $0 PREFIX [env|source|build|install|info]..." >&2; exit 2; }
mkdir -p "$1"
prefix="$(cd "$1" && pwd)"
shift
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stages=("$@")
[ ${#stages[@]} -gt 0 ] || stages=(env source build install info)

sparsetir_repo="${SPARSETIR_REPO:-https://github.com/uwsampl/sparsetir}"
sparsetir_commit=9b3f8436de7724a40899c82e7c42c40fc33e0285

env="$prefix/env"
src="$prefix/src/sparsetir"
build="$src/build"
objects="${SPARSETIR_BUILD_DIR:-$build}"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CPATH LIBRARY_PATH

in_env() {
    env -i HOME="${HOME:-/tmp}" PATH="$env/bin:/usr/bin:/bin" ${TMPDIR:+TMPDIR="$TMPDIR"} "$@"
}

stage_env() {
    local conda="${CONDA_EXE:-$(command -v conda || true)}"
    [ -n "$conda" ] || { echo "conda not found: put it on PATH or set CONDA_EXE" >&2; return 1; }
    if [ -f "$env/conda-meta/history" ]; then
        echo "kept the existing $env"
    else
        "$conda" create -y -q -p "$env" --file "$here/sparsetir.explicit.txt"
    fi
    "$env/bin/python" -m pip install -q --no-deps -r "$here/sparsetir-pip.txt"
}

stage_source() {
    command -v git >/dev/null || { echo "git not found: install it first" >&2; return 1; }
    if [ ! -d "$src/.git" ]; then
        git init -q "$src"
        git -C "$src" remote add origin "$sparsetir_repo"
    fi
    git -C "$src" cat-file -e "$sparsetir_commit^{commit}" 2>/dev/null ||
        git -C "$src" fetch -q --depth 1 origin "$sparsetir_commit"
    local force=()
    git -C "$src" rev-parse -q --verify HEAD >/dev/null || force=(-f)
    git -C "$src" checkout -q "${force[@]}" --detach "$sparsetir_commit"
    git -C "$src" submodule update -q --init --recursive --depth 1
    [ "$(git -C "$src" rev-parse HEAD)" = "$sparsetir_commit" ] || {
        echo "$src is not at $sparsetir_commit" >&2; return 1; }
}

stage_build() {
    [ -x "$env/bin/x86_64-conda-linux-gnu-g++" ] && [ -f "$src/CMakeLists.txt" ] || {
        echo "run the env and source stages first" >&2; return 1; }
    local stub="$env/lib/stubs/libcuda.so"
    [ -e "$stub" ] || { echo "no driver stub at $stub" >&2; return 1; }
    local jobs="${MAX_JOBS:-$(nproc)}"
    [ -n "${MAX_JOBS:-}" ] || [ "$jobs" -le 8 ] || jobs=8
    mkdir -p "$build" "$objects"
    objects="$(cd "$objects" && pwd)"
    cat > "$objects/config.cmake" <<CONFIG
set(USE_CUDA ON)
set(USE_CUBLAS ON)
set(USE_CUDNN ON)
set(USE_LLVM "$env/bin/llvm-config --ignore-libllvm --link-static")
set(HIDE_PRIVATE_SYMBOLS ON)
CONFIG
    local link="-L$env/lib -Wl,-rpath,$env/lib -Wl,-rpath-link,$env/lib"
    in_env "$env/bin/cmake" -S "$src" -B "$objects" \
        -DCMAKE_C_COMPILER="$env/bin/x86_64-conda-linux-gnu-gcc" \
        -DCMAKE_CXX_COMPILER="$env/bin/x86_64-conda-linux-gnu-g++" \
        -DCMAKE_PREFIX_PATH="$env" \
        -DCUDA_TOOLKIT_ROOT_DIR="$env" \
        -D_CUDA_CUDA_LIBRARY="$stub" \
        -DCMAKE_SKIP_BUILD_RPATH=ON \
        -DCMAKE_SHARED_LINKER_FLAGS="$link" \
        -DCMAKE_EXE_LINKER_FLAGS="$link"
    in_env "$env/bin/make" -C "$objects" -j "$jobs" tvm runtime
    [ "$objects" = "$build" ] || cp "$objects/libtvm.so" "$objects/libtvm_runtime.so" "$build/"
    [ -f "$build/libtvm.so" ] || { echo "no $build/libtvm.so" >&2; return 1; }
}

stage_install() {
    [ -f "$build/libtvm.so" ] || { echo "run the build stage first" >&2; return 1; }
    local site
    site="$("$env/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    cat > "$site/sparsetir_stack.pth" <<PTH
$src/python
import os, sys; os.environ["PATH"] = os.path.join(sys.prefix, "bin") + os.pathsep + os.environ.get("PATH", os.defpath); os.environ.setdefault("CUDA_HOME", sys.prefix)
PTH
    "$env/bin/python" -c 'import tvm, tvm.sparse; from tvm.contrib import nvcc; print("tvm", tvm.__version__, tvm.__file__)'
}

stage_info() {
    "$env/bin/python" - "$prefix" "$sparsetir_repo" <<'PY'
import glob, hashlib, json, os, subprocess, sys

prefix, repo = sys.argv[1:]
env, src = os.path.join(prefix, "env"), os.path.join(prefix, "src", "sparsetir")


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


import torch, dgl, tvm, numpy, scipy

packages = {}
for meta in glob.glob(os.path.join(env, "conda-meta", "*.json")):
    with open(meta) as f:
        p = json.load(f)
    packages[p["name"]] = f'{p["version"]} {p["build"]}'
info = {
    "sparsetir_repo": repo,
    "sparsetir_commit": run("git", "-C", src, "rev-parse", "HEAD"),
    "compiler": run(os.path.join(env, "bin", "x86_64-conda-linux-gnu-g++"), "--version").splitlines()[0],
    "nvcc": run(os.path.join(env, "bin", "nvcc"), "--version").splitlines()[-2:],
    "cuda": torch.version.cuda,
    "llvm": run(os.path.join(env, "bin", "llvm-config"), "--version"),
    "cmake": run(os.path.join(env, "bin", "cmake"), "--version").splitlines()[0],
    "libtvm_sha256": sha256(os.path.join(src, "build", "libtvm.so")),
    "libtvm_runtime_sha256": sha256(os.path.join(src, "build", "libtvm_runtime.so")),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "dgl": dgl.__version__,
    "tvm": tvm.__version__,
    "numpy": numpy.__version__,
    "scipy": scipy.__version__,
    "packages": dict(sorted(packages.items())),
    "pip_packages": run(sys.executable, "-m", "pip", "list", "--format=freeze").splitlines(),
}
with open(os.path.join(prefix, "BUILD_INFO.json"), "w") as f:
    json.dump(info, f, indent=1)
    f.write("\n")
print("wrote", os.path.join(prefix, "BUILD_INFO.json"))
PY
}

for s in "${stages[@]}"; do
    case "$s" in env|source|build|install|info) ;; *) echo "unknown stage: $s" >&2; exit 2 ;; esac
done
for s in "${stages[@]}"; do
    echo
    echo "== $s"
    start=$SECONDS
    "stage_$s"
    echo "== $s took $((SECONDS - start))s"
done
[ ! -f "$prefix/BUILD_INFO.json" ] || echo "interpreter (SPARSETIR_PYTHON): $env/bin/python"
