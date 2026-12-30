# shellcheck shell=bash
# Settings shared by build_shared.sh and build_host.sh. Source it.
#
# Everything a build writes (HOME, temporary files, pip and conda caches) goes under
# $HALIDE_STACK_SHARED, so a machine with a small home directory can build.
#
#   HALIDE_STACK_SHARED  (required) stack built once: LLVM, libtorch, the Python env
#   HALIDE_CMAKE         cmake >= 3.22            (default: cmake on PATH)
#   HALIDE_NINJA         ninja                    (default: $HALIDE_STACK_SHARED/tools/bin/ninja)
#   JOBS                 parallel jobs            (default: the CPUs this process may use)
#   CPUSET               CPU list to pin to with taskset (default: not pinned)

set -euo pipefail
umask 077

: "${HALIDE_STACK_SHARED:?set HALIDE_STACK_SHARED to the shared stack directory}"
if [[ -n "${CPUSET:-}" ]]; then
    taskset -pc "$CPUSET" $$ >/dev/null
fi
JOBS="${JOBS:-$(nproc)}"

LLVM_VERSION=14.0.6
LIBTORCH_VERSION=2.13.0
LLVM_PREFIX="$HALIDE_STACK_SHARED/llvm-install-v14"
LIBTORCH_DIR="$HALIDE_STACK_SHARED/libtorch-install/libtorch"
VENV="$HALIDE_STACK_SHARED/venv"
DOWNLOADS="$HALIDE_STACK_SHARED/downloads"
HALIDE_CMAKE="${HALIDE_CMAKE:-cmake}"
HALIDE_NINJA="${HALIDE_NINJA:-$HALIDE_STACK_SHARED/tools/bin/ninja}"

export HOME="$HALIDE_STACK_SHARED/.home"
export TMPDIR="$HALIDE_STACK_SHARED/.tmp"
export XDG_CACHE_HOME="$HALIDE_STACK_SHARED/.cache/xdg"
export PIP_CACHE_DIR="$HALIDE_STACK_SHARED/.cache/pip"
export CONDA_PKGS_DIRS="$HALIDE_STACK_SHARED/.cache/conda-pkgs"
export CCACHE_DIR="$HALIDE_STACK_SHARED/.cache/ccache"
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$DOWNLOADS"

say() { printf '==> %s  %s\n' "$(date '+%F %T')" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
