#!/usr/bin/env bash
# Build TACO and the WACO binaries (spmm, spmv, sddmm) with the toolchain envs that setup.sh created.
# usage: ae/env/build_waco.sh PREFIX
# Environment (optional):
#   NUMCORE             threads compiled into the binaries (default: nproc); OMP_NUM_THREADS does not change it
#   WACO_HOME           where to build (default: build/waco in this checkout)
#   DEEPTUNER_PLATFORM  the machine's platform class, part of every timing's cache key (default: from the CPU model)
# The binaries are compiled with -march=native: build on the machine that will time them.
# $WACO_HOME/executables/BUILD_INFO.json records NUMCORE, the compiler and the platform.
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
prefix="$(cd "$1" && pwd)"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
tc="$prefix/deeptuner-tc/bin"
cmake="$prefix/deeptuner-cmake/bin/cmake"
[ -x "$tc/g++" ] && [ -x "$cmake" ] || { echo "no toolchain under $prefix: run ae/env/setup.sh first" >&2; exit 1; }
for tool in make rsync ldd; do
    command -v "$tool" >/dev/null || { echo "$tool not found: install it first" >&2; exit 1; }
done

numcore="${NUMCORE:-$(nproc)}"
home="${WACO_HOME:-$repo/build/waco}"
mkdir -p "$home"
home="$(cd "$home" && pwd)"
platform="${DEEPTUNER_PLATFORM:-}"
if [ -z "$platform" ]; then
    cpu="$(sed -n '/^model name/{s/^[^:]*: *//p;q}' /proc/cpuinfo)"
    platform="$(echo "${cpu:-unknown}" | tr '[:upper:]' '[:lower:]' | sed 's/(r)//g; s/(tm)//g; s/[^a-z0-9]\+/-/g; s/^-//; s/-$//')-cpu"
fi

bin="$(mktemp -d)"
trap 'rm -rf "$bin"' EXIT
ln -s "$cmake" "$bin/cmake"
ln -s "$tc/python" "$bin/python"
env -i HOME="$HOME" PATH="$bin:/usr/bin:/bin" ${TMPDIR:+TMPDIR="$TMPDIR"} \
    bash "$repo/scripts/build_waco_host.sh" \
    --numcore "$numcore" --platform "$platform" --dest "$home" --toolchain "$tc"
for b in spmm spmv sddmm; do
    [ -x "$home/executables/$b" ] || { echo "missing $home/executables/$b" >&2; exit 1; }
done
