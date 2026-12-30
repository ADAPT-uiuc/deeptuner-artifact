#!/usr/bin/env bash
# Build the TPUGraphs env under PREFIX (Python 3.10, the pinned wheels, the hnswlib fork) and check it.
# usage: ae/env/build_tpugraphs.sh PREFIX
# PREFIX/env/bin/python is TPUGRAPHS_PYTHON. Needs conda on PATH (or TPUGRAPHS_CONDA), gcc and g++ in /usr/bin
# and a git checkout of this repository; no GPU.
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
mkdir -p "$1"
prefix="$(cd "$1" && pwd)"
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEEPTUNER_DATA="${DEEPTUNER_DATA:-$prefix}" TPUGRAPHS_STACK="$prefix" bash "$repo/scripts/tpugraphs/env/build_env.sh"
echo "interpreter (TPUGRAPHS_PYTHON): $prefix/env/bin/python"
