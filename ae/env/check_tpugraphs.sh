#!/usr/bin/env bash
# Check the env that build_tpugraphs.sh made: versions, every pinned package and the hnswlib fork. No GPU.
# usage: ae/env/check_tpugraphs.sh PREFIX
set -euo pipefail

[ $# -eq 1 ] || { echo "usage: $0 PREFIX" >&2; exit 2; }
python="$(cd "$1" && pwd)/env/bin/python"
[ -x "$python" ] || { echo "no env under $1: run ae/env/build_tpugraphs.sh first" >&2; exit 1; }
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export CUDA_VISIBLE_DEVICES=""
"$python" -I "$repo/scripts/tpugraphs/env/check_env.py"
echo "TPUGraphs env: ok"
