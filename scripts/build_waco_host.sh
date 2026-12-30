#!/usr/bin/env bash
# Build WACO (TACO and the spmm, spmv and sddmm binaries) in a tree of this host's own. The binaries are
# compiled with -march=native and a fixed thread count, so a build belongs to one CPU.
# usage: scripts/build_waco_host.sh --numcore N --platform CLASS [--dest DIR] [--toolchain BIN]
#   CLASS  the host's platform class (or DEEPTUNER_PLATFORM); written to BUILD_INFO.json and part of every
#          timing's cache key
#   BIN    the pinned toolchain (or DEEPTUNER_TOOLCHAIN; default: the deeptuner-tc env beside the env running
#          the build): its g++ compiles the drivers, and its gcc and python compile every kernel they time;
#          its files' hashes enter the build id. cmake must be on PATH.
#   DIR    default ${DEEPTUNER_DATA}/build/<short hostname>/waco; the source is deeptuner/systems/waco, copied
#          without build products or exported weights
# Afterwards: export WACO_HOME=DIR
set -euo pipefail
umask 077
numcore=""
platform="${DEEPTUNER_PLATFORM:-}"
dest=""
toolchain=()
while [ $# -gt 0 ]; do
    case "$1" in
        --numcore) numcore="$2"; shift 2 ;;
        --platform) platform="$2"; shift 2 ;;
        --dest) dest="$2"; shift 2 ;;
        --toolchain) toolchain=(--toolchain "$2"); shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ -n "$numcore" ] || { echo "--numcore N is required: the binaries fix their thread count at compile time" >&2; exit 2; }
[ -n "$platform" ] || { echo "--platform CLASS is required: every timing's cache key carries the host's platform class" >&2; exit 2; }
repo="${DEEPTUNER_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [ -z "$dest" ]; then
    [ -n "${DEEPTUNER_DATA:-}" ] || { echo "set DEEPTUNER_DATA or pass --dest" >&2; exit 2; }
    dest="$DEEPTUNER_DATA/build/$(hostname -s)/waco"
fi
src="$repo/deeptuner/systems/waco"

mkdir -p "$dest"

if [ -f "$dest/executables/BUILD_INFO.json" ]; then
    tag="$(python - "$dest/executables/BUILD_INFO.json" <<'PY'
import json, sys
i = json.load(open(sys.argv[1]))
print(f"{i['built_at'].replace(':', '')}_{i['binaries']['spmm'][:8]}")
PY
)"
    arch="$(dirname "$dest")/executables-archive/$tag"
    if [ ! -e "$arch" ]; then
        mkdir -p "$(dirname "$arch")"
        cp -a "$dest/executables" "$arch"
        cp -a "$dest/SOURCE" "$arch/" 2>/dev/null || true
        mkdir -p "$arch/taco"
        for f in bin/taco lib/libtaco.so; do
            [ -f "$dest/code_generator/taco/build/$f" ] && cp -a "$dest/code_generator/taco/build/$f" "$arch/taco/"
        done
        chmod -R a-w "$arch"
        echo "previous build kept in $arch"
    fi
fi
sync_opts=(-a --delete
    --exclude 'executables/'
    --exclude 'code_generator/taco/build/'
    --exclude '/code_generator/spmm' --exclude '/code_generator/spmv' --exclude '/code_generator/sddmm'
    --exclude 'taco_kernel*'
    --exclude 'WACO_COSTMODEL/*'
    --exclude 'hnswlib/build/' --exclude '*.egg-info/' --exclude '__pycache__/' --exclude '*.so')

stray="$(rsync -n "${sync_opts[@]}" --itemize-changes "$src/" "$dest/" | sed -n 's/^\*deleting *//p' | sed 's#/$##' | grep -v '/' | grep -vx 'SOURCE' || true)"
if [ -n "$stray" ]; then
    echo "refusing: the sync would delete these from $dest: $stray" >&2
    exit 2
fi
rsync "${sync_opts[@]}" \
    "$src/" "$dest/"

chmod -R go-rwx "$dest"
echo "source: $(git -C "$repo" rev-parse --short HEAD)$(git -C "$repo" diff --quiet -- "$src" || echo -dirty) $src" > "$dest/SOURCE"

cd "$repo"
WACO_HOME="$dest" python "$src/build.py" --numcore "$numcore" --platform "$platform" --waco-home "$dest" \
    "${toolchain[@]}"
python - "$dest/executables/BUILD_INFO.json" <<'PY'
import json, sys
info = json.load(open(sys.argv[1]))
print(f"built on {info['host']} ({info['cpu']}; class {info['platform_class']}), NUMCORE {info['numcore']}, in {info['waco_home']}")
PY
echo "now: export WACO_HOME=$dest"
