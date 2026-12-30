#!/usr/bin/env bash
# Build the TPUGraphs env from nothing: Python 3.10 (conda), the pinned wheels and the port's
# hnswlib fork; check it, then write BUILD_INFO.json. No GPU is used.
#
# Usage: build_env.sh [HNSWLIB_SRC]
#
#   DEEPTUNER_DATA       (required) data root
#   TPUGRAPHS_STACK      build directory (default: $DEEPTUNER_DATA/build/tpugraphs)
#   TPUGRAPHS_HNSWLIB_SRC  fork source (default: systems/tpugraphs/hnswlib of this checkout)
#   TPUGRAPHS_CONDA      conda executable (default: conda on PATH)
#
# Re-runnable: a finished env is only checked again. A half-built one is never removed; pass
# another TPUGRAPHS_STACK.
set -euo pipefail
umask 077

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../../.." && pwd)"
: "${DEEPTUNER_DATA:?set DEEPTUNER_DATA}"
stack="${TPUGRAPHS_STACK:-$DEEPTUNER_DATA/build/tpugraphs}"
src="${1:-${TPUGRAPHS_HNSWLIB_SRC:-$repo/systems/tpugraphs/hnswlib}}"
env_dir="$stack/env"
py="$env_dir/bin/python"
platform=linux_x86_64
freeze="$here/freeze-cp310-$platform.txt"
conda_lock="$here/conda-$platform.txt"

say() { printf '==> %s  %s\n' "$(date '+%F %T')" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -sm)" == "Linux x86_64" ]] || die "pins are for Linux x86_64"
[[ -f "$src/setup.py" ]] || die "no hnswlib fork at $src"
src="$(cd "$src" && pwd)"
conda="$(command -v "${TPUGRAPHS_CONDA:-conda}")" || die "set TPUGRAPHS_CONDA"

# Nothing is written under the caller's home.
export HOME="$stack/.home" TMPDIR="$stack/.tmp" XDG_CACHE_HOME="$stack/.cache/xdg"
export PIP_CACHE_DIR="$stack/.cache/pip" CONDA_PKGS_DIRS="$stack/.cache/conda-pkgs"
export PIP_CONFIG_FILE=/dev/null PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=""
unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH
mkdir -p "$HOME" "$TMPDIR" "$XDG_CACHE_HOME" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"

fork_files() {
    (cd "$src" && find . -type f ! -path './build/*' ! -path '*.egg-info/*' ! -path '*/__pycache__/*' \
        ! -path './TPUGRAPHS_COSTMODEL*' ! -name '*.so' -print0 | LC_ALL=C sort -z)
}
fork_hash="$(fork_files | (cd "$src" && xargs -0 sha256sum) | sha256sum | cut -d' ' -f1)"

if [[ -f "$env_dir/.complete" ]]; then
    say "env present: $env_dir"
    [[ "$(cat "$env_dir/.hnswlib-tree")" == "$fork_hash" ]] \
        || die "the env's hnswlib was built from another source tree"
else
    [[ ! -e "$env_dir" ]] || die "$env_dir is half built; pass another TPUGRAPHS_STACK"
    say "creating $env_dir"
    if [[ -f "$conda_lock" ]]; then
        "$conda" create -y -p "$env_dir" --file "$conda_lock"
    else
        "$conda" create -y -p "$env_dir" --override-channels -c conda-forge python=3.10 pip setuptools wheel
    fi
    constraints=()
    if [[ -f "$freeze" ]]; then
        grep -v '^hnswlib==' "$freeze" > "$TMPDIR/constraints.txt"
        constraints=(-c "$TMPDIR/constraints.txt")
    fi
    say "installing the pinned wheels"
    "$py" -m pip install -r "$here/requirements-tpugraphs.txt" "${constraints[@]}"

    say "building the hnswlib fork from a copy of $src"
    work="$(mktemp -d "$TMPDIR/hnswlib.XXXXXX")"
    fork_files | tar -C "$src" --null -T - -cf - | tar -C "$work" -xf -
    CC=/usr/bin/gcc CXX=/usr/bin/g++ "$py" -m pip install --no-build-isolation --no-deps "$work"
    rm -rf "$work" || true      # NFS can hold a .nfs* file for a moment
    "$py" -m pip check
    echo "$fork_hash" > "$env_dir/.hnswlib-tree"
    touch "$env_dir/.complete"
fi

"$py" -m pip list --format=freeze > "$stack/pip-freeze.txt"
"$conda" list -p "$env_dir" --explicit --md5 > "$stack/conda-explicit.txt"
[[ -f "$freeze" && -f "$conda_lock" ]] \
    || die "no committed lock: review $stack/pip-freeze.txt and $stack/conda-explicit.txt, add them as $freeze and $conda_lock, rerun"

say "checking the env"
"$py" -I "$here/check_env.py" --freeze "$freeze"

say "writing $stack/BUILD_INFO.json"
commit="$(git -C "$repo" rev-parse HEAD)"
dirty=false
[[ -z "$(git -C "$repo" status --porcelain -- scripts/tpugraphs)" ]] || dirty=true
"$py" -I - "$stack" "$freeze" "$conda_lock" "$fork_hash" "$commit" "$dirty" \
    "$(hostname -s)" "$(/usr/bin/g++ --version | head -1)" <<'PY'
import hashlib, json, os, platform, sys, time
from importlib.metadata import version

stack, freeze, conda_lock, fork, commit, dirty, host, gxx = sys.argv[1:]
import torch

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
info = {
    "python": platform.python_version(),
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    **{n: version(n) for n in ("torch-geometric", "numpy", "scipy", "pandas", "matplotlib",
                               "PyYAML", "tqdm", "pybind11", "hnswlib")},
    "freeze": os.path.basename(freeze),
    "freeze_sha256": sha(freeze),
    "conda_lock_sha256": sha(conda_lock),
    "hnswlib_tree_sha256": fork,
    "hnswlib_flags": "-O3 -march=native (built on this host)",
    "compiler": gxx,
    "host": host,
    "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "build_commit": commit,
    "build_scripts_dirty": dirty == "true",
    "gpu_checked": False,
}
with open(f"{stack}/BUILD_INFO.json.part", "w") as fh:
    json.dump(info, fh, indent=2)
    fh.write("\n")
os.replace(f"{stack}/BUILD_INFO.json.part", f"{stack}/BUILD_INFO.json")
PY
say "done: $py"
