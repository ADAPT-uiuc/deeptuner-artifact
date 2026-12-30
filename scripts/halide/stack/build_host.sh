#!/usr/bin/env bash
# The per-host part of the Halide stack: Halide (libtorch autoscheduler, -DHalide_TARGET=host), the
# random-pipeline generator, the benchmark apps' generators and BUILD_INFO.json. No benchmark is run.
#
# Usage: build_host.sh [clone] [halide] [data] [paths] [apps] [info]   (default: all, in order)
#   Re-runnable: an existing clone is checked, never re-cloned or reset; builds are incremental.
#   Needs build_shared.sh's LLVM and libtorch, and no HALIDE_TOOLCHAIN once those are built.
#
# Settings: see common.sh, and
#   HALIDE_STACK_HOST  (required) this host's directory. Its bin/ holds clang and clang++ (wrappers
#                      over the shared LLVM), cmake, numactl and lscpu; env.sh puts it first on PATH.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$here/common.sh"
: "${HALIDE_STACK_HOST:?set HALIDE_STACK_HOST to the stack directory of this host}"

HALIDE_URL=https://github.com/chamikasudusinghe/Halide.git
HALIDE_BRANCH=libtorch-add-custom0-network
HALIDE_COMMIT=f4ea758ad2
DATA_URL=https://github.com/chamikasudusinghe/halide-data.git
DATA_BRANCH=controlled_rng
DATA_COMMIT=43af0b9cfa

SRC="$HALIDE_STACK_HOST/Halide"
INSTALL="$HALIDE_STACK_HOST/halide-install-libtorch-mod"
DATA="$HALIDE_STACK_HOST/halide-data"
BLD_TOP="$DATA/build_x86_generator_deeptuner"
BIN="$BLD_TOP/random_pipeline/bin"
mkdir -p "$HALIDE_STACK_HOST"

checkout() {  # url branch commit dir
    if [[ ! -d "$4/.git" ]]; then
        say "cloning $1 ($2)"
        git clone --no-checkout -b "$2" "$1" "$4"
        git -C "$4" checkout --detach "$3"
    fi
    local head
    head="$(git -C "$4" rev-parse HEAD)"
    [[ "$head" == "$3"* ]] || die "$4 is at $head, expected $3"
    say "$4 at $head"
}

step_clone() {
    checkout "$HALIDE_URL" "$HALIDE_BRANCH" "$HALIDE_COMMIT" "$SRC"
    checkout "$DATA_URL" "$DATA_BRANCH" "$DATA_COMMIT" "$DATA"
}

GCC_LIBDIR=/usr/lib/gcc/x86_64-linux-gnu
TOOLCHAIN_FLAG_FILE="$HALIDE_STACK_HOST/clang-toolchain-flag"

write_compilers() {
    local probe flag="" d v newest="" name
    mkdir -p "$HALIDE_STACK_HOST/bin"
    probe="$(mktemp -d)"
    printf '#include <iostream>\nint main() { std::cout << 1; }\n' > "$probe/t.cpp"
    if ! "$LLVM_PREFIX/bin/clang++" -std=c++17 "$probe/t.cpp" -o "$probe/t" > "$probe/log" 2>&1; then
        for d in "$GCC_LIBDIR"/*; do
            v="${d##*/}"
            [[ -d "/usr/include/c++/$v" && -e "$d/libstdc++.so" ]] || continue
            if [[ -z "$newest" ]] || (( v > newest )); then newest="$v"; fi
        done
        [[ -n "$newest" ]] || die "no GCC installation with C++ headers under $GCC_LIBDIR"
        local prefix="$HALIDE_STACK_HOST/gcc-$newest"
        mkdir -p "$prefix/lib/gcc/x86_64-linux-gnu"
        ln -sfn "$GCC_LIBDIR/$newest" "$prefix/lib/gcc/x86_64-linux-gnu/$newest"
        flag="--gcc-toolchain=$prefix"
        "$LLVM_PREFIX/bin/clang++" "$flag" -std=c++17 "$probe/t.cpp" -o "$probe/t"
        [[ "$("$probe/t")" == 1 ]] || die "clang++ $flag does not produce a working program"
    fi
    rm -rf "$probe" 2> /dev/null || true
    for name in clang clang++; do
        printf '#!/bin/sh\nexec %s %s "$@"\n' "$LLVM_PREFIX/bin/$name" "$flag" > "$HALIDE_STACK_HOST/bin/$name"
        chmod u+x "$HALIDE_STACK_HOST/bin/$name"
    done
    printf '%s\n' "$flag" > "$TOOLCHAIN_FLAG_FILE"
}

write_env() {
    local tool found
    write_compilers
    for tool in "$HALIDE_CMAKE" numactl lscpu; do
        found="$(command -v "$tool")" || die "no $tool on this host"
        ln -sfn "$found" "$HALIDE_STACK_HOST/bin/$(basename "$tool")"
    done
    cat > "$HALIDE_STACK_HOST/env.sh" <<ENV
export PATH=$HALIDE_STACK_HOST/bin:$LLVM_PREFIX/bin:$INSTALL/bin:\$PATH
export LD_LIBRARY_PATH=$LLVM_PREFIX/lib:$INSTALL/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export LIBTORCH_ROOT=$LIBTORCH_DIR
export HL_USE_LIBTORCH_COST_MODEL=1
export HL_COST_MODEL_TYPE=custom
ENV
}

require_shared() {
    [[ -f "$LLVM_PREFIX/.complete" ]] || die "no finished LLVM at $LLVM_PREFIX"
    [[ -f "$LIBTORCH_DIR/build-version" ]] || die "no libtorch at $LIBTORCH_DIR"
    write_env
    # shellcheck disable=SC1091
    source "$HALIDE_STACK_HOST/env.sh"
}

step_halide() {
    require_shared
    local log="$HALIDE_STACK_HOST/halide-configure.log"
    "$HALIDE_CMAKE" -G Ninja -S "$SRC" -B "$SRC/build" -DCMAKE_MAKE_PROGRAM="$HALIDE_NINJA" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
        -DHalide_TARGET=host -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
        -DCMAKE_INSTALL_PREFIX="$INSTALL" \
        -DWITH_TESTS=OFF -DWITH_TUTORIALS=OFF 2>&1 | tee "$log"
    grep -q "Using LIBTORCH_ROOT from environment" "$log" \
        || die "configure did not use LIBTORCH_ROOT: the autoscheduler would lack the libtorch cost model"
    "$HALIDE_NINJA" -C "$SRC/build" -j"$JOBS" install
    [[ -e "$INSTALL/lib/libauto_schedule.so" ]] \
        || ln -s libautoschedule_adams2019.so "$INSTALL/lib/libauto_schedule.so"
}

step_data() {
    require_shared
    (cd "$DATA" && make -j"$JOBS" HALIDE_ROOT="$SRC" HALIDE_INSTALL_ROOT="$INSTALL" \
        CXX="$HALIDE_STACK_HOST/bin/clang++" BLD_TOP="$BLD_TOP" \
        "$BIN/random_pipeline.generator" "$BIN/runtime.a")
}

EDITED_SCRIPTS=(run_benchapp_samples_topk.sh run_benchapp_baseline.sh)
DIFF="$HALIDE_STACK_HOST/halide-data.local-edits.diff"

step_paths() {
    local f key value
    for f in "${EDITED_SCRIPTS[@]}"; do
        for key in HALIDE_ROOT HALIDE_INSTALL_ROOT; do
            if [[ "$key" == HALIDE_ROOT ]]; then value="$SRC"; else value="$INSTALL"; fi
            [[ "$(grep -c "^export $key=" "$DATA/$f")" == 1 ]] || die "$f does not set $key on exactly one line"
            grep -qx "export $key=$value" "$DATA/$f" || sed -i "s|^export $key=.*|export $key=$value|" "$DATA/$f"
        done
    done
    [[ "$(git -C "$DATA" diff --numstat | awk '{print $1, $2, $3}')" == \
        "$(printf '2 2 %s\n' "${EDITED_SCRIPTS[@]}" | sort -k3)" ]] \
        || die "the checkout differs from its commit by more than the two path lines in each script"
    git -C "$DATA" diff > "$DIFF"
    say "path lines set; diff in $DIFF"
}

step_apps() {
    require_shared
    local -a apps=()
    read -r -a apps <<< "$(sed -n 's/^BENCHMARKS=(\(.*\)).*/\1/p' "$DATA/benchmark_topk.sh" | tr -d '"')"
    [[ ${#apps[@]} -gt 0 ]] || die "no BENCHMARKS list in benchmark_topk.sh"
    local out="$HALIDE_STACK_HOST/apps-build.tsv" logs="$HALIDE_STACK_HOST/apps-build-logs" app build rc gen failed=0
    mkdir -p "$logs"
    printf 'app\tcmake_and_make_exit\tgenerator\n' > "$out"
    for app in "${apps[@]}"; do
        build="$SRC/apps/$app/build"
        mkdir -p "$build"
        rc=0
        (cd "$build" && cmake .. -DCMAKE_PREFIX_PATH="$INSTALL" && make -j"$JOBS") > "$logs/$app.log" 2>&1 || rc=$?
        gen=missing
        [[ -x "$build/$app.generator" ]] && gen=built
        [[ "$rc" == 0 && "$gen" == built ]] || failed=$((failed + 1))
        printf '%s\t%s\t%s\n' "$app" "$rc" "$gen" >> "$out"
        say "$app: exit $rc, generator $gen"
    done
    (( failed == 0 )) || die "$failed of ${#apps[@]} apps failed (see $out and $logs)"
}

step_info() {
    local lib="$INSTALL/lib/libautoschedule_adams2019.so" gen="$BIN/random_pipeline.generator"
    [[ -f "$lib" && -f "$gen" ]] || die "build halide and data first"
    local llvm_cc
    llvm_cc="$(sed -n 's/^set(CMAKE_CXX_COMPILER_\(ID\|VERSION\) "\(.*\)")$/\2/p' \
        "$HALIDE_STACK_SHARED"/build/llvm/CMakeFiles/*/CMakeCXXCompiler.cmake | paste -sd' ')"
    [[ -n "$llvm_cc" ]] || die "cannot read LLVM's compiler from its build tree"
    local cache="$SRC/build/CMakeCache.txt" llvm_cache="$HALIDE_STACK_SHARED/build/llvm/CMakeCache.txt"
    cmp -s <(git -C "$DATA" diff) "$DIFF" || die "run the paths step first: $DIFF does not match the checkout"
    local clang_version
    clang_version="$("$HALIDE_STACK_HOST/bin/clang++" --version | sed -n '1s/.*version //p')"
    BI_EDITS="$(git -C "$DATA" diff --name-only | tr '\n' ' ')" \
    BI_DIFF="$(git -C "$DATA" diff | sha256sum | cut -d' ' -f1)" \
    BI_HALIDE="$(git -C "$SRC" rev-parse HEAD)" \
    BI_DATA="$(git -C "$DATA" rev-parse HEAD)" \
    BI_DIRTY_HALIDE="$(git -C "$SRC" status --porcelain --untracked-files=no | wc -l)" \
    BI_DIRTY_DATA="$(git -C "$DATA" status --porcelain --untracked-files=no | wc -l)" \
    BI_LLVM="$clang_version" \
    BI_LIBTORCH="$(cat "$LIBTORCH_DIR/build-version")" \
    BI_ZIP="$(cut -d' ' -f1 "$DOWNLOADS/libtorch-shared-with-deps-$LIBTORCH_VERSION+cpu.zip.sha256")" \
    BI_TAR="$(cut -d' ' -f1 "$DOWNLOADS/llvm-project-$LLVM_VERSION.src.tar.xz.sha256")" \
    BI_LLVM_CC="$llvm_cc" \
    BI_HALIDE_CC="$("$HALIDE_STACK_HOST/bin/clang++" --version | head -1)" \
    BI_HALIDE_CXX="$(source "$HALIDE_STACK_HOST/env.sh" && command -v clang++)" \
    BI_HOST="$(hostname -f)" BI_FLAGS="$(cat "$TOOLCHAIN_FLAG_FILE")" \
    BI_GEN="$(sha256sum "$gen" | cut -d' ' -f1)" BI_LIB="$(sha256sum "$lib" | cut -d' ' -f1)" \
    "$VENV/bin/halide-py" - "$cache" "$llvm_cache" "$HALIDE_STACK_HOST/BUILD_INFO.json" <<'PY'
import datetime, json, os, re, sys
def flags(path):
    keep = re.compile(r"^((CMAKE_BUILD_TYPE|CMAKE_C_COMPILER|CMAKE_CXX_COMPILER|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|Halide_TARGET|LLVM_DIR|WITH_TESTS|WITH_TUTORIALS|LLVM_ENABLE_\w+|LLVM_TARGETS_TO_BUILD|LLVM_OPTIMIZED_TABLEGEN)):\w+=(.*)$")
    return {m.group(2): m.group(3) for m in (keep.match(l.rstrip("\n")) for l in open(path)) if m}
e = os.environ
info = {
    "halide": {"commit": e["BI_HALIDE"], "modified_files": int(e["BI_DIRTY_HALIDE"])},
    "halide_data": {"commit": e["BI_DATA"], "modified_files": int(e["BI_DIRTY_DATA"]),
                    "local_edits": {"files": e["BI_EDITS"].split(), "git_diff_sha256": e["BI_DIFF"]}},
    "llvm": {"version": e["BI_LLVM"], "source_sha256": e["BI_TAR"], "compiler": e["BI_LLVM_CC"], "cmake": flags(sys.argv[2])},
    "libtorch": {"version": e["BI_LIBTORCH"], "zip_sha256": e["BI_ZIP"]},
    "compiler": e["BI_HALIDE_CC"],
    "compiler_path": e["BI_HALIDE_CXX"],
    "clang_toolchain_flag": e["BI_FLAGS"],
    "cmake": flags(sys.argv[1]),
    "host": e["BI_HOST"],
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "sha256": {"random_pipeline.generator": e["BI_GEN"], "libautoschedule_adams2019.so": e["BI_LIB"]},
}
with open(sys.argv[3], "w") as fh:
    json.dump(info, fh, indent=2)
    fh.write("\n")
PY
    say "wrote $HALIDE_STACK_HOST/BUILD_INFO.json"
}

steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(clone halide data paths apps info)
for s in "${steps[@]}"; do
    case "$s" in
        clone) step_clone ;;
        halide) step_halide ;;
        data) step_data ;;
        paths) step_paths ;;
        apps) step_apps ;;
        info) step_info ;;
        *) die "unknown step $s" ;;
    esac
done
say "done: ${steps[*]}"
