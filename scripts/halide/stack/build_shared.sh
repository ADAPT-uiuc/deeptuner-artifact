#!/usr/bin/env bash
# The parts of the Halide stack built once: ninja, libtorch 2.13.0 (CPU), the Python env, and LLVM 14.0.6
# with clang. Re-runnable: a finished step is skipped, never removed; an interrupted LLVM build continues.
#
# Usage: build_shared.sh [tools] [libtorch] [venv] [llvm-source] [llvm]   (default: all, in order)
#
# Settings: see common.sh, and
#   HALIDE_TOOLCHAIN     (llvm) prefix holding GCC 9-12 as bin/gcc and bin/g++
#   HALIDE_CONDA         (tools) conda executable, only if ninja has to be installed
#   HALIDE_PYTHON        (venv) Python 3.11-3.13 with venv and ensurepip (default: python3.12)
#   HALIDE_REQUIREMENTS  (venv) pins (default: requirements-halide.txt beside this script)
#   LLVM_EXTRA_FLAGS     (llvm) extra cmake flags, space separated
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "$here/common.sh"

step_tools() {
    if [[ -x "$HALIDE_NINJA" ]]; then say "ninja present: $HALIDE_NINJA"; return; fi
    : "${HALIDE_CONDA:?set HALIDE_CONDA to install ninja, or HALIDE_NINJA to an existing one}"
    say "installing ninja into $HALIDE_STACK_SHARED/tools"
    "$HALIDE_CONDA" create -y -p "$HALIDE_STACK_SHARED/tools" --override-channels -c conda-forge ninja=1.13.2
}

fetch() {
    local url="$1" out="$2"
    if [[ ! -f "$out" ]]; then
        say "downloading $url"
        curl -fL --retry 3 -o "$out.part" "$url"
        mv "$out.part" "$out"
        (cd "$(dirname "$out")" && sha256sum "$(basename "$out")" > "$(basename "$out").sha256")
    fi
    (cd "$(dirname "$out")" && sha256sum -c "$(basename "$out").sha256")
}

step_libtorch() {
    local zip="$DOWNLOADS/libtorch-shared-with-deps-$LIBTORCH_VERSION+cpu.zip"
    fetch "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-$LIBTORCH_VERSION%2Bcpu.zip" "$zip"
    local root
    root="$(dirname "$LIBTORCH_DIR")"
    if [[ ! -f "$root/.complete" ]]; then
        [[ ! -e "$LIBTORCH_DIR" ]] || die "$LIBTORCH_DIR exists but is not marked complete"
        mkdir -p "$root"
        say "unzipping libtorch"
        unzip -q "$zip" -d "$root"
        touch "$root/.complete"
    fi
    [[ "$(cat "$LIBTORCH_DIR/build-version")" == "$LIBTORCH_VERSION+cpu" ]] \
        || die "libtorch build-version is $(cat "$LIBTORCH_DIR/build-version")"
    say "libtorch $LIBTORCH_VERSION+cpu at $LIBTORCH_DIR"
}

step_venv() {
    local py="${HALIDE_PYTHON:-python3.12}"
    local req="${HALIDE_REQUIREMENTS:-$here/requirements-halide.txt}"
    if [[ -f "$VENV/.complete" ]]; then say "venv present: $VENV"; return; fi
    "$py" -c 'import sys, venv, ensurepip; assert (3, 11) <= sys.version_info[:2] <= (3, 13)'
    say "creating $VENV"
    env -u LD_LIBRARY_PATH "$py" -m venv "$VENV"
    env -u LD_LIBRARY_PATH "$VENV/bin/python" -m pip install --upgrade pip
    env -u LD_LIBRARY_PATH "$VENV/bin/python" -m pip install -r "$req"
    env -u LD_LIBRARY_PATH "$VENV/bin/python" -m pip freeze > "$VENV/pip-freeze.txt"
    cat > "$VENV/bin/halide-py" <<WRAPPER
#!/usr/bin/env bash
out=""
IFS=':' read -r -a entries <<< "\${LD_LIBRARY_PATH:-}"
for d in "\${entries[@]}"; do
    [[ -n "\$d" ]] || continue
    [[ -e "\$d/libtorch.so" || -e "\$d/libtorch_cpu.so" || -e "\$d/libtorch_cuda.so" || -e "\$d/libc10.so" ]] && continue
    out="\${out:+\$out:}\$d"
done
if [[ -n "\$out" ]]; then exec env LD_LIBRARY_PATH="\$out" "$VENV/bin/python" "\$@"; fi
exec env -u LD_LIBRARY_PATH "$VENV/bin/python" "\$@"
WRAPPER
    chmod u+x "$VENV/bin/halide-py"
    touch "$VENV/.complete"
}

step_llvm_source() {
    local tar="$DOWNLOADS/llvm-project-$LLVM_VERSION.src.tar.xz"
    fetch "https://github.com/llvm/llvm-project/releases/download/llvmorg-$LLVM_VERSION/llvm-project-$LLVM_VERSION.src.tar.xz" "$tar"
    local src="$HALIDE_STACK_SHARED/src"
    if [[ ! -f "$src/.complete" ]]; then
        [[ ! -e "$src" ]] || die "$src exists but is not marked complete"
        mkdir -p "$src"
        say "unpacking LLVM"
        tar -xJf "$tar" -C "$src"
        touch "$src/.complete"
    fi
}

step_llvm() {
    if [[ -f "$LLVM_PREFIX/.complete" ]]; then say "LLVM present: $LLVM_PREFIX"; return; fi
    : "${HALIDE_TOOLCHAIN:?set HALIDE_TOOLCHAIN to the GCC toolchain prefix}"
    local cc="$HALIDE_TOOLCHAIN/bin/gcc" cxx="$HALIDE_TOOLCHAIN/bin/g++" build="$HALIDE_STACK_SHARED/build/llvm"
    local major
    major="$("$cxx" -dumpversion | cut -d. -f1)"
    (( major >= 9 && major <= 12 )) || die "$cxx is GCC $major; LLVM 14 is built with GCC 9-12"
    step_llvm_source
    export PATH="$HALIDE_TOOLCHAIN/bin:$PATH"
    local -a extra=()
    read -r -a extra <<< "${LLVM_EXTRA_FLAGS:-}"
    if [[ ! -f "$build/build.ninja" ]]; then
        say "configuring LLVM with $("$cxx" --version | head -1)"
        "$HALIDE_CMAKE" -G Ninja -S "$HALIDE_STACK_SHARED/src/llvm-project-$LLVM_VERSION.src/llvm" -B "$build" \
            -DCMAKE_MAKE_PROGRAM="$HALIDE_NINJA" -DCMAKE_C_COMPILER="$cc" -DCMAKE_CXX_COMPILER="$cxx" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$LLVM_PREFIX" \
            -DLLVM_ENABLE_PROJECTS=clang -DLLVM_TARGETS_TO_BUILD="X86;ARM" \
            -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_OPTIMIZED_TABLEGEN=ON \
            ${extra[@]+"${extra[@]}"}
    fi
    say "building LLVM with -j$JOBS"
    "$HALIDE_NINJA" -C "$build" -j"$JOBS" install
    touch "$LLVM_PREFIX/.complete"
    say "LLVM installed: $("$LLVM_PREFIX/bin/llvm-config" --version)"
}

steps=("$@")
[[ ${#steps[@]} -gt 0 ]] || steps=(tools libtorch venv llvm-source llvm)
for s in "${steps[@]}"; do
    case "$s" in
        tools) step_tools ;;
        libtorch) step_libtorch ;;
        venv) step_venv ;;
        llvm-source) step_llvm_source ;;
        llvm) step_llvm ;;
        *) die "unknown step $s" ;;
    esac
done
say "done: ${steps[*]}"
