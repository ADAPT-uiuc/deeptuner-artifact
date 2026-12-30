#!/usr/bin/env python3
"""Build TACO and the WACO executables from the code_generator sources."""

import datetime
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

TACO_RPATH = "$ORIGIN/../lib"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def resolve_numcore(numcore=None) -> int:
    """The thread count to compile in. Required: the binaries cannot change it at run time."""
    val = numcore if numcore is not None else os.environ.get("WACO_NUMCORE")
    if val in (None, ""):
        raise SystemExit(
            "WACO NUMCORE not given: pass --numcore N or export WACO_NUMCORE. The binaries fix "
            "their thread count at compile time and OMP_NUM_THREADS does not change it.")
    n = int(val)
    if n < 1:
        raise SystemExit(f"NUMCORE must be positive, got {n}")
    return n


def resolve_platform(platform=None) -> str:
    """The platform class, required: timings are cached under it, and hosts share one only when their timings match."""
    val = platform if platform is not None else os.environ.get("DEEPTUNER_PLATFORM")
    if not val or not str(val).strip():
        raise SystemExit(
            "platform class not given: pass --platform CLASS or export DEEPTUNER_PLATFORM. Every "
            "timing's cache key carries it.")
    return str(val).strip()


def resolve_waco_home(waco_home=None) -> Path:
    """The WACO tree to build in: the argument, else $WACO_HOME, else this package's copy."""
    home = Path(waco_home or os.environ.get("WACO_HOME") or Path(__file__).parent).resolve()
    if not (home / "code_generator" / "Makefile").exists():
        raise SystemExit(f"{home} is not a WACO tree (no code_generator/Makefile)")
    return home


TOOLCHAIN_ENV = "deeptuner-tc"


def resolve_toolchain(toolchain=None) -> Path:
    """The bin directory whose g++ compiles the drivers, gcc every timed kernel and python the SDDMM patch step."""
    d = toolchain or os.environ.get("DEEPTUNER_TOOLCHAIN")
    if not d and Path(sys.prefix).parent.name == "envs":
        d = Path(sys.prefix).parent / TOOLCHAIN_ENV / "bin"
    if not d:
        raise SystemExit(f"no toolchain: pass --toolchain DIR or export DEEPTUNER_TOOLCHAIN (the {TOOLCHAIN_ENV} "
                         f"env's bin)")
    d = Path(d).absolute()
    for tool in ("gcc", "g++", "python"):
        if not (d / tool).is_file():
            raise SystemExit(f"no {tool} in {d}: pass --toolchain DIR or export DEEPTUNER_TOOLCHAIN (the "
                             f"{TOOLCHAIN_ENV} env's bin)")
    return d


def _ldd(binary: Path) -> Dict[str, str]:
    """{library: path} as the dynamic loader resolves them. This script runs without the package."""
    out = subprocess.run(["ldd", str(binary)], capture_output=True, text=True, check=True).stdout
    return {a.strip(): b.split("(")[0].strip() for a, b in (ln.split("=>") for ln in out.splitlines() if "=>" in ln)}


def _version_line(tool: Path) -> str:
    return subprocess.run([str(tool), "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def toolchain_record(bin_dir: Path, drivers: List[Path], env: Dict[str, str]) -> Dict[str, Any]:
    """sha256s of the pinned toolchain and the drivers' libgomp and libstdc++; raises if drivers disagree."""
    gcc = bin_dir / "gcc"
    files: Dict[str, Path] = {"gcc": gcc, "g++": bin_dir / "g++", "python": bin_dir / "python"}
    for prog in ("cc1", "as", "ld", "collect2"):
        p = subprocess.run([str(gcc), f"-print-prog-name={prog}"], capture_output=True, text=True,
                           check=True).stdout.strip()
        found = p if os.path.isabs(p) else shutil.which(p, path=env["PATH"])
        if not found or not os.path.isfile(found):
            raise RuntimeError(f"{gcc} names {prog} as {p!r}, which is not a file")
        files[prog] = Path(found)
    seen = {d.name: {lib: _ldd(d).get(lib) for lib in ("libgomp.so.1", "libstdc++.so.6")} for d in drivers}
    first = next(iter(seen.values()))
    if any(v != first for v in seen.values()) or not all(first.values()):
        raise RuntimeError(f"the drivers load different or missing runtime libraries: {seen}")
    check_gnu_openmp(first["libgomp.so.1"])
    prefix = os.path.realpath(bin_dir.parent) + os.sep
    outside = {lib: p for lib, p in first.items() if not os.path.realpath(p).startswith(prefix)}
    if outside:
        raise RuntimeError(f"the drivers load {outside} from outside the toolchain env {bin_dir.parent}")
    files.update({lib: Path(p) for lib, p in first.items()})
    return {"bin": str(bin_dir), "version": _version_line(gcc),
            "files": {k: {"path": os.path.realpath(v), "sha256": _sha256(Path(v))} for k, v in sorted(files.items())}}


def check_gnu_openmp(libgomp: str) -> None:
    """Refuse a libgomp.so.1 that resolves to another OpenMP runtime (libomp, libiomp5)."""
    real = os.path.basename(os.path.realpath(libgomp))
    if not real.startswith("libgomp"):
        raise RuntimeError(f"the drivers' libgomp.so.1 ({libgomp}) is {real}, not GNU libgomp")


def check_driver_compiler(drivers: List[Path], gxx: Path) -> str:
    """Refuse a driver whose .comment section does not name the pinned g++: the Makefile calls PATH's g++, not $CXX."""
    want = "GCC: " + _version_line(gxx).split(" ", 1)[1]
    for d in drivers:
        out = subprocess.run(["readelf", "-p", ".comment", str(d)], capture_output=True, text=True, check=True).stdout
        if want not in out:
            raise RuntimeError(f"{d} was not compiled by {gxx} ({want!r} not in its .comment: {out.strip()!r})")
    return _version_line(gxx)


def _rpath(binary: Path) -> List[str]:
    """The binary's DT_RPATH or DT_RUNPATH entries (readelf)."""
    out = subprocess.run(["readelf", "-d", str(binary)], capture_output=True, text=True, check=True).stdout
    m = re.search(r"\((?:RPATH|RUNPATH)\)\s+Library r(?:un)?path: \[(.*)\]", out)
    return m.group(1).split(":") if m else []


def check_taco_rpath(taco: Path, tc_lib: Path, need_origin: bool = True) -> List[str]:
    """Refuse a taco or libtaco.so whose RPATH names anything but TACO_RPATH and the toolchain's lib."""
    entries = _rpath(taco)
    allowed = {TACO_RPATH, str(tc_lib)}
    if (need_origin and TACO_RPATH not in entries) or any(e not in allowed for e in entries):
        raise RuntimeError(f"{taco}: RPATH {entries}; want {TACO_RPATH!r}{' and' if need_origin else ''} at most "
                           f"{str(tc_lib)!r}")
    return entries


_BUILD_ENV_KEEP = ("HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TERM", "TMPDIR", "SHELL")


def build_environment(tc: Path) -> Dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _BUILD_ENV_KEEP or k.startswith("LC_")}
    env["PATH"] = str(tc) + os.pathsep + os.environ.get("PATH", "")
    env["CC"], env["CXX"] = str(tc / "gcc"), str(tc / "g++")
    return env


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def build_waco_executables(compiler: str = "gcc", build_type: str = "Release", numcore=None,
                           waco_home=None, platform=None, toolchain=None) -> bool:
    """Build TACO and the WACO executables and write executables/BUILD_INFO.json; False on any failure."""
    if compiler != "gcc":
        raise SystemExit(f"--compiler {compiler}: only gcc builds pin the toolchain the kernels are compiled with")
    numcore = resolve_numcore(numcore)
    platform = resolve_platform(platform)
    script_dir = resolve_waco_home(waco_home)
    tc = resolve_toolchain(toolchain)
    env = build_environment(tc)
    print(f"WACO tree: {script_dir}; toolchain {tc}: {_version_line(tc / 'g++')}")
    code_generator_dir = script_dir / "code_generator"
    executables_dir = script_dir / "executables"

    executables_dir.mkdir(exist_ok=True)

    original_cwd = os.getcwd()
    os.chdir(code_generator_dir)

    try:
        print("Building TACO...")
        taco_dir = code_generator_dir / "taco"
        if taco_dir.exists():
            try:
                os.chdir(taco_dir)
                build_dir = taco_dir / "build"
                if build_dir.exists():
                    shutil.rmtree(build_dir)
                subprocess.run(["mkdir", "-p", "build"], check=True)
                os.chdir("build")

                try:
                    print("  Loading cmake module...")
                    subprocess.run("module load cmake", shell=True, check=True)
                    print("  ✓ CMake module loaded")
                except subprocess.CalledProcessError:
                    print("  ⚠ Could not load cmake module, trying system cmake...")

                subprocess.run([
                    "cmake", "-DCMAKE_BUILD_TYPE=" + build_type,
                    "-DCMAKE_POLICY_VERSION_MINIMUM=3.5",
                    "-DCMAKE_C_COMPILER=" + env["CC"], "-DCMAKE_CXX_COMPILER=" + env["CXX"],
                    "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON", "-DCMAKE_INSTALL_RPATH=" + TACO_RPATH,
                    "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF", ".."
                ], env=env, check=True)
                subprocess.run(["make", "-j8"], env=env, check=True)
                os.chdir(code_generator_dir)
                print("  ✓ TACO built successfully")
            except subprocess.CalledProcessError as e:
                print(f"  ✗ TACO build failed: {e}")
                return False
        else:
            print(f"  ✗ TACO directory not found at {taco_dir}")
            return False

        print("Building WACO executables...")

        build_success = False
        try:
            subprocess.run(["make", "gcc", f"NUMCORE={numcore}"], env=env, check=True)
            build_success = True
            print(f"  ✓ Build successful (NUMCORE={numcore})")
        except subprocess.CalledProcessError as e:
            print(f"  ✗ Build failed: {e}")
            return False

        if not build_success:
            return False

        print("Copying executables...")
        for binary in ["spmm", "spmv", "sddmm"]:
            if (code_generator_dir / binary).exists():
                subprocess.run([
                    "cp", str(code_generator_dir / binary), 
                    str(executables_dir / binary)
                ], check=True)
                print(f"  ✓ {binary}")
            else:
                print(f"  ✗ {binary} not found")

        taco_bin = code_generator_dir / "taco" / "build" / "bin" / "taco"
        libtaco = code_generator_dir / "taco" / "build" / "lib" / "libtaco.so"
        drivers = [executables_dir / b for b in ["spmm", "spmv", "sddmm"] if (executables_dir / b).exists()]
        try:
            taco_rpath = check_taco_rpath(taco_bin, tc.parent / "lib")
            check_taco_rpath(libtaco, tc.parent / "lib", need_origin=False)
            compiler_line = check_driver_compiler(drivers, tc / "g++")
            toolchain_info = toolchain_record(tc, drivers, env)
        except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
            print(f"  ✗ {e}")
            return False
        info = {
            "host": socket.gethostname().split(".")[0],
            "cpu": _cpu_model(),
            "nproc_all": os.cpu_count(),
            "numcore": numcore,
            "platform_class": platform,
            "waco_home": str(script_dir),
            "compiler": compiler_line,
            "toolchain": toolchain_info,
            "built_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "taco_sha256": _sha256(taco_bin),
            "libtaco_sha256": _sha256(libtaco),
            "taco_rpath": taco_rpath,
            "binaries": {b: _sha256(executables_dir / b) for b in ["spmm", "spmv", "sddmm"]
                         if (executables_dir / b).exists()},
        }
        (executables_dir / "BUILD_INFO.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"Build completed: {json.dumps(info)}")
        return True

    except subprocess.CalledProcessError as e:
        print(f"Build failed: {e}")
        return False
    except Exception as e:
        print(f"Unexpected error: {e}")
        return False
    finally:
        os.chdir(original_cwd)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Build WACO executables")
    parser.add_argument("--compiler", choices=["gcc", "icc", "clang"], 
                       default="gcc", help="Compiler to use")
    parser.add_argument("--build-type", choices=["Debug", "Release"], 
                       default="Release", help="Build type")

    parser.add_argument("--numcore", type=int, default=None,
                        help="threads compiled into the binaries (or WACO_NUMCORE); required")
    parser.add_argument("--platform", default=None,
                        help="the host's platform class (or DEEPTUNER_PLATFORM); required")
    parser.add_argument("--waco-home", default=None,
                        help="WACO tree to build in (default $WACO_HOME, else this package's copy)")
    parser.add_argument("--toolchain", default=None,
                        help="bin directory of the gcc/g++ to pin (default $DEEPTUNER_TOOLCHAIN, else this env's bin)")
    args = parser.parse_args()

    success = build_waco_executables(args.compiler, args.build_type, args.numcore, args.waco_home,
                                     args.platform, args.toolchain)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()