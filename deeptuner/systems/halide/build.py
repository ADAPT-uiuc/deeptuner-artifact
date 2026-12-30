#!/usr/bin/env python3
"""Build the Halide stack through scripts/halide/stack/: this host's part, or with --shared the parts built once."""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:     # the command runs this file as a script
    sys.path.insert(0, str(REPO))

from deeptuner.halide import app_eval                       # noqa: E402
from deeptuner.halide.config_schema import path_defaults    # noqa: E402
from deeptuner.utils.config import ConfigError              # noqa: E402

SCRIPTS = REPO / "scripts" / "halide" / "stack"


class Refused(RuntimeError):
    pass


def stack_dirs() -> Dict[str, str]:
    """HALIDE_STACK_SHARED and HALIDE_STACK_HOST: the environment, else under ${DEEPTUNER_DATA}."""
    defaults = path_defaults()
    out = {}
    for key in ("HALIDE_STACK_SHARED", "HALIDE_STACK_HOST"):
        value = os.environ.get(key) or defaults.get(key)
        if not value:
            raise Refused(f"{key} is unknown: export it, or DEEPTUNER_DATA")
        out[key] = os.path.abspath(value)
    return out


def missing_shared(shared: str) -> Dict[str, str]:
    """The steps of build_shared.sh whose result is not there, with what is missing."""
    s = Path(shared)
    ninja = Path(os.environ.get("HALIDE_NINJA") or s / "tools" / "bin" / "ninja")
    libtorch = s / "libtorch-install"
    missing = {}
    if not os.access(ninja, os.X_OK):
        missing["tools"] = str(ninja)
    if not ((libtorch / ".complete").is_file() and (libtorch / "libtorch" / "build-version").is_file()):
        missing["libtorch"] = str(libtorch)
    if not (s / "venv" / ".complete").is_file():
        missing["venv"] = str(s / "venv")
    if not (s / "llvm-install-v14" / ".complete").is_file():
        missing["llvm"] = str(s / "llvm-install-v14")
    return missing


def _run(script: str, steps: Sequence[str], env: Dict[str, str]) -> None:
    path = SCRIPTS / script
    if not path.is_file():
        raise Refused(f"no {path}: run from a source checkout")
    code = subprocess.run(["bash", str(path), *steps], env=env).returncode
    if code:
        raise RuntimeError(f"{script} exited {code}")


def build_shared(dirs: Dict[str, str], env: Dict[str, str]) -> None:
    missing = missing_shared(dirs["HALIDE_STACK_SHARED"])
    if not missing:
        raise Refused(f"the shared stack in {dirs['HALIDE_STACK_SHARED']} is complete, and this command never "
                      f"rebuilds it; build this host's part without --shared")
    _run("build_shared.sh", list(missing), env)
    print(f"Shared stack ready in {dirs['HALIDE_STACK_SHARED']}. Now build this host's part: build halide")


def check_host_build(host: str) -> None:
    """The port's own checks, on the layout the configs name."""
    for key in ("HALIDE_ROOT", "HALIDE_INSTALL_ROOT", "HALIDE_DATA_ROOT"):
        value = os.environ.pop(key, None)
        if value:
            print(f"warning: {key}={value} is exported, so runs will use it instead of this build")
    os.environ["HALIDE_STACK_HOST"] = host
    paths = app_eval.stack()
    info = app_eval.build_info(paths)
    app_eval.check_scripts(paths)
    app_eval.check_commit(paths, info)
    env_sh = os.path.join(host, "env.sh")
    if not os.path.isfile(env_sh):
        raise ConfigError(f"no {env_sh}")


def build_host(dirs: Dict[str, str], env: Dict[str, str]) -> None:
    shared, host = dirs["HALIDE_STACK_SHARED"], dirs["HALIDE_STACK_HOST"]
    missing = missing_shared(shared)
    if missing:
        raise Refused(f"the shared stack is missing {', '.join(missing.values())}: build it first with "
                      f"`build halide --shared` (LLVM takes hours)")
    records = ["build/llvm/CMakeCache.txt", "downloads/libtorch-shared-with-deps-2.13.0+cpu.zip.sha256",
               "downloads/llvm-project-14.0.6.src.tar.xz.sha256"]
    gone = [r for r in records if not (Path(shared) / r).is_file()]
    if gone:
        raise Refused(f"BUILD_INFO.json records LLVM's build tree and the downloads' hashes; missing under "
                      f"{shared}: {', '.join(gone)}")
    _run("build_host.sh", [], env)
    check_host_build(host)
    print(f"Halide built and readable by the port.\n  source {os.path.join(host, 'env.sh')}\n"
          f"  build record: {os.path.join(host, 'BUILD_INFO.json')}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="build halide", description="Build the Halide stack")
    p.add_argument("--shared", action="store_true", help="build the missing shared parts, and nothing else")
    p.add_argument("--jobs", type=int, help="parallel build jobs (JOBS)")
    p.add_argument("--cpuset", help="CPU list the build is pinned to (CPUSET), e.g. 0-7,16-23")
    p.add_argument("--build-type", choices=["Release"], help="the stack is only built as Release")
    args = p.parse_args(argv)
    try:
        if args.jobs is not None and args.jobs < 1:
            raise Refused(f"--jobs {args.jobs}: must be positive")
        if args.cpuset is not None and not re.fullmatch(r"\d+(-\d+)?(,\d+(-\d+)?)*", args.cpuset):
            raise Refused(f"--cpuset {args.cpuset!r}: not a CPU list")
        dirs = stack_dirs()
        env = dict(os.environ, **dirs)
        if args.jobs is not None:
            env["JOBS"] = str(args.jobs)
        if args.cpuset is not None:
            env["CPUSET"] = args.cpuset
        (build_shared if args.shared else build_host)(dirs, env)
    except Refused as e:
        print(f"refused: {e}")
        return 2
    except (ConfigError, RuntimeError) as e:
        print(f"build failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
