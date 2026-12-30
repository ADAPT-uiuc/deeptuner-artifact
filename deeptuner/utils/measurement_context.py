"""A measurement's context (platform, build, protocol, threads): written with each record, matched in each lookup."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass(frozen=True)
class MeasurementContext:
    platform: str
    host: str
    numcore: int
    build_id: str
    protocol: str
    evidence_type: str = ""
    experiment: str = ""

    def key(self) -> Dict[str, Any]:
        """The fields every cache lookup matches on, besides system, program, input and schedule."""
        return {"platform": self.platform, "build_id": self.build_id, "protocol": self.protocol,
                "numcore": self.numcore}

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_labels() -> Dict[str, str]:
    """evidence_type and experiment for this run, from DEEPTUNER_EVIDENCE_TYPE and DEEPTUNER_EXPERIMENT."""
    return {"evidence_type": os.environ.get("DEEPTUNER_EVIDENCE_TYPE", ""),
            "experiment": os.environ.get("DEEPTUNER_EXPERIMENT", "")}


def toolchain_id(info: Dict[str, Any]) -> Optional[str]:
    """Hash of the toolchain a WACO build pinned (gcc, cc1, as, ld, the drivers' libgomp ...)."""
    files = (info.get("toolchain") or {}).get("files")
    if not files:
        return None
    return hashlib.sha256(json.dumps({k: v["sha256"] for k, v in files.items()}, sort_keys=True).encode()).hexdigest()


def build_id_from_info(info: Dict[str, Any], program: str) -> str:
    """Identity of one program's WACO build: driver, taco, its library and toolchain when hashed, NUMCORE, compiler."""
    try:
        parts = {"driver": info["binaries"][program], "taco": info["taco_sha256"],
                 "numcore": int(info["numcore"]), "compiler": info["compiler"]}
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"BUILD_INFO.json lacks {e} needed for the build identity; rebuild") from None
    if info.get("libtaco_sha256"):
        parts["libtaco"] = info["libtaco_sha256"]
    if toolchain_id(info):
        parts["toolchain"] = toolchain_id(info)
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def toolchain_path(info: Dict[str, Any], path: str) -> str:
    """A WACO driver's PATH, the build's toolchain first; refuses a missing or changed toolchain, or another gcc."""
    tc = info.get("toolchain") or {}
    files = tc.get("files") or {}
    if not tc.get("bin") or "gcc" not in files:
        raise ValueError("BUILD_INFO.json records no toolchain (built before the kernel compiler was "
                         "pinned): rebuild")
    for name, f in sorted(files.items()):
        if not os.path.exists(f["path"]) or file_sha256(f["path"]) != f["sha256"]:
            raise ValueError(f"the build's {name} ({f['path']}) is missing or changed since the build: rebuild")
    new = tc["bin"] + (os.pathsep + path if path else "")
    gcc = shutil.which("gcc", path=new)
    if gcc is None or os.path.realpath(gcc) != files["gcc"]["path"]:
        raise ValueError(f"gcc resolves to {gcc} on the driver's PATH, not the build's {files['gcc']['path']}")
    return new


def library_paths(binary: str) -> Dict[str, str]:
    """Where the dynamic loader finds a binary's libraries (ldd)."""
    try:
        out = subprocess.run(["ldd", binary], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    libs = {}
    for line in out.splitlines():
        parts = line.split("=>")
        if len(parts) == 2 and parts[1].strip():
            libs[parts[0].strip()] = parts[1].split("(")[0].strip()
    return libs


def short_host() -> str:
    return socket.gethostname().split(".")[0]
