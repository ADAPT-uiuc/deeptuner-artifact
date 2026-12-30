"""What a run directory records about its run: the resolved config, the code revision, the host and the environment."""
import dataclasses
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from typing import Any, Dict, Optional

import yaml

ENV_KEYS = ("WACO_HOME", "DEEPTUNER_DATA", "DEEPTUNER_DB", "DEEPTUNER_RUNS", "DEEPTUNER_HOME",
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "CONDA_DEFAULT_ENV")
PACKAGE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path: str) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def _git(path: str, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "--no-optional-locks", "-C", path, *args], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.rstrip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _cpu_model() -> Optional[str]:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def code_revision(path: str = PACKAGE_DIR) -> Dict[str, Any]:
    status = _git(path, "status", "--porcelain", "--untracked-files=no")
    return {"package_dir": path, "commit": _git(path, "rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status),
            "modified": None if status is None else [l[3:] for l in status.splitlines()]}


def config_file_from_argv(argv) -> Optional[str]:
    for i, a in enumerate(argv):
        if a == "--config" and i + 1 < len(argv):
            return os.path.abspath(argv[i + 1])
        if a.startswith("--config="):
            return os.path.abspath(a.split("=", 1)[1])
    return None


def build_record(training_config: Any = None, extra: Optional[Dict[str, Any]] = None,
                 argv=None) -> Dict[str, Any]:
    argv = list(sys.argv if argv is None else argv)
    cfg_file = config_file_from_argv(argv)
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_available": torch.cuda.is_available()}
    except ImportError:
        torch_info = None
    rec = {
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": argv,
        "cwd": os.getcwd(),
        "config_file": cfg_file,
        "config_file_sha256": sha256_file(cfg_file) if cfg_file else None,
        "code": code_revision(),
        "host": {"hostname": socket.gethostname(), "platform": platform.platform(),
                 "cpu": _cpu_model(), "cpus": os.cpu_count()},
        "python": sys.version.split()[0],
        "torch": torch_info,
        "env": {k: os.environ.get(k) for k in ENV_KEYS},
    }
    if dataclasses.is_dataclass(training_config):
        rec["training_config"] = dataclasses.asdict(training_config)
    if extra:
        rec.update(extra)
    return rec


def write_run_record(run_dir: str, training_config: Any = None, full_config: Optional[dict] = None,
                     extra: Optional[Dict[str, Any]] = None, argv=None) -> Dict[str, Any]:
    """Write run_info.json and, given the full config, resolved_config.yaml into run_dir."""
    rec = build_record(training_config, extra, argv)
    if full_config is not None:
        path = os.path.join(run_dir, "resolved_config.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(json.loads(json.dumps(full_config, default=str)), f, sort_keys=False)
        rec["resolved_config_sha256"] = sha256_file(path)
    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump(rec, f, indent=1, default=str)
    return rec
