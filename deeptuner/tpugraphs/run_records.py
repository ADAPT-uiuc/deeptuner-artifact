"""Run-directory records beyond run_info.json: the dataset, the environment, the GPU and training/round_<n>.json."""
import hashlib
import json
import os
import sys
from importlib import metadata
from typing import Any, Dict, Optional

from ..utils.run_record import sha256_file
from .paths import build_info_path, data_root

DATA_MANIFESTS = ("MANIFEST.sha256", "MANIFEST")


def dataset_manifest(train_dir: str) -> Optional[Dict[str, str]]:
    """The prepared dataset's manifest: the first found from the training directory up to the data root."""
    root = os.path.abspath(data_root())
    d = os.path.abspath(train_dir)
    while True:
        for name in DATA_MANIFESTS:
            path = os.path.join(d, name)
            if os.path.isfile(path):
                return {"path": path, "sha256": sha256_file(path)}
        if d == root or d == os.path.dirname(d):
            return None
        d = os.path.dirname(d)


def environment(run_dir: str) -> Dict[str, Any]:
    """The installed packages (written to env_freeze.txt) and the build record, by hash."""
    lines = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()})
    text = "".join(line + "\n" for line in lines)
    with open(os.path.join(run_dir, "env_freeze.txt"), "w") as f:
        f.write(text)
    info = build_info_path()
    return {"python_executable": sys.executable,
            "env_freeze_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "build_info_sha256": sha256_file(info) if os.path.isfile(info) else None}


def gpu_name(device: Any) -> Optional[str]:
    import torch
    if device.type != "cuda":
        return None
    return torch.cuda.get_device_name(device)


def run_info(run_dir: str, train_dir: str, device: Any) -> Dict[str, Any]:
    return {"system": "tpugraphs", "evidence_type": "replay", "dataset_manifest": dataset_manifest(train_dir),
            "environment": environment(run_dir), "gpu": gpu_name(device),
            "gpu_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}


def write_round(run_dir: str, record: Dict[str, Any]) -> None:
    d = os.path.join(run_dir, "training")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"round_{record['round']}.json"), "w") as f:
        json.dump(record, f, indent=1)
