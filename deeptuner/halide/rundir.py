"""One directory per Halide run: its DB, corpora, logs and snapshots, and copies of the validation set and pool."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from datetime import datetime
from typing import Any, Dict

from ..utils.config import ConfigError
from ..utils.measurement_context import file_sha256
from .config_schema import POOL_SELECTORS

POOL_FILE = "topk_farthest_pool.json"


def _inside(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def _in_run(run_dir: str, value: Any, key: str) -> str:
    """`value` resolved against the run directory, refused if it lands outside it or among the inputs."""
    if not value:
        raise ConfigError(f"{key} is not set")
    path = os.path.join(run_dir, str(value))
    data = os.environ.get("DEEPTUNER_DATA")
    if data and _inside(path, os.path.join(data, "inputs")):
        raise ConfigError(f"{key} = {value!r} is inside ${{DEEPTUNER_DATA}}/inputs, which a run must not write")
    if not _inside(path, run_dir):
        raise ConfigError(f"{key} = {value!r} is outside the run's directory; give a relative path (a run "
                          f"with reuse_old_data: false deletes the tree)")
    return path


def make_run_dir(output: str) -> str:
    """A new, empty directory under `output`."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(output, exist_ok=True)
    for n in range(1, 100):
        path = os.path.join(output, stamp if n == 1 else f"{stamp}_{n}")
        try:
            os.mkdir(path)
            return os.path.abspath(path)
        except FileExistsError:
            pass
    raise RuntimeError(f"no free run directory under {output}")


def localise(cfg: Dict[str, Any], run_dir: str) -> Dict[str, Any]:
    """A copy of `cfg` whose writable paths are absolute and inside `run_dir`."""
    cfg = copy.deepcopy(cfg)
    env = cfg["system"]["env"]
    for key in ("SAMPLES_SAVE_DIR", "VAL_SAMPLES_SAVE_DIR"):
        env[key] = _in_run(run_dir, env.get(key), f"system.env.{key}")
    training = cfg["halide"]["training"]
    logging_block = training.setdefault("logging", {})
    logging_block["log_dir"] = _in_run(run_dir, logging_block.get("log_dir"), "halide.training.logging.log_dir")
    training["model_save_dir"] = _in_run(run_dir, training.get("model_save_dir"), "halide.training.model_save_dir")
    return cfg


def uses_pool(cfg: Dict[str, Any]) -> bool:
    sampling = cfg["halide"]["training"].get("sampling") or {}
    return any(spec["program"]["selector"] in POOL_SELECTORS for spec in sampling.values())


def _manifest(directory: str, key: str) -> Dict[str, Any]:
    path = os.path.join(directory, "MANIFEST.json")
    if not os.path.isfile(path):
        raise ConfigError(f"{key}: no {path}")
    with open(path) as f:
        return json.load(f)


def copy_pool(pool: str, log_dir: str) -> Dict[str, Any]:
    """Copy the manifest-checked program pool to where the selectors look; without it they would draw a new pool."""
    if not pool or not os.path.isfile(pool):
        raise ConfigError(f"halide.paths.program_pool = {pool!r}: no such file")
    manifest = _manifest(os.path.dirname(pool), "halide.paths.program_pool")
    digest = file_sha256(pool)
    if digest != manifest.get("sha256"):
        raise ConfigError(f"{pool} does not match the sha256 in its MANIFEST.json")
    os.makedirs(log_dir, exist_ok=True)
    shutil.copyfile(pool, os.path.join(log_dir, POOL_FILE))
    return {"source": pool, "sha256": digest, "programs": manifest.get("programs")}


def copy_val_set(val_set: str, dest: str) -> Dict[str, Any]:
    """Copy the fixed validation corpus (val_set/val_data) to `dest`, every file checked against SHA256SUMS."""
    if not val_set or not os.path.isdir(os.path.join(val_set, "val_data")):
        raise ConfigError(f"halide.paths.val_set = {val_set!r}: no val_data directory there")
    manifest = _manifest(val_set, "halide.paths.val_set")
    sums_path = os.path.join(val_set, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        raise ConfigError(f"halide.paths.val_set: no {sums_path}")
    with open(sums_path, "rb") as f:
        sums = f.read()
    tree = hashlib.sha256(sums).hexdigest()
    if tree != manifest.get("tree_sha256"):
        raise ConfigError(f"{sums_path} does not match the tree_sha256 in MANIFEST.json")
    want = {}
    for line in sums.decode().splitlines():
        digest, rel = line.split("  ", 1)
        want[rel] = digest
    shutil.copytree(os.path.join(val_set, "val_data"), dest)
    have = {os.path.relpath(os.path.join(d, f), dest) for d, _, files in os.walk(dest) for f in files}
    if have != set(want):
        raise ConfigError(f"{val_set}: {len(have - set(want))} files not listed in SHA256SUMS, "
                          f"{len(set(want) - have)} listed files missing")
    bad = [rel for rel, digest in want.items() if file_sha256(os.path.join(dest, rel)) != digest]
    if bad:
        raise ConfigError(f"{val_set}: {len(bad)} files differ from SHA256SUMS, first {sorted(bad)[0]}")
    return {"source": val_set, "files": len(want), "programs": manifest.get("programs"),
            "samples": manifest.get("samples"), "tree_sha256": tree,
            "manifest_sha256": file_sha256(os.path.join(val_set, "MANIFEST.json"))}
