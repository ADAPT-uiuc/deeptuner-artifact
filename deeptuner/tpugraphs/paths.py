"""Data and run paths: TPUGRAPHS_DATA and DEEPTUNER_RUNS, else under ${DEEPTUNER_DATA}, else under /nonexistent/."""
import os
from typing import Optional

UNSET = "/nonexistent/DEEPTUNER_DATA-is-not-set"


def _under_data(*parts: str) -> str:
    data = os.environ.get("DEEPTUNER_DATA")
    return os.path.join(data, *parts) if data else os.path.join(UNSET, *parts)


def data_root() -> str:
    return os.environ.get("TPUGRAPHS_DATA") or _under_data("inputs", "tpugraphs")


def runs_root() -> str:
    runs = os.environ.get("DEEPTUNER_RUNS") or _under_data("runs")
    return os.path.join(runs, "tpugraphs")


def weights_root() -> str:
    """The directory of trained weights."""
    return os.environ.get("TPUGRAPHS_WEIGHTS") or os.path.join(runs_root(), "pretrained")


def build_info_path() -> str:
    return _under_data("build", "tpugraphs", "BUILD_INFO.json")


def manifest_relative(path: str) -> Optional[str]:
    """A data directory relative to the dataset root ('tile/xla_dedup/train'), or None."""
    root = os.path.abspath(data_root()) + os.sep
    full = os.path.abspath(path)
    if full.startswith(root):
        return full[len(root):]
    return path.split("/data/", 1)[1] if "/data/" in path else None
