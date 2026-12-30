"""The keys and types of a `tpugraphs:` config block; a missing or unknown key is an error. Standard library only."""
from __future__ import annotations

from typing import Any, Dict

from ..utils.config import ConfigError
from .paths import UNSET, data_root

SELECTORS = ("random", "ucb", "sa", "diversity", "all", "greedy", "exhaustive", "thompson", "farthest",
             "epsilon_greedy", "hnsw", "knn")

PATH_KEYS = ("train_dir", "val_dir", "test_dir", "output")
TRAINING_KEYS = {
    "epochs": int, "lr": float, "device": str, "seed": int, "mini_epochs": int, "accumulation_steps": int,
    "grad_clip": float, "list_mle_weight": float, "mse_weight": float, "pairwise_hinge_weight": float,
    "graph_batch_size": int, "use_compile": bool, "skew_threshold": float, "eval_topks": list,
}
SELECTION_KEYS = {
    "selector": str, "k_exploit": int, "k_explore": int, "epsilon_start": float, "epsilon_end": float,
    "epsilon_decay_epochs": int, "ucb_c": float, "sa_t_start": float, "sa_t_end": float, "sa_decay_epochs": int,
    "sa_n_proposals": int, "hnsw_m": int, "hnsw_ef_construction": int, "hnsw_ef_query": int,
}
SECTION_KEYS = ("paths", "training", "selection", "program")   # `program` is injected by --program
PROGRAMS = ("tile",)

_NO_LOOP = "the arm's settings are in the config; this flag would change what the run computes"
UNSUPPORTED_RUN_FLAGS = {
    "seed": "--seed would turn on the core's per-round re-seeding; the seed is tpugraphs.training.seed",
    "match_epochs_of": _NO_LOOP,
    "resume": "resume with `python -m deeptuner.tpugraphs.train ... --resume-from CHECKPOINT`",
    "extend_rounds": _NO_LOOP,
    "allow_code_change": _NO_LOOP,
}


def path_defaults() -> Dict[str, str]:
    root = data_root()
    return {} if root.startswith(UNSET) else {"TPUGRAPHS_DATA": root}


def _block(node: Any, keys, where: str) -> Dict[str, Any]:
    if not isinstance(node, dict):
        raise ConfigError(f"{where}: expected a mapping, got {node!r}")
    unknown = sorted(str(k) for k in set(node) - set(keys))
    missing = sorted(set(keys) - set(node))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; known: {sorted(keys)}")
    if missing:
        raise ConfigError(f"{where}: missing keys {missing}; every value is written out")
    return node


def _typed(node: Dict[str, Any], types: Dict[str, type], where: str) -> None:
    for key, want in types.items():
        value = node[key]
        if key == "eval_topks" and value is None:
            continue
        if want is float:
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif want is int:
            ok = isinstance(value, int) and not isinstance(value, bool)
        else:
            ok = isinstance(value, want)
        if not ok:
            raise ConfigError(f"{where}.{key} = {value!r}; expected {want.__name__}")


def validate(section: Dict[str, Any], where: str) -> None:
    unknown = sorted(str(k) for k in set(section) - set(SECTION_KEYS))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; known: {list(SECTION_KEYS)}")
    if section.get("program", "tile") not in PROGRAMS:
        raise ConfigError(f"{where}.program = {section['program']!r}; expected 'tile' (--program tile)")
    paths = _block(section.get("paths"), PATH_KEYS, f"{where}.paths")
    _typed(paths, {k: str for k in PATH_KEYS}, f"{where}.paths")
    training = _block(section.get("training"), TRAINING_KEYS, f"{where}.training")
    _typed(training, TRAINING_KEYS, f"{where}.training")
    selection = _block(section.get("selection"), SELECTION_KEYS, f"{where}.selection")
    _typed(selection, SELECTION_KEYS, f"{where}.selection")
    if selection["selector"] not in SELECTORS:
        raise ConfigError(f"{where}.selection.selector = {selection['selector']!r}; expected one of {sorted(SELECTORS)}")
    if not (training["device"] == "cpu" or training["device"] == "cuda" or training["device"].startswith("cuda:")):
        raise ConfigError(f"{where}.training.device = {training['device']!r}; expected 'cpu', 'cuda' or 'cuda:N'")
    for key in ("epochs", "mini_epochs", "accumulation_steps", "graph_batch_size"):
        if training[key] < 1:
            raise ConfigError(f"{where}.training.{key} = {training[key]}; expected at least 1")
    for key in ("k_exploit", "k_explore"):
        if selection[key] < 0:
            raise ConfigError(f"{where}.selection.{key} = {selection[key]}; expected 0 or more")
    if selection["k_exploit"] + selection["k_explore"] < 1:
        raise ConfigError(f"{where}.selection: k_exploit + k_explore is 0")
