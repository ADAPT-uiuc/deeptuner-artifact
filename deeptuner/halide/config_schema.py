"""What a `halide:` config block may hold, and where the Halide stack lives by default. Standard library only."""
from __future__ import annotations

import os
import socket
from typing import Any, Dict

from ..utils.config import ConfigError

PROGRAM_SELECTORS = ("random", "identity", "topkfarthest", "topkfarthest_random", "topkcoverage",
                     "stage_novelty_random", "top_up", "generator_seed")
SCHEDULE_SELECTORS = ("halide_beam", "identity_schedule")
POOL_SELECTORS = ("topkfarthest", "topkfarthest_random", "topkcoverage", "stage_novelty_random")

SECTION_KEYS = {"training", "paths", "program"}   # `program` is injected by the command's --program
PATH_KEYS = {"output", "program_pool", "val_set", "build_info"}
TRAINING_KEYS = {
    "batch_size", "bench_timeout_sec", "benchmark", "benchmark_cpu_list", "benchmark_input_cache",
    "benchmark_input_names", "cache_input_estimates", "dev_benchmark", "device", "generator_timeout_sec",
    "holdout_hash_mod", "internal_epochs", "learning_rate", "logging", "lr_decay_percent", "lr_schedule",
    "min_schedules_per_pipeline", "model_save_dir", "model_selection_metric", "num_epochs",
    "pause_between_rounds", "prune_grace_rounds", "prune_inversion_threshold", "prune_max_fraction",
    "prune_min_badness", "prune_min_pipelines", "prune_worst_inversion", "python_seed", "replay_run_id",
    "reset_optimizer_each_round", "resume_from", "reuse_old_data", "reuse_val_data", "sampling", "seed",
    "thread_pool_available", "threads_per_generated_bench", "threads_per_generator", "train_on_accumulated",
    "training_type",
}
LOGGING_KEYS = {"log_dir", "log_every", "log_level", "level"}
BENCHMARK_KEYS = {"workers"}
DEV_BENCHMARK_KEYS = {"enabled", "halide_data_dir", "strategy_name", "reference_mode", "reference_logs_dir",
                      "benchmarks", "every_n_epochs", "every_n_inner_epochs", "include_initial", "python"}
POLICIES = ("bootstrap", "train", "val")
POLICY_KEYS = {"corpus", "program", "schedule"}

_NO_SCHEDULE_SELECTION = ("Halide's schedules come from its own search (halide_beam); DeepTuner neither "
                          "samples nor ranks them")
_NO_LOOP = "Halide runs its own loop and reads no framework option"

UNSUPPORTED_RUN_FLAGS = {
    "seed": "--seed would overwrite halide.training.seed, the torch seed of the initial weights; an arm's "
            "seed is halide.training.python_seed, set in the config",
    "match_epochs_of": "Halide's loop trains a fixed number of internal epochs a round",
    "resume": "resuming a Halide run is not implemented",
    "extend_rounds": "resuming a Halide run is not implemented",
    "allow_code_change": "resuming a Halide run is not implemented",
}


def path_defaults() -> Dict[str, str]:
    """Where the stack build writes, under ${DEEPTUNER_DATA}; the environment wins."""
    d: Dict[str, str] = {}
    data = os.environ.get("DEEPTUNER_DATA")
    if data:
        d["HALIDE_STACK_SHARED"] = os.path.join(data, "build", "halide")
        d["HALIDE_STACK_HOST"] = os.path.join(data, "build", socket.gethostname().split(".")[0], "halide")
    host = os.environ.get("HALIDE_STACK_HOST") or d.get("HALIDE_STACK_HOST")
    if host:
        d["HALIDE_ROOT"] = os.path.join(host, "Halide")
        d["HALIDE_INSTALL_ROOT"] = os.path.join(host, "halide-install-libtorch-mod")
        d["HALIDE_DATA_ROOT"] = os.path.join(host, "halide-data")
    return d


def _framework_option(key: str) -> str:
    """Why a framework option is refused, or '' for any other key."""
    if key == "active_selector" or key == "initial_samples_per_input" or key.startswith("candidate_pool"):
        return _NO_SCHEDULE_SELECTION
    if key.startswith("active_") or key == "training_data":
        return _NO_LOOP
    return ""


def _refuse_framework_options(node: Any, where: str) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            why = _framework_option(str(key))
            if why:
                raise ConfigError(f"{where}.{key}: {why}")
            _refuse_framework_options(val, f"{where}.{key}")


def _mapping(node: Any, where: str) -> Dict[str, Any]:
    if node is None:
        return {}
    if not isinstance(node, dict):
        raise ConfigError(f"{where}: expected a mapping, got {node!r}")
    return node


def _keys(node: Dict[str, Any], allowed: set, where: str) -> None:
    unknown = sorted(str(k) for k in set(node) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; known: {sorted(allowed)}")


def _selector(block: Any, names: tuple, where: str) -> None:
    """A selector block: its name is checked; its other keys are the selector's own fields."""
    name = _mapping(block, where).get("selector")
    if name not in names:
        raise ConfigError(f"{where}.selector = {name!r}; expected one of {sorted(names)}")


def validate(section: Dict[str, Any], where: str) -> None:
    _refuse_framework_options(section, where)
    _keys(section, SECTION_KEYS, where)
    _keys(_mapping(section.get("paths"), f"{where}.paths"), PATH_KEYS, f"{where}.paths")
    t = _mapping(section.get("training"), f"{where}.training")
    where = f"{where}.training"
    _keys(t, TRAINING_KEYS, where)
    if t.get("training_type", "activelearn") != "activelearn":
        raise ConfigError(f"{where}.training_type = {t['training_type']!r}; expected 'activelearn'")
    _keys(_mapping(t.get("logging"), f"{where}.logging"), LOGGING_KEYS, f"{where}.logging")
    _keys(_mapping(t.get("benchmark"), f"{where}.benchmark"), BENCHMARK_KEYS, f"{where}.benchmark")
    _keys(_mapping(t.get("dev_benchmark"), f"{where}.dev_benchmark"), DEV_BENCHMARK_KEYS,
          f"{where}.dev_benchmark")
    sampling = _mapping(t.get("sampling"), f"{where}.sampling")
    for policy, spec in sampling.items():
        at = f"{where}.sampling.{policy}"
        if policy not in POLICIES:
            raise ConfigError(f"{at}: unknown policy; expected one of {list(POLICIES)}")
        spec = _mapping(spec, at)
        _keys(spec, POLICY_KEYS, at)
        if spec.get("corpus", "train") not in ("train", "val"):
            raise ConfigError(f"{at}.corpus = {spec['corpus']!r}; expected 'train' or 'val'")
        _selector(spec.get("program"), PROGRAM_SELECTORS, f"{at}.program")
        _selector(spec.get("schedule"), SCHEDULE_SELECTORS, f"{at}.schedule")
