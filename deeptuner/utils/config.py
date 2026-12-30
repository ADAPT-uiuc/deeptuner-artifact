from __future__ import annotations

import dataclasses
import importlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class ConfigError(ValueError):
    """A config that cannot be run as written: an unset path variable, an unknown key or value."""


_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_PACKAGE_DIR = str(Path(__file__).resolve().parents[1])


def path_defaults() -> Dict[str, str]:
    home = os.environ.get("DEEPTUNER_HOME") or str(Path(__file__).resolve().parents[2])
    d = {"DEEPTUNER_HOME": home,
         "WACO_HOME": os.path.join(home, "deeptuner", "systems", "waco")}
    if os.environ.get("DEEPTUNER_DATA"):
        d["DEEPTUNER_RUNS"] = os.path.join(os.environ["DEEPTUNER_DATA"], "runs")
    return d


def expand_vars(obj: Any, where: str = "", system_defaults: Optional[Dict[str, str]] = None) -> Any:
    """Expand ${VAR} in a config's strings from the environment, path_defaults(), then system_defaults; unset fails."""
    if isinstance(obj, dict):
        return {k: expand_vars(v, f"{where}.{k}" if where else str(k), system_defaults) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_vars(v, f"{where}[{i}]", system_defaults) for i, v in enumerate(obj)]
    if not isinstance(obj, str) or "${" not in obj:
        return obj
    defaults = dict(system_defaults or {})
    defaults.update(path_defaults())

    def sub(m: "re.Match[str]") -> str:
        name = m.group(1)
        val = os.environ.get(name) or defaults.get(name)
        if not val:
            raise ConfigError(f"{where}: ${{{name}}} is not set; export {name} before loading this config")
        return val

    out = _VAR.sub(sub, obj)
    if "${" in out:
        raise ConfigError(f"{where}: cannot expand {obj!r}")
    return out


TRAINING_KEYS = {
    "learning_rate", "weight_decay", "batch_size", "num_epochs", "margin", "logging", "save_every",
    "early_stopping", "weighted_loss", "weighted_loss_scale", "use_val_loss", "model_save_dir",
    "use_torch_compile", "pretrained_model_path", "seed", "initial_samples_per_input", "clean_start",
    "model",
}
ACTIVE_KEYS = {
    "active_window_size", "active_topk_per_matrix", "active_dynamic_topk", "active_topk_max",
    "active_use_speedup_stopping", "active_early_stop_patience", "active_bootstrap",
    "active_initial_samples_per_input", "active_initial_samples_per_matrix",
    "active_exploration_ratio", "active_mini_epochs", "active_pipeline", "active_selector",
    "active_thompson_passes", "active_use_ucb_partition", "active_num_partitions",
    "active_num_partitions_max", "active_val_mode", "active_val_initial_samples_per_input",
    "active_val_topk_per_matrix", "active_adaptive_timeout_factor", "active_reorder_inputs",
    "active_pin_memory", "active_pool_mode", "active_pool_sticky_type", "active_pool_refresh_rate",
    "active_pool_accumulate", "active_pool_accumulate_subsample", "active_exploration_decay",
    "active_exploration_decay_rate", "active_exploration_min_random", "active_search_space_mode",
    "active_pool_size", "active_search_space_file", "active_prequential", "active_match_epochs_of",
}
EARLY_STOPPING_KEYS = {"enabled", "patience", "min_delta", "monitor"}
MODEL_KEYS = {"embedding_dim", "hidden_dim", "in_channels", "out_channels", "D", "inplanes", "layer_nums",
              "tables"}
MODEL_ENUMS = {"tables": {"current", "legacy"}}
LOGGING_KEYS = {"log_every", "level", "log_dir"}
ENUMS = {
    "active_selector": {"hnsw", "greedy", "thompson", "farthest", "random"},
    "active_val_mode": {"iterative", "fixed"},
    "active_search_space_mode": {"predefined", "random", "generator"},
    "active_pool_mode": {"fixed", "resample"},
    "active_pool_sticky_type": {"pool", "execution"},
    "weighted_loss": {"none", "confidence", "runtime_ratio"},
}
FIXED_VALUES = {
    ("early_stopping", "monitor"): "validation_loss",
    ("training_data", "train_list"): "train.txt",
    ("training_data", "validation_list"): "validation.txt",
    ("training_data", "test_list"): "test.txt",
    ("training_data", "total_list"): "total.txt",
}
REMOVED_KEYS = {
    ("training_data", "collected_data_csv"): "the collected-data CSV log was removed; every label is in "
                                            "the session DB and the execution DB",
}


def _check_keys(section: Dict[str, Any], allowed: set, where: str) -> None:
    unknown = sorted(set(section) - allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}")


def system_config_schema(system_key: str) -> Any:
    """The system's config_schema module, or None: validate(section, where) and an optional path_defaults()."""
    if not system_key.isidentifier():
        return None
    if not os.path.isfile(os.path.join(_PACKAGE_DIR, system_key, "config_schema.py")):
        return None
    return importlib.import_module(f"deeptuner.{system_key}.config_schema")


def validate_system_section(cfg: Dict[str, Any], system_key: str) -> None:
    """Check <system_key>.training, .active_learning and .training_data, or defer to the system's own schema."""
    sysc = cfg.get(system_key) or {}
    if not isinstance(sysc, dict):
        return
    schema = system_config_schema(system_key)
    if schema is not None:
        schema.validate(sysc, system_key)
        return
    t = sysc.get("training") or {}
    al = sysc.get("active_learning") or {}
    _check_keys(t, TRAINING_KEYS | ACTIVE_KEYS, f"{system_key}.training")
    _check_keys(al, ACTIVE_KEYS, f"{system_key}.active_learning")
    _check_keys(t.get("early_stopping") or {}, EARLY_STOPPING_KEYS, f"{system_key}.training.early_stopping")
    _check_keys(t.get("logging") or {}, LOGGING_KEYS, f"{system_key}.training.logging")
    model = t.get("model") or {}
    _check_keys(model, MODEL_KEYS, f"{system_key}.training.model")
    for key, allowed in MODEL_ENUMS.items():
        if key in model and str(model[key]) not in allowed:
            raise ConfigError(f"{system_key}.training.model.{key} = {model[key]!r}; expected one of {sorted(allowed)}")
    for where, sec in (("training", t), ("active_learning", al)):
        for key, allowed in ENUMS.items():
            if key in sec and str(sec[key]) not in allowed:
                raise ConfigError(f"{system_key}.{where}.{key} = {sec[key]!r}; expected one of {sorted(allowed)}")
    def merged(key):
        return al.get(key, t.get(key))
    mini, pipelined = merged("active_mini_epochs"), merged("active_pipeline")
    if mini is not None and (not isinstance(mini, int) or isinstance(mini, bool) or mini < 0
                             or (mini == 0 and not pipelined)):
        raise ConfigError(f"{system_key}: active_mini_epochs = {mini!r}; expected an integer >= 1, "
                          f"or 0 (no cap) with active_pipeline: true")
    if "clean_start" in t and not isinstance(t["clean_start"], bool):
        raise ConfigError(f"{system_key}.training.clean_start = {t['clean_start']!r}; expected true or false")
    if t.get("clean_start") and t.get("pretrained_model_path"):
        raise ConfigError(f"{system_key}.training: clean_start is true and pretrained_model_path is set; "
                          f"a clean start trains from scratch")
    seed = t.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool) or seed < 0):
        raise ConfigError(f"{system_key}.training.seed = {seed!r}; expected a non-negative integer or null")
    sections = {"early_stopping": ("training.early_stopping", t.get("early_stopping") or {}),
                "training_data": ("training_data", sysc.get("training_data") or {})}
    for (sec, key), why in REMOVED_KEYS.items():
        where, node = sections[sec]
        if key in node:
            raise ConfigError(f"{system_key}.{where}.{key}: {why}")
    for (sec, key), expected in FIXED_VALUES.items():
        where, node = sections[sec]
        val = node.get(key)
        if val is not None and str(val) != expected:
            raise ConfigError(f"{system_key}.{where}.{key} = {val!r}, but the code always uses {expected!r}")


def training_config_kwargs_from_yaml(
    cfg: Dict[str, Any],
    system_key: str,
    training_type: str = 'offline',
) -> Dict[str, Any]:
    """Core TrainingConfig kwargs from cfg[system_key]['training']; active_* fields: al_config_kwargs_from_yaml."""
    t = cfg.get(system_key, {}).get('training', {})
    early = t.get('early_stopping', {})
    return dict(
        learning_rate           = float(t.get('learning_rate', 1e-4)),
        weight_decay            = float(t.get('weight_decay', 0.0)),
        batch_size              = int(t.get('batch_size', 32)),
        num_epochs              = int(t.get('num_epochs', 10)),
        margin                  = float(t.get('margin', 1.0)),
        log_interval            = int(t.get('logging', {}).get('log_every', 1)),
        save_interval           = int(t.get('save_every', 1)),
        early_stopping_enabled  = bool(early.get('enabled', True)),
        patience                = int(early.get('patience', 5)),
        min_delta               = float(early.get('min_delta', 1e-4)),
        weighted_loss       = t.get('weighted_loss', 'none'),
        weighted_loss_scale = float(t.get('weighted_loss_scale', 1.0)),
        use_val_loss        = bool(t.get('use_val_loss', True)),
        model_save_dir          = t.get('model_save_dir', None),   # None: framework default
        training_type           = training_type,
        use_torch_compile       = bool(t.get('use_torch_compile', False)),
        pretrained_model_path   = t.get('pretrained_model_path', None),
        seed                    = t.get('seed', None),             # None = non-deterministic
        clean_start             = bool(t.get('clean_start', False)),
    )


def _parse_exploration_ratio(ratio_str: str) -> Dict[str, int]:
    """Parse an 'hnsw:random' ratio into TrainingConfig fields: '10:2' gives 10 and 2; '0:0' or '0' disables."""
    try:
        parts = str(ratio_str).split(':')
        h = int(parts[0].strip())
        r = int(parts[1].strip()) if len(parts) > 1 else 0
    except Exception:
        h, r = 0, 0
    return {'active_exploration_hnsw': h, 'active_exploration_random': r}


def al_config_kwargs_from_yaml(
    cfg: Dict[str, Any],
    system_key: str,
) -> Dict[str, Any]:
    """The active_* TrainingConfig kwargs from cfg[system_key]['active_learning'], else from its 'training' block."""
    t  = cfg.get(system_key, {}).get('training', {})
    al = cfg.get(system_key, {}).get('active_learning', t)

    def get(key, default):
        return al.get(key, t.get(key, default))

    return dict(
        active_window_size               = int(get('active_window_size', 0)),
        active_topk_per_matrix           = int(get('active_topk_per_matrix', 10)),
        active_dynamic_topk              = bool(get('active_dynamic_topk', False)),
        active_topk_max                  = int(get('active_topk_max', 0)),
        active_use_speedup_stopping      = bool(get('active_use_speedup_stopping', True)),
        active_early_stop_patience       = int(get('active_early_stop_patience', 10)),
        active_bootstrap                 = bool(get('active_bootstrap', False)),
        active_initial_samples_per_input = int(
            get('active_initial_samples_per_input',
                get('active_initial_samples_per_matrix', 5)) or 5
        ),
        **_parse_exploration_ratio(get('active_exploration_ratio', '0:0')),
        active_mini_epochs = int(get('active_mini_epochs', 1)),
        active_pipeline    = bool(get('active_pipeline', False)),
        active_selector          = str(get('active_selector', 'hnsw')),
        active_thompson_passes   = int(get('active_thompson_passes', 10)),
        active_use_ucb_partition   = bool(get('active_use_ucb_partition', False)),
        active_num_partitions      = int(get('active_num_partitions', 3)),
        active_num_partitions_max  = int(get('active_num_partitions_max', 8)),
        active_val_mode                        = str(get('active_val_mode', 'iterative')),
        active_val_initial_samples_per_input   = int(get('active_val_initial_samples_per_input', 20)),
        active_val_topk_per_matrix             = int(get('active_val_topk_per_matrix', 0)),
        active_adaptive_timeout_factor         = float(get('active_adaptive_timeout_factor', 0.0)),
        active_reorder_inputs                  = bool(get('active_reorder_inputs', False)),
        active_pin_memory                      = bool(get('active_pin_memory', False)),
        active_pool_mode                       = str(get('active_pool_mode', 'resample')),
        active_pool_sticky_type                = str(get('active_pool_sticky_type', 'execution')),
        active_pool_refresh_rate               = float(get('active_pool_refresh_rate', 1.0)),
        active_pool_accumulate                 = bool(get('active_pool_accumulate', False)),
        active_pool_accumulate_subsample       = bool(get('active_pool_accumulate_subsample', True)),
        active_exploration_decay               = bool(get('active_exploration_decay', False)),
        active_exploration_decay_rate          = float(get('active_exploration_decay_rate', 0.1)),
        active_exploration_min_random          = int(get('active_exploration_min_random', 0)),
        active_prequential                     = bool(get('active_prequential', True)),
        active_match_epochs_of                 = get('active_match_epochs_of', None),
    )


def pretrain_config_kwargs_from_yaml(
    cfg: Dict[str, Any],
    system_key: str,
) -> Dict[str, Any]:
    """Return pretrain TrainingConfig kwargs from cfg[system_key]['training']."""
    t = cfg.get(system_key, {}).get('training', {})
    return dict(
        pretrain_initial_samples_per_input = int(t.get('initial_samples_per_input', 100)),
    )


@dataclasses.dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def system(self) -> Dict[str, Any]:
        return self.raw.get("system", {})

    @property
    def dataset(self) -> Dict[str, Any]:
        return self.raw.get("dataset", {})

    @property
    def program(self) -> Dict[str, Any]:
        return self.raw.get("program", {})

    def get_system_config(self, system_name: str) -> Dict[str, Any]:
        return self.raw.get(system_name, {})

    def get_search_space(self) -> Dict[str, Any]:
        """Return the search_space config section (empty dict if absent)."""
        return self.raw.get("search_space", {})

    def get_timeout_sec(self, default: int = 180) -> int:
        """Return timeout_sec from system.args or system, falling back to default."""
        sys = self.system
        return int(sys.get("args", {}).get("timeout_sec", sys.get("timeout_sec", default)))

    def validate(self, required_keys: "List[str]") -> None:
        """Raise ValueError listing all missing required top-level keys (dot notation supported)."""
        missing = []
        for key in required_keys:
            parts = key.split(".")
            node = self.raw
            for part in parts:
                if not isinstance(node, dict) or part not in node:
                    missing.append(key)
                    break
                node = node[part]
        if missing:
            raise ValueError(
                f"Config is missing required keys: {missing}. "
                f"Check your YAML file and ensure all required sections are present."
            )

    @staticmethod
    def load(path: str) -> "Config":
        """Read a YAML config, expand ${VAR} paths and check every system section."""
        return Config(raw=load_yaml(path))


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    systems = [key for key, val in data.items()
               if key not in ("system", "dataset", "program", "search_space") and isinstance(val, dict)]
    declared: Dict[str, str] = {}
    for key in systems:
        schema = system_config_schema(str(key))
        if schema is not None and hasattr(schema, "path_defaults"):
            declared.update(schema.path_defaults())
    data = expand_vars(data, system_defaults=declared)
    for key in systems:
        validate_system_section(data, key)
    return data


def load_training_config(
    yaml_path: str,
    system_key: str,
    training_type: str = 'offline',
):
    """A TrainingConfig from a YAML file for one system; training_type is 'offline', 'activelearn' or 'pretrain'."""
    from ..training.pipeline import TrainingConfig
    cfg = load_yaml(yaml_path)
    kwargs = training_config_kwargs_from_yaml(cfg, system_key, training_type)
    if training_type == 'activelearn':
        kwargs.update(al_config_kwargs_from_yaml(cfg, system_key))
    elif training_type == 'pretrain':
        kwargs.update(pretrain_config_kwargs_from_yaml(cfg, system_key))
    return TrainingConfig(**kwargs)
