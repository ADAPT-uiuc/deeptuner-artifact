"""A config's `tpugraphs:` block as train.py's flags, TrainingConfig and pipeline block."""
from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Tuple

from . import config_schema


def flags(section: Dict[str, Any]) -> List[str]:
    """The flags of deeptuner.tpugraphs.train for this block, without --ckpt-dir (paths.output/checkpoints)."""
    config_schema.validate(section, "tpugraphs")
    argv: List[str] = []
    for key, value in {**section["training"], **section["selection"]}.items():
        flag = "--" + key.replace("_", "-")
        if key == "use_compile":
            argv += [flag] if value else []
        elif key == "eval_topks":
            argv += [flag, *map(str, value)] if value is not None else []
        else:
            argv += [flag, str(value)]
    for key in ("train_dir", "val_dir", "test_dir"):
        argv += ["--" + key.replace("_", "-"), section["paths"][key]]
    return argv


def arguments(section: Dict[str, Any]) -> argparse.Namespace:
    from .train import build_parser
    return build_parser().parse_args(flags(section))


def resolve(section: Dict[str, Any], **overrides: Any) -> Tuple[Any, Dict[str, Any], argparse.Namespace]:
    """(TrainingConfig, {'tpugraphs': ...}, flags) as train.py builds them; overrides set flags."""
    from .train import build_run_config
    args = arguments(section)
    for key, value in overrides.items():
        setattr(args, key, value)
    paths = section["paths"]
    training_config, cfg = build_run_config(args, paths["train_dir"], paths["val_dir"], paths["test_dir"],
                                            os.path.join(paths["output"], "checkpoints"))
    return training_config, cfg, args
