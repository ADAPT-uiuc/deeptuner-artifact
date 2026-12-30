"""`train activelearn tpugraphs`: what `python -m deeptuner.tpugraphs.train` runs, from a config."""
from __future__ import annotations

import os
from typing import Any, Dict

from ..training.pipeline import Trainer
from ..utils.interrupts import RunRefused


class TPUGraphsTrainer(Trainer):
    def train(self, cfg: Dict[str, Any]) -> None:
        if cfg.get("training_type") != "activelearn":
            raise RunRefused(f"TPUGraphs only runs `train activelearn`, not {cfg.get('training_type')!r}")
        if cfg.get("test_model"):
            raise RunRefused("--test is not implemented for TPUGraphs: every round scores the test split, and "
                             "`eval tpugraphs` scores a run's weights")
        section = cfg.get("tpugraphs") or {}

        from . import run_config
        from .train import check_data_dirs, start_log
        from .training_pipeline import TPUGraphsTrainingPipeline

        training_config, pipeline_cfg, args = run_config.resolve(section)
        paths = section["paths"]
        check_data_dirs(paths["train_dir"], paths["val_dir"], paths["test_dir"])
        start_log(args, os.path.join(paths["output"], "log_new"))
        TPUGraphsTrainingPipeline(config=training_config, training_data_path="", dataset_path="",
                                  cfg=pipeline_cfg).train()
