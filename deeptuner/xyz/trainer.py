from __future__ import annotations

import traceback
from typing import Any, Dict

from ..training import Trainer
from .training_pipeline import XyzSystemTrainingPipeline, create_xyz_system_training_config


def _config_paths(cfg: Dict[str, Any]):
    sys_cfg = cfg.get('xyz_system', {})  # the system's key in the YAML config
    return (
        sys_cfg.get('training_data', {}).get('path', ''),
        sys_cfg.get('dataset', {}).get('path', ''),
    )


class XyzSystemTrainer(Trainer):
    def train(self, cfg: Dict[str, Any]) -> None:
        training_type = cfg.get('training_type', 'offline')
        test_model    = cfg.get('test_model', False)
        try:
            training_data_path, dataset_path = _config_paths(cfg)
            config = create_xyz_system_training_config(cfg, training_type=training_type)
            pipeline = XyzSystemTrainingPipeline(config, training_data_path, dataset_path, cfg)
            pipeline.train()
            if test_model:
                pipeline.test_model()
        except Exception as e:
            print(f"Training failed: {e}")
            print(traceback.format_exc())
            raise                                  # the command must exit non-zero
