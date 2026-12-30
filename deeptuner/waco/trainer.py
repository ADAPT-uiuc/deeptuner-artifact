from __future__ import annotations

from typing import Any, Dict

from ..training import Trainer
from .training_pipeline import train_waco_model
from .utils import waco_config_paths


class WacoSpmmTrainer(Trainer):
    def train(self, cfg: Dict[str, Any]) -> None:
        """Run training. cfg['training_type'] selects mode: 'pretrain', 'activelearn', etc."""
        cfg = dict(cfg)
        resume = cfg.pop('resume', None)
        training_type = cfg.get('training_type', 'pretrain')
        test_model = cfg.get('test_model', False)
        print(f"WacoSpmmTrainer.train() called (training_type={training_type})")

        training_data_path, dataset_path = waco_config_paths(cfg)
        print(f"Training data path: {training_data_path}")
        print(f"Dataset path:       {dataset_path}")

        success = train_waco_model(
            cfg=cfg,
            training_data_path=training_data_path,
            dataset_path=dataset_path,
            training_type=training_type,
            test_model=test_model,
            resume=resume,
        )
        if not success:
            raise RuntimeError("WACO training or testing failed; the traceback is in the run log")
        print("Training completed successfully!")
