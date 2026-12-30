"""Template training pipeline: a system fills in the methods that raise NotImplementedError."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..training import ActiveLearningPipeline, TrainingConfig
from ..utils.config import training_config_kwargs_from_yaml, al_config_kwargs_from_yaml
from ..utils.execution_db import get_global_db
from ..spaces import Schedule
from .executor import XyzSystemExecutor
from .schedule_space import XyzSystemScheduleSpace
from .cost_model import XyzSystemCostModel, XyzSystemModelConfig


def create_xyz_system_training_config(cfg: Dict[str, Any], training_type: str = 'offline') -> TrainingConfig:
    kwargs = training_config_kwargs_from_yaml(cfg, 'xyz_system', training_type)
    if training_type == 'activelearn':
        kwargs.update(al_config_kwargs_from_yaml(cfg, 'xyz_system'))
    return TrainingConfig(**kwargs)


class XyzSystemTrainingPipeline(ActiveLearningPipeline):

    def __init__(self, config: TrainingConfig, training_data_path: str, dataset_path: str, cfg: Dict[str, Any]):
        self.cfg = cfg
        self._system_name  = 'xyz_system'
        self._program_name = 'default'
        system_config = cfg.get('xyz_system', {})
        self._executor      = XyzSystemExecutor(system_config)
        self.schedule_space = XyzSystemScheduleSpace(system_config)
        super().__init__(config, training_data_path, dataset_path)

        if self.config.training_type == 'activelearn':
            self._initialize_active_learning()

    def _initialize_active_learning(self) -> None:
        train_inputs = self.get_train_inputs()
        val_inputs   = self.get_val_inputs()
        self._session_db = self._load_existing_executions(
            system_name=self._system_name,
            program_name=self._program_name,
            train_input_names=[self.get_input_name(p) for p in train_inputs],
            val_input_names=[self.get_input_name(p) for p in val_inputs],
            session_db_path=os.path.join(self.model_save_dir, 'session.db'),
        )
        self._program_binary = self._executor.build(self._program_name)
        self._run_bootstrap(train_inputs)

    def load_training_data(self):
        raise NotImplementedError

    def create_model(self) -> XyzSystemCostModel:
        model_cfg = XyzSystemModelConfig()  # filled from self.cfg where the system needs it
        self.model = XyzSystemCostModel(model_cfg, self.cfg.get('xyz_system', {}))
        self.model.to(self.device)
        return self.model

    def train_epoch(self, epoch: int) -> float:
        raise NotImplementedError

    def validate_epoch(self, epoch: int) -> float:
        raise NotImplementedError

    def get_train_inputs(self) -> List[str]:
        # Absolute paths of the training input artifacts.
        raise NotImplementedError

    def get_val_inputs(self) -> List[str]:
        raise NotImplementedError

    def get_candidate_pool(self, epoch: int) -> List[str]:
        al_cfg = self.cfg.get('xyz_system', {}).get('active_learning',
                  self.cfg.get('xyz_system', {}).get('training', {}))
        return self._build_candidate_pool(
            pool_size=int(al_cfg.get('active_pool_size', 5000)),
            mode=al_cfg.get('active_search_space_mode', 'random'),
            predefined_file=al_cfg.get('active_search_space_file', ''),
        )

    def get_input_embedding(self, input_path: str) -> Optional[np.ndarray]:
        raise NotImplementedError

    def execute_schedule(self, input_name: str, input_path: str, schedule_str: str) -> Tuple[Optional[float], Optional[float]]:
        raise NotImplementedError

    def _bootstrap_input(self, input_path: str, n_samples: int) -> None:
        pass
