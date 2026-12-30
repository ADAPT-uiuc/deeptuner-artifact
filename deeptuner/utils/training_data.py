"""Abstract base classes for training data loaders across systems."""

import abc
import os
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainingSample:
    """Base training sample; subclass to add system-specific fields."""
    matrix_name: str
    runtime_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            'matrix_name': self.matrix_name,
            'runtime_ms': self.runtime_ms
        }


class TrainingDataLoader(abc.ABC):
    """Abstract loader interface for system-specific training data."""

    def __init__(self, training_data_path: str):
        self.training_data_path = Path(training_data_path)
        if not self.training_data_path.exists():
            raise FileNotFoundError(f"Training data path does not exist: {training_data_path}")

    @abc.abstractmethod
    def load_matrix_list(self, list_file: str) -> List[str]:
        """Load matrix names from a split text file (e.g. train.txt)."""
        raise NotImplementedError

    @abc.abstractmethod
    def parse_schedule_line(self, line: str) -> Dict[str, Any]:
        """Parse a schedule line into a parameter dict."""
        raise NotImplementedError

    @abc.abstractmethod
    def load_matrix_data(self, matrix_name: str) -> List[Dict[str, Any]]:
        """Load all schedule records for a matrix."""
        raise NotImplementedError

    @abc.abstractmethod
    def create_training_sample(self, matrix_name: str, schedule_data: Dict[str, Any]) -> TrainingSample:
        """Construct a TrainingSample from a parsed schedule dict."""
        raise NotImplementedError

    def load_training_data(self, split: str = 'train') -> List[TrainingSample]:
        """Load all samples for a split ('train', 'validation', 'test', 'total')."""
        list_file = f"{split}.txt"
        matrix_names = self.load_matrix_list(list_file)

        training_samples = []
        for matrix_name in matrix_names:
            try:
                schedules = self.load_matrix_data(matrix_name)
                for schedule in schedules:
                    sample = self.create_training_sample(matrix_name, schedule)
                    training_samples.append(sample)
            except FileNotFoundError as e:
                print(f"Warning: Skipping matrix {matrix_name}: {e}")
                continue

        return training_samples

    def load_all_data(self) -> Dict[str, List[TrainingSample]]:
        """Load all splits; returns a dict of split name to samples."""
        splits = ['train', 'validation', 'test', 'total']
        data = {}

        for split in splits:
            try:
                data[split] = self.load_training_data(split)
                print(f"Loaded {len(data[split])} samples for {split} split")
            except FileNotFoundError:
                print(f"Warning: {split}.txt not found, skipping")
                data[split] = []

        return data

    def to_dataframe(self, samples: List[TrainingSample]) -> pd.DataFrame:
        data = []
        for sample in samples:
            data.append(sample.to_dict())
        return pd.DataFrame(data)

    def get_statistics(self, samples: List[TrainingSample]) -> Dict[str, Any]:
        """Return summary stats (count, runtimes min/max/mean, unique matrices)."""
        if not samples:
            return {}

        runtimes = [s.runtime_ms for s in samples]
        matrix_names = list(set(s.matrix_name for s in samples))

        return {
            'total_samples': len(samples),
            'unique_matrices': len(matrix_names),
            'min_runtime': min(runtimes),
            'max_runtime': max(runtimes),
            'mean_runtime': sum(runtimes) / len(runtimes),
            'matrices': matrix_names
        }


def load_training_data_from_config(config: Dict[str, Any], system_name: str) -> Dict[str, List[TrainingSample]]:
    """Load all splits via the registered trainer for a system."""
    system_config = config.get(system_name, {})
    training_config = system_config.get('training_data', {})
    training_path = training_config.get('path')

    if not training_path:
        raise ValueError(f"{system_name}.training_data.path not specified in config")

    try:
        from ..core.registry import get_trainer_class
        trainer_class = get_trainer_class(system_name)
        temp_trainer = trainer_class()
        temp_trainer.training_data = temp_trainer._load_training_data_only(config)
        return temp_trainer.training_data
    except KeyError:
        raise ValueError(f"Unknown system: {system_name}")


class TrainingDataProvider:
    """Registry for per-system TrainingDataLoader classes."""

    _loaders = {}

    @classmethod
    def register_loader(cls, system_name: str, loader_class: type):
        cls._loaders[system_name] = loader_class

    @classmethod
    def create_loader(cls, system_name: str, training_data_path: str) -> TrainingDataLoader:
        if system_name not in cls._loaders:
            raise ValueError(f"No training data loader registered for system: {system_name}")

        loader_class = cls._loaders[system_name]
        return loader_class(training_data_path)

    @classmethod
    def list_systems(cls) -> List[str]:
        return list(cls._loaders.keys())
