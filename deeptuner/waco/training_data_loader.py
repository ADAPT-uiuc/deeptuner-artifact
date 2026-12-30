"""Training data loader for WACO SpMM cost model."""

import os
import pandas as pd
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass

from ..utils.training_data import TrainingDataLoader, TrainingSample as BaseTrainingSample
from .schedule_space import WacoSpmmScheduleSpace


@dataclass
class WacoTrainingSample(BaseTrainingSample):
    isplit: int
    ksplit: int
    jsplit: int
    rankorder: List[str]
    fusion_flags: List[int]
    paridx: str
    parnum: int
    pchunk: int

    def to_dict(self) -> Dict[str, Any]:
        base_dict = super().to_dict()
        base_dict.update({
            'isplit': self.isplit,
            'ksplit': self.ksplit,
            'jsplit': self.jsplit,
            'rankorder': ' '.join(self.rankorder),
            'fusion_flags': ' '.join(map(str, self.fusion_flags)),
            'paridx': self.paridx,
            'parnum': self.parnum,
            'pchunk': self.pchunk
        })
        return base_dict


class WacoTrainingDataLoader(TrainingDataLoader):
    def __init__(self, training_data_path: str, schedule_space: Optional[WacoSpmmScheduleSpace] = None):
        super().__init__(training_data_path)
        self.collected_data_dir = self.training_data_path / "collected_data"

        if schedule_space is None:
            self.schedule_space = WacoSpmmScheduleSpace(cfg={})
        else:
            self.schedule_space = schedule_space

    def load_matrix_list(self, list_file: str) -> List[str]:
        """Load matrix names from train.txt / validation.txt / test.txt."""
        list_path = self.training_data_path / list_file
        if not list_path.exists():
            raise FileNotFoundError(f"List file not found: {list_path}")

        with open(list_path, 'r') as f:
            matrix_names = [line.strip() for line in f if line.strip()]
        return matrix_names

    def parse_schedule_line(self, line: str) -> Dict:
        """Parse "isplit ksplit ... pchunk = runtime" into a dict with runtime_ms."""
        parts = line.strip().split(' = ')
        if len(parts) != 2:
            raise ValueError(f"Invalid schedule line format: {line}")

        schedule_part = parts[0]
        runtime_part = parts[1]
        assignment = self.schedule_space.parse_schedule_string(schedule_part)
        assignment['runtime_ms'] = float(runtime_part)
        return {
            'isplit': assignment['isplit'],
            'ksplit': assignment['ksplit'],
            'jsplit': assignment['jsplit'],
            'rankorder': assignment['r'],
            'fusion_flags': assignment['f'],
            'paridx': assignment['pidx'],
            'parnum': assignment['pnum'],
            'pchunk': assignment['pchunk'],
            'runtime_ms': assignment['runtime_ms']
        }

    def load_matrix_data(self, matrix_name: str) -> List[Dict[str, Any]]:
        """Load all schedule records for a matrix from collected_data/<matrix_name>.txt."""
        data_file = self.collected_data_dir / f"{matrix_name}.txt"
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")

        schedules = []
        with open(data_file, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        schedule = self.parse_schedule_line(line)
                        schedule['matrix_name'] = matrix_name
                        schedules.append(schedule)
                    except ValueError as e:
                        print(f"Warning: Skipping invalid line in {matrix_name}: {e}")
                        continue
        return schedules

    def create_training_sample(self, matrix_name: str, schedule_data: Dict[str, Any]) -> WacoTrainingSample:
        return WacoTrainingSample(
            matrix_name=matrix_name,
            isplit=schedule_data['isplit'],
            ksplit=schedule_data['ksplit'],
            jsplit=schedule_data['jsplit'],
            rankorder=schedule_data['rankorder'],
            fusion_flags=schedule_data['fusion_flags'],
            paridx=schedule_data['paridx'],
            parnum=schedule_data['parnum'],
            pchunk=schedule_data['pchunk'],
            runtime_ms=schedule_data['runtime_ms']
        )

    def load_all_data(self) -> Dict[str, List[WacoTrainingSample]]:
        return super().load_all_data()

    def to_dataframe(self, samples: List[WacoTrainingSample]) -> pd.DataFrame:
        return pd.DataFrame([s.to_dict() for s in samples])

    def get_statistics(self, samples: List[WacoTrainingSample]) -> Dict[str, Any]:
        return super().get_statistics(samples)


def load_training_data_from_config(config: Dict[str, Any]) -> Dict[str, List[WacoTrainingSample]]:
    from deeptuner.utils.training_data import load_training_data_from_config as base_load
    return base_load(config, 'waco')


from deeptuner.utils.training_data import TrainingDataProvider
TrainingDataProvider.register_loader('waco', WacoTrainingDataLoader)

if __name__ == "__main__":
    config = {
        'waco': {
            'training_data': {
                'path': os.path.join(os.environ['DEEPTUNER_DATA'], 'inputs', 'waco', 'training_data')
            }
        }
    }

    try:
        data = load_training_data_from_config(config)
        print("Training data loaded successfully!")

        for split, samples in data.items():
            if samples:
                loader = WacoTrainingDataLoader("")
                stats = loader.get_statistics(samples)
                print(f"\n{split.upper()} split statistics:")
                for key, value in stats.items():
                    print(f"  {key}: {value}")

    except Exception as e:
        print(f"Error loading training data: {e}")
