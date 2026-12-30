"""Reading the checkpoints this code writes."""
from typing import Any

import torch


def load_own(path: str, map_location: Any = None) -> Any:
    """torch.load for a file this code wrote: dataclass and optimizer state need weights_only=False from torch 2.6."""
    return torch.load(path, map_location=map_location, weights_only=False)
