"""Per-input selectors: K_exploit picks the model ranks first plus K_explore uniform picks, returned as row indices."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


class ConfigSet:
    """One input's configurations. A system overrides what the rule it runs reads."""
    size: int
    device: Any

    def scores(self) -> torch.Tensor:
        """(size,) predictions on `device`; lower is better."""
        raise NotImplementedError

    def embeddings(self) -> np.ndarray:
        """(size, dim) float32 configuration embeddings."""
        raise NotImplementedError

    def query(self) -> np.ndarray:
        """(1, dim) float32 embedding of the input."""
        raise NotImplementedError


class PerInputSelector:
    """K_exploit + K_explore picks, or all if fewer; uniform on bootstrap, at K_exploit = 0 and in this base class."""

    def __init__(self, k_exploit: int, k_explore: int):
        self.k_exploit = int(k_exploit)
        self.k_explore = int(k_explore)

    def select(self, configs: ConfigSet, bootstrap: bool = False) -> torch.Tensor:
        n, k = configs.size, self.k_exploit + self.k_explore
        if n <= k:
            return torch.arange(n, device=configs.device)
        if bootstrap or self.k_exploit == 0:
            return torch.randperm(n, device=configs.device)[:k]
        return self.exploit_explore(configs, n)

    def exploit_explore(self, configs: ConfigSet, n: int) -> torch.Tensor:
        return torch.randperm(n, device=configs.device)[:self.k_exploit + self.k_explore]


class UniformPerInputSelector(PerInputSelector):
    """Uniform in every round."""

    def select(self, configs: ConfigSet, bootstrap: bool = False) -> torch.Tensor:
        return super().select(configs, bootstrap=True)


class TopKExploreSelector(PerInputSelector):
    """The K_exploit lowest predicted, then K_explore uniform from the rest (torch's generator)."""

    def exploit_explore(self, configs: ConfigSet, n: int) -> torch.Tensor:
        pred = configs.scores()
        exploit_idx = torch.topk(pred, min(self.k_exploit, n), largest=False).indices
        mask = torch.ones(n, dtype=torch.bool, device=pred.device)
        mask[exploit_idx] = False
        remaining = mask.nonzero(as_tuple=True)[0]
        k_explore = min(self.k_explore, remaining.size(0))
        if k_explore > 0:
            perm = torch.randperm(remaining.size(0), device=pred.device)[:k_explore]
            return torch.cat([exploit_idx, remaining[perm]])
        return exploit_idx


class NeighbourExploreSelector(PerInputSelector):
    """The query's K_exploit nearest rows (index.nearest), then K_explore uniform ones from Python's random."""

    def __init__(self, k_exploit: int, k_explore: int, index: Any):
        super().__init__(k_exploit, k_explore)
        self.index = index

    def exploit_explore(self, configs: ConfigSet, n: int) -> torch.Tensor:
        exploit_idx = list(self.index.nearest(configs.embeddings(), configs.query(), min(self.k_exploit, n)))
        taken = set(exploit_idx)
        remaining = [j for j in range(n) if j not in taken]
        explore_idx = random.sample(remaining, min(self.k_explore, len(remaining)))
        return torch.tensor(exploit_idx + explore_idx, dtype=torch.long, device=configs.device)
