"""Logic shared by the pipelines; subclasses provide _cfg, the program lists, schedule_space and device."""
import math
from typing import Dict, List, Tuple
import re

import numpy as np
import torch


class _TPUGraphsPipelineMixin:
    _PROG_TYPE_RE = re.compile(r'_-?[0-9a-f]{8,16}\.npz$', re.IGNORECASE)

    @staticmethod
    def _program_type(filename: str) -> str:
        return _TPUGraphsPipelineMixin._PROG_TYPE_RE.sub('', filename)

    def _farthest_point(
        self, features: torch.Tensor, n: int, K: int, seed_idx: int,
    ) -> torch.Tensor:
        """Farthest-point sampling on feature vectors."""
        feats_np = features.cpu().numpy()  # (n, D)
        selected = [seed_idx]
        diff = feats_np - feats_np[seed_idx]
        min_dists = np.sum(diff ** 2, axis=1)
        min_dists[seed_idx] = -np.inf

        for _ in range(min(K - 1, n - 1)):
            next_idx = int(np.argmax(min_dists))
            selected.append(next_idx)
            diff = feats_np - feats_np[next_idx]
            new_dists = np.sum(diff ** 2, axis=1)
            min_dists = np.minimum(min_dists, new_dists)
            min_dists[next_idx] = -np.inf

        return torch.tensor(selected, dtype=torch.long, device=self.device)

    def _topk_exploit_explore(
        self, pred: torch.Tensor, n: int, K_exploit: int, K_explore: int,
    ) -> torch.Tensor:
        """Top-K_exploit by lowest predicted + K_explore random from rest."""
        k_exploit = min(K_exploit, n)
        exploit_idx = torch.topk(pred, k_exploit, largest=False).indices
        mask = torch.ones(n, dtype=torch.bool, device=pred.device)
        mask[exploit_idx] = False
        remaining = mask.nonzero(as_tuple=True)[0]
        k_explore = min(K_explore, remaining.size(0))
        if k_explore > 0:
            perm = torch.randperm(remaining.size(0), device=pred.device)[:k_explore]
            return torch.cat([exploit_idx, remaining[perm]])
        return exploit_idx

    def _select_ucb(self, prog_idx: int, n: int, K: int) -> torch.Tensor:
        if not hasattr(self, "_cfg_ucb_visits"):
            self._cfg_ucb_visits: Dict[tuple, int] = {}
            self._cfg_ucb_sum_rt: Dict[tuple, float] = {}
            self._cfg_ucb_total: int = 0

        c = float(self._cfg.get("ucb_c", 1.0))

        if self._cfg_ucb_total == 0:
            return torch.randperm(n, device=self.device)[:K]

        log_total = math.log(max(self._cfg_ucb_total, 1))
        scores = torch.zeros(n)
        for j in range(n):
            visits = self._cfg_ucb_visits.get((prog_idx, j), 0)
            if visits == 0:
                scores[j] = float("inf")
            else:
                mean_rt = self._cfg_ucb_sum_rt[(prog_idx, j)] / visits
                scores[j] = -mean_rt + c * math.sqrt(log_total / visits)

        return torch.topk(scores, min(K, n)).indices.to(self.device)

    def _update_ucb(self, prog_idx: int, config_indices: torch.Tensor, runtimes: torch.Tensor) -> None:
        """Update UCB state after training on a program's selected configs."""
        if not hasattr(self, "_cfg_ucb_visits"):
            self._cfg_ucb_visits = {}
            self._cfg_ucb_sum_rt = {}
            self._cfg_ucb_total = 0

        for config_j, rt in zip(config_indices.cpu().tolist(), runtimes.cpu().tolist()):
            key = (prog_idx, config_j)
            self._cfg_ucb_visits[key] = self._cfg_ucb_visits.get(key, 0) + 1
            self._cfg_ucb_sum_rt[key] = self._cfg_ucb_sum_rt.get(key, 0.0) + rt
            self._cfg_ucb_total += 1

    def _update_sa(self, prog_idx: int, config_indices: torch.Tensor, runtimes: torch.Tensor) -> None:
        """Record observed runtimes for SA."""
        if not hasattr(self, "_sa_observed"):
            self._sa_observed = {}
        for config_j, rt in zip(config_indices.cpu().tolist(), runtimes.cpu().tolist()):
            self._sa_observed[(prog_idx, config_j)] = rt

    def _center_and_skew(self, runtimes: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """Median when Fisher-Pearson |g1| exceeds _skew_threshold, else the mean (also for n < 3 or zero variance)."""
        n = runtimes.numel()
        mean = runtimes.mean()
        if n < 3:
            return mean, False
        diff = runtimes - mean
        m2 = (diff * diff).mean()
        if m2 <= 0:
            return mean, False
        m3 = (diff * diff * diff).mean()
        g1 = m3 / (m2 ** 1.5)
        if g1.abs().item() > self._skew_threshold:
            return runtimes.median(), True
        return mean, False

    def get_schedule_space(self):
        return self.schedule_space

    def get_train_inputs(self) -> List[str]:
        return [prog["filepath"] for prog in self._train_programs]

    def get_val_inputs(self) -> List[str]:
        return [prog["filepath"] for prog in self._val_programs]
