"""TPUGraphs tile training pipeline: each program has its own config space, so on_epoch_end selects per program."""

from __future__ import annotations

import csv
import logging
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from ..evaluation import looks
from ..training import ActiveLearningPipeline, TrainingConfig
from ..training.selectors.per_input import (ConfigSet, NeighbourExploreSelector, PerInputSelector,
                                          TopKExploreSelector, UniformPerInputSelector)
from ..utils import execution_db
from ..utils.config import training_config_kwargs_from_yaml, al_config_kwargs_from_yaml
from . import run_records
from .cost_model import TPUGraphsCostModel, TPUGraphsModelConfig
from .hnsw_backend import ForkIndex, require_fork
from .pipeline_base import _TPUGraphsPipelineMixin
from .selection_records import SelectionRecorder, load_selection_union, save_selection_union

logger = logging.getLogger(__name__)


def create_tpugraphs_training_config(cfg: Dict[str, Any], training_type: str = 'offline') -> TrainingConfig:
    """Create a TrainingConfig from a YAML config dict (used by TPUGraphsTrainer)."""
    kwargs = training_config_kwargs_from_yaml(cfg, 'tpugraphs', training_type)
    if training_type == 'activelearn':
        kwargs.update(al_config_kwargs_from_yaml(cfg, 'tpugraphs'))
    return TrainingConfig(**kwargs)


def list_mle_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """ListMLE: Plackett-Luce negative log-likelihood of the true ranking, on negated predictions (lower is faster)."""
    sorted_indices = target.argsort()  # ascending runtime (best first)
    sorted_scores = (-pred)[sorted_indices]  # negated: a lower prediction scores higher
    rev_logsumexp = torch.logcumsumexp(sorted_scores.flip(0), dim=0).flip(0)
    return (rev_logsumexp - sorted_scores).mean()


def pairwise_hinge_loss(pred: torch.Tensor, target: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Pairwise hinge loss: relu(margin - (pred_i - pred_j)) over pairs with target_i > target_j, mean over the grid."""
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)      # [i, j] = pred_i - pred_j
    target_diff = target.unsqueeze(1) - target.unsqueeze(0)  # [i, j] = target_i - target_j
    mask = (target_diff > 0).float()
    hinge = F.relu(margin - pred_diff) * mask
    return hinge.mean()


class _ProgramConfigs(ConfigSet):
    """What the core selectors read about one program."""

    def __init__(self, pipeline: "TPUGraphsTrainingPipeline", prog: Dict):
        self.pipeline, self.prog = pipeline, prog
        self.size, self.device = prog["n_configs"], pipeline.device

    def scores(self) -> torch.Tensor:
        return self.pipeline._score_all_configs(self.prog)

    def embeddings(self) -> np.ndarray:
        # Late-join schedule embeddings: [n, hidden_dim]
        return (self.pipeline.model.schedule_encoder(self.prog["config_feat"])
                .detach().cpu().numpy().astype(np.float32))

    def query(self) -> np.ndarray:
        prog = self.prog
        return (self.pipeline.model.get_graph_embedding(prog["node_feat"], prog["node_opcode"], prog["edge_index"])
                .detach().cpu().numpy().reshape(1, -1).astype(np.float32))


class TPUGraphsTrainingPipeline(_TPUGraphsPipelineMixin, ActiveLearningPipeline):

    @property
    def _cfg(self):
        return self._tpugraphs_cfg

    def __init__(
        self,
        config: TrainingConfig,
        training_data_path: str,
        dataset_path: str,
        cfg: Dict[str, Any],
    ):
        self.cfg = cfg
        self._system_name = "tpugraphs"
        self._program_name = "default"
        self._tpugraphs_cfg = cfg.get("tpugraphs", {})

        seed = int(self._tpugraphs_cfg.get("seed", 42))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(seed)
        random.seed(seed)

        self._accumulation_steps = int(self._tpugraphs_cfg.get("accumulation_steps", 128))
        self._list_mle_weight = float(self._tpugraphs_cfg.get("list_mle_weight", 1.0))
        self._mse_weight = float(self._tpugraphs_cfg.get("mse_weight", 0.02))
        self._pairwise_hinge_weight = float(self._tpugraphs_cfg.get("pairwise_hinge_weight", 0.0))
        self._grad_clip = float(self._tpugraphs_cfg.get("grad_clip", 1.0))
        self._top_k_error_k = int(self._tpugraphs_cfg.get("top_k_error_k", 10))
        self._skew_threshold = float(self._tpugraphs_cfg.get("skew_threshold", 1.0))
        eval_topks = self._tpugraphs_cfg.get("eval_topks")
        if eval_topks:
            self._EVAL_TOPKS = tuple(int(k) for k in eval_topks)
        self._K_exploit = int(self._tpugraphs_cfg.get("K_exploit", 10))
        self._K_explore = int(self._tpugraphs_cfg.get("K_explore", 5))
        self._hnsw_M = int(self._tpugraphs_cfg.get("hnsw_M", 16))
        self._hnsw_ef_construction = int(self._tpugraphs_cfg.get("hnsw_ef_construction", 200))
        self._hnsw_ef_query = int(self._tpugraphs_cfg.get("hnsw_ef_query", 50))
        self._graph_batch_size = int(self._tpugraphs_cfg.get("graph_batch_size", 16))

        if config.active_selector in ("hnsw", "knn"):
            self._tpugraphs_cfg = {**self._tpugraphs_cfg, "late_join": True}

        self._train_dir = self._tpugraphs_cfg.get("train_data_dir", "")
        self._val_dir = self._tpugraphs_cfg.get("val_data_dir", "")
        self._test_dir = self._tpugraphs_cfg.get("test_data_dir", "")

        # Filled by load_training_data().
        self._train_programs: List[Dict] = []
        self._val_programs: List[Dict] = []
        self._test_programs: List[Dict] = []

        self._selected: Dict[int, torch.Tensor] = {}

        self._sampled_matrix: Optional[torch.Tensor] = None

        # What the round's record is built from
        self._round_selection: Dict[str, Any] = {}
        self._round_passes: List[Dict[str, Any]] = []
        self._looks_by_round: List[Dict[str, Any]] = []
        self._branch_start_epoch = 0

        self.schedule_space = None
        self._executor = None
        self._training_csv_path = os.path.join(training_data_path or "", "collected_data.csv")
        self._val_csv_path = os.path.join(training_data_path or "", "collected_data_val.csv")

        super().__init__(config, training_data_path or "", dataset_path or "")
        self._open_run_db()
        if config.active_selector == "hnsw" and self._K_exploit > 0:
            require_fork()

        source_run = self._tpugraphs_cfg.get("selection_source_run")
        self._replay_pool = None
        self._selection_recorder = None
        if source_run:
            if config.active_selector != "all":
                raise ValueError("A fixed selection pool requires selector='all'")
            arrays = load_selection_union(source_run, self._train_programs)
            save_selection_union(self.model_save_dir, self._train_programs, arrays)
            self._replay_pool = {
                i: torch.as_tensor(indices, dtype=torch.long, device=self.device)
                for i, indices in enumerate(arrays)
            }
            pool_size = sum(len(indices) for indices in arrays)
            logger.info("Fixed selection pool: %d configs across %d programs from %s",
                        pool_size, len(arrays), source_run)
            self._tpugraphs_cfg["selection_pool_size"] = pool_size
            self._tpugraphs_cfg["selection_pool_sizes_by_program"] = {
                program["filename"]: len(arrays[i])
                for i, program in enumerate(self._train_programs)
            }
            with open(os.path.join(self.model_save_dir, "selection_pool_sizes.csv"),
                      "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("filename", "selected_configs", "total_configs"))
                for i, program in enumerate(self._train_programs):
                    writer.writerow((program["filename"], len(arrays[i]), program["n_configs"]))
        elif config.active_selector != "all":
            self._selection_recorder = SelectionRecorder(self.model_save_dir, self._train_programs)
            logger.info("Recording exact config selections in %s/selections", self.model_save_dir)

        # Saved at init, so a crashed run still has it.
        self._save_run_config()

    def _save_run_config(self) -> None:
        """Write TrainingConfig + tpugraphs cfg to run_config.json."""
        import json
        from dataclasses import asdict
        run_config = {
            "training_config": asdict(self.config),
            "tpugraphs_cfg": self._tpugraphs_cfg,
        }
        path = os.path.join(self.model_save_dir, "run_config.json")
        with open(path, "w") as f:
            json.dump(run_config, f, indent=2, default=str)
        logger.info("Run config saved: %s", path)

    def run_record_extra(self) -> Dict[str, Any]:
        return run_records.run_info(self.model_save_dir, self._train_dir, self.device)

    def _open_run_db(self) -> None:
        """Open the run's own measurement DB unless DEEPTUNER_DB is set; labels are dataset lookups and get no row."""
        if execution_db._global_db is None and not os.environ.get("DEEPTUNER_DB"):
            execution_db._global_db = execution_db.ExecutionDatabase(os.path.join(self.model_save_dir, "execution.db"))
        execution_db.get_global_db().set_run(self.run_id)

    def train(self, resume_from: Optional[str] = None) -> None:
        """The core loop. resume_from restores model, optimizer and epoch from a checkpoint and re-runs that epoch."""
        looks.require_writable()
        looks.sealed_list()
        if resume_from:
            self._branch_start_epoch, _, _ = self.load_checkpoint(resume_from)
        super().train()

    def _run_rounds(self, start_epoch: int, *args: Any) -> None:
        super()._run_rounds(self._branch_start_epoch or start_epoch, *args)

    def _install_signal_handlers(self) -> None:
        """None, as on the source branch: a stopped run has no checkpoint to resume and starts again."""
        return None

    def _checkpoint_round(self, epoch: int) -> None:
        """A round record instead of the core's resume checkpoint: this system cannot be resumed from one."""
        run_records.write_round(self.model_save_dir, {
            "round": epoch,
            "selection": self._round_selection,
            "passes": self._round_passes,
            "training_and_eval_s": round(self._epoch_training_times[-1], 3),
            "end_s": self._rounds[-1]["end_s"],
        })

    def _log_validation_look(self, stats: Dict[str, Any]) -> None:
        """One look per split per run: every round scores validation and test."""
        for split, key, programs in (("validation", "val", self._val_programs), ("test", "test", self._test_programs)):
            if not programs:
                continue
            desc = looks.describe_inputs([p["filepath"] for p in programs])
            looks.append(f"training-{split}", looks.split_of(desc, split), **desc, run_id=self.run_id,
                         run_dir=self.model_save_dir, config_sha256=looks.command_config_sha256(),
                         metric=f"top-k error per round, k = {list(self._EVAL_TOPKS)}",
                         values=[r[key]["topk_err"] for r in self._looks_by_round],
                         rounds=stats.get("epochs_completed"), completion_reason=stats.get("completion_reason"))

    def load_training_data(self) -> None:
        self._train_programs = self._load_npz_programs(self._train_dir)
        self._val_programs = self._load_npz_programs(self._val_dir)
        self._test_programs = self._load_npz_programs(self._test_dir)
        logger.info(
            "Loaded programs: train=%d  val=%d  test=%d",
            len(self._train_programs), len(self._val_programs), len(self._test_programs),
        )

        for progs in (self._train_programs, self._val_programs, self._test_programs):
            for prog in progs:
                for key in ("node_feat", "node_opcode", "edge_index", "config_feat", "runtime"):
                    prog[key] = prog[key].to(self.device)

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1024**3
            logger.info("GPU memory after data preload: %.2f GB", alloc)

        self.train_loader = None
        self.val_loader = None

        max_configs = max((p["n_configs"] for p in self._train_programs), default=0)
        self._sampled_matrix = torch.zeros(
            len(self._train_programs), max_configs,
            dtype=torch.bool, device=self.device,
        )

    def create_model(self):
        late_join = bool(self._tpugraphs_cfg.get("late_join", True))
        self._tpugraphs_cfg["late_join"] = late_join

        _HNSW_DIM = 64
        if self.config.active_selector == "hnsw":
            override = int(self._tpugraphs_cfg.get("input_encoder_hidden_dim", _HNSW_DIM))
            if override != _HNSW_DIM:
                raise ValueError(
                    f"selector='hnsw' requires hidden_dim={_HNSW_DIM} "
                    f"(space_ip.h hardcodes {_HNSW_DIM}), got {override}"
                )

        model_cfg = TPUGraphsModelConfig()
        model_cfg.late_join = late_join
        model_cfg.device = str(self.device)
        self.model = TPUGraphsCostModel(model_cfg, self._tpugraphs_cfg)

        if self.config.active_selector == "hnsw":
            actual = model_cfg.input_encoder_hidden_dims[0]
            if actual != _HNSW_DIM:
                raise ValueError(
                    f"selector='hnsw' requires input_encoder_hidden_dims[0]={_HNSW_DIM}, "
                    f"got {actual}"
                )

        self.model.to(self.device)
        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info("Model parameters: %d", n_params)
        if self.config.use_torch_compile and hasattr(torch, 'compile'):
            self.model = torch.compile(self.model)
            logger.info("torch.compile enabled")
        return self.model

    def _score_all_configs(self, prog: Dict) -> torch.Tensor:
        """Run full model on all configs for one program. Returns (n,) predictions."""
        return self._predict_program_configs(prog)

    def _predict_program_configs(
        self, prog: Dict, config_indices: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Predict runtimes for one program over all or selected configs."""
        config_feat = (
            prog["config_feat"]
            if config_indices is None
            else prog["config_feat"][config_indices]
        )
        return self.model(prog["node_feat"], prog["node_opcode"], config_feat, prog["edge_index"],)

    def _collate_programs(
        self,
        progs: List[Dict],
        config_indices: List[torch.Tensor],
    ) -> Optional[Dict]:
        """B programs of equal K as one block-diagonal graph (schedules [K, total_N, 24]); None when the K differ."""
        K = config_indices[0].size(0)
        if any(ci.size(0) != K for ci in config_indices):
            return None
        B = len(progs)
        node_counts = [p["node_feat"].size(0) for p in progs]
        total_N = sum(node_counts)

        node_feat   = torch.cat([p["node_feat"]   for p in progs])
        node_opcode = torch.cat([p["node_opcode"] for p in progs])

        edge_parts, offset = [], 0
        for prog in progs:
            edge_parts.append(prog["edge_index"] + offset)
            offset += prog["node_feat"].size(0)
        edge_index = torch.cat(edge_parts, dim=1)

        batch_vec = torch.cat([
            torch.full((n,), i, dtype=torch.long, device=self.device)
            for i, n in enumerate(node_counts)
        ])

        config_feats = [progs[i]["config_feat"][config_indices[i]] for i in range(B)]

        if self.model.uses_early_join:
            sched_feat = torch.zeros(K, total_N, 24, dtype=node_feat.dtype, device=self.device)
            off = 0
            for cf, n in zip(config_feats, node_counts):
                sched_feat[:, off:off + n, :] = cf.unsqueeze(1).expand(K, n, -1)
                off += n
        else:
            sched_feat = None  # late-join uses config_feats directly

        runtimes = torch.stack([progs[i]["runtime"][config_indices[i]] for i in range(B)])

        return dict(
            node_feat=node_feat, node_opcode=node_opcode, edge_index=edge_index,
            batch=batch_vec, sched_feat=sched_feat, config_feats=config_feats,
            runtimes=runtimes, K=K, B=B,
        )

    def _predict_batch(self, collated: Dict) -> torch.Tensor:
        """[B, K] predictions: one model() call (early join), or a batched GNN then per-program scoring (late join)."""
        K, B = collated["K"], collated["B"]
        if self.model.uses_early_join:
            preds = self.model(
                collated["node_feat"], collated["node_opcode"],
                collated["sched_feat"], collated["edge_index"],
                batch=collated["batch"],
            )
            return preds.view(K, B).t()
        else:
            graph_embs = self.model.input_encoder(
                collated["node_feat"], collated["node_opcode"], collated["edge_index"],
                batch=collated["batch"],
            )  # [B, hidden_dim]
            return torch.stack([
                self.model.runtime_predictor(
                    self.model.combiner(
                        graph_embs[i],
                        self.model.schedule_encoder(collated["config_feats"][i]),
                    )
                )
                for i in range(B)
            ])  # [B, K]

    def _create_criterion(self):
        return nn.L1Loss()

    def _compute_loss(self, pred: torch.Tensor, runtime: torch.Tensor) -> torch.Tensor:
        """Weighted sum of the ListMLE, MSE and pairwise hinge losses."""
        loss = torch.tensor(0.0, device=pred.device)
        if self._list_mle_weight > 0:
            loss = loss + self._list_mle_weight * list_mle_loss(pred, runtime)
        if self._mse_weight > 0:
            loss = loss + self._mse_weight * F.mse_loss(pred, runtime)
        if self._pairwise_hinge_weight > 0:
            loss = loss + self._pairwise_hinge_weight * pairwise_hinge_loss(pred, runtime)
        return loss

    def train_epoch(self, epoch: int) -> float:
        """One loss and backward per program; the optimizer steps every accumulation_steps programs."""
        self.model.train()
        self.optimizer.zero_grad()

        total_loss = 0.0
        n_programs = 0
        n_steps = 0
        accum = self._accumulation_steps
        n_total = len(self._train_programs)
        n_batches = (n_total + accum - 1) // accum

        indices = torch.randperm(n_total).tolist()
        selector_name = self.config.active_selector

        pbar = tqdm(
            range(n_batches), desc=f"  Train epoch {epoch}",
            unit="batch", leave=False, dynamic_ncols=True,
        )
        for batch_idx in pbar:
            batch_start = batch_idx * accum
            batch_end = min(batch_start + accum, n_total)
            batch_indices = indices[batch_start:batch_end]

            valid_items = [
                (pi, self._selected[pi])
                for pi in batch_indices
                if pi in self._selected
            ]

            batch_loss = 0.0
            batch_count = 0
            gbs = self._graph_batch_size

            for sub_start in range(0, len(valid_items), gbs):
                sub_items = valid_items[sub_start:sub_start + gbs]
                sub_idxs  = [pi for pi, _ in sub_items]
                sub_progs = [self._train_programs[pi] for pi in sub_idxs]
                sub_ci    = [ci for _, ci in sub_items]

                collated = self._collate_programs(sub_progs, sub_ci)

                if collated is None:
                    # The K differ: each program on its own.
                    for prog, ci, pi in zip(sub_progs, sub_ci, sub_idxs):
                        runtimes = prog["runtime"][ci]
                        pred = self._predict_program_configs(prog, ci)
                        loss = self._compute_loss(pred, runtimes)
                        loss.backward()
                        batch_loss += loss.item()
                        batch_count += 1
                        if selector_name == "ucb":
                            self._update_ucb(pi, ci, runtimes)
                        elif selector_name == "sa":
                            self._update_sa(pi, ci, runtimes)
                else:
                    B = collated["B"]
                    preds_BK = self._predict_batch(collated)  # [B, K]
                    total_loss_sub = sum(
                        self._compute_loss(preds_BK[i], collated["runtimes"][i])
                        for i in range(B)
                    )
                    (total_loss_sub / B).backward()
                    batch_loss += total_loss_sub.item() / B
                    batch_count += B
                    for i in range(B):
                        runtimes_i = collated["runtimes"][i]
                        if selector_name == "ucb":
                            self._update_ucb(sub_idxs[i], sub_ci[i], runtimes_i)
                        elif selector_name == "sa":
                            self._update_sa(sub_idxs[i], sub_ci[i], runtimes_i)

            if batch_count > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self._grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad()
                n_steps += 1
                total_loss += batch_loss
                n_programs += batch_count

            pbar.set_postfix(
                loss=f"{batch_loss / max(batch_count, 1):.4f}",
                avg=f"{total_loss / max(n_programs, 1):.4f}",
                steps=n_steps,
            )

        mean_loss = total_loss / max(n_programs, 1)
        self._round_passes.append({"train_loss": mean_loss, "optimizer_steps": n_steps})
        return mean_loss

    _EVAL_TOPKS = (1, 5, 10)
    def validate_epoch(self, epoch: int) -> float:
        val = self._evaluate_programs(self._val_programs, "Eval val")
        test = self._evaluate_programs(self._test_programs, "Eval test")

        parts = [f"Epoch {epoch}"]
        parts.append(f"val_loss={val['loss']:.4f}")
        for k, err in zip(self._EVAL_TOPKS, val["topk_err"]):
            parts.append(f"val_top{k}_err={err:.4f}")
        for k, sp_m, sp_b in zip(self._EVAL_TOPKS, val["topk_speedup_mean"], val["topk_speedup_best"]):
            parts.append(f"val_top{k}_speedup_mean={sp_m:.4f}")
            parts.append(f"val_top{k}_speedup_best={sp_b:.4f}")
        for k, sp_f in zip(self._EVAL_TOPKS, val["topk_speedup_vs_fastest"]):
            parts.append(f"val_top{k}_speedup_vs_fastest={sp_f:.4f}")
        parts.append(f"val_frac_median={val['frac_median']:.4f}")
        parts.append(f"test_loss={test['loss']:.4f}")
        for k, err in zip(self._EVAL_TOPKS, test["topk_err"]):
            parts.append(f"test_top{k}_err={err:.4f}")
        for k, sp_m, sp_b in zip(self._EVAL_TOPKS, test["topk_speedup_mean"], test["topk_speedup_best"]):
            parts.append(f"test_top{k}_speedup_mean={sp_m:.4f}")
            parts.append(f"test_top{k}_speedup_best={sp_b:.4f}")
        for k, sp_f in zip(self._EVAL_TOPKS, test["topk_speedup_vs_fastest"]):
            parts.append(f"test_top{k}_speedup_vs_fastest={sp_f:.4f}")
        parts.append(f"test_frac_median={test['frac_median']:.4f}")
        logger.info("  ".join(parts))
        sys.stderr.write("\n")
        record = {split: {k: res[k] for k in ("loss", "topk_err", "topk_speedup_mean", "topk_speedup_best",
                                              "topk_speedup_vs_fastest")}
                  for split, res in (("val", val), ("test", test))}
        self._looks_by_round.append(record)
        if self._round_passes:
            self._round_passes[-1].update(record)
        return val["loss"]

    def _evaluate_programs(self, programs: List[Dict], desc: str) -> Dict[str, Any]:
        """Loss, top-k error (best_topk / best_all - 1) and geomean top-k speedups over programs."""
        self.model.eval()
        nk = len(self._EVAL_TOPKS)
        n_progs = len(programs)
        if n_progs == 0:
            return {
                "loss": 0.0,
                "topk_err": [0.0] * nk,
                "topk_speedup_mean": [1.0] * nk,
                "topk_speedup_best": [1.0] * nk,
                "topk_speedup_vs_fastest": [1.0] * nk,
                "frac_median": 0.0,
                "per_type": {},
                "per_program_topk_best": {},
            }

        total_loss = 0.0
        total_topk_errors = [0.0] * nk
        # Sums of log(speedup), for the geometric mean.
        sum_log_speedup_mean = [0.0] * nk
        sum_log_speedup_best = [0.0] * nk
        sum_log_speedup_vs_fastest = [0.0] * nk
        median_used = 0
        per_type_accum: Dict[str, Dict] = {}
        per_program_topk_best: Dict[str, Dict[int, float]] = {}

        with torch.no_grad():
            for prog in programs:
                pred = self._predict_program_configs(prog)
                runtimes = prog["runtime"]
                total_loss += self._compute_loss(pred, runtimes).item()

                n = pred.size(0)
                best_all = runtimes.min()
                center, used_median = self._center_and_skew(runtimes)
                median_used += int(used_median)

                prog_type = self._program_type(prog["filename"])
                pt = per_type_accum.setdefault(prog_type, {"top1": 0.0, "top5": 0.0, "n": 0})
                pt["n"] += 1

                max_k_clamped = min(max(self._EVAL_TOPKS), n)
                sorted_indices = torch.topk(pred, max_k_clamped, largest=False).indices
                for j, k in enumerate(self._EVAL_TOPKS):
                    k_clamped = min(k, n)
                    topk_indices = sorted_indices[:k_clamped]
                    topk_runtimes = runtimes[topk_indices]
                    best_topk = topk_runtimes.min()
                    per_program_topk_best.setdefault(prog["filename"], {})[k] = best_topk.item()
                    err = (best_topk / best_all).item() - 1.0
                    total_topk_errors[j] += err
                    if k == 1:
                        pt["top1"] += err
                    elif k == 5:
                        pt["top5"] += err
                    sum_log_speedup_mean[j] += math.log((center / topk_runtimes.mean()).item())
                    sum_log_speedup_best[j] += math.log((center / best_topk).item())
                    sum_log_speedup_vs_fastest[j] += math.log((best_all / best_topk).item())

        return {
            "loss": total_loss / n_progs,
            "topk_err": [t / n_progs for t in total_topk_errors],
            "topk_speedup_mean": [math.exp(s / n_progs) for s in sum_log_speedup_mean],
            "topk_speedup_best": [math.exp(s / n_progs) for s in sum_log_speedup_best],
            "topk_speedup_vs_fastest": [math.exp(s / n_progs) for s in sum_log_speedup_vs_fastest],
            "frac_median": median_used / n_progs,
            "per_type": {
                t: {
                    "top1_err": d["top1"] / d["n"],
                    "top5_err": d["top5"] / d["n"],
                    "n": d["n"],
                }
                for t, d in per_type_accum.items()
            },
            "per_program_topk_best": per_program_topk_best,
        }

    def _load_weights_for_eval(self, path: str) -> None:
        """Load weights from a checkpoint dict ('model_state_dict') or a bare state_dict; optimizer state is ignored."""
        obj = torch.load(path, map_location=self.device)
        state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
        self.model.load_state_dict(state)
        logger.info("Loaded eval weights from %s", path)

    def evaluate(self, eval_csv: Optional[str] = None) -> Dict[str, Any]:
        """One evaluation pass on validation and test, no training; eval_csv also writes a per-program breakdown."""
        looks.require_writable()
        splits = (("validation", self._val_programs), ("test", self._test_programs))
        for split, programs in splits:
            looks.check([p["filepath"] for p in programs], what=f"{split} program")

        self.model.eval()
        val = self._evaluate_programs(self._val_programs, "Eval val")
        test = self._evaluate_programs(self._test_programs, "Eval test")

        for (split, programs), res in zip(splits, (val, test)):
            if programs:
                desc = looks.describe_inputs([p["filepath"] for p in programs])
                looks.append("eval", looks.split_of(desc, split), **desc, run_dir=self.model_save_dir,
                             config_sha256=looks.command_config_sha256(),
                             metric=f"top-k error, k = {list(self._EVAL_TOPKS)}", values=res["topk_err"])

        for split_name, res in (("val", val), ("test", test)):
            logger.info("=== %s evaluation (loss=%.4f, frac_median=%.3f) ===",
                        split_name, res["loss"], res["frac_median"])
            header = (f"  {'k':>4}  {'err':>10}  {'speedup_mean':>14}  {'speedup_best':>14}"
                      f"  {'speedup_vs_fastest':>18}")
            logger.info(header)
            logger.info("  " + "-" * (len(header) - 2))
            for k, err, sm, sb, sf in zip(
                self._EVAL_TOPKS, res["topk_err"],
                res["topk_speedup_mean"], res["topk_speedup_best"],
                res["topk_speedup_vs_fastest"],
            ):
                logger.info("  %4d  %10.4f  %14.4f  %14.4f  %18.4f", k, err, sm, sb, sf)

        if test["per_type"]:
            logger.info("=== test per-program-type (top-1 / top-5 error) ===")
            logger.info("  %-44s  %10s  %10s  %6s", "program_type", "top1_err", "top5_err", "n")
            logger.info("  " + "-" * 78)
            for prog_type, pt in sorted(test["per_type"].items()):
                logger.info("  %-44s  %10.4f  %10.4f  %6d",
                            prog_type, pt["top1_err"], pt["top5_err"], pt["n"])

        if eval_csv:
            self._dump_eval_csv(eval_csv)

        return {"val": val, "test": test}

    def _dump_eval_csv(self, path: str) -> None:
        """Write a per-program breakdown of center/skew/speedups to a CSV."""
        import csv as _csv
        fieldnames = ["split", "filename", "n_configs", "center", "used_median"]
        for k in self._EVAL_TOPKS:
            fieldnames += [f"top{k}_err", f"top{k}_speedup_mean", f"top{k}_speedup_best",
                           f"top{k}_speedup_vs_fastest"]

        with torch.no_grad(), open(path, "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for split_name, programs in (("val", self._val_programs), ("test", self._test_programs)):
                for prog in programs:
                    pred = self._predict_program_configs(prog)
                    runtimes = prog["runtime"]
                    n = pred.size(0)
                    best_all = runtimes.min()
                    center, used_median = self._center_and_skew(runtimes)
                    row = {
                        "split": split_name,
                        "filename": prog["filename"],
                        "n_configs": n,
                        "center": center.item(),
                        "used_median": int(used_median),
                    }
                    max_k_clamped = min(max(self._EVAL_TOPKS), n)
                    sorted_indices = torch.topk(pred, max_k_clamped, largest=False).indices
                    for k in self._EVAL_TOPKS:
                        k_clamped = min(k, n)
                        topk_indices = sorted_indices[:k_clamped]
                        topk_runtimes = runtimes[topk_indices]
                        best_topk = topk_runtimes.min()
                        row[f"top{k}_err"] = (best_topk / best_all).item() - 1.0
                        row[f"top{k}_speedup_mean"] = (center / topk_runtimes.mean()).item()
                        row[f"top{k}_speedup_best"] = (center / best_topk).item()
                        row[f"top{k}_speedup_vs_fastest"] = (best_all / best_topk).item()
                    writer.writerow(row)
        logger.info("Per-program eval breakdown written: %s", path)

    def get_candidate_pool(self, epoch: int) -> List[str]:
        # Unused: on_epoch_end selects per program.
        return []

    def get_input_embedding(self, input_path: str) -> Optional[np.ndarray]:
        # Unused: on_epoch_end selects per program.
        return None

    def execute_schedule(
        self, input_name: str, input_path: str, schedule_str: str,
        timeout_hint_ms: float = 0,
    ) -> Tuple[Optional[float], Optional[float]]:
        # Unused: runtimes are read from the .npz files.
        return None, None

    _MODEL_BASED_SELECTORS = {
        "greedy", "exhaustive", "thompson", "farthest",
        "epsilon_greedy", "hnsw", "knn",
    }

    def on_epoch_end(self, epoch: int) -> None:
        """Select K configs per program using the configured selector strategy."""
        sys.stderr.write("\n")
        started = time.monotonic()
        self._round_passes = []
        K = self._K_exploit + self._K_explore
        selector_name = self.config.active_selector
        use_random = (
            selector_name == "random"
            or (epoch == 0 and selector_name in self._MODEL_BASED_SELECTORS)
        )

        self._selected = {}

        if selector_name == "hnsw" and not use_random and self._K_exploit > 0:
            self._fork_index().export(self.model.runtime_predictor)

        was_training = self.model.training
        needs_model = not use_random and selector_name not in ("ucb", "sa", "diversity", "all")

        if needs_model:
            self.model.eval()

        core = self._core_selector(selector_name)

        with torch.no_grad():
            for i, prog in enumerate(tqdm(
                self._train_programs, desc=f"  Selection (epoch {epoch})",
                unit="prog", leave=False, dynamic_ncols=True,
            )):
                n = prog["n_configs"]
                if selector_name == "all":
                    self._selected[i] = (
                        self._replay_pool[i] if self._replay_pool is not None
                        else torch.arange(n, device=self.device)
                    )
                    continue
                if core is not None:
                    self._selected[i] = core.select(_ProgramConfigs(self, prog), bootstrap=use_random)
                    continue
                if n <= K:
                    self._selected[i] = torch.arange(n, device=self.device)
                    continue

                if use_random:
                    self._selected[i] = torch.randperm(n, device=self.device)[:K]
                    continue

                self._selected[i] = self._select_k_for_program(
                    prog, i, n, K, epoch, selector_name
                )

        if was_training:
            self.model.train()

        if self._selection_recorder is not None:
            self._selection_recorder.record(epoch, self._selected)

        epoch_total = 0
        epoch_hits = 0
        for prog_idx, config_indices in self._selected.items():
            already_seen = self._sampled_matrix[prog_idx, config_indices]
            epoch_hits += already_seen.sum().item()
            epoch_total += config_indices.size(0)
            self._sampled_matrix[prog_idx, config_indices] = True

        epoch_new = epoch_total - epoch_hits
        epoch_cache = epoch_hits
        epoch_hit_rate = epoch_hits / max(epoch_total, 1)
        total_unique_samples = int(self._sampled_matrix.sum().item())
        total_configs = sum(p["n_configs"] for p in self._train_programs)
        coverage = total_unique_samples / max(total_configs, 1)

        self._epoch_hit_rates.append(epoch_hit_rate)
        self._epoch_sample_counts.append(total_unique_samples)

        effective = "random (epoch 0 fallback)" if use_random else selector_name
        k_str = "all" if selector_name == "all" else str(K)
        logger.info(
            "Selection: epoch=%d, effective=%s, K=%s, "
            "epoch_total=%d, epoch_new=%d, epoch_cache=%d, "
            "epoch_hit_rate=%.3f, total_unique_samples=%d/%d (%.1f%% coverage)",
            epoch, effective, k_str,
            epoch_total, epoch_new, epoch_cache,
            epoch_hit_rate, total_unique_samples, total_configs, coverage * 100,
        )
        self._round_selection = {
            "effective_selector": effective, "K": k_str, "labels_read": epoch_total, "new": epoch_new,
            "seen_before": epoch_cache, "hit_rate": epoch_hit_rate, "unique_labels": total_unique_samples,
            "total_labels": total_configs, "coverage": coverage, "seconds": round(time.monotonic() - started, 3),
        }

    def _core_selector(self, selector_name: str) -> Optional[PerInputSelector]:
        """The core selector for the rules that live there; None for the ones kept in this package."""
        kx, ke = self._K_exploit, self._K_explore
        if selector_name == "random":
            return UniformPerInputSelector(kx, ke)
        if selector_name in ("greedy", "exhaustive"):
            return TopKExploreSelector(kx, ke)
        if selector_name == "hnsw":
            return NeighbourExploreSelector(kx, ke, self._fork_index() if kx > 0 else None)
        return None

    def _fork_index(self) -> ForkIndex:
        return ForkIndex(self.model_save_dir, self._hnsw_M, self._hnsw_ef_construction, self._hnsw_ef_query)

    def _select_k_for_program(
        self, prog: Dict, prog_idx: int, n: int, K: int, epoch: int, selector_name: str,
    ) -> torch.Tensor:
        K_exploit = self._K_exploit
        K_explore = self._K_explore
        device = self.device

        if K_exploit == 0:
            return torch.randperm(n, device=device)[:K]

        if selector_name in ("farthest", "thompson"):
            pred = self._score_all_configs(prog)

            if selector_name == "thompson":
                noise = torch.randn_like(pred) * pred.std().clamp(min=1e-6)
                return self._topk_exploit_explore(pred + noise, n, K_exploit, K_explore)

            elif selector_name == "farthest":
                seed_idx = int(pred.argmin().item())
                config_feat = prog["config_feat"]  # (n, 24)
                return self._farthest_point(config_feat, n, K, seed_idx)

        elif selector_name == "epsilon_greedy":
            eps_start = float(self._tpugraphs_cfg.get("epsilon_start", 1.0))
            eps_end = float(self._tpugraphs_cfg.get("epsilon_end", 0.1))
            decay = int(self._tpugraphs_cfg.get("epsilon_decay_epochs", 20))
            frac = min(epoch / max(decay, 1), 1.0)
            eps = eps_start + (eps_end - eps_start) * frac
            if random.random() < eps:
                return torch.randperm(n, device=device)[:K]
            pred = self._score_all_configs(prog)
            return self._topk_exploit_explore(pred, n, K_exploit, K_explore)

        elif selector_name == "ucb":
            return self._select_ucb(prog_idx, n, K)

        elif selector_name == "sa":
            return self._select_sa(prog, prog_idx, n, K, epoch)

        elif selector_name == "diversity":
            config_feat = prog["config_feat"]  # (n, 24)
            seed_idx = random.randrange(n)
            return self._farthest_point(config_feat, n, K, seed_idx)

        elif selector_name == "knn":
            return self._select_knn_for_program(prog, n, K_exploit, K_explore)

        return torch.randperm(n, device=device)[:K]

    def _select_knn_for_program(
        self, prog: Dict, n: int, K_exploit: int, K_explore: int,
    ) -> torch.Tensor:
        """Exact cosine kNN (late join): the K_exploit configs nearest the graph embedding plus K_explore random."""
        # Schedule embeddings: [n, hidden_dim]
        sched_embs = (
            self.model.schedule_encoder(prog["config_feat"])
            .detach().cpu().numpy().astype(np.float32)
        )
        graph_emb = (
            self.model.get_graph_embedding(
                prog["node_feat"], prog["node_opcode"], prog["edge_index"]
            ).detach().cpu().numpy().astype(np.float32)
        )

        sched_norms = np.linalg.norm(sched_embs, axis=1, keepdims=True).clip(min=1e-8)
        graph_norm  = np.linalg.norm(graph_emb).clip(min=1e-8)
        sims = (sched_embs / sched_norms) @ (graph_emb / graph_norm)  # [n]

        k_exploit = min(K_exploit, n)
        exploit_idx = np.argpartition(sims, -k_exploit)[-k_exploit:]
        exploit_idx = exploit_idx[np.argsort(sims[exploit_idx])[::-1]].tolist()

        exploit_set = set(exploit_idx)
        remaining = [j for j in range(n) if j not in exploit_set]
        explore_idx = random.sample(remaining, min(K_explore, len(remaining)))

        return torch.tensor(exploit_idx + explore_idx, dtype=torch.long, device=self.device)

    def _select_sa(self, prog: Dict, prog_idx: int, n: int, K: int, epoch: int) -> torch.Tensor:
        if not hasattr(self, "_sa_current"):
            self._sa_current: Dict[int, List[int]] = {}
            self._sa_observed: Dict[tuple, float] = {}  # (prog_idx, config_idx) -> runtime

        T_start = float(self._tpugraphs_cfg.get("sa_T_start", 1.0))
        T_end = float(self._tpugraphs_cfg.get("sa_T_end", 0.01))
        decay = int(self._tpugraphs_cfg.get("sa_decay_epochs", 50))
        n_proposals = int(self._tpugraphs_cfg.get("sa_n_proposals", 5))

        frac = min(epoch / max(decay, 1), 1.0)
        T = T_start * (T_end / T_start) ** frac

        current = self._sa_current.get(prog_idx)
        if current is None or len(current) != K:
            current = torch.randperm(n)[:K].tolist()
            self._sa_current[prog_idx] = current
            return torch.tensor(current, dtype=torch.long, device=self.device)

        config_feat_np = prog["config_feat"].cpu().numpy()  # (n, 24)
        proposed = list(current)
        proposed_set = set(proposed)
        for _ in range(n_proposals):
            swap_pos = random.randrange(len(proposed))
            old_idx = proposed[swap_pos]
            old_vec = config_feat_np[old_idx]
            best_dist, best_idx = float("inf"), None
            for j in range(n):
                if j in proposed_set:
                    continue
                dist = np.linalg.norm(old_vec - config_feat_np[j])
                if dist < best_dist:
                    best_dist, best_idx = dist, j
            if best_idx is not None:
                proposed_set.discard(old_idx)
                proposed_set.add(best_idx)
                proposed[swap_pos] = best_idx

        current_cost = sum(self._sa_observed.get((prog_idx, j), 0.0) for j in current)
        proposed_cost = sum(self._sa_observed.get((prog_idx, j), 0.0) for j in proposed)

        has_data = any((prog_idx, j) in self._sa_observed for j in current)
        if not has_data:
            self._sa_current[prog_idx] = proposed
            return torch.tensor(proposed, dtype=torch.long, device=self.device)

        delta = proposed_cost - current_cost
        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-10)):
            self._sa_current[prog_idx] = proposed
            return torch.tensor(proposed, dtype=torch.long, device=self.device)
        else:
            return torch.tensor(current, dtype=torch.long, device=self.device)

    @staticmethod
    def _load_npz_programs(data_dir: str) -> List[Dict]:
        programs = []
        if not data_dir or not os.path.isdir(data_dir):
            return programs
        for filename in sorted(os.listdir(data_dir)):
            if not filename.endswith(".npz"):
                continue
            filepath = os.path.join(data_dir, filename)
            with np.load(filepath) as data:
                node_feat = torch.tensor(data["node_feat"], dtype=torch.float)
                node_opcode = torch.tensor(data["node_opcode"], dtype=torch.long)
                edge_index = torch.tensor(data["edge_index"], dtype=torch.long).t().contiguous()
                config_feat = torch.tensor(data["config_feat"], dtype=torch.float)
                runtime_raw = torch.tensor(data["config_runtime"], dtype=torch.float)
                normalizers = torch.tensor(data["config_runtime_normalizers"], dtype=torch.float)

            runtime = runtime_raw / normalizers

            programs.append({
                "node_feat": node_feat,
                "node_opcode": node_opcode,
                "edge_index": edge_index,
                "config_feat": config_feat,
                "runtime": runtime,
                "n_configs": config_feat.shape[0],
                "filename": filename,
                "filepath": filepath,
            })
        return programs
