"""The WACO training pipeline."""

import hashlib
import math
import os
import json
import numpy as np
import pandas as pd
import torch
from deeptuner.utils.torch_io import load_own
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from typing import Dict, List, Any, Optional, Tuple
import logging
import MinkowskiEngine as ME

from ..training import ActiveLearningPipeline, TrainingConfig
from ..training.active_learning.ranking import make_ranking_pairs, weighted_ranking_loss
from ..spaces import Schedule
from ..core.executors import ExecutionResult
from ..utils.execution_db import NoMeasurementContext, failure_reason, get_global_db, SessionDatabase
from ..training.selectors import CandidateSelector
from .cost_model import WacoCostModel, WacoModelConfig
from .schedule_space import WacoSpmmScheduleSpace, WacoSddmmScheduleSpace, WacoSpmvScheduleSpace, space_mode
from . import generator_space as gen_space
from .utils import get_schedules_dir

_SCHEDULE_SPACE_CLASSES = {
    'spmm':  WacoSpmmScheduleSpace,
    'sddmm': WacoSddmmScheduleSpace,
    'spmv':  WacoSpmvScheduleSpace,
}
from .executor import WacoExecutor
from ..utils.config import ConfigError
from ..evaluation import looks

_MAX_NNZ = 30_000_000


def _load_csr_to_coo(csr_path: str):
    """Read a binary CSR file: [rows, cols, nnz, row_ptr(rows+1), col_indices(nnz)]; raises if nnz exceeds _MAX_NNZ."""
    csr = np.fromfile(csr_path, dtype='<i4')
    looks.check_bytes(csr_path, memoryview(csr))
    rows, cols, nnz = int(csr[0]), int(csr[1]), int(csr[2])
    if nnz > _MAX_NNZ:
        raise ValueError(
            f"Matrix too large: nnz={nnz:,} exceeds limit of {_MAX_NNZ:,}. "
            f"({rows:,} × {cols:,}, file={os.path.basename(csr_path)})"
        )
    row_ptr     = csr[3 : 3 + rows + 1].astype(np.int64)
    col_indices = csr[3 + rows + 1 : 3 + rows + 1 + nnz].astype(np.int32)
    row_indices = np.repeat(np.arange(rows, dtype=np.int32), np.diff(row_ptr))
    coords_tensor   = torch.from_numpy(np.stack([row_indices, col_indices], axis=1)).int()
    features_tensor = torch.ones((nnz, 1), dtype=torch.float32)
    return rows, cols, nnz, coords_tensor, features_tensor


def _now() -> str:
    """Local wall-clock time with its UTC offset, for request and arrival times in records."""
    from datetime import datetime
    return datetime.now().astimezone().isoformat()

def read_headers(path: str) -> Dict[str, Tuple[int, int, int]]:
    """A headers file (write_headers): name, rows, cols, nnz per line, tab-separated, after a title line."""
    out: Dict[str, Tuple[int, int, int]] = {}
    with open(path) as f:
        title = f.readline().rstrip("\n").split("\t")
        if title != ["name", "rows", "cols", "nnz"]:
            raise ValueError(f"{path}: not a headers file (title {title})")
        for line in f:
            name, rows, cols, nnz = line.rstrip("\n").split("\t")
            out[name] = (int(rows), int(cols), int(nnz))
    return out


def write_headers(names: List[str], dataset_path: str, out_path: str) -> int:
    """Write each listed matrix's file header (rows, cols, nnz) to out_path; a missing file is refused."""
    rows = []
    for name in names:
        p = os.path.join(dataset_path, f"{name}.csr")
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: no such matrix")
        h = np.fromfile(p, count=3, dtype='<i4')
        rows.append(f"{name}\t{int(h[0])}\t{int(h[1])}\t{int(h[2])}\n")
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        f.write("name\trows\tcols\tnnz\n")
        f.writelines(rows)
    os.replace(tmp, out_path)
    return len(rows)


class SparseMatrixDataset(Dataset):
    """Dataset for loading sparse matrices, following original WACO structure."""

    def __init__(self, matrix_names: List[str], dataset_path: str,
                 standardize: Optional[Dict[str, float]] = None,
                 headers: Optional[Dict[str, Tuple[int, int, int]]] = None):
        """standardize: the training list's shape statistics (None: this list's); headers replace file headers."""
        _logger = logging.getLogger(__name__)
        self.dataset_path = dataset_path
        self.headers = headers
        valid_names = []
        for name in matrix_names:
            header = self._header(name)
            if header is None:
                valid_names.append(name)   # missing file caught later by __getitem__
                continue
            if len(header) == 3 and int(header[2]) > _MAX_NNZ:
                _logger.warning(
                    f"SparseMatrixDataset: excluding '{name}' — "
                    f"nnz={int(header[2]):,} exceeds limit of {_MAX_NNZ:,}"
                )
            else:
                valid_names.append(name)
        self.matrix_names = valid_names

        if standardize is not None:
            missing = sorted({"mean_rows", "std_rows", "mean_cols", "std_cols", "mean_nnzs", "std_nnzs"}
                             - set(standardize))
            if missing:
                raise ValueError(f"SparseMatrixDataset: standardize lacks {missing}")
            self.standardize = dict(standardize)
            self.standardize_source = "given"
        else:
            self.standardize = self._compute_standardization_stats()
            self.standardize_source = "own list"

    def _header(self, name: str):
        """(rows, cols, nnz) from the headers given, else the file's first three int32 values; None without a file."""
        if self.headers is not None:
            if name not in self.headers:
                raise ValueError(f"SparseMatrixDataset: {name} is not in the headers given")
            return np.asarray(self.headers[name], dtype='<i4')
        csr_path = os.path.join(self.dataset_path, f"{name}.csr")
        if not os.path.exists(csr_path):
            return None
        return np.fromfile(csr_path, count=3, dtype='<i4')

    def _compute_standardization_stats(self):
        """The shape features' mean and std over the list; a listed matrix without a file or header is refused."""
        total_rows, total_cols, total_nnzs = [], [], []
        missing = []
        for matrix_name in self.matrix_names:
            csr = self._header(matrix_name)
            if csr is None:
                missing.append(matrix_name)
                continue
            total_rows.append(csr[0])
            total_cols.append(csr[1])
            total_nnzs.append(csr[2])
        if missing:
            raise ValueError(f"SparseMatrixDataset: {len(missing)} of {len(self.matrix_names)} listed matrices "
                             f"have no file under {self.dataset_path} (first: {missing[0]}); the list's "
                             f"statistics need every header: give training_data.headers")

        if not total_rows:
            return {
                "mean_rows": 1000, "std_rows": 1000,
                "mean_cols": 1000, "std_cols": 1000,
                "mean_nnzs": 10000, "std_nnzs": 10000
            }

        return {
            "mean_rows": np.mean(total_rows),
            "std_rows": np.std(total_rows),
            "mean_cols": np.mean(total_cols),
            "std_cols": np.std(total_cols),
            "mean_nnzs": np.mean(total_nnzs),
            "std_nnzs": np.std(total_nnzs)
        }

    def __len__(self):
        return len(self.matrix_names)

    def __getitem__(self, idx):
        matrix_name = self.matrix_names[idx]
        csr_path = os.path.join(self.dataset_path, f"{matrix_name}.csr")

        if not os.path.exists(csr_path):
            raise FileNotFoundError(f"Matrix file not found: {csr_path}")

        rows, cols, nnz, coords_tensor, features_tensor = _load_csr_to_coo(csr_path)

        shape_features = torch.tensor([
            (rows - self.standardize["mean_rows"]) / (self.standardize["std_rows"] + 1e-8),
            (cols - self.standardize["mean_cols"]) / (self.standardize["std_cols"] + 1e-8),
            (nnz  - self.standardize["mean_nnzs"]) / (self.standardize["std_nnzs"] + 1e-8)
        ]).float().unsqueeze(0)  # (1, 3)

        return {
            "mtxname": matrix_name,
            "coordinates": coords_tensor,
            "features": features_tensor,
            "shape": shape_features
        }


class ScheduleDataset(Dataset):
    """Loads (schedule_tensor, runtime) pairs for one matrix from the session DB."""

    def __init__(self, matrix_name: str, schedule_space, session_db,
                 min_epoch: Optional[int] = None,
                 is_val: bool = False):
        self.matrix_name = matrix_name
        self.schedule_space = schedule_space
        self.session_db = session_db
        self.min_epoch = min_epoch
        self.is_val = is_val
        self._load_schedule_data()

    def __len__(self):
        return len(self.schedules)

    def __getitem__(self, idx):
        return self.schedules[idx], self.runtimes[idx]

    def _load_schedule_data(self):
        schedules = []
        runtimes = []

        if self.session_db is None:
            import logging
            logging.getLogger(__name__).warning(
                f"ScheduleDataset: session_db is None for matrix '{self.matrix_name}' "
                f"({'val' if self.is_val else 'train'}) — returning empty dataset"
            )
            self.schedules = torch.empty((0, 46), dtype=torch.float32)
            self.runtimes = torch.empty((0, 1), dtype=torch.float32)
            return

        try:
            if self.is_val:
                rows = self.session_db.get_val_samples(
                    self.matrix_name, min_epoch=self.min_epoch
                )
            else:
                rows = self.session_db.get_train_samples(
                    self.matrix_name,
                    min_epoch=self.min_epoch,
                )

            for schedule_str, runtime in rows:
                schedule_str = str(schedule_str).strip()
                runtime = float(runtime)
                try:
                    assignment = self.schedule_space.parse_schedule_string(schedule_str)
                    schedule_vector = self.schedule_space.encode_to_vector(assignment)
                    schedules.append(schedule_vector)
                    runtimes.append([runtime])
                except (ValueError, IndexError, KeyError):
                    continue

        except Exception:
            self.schedules = torch.empty((0, 46), dtype=torch.float32)
            self.runtimes = torch.empty((0, 1), dtype=torch.float32)
            return

        if schedules:
            self.schedules = torch.from_numpy(
                np.stack(schedules, axis=0).astype(np.float32)
            )
            self.runtimes = torch.from_numpy(
                np.stack(runtimes, axis=0).astype(np.float32)
            ) / 1000.0
        else:
            self.schedules = torch.empty((0, 46), dtype=torch.float32)
            self.runtimes = torch.empty((0, 1), dtype=torch.float32)

def collate_fn(list_data):
    """Collate function for sparse matrix data, following original WACO."""
    coords_batch, features_batch, labels_batch = ME.utils.sparse_collate(
        [d["coordinates"] for d in list_data],
        [d["features"] for d in list_data],
        [d.get("label", torch.tensor([[0]])) for d in list_data],
    )

    mtxnames_batch = [d["mtxname"] for d in list_data]
    shapes_batch = torch.stack([d["shape"] for d in list_data])

    return mtxnames_batch, coords_batch, features_batch, shapes_batch


class GeneratorPicker:
    """An input's random picks in the generators' space, seeded by run, purpose, input and round; the pool is unused."""

    def __init__(self, pipeline: "WacoTrainingPipeline", input_path: str, purpose: str, rnd: int):
        self.pipeline, self.input_path, self.purpose, self.rnd = pipeline, input_path, purpose, rnd

    def select(self, model, input_emb, pool, k: int, excluded=None) -> List[str]:
        import random
        p = self.pipeline
        name = p.get_input_name(self.input_path)
        rows, cols, _ = p._header(name)
        rng = random.Random(p._generator_seed(f"{self.purpose}:{name}", self.rnd))
        return gen_space.draw_lines(p._program_name, rows, cols, k, rng, p._encode_assignment, excluded or ())


class WacoTrainingPipeline(ActiveLearningPipeline):
    def __init__(self, config: TrainingConfig, training_data_path: str, dataset_path: str, cfg: Dict[str, Any],
                 resume: Optional[Any] = None):
        """resume: a ResumeSpec to continue a run."""
        self.cfg = cfg

        program_name = cfg.get('waco', {}).get('program', 'spmm')
        self.schedule_space = self._make_schedule_space(program_name, cfg.get('waco', {}))

        self._executor = None
        self._program_binary = None
        self._timeout_sec = None
        self._system_name = cfg.get('system', {}).get('name', 'waco')
        self._program_name = cfg.get('waco', {}).get('program', 'spmm')
        self._schedules_dir = None

        self._matrix_dims: Dict[str, Tuple[int, int, int]] = {}

        self._schedule_emb_cache: Dict[str, np.ndarray] = {}

        self._bootstrap_samples: set = set()

        super().__init__(config, training_data_path, dataset_path, resume=resume)

        self.training_data_path = training_data_path
        self.dataset_path = dataset_path

        self.on_training_init_complete()

    def _make_schedule_space(self, program: str, waco_cfg: Dict[str, Any]):
        """The schedule space for `program`; overridden by subclasses, as the init hooks draw from it in __init__."""
        space_cls = _SCHEDULE_SPACE_CLASSES.get(program)
        if space_cls is None:
            raise ValueError(f"no WACO schedule space for program {program!r}; "
                             f"known: {sorted(_SCHEDULE_SPACE_CLASSES)}")
        check_space_config(waco_cfg, program)
        return space_cls(cfg=waco_cfg)

    def _generator(self) -> bool:
        return bool(getattr(self.schedule_space, 'generator', False))

    def _header(self, input_name: str) -> Tuple[int, int, int]:
        """(rows, cols, nnz) from a matrix's .csr header, cached."""
        cache = self.__dict__.setdefault('_headers', {})
        if input_name not in cache:
            h = np.fromfile(os.path.join(self.dataset_path, f"{input_name}.csr"), count=3, dtype='<i4')
            if len(h) != 3:
                raise ValueError(f"{input_name}.csr has no header")
            cache[input_name] = (int(h[0]), int(h[1]), int(h[2]))
        return cache[input_name]

    def _generator_shapes(self) -> List[Tuple[str, int, int]]:
        """(name, rows, cols) of every training and validation matrix: what pools are drawn over."""
        train = set(self.train_dataset.matrix_names)
        names = list(self.train_dataset.matrix_names) + [m for m in self.val_dataset.matrix_names if m not in train]
        return [(m, *self._header(m)[:2]) for m in names]

    def _generator_seed(self, purpose: str, rnd: int) -> int:
        """A seed for one generator draw: the run's for this purpose and round, else one from the global stream."""
        import random
        from ..utils import derive_seed
        s = derive_seed(getattr(self.config, 'seed', None), 'generator', purpose, rnd)
        return s if s is not None else random.getrandbits(32)

    def _encode_assignment(self, a: Dict[str, Any]) -> str:
        return self.schedule_space.encode_line(a)

    def _sample_random_schedules(self, n: int, exclude=None) -> List[str]:
        """The round's pool: the space's sampler, or generator_space.pool_lines seeded by the round."""
        if not self._generator():
            return super()._sample_random_schedules(n, exclude)
        rnd = getattr(self, '_pool_round', 0)
        calls = self.__dict__.setdefault('_pool_calls', {})
        calls[rnd] = calls.get(rnd, 0) + 1
        seed = self._generator_seed(f"pool:{calls[rnd]}", rnd)
        lines, comp = gen_space.pool_lines(self._program_name, self._generator_shapes(), n, seed,
                                           self._encode_assignment, exclude or ())
        self.logger.info(f"Candidate pool draw (generator, round {rnd}): {len(lines)} schedules; {comp}")
        return lines

    def random_picker(self, selector, input_path: str, purpose: str):
        """In the generators' space, an input's random picks are draws for that input."""
        if not self._generator():
            return selector
        return GeneratorPicker(self, input_path, purpose, getattr(self, '_selection_round', 0))

    def check_checkpoint(self, state: Dict[str, Any], source: str) -> None:
        """Refuse weights written for another shape of the model, before anything is loaded."""
        from .cost_model import check_state_dict
        check_state_dict(self.model, state, source)

    def load_training_data(self):
        """Load training data following original WACO structure."""
        self.logger.info("Loading training data...")

        train_file = os.path.join(self.training_data_path, "train.txt")
        val_file = os.path.join(self.training_data_path, "validation.txt")

        with open(train_file, 'r') as f:
            train_matrices = [line.strip() for line in f if line.strip()]

        with open(val_file, 'r') as f:
            val_matrices = [line.strip() for line in f if line.strip()]

        self.logger.info(f"Loaded {len(train_matrices)} training matrices")
        self.logger.info(f"Loaded {len(val_matrices)} validation matrices")

        hdr = ((self.cfg.get('waco') or {}).get('training_data') or {}).get('headers')
        self.train_dataset = SparseMatrixDataset(train_matrices, self.dataset_path,
                                                 headers=read_headers(hdr) if hdr else None)
        self.val_dataset = SparseMatrixDataset(val_matrices, self.dataset_path,
                                               standardize=self.train_dataset.standardize)

        self.train_loader = DataLoader(
            self.train_dataset, 
            batch_size=1,
            shuffle=True, 
            collate_fn=collate_fn
        )
        self.val_loader = DataLoader(
            self.val_dataset, 
            batch_size=1,
            shuffle=False, 
            collate_fn=collate_fn
        )

    def create_model(self) -> WacoCostModel:
        self.logger.info("Creating WACO cost model...")

        training_cfg = self.cfg.get('waco', {}).get('training', {})
        model_cfg = training_cfg.get('model', {})

        model_config = WacoModelConfig(
            embedding_dim=model_cfg.get('embedding_dim', 128),
            hidden_dim=model_cfg.get('hidden_dim', 64),
            in_channels=model_cfg.get('in_channels', 1),
            out_channels=model_cfg.get('out_channels', 1),
            D=model_cfg.get('D', 2),
            inplanes=model_cfg.get('inplanes', 32),
            layer_nums=model_cfg.get('layer_nums', 14),
            tables=str(model_cfg.get('tables', 'current')),
        )
        if model_config.tables != 'current':
            self.logger.info(f"WACO model tables: {model_config.tables} (split and chunk embeddings sized as "
                             "the checkpoints written before the 26-row table)")

        # program_name selects the schedule encoder.
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        self.model = WacoCostModel(model_config, program_name=program_name)
        self.model.to(self.device)

        if getattr(self.config, 'use_torch_compile', False):
            if hasattr(torch, 'compile'):
                self.model = torch.compile(self.model)
                self.logger.info("torch.compile enabled")
            else:
                self.logger.warning("use_torch_compile=true but torch.compile is not available (requires PyTorch 2.0+); skipping")

        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        self.logger.info(f"Model created with {total_params} total parameters")
        self.logger.info(f"Trainable parameters: {trainable_params}")

    def _weighted_loss(
        self,
        pred1: torch.Tensor,
        pred2: torch.Tensor,
        sign: torch.Tensor,
        true1: torch.Tensor,
        true2: torch.Tensor,
    ) -> torch.Tensor:
        return weighted_ranking_loss(
            pred1, pred2, sign, true1, true2,
            self.criterion, self.criterion_none,
            self.config.weighted_loss, self.config.weighted_loss_scale,
        )

    def prepare_mini_epochs(self, epoch: int) -> None:
        """Snapshot train and val datasets from the DB so all mini-epoch passes see the same data."""
        min_train_epoch, _ = self._compute_min_epoch(epoch)
        if getattr(self.config, 'active_val_mode', 'iterative') == 'fixed':
            min_val_epoch = 0
        else:
            min_val_epoch = min_train_epoch

        self._train_snapshot: Dict[str, ScheduleDataset] = {}
        for batch in self.train_loader:
            for mtxname in batch[0]:
                if mtxname not in self._train_snapshot:
                    self._train_snapshot[mtxname] = ScheduleDataset(
                        matrix_name=mtxname,
                        schedule_space=self.schedule_space,
                        session_db=self._session_db,
                        min_epoch=min_train_epoch,
                    )

        self._val_snapshot: Dict[str, ScheduleDataset] = {}
        for batch in self.val_loader:
            for mtxname in batch[0]:
                if mtxname not in self._val_snapshot:
                    self._val_snapshot[mtxname] = ScheduleDataset(
                        matrix_name=mtxname,
                        schedule_space=self.schedule_space,
                        session_db=self._session_db,
                        min_epoch=min_val_epoch,
                        is_val=True,
                    )

        n_train = sum(len(d) for d in self._train_snapshot.values())
        n_val   = sum(len(d) for d in self._val_snapshot.values())
        self.logger.info(
            f"Epoch {epoch}: data snapshot — {n_train} train samples, {n_val} val samples"
        )

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch following original WACO structure."""
        import time
        from tqdm import tqdm
        self.model.train()
        self._clear_schedule_emb_cache()
        total_loss = 0.0
        num_batches = 0
        total_schedule_count = 0
        epoch_start = time.time()

        use_snapshot = hasattr(self, '_train_snapshot') and self._train_snapshot is not None
        if not use_snapshot:
            min_epoch, _ = self._compute_min_epoch(epoch)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch:>3} [train ]", unit="mtx", leave=False)
        for sparse_batchidx, (mtxnames, coords, features, shapes) in enumerate(pbar):
            torch.cuda.empty_cache()
            coords = coords.to(self.device)
            features = features.to(self.device)
            shapes = shapes.to(self.device)

            sparse_tensor = ME.SparseTensor(coordinates=coords, features=features, device=self.device)

            for i, mtxname in enumerate(mtxnames):
                if use_snapshot:
                    schedule_dataset = self._train_snapshot.get(mtxname)
                    if schedule_dataset is None:
                        continue
                else:
                    schedule_dataset = ScheduleDataset(
                        matrix_name=mtxname,
                        schedule_space=self.schedule_space,
                        session_db=self._session_db,
                        min_epoch=min_epoch,
                    )
                if len(schedule_dataset) == 0:
                    continue

                total_schedule_count += len(schedule_dataset)
                pin = getattr(self.config, 'active_pin_memory', False)
                schedule_loader = DataLoader(schedule_dataset, batch_size=self.config.batch_size, shuffle=True, pin_memory=pin)

                for schedule_batchidx, (schedules, runtimes) in enumerate(schedule_loader):
                    if schedules.shape[0] < 2:
                        continue

                    schedules = schedules.to(self.device)
                    runtimes = runtimes.to(self.device)

                    query_feature = self.model.embed_sparse_matrix(sparse_tensor, shapes[i])
                    query_feature = query_feature.expand((schedules.shape[0], query_feature.shape[1]))
                    predictions = self.model.forward_after_query(query_feature, schedules)

                    pred1, pred2, true1, true2, sign = make_ranking_pairs(predictions, runtimes)
                    loss = self._weighted_loss(pred1, pred2, sign, true1, true2)

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    total_loss += loss.item()
                    num_batches += 1

                    self.logger.debug(f"\tPredict : {predictions.detach()[:5, 0]}")
                    self.logger.debug(f"\tGT      : {runtimes.detach()[:5, 0]}")
                    self.logger.debug(f"\tQuery   : {query_feature.detach()[0, :5]}")

                pbar.set_postfix(loss=f"{total_loss/max(num_batches,1):.4f}", sched=total_schedule_count)

        num_matrices = len(self.train_loader)
        avg_schedules = total_schedule_count / max(num_matrices, 1)
        epoch_loss = total_loss / max(num_batches, 1)
        elapsed = time.time() - epoch_start
        wsz = self.config.active_window_size
        window_desc = (
            "all" if wsz == 0
            else f"growing({epoch + 1})" if wsz == -1
            else f"{wsz}"
        )
        self.logger.info(
            f"========train======== epoch {epoch} | time: {elapsed:.1f}s | loss: {epoch_loss:.6f} | "
            f"avg schedules/matrix: {avg_schedules:.1f} | matrices: {num_matrices} | window: {window_desc}"
        )
        return epoch_loss

    def validate_epoch(self, epoch: int) -> float:
        """Validate for one epoch following original WACO structure."""
        import time
        from tqdm import tqdm
        self.model.eval()
        valid_loss = 0.0
        valid_loss_cnt = 0
        total_schedule_count = 0
        epoch_start = time.time()

        use_snapshot = hasattr(self, '_val_snapshot') and self._val_snapshot is not None
        if not use_snapshot:
            if getattr(self.config, 'active_val_mode', 'iterative') == 'fixed':
                val_min_epoch = 0
            else:
                val_min_epoch, _ = self._compute_min_epoch(epoch)

        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch:>3} [valid ]", unit="mtx", leave=False)
            for sparse_batchidx, (mtxnames, coords, features, shapes) in enumerate(pbar):
                torch.cuda.empty_cache()
                coords = coords.to(self.device)
                features = features.to(self.device)
                shapes = shapes.to(self.device)

                sparse_tensor = ME.SparseTensor(coordinates=coords, features=features, device=self.device)

                for i, mtxname in enumerate(mtxnames):
                    if use_snapshot:
                        schedule_dataset = self._val_snapshot.get(mtxname)
                        if schedule_dataset is None:
                            continue
                    else:
                        schedule_dataset = ScheduleDataset(
                            matrix_name=mtxname,
                            schedule_space=self.schedule_space,
                            session_db=self._session_db,
                            min_epoch=val_min_epoch,
                            is_val=True,
                        )
                    if len(schedule_dataset) == 0:
                        continue

                    total_schedule_count += len(schedule_dataset)
                    query_feature_base = self.model.embed_sparse_matrix(sparse_tensor, shapes[i])
                    pin = getattr(self.config, 'active_pin_memory', False)
                    schedule_loader = DataLoader(schedule_dataset, batch_size=self.config.batch_size, shuffle=False, pin_memory=pin)

                    for schedule_batchidx, (schedules, runtimes) in enumerate(schedule_loader):
                        if schedules.shape[0] < 2:
                            continue

                        schedules = schedules.to(self.device)
                        runtimes = runtimes.to(self.device)

                        query_feature = query_feature_base.expand((schedules.shape[0], query_feature_base.shape[1]))
                        predictions = self.model.forward_after_query(query_feature, schedules)

                        pred1, pred2, true1, true2, sign = make_ranking_pairs(predictions, runtimes)
                        loss = self.criterion(pred1, pred2, sign)
                        valid_loss += loss.item()
                        valid_loss_cnt += 1

                        self.logger.debug(f"\tPredict : {predictions.detach()[:5, 0]}")
                        self.logger.debug(f"\tGT      : {runtimes.detach()[:5, 0]}")
                        self.logger.debug(f"\tQuery   : {query_feature.detach()[0, :5]}")

                    pbar.set_postfix(loss=f"{valid_loss/max(valid_loss_cnt,1):.4f}", sched=total_schedule_count)

        num_matrices = len(self.val_loader)
        avg_schedules = total_schedule_count / max(num_matrices, 1)
        epoch_loss = valid_loss / max(valid_loss_cnt, 1)
        elapsed = time.time() - epoch_start
        self.logger.info(
            f"========validation======== epoch {epoch} | time: {elapsed:.1f}s | loss: {epoch_loss:.6f} | "
            f"avg schedules/matrix: {avg_schedules:.1f} | matrices: {num_matrices}"
        )
        return epoch_loss

    def _build_system_config(self) -> dict:
        """Merge waco + system config sections into a single dict for WacoExecutor."""
        return {**self.cfg.get('waco', {}), **self.cfg.get('system', {})}

    def _load_training_matrices(self, mode: str) -> Optional[Tuple[List[str], List[str]]]:
        """The train and validation lists, or None if train.txt is missing; mode is only for error messages."""
        train_file = os.path.join(self.training_data_path, "train.txt")
        if not os.path.exists(train_file):
            self.logger.error(f"train.txt not found at {train_file}. Cannot initialize {mode}.")
            return None
        with open(train_file) as f:
            train_matrices = [l.strip() for l in f if l.strip()]

        val_file = os.path.join(self.training_data_path, "validation.txt")
        val_matrices: List[str] = []
        if os.path.exists(val_file):
            with open(val_file) as f:
                val_matrices = [l.strip() for l in f if l.strip()]

        return train_matrices, val_matrices

    def run_record_extra(self) -> Dict[str, Any]:
        """The WACO binaries this run executes: their BUILD_INFO.json (NUMCORE, sha256s), if built."""
        home = os.path.expandvars(str((self.cfg.get("system", {}).get("env") or {}).get("WACO_HOME")
                                      or os.environ.get("WACO_HOME") or ""))
        info = os.path.join(home, "executables", "BUILD_INFO.json") if home else ""
        val = getattr(self, "val_dataset", None)
        std = {"validation_standardization": ("the training list's statistics"
                                              if getattr(val, "standardize_source", None) == "given"
                                              else getattr(val, "standardize_source", None))}
        try:
            with open(info) as f:
                return {"waco_build_info": json.load(f), **std}
        except (OSError, ValueError):
            return {"waco_build_info": None, **std}

    def _make_executor(self, system_config: dict):
        """system.executor: local (the default), service or replay. Subclasses override this."""
        kind = str(system_config.get("executor") or "local")
        if kind == "local":
            return WacoExecutor(system_config)
        if kind == "service":
            from .service_executor import WacoServiceExecutor
            return WacoServiceExecutor(system_config)
        if kind == "replay":
            from .replay_executor import WacoReplayExecutor
            return WacoReplayExecutor(system_config)
        raise ConfigError(f"system.executor = {kind!r}; expected 'local', 'service' or 'replay'")

    def _setup_executor(self, mode: str) -> bool:
        """Set up the executor, build the program binary and resolve schedules_dir; False on failure."""
        system_config = self._build_system_config()
        self._executor = self._make_executor(system_config)
        if hasattr(self._executor, "measurement_mode"):
            _mode = self._executor.measurement_mode()  # unknown values fail here, before any run
            self.logger.info(
                f"Measurement mode: {_mode}, budget rule {self._executor.budget_rule()}, "
                f"{system_config.get('per_schedule_timeout_ms')} ms"
                + (f", chunks of {system_config.get('batch_chunk_size')}" if _mode == "batched" else ""))
        try:
            self._program_binary = self._executor.build(self._program_name)
        except FileNotFoundError as e:
            self.logger.error(f"Cannot initialize {mode}: {e}")
            return False
        context = self._executor.context(self._program_binary)
        get_global_db().set_context(context)
        self.logger.info(f"Measurement context: {context.as_dict()}")

        self._timeout_sec = system_config.get('args', {}).get(
            'timeout_sec', system_config.get('timeout_sec', 180)
        )
        self._schedules_dir = get_schedules_dir(system_config)
        if not self._schedules_dir:
            self.logger.error(f"schedules_dir not found in config. Cannot initialize {mode}.")
            return False
        os.makedirs(self._schedules_dir, exist_ok=True)
        return True

    def _register_inputs(self, names: List[str]) -> None:
        """Tell the execution DB where each input lives (keyed by the file's sha256); a sealed input stops the run."""
        paths = {m: os.path.join(self.dataset_path, f"{m}.csr") for m in names}
        looks.check(list(paths.values()), "training or validation matrix")
        get_global_db().register_inputs(paths)

    def on_init_pretrain(self) -> None:
        """Load the global DB, then collect pretrain_initial_samples_per_input (default 100) per cold-start input."""
        self.logger.info("Initializing WACO pretrain pipeline...")

        result = self._load_training_matrices('pretrain')
        if result is None:
            return
        train_matrices, val_matrices = result

        if not self._setup_executor('pretrain'):
            return
        self._register_inputs(list(train_matrices) + list(val_matrices))

        session_db_path = os.path.join(self.model_save_dir, 'session.db')
        self._session_db = self._load_existing_executions(
            system_name=self._system_name,
            program_name=self._program_name,
            train_input_names=train_matrices,
            val_input_names=val_matrices,
            session_db_path=session_db_path,
        )

        train_input_paths = [os.path.join(self.dataset_path, f"{m}.csr") for m in train_matrices]
        self._ensure_pretrain_data(train_input_paths)

        for m in train_matrices:
            n = sum(1 for (mm, _) in self._existing_runtime.keys() if mm == m)
            self.logger.info(f"Pretrain init: matrix={m} has {n} samples")
        self.logger.info("Pretrain initialization completed.")

    def on_init_active_learning(self) -> None:
        """WACO active learning hook: load existing executions and optionally bootstrap."""
        self.logger.info("Initializing WACO active learning pipeline...")

        result = self._load_training_matrices('active learning')
        if result is None:
            return
        train_matrices, val_matrices = result

        if not self._setup_executor('active learning'):
            return
        self._register_inputs(list(train_matrices) + list(val_matrices))

        session_db_path = os.path.join(self.model_save_dir, 'session.db')
        self._session_db = self._load_existing_executions(
            system_name=self._system_name,
            program_name=self._program_name,
            train_input_names=train_matrices,
            val_input_names=val_matrices,
            session_db_path=session_db_path,
        )

        train_input_paths = [os.path.join(self.dataset_path, f"{m}.csr") for m in train_matrices]
        self._run_bootstrap(train_input_paths)

        for m in train_matrices:
            n = sum(1 for (mm, _s) in self._existing_runtime.keys() if mm == m)
            self.logger.info(f"Active learning init: matrix={m} has {n} existing schedules with runtimes")

        self.logger.info("Active learning initialization completed.")

    def _bootstrap_input(self, input_path: str, n_samples: int) -> None:
        """WACO implementation: bootstrap n_samples random schedules for one matrix."""
        matrix_name = os.path.splitext(os.path.basename(input_path))[0]
        self._ensure_initial_samples_for_matrix(matrix_name, n_samples)

    def _ensure_initial_samples_for_matrix(self, matrix_name: str, initial_samples: int) -> None:
        """Bring this matrix to `initial_samples` executions in the DB, measured in rounds; failures are blacklisted."""
        existing_for_matrix = [key for key in self._existing_runtime.keys() if key[0] == matrix_name]
        needed = max(0, initial_samples - len(existing_for_matrix))
        if needed <= 0:
            return

        self.logger.info(f"Bootstrapping {needed} samples for matrix {matrix_name}")

        matrix_path = os.path.join(self.dataset_path, f"{matrix_name}.csr")
        if not os.path.exists(matrix_path):
            self.logger.warning(f"Matrix file not found for active learning bootstrap: {matrix_path}")
            return

        # The matrix's dimensions constrain its schedules.
        try:
            csr = np.fromfile(matrix_path, dtype='<i4', count=3)
            rows, cols, nnz = int(csr[0]), int(csr[1]), int(csr[2])
        except Exception as e:
            self.logger.warning(f"Failed to read matrix {matrix_name} for bootstrap: {e}")
            return

        sampled = 0
        attempts = 0
        max_attempts = initial_samples * 10

        while sampled < needed and attempts < max_attempts:
            draw: List[str] = []
            while len(draw) < needed - sampled and attempts < max_attempts:
                attempts += 1
                if hasattr(self.schedule_space, "sample_for_matrix"):
                    schedule = self.schedule_space.sample_for_matrix(1, rows, cols)[0]
                else:
                    schedule = self.schedule_space.sample(1)[0]
                schedule_str = self.schedule_space.encode_line(schedule.assignment)
                if getattr(self.schedule_space, "generator", False):
                    if not self.schedule_space.is_valid(schedule, shape=(rows, cols)):
                        continue
                elif hasattr(self.schedule_space, "is_valid") and not self.schedule_space.is_valid(schedule):
                    continue
                key = (matrix_name, schedule_str)
                if key in self._bootstrap_samples or key in self._failed_schedules or schedule_str in draw:
                    continue
                draw.append(schedule_str)
            if not draw:
                break

            todo = [sc for sc in draw if (matrix_name, sc) not in self._existing_runtime]
            measured: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
            if todo:
                for sc in todo:
                    self._lineage[(matrix_name, sc)] = {"selector": "bootstrap"}
                self.logger.info(f"Bootstrap: measuring {len(todo)} new schedule(s) for {matrix_name} "
                                 f"(attempt {attempts}, sampled {sampled}/{needed})")
                results = self.execute_schedules(matrix_name, matrix_path, todo)
                if results is None:
                    results = [self.execute_schedule(matrix_name, matrix_path, sc) for sc in todo]
                if len(results) != len(todo):
                    raise RuntimeError(f"bootstrap: {len(results)} results for {len(todo)} schedules")
                measured = dict(zip(todo, results))

            for schedule_str in draw:
                key = (matrix_name, schedule_str)
                if schedule_str in measured:
                    runtime_ms, ref_ms = measured[schedule_str]
                    if runtime_ms is None:
                        self._note_failed(key)
                        self.logger.warning(f"Bootstrap execution failed for {matrix_name} "
                                            f"with schedule {schedule_str[:80]}...")
                        continue
                    self._cache_label(key, runtime_ms)
                    if ref_ms is not None:
                        self._existing_baseline[key] = ref_ms
                        self._matrix_baseline[matrix_name] = ref_ms
                else:
                    runtime_ms = self._existing_runtime[key]
                    self.logger.info(
                        f"Bootstrap: reusing existing runtime for {matrix_name}, "
                        f"schedule already in cache/DB (runtime_ms={runtime_ms:.3f})")
                self._bootstrap_samples.add(key)
                sampled += 1

        if sampled < needed:
            self.logger.warning(f"Bootstrap: {matrix_name} has {sampled} of {needed} new samples; "
                                f"its {max_attempts} attempts ran out")

    def _f6_filter(self, sched: str, rows: int, cols: int) -> Optional[str]:
        """The F6 pools' draw rule (test filter, then `_f6_shape_ok`), kept so a redrawn pool is the same pool."""
        why = self._test_filter(sched, rows, cols)
        if why is not None:
            return why
        if not self._f6_shape_ok(self.schedule_space.parse_schedule_string(sched), rows, cols):
            return "invalid for the input's shape"
        return None

    @staticmethod
    def _f6_shape_ok(assignment: Dict[str, Any], rows: int, cols: int) -> bool:
        """Splits positive, isplit at most the rows and ksplit at most the columns."""
        try:
            isplit = int(assignment.get("isplit", 1))
            ksplit = int(assignment.get("ksplit", 1))
            jsplit = int(assignment.get("jsplit", 1))
        except (TypeError, ValueError):
            return False
        return isplit > 0 and ksplit > 0 and jsplit > 0 and isplit <= rows and ksplit <= cols

    def get_train_inputs(self) -> List[str]:
        """Return full .csr paths for training matrices."""
        return [
            os.path.join(self.dataset_path, f"{m}.csr")
            for m in self.train_dataset.matrix_names
        ]

    def get_val_inputs(self) -> List[str]:
        """Return full .csr paths for validation matrices."""
        return [
            os.path.join(self.dataset_path, f"{m}.csr")
            for m in self.val_dataset.matrix_names
        ]

    def get_candidate_pool(self, epoch: int) -> List[str]:
        """Return the pool of schedule strings for this epoch (predefined, random or generator)."""
        self._pool_round = epoch
        waco_cfg = self.cfg.get('waco', {})
        training_cfg = waco_cfg.get('training', {})
        al_cfg = waco_cfg.get('active_learning', training_cfg)
        mode = al_cfg.get('active_search_space_mode', training_cfg.get('active_search_space_mode', 'random'))
        predefined_file = al_cfg.get('active_search_space_file', training_cfg.get('active_search_space_file', ''))

        if mode == 'predefined' and predefined_file and not os.path.exists(predefined_file):
            search_dir = os.path.dirname(predefined_file)
            per_prog = os.path.join(search_dir, f'{self._program_name}_search_space.txt')
            if os.path.exists(per_prog):
                predefined_file = per_prog
                self.logger.info(f"Using per-program search space: {per_prog}")

        return self._build_candidate_pool(
            pool_size=int(al_cfg.get('active_pool_size', training_cfg.get('active_pool_size', 5000))),
            mode=mode,
            predefined_file=predefined_file,
        )

    def get_schedule_space(self):
        return self.schedule_space

    def get_candidate_selector(self) -> CandidateSelector:
        """Return the configured candidate selector for epoch 1+."""
        selector_type = getattr(self.config, 'active_selector', 'hnsw')

        if selector_type == 'random':
            from deeptuner.training.selectors.random_selector import RandomSelector
            self.logger.info("Candidate selector: random (uniform sampling)")
            return RandomSelector(self.round_seed('select'))

        if selector_type == 'greedy':
            from deeptuner.training.selectors.greedy_selector import GreedySelector
            return GreedySelector()

        if selector_type == 'thompson':
            from deeptuner.training.selectors.thompson_selector import ThompsonSelector
            return ThompsonSelector(n_passes=getattr(self.config, 'active_thompson_passes', 10))

        if selector_type == 'farthest':
            from deeptuner.training.selectors.farthest_selector import FarthestSelector
            return FarthestSelector()

        if selector_type != 'hnsw':
            raise ValueError(
                f"active_selector={selector_type!r}: expected hnsw, greedy, thompson, farthest or random")

        self.logger.info("Candidate selector: hnsw")
        self._export_hnsw_weights()
        from deeptuner.training.selectors.hnsw_selector import HNSWSelector
        return HNSWSelector(embedding_dim=128)

    def _export_hnsw_weights(self) -> None:
        """Write the model's MLP weights for hnswlib_mod's ip space to WACO_COSTMODEL_DIR (per run)."""
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        dest = os.path.join(self.model_save_dir, 'hnsw_costmodel', program_name)
        os.makedirs(dest, exist_ok=True)

        combiner = self.model.combiner.combiner_net
        predictor = self.model.runtime_predictor.predictor_net
        arrays = {
            'weight0.txt': combiner[0].weight,
            'bias0.txt': combiner[0].bias,
            'weight1.txt': predictor[0].weight,
            'bias1.txt': predictor[0].bias,
            'weight2.txt': predictor[2].weight,
            'bias2.txt': predictor[2].bias,
        }
        for name, tensor in arrays.items():
            tmp = os.path.join(dest, '.' + name + '.tmp')
            np.savetxt(tmp, tensor.detach().cpu().numpy().flatten(), fmt='%.6f')
            os.replace(tmp, os.path.join(dest, name))

        os.environ['WACO_PROGRAM'] = program_name
        os.environ['WACO_COSTMODEL_DIR'] = dest
        self.logger.debug(f"HNSW weights exported to {dest}")

    def predict_runtimes(self, input_path: str, schedules: List[str]) -> Optional[np.ndarray]:
        """Predicted cost per schedule on one matrix (the training target's order: lower is faster)."""
        emb = self.get_input_embedding(input_path)
        if emb is None:
            return None
        out = np.full(len(schedules), np.nan)
        vecs, rows = [], []
        for i, s in enumerate(schedules):
            try:
                vecs.append(self.schedule_space.encode_to_vector(
                    self.schedule_space.parse_schedule_string(str(s).strip())))
                rows.append(i)
            except (ValueError, IndexError, KeyError):
                continue
        if not rows:
            return out
        sched = torch.from_numpy(np.stack(vecs, axis=0).astype(np.float32)).to(self.device)
        query = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(self.device).unsqueeze(0)
        pred = self.model.forward_after_query(query.expand((sched.shape[0], query.shape[1])), sched)
        out[rows] = pred.detach().cpu().numpy().reshape(-1)
        return out

    def get_input_embedding(self, input_path: str) -> Optional[np.ndarray]:
        """Load sparse matrix from .csr file and return model embedding."""
        input_name = self.get_input_name(input_path)
        if not os.path.exists(input_path):
            return None
        try:
            rows, cols, nnz, coords_tensor, features_tensor = _load_csr_to_coo(input_path)
        except Exception as e:
            self.logger.warning(f"Failed to read {input_name}: {e}")
            return None

        self._matrix_dims[input_name] = (rows, cols, nnz)

        coords_batch, features_batch, _ = ME.utils.sparse_collate(
            [coords_tensor], [features_tensor], [torch.tensor([[0]])]
        )
        sparse_tensor = ME.SparseTensor(
            coordinates=coords_batch, features=features_batch, device=self.device
        )
        std = self.train_dataset.standardize
        shape_tensor = torch.tensor([[
            (rows - std["mean_rows"]) / (std["std_rows"] + 1e-8),
            (cols - std["mean_cols"]) / (std["std_cols"] + 1e-8),
            (nnz  - std["mean_nnzs"]) / (std["std_nnzs"] + 1e-8),
        ]], dtype=torch.float32).to(self.device)

        try:
            emb = self.model.embed_sparse_matrix(sparse_tensor, shape_tensor)
            result = emb.detach().cpu().numpy()[0]
            return result
        except Exception as e:
            self.logger.warning(f"Failed to embed {input_name}: {e}")
            return None
        finally:
            del sparse_tensor, shape_tensor
            if self.device.type == 'cuda':
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

    def execute_schedule(
        self,
        input_name: str,
        input_path: str,
        schedule_str: str,
        timeout_hint_ms: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Materialise schedule, run WACO executor, return (runtime_ms, baseline_ms)."""
        if self._executor is None or self._program_binary is None:
            return None, None

        try:
            assignment = self.schedule_space.parse_schedule_string(schedule_str)
        except Exception as e:
            self.logger.debug(f"execute_schedule: parse failed for {input_name}: {e}")
            return None, None

        try:
            class _Sched:
                def __init__(self, a): self.assignment = a
            schedule_file = self.schedule_space.materialize_schedule(
                schedule=_Sched(assignment),
                input_path=input_path,
                output_dir=self._schedules_dir,
            )
        except Exception as e:
            self.logger.debug(f"execute_schedule: materialize failed for {input_name}: {e}")
            return None, None

        requested_at = _now()
        result = self._executor.run(self._program_binary, input_path, self._timeout_sec, timeout_hint_ms=timeout_hint_ms)
        arrived_at = _now()

        try:
            if os.path.exists(schedule_file):
                os.remove(schedule_file)
        except Exception:
            pass

        key = (input_name, schedule_str)
        lineage = {**self.lineage_for(input_name, schedule_str), "requested_at": requested_at,
                   "arrived_at": arrived_at}
        if not result.success or result.runtime_ms is None:
            self.logger.debug(f"executor failed for {input_name} schedule {schedule_str[:60]}…: {result.error}")
            error = result.error or "no_result: no error from the executor"
            self.record_spend(failure_reason(error), result.cost)
            try:
                db = get_global_db()
                db.mark_schedule_failed(
                    system=self._system_name,
                    program=self._program_name,
                    input=input_name,
                    schedule=schedule_str,
                    error=error,
                    lineage=lineage,
                    cost=result.cost,
                )
            except (NoMeasurementContext, KeyError):
                raise
            except Exception:
                pass
            return None, None

        self.record_spend("ok", result.cost)
        try:
            db = get_global_db()
            db.log_execution(
                system=self._system_name,
                program=self._program_name,
                input=input_name,
                schedule=schedule_str,
                runtime_ms=result.runtime_ms,
                success=True,
                error=None,
                config={'source': 'waco_active', 'training_type': self.config.training_type},
                device=str(self.device),
                lineage=lineage,
                cost=result.cost,
            )
        except (NoMeasurementContext, KeyError):
            raise
        except Exception as e:
            self.logger.debug(f"execute_schedule: DB log failed: {e}")

        return result.runtime_ms, result.baseline_ms

    def _test_pool(self, mode: str, space_file: str, target: int, seed: int) -> List[str]:
        """The test pool from a generator of its own seed (same pool for every arm); the global stream is restored."""
        import random
        if mode == 'generator':
            raise ConfigError("test_model: the generators' space has no space-wide pool; score with the matched "
                              "search (testing.search, pool: measured, fill: generator)")
        if mode not in ('predefined', 'random'):
            raise ValueError(f"test_model: unknown active_search_space_mode {mode!r}")
        state = random.getstate()
        random.seed(seed)
        try:
            if mode == 'predefined':
                if not (space_file and os.path.exists(space_file)):
                    raise FileNotFoundError(f"test_model: active_search_space_mode is 'predefined' but "
                                            f"the space file is missing: {space_file!r}")
                with open(space_file) as f:
                    pool = [ln.strip() for ln in f if ln.strip()]
                if not pool:
                    raise ValueError(f"test_model: the space file {space_file} is empty")
                return random.sample(pool, target) if len(pool) > target else pool
            pool: List[str] = []
            seen: set = set()
            attempts = 0
            while len(pool) < target and attempts < target * 10:
                attempts += 1
                for sched in self.schedule_space.sample(32):
                    s = self.schedule_space.encode_line(sched.assignment)
                    if s not in seen:
                        seen.add(s)
                        pool.append(s)
                    if len(pool) >= target:
                        break
            return pool
        finally:
            random.setstate(state)

    def _test_run(self, executor, program_binary: str, matrix_path: str, matrix_name: str,
                  scheds: List[str], lines: Dict[str, str], schedules_dir: str, timeout_sec: int,
                  batched: bool, label: str = "test") -> Dict[str, Dict[str, Any]]:
        """Measure `scheds` fresh on one matrix, in one batch when batched, else one at a time; one row per schedule."""
        out: Dict[str, Dict[str, Any]] = {}
        if not scheds:
            return out
        if hasattr(executor, "recorded_rows"):
            return executor.recorded_rows(matrix_name, scheds, remeasure=label == "re-measure")
        if batched:
            batch = executor.run_batch(program_binary, matrix_path, [lines[s] for s in scheds], timeout_sec)
            done = _now()
            if len(batch.outcomes) != len(scheds):
                raise RuntimeError(f"{label} {matrix_name}: {len(batch.outcomes)} outcomes for {len(scheds)} schedules")
            self.logger.info(f"{label} batch {matrix_name}: {len(scheds)} schedules, {batch.processes} process(es), "
                             f"{batch.wall_s:.1f} s, " + ", ".join(sorted({o.status for o in batch.outcomes})))
            for s, o in zip(scheds, batch.outcomes):
                ok = o.status == "ok"
                out[s] = {"status": "ok" if ok else failure_reason(o.status),
                          "runtime_ms": o.runtime_ms if ok else None, "detail": o.detail,
                          "baseline_ms": batch.baseline_ms, "cost": o.cost, "measured_at": o.arrived_at or done}
            return out

        class _TestSchedule:
            def __init__(self, a): self.assignment = a
        for s in scheds:
            schedule_file = self.schedule_space.materialize_schedule(
                schedule=_TestSchedule(self.schedule_space.parse_schedule_string(s)),
                input_path=matrix_path, output_dir=schedules_dir)
            try:
                result = executor.run(program_binary, matrix_path, timeout_sec)
                done = _now()
            finally:
                if schedule_file and os.path.exists(schedule_file):
                    try:
                        os.remove(schedule_file)
                    except OSError:
                        pass
            ok = result.success and result.runtime_ms is not None
            out[s] = {"status": "ok" if ok else failure_reason(result.error),
                      "runtime_ms": result.runtime_ms if ok else None,
                      "detail": None if ok else (result.error or "no_result: no error from the executor"),
                      "baseline_ms": result.baseline_ms, "cost": result.cost, "measured_at": done}
        return out

    def _test_measure(self, executor, program_binary: str, matrix_path: str, matrix_name: str,
                      rankings: Dict[str, List[str]], rows: int, cols: int, schedules_dir: str, k: int,
                      timeout_sec: int, batched: bool) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
        """One fresh pass on one matrix: each ranking gets its first k that run; a shared candidate is timed once."""
        why_filtered: Dict[str, Optional[str]] = {}
        lines: Dict[str, str] = {}
        measured: Dict[str, Dict[str, Any]] = {}

        def screen(s: str) -> Optional[str]:
            if s not in why_filtered:
                why_filtered[s] = self._screen(s, rows, cols, matrix_path, matrix_name, schedules_dir, lines)
            return why_filtered[s]

        def walk(cands: List[str]) -> Tuple[List[Dict[str, Any]], List[str]]:
            """This ranking's rows so far, and the candidates it still needs measured."""
            out, pending, ok = [], [], 0
            for rank, s in enumerate(cands):
                if ok + len(pending) >= k:
                    break
                why = screen(s)
                if why is not None:
                    out.append({"rank": rank, "schedule": s, "status": "filtered", "detail": why})
                elif s in measured:
                    out.append(dict(measured[s], rank=rank, schedule=s))
                    ok += measured[s]["status"] == "ok"
                else:
                    pending.append(s)
            return out, pending

        while True:
            need: List[str] = []
            for cands in rankings.values():
                for s in walk(cands)[1]:
                    if s not in need:
                        need.append(s)
            if not need:
                break
            measured.update(self._test_run(executor, program_binary, matrix_path, matrix_name, need, lines,
                                           schedules_dir, timeout_sec, batched))
        return {label: walk(cands)[0] for label, cands in rankings.items()}, lines

    def _screen(self, s: str, rows: int, cols: int, matrix_path: str, matrix_name: str, schedules_dir: str,
                lines: Dict[str, str]) -> Optional[str]:
        """Why a candidate is not run (the test filter, then materializing it), or None with its line put in `lines`."""
        why = self._test_filter(s, rows, cols)
        if why is None:
            class _TestSchedule:
                def __init__(self, a): self.assignment = a
            try:
                f = self.schedule_space.materialize_schedule(
                    schedule=_TestSchedule(self.schedule_space.parse_schedule_string(s)),
                    input_path=matrix_path, output_dir=schedules_dir)
                with open(f) as fh:
                    lines[s] = fh.read().strip()
                os.remove(f)
            except Exception as e:
                self.logger.debug(f"test {matrix_name}: materialize failed: {e}")
                why = f"not materialized: {e}"
        return why

    def draw_f6_pools(self, test_matrices: List[str], n: int, seed: int) -> Dict[str, Any]:
        """WACO's F6 pools: per test matrix, a seeded uniform sample of `n` configurations that pass the test filter."""
        from ..evaluation import f6_pool as fp
        from ..utils.run_record import sha256_file
        waco_cfg = self.cfg.get('waco', {})
        training_cfg = waco_cfg.get('training', {})
        al_cfg = waco_cfg.get('active_learning', training_cfg)
        mode = al_cfg.get('active_search_space_mode', training_cfg.get('active_search_space_mode', 'random'))
        space_file = al_cfg.get('active_search_space_file', training_cfg.get('active_search_space_file', ''))
        if mode != 'predefined' or not space_file or not os.path.exists(space_file):
            raise ConfigError(f"f6-pool: the pool draws from the full space file; the config has mode {mode!r} "
                              f"and file {space_file!r}")
        with open(space_file) as f:
            space = [ln.strip() for ln in f if ln.strip()]
        shapes = {}
        for m in test_matrices:
            header = np.fromfile(os.path.join(self.dataset_path, f"{m}.csr"), count=3, dtype='<i4')
            if len(header) != 3:
                raise ValueError(f"f6-pool: {m}.csr has no header")
            shapes[m] = (int(header[0]), int(header[1]))
        pools = fp.draw(space, shapes, self._f6_filter, n, seed)
        return fp.document(self._system_name, waco_cfg.get('program', 'spmm'), seed, n, space_file,
                           sha256_file(space_file), pools, "test filter: parses, isplit <= rows, ksplit <= cols")

    def measure_f6_pools(self, pools_path: str) -> Dict[str, Any]:
        """Time every configuration of a pool document once, fresh, into the eval tables as phase `f6-pool`."""
        from ..evaluation import f6_pool as fp
        doc, sha = fp.read(pools_path)
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        if (doc["system"], doc["program"]) != (self._system_name, program_name):
            raise ConfigError(f"f6-pool: {pools_path} is a {doc['system']} {doc['program']} pool, not "
                              f"{self._system_name} {program_name}")
        system_config = self._build_system_config()
        executor = self._make_executor(system_config)
        program_binary = executor.build(program_name)
        timeout_sec = system_config.get('args', {}).get('timeout_sec', system_config.get('timeout_sec', 180))
        schedules_dir = get_schedules_dir(system_config)
        if not schedules_dir:
            raise ValueError("f6-pool: no schedules_dir in the system config")
        os.makedirs(schedules_dir, exist_ok=True)
        batched = hasattr(executor, "measurement_mode") and executor.measurement_mode() == "batched"
        ctx = executor.context(program_binary)
        db = get_global_db()
        mine = [e for e in db.evals_of_phase("f6-pool") if e["config"].get("pools_sha256") == sha]
        if any(e["finished_at"] for e in mine):
            raise ValueError(f"f6-pool: pool {sha[:12]} is already measured in {db.db_path}")
        if len(mine) > 1:
            raise ValueError(f"f6-pool: {len(mine)} unfinished measurements of pool {sha[:12]} in {db.db_path}")
        done: set = set()
        if mine:
            eval_id = mine[0]["eval_id"]
            db.reopen_eval(eval_id, ctx)
            done = {(m, s) for m, s in db.eval_pairs(eval_id)}
            self.logger.info(f"f6-pool: continuing {eval_id}: {len(done)} of {len(doc['inputs']) * doc['n']} "
                             f"configurations already measured")
        else:
            eval_id = db.open_eval(self._system_name, program_name, "f6-pool", ctx, config={
                "pools_sha256": sha, "pools_file": os.path.abspath(pools_path), "n": doc["n"], "seed": doc["seed"],
                "space_sha256": doc["space_sha256"], "inputs": len(doc["inputs"]),
                "measurement_mode": executor.measurement_mode() if hasattr(executor, "measurement_mode") else None})
            self.logger.info(f"f6-pool: {eval_id}: {len(doc['inputs'])} matrices x {doc['n']} configurations")
        for m in doc["inputs"]:
            pool = doc["pools"][m]
            todo = [s for s in pool if (m, s) not in done]
            if not todo:
                continue
            matrix_path = os.path.join(self.dataset_path, f"{m}.csr")
            header = np.fromfile(matrix_path, count=3, dtype='<i4')
            rows, cols = int(header[0]), int(header[1])
            lines: Dict[str, str] = {}
            why = {s: self._screen(s, rows, cols, matrix_path, m, schedules_dir, lines) for s in todo}
            run = [s for s in todo if why[s] is None]
            got = self._test_run(executor, program_binary, matrix_path, m, run, lines, schedules_dir,
                                 timeout_sec, batched, label="f6-pool")
            out = []
            for s in todo:
                r = ({"status": "filtered", "detail": why[s]} if why[s] is not None else dict(got[s]))
                out.append(dict(r, rank=pool.index(s), schedule=s))
            db.log_eval(eval_id, m, matrix_path, out)
            self.logger.info(f"f6-pool {m}: {sum(r['status'] == 'ok' for r in out)} ok of {len(out)}")
        counts = db.eval_status_counts(eval_id)
        missing = len(doc["inputs"]) * doc["n"] - sum(counts.values())
        if missing:
            raise RuntimeError(f"f6-pool: {missing} configurations have no row in {eval_id}")
        summary = {"pools_sha256": sha, "matrices": len(doc["inputs"]), "n": doc["n"],
                   "rows": sum(counts.values()), "by_status": counts}
        db.close_eval(eval_id, summary)
        self.logger.info(f"f6-pool: {eval_id} closed: {counts}")
        return dict(summary, eval_id=eval_id)

    def measure_schedule_files(self, schedule_files_dir: str, names: List[str]) -> Dict[str, Any]:
        """Time every line of each matrix's schedule file once, fresh, as phase `schedule-files`."""
        from ..utils.run_record import sha256_file
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        if len(set(names)) != len(names):
            raise ValueError("schedule-files: a matrix is named twice")
        digest, total = hashlib.sha256(), 0
        for m in sorted(names):
            path = os.path.join(schedule_files_dir, f"{m}.txt")
            if not os.path.isfile(path):
                raise FileNotFoundError(f"schedule-files: {path}: no schedule file for {m}")
            scheds = self._schedule_file_lines(path)
            total += len(scheds)
            digest.update(f"{sha256_file(path)}  {m}.txt\n".encode())
        sha = digest.hexdigest()
        system_config = self._build_system_config()
        executor = self._make_executor(system_config)
        program_binary = executor.build(program_name)
        timeout_sec = system_config.get('args', {}).get('timeout_sec', system_config.get('timeout_sec', 180))
        schedules_dir = get_schedules_dir(system_config)
        if not schedules_dir:
            raise ValueError("schedule-files: no schedules_dir in the system config")
        os.makedirs(schedules_dir, exist_ok=True)
        batched = hasattr(executor, "measurement_mode") and executor.measurement_mode() == "batched"
        ctx = executor.context(program_binary)
        db = get_global_db()
        mine = [e for e in db.evals_of_phase("schedule-files") if e["config"].get("schedules_sha256") == sha]
        if any(e["finished_at"] for e in mine):
            raise ValueError(f"schedule-files: these files ({sha[:12]}) are already measured in {db.db_path}")
        if len(mine) > 1:
            raise ValueError(f"schedule-files: {len(mine)} unfinished measurements of {sha[:12]} in {db.db_path}")
        done: set = set()
        if mine:
            eval_id = mine[0]["eval_id"]
            db.reopen_eval(eval_id, ctx)
            done = set(db.eval_pairs(eval_id))
            self.logger.info(f"schedule-files: continuing {eval_id}: {len(done)} of {total} schedules already measured")
        else:
            binary_sha = sha256_file(program_binary) if os.path.isfile(program_binary) else None
            eval_id = db.open_eval(self._system_name, program_name, "schedule-files", ctx, config={
                "schedules_sha256": sha, "schedules_dir": os.path.abspath(schedule_files_dir),
                "matrices": len(names), "schedules": total, "binary_sha256": binary_sha,
                "measurement_mode": executor.measurement_mode() if hasattr(executor, "measurement_mode") else None})
            self.logger.info(f"schedule-files: {eval_id}: {len(names)} matrices, {total} schedules")
        for m in names:
            scheds = self._schedule_file_lines(os.path.join(schedule_files_dir, f"{m}.txt"))
            todo = [s for s in scheds if (m, s) not in done]
            if not todo:
                continue
            matrix_path = os.path.join(self.dataset_path, f"{m}.csr")
            header = np.fromfile(matrix_path, count=3, dtype='<i4')
            rows, cols = int(header[0]), int(header[1])
            lines: Dict[str, str] = {}
            why = {s: self._screen(s, rows, cols, matrix_path, m, schedules_dir, lines) for s in todo}
            run = [s for s in todo if why[s] is None]
            got = self._test_run(executor, program_binary, matrix_path, m, run, lines, schedules_dir,
                                 timeout_sec, batched, label="schedule-files")
            out = []
            for s in todo:
                r = ({"status": "filtered", "detail": why[s]} if why[s] is not None else dict(got[s]))
                out.append(dict(r, rank=scheds.index(s), schedule=s))
            db.log_eval(eval_id, m, matrix_path, out)
            self.logger.info(f"schedule-files {m}: {sum(r['status'] == 'ok' for r in out)} ok of {len(out)}")
        counts = db.eval_status_counts(eval_id)
        missing = total - sum(counts.values())
        if missing:
            raise RuntimeError(f"schedule-files: {missing} schedules have no row in {eval_id}")
        summary = {"schedules_sha256": sha, "matrices": len(names), "rows": sum(counts.values()), "by_status": counts}
        db.close_eval(eval_id, summary)
        self.logger.info(f"schedule-files: {eval_id} closed: {counts}")
        return dict(summary, eval_id=eval_id)

    @staticmethod
    def _schedule_file_lines(path: str) -> List[str]:
        """A schedule file's lines, whitespace normalized as the label tables store them; a repeat is refused."""
        with open(path) as f:
            scheds = [" ".join(l.split()) for l in f if l.strip()]
        if len(set(scheds)) != len(scheds):
            raise ValueError(f"schedule-files: {path} repeats a schedule")
        return scheds

    def _test_filter(self, sched: str, rows: int, cols: int) -> Optional[str]:
        """Why the test phase rejects a candidate, or None: only an unparsable line (the driver judges shape)."""
        try:
            self.schedule_space.parse_schedule_string(sched)
        except Exception as e:
            return f"unparsable: {e}"
        return None

    def _model_digest(self) -> str:
        """sha256 over the scored model's parameters, in state_dict order: which weights an eval scored."""
        import hashlib
        h = hashlib.sha256()
        for name, t in self.model.state_dict().items():
            h.update(name.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def execute_schedules(
        self,
        input_name: str,
        input_path: str,
        schedule_strs: List[str],
        timeout_hint_ms: Optional[float] = None,
    ) -> Optional[List[Tuple[Optional[float], Optional[float]]]]:
        """Batched mode: run_batch over the schedules. Per-schedule mode: None, so the loop measures one at a time."""
        if self._executor is None or self._program_binary is None:
            return None
        if not hasattr(self._executor, "measurement_mode") or self._executor.measurement_mode() != "batched":
            return None
        results: List[Tuple[Optional[float], Optional[float]]] = [(None, None)] * len(schedule_strs)
        db = get_global_db()

        def fail(sched: str, why: str, lineage: Optional[Dict[str, Any]] = None,
                 cost: Optional[Dict[str, Any]] = None) -> None:
            try:
                db.mark_schedule_failed(system=self._system_name, program=self._program_name,
                                        input=input_name, schedule=sched, error=why,
                                        lineage=lineage or self.lineage_for(input_name, sched), cost=cost)
            except (NoMeasurementContext, KeyError):
                raise
            except Exception:
                pass

        lines, where, failures = self._materialize_batch(input_path, schedule_strs)
        for i, why in failures:
            fail(schedule_strs[i], why)
        if not lines:
            return results
        requested_at = _now()
        remote = getattr(self._executor, "records_measurements", False)
        config = self._batch_config()
        if remote:
            batch = self._executor.run_batch(
                self._program_binary, input_path, lines, self._timeout_sec, timeout_hint_ms=timeout_hint_ms,
                records=[{"schedule": schedule_strs[i], "lineage": self.lineage_for(input_name, schedule_strs[i])}
                         for i in where],
                meta={"input": input_name, "config": config, "device": str(self.device)})
        else:
            batch = self._executor.run_batch(self._program_binary, input_path, lines, self._timeout_sec,
                                             timeout_hint_ms=timeout_hint_ms)
        done = _now()
        for i, outcome in zip(where, batch.outcomes):
            sched = schedule_strs[i]
            outcome.arrived_at = outcome.arrived_at or done
            self.record_spend(outcome.status, outcome.cost)
            if outcome.status != "ok":
                if not remote:
                    fail(sched, f"{outcome.status}: {outcome.detail}",
                         {**self.lineage_for(input_name, sched), "requested_at": requested_at,
                          "arrived_at": outcome.arrived_at}, outcome.cost)
                continue
            results[i] = (outcome.runtime_ms, batch.baseline_ms)
            if remote:
                continue
            try:
                db.log_execution(
                    system=self._system_name, program=self._program_name, input=input_name,
                    schedule=sched, runtime_ms=outcome.runtime_ms, success=True, error=None,
                    config=config,
                    device=str(self.device),
                    lineage={**self.lineage_for(input_name, sched), "requested_at": requested_at,
                             "arrived_at": outcome.arrived_at},
                    cost=outcome.cost,
                )
            except (NoMeasurementContext, KeyError):
                raise
            except Exception as e:
                self.logger.debug(f"execute_schedules: DB log failed: {e}")
        self.logger.info(f"batch {input_name}: {len(lines)} schedules, {batch.processes} process(es), "
                          f"{batch.wall_s:.1f} s, " + ", ".join(sorted({o.status for o in batch.outcomes})))
        return results

    def _batch_config(self) -> Dict[str, Any]:
        config = {'source': 'waco_active', 'training_type': self.config.training_type,
                  'measurement_mode': 'batched',
                  'budget_rule': self._executor.budget_rule(),
                  'batch_chunk_size': self._executor.cfg.get('batch_chunk_size')}
        if getattr(self._executor, "records_measurements", False):
            config.update(executor='service', service_run=self._executor.client.run,
                          timing_host=self._executor.client.hq.host)
        return config

    def _materialize_batch(self, input_path: str, schedule_strs: List[str]):
        """(driver lines, their indices in schedule_strs, [(index, why) for those that failed])."""
        lines, where, failures = [], [], []
        schedule_file = None
        for i, sched in enumerate(schedule_strs):
            try:
                assignment = self.schedule_space.parse_schedule_string(sched)

                class _Sched:
                    def __init__(self, a): self.assignment = a
                schedule_file = self.schedule_space.materialize_schedule(
                    schedule=_Sched(assignment), input_path=input_path, output_dir=self._schedules_dir)
                with open(schedule_file) as f:
                    line = f.read().strip()
            except Exception as e:
                failures.append((i, f"materialize: {e}"))
                continue
            lines.append(line)
            where.append(i)
        if schedule_file and os.path.exists(schedule_file):
            os.remove(schedule_file)
        return lines, where, failures

    def submit_schedules(
        self,
        input_name: str,
        input_path: str,
        schedule_strs: List[str],
        timeout_hint_ms: Optional[float] = None,
    ) -> bool:
        """Dispatch ahead to a service executor: the batch execute_schedules will ask for."""
        if self._executor is None or not hasattr(self._executor, "submit_ahead"):
            return False
        lines, where, _failures = self._materialize_batch(input_path, schedule_strs)
        if lines:
            self._executor.submit_ahead(
                input_path, lines, self._timeout_sec, timeout_hint_ms,
                records=[{"schedule": schedule_strs[i], "lineage": self.lineage_for(input_name, schedule_strs[i])}
                         for i in where],
                meta={"input": input_name, "config": self._batch_config(), "device": str(self.device)})
        return True

    def _encode_schedule_cached(self, sched_str: str) -> Optional[np.ndarray]:
        """The schedule's embedding, cached; None if it cannot be encoded. Call only under no_grad() in eval mode."""
        if sched_str in self._schedule_emb_cache:
            return self._schedule_emb_cache[sched_str]
        try:
            assignment = self.schedule_space.parse_schedule_string(sched_str)
            vec = self.schedule_space.encode_to_vector(assignment)
            t = torch.from_numpy(vec).float().unsqueeze(0).to(self.device)
            emb = self.model.schedule_encoder(t).cpu().numpy()[0]
        except Exception:
            return None
        self._schedule_emb_cache[sched_str] = emb
        return emb

    def _clear_schedule_emb_cache(self) -> None:
        """Drop the cached schedule embeddings; called whenever the weights are about to change."""
        self._schedule_emb_cache.clear()

    def _test_checkpoints(self) -> List[Tuple[str, Optional[str]]]:
        """What the test phase scores: the final model (the headline) and, if saved, the validation-best checkpoint."""
        out: List[Tuple[str, Optional[str]]] = [("final", None)]
        path = getattr(self, "_best_model_path", None)
        if path and os.path.exists(path):
            out.append(("val_best", path))
        return out

    def _test_index(self, embeddings: np.ndarray, schedules_dir: str, ef: int, M: int = 32,
                    ef_construction: int = 200):
        """An HNSW index over the pool's embeddings, searched with the current model's exported MLP weights."""
        from deeptuner.utils.hnsw import hnswlib
        self._export_hnsw_weights()
        dim, n = embeddings.shape[1], embeddings.shape[0]
        tmp_path = os.path.join(schedules_dir, "hnsw_test.bin")
        index_l2 = hnswlib.Index(space='l2', dim=dim)
        index_l2.init_index(max_elements=n, ef_construction=ef_construction, M=M)
        index_l2.add_items(embeddings, np.arange(n))
        index_l2.save_index(tmp_path)
        index = hnswlib.Index(space='ip', dim=dim)
        index.load_index(tmp_path, max_elements=n)
        index.set_ef(ef)
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return index

    def _encode_pool(self, pool: List[str], chunk: int = 8192) -> np.ndarray:
        """Every pool schedule's embedding, in batches; one that cannot be encoded is an error."""
        vecs = []
        for s in pool:
            try:
                vecs.append(self.schedule_space.encode_to_vector(self.schedule_space.parse_schedule_string(s)))
            except Exception as e:
                raise RuntimeError(f"test_model: the pool schedule {s!r} cannot be encoded: {e}") from e
        x = np.stack(vecs, axis=0).astype(np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(x), chunk):
                out.append(self.model.schedule_encoder(torch.from_numpy(x[i:i + chunk]).to(self.device)).cpu().numpy())
        return np.concatenate(out, axis=0)

    def _exact_scores(self, query: torch.Tensor, pool_emb: torch.Tensor, chunk: int = 65536) -> np.ndarray:
        """The model's prediction for every pool schedule on one matrix (lower is faster)."""
        out = []
        with torch.no_grad():
            for i in range(0, pool_emb.shape[0], chunk):
                e = pool_emb[i:i + chunk]
                out.append(self.model.runtime_predictor(self.model.combiner(query.expand(e.shape[0], -1), e))
                           .reshape(-1).cpu().numpy())
        return np.concatenate(out).astype(np.float64)

    def _test_candidates(self, pool: List[str], test_matrices: List[str], query_k: int, schedules_dir: str,
                         ef: Optional[int], search: Optional[Dict[str, Any]] = None
                         ) -> Tuple[Dict[str, List[str]], Dict[str, str], Dict[str, Tuple[int, int]]]:
        """The current model's ranked candidates per test matrix, with why a matrix has none and each matrix's shape."""
        from tqdm import tqdm
        from ..evaluation import search as search_lib
        self._clear_schedule_emb_cache()
        index, pool_emb = None, None
        if search is None:
            with torch.no_grad():
                embs = [self._encode_schedule_cached(s) for s in pool]
            if any(e is None for e in embs):
                raise RuntimeError("test_model: a schedule of the pool cannot be encoded")
            index = self._test_index(np.stack(embs, axis=0), schedules_dir, ef)
        elif search["mode"] == "hnsw":
            index = self._test_index(self._encode_pool(pool), schedules_dir, ef, M=search["M"],
                                     ef_construction=search["ef_construction"])
        else:
            pool_emb = torch.from_numpy(self._encode_pool(pool)).to(self.device)
        std = self.train_dataset.standardize
        cands: Dict[str, List[str]] = {}
        unscored: Dict[str, str] = {}
        dims: Dict[str, Tuple[int, int]] = {}
        for m in tqdm(test_matrices, desc="test candidates", unit="mtx", leave=False):
            path = os.path.join(self.dataset_path, f"{m}.csr")
            try:
                rows, cols, nnz, coords, feats = _load_csr_to_coo(path)
            except Exception as e:
                raise RuntimeError(f"test_model: cannot read test matrix {path}: {e}") from e
            dims[m] = (rows, cols)
            cb, fb, _ = ME.utils.sparse_collate([coords], [feats], [torch.tensor([[0]])])
            sp = ME.SparseTensor(coordinates=cb, features=fb, device=self.device)
            sh = torch.tensor([[(rows - std["mean_rows"]) / (std["std_rows"] + 1e-8),
                                (cols - std["mean_cols"]) / (std["std_cols"] + 1e-8),
                                (nnz - std["mean_nnzs"]) / (std["std_nnzs"] + 1e-8)]],
                              dtype=torch.float32).to(self.device)
            try:
                with torch.no_grad():
                    q = self.model.embed_sparse_matrix(sp, sh)
            except Exception as e:
                self.logger.warning(f"test_model: cannot embed {m}: {e}")
                unscored[m] = f"not embedded: {e}"
                continue
            finally:
                del sp, sh
            if index is not None:
                labels, _ = index.knn_query(q.detach().cpu().numpy()[0], k=query_k)
                cands[m] = [pool[i] for i in labels[0].tolist()]
            else:
                cands[m] = [pool[i] for i in search_lib.exact_topk(self._exact_scores(q, pool_emb), query_k)]
        return cands, unscored, dims

    def test_model(self):
        """The test phase: one fresh pass by intention to treat (a matrix with no score counts at 1.0x)."""
        self.logger.info("========test========")
        self.model.eval()
        tcfg = self._testing_cfg()
        if tcfg.get('f6') and not tcfg.get('curves'):
            raise ConfigError(F6_NEEDS_CURVES)
        if tcfg.get('curves'):
            return self.curves("test", self.model_save_dir, checkpoints=None,
                               out_path=os.path.join(self.model_save_dir, "curves.json"))
        test_matrices = self._test_list()
        kexec, pool, extra, search = self._test_settings()
        return self._evaluate("test", test_matrices, pool, self._test_checkpoints(), kexec,
                              dict(extra, best_model_path=getattr(self, "_best_model_path", None)),
                              search=search)

    def _testing_cfg(self) -> Dict[str, Any]:
        return testing_settings(self.cfg.get('waco', {}))

    def f6_pool(self, test_matrices: List[str]) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
        """The rank metrics' fixed pool for this run's config (`fixed_pool`)."""
        return self.fixed_pool(self.cfg, test_matrices)

    @classmethod
    def fixed_pool(cls, cfg: Dict[str, Any], test_matrices: List[str]):
        """The rank metrics' fixed pool, from the config alone; WACO's is the measured draw `testing.f6_pool` names."""
        waco_cfg = cfg.get('waco', {})
        spec = (waco_cfg.get('testing') or {}).get('f6_pool')
        if not spec:
            raise ConfigError(f"testing.f6: {cls.__name__} has no fixed, fully measured pool per test matrix; "
                              f"set testing.f6_pool to a measured pool ({{pools: <file>, db: <file>}})")
        return read_measured_pool(spec, test_matrices, cfg.get('system', {}).get('name', 'waco'),
                                  waco_cfg.get('program', 'spmm'))

    @classmethod
    def space_times(cls, cfg: Dict[str, Any], inputs: List[str]):
        """Every valid configuration's time per input, when a system has them; None here: WACO's space is too large."""
        return None

    def _f6(self, test_matrices: List[str], checkpoints: List[Tuple[str, Optional[str]]],
            f6: Tuple[List[str], np.ndarray, Dict[str, Any]], out_dir: str, extra_config: Dict[str, Any]
            ) -> Dict[str, Dict[str, Any]]:
        """The rank metrics (s_k, Kendall's tau-b) of each checkpoint's exact predictions over the fixed pool `f6`."""
        import copy
        import hashlib
        from ..evaluation import f6_pool as fp, rank_metrics

        pool, times, meta = f6
        per_input = bool(pool) and not isinstance(pool[0], str)
        n_pool = len(pool[0]) if per_input else len(pool)
        if per_input and (len(pool) != len(test_matrices) or any(len(p) != n_pool for p in pool)):
            raise ValueError(f"f6: {len(pool)} per-input pools of lengths {sorted({len(p) for p in pool})} "
                             f"for {len(test_matrices)} matrices")
        if times.shape != (len(test_matrices), n_pool):
            raise ValueError(f"f6: times are {times.shape}, expected {(len(test_matrices), n_pool)}")
        system_config = self._build_system_config()
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        executor = self._make_executor(system_config)
        ctx = executor.context(executor.build(program_name))
        db = get_global_db()
        pool_sha = fp.pool_sha256(pool)
        times_sha = hashlib.sha256(np.ascontiguousarray(times, dtype=np.float64).tobytes()).hexdigest()
        final_state = copy.deepcopy(self.model.state_dict())
        predicted_by: Dict[str, np.ndarray] = {}
        out: Dict[str, Dict[str, Any]] = {}
        try:
            for label, path in checkpoints:
                if path:
                    load_weights(self.model, path, self.device)
                else:
                    self.model.load_state_dict(final_state)
                self.model.eval()
                digest = self._model_digest()
                pred = predicted_by.get(digest)
                if pred is None:
                    pred = np.full((len(test_matrices), n_pool), np.nan)
                    with torch.no_grad():
                        for i, m in enumerate(test_matrices):
                            p = self.predict_runtimes(os.path.join(self.dataset_path, f"{m}.csr"),
                                                      list(pool[i]) if per_input else pool)
                            if p is not None:
                                pred[i] = p
                    predicted_by[digest] = pred
                per = rank_metrics.compute(pred, times, test_matrices)
                summary = rank_metrics.summarize(per, test_matrices)
                npz = os.path.join(out_dir, f"f6_{label}.npz")
                tmp = npz + ".tmp.npz"
                np.savez_compressed(tmp, predicted=pred, times=times, inputs=np.array(test_matrices),
                                    pool=np.array(pool))
                os.replace(tmp, npz)
                eval_id = db.open_eval(self._system_name, program_name, "f6", ctx, model=digest, config=dict(
                    extra_config, checkpoint=label, checkpoint_path=path, ks=list(rank_metrics.KS),
                    pool=n_pool, pool_per_input=per_input, pool_sha256=pool_sha, times_sha256=times_sha, pool_source=meta,
                    test_matrices=len(test_matrices), listed=test_matrices, npz=npz))
                db.close_eval(eval_id, dict(summary, per_input=per))
                out[label] = {"eval_id": eval_id, "summary": summary, "npz": npz}
                k1, tau = summary["per_k"]["1"], summary["tau_b"]
                self.logger.info(
                    f"F6 {label}: s_1 {k1['geomean'] or 0:.4f} (N {k1['n']}), s_10 "
                    f"{summary['per_k']['10']['geomean'] or 0:.4f}, tau_b {tau['mean'] or 0:.4f} (N {tau['n']}); "
                    f"pool {n_pool}{' per matrix' if per_input else ''}, {summary['n_timed_mean'] or 0:.1f} timed a "
                    f"matrix ({meta.get('source')})")
        finally:
            self.model.load_state_dict(final_state)
            self.model.eval()
        self._log_look("f6", test_matrices, extra_config, evals={label: [r["eval_id"]] for label, r in out.items()},
                       metric="s_1 geomean; tau_b mean",
                       values={label: [r["summary"]["per_k"]["1"]["geomean"], r["summary"]["tau_b"]["mean"]]
                               for label, r in out.items()})
        return out

    def _log_look(self, kind: str, matrices: List[str], extra_config: Dict[str, Any], **fields: Any) -> None:
        """One row in the looks log for a pass over listed matrices (their pattern keys from the DB)."""
        db = get_global_db()
        db.register_inputs({m: os.path.join(self.dataset_path, f"{m}.csr") for m in matrices})
        desc = looks.describe_inputs([], [db.input_key(m) for m in matrices])
        looks.append(kind, looks.split_of(desc, extra_config.get("split") or "test"), **desc, system=self._system_name,
                     run_id=extra_config.get("run_id") or getattr(self, "run_id", None),
                     run_dir=extra_config.get("run_dir"), config_sha256=looks.command_config_sha256(), **fields)

    def _test_settings(self, session_db_path: Optional[str] = None
                       ) -> Tuple[int, List[str], Dict[str, Any], Optional[Dict[str, Any]]]:
        """(k per matrix, the seeded test pool, each eval's config entries, the checked testing.search or None)."""
        waco_cfg = self.cfg.get('waco', {})
        training_cfg = waco_cfg.get('training', {})
        al_cfg = waco_cfg.get('active_learning', training_cfg)
        search_space_mode = al_cfg.get('active_search_space_mode', training_cfg.get('active_search_space_mode', 'random'))
        target_pool = al_cfg.get('active_pool_size', training_cfg.get('active_pool_size', 10000))
        topk = al_cfg.get('active_topk_per_matrix', training_cfg.get('active_topk_per_matrix', 10))
        testing_cfg = self._testing_cfg()
        kexec = int(testing_cfg.get('topk_execute', topk))
        if kexec < 1:
            kexec = topk
        space_file = al_cfg.get('active_search_space_file', training_cfg.get('active_search_space_file', ''))
        if testing_cfg.get('search') is not None:
            spec = search_spec(testing_cfg)
            if session_db_path is None and getattr(self, '_session_db', None) is not None:
                session_db_path = self._session_db.db_path
            pool, comp = self._search_pool(spec, search_space_mode, space_file, session_db_path)
            from ..evaluation.search import pool_sha256
            self.logger.info(f"matched search: {spec}; pool {len(pool)} ({comp}), sha256 {pool_sha256(pool)[:12]}")
            return spec["k"], pool, {"search_space_mode": search_space_mode, "pool_composition": comp}, spec
        pool_seed = int(testing_cfg.get('pool_seed', 0))
        pool = self._test_pool(search_space_mode, space_file, target_pool, pool_seed)
        return kexec, pool, {"search_space_mode": search_space_mode, "pool_seed": pool_seed}, None

    def _search_pool(self, spec: Dict[str, Any], mode: str, space_file: str, session_db_path: Optional[str]
                     ) -> Tuple[List[str], Dict[str, Any]]:
        """The matched search's pool: the run's measured schedules filled or cut to size, or a sample of the space."""
        import random
        from ..evaluation import search as search_lib
        if mode == 'generator':
            if spec["pool"] != "measured" or spec["fill"] not in ("generator", "none"):
                raise ConfigError(f"testing.search: with the generators' space the pool is the measured set filled "
                                  f"by generator draws; got pool {spec['pool']!r}, fill {spec.get('fill')!r}")
            if not (session_db_path and os.path.exists(session_db_path)):
                raise FileNotFoundError(f"testing.search: pool 'measured' needs the run's session DB; none at "
                                        f"{session_db_path!r}")
            shapes = self._generator_shapes()
            draw_comp: Dict[str, Any] = {}

            def gdraw(rng, n, exclude):
                lines, c = gen_space.pool_lines(self._program_name, shapes, n, rng.getrandbits(32),
                                                self._encode_assignment, exclude)
                draw_comp.update(c)
                return lines

            measured, counts = search_lib.measured_schedules(session_db_path)
            pool, comp = search_lib.measured_pool(measured, spec["pool_size"], spec["fill"], spec["seed"], gdraw)
            comp.update(counts, session_db=os.path.abspath(session_db_path), source="generator",
                        generator=draw_comp or None)
            return pool, comp
        if mode not in ('predefined', 'random'):
            raise ValueError(f"testing.search: unknown active_search_space_mode {mode!r}")
        lines: Optional[List[str]] = None
        if mode == 'predefined':
            if not (space_file and os.path.exists(space_file)):
                raise FileNotFoundError(f"testing.search: the space file is missing: {space_file!r}")
            with open(space_file) as f:
                lines = f.read().splitlines()

        def sampled(rng, n, exclude):
            out, seen, attempts = [], set(exclude), 0
            state = random.getstate()
            random.seed(rng.getrandbits(64))
            try:
                while len(out) < n and attempts < max(1, n) * 10:
                    attempts += 1
                    for sched in self.schedule_space.sample(32):
                        s = self.schedule_space.encode_line(sched.assignment)
                        if s not in seen:
                            seen.add(s)
                            out.append(s)
                        if len(out) >= n:
                            break
            finally:
                random.setstate(state)
            return out

        draw = search_lib.draw_from_lines(lines) if lines is not None else sampled
        if spec["pool"] == "space":
            if lines is not None:
                pool, comp = search_lib.space_pool(lines, spec["pool_size"], spec["seed"])
            else:
                if spec["pool_size"] is None:
                    raise ConfigError("testing.search.pool_size: a sampled space (random mode) needs a size")
                pool = sampled(random.Random(spec["seed"]), spec["pool_size"], set())
                comp = {"space": "sampled", "size": spec["pool_size"], "seed": spec["seed"]}
            comp.update(source=space_file if lines is not None else "sampler")
            return pool, comp
        if not (session_db_path and os.path.exists(session_db_path)):
            raise FileNotFoundError(f"testing.search: pool 'measured' needs the run's session DB; none at "
                                    f"{session_db_path!r}")
        measured, counts = search_lib.measured_schedules(session_db_path)
        pool, comp = search_lib.measured_pool(measured, spec["pool_size"], spec["fill"], spec["seed"], draw)
        comp.update(counts, session_db=os.path.abspath(session_db_path),
                    source=space_file if lines is not None else "sampler")
        return pool, comp

    def curves(self, phase: str, run_dir: str, checkpoints: Optional[List[Tuple[str, Optional[str]]]],
               out_path: str, final_path: Optional[str] = None) -> Dict[str, Any]:
        """Score a run's checkpoints in one fresh pass, each placed at what the run had spent when it was taken."""
        from ..evaluation import curves as curve_lib
        stats_path = os.path.join(run_dir, "al_run_stats.json")
        stats = read_run_stats(run_dir)
        if checkpoints is None:
            checkpoints = curve_checkpoints(run_dir, stats, final_path)
        test_matrices = self._test_list()
        kexec, pool, extra, search = self._test_settings(os.path.join(run_dir, "session.db"))
        ax = curve_lib.axes(stats)
        f6 = self.f6_pool(test_matrices) if self._testing_cfg().get('f6') else None
        self.logger.info(f"curves: {len(checkpoints)} checkpoints of {run_dir} "
                         f"({ax['source']} axes): {[c for c, _ in checkpoints]}"
                         + (f"; F6 on a pool of {len(f6[0])}" if f6 else ""))
        res = self._evaluate(phase, test_matrices, pool, checkpoints, kexec,
                             dict(extra, curves=True, run_dir=run_dir, run_id=stats.get("run_id")), search=search)
        f6_res = (self._f6(test_matrices, checkpoints, f6, os.path.dirname(os.path.abspath(out_path)),
                           dict(curves=True, run_dir=run_dir, run_id=stats.get("run_id"), of_phase=phase))
                  if f6 else {})
        table = curve_lib.table(stats, {c: r["summary"] for c, r in res.items()},
                                {c: r["remeasure_summary"] for c, r in res.items()},
                                {c: {"eval_id": r["eval_id"], "remeasure_eval": r["remeasure_eval"]}
                                 for c, r in res.items()})
        table.update(phase=phase, run_dir=run_dir, db=get_global_db().db_path, topk_execute=kexec,
                     test_matrices=len(test_matrices), pool=len(pool), stats_path=stats_path)
        for row in table["checkpoints"]:
            r = f6_res.get(row["checkpoint"])
            row["f6"] = None if r is None else {"eval_id": r["eval_id"], "npz": r["npz"],
                                                "per_k": r["summary"]["per_k"], "tau_b": r["summary"]["tau_b"],
                                                "flow": r["summary"]["flow"]}
        for row in table["checkpoints"]:
            k = str(kexec)
            itt = row["per_k"][k]["itt"]
            re_itt = row["per_k"][k]["remeasured_itt"] or {}
            lo, hi = itt["ci95"]
            ms = "n/a" if row.get("machine_s") is None else f"{row['machine_s']:.1f}"
            when = (f"wall {row['wall_s']:.1f} s" if row.get("wall_s") is not None else
                    f"stage sum {row['stage_s']:.1f} s (legacy, {row['stage_s_is']})")
            self.logger.info(
                f"CURVE {row['checkpoint']}: round {row.get('round')}, {row['measurements']} measurements, "
                f"machine {ms} s, {when} | TOP-{k} ITT {itt['geomean']:.4f}x "
                f"[{lo:.4f}, {hi:.4f}], re-measured {(re_itt.get('geomean') or 0):.4f}x")
        tmp = out_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(table, f, indent=1, sort_keys=True, default=str)
        os.replace(tmp, out_path)
        self.logger.info(f"curves: table written to {out_path}")
        return table

    def _test_list(self) -> List[str]:
        self._test_file = os.path.join(self.training_data_path, "test.txt")
        return read_test_list(self.training_data_path, self.dataset_path)

    def _evaluate(self, phase: str, test_matrices: List[str], pool: List[str],
                  checkpoints: List[Tuple[str, Optional[str]]], kexec: int,
                  extra_config: Dict[str, Any], search: Optional[Dict[str, Any]] = None,
                  externals: Optional[Dict[str, Dict[str, Any]]] = None, boot: int = 10000,
                  executor: Any = None) -> Dict[str, Dict[str, Any]]:
        """Score each checkpoint (None: the model in memory) on every listed matrix over `pool`, by intention to treat."""
        import copy
        import hashlib
        from tqdm import tqdm
        from ..evaluation import scoring
        from ..evaluation import external as external_lib
        externals = externals or {}
        if externals and search is None:
            raise ValueError(f"{phase}: external lists are measured only with the matched search (testing.search)")

        self.logger.info(f"{phase}: {len(test_matrices)} matrices, {len(checkpoints)} checkpoint(s)")
        looks.require_writable()
        system_config = self._build_system_config()
        program_name = self.cfg.get('waco', {}).get('program', 'spmm')
        executor = executor or self._make_executor(system_config)
        program_binary = executor.build(program_name)
        timeout_sec = system_config.get('args', {}).get('timeout_sec', system_config.get('timeout_sec', 180))
        schedules_dir = get_schedules_dir(system_config)
        if not schedules_dir:
            raise ValueError(f"{phase}: no schedules_dir in the system config")
        os.makedirs(schedules_dir, exist_ok=True)

        if not pool:
            raise ValueError(f"{phase}: the candidate pool is empty")
        report_ks = [k for k in (1, 5, 10) if k <= kexec]
        if kexec not in report_ks:
            report_ks.append(kexec)
        self.logger.info(f"{phase}: topk_execute={kexec} (best-of-k per matrix), reported k {report_ks}, "
                         f"pool {len(pool)}")
        if search is None:
            query_k = min(kexec * 3, len(pool))
            ef = max(50, kexec * 5)
        else:
            if kexec != search["k"]:
                raise ValueError(f"{phase}: topk_execute {kexec} is not the matched search's k {search['k']}")
            query_k, ef = min(search["k"], len(pool)), search.get("ef")
            self.logger.info(f"{phase}: matched search {search['mode']}, k {search['k']}"
                             + (f", M {search['M']}, ef_construction {search['ef_construction']}, ef {ef}"
                                if search["mode"] == "hnsw" else ", every pool schedule scored")
                             + f"; pool {len(pool)}; no pick past the k is measured")
        batched = hasattr(executor, "measurement_mode") and executor.measurement_mode() == "batched"
        rule = scoring.rule_for("batched" if batched else "per_schedule")

        final_state = copy.deepcopy(self.model.state_dict())
        cands: Dict[str, Dict[str, List[str]]] = {}
        unscored: Dict[str, Dict[str, str]] = {}
        digests: Dict[str, str] = {}
        dims: Dict[str, Tuple[int, int]] = {}
        ranked_by: Dict[str, str] = {}
        try:
            for label, path in checkpoints:
                if path:
                    load_weights(self.model, path, self.device)
                else:
                    self.model.load_state_dict(final_state)
                self.model.eval()
                digests[label] = self._model_digest()
                same = ranked_by.get(digests[label])
                if same is not None:
                    cands[label], unscored[label] = cands[same], unscored[same]
                    self.logger.info(f"{phase}: the {label} model has the {same} model's weights "
                                     f"({digests[label][:12]}); its ranking is reused")
                    continue
                ranked_by[digests[label]] = label
                self.logger.info(f"{phase}: ranking the pool of {len(pool)} with the {label} model "
                                 f"({path or 'in memory'}, {digests[label][:12]})")
                cands[label], unscored[label], dims = self._test_candidates(
                    pool, test_matrices, query_k, schedules_dir, ef, **({"search": search} if search else {}))
        finally:
            self.model.load_state_dict(final_state)
            self.model.eval()
            self._clear_schedule_emb_cache()
            self._export_hnsw_weights()

        db = get_global_db()
        ctx = executor.context(program_binary)
        base_cfg = dict(extra_config, **{
            "topk_execute": kexec, "report_ks": report_ks, "query_k": query_k, "pool": len(pool),
            "pool_sha256": hashlib.sha256("\n".join(pool).encode()).hexdigest(),
            "test_file": getattr(self, "_test_file", None), "test_matrices": len(test_matrices),
            "listed": test_matrices, "search": search, "split": extra_config.get("split") or "test",
            "slow": search.get("slow", "budget") if search is not None else None,
            "budget": {"per_schedule_timeout_ms": (int(system_config["per_schedule_timeout_ms"])
                                                   if system_config.get("per_schedule_timeout_ms") else None),
                       "budget_rule": executor.budget_rule() if hasattr(executor, "budget_rule") else None,
                       "protocol": getattr(ctx, "protocol", None)},
            "measurement_mode": executor.measurement_mode() if hasattr(executor, "measurement_mode") else None})
        paths = dict(checkpoints)
        headline, views, budget_ms = scoring.slow_views(base_cfg) if search is not None else (None, [], None)
        evals = {label: db.open_eval(self._system_name, program_name, phase, ctx, model=digests[label],
                                     config=dict(base_cfg, checkpoint=label, checkpoint_path=paths[label]))
                 for label, _ in checkpoints}
        self.logger.info(f"{phase}: evals {evals}: every candidate filtered or timed goes to eval_results "
                         f"in {db.db_path}")

        ext_evals = {name: db.open_eval(self._system_name, program_name, phase, ctx, model="list:" + doc["digest"],
                                        config=dict(base_cfg, checkpoint=doc["label"], checkpoint_path=None,
                                                    external=external_lib.public(doc)))
                     for name, doc in externals.items()}
        if ext_evals:
            self.logger.info(f"{phase}: external lists {ext_evals}: each list's first {search['k']} strings join "
                             f"every matrix's batch")

        valid_ks = [k for k in report_ks if search is not None and k <= search["k"]]
        list_labels = list(evals) + [doc["label"] for doc in externals.values()]
        valid: Dict[str, Dict[str, Dict[str, Any]]] = {v: {label: {} for label in list_labels} for v in views}
        sel: Dict[str, Dict[str, Any]] = {label: {} for label in evals}
        reasons: Dict[str, Dict[str, Optional[str]]] = {label: {} for label in evals}
        ext_sel: Dict[str, Dict[str, Any]] = {name: {} for name in externals}
        ext_reasons: Dict[str, Dict[str, Optional[str]]] = {name: {} for name in externals}
        nnz: Dict[str, int] = {}
        all_lines: Dict[str, Dict[str, str]] = {}
        for m in tqdm(test_matrices, desc=phase, unit="mtx", leave=False):
            matrix_path = os.path.join(self.dataset_path, f"{m}.csr")
            rankings = {label: cands[label][m] for label in evals if m in cands[label]}
            for doc in externals.values():
                if m in doc["lists"]:
                    rankings[doc["label"]] = doc["lists"][m]
            rows_by, all_lines[m] = self._test_measure(executor, program_binary, matrix_path, m, rankings,
                                                       dims[m][0], dims[m][1], schedules_dir, kexec,
                                                       timeout_sec, batched)
            if externals:
                nnz[m] = int(np.fromfile(matrix_path, count=3, dtype='<i4')[2])
            fx = scoring.batch_fixedcsr([rows_by.get(label, []) for label in list_labels])
            for v in views:
                for label in evals:
                    valid[v][label][m] = scoring.valid_topk(rows_by.get(label, []) if m not in unscored[label] else [],
                                                            valid_ks, search["k"], v, budget_ms, fx)
                for doc in externals.values():
                    valid[v][doc["label"]][m] = scoring.valid_topk(rows_by.get(doc["label"], []), valid_ks,
                                                                   search["k"], v, budget_ms, fx)
            for name, doc in externals.items():
                rows = rows_by.get(doc["label"], [])
                if rows:
                    db.log_eval(ext_evals[name], m, matrix_path, rows)
                ext_sel[name][m], ext_reasons[name][m] = scoring.topk(rows, report_ks, rule, kexec)
                if m not in doc["lists"]:
                    ext_reasons[name][m] = "not in the list"
            for label in evals:
                if m in unscored[label]:
                    sel[label][m], reasons[label][m] = {k: None for k in report_ks}, unscored[label][m]
                    continue
                db.log_eval(evals[label], m, matrix_path, rows_by[label])
                sel[label][m], reasons[label][m] = scoring.topk(rows_by[label], report_ks, rule, kexec)
                got = sel[label][m]
                self.logger.info(f"  {m} [{label}]: " + (
                    " ".join(f"top{k}={got[k]['speedup']:.4f}x" for k in report_ks)
                    if reasons[label][m] is None else f"no score ({reasons[label][m]})"))

        re_evals = {label: db.open_eval(self._system_name, program_name, "remeasure", ctx, model=digests[label],
                                        config=dict(base_cfg, checkpoint=label, checkpoint_path=paths[label],
                                                    of_eval=evals[label]))
                    for label in evals}
        re_sel: Dict[str, Dict[str, Any]] = {label: {} for label in evals}
        re_why: Dict[Tuple[str, str, int], str] = {}
        for m in tqdm(test_matrices, desc="re-measure", unit="mtx", leave=False):
            winners: List[str] = []
            for label in evals:
                for k in report_ks:
                    w = sel[label][m].get(k)
                    if w and w["schedule"] not in winners:
                        winners.append(w["schedule"])
            matrix_path = os.path.join(self.dataset_path, f"{m}.csr")
            again = self._test_run(executor, program_binary, matrix_path, m, winners, all_lines[m],
                                   schedules_dir, timeout_sec, batched, label="re-measure")
            for label in evals:
                rows = {}
                re_sel[label][m] = {}
                for k in report_ks:
                    w = sel[label][m].get(k)
                    r = again.get(w["schedule"]) if w else None
                    if w:
                        rows[w["rank"]] = dict(r, rank=w["rank"], schedule=w["schedule"])
                    good = r is not None and r["status"] == "ok" and r.get("baseline_ms") and (r.get("runtime_ms") or 0) > 0
                    if w and not good:
                        re_why[(label, m, k)] = scoring.WINNER_FAILED
                    re_sel[label][m][k] = ({"speedup": r["baseline_ms"] / r["runtime_ms"], "rank": w["rank"],
                                            "runtime_ms": r["runtime_ms"], "baseline_ms": r["baseline_ms"],
                                            "schedule": w["schedule"]} if w and good else None)
                if rows:
                    db.log_eval(re_evals[label], m, matrix_path, [rows[r] for r in sorted(rows)])

        summaries: Dict[str, Tuple[Dict[str, Any], Dict[str, Any]]] = {}
        for label in evals:
            s1 = scoring.summarize(sel[label], reasons[label], test_matrices, report_ks)
            s2 = scoring.summarize(re_sel[label], reasons[label], test_matrices, report_ks,
                                   k_reasons={(m, k): w for (lb, m, k), w in re_why.items() if lb == label})
            summaries[label] = (s1, s2)
            if search is not None:
                s1["valid_picks_views"] = {v: scoring.valid_summary(valid[v][label], test_matrices, valid_ks, search["k"],
                                                                    slow=v, budget_ms=budget_ms) for v in views}
                s1["valid_picks"] = s1["valid_picks_views"][headline]
            top = s1["per_k"][str(kexec)]
            per_k = {str(k): {"geomean": s1["per_k"][str(k)]["scored"]["geomean"],
                              "n": s1["per_k"][str(k)]["scored"]["n"], **s1["per_k"][str(k)]} for k in report_ks}
            db.close_eval(evals[label], {
                "checkpoint": label, "n": top["scored"]["n"], "of": len(test_matrices),
                "geomean": top["scored"]["geomean"], "per_k": per_k, "flow": s1["flow"],
                "skipped": {m: w for m, w in reasons[label].items() if w is not None},
                "unscored": unscored[label], "remeasure_eval": re_evals[label],
                **({"valid_picks": s1["valid_picks"], "valid_picks_views": s1["valid_picks_views"]}
                   if search is not None else {}),
                "matrices": {m: {str(k): (v or {}).get("speedup") for k, v in sel[label][m].items()} for m in test_matrices}})
            db.close_eval(re_evals[label], {"checkpoint": label, "of_eval": evals[label], "per_k": s2["per_k"],
                                            "flow": s2["flow"]})
            for k in report_ks:
                a, b = s1["per_k"][str(k)], s2["per_k"][str(k)]
                lo, hi = a["itt"]["ci95"]
                self.logger.info(
                    f"TEST {label} TOP-{k}: ITT {a['itt']['geomean']:.4f}x over {a['itt']['n']} "
                    f"({a['itt']['filled']} at 1.0x) [{lo:.4f}, {hi:.4f}]; re-measured ITT "
                    f"{b['itt']['geomean']:.4f}x ({b['itt']['filled']} at 1.0x); scored only "
                    f"{(a['scored']['geomean'] or 0):.4f}x over {a['scored']['n']}")
            self.logger.info(f"TEST {label} flow: {s1['flow']}")
            if search is not None:
                vp = s1["valid_picks"]
                for k in valid_ks:
                    v = vp["per_k"][str(k)]
                    other = {w: s1["valid_picks_views"][w]["per_k"][str(k)]["geomean"] for w in views if w != headline}
                    self.logger.info(f"MATCHED {label} TOP-{k} over valid picks (slow at {headline}): "
                                     f"{(v['geomean'] or 0):.4f}x over {v['n']} of {len(test_matrices)}, FixedCSR on "
                                     f"{v['fixedcsr']}; " + "".join(f"slow at {w}: {(g or 0):.4f}x; " for w, g in other.items())
                                     + f"ITT {s1['per_k'][str(k)]['itt']['geomean']:.4f}x")
                self.logger.info(f"MATCHED {label} failed picks: {vp['failures']}")
                if vp["no_fixedcsr_time"]:
                    self.logger.warning(f"MATCHED {label}: no FixedCSR time beside a valid pick on "
                                        f"{len(vp['no_fixedcsr_time'])} matrices, left out of N: {vp['no_fixedcsr_time'][:5]}")
            if label == checkpoints[0][0]:
                self.logger.info("\n" + "=" * 60)
                self.logger.info("TEST RESULTS SUMMARY")
                self.logger.info("=" * 60)
                self.logger.info(f"Number of test matrices: {top['scored']['n']}")
                self.logger.info(f"Average Geometric Mean Speedup: {(top['scored']['geomean'] or 0):.4f}x")
                self.logger.info("=" * 60)
                for k in report_ks:
                    sk = s1["per_k"][str(k)]["scored"]
                    self.logger.info(f"  TOP-{k:<3} geomean = {(sk['geomean'] or 0):.4f}x  over {sk['n']} matrices")
        ext_summaries: Dict[str, Dict[str, Any]] = {}
        for name, doc in externals.items():
            label = doc["label"]
            s1 = scoring.summarize(ext_sel[name], ext_reasons[name], test_matrices, report_ks)
            s1["valid_picks_views"] = {v: scoring.valid_summary(valid[v][label], test_matrices, valid_ks, search["k"],
                                                                slow=v, budget_ms=budget_ms) for v in views}
            s1["valid_picks"] = s1["valid_picks_views"][headline]
            ext_summaries[label] = s1
            per_k = {str(k): {"geomean": s1["per_k"][str(k)]["scored"]["geomean"],
                              "n": s1["per_k"][str(k)]["scored"]["n"], **s1["per_k"][str(k)]} for k in report_ks}
            db.close_eval(ext_evals[name], {
                "checkpoint": label, "of": len(test_matrices), "per_k": per_k, "flow": s1["flow"],
                "unscored": {m: "not in the list" for m in doc["missing"]}, "remeasure_eval": None,
                "valid_picks": s1["valid_picks"], "valid_picks_views": s1["valid_picks_views"],
                "external": external_lib.public(doc)})
            for k in valid_ks:
                v = s1["valid_picks"]["per_k"][str(k)]
                self.logger.info(f"EXTERNAL {name} TOP-{k} over valid picks (slow at {headline}): "
                                 f"{(v['geomean'] or 0):.4f}x over {v['n']} of {len(test_matrices)}, FixedCSR on "
                                 f"{v['fixedcsr']}; {len(doc['missing'])} listed matrices not in the list")
        comparison = None
        if externals:
            comparison = {"headline": headline, "views": {}, "nnz": nnz, "boot": boot,
                          "evals": {"checkpoints": dict(evals), "externals": dict(ext_evals)}}
            for v in views:
                summ = {label: summaries[label][0]["valid_picks_views"][v] for label in evals}
                summ.update({label: ext_summaries[label]["valid_picks_views"][v] for label in ext_summaries})
                comparison["views"][v] = external_lib.compare(valid[v], summ, list(evals), externals, valid_ks, nnz, boot)
            for cp, by_group in comparison["views"][headline]["decisions"].items():
                for g, by_k in by_group.items():
                    for k, d in by_k.items():
                        if d.get("N"):
                            self.logger.info(f"COMPARE {cp} against {g} TOP-{k} (slow at {headline}): ratio "
                                             f"{d['ratio']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}] over {d['N']} matrices "
                                             f"({d['families']} families), delta {100 * d['delta']:.2f}%: "
                                             f"{d['verdict'].upper()}")
                        else:
                            self.logger.warning(f"COMPARE {cp} against {g} TOP-{k}: no matrix every list timed")
        self.logger.info(f"{phase}: evals closed: {evals}, re-measured in {re_evals}"
                         + (f"; external lists {ext_evals}" if ext_evals else ""))
        look_evals = {label: [evals[label], re_evals[label]] for label in evals}
        look_evals.update({externals[name]["label"]: [e] for name, e in ext_evals.items()})
        all_summ = {label: summaries[label][0] for label in evals}
        all_summ.update(ext_summaries)
        self._log_look(phase, test_matrices, extra_config, evals=look_evals,
                       metric=f"ITT geomean, top-{kexec}, selection pass",
                       values={label: all_summ[label]["per_k"][str(kexec)]["itt"]["geomean"] for label in all_summ},
                       **({"search": search, "valid_picks": {
                           label: {k: v["geomean"] for k, v in all_summ[label]["valid_picks"]["per_k"].items()}
                           for label in all_summ}} if search is not None else {}))
        out = {label: {"eval_id": evals[label], "remeasure_eval": re_evals[label],
                       "summary": summaries[label][0], "remeasure_summary": summaries[label][1],
                       **({"comparison": comparison} if comparison is not None else {})}
               for label in evals}
        for name, doc in externals.items():
            out[doc["label"]] = {"eval_id": ext_evals[name], "remeasure_eval": None, "summary": ext_summaries[doc["label"]],
                                 "remeasure_summary": None, "external": external_lib.public(doc)}
        return out

    def test_model_from_db(self, max_epoch: Optional[int] = None, topk_execute: int = 1,
                           model_path: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """Score the model in memory over the schedules training explored, one fresh pass; a split leak is refused."""
        self.logger.info("========test_from_db========")
        self.model.eval()
        if self._session_db is None:
            raise ValueError("test_model_from_db: no session DB is attached")
        test_matrices = self._test_list()
        check_split_leak(self._session_db, test_matrices)
        pool = sorted(set(self._session_db.get_all_explored_schedules(max_epoch=max_epoch)))
        if not pool:
            raise ValueError(f"test_model_from_db: no training rows in {self._session_db.db_path}"
                             + ("" if max_epoch is None else f" up to epoch {max_epoch}"))
        if topk_execute < 1:
            raise ValueError(f"test_model_from_db: topk_execute must be at least 1, got {topk_execute}")
        explored_by = self._session_db.explored_by()
        self.logger.info(f"test_model_from_db: {len(pool)} explored schedules "
                         f"({'all epochs' if max_epoch is None else f'{explored_by} <= {max_epoch}'})")
        return self._evaluate("test-from-db", test_matrices, pool, [("loaded", None)], topk_execute,
                              {"pool_source": "training_samples", "max_epoch": max_epoch, "explored_by": explored_by,
                               "session_db": self._session_db.db_path, "model_path": model_path})


def load_weights(model: nn.Module, path: str, device: Any) -> None:
    """Load a checkpoint's weights into `model`: a plain state dict, or a dict holding `model_state_dict`."""
    from .cost_model import check_state_dict
    ckpt = load_own(path, map_location=device)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        ckpt = ckpt['model_state_dict']
    check_state_dict(model, ckpt, source=path)
    model.load_state_dict(ckpt)


def read_run_stats(run_dir: str) -> Dict[str, Any]:
    path = os.path.join(run_dir, "al_run_stats.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"curves: no run record at {path}")
    with open(path) as f:
        return json.load(f)


def curve_checkpoints(run_dir: str, stats: Dict[str, Any],
                      final_path: Optional[str]) -> List[Tuple[str, Optional[str]]]:
    """The curves' checkpoints: final, validation-best, every round; one with no place on the run's axes is refused."""
    import glob
    import re
    from ..evaluation import curves as curve_lib
    out: List[Tuple[str, Optional[str]]] = [("final", final_path)]
    best = os.path.join(run_dir, "best_model_speedup.pth")
    if os.path.exists(best) and stats.get("best_epoch") is not None:
        out.append(("val_best", best))
    if stats.get("rounds"):
        for r in stats["rounds"]:
            path = os.path.join(run_dir, r["snapshot"])
            if not os.path.exists(path):
                raise FileNotFoundError(f"curves: round {r['round']}'s weights are missing: {path}")
            out.append((f"round_{int(r['round'])}", path))
    else:
        found = {}
        for path in glob.glob(os.path.join(run_dir, "checkpoint_epoch_*.pth")):
            m = re.fullmatch(r"checkpoint_epoch_(\d+)\.pth", os.path.basename(path))
            if m:
                found[int(m.group(1))] = path
        out.extend((f"round_{r}", found[r]) for r in sorted(found))
    ax = curve_lib.axes(stats)
    for label, _ in out:
        curve_lib.place(label, stats, ax)
    return out


def check_split_leak(session_db: SessionDatabase, test_matrices: List[str]) -> None:
    """Refuse a test list that shares a matrix with the session DB's training or validation rows."""
    seen = session_db.inputs("training_samples") | session_db.inputs("val_samples")
    leaked = sorted(set(test_matrices) & seen)
    if leaked:
        raise ValueError(f"{len(leaked)} of {len(test_matrices)} test matrices have training or "
                         f"validation rows in {session_db.db_path}, a split leak; e.g. {leaked[:5]}")


TESTING_KEYS = ('topk_execute', 'pool_seed', 'curves', 'f6', 'f6_pool', 'search')
F6_NEEDS_CURVES = "testing.f6: the test phase computes the rank metrics in its curves pass; set testing.curves too"


def testing_settings(waco_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """A system section's `testing` keys, refusing any it does not know."""
    t = waco_cfg.get('testing', {}) or {}
    unknown = sorted(set(t) - set(TESTING_KEYS))
    if unknown:
        raise ConfigError(f"testing: unknown key(s) {unknown}; known: {', '.join(TESTING_KEYS)}")
    if t.get('search') is not None:
        spec = search_spec(t)
        generator = space_mode(waco_cfg) == 'generator'
        if generator and spec['pool'] == 'space':
            raise ConfigError("testing.search.pool = space: the generators' space has no list of its own; use "
                              "pool: measured with fill: generator")
        if spec['pool'] == 'measured':
            if generator and spec['fill'] == 'uniform':
                raise ConfigError("testing.search.fill = uniform draws from a space file; with the generators' "
                                  "space use fill: generator")
            if not generator and spec['fill'] == 'generator':
                raise ConfigError("testing.search.fill = generator needs active_search_space_mode: generator")
    return t


def check_space_config(waco_cfg: Dict[str, Any], program: str) -> None:
    """The generators' space covers SpMM and SDDMM, reads no space file, and its matched search fills from it."""
    if space_mode(waco_cfg) != 'generator':
        return
    if program not in gen_space.PROGRAMS:
        raise ConfigError(f"active_search_space_mode = generator: no generator rules for {program!r}; "
                          f"known: {list(gen_space.PROGRAMS)}")
    for section in ('active_learning', 'training'):
        if (waco_cfg.get(section) or {}).get('active_search_space_file'):
            raise ConfigError(f"{section}.active_search_space_file is set, but the generators' space reads no "
                              f"file (active_search_space_mode = generator); remove it")
    testing_settings(waco_cfg)


def search_spec(testing_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The checked testing.search block; topk_execute, if given, must be its k, and the pool seed is the block's."""
    from ..evaluation.search import check_spec
    spec = check_spec(testing_cfg['search'])
    if testing_cfg.get('topk_execute') is not None and int(testing_cfg['topk_execute']) != spec['k']:
        raise ConfigError(f"testing.topk_execute = {testing_cfg['topk_execute']} but testing.search.k = "
                          f"{spec['k']}; a matched search measures exactly its k picks")
    if testing_cfg.get('pool_seed') is not None:
        raise ConfigError("testing.pool_seed: with testing.search the pool's seed is testing.search.seed")
    return spec


def read_measured_pool(spec: Dict[str, Any], test_matrices: List[str], system: str, program: str):
    """A drawn pool with its finished measurement, as `fixed_pool` returns them; every test matrix must have a pool."""
    import sqlite3
    from ..evaluation import f6_pool as fp
    unknown = sorted(set(spec) - {'pools', 'db'})
    if unknown or not spec.get('pools') or not spec.get('db'):
        raise ConfigError(f"testing.f6_pool: want {{pools: <file>, db: <file>}}, got keys {sorted(spec)}")
    doc, sha = fp.read(spec['pools'])
    if (doc["system"], doc["program"]) != (system, program):
        raise ConfigError(f"testing.f6_pool: {spec['pools']} is a {doc['system']} {doc['program']} pool, "
                          f"not {system} {program}")
    missing = [m for m in test_matrices if m not in doc["pools"]]
    if missing:
        raise ConfigError(f"testing.f6_pool: {len(missing)} test matrices have no pool, e.g. {missing[:3]}")
    if not os.path.exists(spec['db']):
        raise FileNotFoundError(f"testing.f6_pool: no DB at {spec['db']}")
    with sqlite3.connect(f"file:{spec['db']}?mode=ro", uri=True) as conn:
        evals = [(e, json.loads(c or "{}"), f, x) for e, c, f, x in conn.execute(
            "SELECT eval_id, config_json, finished_at, context_json FROM eval_runs WHERE phase = 'f6-pool'")]
        mine = [e for e in evals if e[1].get("pools_sha256") == sha]
        if len(mine) != 1:
            raise ValueError(f"testing.f6_pool: {len(mine)} measurements of pool {sha[:12]} in {spec['db']}; want one")
        eval_id, _, finished, ctx = mine[0]
        if finished is None:
            raise ValueError(f"testing.f6_pool: the measurement {eval_id} of pool {sha[:12]} is not finished")
        got: Dict[Tuple[str, str], float] = {}
        for m, s, status, rt in conn.execute(
                "SELECT input, schedule, status, runtime_ms FROM eval_results WHERE eval_id = ?", (eval_id,)):
            if (m, s) in got:
                raise ValueError(f"testing.f6_pool: {m} / {s} is measured twice in {eval_id}")
            got[(m, s)] = float(rt) if status == "ok" else float("nan")
    pools = [doc["pools"][m] for m in test_matrices]
    absent = [(m, s) for m, p in zip(test_matrices, pools) for s in p if (m, s) not in got]
    if absent:
        raise ValueError(f"testing.f6_pool: {len(absent)} configurations have no row in {eval_id}, e.g. {absent[:2]}")
    times = np.array([[got[(m, s)] for s in p] for m, p in zip(test_matrices, pools)], dtype=float)
    return pools, times, {"source": f"{system} pool, measured", "pools_file": os.path.abspath(spec['pools']),
                          "pools_sha256": sha, "seed": doc["seed"], "n": doc["n"], "db": os.path.abspath(spec['db']),
                          "eval_id": eval_id, "context": json.loads(ctx)}


def _evaluate_pipeline(cfg: Dict[str, Any], training_data_path: str, dataset_path: str,
                       pipeline_cls: Optional[type]):
    """A pipeline built without the active-learning start-up (no bootstrap, nothing measured)."""
    config = create_waco_training_config(cfg, training_type='activelearn')
    config.training_type = 'evaluate'
    return (pipeline_cls or WacoTrainingPipeline)(config, training_data_path, dataset_path, cfg)


def f6_pool_draw(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, n: int, seed: int,
                 out_path: str, pipeline_cls: Optional[type] = None) -> str:
    """Draw the F6 pool for the test list and write its document; returns its sha256."""
    from ..evaluation import f6_pool as fp
    tests = read_test_list(training_data_path, dataset_path)
    pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
    return fp.write(pipeline.draw_f6_pools(tests, n, seed), out_path)


def f6_pool_measure(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, pools_path: str,
                    pipeline_cls: Optional[type] = None) -> Dict[str, Any]:
    """Measure a drawn F6 pool into the DB (continuing an unfinished measurement of it)."""
    pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
    return pipeline.measure_f6_pools(pools_path)


def _list_names(training_data_path: str, file: str) -> List[str]:
    with open(os.path.join(training_data_path, file)) as f:
        return [l.strip() for l in f if l.strip()]


def schedule_files_lists(cfg: Dict[str, Any], training_data_path: str) -> Dict[str, List[str]]:
    """The config's train, validation and test lists (training_data's file names)."""
    td = cfg.get('waco', {}).get('training_data', {})
    return {split: _list_names(training_data_path, td.get(f"{split}_list", f"{split}.txt"))
            for split in ("train", "validation", "test")}


def schedule_files_measure(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, schedule_files_dir: str,
                           pipeline_cls: Optional[type] = None) -> Dict[str, Any]:
    """Time the schedule files of the config's training and validation matrices (train first) into the DB."""
    lists = schedule_files_lists(cfg, training_data_path)
    names = lists["train"] + lists["validation"]
    absent = [m for m in names if not os.path.exists(os.path.join(dataset_path, f"{m}.csr"))]
    if absent:
        raise FileNotFoundError(f"schedule-files: {len(absent)} listed matrices have no file in {dataset_path}, "
                                f"e.g. {absent[:3]}")
    pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
    return pipeline.measure_schedule_files(schedule_files_dir, names)


def schedule_files_export(db_path: str, out_dir: str, lists: Dict[str, List[str]], program: str) -> Dict[str, Any]:
    """Write a finished schedule-files measurement as a label table in scripts/import_waco_labels.py's layout."""
    import csv
    import sqlite3
    from datetime import datetime
    from ..utils.run_record import sha256_file
    if os.path.exists(out_dir):
        raise FileExistsError(f"schedule-files export: {out_dir} exists; a table is written once")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        evals = conn.execute("SELECT eval_id, program, context_json, config_json, summary_json, finished_at "
                             "FROM eval_runs WHERE phase = 'schedule-files'").fetchall()
        done = [e for e in evals if e[5] is not None]
        if len(done) != 1 or len(evals) != 1:
            raise ValueError(f"schedule-files export: {db_path} holds {len(evals)} measurements, {len(done)} "
                             f"finished; exactly one finished one is exported")
        eval_id, prog, ctx_json, cfg_json, summary_json, _ = done[0]
        if prog != program:
            raise ValueError(f"schedule-files export: {db_path} holds {prog} timings, not {program}")
        rows = conn.execute("SELECT input, schedule, status, runtime_ms, baseline_ms FROM eval_results "
                            "WHERE eval_id = ? ORDER BY id", (eval_id,)).fetchall()
    ctx, ecfg = json.loads(ctx_json), json.loads(cfg_json or "{}")
    timed: Dict[str, int] = {}
    baseline: Dict[str, float] = {}
    by_status: Dict[str, int] = {}
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "schedule", "runtime_ms"])
        for m, sched, status, ms, base in rows:
            by_status[status] = by_status.get(status, 0) + 1
            if base is not None and m not in baseline:
                baseline[m] = base
            if status == "ok":
                w.writerow([m, sched, repr(float(ms))])
                timed[m] = timed.get(m, 0) + 1
    with open(os.path.join(out_dir, "baselines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "fixedcsr_ms", "waco_ms"])
        for m in sorted(baseline):
            w.writerow([m, repr(float(baseline[m])), ""])
    split = {"train": [m for m in lists["train"] if m in timed],
             "validation": [m for m in lists["validation"] if m in timed], "test": list(lists["test"])}
    split["total"] = split["train"] + split["validation"]
    for name, names in split.items():
        with open(os.path.join(out_dir, f"{name}.txt"), "w") as f:
            f.writelines(f"{m}\n" for m in names)
    table = os.path.join(out_dir, "labels.csv")
    rec = {"program": program, "source": "schedule-files", "db": os.path.abspath(db_path), "eval_id": eval_id,
           "context": ctx, "schedules_sha256": ecfg.get("schedules_sha256"),
           "counts": {"rows": len(rows), "by_status": by_status, "pairs": sum(timed.values()),
                      "matrices_timed": len(timed), "train": len(split["train"]), "train_listed": len(lists["train"]),
                      "validation": len(split["validation"]), "validation_listed": len(lists["validation"]),
                      "test": len(split["test"]),
                      "untimed": sorted(m for m in lists["train"] + lists["validation"] if m not in timed)},
           "replay": {"name": f"waco-{program}-schedule-files", "program": program, "table": os.path.abspath(table),
                      "table_sha256": sha256_file(table), "binary_sha256": ecfg.get("binary_sha256"),
                      "platform": ctx.get("platform"), "host": ctx.get("host"), "numcore": ctx.get("numcore")},
           "written": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "import.json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def check_test_setup(cfg: Dict[str, Any], training_data_path: str, dataset_path: str,
                     pipeline_cls: type) -> List[str]:
    """Check what the test phase needs before a pipeline is built, since building one measures its bootstrap."""
    t = testing_settings(cfg.get('waco', {}))
    tests = read_test_list(training_data_path, dataset_path)
    if t.get('f6'):
        if not t.get('curves'):
            raise ConfigError(F6_NEEDS_CURVES)
        pipeline_cls.fixed_pool(cfg, tests)
    return tests


SPLIT_FILES = {"test": "test.txt", "validation": "validation.txt"}


def read_split_list(training_data_path: str, dataset_path: str, split: str) -> List[str]:
    """The matrices of one split (test or validation), checked as the test list is."""
    if split == "test":
        return read_test_list(training_data_path, dataset_path)
    if split not in SPLIT_FILES:
        raise ValueError(f"unknown split {split!r}; known: {sorted(SPLIT_FILES)}")
    path = os.path.join(training_data_path, SPLIT_FILES[split])
    if not os.path.exists(path):
        raise FileNotFoundError(f"no {split} list at {path}")
    with open(path) as f:
        names = [ln.strip() for ln in f if ln.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"the {split} list {path} is empty or names a matrix twice")
    missing = [m for m in names if not os.path.exists(os.path.join(dataset_path, f"{m}.csr"))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} {split} matrices have no file in {dataset_path}, e.g. {missing[:3]}")
    looks.check([os.path.join(dataset_path, f"{m}.csr") for m in names], f"{split} matrix")
    return names


def read_test_list(training_data_path: str, dataset_path: str) -> List[str]:
    """The listed test matrices; a missing or empty list, a repeated name or a matrix without a file is an error."""
    test_file = os.path.join(training_data_path, "test.txt")
    if not os.path.exists(test_file):
        raise FileNotFoundError(f"test_model: no test list at {test_file}")
    with open(test_file, 'r') as f:
        test_matrices = [line.strip() for line in f if line.strip()]
    if not test_matrices:
        raise ValueError(f"test_model: the test list {test_file} is empty")
    if len(set(test_matrices)) != len(test_matrices):
        raise ValueError(f"test_model: the test list {test_file} names a matrix twice")
    missing = [m for m in test_matrices if not os.path.exists(os.path.join(dataset_path, f"{m}.csr"))]
    if missing:
        raise FileNotFoundError(f"test_model: {len(missing)} test matrices have no file in "
                                f"{dataset_path}, e.g. {missing[:3]}")
    looks.check([os.path.join(dataset_path, f"{m}.csr") for m in test_matrices], "test matrix")
    return test_matrices


def create_waco_training_config(cfg: Dict[str, Any], training_type: str = 'offline') -> TrainingConfig:
    """Create WACO training configuration from a parsed YAML config dict."""
    from ..utils.config import (
        training_config_kwargs_from_yaml,
        al_config_kwargs_from_yaml,
        pretrain_config_kwargs_from_yaml,
    )
    kwargs = training_config_kwargs_from_yaml(cfg, 'waco', training_type)
    if training_type == 'activelearn':
        kwargs.update(al_config_kwargs_from_yaml(cfg, 'waco'))
    elif training_type == 'pretrain':
        kwargs.update(pretrain_config_kwargs_from_yaml(cfg, 'waco'))
    return TrainingConfig(**kwargs)


def train_waco_model(cfg: Dict[str, Any], training_data_path: str, dataset_path: str,
                    training_type: str = 'offline', test_model: bool = False,
                    resume: Optional[Dict[str, Any]] = None):
    """Train a WACO model; resume ({run_dir, allow_code_change, extend_rounds}) continues a run."""
    from ..training.active_learning.resume import ResumeSpec, RunInterrupted, RunRefused
    try:
        if test_model:
            check_test_setup(cfg, training_data_path, dataset_path, WacoTrainingPipeline)
        config   = create_waco_training_config(cfg, training_type=training_type)
        pipeline = WacoTrainingPipeline(config, training_data_path, dataset_path, cfg,
                                        resume=ResumeSpec.from_dict(resume))
        pipeline.train()

        if test_model:
            print("\n" + "=" * 60)
            print("Starting model testing on test set...")
            print("=" * 60)
            pipeline.test_model()

        return True
    except (RunInterrupted, RunRefused):
        raise
    except Exception as e:
        import logging
        logging.error(f"Training failed with error: {e}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        return False


def test_waco_model_from_db(
    cfg: Dict[str, Any],
    training_data_path: str,
    dataset_path: str,
    checkpoint_path: str,
    max_epoch: Optional[int] = None,
    topk_execute: int = 1,
    session_db_path: Optional[str] = None,
) -> bool:
    """Load a checkpoint, attach a session DB (default: session.db beside the checkpoint) and run test_model_from_db."""
    import logging
    try:
        test_matrices = read_test_list(training_data_path, dataset_path)
        if session_db_path is None:
            session_db_path = os.path.join(os.path.dirname(checkpoint_path), "session.db")
        if not os.path.exists(session_db_path):
            raise FileNotFoundError(f"no session DB at {session_db_path}")
        session_db = SessionDatabase(session_db_path)
        check_split_leak(session_db, test_matrices)      # before anything is built

        config   = create_waco_training_config(cfg, training_type='activelearn')
        config.training_type = 'evaluate'
        pipeline = WacoTrainingPipeline(config, training_data_path, dataset_path, cfg)
        load_weights(pipeline.model, checkpoint_path, pipeline.device)
        pipeline.model.eval()
        logging.info(f"Loaded model weights: {checkpoint_path}")
        pipeline._session_db = session_db
        logging.info(f"Attached session DB: {session_db_path}")

        pipeline.test_model_from_db(max_epoch=max_epoch, topk_execute=topk_execute,
                                    model_path=checkpoint_path)
        return True
    except Exception as e:
        import traceback
        logging.error(f"test_waco_model_from_db failed: {e}\n{traceback.format_exc()}")
        return False


def run_checkpoints(run_dir: str, names: Optional[List[str]]) -> List[Tuple[str, str]]:
    """(label, path) per named checkpoint of a finished run; a missing file is an error."""
    fixed = {"final": "final_model.pth", "val_best": "best_model_speedup.pth",
             "retrain_best": "best_model_retrain.pth"}
    out: List[Tuple[str, str]] = []
    for name in names or ["final"]:
        label, sep, given = name.partition("=")
        if sep:
            from ..evaluation.external import NAME
            if not NAME.match(label) or not given:
                raise ValueError(f"checkpoint {name!r}: expected LABEL=PATH, LABEL of letters, digits, '.', '_', '-'")
            name, path = label, os.path.abspath(given)
        elif name in fixed:
            path = os.path.join(run_dir, fixed[name])
        elif name.startswith("round_") and name[6:].isdigit():
            path = os.path.join(run_dir, "rounds", f"{name}.pth")
        elif name.startswith("epoch_") and name[6:].isdigit():
            path = os.path.join(run_dir, "epochs", f"{name}.pth")
        else:
            path, name = os.path.abspath(name), os.path.splitext(os.path.basename(name))[0]
        if not os.path.isfile(path):
            raise FileNotFoundError(f"checkpoint {name}: no file at {path}")
        if name in dict(out):
            raise ValueError(f"checkpoint {name} named twice")
        out.append((name, path))
    return out


def check_same_run_inputs(cfg: Dict[str, Any], run_dir: str) -> None:
    """An evaluation must build its model as the run did: the same program and training list (compared by bytes)."""
    import yaml
    path = os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(path):
        return
    with open(path) as f:
        theirs = (yaml.safe_load(f) or {}).get("waco") or {}
    mine = cfg.get("waco") or {}
    if mine.get("program") != theirs.get("program"):
        raise ConfigError(f"the evaluation's program ({mine.get('program')}) is not the run's "
                          f"({theirs.get('program')}, {path})")
    a, b = mine.get("training_data") or {}, theirs.get("training_data") or {}
    lists = [os.path.join(str(t.get("path")), t.get("train_list") or "train.txt") for t in (a, b)]
    if lists[0] == lists[1]:
        return
    digests = []
    for name in lists:
        if os.path.isfile(name):
            with open(name, "rb") as f:
                digests.append(hashlib.sha256(f.read()).hexdigest())
        else:
            digests.append(None)
    if digests[0] is None or digests[0] != digests[1]:
        raise ConfigError(f"the evaluation's training_data.path ({a.get('path')}) is not the run's "
                          f"({b.get('path')}, {path}), and its training list is not the run's: "
                          f"{lists[0]} sha256 {digests[0]}, {lists[1]} sha256 {digests[1]}")
    logging.info(f"the evaluation's training list {lists[0]} is the run's {lists[1]}, byte for byte "
                 f"(sha256 {digests[0][:16]})")


def search_eval_from_run(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, run_dir: str,
                         split: str, checkpoints: Optional[List[str]] = None, out_path: Optional[str] = None,
                         pipeline_cls: Optional[type] = None, externals: Optional[List[str]] = None,
                         external_check: str = "space", boot: int = 10000) -> bool:
    """Score a finished run's checkpoints on one split with the config's matched search, as phase `matched`."""
    import logging
    from ..evaluation import external as external_lib
    try:
        t = testing_settings(cfg.get('waco', {}))
        if t.get('search') is None:
            raise ConfigError("search-eval: the config has no testing.search block")
        spec = search_spec(t)
        if external_check not in external_lib.CHECKS:
            raise ConfigError(f"search-eval: external check {external_check!r}; expected one of "
                              f"{list(external_lib.CHECKS)}")
        for e in externals or []:
            external_lib.parse_spec(e)
        matrices = read_split_list(training_data_path, dataset_path, split)
        check_same_run_inputs(cfg, run_dir)
        cps = run_checkpoints(run_dir, checkpoints)
        session = os.path.join(run_dir, "session.db")
        stats = read_run_stats(run_dir) if os.path.exists(os.path.join(run_dir, "al_run_stats.json")) else {}
        pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
        ext = {}
        if externals:
            al = cfg['waco'].get('active_learning') or cfg['waco'].get('training') or {}
            space_file = al.get('active_search_space_file')
            space_lines = None
            if al.get('active_search_space_mode') == 'predefined' and space_file and os.path.exists(space_file):
                with open(space_file) as f:
                    space_lines = {ln.strip() for ln in f if ln.strip()}
            ext = external_lib.load(externals, matrices, spec["k"], pipeline.schedule_space, external_check, space_lines)
            for name, doc in ext.items():
                logging.info(f"search-eval: external {name}: {doc['files']} lists of {len(matrices)} listed "
                             f"matrices from {doc['dir']}; {len(doc['missing'])} listed matrices have none"
                             f"{(': ' + ', '.join(doc['missing'][:5])) if doc['missing'] else ''}; "
                             f"{doc['outside_space_rules']} strings outside the space's rules, "
                             f"{doc['not_in_space_file']} not in its schedule file")
        kexec, pool, extra, search = pipeline._test_settings(session)
        res = pipeline._evaluate("matched", matrices, pool, cps, kexec,
                                 dict(extra, split=split, run_dir=run_dir, run_id=stats.get("run_id")), search=search,
                                 **({"externals": ext, "boot": boot} if ext else {}))
        doc = _pass_doc("matched", split, run_dir, stats, search, pool, extra, matrices, cps, res, ext)
        out = out_path or os.path.join(pipeline.model_save_dir, "matched.json")
        _write_json(out, doc)
        logging.info(f"search-eval: summary written to {out}")
        return True
    except external_lib.ListRefused:
        raise
    except Exception as e:
        import traceback
        logging.error(f"search-eval failed: {e}\n{traceback.format_exc()}")
        return False


def _pass_doc(phase: str, split: str, run_dir: str, stats: Dict[str, Any], search: Dict[str, Any], pool: List[str],
              extra: Dict[str, Any], matrices: List[str], cps: List[Tuple[str, str]], res: Dict[str, Dict[str, Any]],
              ext: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The summary a pass over a finished run's checkpoints writes (search-eval, and its lookup)."""
    from ..evaluation import external as external_lib
    from ..evaluation.search import pool_sha256

    def entry(label: str) -> Dict[str, Any]:
        r = res[label]
        s1 = r["summary"]
        return {"eval_id": r["eval_id"], "remeasure_eval": r["remeasure_eval"],
                "valid_picks": s1.get("valid_picks"), "valid_picks_views": s1.get("valid_picks_views"),
                "itt": {k: v["itt"] for k, v in s1["per_k"].items()},
                "remeasured_itt": ({k: v["itt"] for k, v in r["remeasure_summary"]["per_k"].items()}
                                   if r["remeasure_summary"] else None)}
    return {"phase": phase, "split": split, "run_dir": run_dir, "run_id": stats.get("run_id"),
            "db": get_global_db().db_path, "search": search, "slow_headline": search.get("slow", "budget"),
            "pool": len(pool), "pool_sha256": pool_sha256(pool), "pool_composition": extra.get("pool_composition"),
            "matrices": len(matrices),
            "checkpoints": {label: dict(entry(label), path=path) for label, path in cps},
            "externals": {name: dict(entry(d["label"]), **external_lib.public(d)) for name, d in (ext or {}).items()},
            "comparison": res[cps[0][0]].get("comparison")}


def _write_json(out: str, doc: Dict[str, Any]) -> None:
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, out)


def lookup_eval_from_run(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, run_dir: str,
                         split: str, recorded_db: str, eval_id: Optional[str] = None, checkpoint: str = "final",
                         out_path: Optional[str] = None, pipeline_cls: Optional[type] = None) -> bool:
    """Nothing timed: one checkpoint's matched pass, its picks' times read from its recorded pass in `recorded_db`."""
    import logging
    import sqlite3
    from ..evaluation import scoring
    from ..evaluation.search import pool_sha256
    from .lookup_executor import LookupRefused, RecordedPass, WacoLookupExecutor
    try:
        t = testing_settings(cfg.get('waco', {}))
        if t.get('search') is None:
            raise ConfigError("lookup: the config has no testing.search block")
        recorded = RecordedPass(recorded_db, eval_id, checkpoint)
        rcfg = recorded.config
        matrices = read_split_list(training_data_path, dataset_path, split)
        listed = list(rcfg.get("listed") or [])
        if split != (rcfg.get("split") or "test") or sorted(matrices) != sorted(listed):
            raise LookupRefused(f"lookup: eval {recorded.eval_id} listed {len(listed)} {rcfg.get('split') or 'test'} "
                                f"matrices; this config's {split} list has {len(matrices)}, "
                                f"{len(set(matrices) ^ set(listed))} different: not the same evaluation")
        check_same_run_inputs(cfg, run_dir)
        ((label, path),) = run_checkpoints(run_dir, [checkpoint])
        stats = read_run_stats(run_dir) if os.path.exists(os.path.join(run_dir, "al_run_stats.json")) else {}
        pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
        kexec, pool, extra, search = pipeline._test_settings(os.path.join(run_dir, "session.db"))
        system_config = pipeline._build_system_config()
        budget = int(system_config["per_schedule_timeout_ms"]) if system_config.get("per_schedule_timeout_ms") else None
        load_weights(pipeline.model, path, pipeline.device)
        pipeline.model.eval()
        mine = {"program": cfg['waco'].get('program', 'spmm'), "pool": pool_sha256(pool),
                "search": {k: v for k, v in search.items() if k != "slow"}, "per-schedule budget (ms)": budget,
                "weights": pipeline._model_digest()}
        theirs = {"program": recorded.program, "pool": rcfg.get("pool_sha256"),
                  "search": {k: v for k, v in (rcfg.get("search") or {}).items() if k != "slow"},
                  "per-schedule budget (ms)": (rcfg.get("budget") or {}).get("per_schedule_timeout_ms"),
                  "weights": recorded.model}
        differ = {k: (mine[k], theirs[k]) for k in mine if mine[k] != theirs[k]}
        if differ:
            raise LookupRefused(f"lookup: eval {recorded.eval_id} is not this evaluation's recorded pass; here "
                                f"against recorded: {differ}")
        executor = WacoLookupExecutor(system_config, recorded)
        res = pipeline._evaluate("lookup", matrices, pool, [(label, path)], kexec,
                                 dict(extra, split=split, run_dir=run_dir, run_id=stats.get("run_id"),
                                      lookup={"db": recorded.db, "db_sha256": recorded.db_sha256,
                                              "eval_id": recorded.eval_id, "remeasure_eval": recorded.remeasure_eval}),
                                 search=search, executor=executor)
        with sqlite3.connect(f"file:{get_global_db().db_path}?mode=ro", uri=True) as conn:
            here = scoring._rows(conn, res[label]["eval_id"])
        agree = recorded_agreement(recorded.picks(), {m: [r["schedule"] for r in rs] for m, rs in here.items()},
                                   matrices, search["k"])
        counts = executor.counts()
        doc = _pass_doc("lookup", split, run_dir, stats, search, pool, extra, matrices, [(label, path)], res)
        doc.update(times="recorded", lookup=dict(
            counts, db=recorded.db, db_sha256=recorded.db_sha256, eval_id=recorded.eval_id,
            remeasure_eval=recorded.remeasure_eval, picks=counts["hits"] + counts["misses"],
            remeasure={k: v for k, v in executor.counts("remeasure").items() if k in ("hits", "misses")},
            agreement=agree))
        out = out_path or os.path.join(pipeline.model_save_dir, "lookup.json")
        _write_json(out, doc)
        c = agree["counts"]
        itt = doc["checkpoints"][label]["itt"]
        logging.info(f"lookup: {label} against {recorded.eval_id} in {recorded.db}: {len(matrices)} matrices, "
                     f"{doc['lookup']['picks']} picks, {counts['hits']} hits, {counts['misses']} misses on "
                     f"{len(counts['matrices_with_miss'])} matrices {counts['matrices_with_miss'][:10]}; picks "
                     f"against recorded: {c['same']} same, {c['reordered']} reordered, {c['differs']} differ, "
                     f"{c['missing']} missing; Top-1/5/10 ITT "
                     + ", ".join(f"{itt[kk]['geomean']:.4f}" for kk in ("1", "5", "10") if kk in itt)
                     + f"; summary {out}")
        return True
    except (LookupRefused, looks.SealedInputError):
        raise
    except Exception as e:
        import traceback
        logging.error(f"lookup failed: {e}\n{traceback.format_exc()}")
        return False


def find_recorded_eval(db_path: str, eval_id: Optional[str], checkpoint: str) -> str:
    """The matched pass to report: `eval_id` if given, else the one of `checkpoint`; anything else is refused."""
    import sqlite3
    if not os.path.exists(db_path):
        raise ConfigError(f"recorded: no eval DB at {db_path}")
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        rows = conn.execute("SELECT eval_id, phase, config_json FROM eval_runs").fetchall()
    matched = {e: json.loads(c or "{}") for e, ph, c in rows if ph == "matched"}
    if eval_id:
        if eval_id not in matched:
            raise ConfigError(f"recorded: {db_path} holds no matched pass {eval_id!r}; its matched passes: "
                              f"{sorted(matched)}")
        return eval_id
    hits = [e for e, c in matched.items() if c.get("checkpoint") == checkpoint]
    if len(hits) != 1:
        raise ConfigError(f"recorded: {db_path} holds {len(hits)} matched passes of checkpoint {checkpoint!r} "
                          f"({sorted(hits)}); name one as DB:EVAL_ID. Matched passes: "
                          f"{ {e: c.get('checkpoint') for e, c in matched.items()} }")
    return hits[0]


def recorded_agreement(recorded: Dict[str, List[str]], predicted: Dict[str, List[str]], listed: List[str],
                       k: int) -> Dict[str, Any]:
    """Per listed matrix, the re-predicted picks against the recorded ones: same, reordered, differs or missing."""
    per: Dict[str, str] = {}
    for m in listed:
        a, b = recorded.get(m) or [], (predicted.get(m) or [])[:k]
        if not a or not b:
            per[m] = "same" if not a and not b else "missing"
        elif a == b:
            per[m] = "same"
        elif set(a) == set(b):
            per[m] = "reordered"
        else:
            per[m] = "differs"
    top1 = sum(1 for m in listed if (recorded.get(m) or [None])[0] == ((predicted.get(m) or [None]) + [None])[0])
    counts = {s: sum(1 for v in per.values() if v == s) for s in ("same", "reordered", "differs", "missing")}
    return {"n": len(listed), "counts": counts, "top1_same": top1,
            "all_same": counts["same"] == len(listed),
            "not_same": {m: v for m, v in sorted(per.items()) if v != "same"},
            "picks": {m: {"recorded": recorded.get(m) or [], "predicted": (predicted.get(m) or [])[:k]}
                      for m, v in sorted(per.items()) if v != "same"}}


def recorded_eval_from_run(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, run_dir: str,
                           split: str, recorded_db: str, eval_id: Optional[str] = None, checkpoint: str = "final",
                           out_path: Optional[str] = None, pipeline_cls: Optional[type] = None,
                           boot: int = 10000, seed: int = 42) -> bool:
    """Nothing measured: report a recorded matched pass from its rows; re-predicted picks are compared, never used."""
    import logging
    import sqlite3
    from ..evaluation import scoring
    from ..evaluation.search import pool_sha256
    try:
        t = testing_settings(cfg.get('waco', {}))
        if t.get('search') is None:
            raise ConfigError("recorded: the config has no testing.search block")
        eid = find_recorded_eval(recorded_db, eval_id, checkpoint)
        with sqlite3.connect(f"file:{recorded_db}?mode=ro", uri=True) as conn:
            run = scoring._run(conn, eid)
            rows = scoring._rows(conn, eid)
            model_digest = conn.execute("SELECT model FROM eval_runs WHERE eval_id = ?", (eid,)).fetchone()[0]
            re_ids = [e for e, ph, c in conn.execute("SELECT eval_id, phase, config_json FROM eval_runs")
                      if ph == "remeasure" and json.loads(c or "{}").get("of_eval") == eid]
        rcfg = run["config"]
        listed = list(rcfg.get("listed") or [])
        matrices = read_split_list(training_data_path, dataset_path, split)
        if split != (rcfg.get("split") or "test") or sorted(matrices) != sorted(listed):
            raise ConfigError(f"recorded: eval {eid} listed {len(listed)} {rcfg.get('split') or 'test'} matrices; "
                              f"this config's {split} list has {len(matrices)}, "
                              f"{len(set(matrices) ^ set(listed))} different: not the same evaluation")
        check_same_run_inputs(cfg, run_dir)
        ((label, path),) = run_checkpoints(run_dir, [checkpoint])
        sel = scoring.score_eval(recorded_db, eid, seed=seed, n_boot=boot)
        rem = scoring.score_eval(recorded_db, re_ids[0], seed=seed, n_boot=boot) if len(re_ids) == 1 else None
        stored_diff = scoring.differences(sel, sel.get("stored") or {})

        pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
        kexec, pool, extra, search = pipeline._test_settings(os.path.join(run_dir, "session.db"))
        rsearch = rcfg.get("search") or {}
        search_same = {k: v for k, v in (search or {}).items() if k != "slow"} == \
            {k: v for k, v in rsearch.items() if k != "slow"}
        load_weights(pipeline.model, path, pipeline.device)
        pipeline.model.eval()
        digest = pipeline._model_digest()
        schedules_dir = get_schedules_dir(pipeline._build_system_config())
        os.makedirs(schedules_dir, exist_ok=True)
        k = int(rsearch.get("k") or search["k"])
        try:
            cands, unscored, _ = pipeline._test_candidates(pool, listed, min(search["k"], len(pool)), schedules_dir,
                                                           search.get("ef"), search=search)
        finally:
            pipeline._clear_schedule_emb_cache()
        recorded_picks = {m: [r["schedule"] for r in sorted(rs, key=lambda r: r["rank"])] for m, rs in rows.items()}
        agree = recorded_agreement(recorded_picks, {m: c for m, c in cands.items() if m not in unscored}, listed, k)
        pipeline._log_look("recorded", listed, {"split": split, "run_dir": run_dir}, evals={label: [eid]},
                           recorded_db=os.path.abspath(recorded_db))
        doc = {"phase": "recorded", "source": f"recorded/{eid}", "db": os.path.abspath(recorded_db),
               "eval_id": eid, "remeasure_eval": re_ids[0] if len(re_ids) == 1 else None,
               "split": split, "run_dir": run_dir, "matrices": len(listed),
               "checkpoint": {"label": label, "path": path, "weights_sha256": digest,
                              "recorded_weights_sha256": model_digest, "same_weights": digest == model_digest},
               "pool": len(pool), "pool_sha256": pool_sha256(pool), "recorded_pool_sha256": rcfg.get("pool_sha256"),
               "same_pool": pool_sha256(pool) == rcfg.get("pool_sha256"),
               "search": search, "recorded_search": rsearch, "same_search": search_same,
               "itt": {kk: v["itt"] for kk, v in sel["per_k"].items()},
               "valid_picks": sel.get("valid_picks"),
               "remeasured_itt": ({kk: v["itt"] for kk, v in rem["per_k"].items()} if rem else None),
               "stored_vs_recomputed": stored_diff, "agreement": agree, "boot": boot, "seed": seed}
        out = out_path or os.path.join(pipeline.model_save_dir, "recorded.json")
        tmp = out + ".tmp"
        with open(tmp, "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True, default=str)
        os.replace(tmp, out)
        c = agree["counts"]
        logging.info(f"recorded: {eid} ({label}) from {recorded_db}: {len(listed)} matrices; Top-1/5/10 ITT "
                     + ", ".join(f"{sel['per_k'][kk]['itt']['geomean']:.4f}" for kk in ("1", "5", "10")
                                 if kk in sel["per_k"])
                     + f"; re-predicted picks: {c['same']} same, {c['reordered']} reordered, {c['differs']} differ, "
                       f"{c['missing']} missing; weights {'equal' if digest == model_digest else 'DIFFER'}, pool "
                       f"{'equal' if doc['same_pool'] else 'DIFFERS'}; summary {out}")
        return True
    except Exception as e:
        import traceback
        logging.error(f"recorded failed: {e}\n{traceback.format_exc()}")
        return False


def curves_from_run(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, run_dir: str,
                    out_path: Optional[str] = None, pipeline_cls: Optional[type] = None) -> bool:
    """Score a finished run's checkpoints (final, validation-best, every round) on the test list as phase `curve`."""
    import logging
    try:
        read_test_list(training_data_path, dataset_path)
        final = os.path.join(run_dir, "final_model.pth")
        if not os.path.exists(final):
            raise FileNotFoundError(f"curves: no final model at {final}")
        checkpoints = curve_checkpoints(run_dir, read_run_stats(run_dir), final)
        pipeline = _evaluate_pipeline(cfg, training_data_path, dataset_path, pipeline_cls)
        out = out_path or os.path.join(pipeline.model_save_dir, "curves.json")
        pipeline.curves("curve", run_dir, checkpoints, out, final_path=final)
        return True
    except Exception as e:
        import traceback
        logging.error(f"curves failed: {e}\n{traceback.format_exc()}")
        return False
