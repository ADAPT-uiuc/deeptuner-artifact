"""The system-independent active-learning loop (collect, then train); a system implements its abstract hooks."""
from __future__ import annotations

import concurrent.futures
import math
import os
import signal
import threading
import time
import uuid
from abc import abstractmethod
from typing import Any, Dict, List, Optional, Set, Tuple

from ...utils import input_name as _matrix_name, derive_seed, set_seed
from ...utils.execution_db import SessionDatabase, get_global_db
from ...utils.interrupts import MeasurerUnavailable, RunInterrupted
from ...utils.run_record import build_record, code_revision
from ...evaluation import looks
from . import clean_start
from . import resume as rs

import numpy as np
import torch
from deeptuner.utils.torch_io import load_own

from ..selectors.base import CandidateSelector
from ..selectors.random_selector import RandomSelector
from .ranking import prequential_scores
from ..pipeline import TrainingConfig, TrainingPipeline


def _session_db_of(pipe) -> SessionDatabase:
    """The run's session DB, the only place its labels are kept; created by the system's init hook."""
    if pipe._session_db is None:
        raise RuntimeError("no session DB: the system's init hook must create it with "
                           "_load_existing_executions before any label is kept")
    return pipe._session_db


class ActiveLearningPipeline(TrainingPipeline):
    """Generic active learning loop. Subclasses implement the abstract hooks; everything else runs here."""

    @abstractmethod
    def get_train_inputs(self) -> List[str]:
        """Return input artifact paths for training collection."""
        raise NotImplementedError

    @abstractmethod
    def get_val_inputs(self) -> List[str]:
        """Return input artifact paths for validation speedup measurement."""
        raise NotImplementedError

    @abstractmethod
    def get_candidate_pool(self, epoch: int) -> List[str]:
        """Return the pool of encoded schedule strings to search over this epoch."""
        raise NotImplementedError

    def get_candidate_selector(self) -> CandidateSelector:
        """Return the model-guided selector for epoch 1+. Default: RandomSelector."""
        return RandomSelector(self.round_seed('select'))

    def round_seed(self, purpose: str) -> Optional[int]:
        """Seed for one RNG use in the round being selected (None when the run has no seed)."""
        return derive_seed(getattr(self.config, 'seed', None), purpose,
                           getattr(self, '_selection_round', 0))

    @abstractmethod
    def get_schedule_space(self):
        """The schedule space for encoding candidates and sampling pools; random over a predefined pool needs none."""
        raise NotImplementedError

    @abstractmethod
    def get_input_embedding(self, input_path: str) -> Optional[np.ndarray]:
        """Return a fixed-dim float32 embedding for HNSW queries, or None to skip."""
        raise NotImplementedError

    @abstractmethod
    def execute_schedule(
        self,
        input_name: str,
        input_path: str,
        schedule_str: str,
        timeout_hint_ms: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Run one schedule on one input: (runtime_ms, reference_ms) or (None, None); skipped past timeout_hint_ms."""
        raise NotImplementedError

    def execute_schedules(
        self,
        input_name: str,
        input_path: str,
        schedule_strs: List[str],
        timeout_hint_ms: Optional[float] = None,
    ) -> Optional[List[Tuple[Optional[float], Optional[float]]]]:
        """All schedules measured in one call, as execute_schedule's pairs; None (the default) means one at a time."""
        return None

    def measures_on_training_device(self) -> bool:
        """True when labels are timed on the training device: a pipelined round then trains only after measuring."""
        return False

    def submit_schedules(
        self,
        input_name: str,
        input_path: str,
        schedule_strs: List[str],
        timeout_hint_ms: Optional[float] = None,
    ) -> bool:
        """Dispatch ahead what a later execute_schedules call with the same arguments asks for; False: unsupported."""
        return False

    def compute_quality(
        self,
        runtimes: List[float],
        references: List[float],
    ) -> float:
        """Geometric mean speedup over all (runtime, reference) pairs. Override for other metrics."""
        ratios = [r / w for r, w in zip(references, runtimes) if w > 0]
        if not ratios:
            return 0.0
        return math.exp(sum(math.log(s) for s in ratios) / len(ratios))

    def is_schedule_valid_for_input(
        self, schedule_str: str, input_path: str
    ) -> bool:
        """Return False to skip this schedule for this input (e.g. tile-size mismatch). Default: True."""
        return True

    def random_picker(self, selector: Any, input_path: str, purpose: str) -> Any:
        """The picker of an input's random picks, `selector` unless the system has its own; `purpose` seeds the draw."""
        return selector

    def get_input_name(self, input_path: str) -> str:
        """Return basename without extension as the canonical input name."""
        return _matrix_name(input_path)

    def on_init_pretrain(self) -> None:
        """Called after full __init__ when training_type=='pretrain'. Override in subclasses."""

    def on_init_active_learning(self) -> None:
        """Called after full __init__ when training_type=='activelearn'. Override in subclasses."""
        _val_mode = getattr(self.config, 'active_val_mode', 'iterative')
        if _val_mode == 'fixed' and getattr(self.config, 'active_use_speedup_stopping', True):
            self.logger.warning(
                "active_val_mode='fixed': no val schedules executed after epoch 0, "
                "speedup stopping disabled. Ensure use_val_loss=true for early stopping."
            )
            self.config.active_use_speedup_stopping = False

    def on_training_init_complete(self) -> None:
        """Call at the end of subclass __init__ after all state is set up."""
        if self.config.training_type not in ('activelearn', 'pretrain'):
            return
        get_global_db().set_run(self.run_id)
        looks.require_writable()
        if getattr(self, '_clean_start', None) is not None:
            self.logger.info(clean_start.describe(self._clean_start))
            clean_start.write(self.model_save_dir, self._clean_start)
        t = time.monotonic()
        self._spend_round, self._spend_kind = -1, 'bootstrap'
        if self.config.training_type == 'activelearn':
            self.on_init_active_learning()
        else:
            self.on_init_pretrain()
        if self._resume is not None:
            self._apply_resume_state()
        self._startup_s = time.monotonic() - t

    def record_spend(self, status: str, cost: Optional[Dict[str, Any]] = None) -> None:
        """Count one schedule the executor ran, ok or failed, and its machine time, under the current round and kind."""
        ms = sum(float((cost or {}).get(k) or 0.0) for k in ('compile_ms', 'check_ms', 'timing_ms', 'overhead_ms'))
        with self._spend_lock:
            b = self._spend.setdefault((self._spend_round, self._spend_kind),
                                       {'ok': 0, 'failed': 0, 'machine_s': 0.0, 'costed': 0})
            b['ok' if status == 'ok' else 'failed'] += 1
            b['machine_s'] += ms / 1000.0
            b['costed'] += 1 if cost else 0

    def _save_round_snapshot(self, epoch: int) -> str:
        """Save the weights at a round's end for the curves; returns the path relative to the run directory."""
        d = os.path.join(self.model_save_dir, 'rounds')
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f'round_{epoch}.pth')
        torch.save(self.model.state_dict(), path)
        return os.path.relpath(path, self.model_save_dir)

    def _bootstrap_input(self, input_path: str, n_samples: int) -> None:
        """Execute n_samples random schedules for one input to warm-start the model. No-op by default."""

    def _run_bootstrap(self, train_input_paths: List[str]) -> None:
        """Call _bootstrap_input for each path when config.active_bootstrap is True."""
        if self._resume is not None:
            self.logger.info("Resumed run: its bootstrap ran in session 1")
            return
        if not self.config.active_bootstrap:
            self.logger.info(
                "Active learning init: bootstrapping disabled (active_bootstrap=false)"
            )
            return

        n = self.config.active_initial_samples_per_input
        self.logger.info(
            f"Active learning init: bootstrapping up to {n} random samples per input"
        )
        for path in train_input_paths:
            self._bootstrap_input(path, n)

    def _ensure_pretrain_data(self, train_input_paths: List[str]) -> None:
        """Collect initial samples before pretraining begins. Skipped if initial_samples_per_input=0."""
        n = self.config.pretrain_initial_samples_per_input
        if n <= 0:
            self.logger.info("Pretrain: data collection skipped (initial_samples_per_input=0).")
            return
        self.logger.info(
            f"Pretrain: collecting up to {n} samples per input before training begins..."
        )
        for path in train_input_paths:
            self._bootstrap_input(path, n)
        self.logger.info("Pretrain: data collection complete.")

    def __init__(
        self,
        config: TrainingConfig,
        training_data_path: str,
        dataset_path: str,
        resume: Optional[rs.ResumeSpec] = None,
    ):
        self._session_started_ts = time.time()
        self._init_al_state(config)
        if resume is not None:
            self._open_resume(config, resume)
        if getattr(config, 'clean_start', False) and config.training_type in ('activelearn', 'pretrain'):
            self._clean_start = clean_start.check(get_global_db(), config, self.run_id,
                                                  self._resume_init if self._resume is not None else None)
        self._matched_epochs = _match_epochs(config)
        self._round_limit: int = self._resume.round_limit if self._resume else int(config.num_epochs)
        super().__init__(config, training_data_path, dataset_path)
        pretrained = getattr(config, 'pretrained_model_path', None)
        if pretrained and self._resume is None:
            self._load_pretrained_weights(pretrained)

    _RESUME_FIELDS = (
        '_train_runtime', '_val_runtime', '_existing_baseline', '_matrix_baseline', '_best_observed_runtime',
        '_random_fixed_pool', '_sticky_pool', '_accumulated_pool', '_predefined_fixed_pool', '_lineage',
        '_effective_topk', '_topk_increase_speed', '_effective_exploration_random',
        '_best_valid_speedup', '_epochs_since_improvement', '_train_speedups', '_reward', '_window_size',
        '_should_stop_active', '_best_model_path',
        '_epoch_collection_times', '_epoch_training_times', '_epoch_hit_rates', '_epoch_sample_counts',
        '_epoch_exec_sticky_stats', '_skipped_inputs', '_prequential', '_best_epoch', '_best_checkpoint',
        '_last_round', '_epoch_passes', '_spend', '_rounds',
        '_ucb_partition_labels', '_ucb_pool_snapshot', '_ucb_num_partitions', '_ucb_selected',
        '_ucb_total_epochs', '_ucb_visits', '_ucb_rewards',
    )

    def _open_resume(self, config: TrainingConfig, spec: rs.ResumeSpec) -> None:
        """Check the run can be resumed as asked and load its checkpoint (refused: ResumeRefused)."""
        opened = rs.open_run(spec, cfg_sha256=rs.config_sha256(getattr(self, 'cfg', None)), code=code_revision(),
                             training_type=config.training_type, seed=config.seed,
                             db_path=get_global_db().db_path)
        init_path = os.path.join(rs.resume_dir(spec.run_dir), rs.INIT)
        if not os.path.exists(init_path):
            raise rs.ResumeRefused(f"{spec.run_dir} has no {rs.RESUME_DIR}/{rs.INIT}")
        self._resume_state = load_own(os.path.join(opened.round_dir, rs.STATE), map_location='cpu')
        self._resume_init = load_own(init_path, map_location='cpu')
        if self._resume_state.get('run_id') != opened.run_id:
            raise rs.ResumeRefused(f"checkpoint {opened.round_dir} belongs to run {self._resume_state.get('run_id')}")
        self._resume = opened
        self.run_id = opened.run_id

    def _make_run_dir(self, config: TrainingConfig) -> str:
        if self._resume is None:
            return super()._make_run_dir(config)
        self.timestamp = self._resume_state.get('timestamp') or self.timestamp
        return self._resume.spec.run_dir

    def _write_run_info(self) -> None:
        """A resumed session writes its own run_info.json only after every check: a refused resume changes nothing."""
        if self._resume is None:
            return super()._write_run_info()

    def _write_session_run_info(self, k: int) -> None:
        rec = build_record(self.config, self.run_record_extra())
        rec.update(run_id=self.run_id, session=k, resumed_from_round=self._resume.round)
        rs.write_json(os.path.join(self.model_save_dir, f"run_info.session{k}.json"), rec)

    def _apply_resume_state(self) -> None:
        """Model, optimizer and loop state as they were at the checkpointed round's end."""
        st = self._resume_state
        checker = getattr(self, 'check_checkpoint', None)
        if checker is not None:
            checker(st['model'], 'the resumed round\'s state')
        self.model.load_state_dict(st['model'])
        self.optimizer.load_state_dict(st['optimizer'])
        self.best_val_loss = st['base']['best_val_loss']
        self.patience_counter = st['base']['patience_counter']
        for k, v in st['al'].items():
            setattr(self, k, v)
        self._startup_first = st['startup_first']
        self._restore_extra_state(st.get('extra') or {})
        self.logger.info(
            f"Resumed run {self.run_id} from round {self._resume.round} ({self._resume.round_dir}); "
            f"rounds {self._resume.round + 1}..{self._round_limit - 1} to go; "
            f"{len(self._inherited)} outcome(s) of the interrupted session to serve; "
            f"{'exact' if self._resume.exact else 'not exact (no seed, or the code changed)'}")

    def _resume_extra_state(self) -> Dict[str, Any]:
        """System state a round's checkpoint must carry beyond the generic loop's. None by default."""
        return {}

    def _restore_extra_state(self, extra: Dict[str, Any]) -> None:
        """Restore what _resume_extra_state saved."""

    def _resume_payload(self, epoch: int, marks: Dict[str, int]) -> Dict[str, Any]:
        ctx = get_global_db().context
        return {
            'schema': rs.SCHEMA, 'round': epoch, 'run_id': self.run_id, 'seed': self.config.seed,
            'timestamp': self.timestamp, 'startup_first': self._startup_first,
            'model': self.model.state_dict(), 'optimizer': self.optimizer.state_dict(),
            'base': {'best_val_loss': self.best_val_loss, 'patience_counter': self.patience_counter},
            'al': {k: getattr(self, k) for k in self._RESUME_FIELDS},
            'runtime_added': dict(self._runtime_added), 'failed_added': set(self._failed_added),
            'marks': marks, 'context': ctx.as_dict() if ctx is not None else None,
            'extra': self._resume_extra_state(),
        }

    def _checkpoint_round(self, epoch: int) -> None:
        """Round epoch's checkpoint, after its stopping decisions. A signal waits until it is written."""
        if self.config.training_type != 'activelearn':
            return
        self._critical = True
        try:
            payload = self._resume_payload(epoch, get_global_db().high_water())
            rs.write_round(self.model_save_dir, epoch, payload,
                           session_db=self._session_db.db_path if self._session_db is not None else None,
                           best_model=os.path.join(self.model_save_dir, rs.BEST))
            if self._session_entry is not None:
                self._session_entry['alive_ts'] = time.time()
                self._session_entry['last_round'] = epoch
                self._session_entry['inherited_served'] = self._inherited_served
                if self._session_entry.get('first_round') is None:
                    self._session_entry['first_round'] = epoch
                self._save_sessions()
        finally:
            self._critical = False
        self._check_stop()

    def _save_sessions(self) -> None:
        if self._sessions_doc is not None:
            rs.write_sessions(self.model_save_dir, self._sessions_doc)

    def _begin_session(self) -> None:
        """Open this session's entry in sessions.json (the run's first, or a resumed one)."""
        doc = self._resume.doc if self._resume is not None else {'schema': rs.SCHEMA, 'sessions': []}
        doc['run_id'] = self.run_id
        k = len(doc.get('sessions') or []) + 1
        if self._resume is not None:
            self._write_session_run_info(k)
        self._wall_before_s = rs.wall_before(doc, k)
        if self._startup_first is None:
            self._startup_first = self._startup_s
        ctx = get_global_db().context
        entry = rs.new_session(
            doc, started_ts=self._session_started_ts, code=code_revision(),
            cfg_sha256=rs.config_sha256(getattr(self, 'cfg', None)), round_limit=self._round_limit,
            resumed_from=self._resume.round if self._resume is not None else None,
            spec=self._resume.spec if self._resume is not None else None,
            exact=self._resume.exact if self._resume is not None else self.config.seed is not None,
            context=ctx.as_dict() if ctx is not None else None)
        entry['train_started_ts'] = time.time()
        entry['startup_s'] = round(self._startup_s, 3)
        self._sessions_doc, self._session_entry = doc, entry
        self._save_sessions()

    def _end_session(self, reason: str, detail: Optional[str] = None) -> None:
        e = self._session_entry
        if e is None or e.get('ended_ts') is not None:
            return
        now = time.time()
        e.update(ended_ts=now, ended_at=rs.now_iso(now), ended_by=reason, detail=detail or None, end_estimated=False,
                 inherited_served=self._inherited_served,
                 wall_s=round(self._startup_s + time.monotonic() - self._run_start_time, 3))
        try:
            self._save_sessions()
        except OSError as err:
            self.logger.error(f"could not record the session's end in {rs.SESSIONS}: {err}")

    def _elapsed_s(self) -> float:
        """The run's wall time so far: its sessions' times without the gaps, from session 1's end of start-up."""
        first = self._startup_first if self._startup_first is not None else self._startup_s
        return self._wall_before_s - first + self._startup_s + (time.monotonic() - self._run_start_time)

    def _install_signal_handlers(self) -> Optional[Dict[int, Any]]:
        """SIGTERM and SIGINT stop the session at its last checkpoint (exit 75 from the command)."""
        if threading.current_thread() is not threading.main_thread():
            return None

        def handler(signum, _frame):
            self._stop_reason = f"signal {signal.Signals(signum).name}"
            self._stop.set()
            if not self._critical:
                raise RunInterrupted(self._stop_reason, "stopped at the last checkpoint")

        return {sig: signal.signal(sig, handler) for sig in (signal.SIGTERM, signal.SIGINT)}

    @staticmethod
    def _restore_signal_handlers(old: Optional[Dict[int, Any]]) -> None:
        for sig, h in (old or {}).items():
            signal.signal(sig, h)

    def _check_stop(self) -> None:
        if self._stop.is_set():
            raise RunInterrupted(self._stop_reason, "stopped at the last checkpoint")

    def _cache_label(self, key: Tuple[str, str], runtime_ms: float) -> None:
        """A label the run measured (or inherited): into the cache and the run's additions."""
        self._existing_runtime[key] = runtime_ms
        self._runtime_added[key] = runtime_ms

    def _note_failed(self, key: Tuple[str, str]) -> None:
        self._failed_schedules.add(key)
        self._failed_added.add(key)

    def _serve_inherited(self, input_name: str, key: Tuple[str, str],
                         outcome: Dict[str, Any]) -> Tuple[Optional[float], Optional[float]]:
        """Serve an outcome the interrupted session measured after the checkpoint, counted in this round's spend."""
        self.record_spend(outcome['status'], outcome.get('cost'))
        self._inherited_served += 1
        if outcome['status'] != 'ok':
            return None, None
        return outcome['runtime_ms'], self._existing_baseline.get(key) or self._matrix_baseline.get(input_name)

    def _init_al_state(self, config: TrainingConfig) -> None:
        self._existing_runtime: Dict[Tuple[str, str], float] = {}  # shared cache; prevents re-execution
        self._train_runtime: Set[Tuple[str, str]] = set()           # train-only; used for hit_rate counting
        self._val_runtime: Set[Tuple[str, str]] = set()
        self._existing_baseline: Dict[Tuple[str, str], float] = {}
        self._matrix_baseline: Dict[str, float] = {}                # per-input fallback baseline
        self._best_observed_runtime: Dict[str, float] = {}          # input -> fastest runtime seen (adaptive timeout)

        self._failed_schedules: Set[Tuple[str, str]] = set()  # known failures
        self._batch_failed: Set[Tuple[str, str]] = set()  # failed in a batch, not yet seen by the loop

        self._random_fixed_pool: List[str] = []   # fixed mode: sampled once, reused every epoch
        self._sticky_pool: List[str] = []       # pool carried over across epochs
        self._accumulated_pool: Set[str] = set()  # pool grown across epochs

        self._predefined_pool_cache: List[str] = []   # full file contents, loaded once on first call
        self._predefined_pool_cache_set: Set[str] = set()  # fast membership test for execution-guided sticky
        self._predefined_fixed_pool: List[str] = []   # pre-subsampled once for fixed mode

        self._session_db: Optional['SessionDatabase'] = None
        self._lineage: Dict[Tuple[str, str], Dict[str, Any]] = {}

        topk = getattr(config, 'active_topk_per_matrix', 10)
        self._effective_topk: int = topk
        self._topk_increase_speed: int = 1

        self._effective_exploration_random: int = getattr(config, 'active_exploration_random', 0)

        self._best_valid_speedup: float = 0.0
        self._epochs_since_improvement: int = 0
        self._train_speedups: List[float] = []
        self._reward: float = 0.0
        self._window_size: int = 1
        self._should_stop_active: bool = False
        self._best_model_path: Optional[str] = None

        self._run_start_time: float = 0.0
        self._run_completion_reason: str = 'unknown'

        # Per-epoch timing accumulators (seconds)
        self._epoch_collection_times: List[float] = []   # data collection phase per epoch
        self._epoch_training_times: List[float] = []     # training (mini-epochs) per epoch

        self._epoch_hit_rates: List[float] = []          # hit_rate for each epoch
        self._epoch_sample_counts: List[int] = []        # total train samples after each epoch

        self._epoch_exec_sticky_stats: List[Tuple[int, int]] = []

        self._skipped_inputs: Dict[str, Dict[str, List[int]]] = {}

        self._round_new_labels: Dict[str, Dict[Tuple[str, str], List[Tuple[str, float]]]] = {}
        self._prequential: List[Dict[str, Any]] = []
        self._selection_round: int = 0
        self._selection_state: Optional[Dict[str, Any]] = None
        self._selection_checkpoint: Optional[str] = None
        self._best_epoch: Optional[int] = None
        self._best_checkpoint: Optional[str] = None
        self._closing_round_passes: int = 0
        self._last_round: int = -1
        self._epoch_passes: List[int] = []
        self._closing_round_s: float = 0.0

        self.run_id: str = uuid.uuid4().hex
        self._clean_start: Optional[Dict[str, Any]] = None     # what the clean-start guard checked
        self._spend: Dict[Tuple[int, str], Dict[str, float]] = {}
        self._spend_round: int = -1
        self._spend_kind: str = 'bootstrap'
        self._spend_lock = threading.Lock()
        self._startup_s: float = 0.0
        self._rounds: List[Dict[str, Any]] = []

        self._runtime_added: Dict[Tuple[str, str], float] = {}
        self._failed_added: Set[Tuple[str, str]] = set()
        self._inherited: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._inherited_served: int = 0
        self._sessions_doc: Optional[Dict[str, Any]] = None
        self._session_entry: Optional[Dict[str, Any]] = None
        self._wall_before_s: float = 0.0
        self._startup_first: Optional[float] = None
        self._stop = threading.Event()
        self._stop_reason: str = 'stop requested'
        self._critical: bool = False
        self._resume: Optional[rs.Opened] = None
        self._resume_state: Optional[Dict[str, Any]] = None
        self._resume_init: Optional[Dict[str, Any]] = None
        self._round_limit: int = int(getattr(config, 'num_epochs', 0) or 0)

        self._ucb_partition_labels: Optional[np.ndarray] = None
        self._ucb_pool_snapshot: Optional[List[str]] = None
        self._ucb_num_partitions: int = 0
        self._ucb_selected: int = -1
        self._ucb_total_epochs: int = 0
        self._ucb_visits: Dict[int, int] = {}
        self._ucb_rewards: Dict[int, float] = {}

    def _build_ucb_partitions(self, pool: List[str]) -> None:
        """K-means over the pool's embeddings, once at epoch 1; active_num_partitions=0 picks K by silhouette score."""
        try:
            from sklearn.cluster import KMeans
            from sklearn.metrics import silhouette_score
        except ImportError:
            self.logger.warning(
                "UCB partition: scikit-learn not available (pip install scikit-learn). "
                "Disabling UCB partition for this run."
            )
            self.config.active_use_ucb_partition = False
            return

        num_partitions     = getattr(self.config, 'active_num_partitions', 3)
        num_partitions_max = getattr(self.config, 'active_num_partitions_max', 8)
        auto_mode          = (num_partitions == 0)

        self.logger.info(
            f"UCB partition: embedding {len(pool)} schedules "
            f"({'auto-select K in [2,{num_partitions_max}]' if auto_mode else f'K={num_partitions}'})"
        )

        from ..selectors.base import CandidateSelector
        schedule_space = self._get_schedule_space_for_index()
        valid_pool, embeddings, _ = CandidateSelector.embed_schedule_pool(
            self.model, pool, schedule_space
        )

        if not embeddings:
            self.logger.warning(
                "UCB partition: no embeddings produced — disabling UCB partition."
            )
            self.config.active_use_ucb_partition = False
            return

        emb_array = np.array(embeddings)
        max_k = min(  # cap K to pool size
            num_partitions_max if auto_mode else num_partitions,
            len(valid_pool) - 1,
        )

        if auto_mode:
            best_k, best_labels, best_score = 2, None, -1.0
            for k in range(2, max_k + 1):
                km     = KMeans(n_clusters=k, random_state=0, n_init='auto')
                labels = km.fit_predict(emb_array)
                if len(set(labels)) < k:
                    continue
                score = silhouette_score(emb_array, labels)
                self.logger.info(f"  K={k}: silhouette={score:.4f}")
                if score > best_score:
                    best_score, best_k, best_labels = score, k, labels

            if best_labels is None:
                self.logger.warning(
                    "UCB partition: auto-sweep found no valid clustering — disabling UCB partition."
                )
                self.config.active_use_ucb_partition = False
                return

            self.logger.info(
                f"UCB partition: auto-selected K={best_k} (best silhouette={best_score:.4f})"
            )
            final_labels   = best_labels
            num_partitions = best_k
        else:
            num_partitions = min(num_partitions, max_k)  # clamp to pool size
            km           = KMeans(n_clusters=num_partitions, random_state=0, n_init='auto')
            final_labels = km.fit_predict(emb_array)
            score        = silhouette_score(emb_array, final_labels)
            self.logger.info(f"UCB partition: K={num_partitions}, silhouette={score:.4f}")

        self._ucb_pool_snapshot    = valid_pool
        self._ucb_partition_labels = final_labels
        self._ucb_num_partitions   = num_partitions
        self._ucb_visits           = {k: 0   for k in range(num_partitions)}
        self._ucb_rewards          = {k: 0.0 for k in range(num_partitions)}

        for k in range(num_partitions):
            size = int((final_labels == k).sum())
            self.logger.info(f"  Partition {k}: {size} schedules")

    def _ucb_select_partition(self) -> int:
        """UCB1 partition selection. Visits all partitions once before scoring."""
        for k in range(self._ucb_num_partitions):
            if self._ucb_visits.get(k, 0) == 0:
                return k

        total  = self._ucb_total_epochs
        scores = {
            k: self._ucb_rewards[k] + math.sqrt(2 * math.log(1 + total) / self._ucb_visits[k])
            for k in range(self._ucb_num_partitions)
        }
        self.logger.info(
            f"UCB scores: { {k: f'{v:.4f}' for k, v in scores.items()} }"
        )
        return max(scores, key=scores.__getitem__)

    def _ucb_apply(self, pool: List[str]) -> List[str]:
        """Partition the pool if needed, select via UCB1, return filtered pool."""
        if self._ucb_partition_labels is None:
            self._build_ucb_partitions(pool)
            if not getattr(self.config, 'active_use_ucb_partition', False):
                return pool

        self._ucb_selected = self._ucb_select_partition()
        self.logger.info(
            f"UCB: selected partition {self._ucb_selected} "
            f"(visits={self._ucb_visits.get(self._ucb_selected, 0)}, "
            f"reward={self._ucb_rewards.get(self._ucb_selected, 0.0):.4f})"
        )

        label_map = {
            s: int(self._ucb_partition_labels[i])
            for i, s in enumerate(self._ucb_pool_snapshot)
        }
        filtered = [s for s in pool if label_map.get(s, -1) == self._ucb_selected]

        if not filtered:
            self.logger.warning(
                f"UCB: partition {self._ucb_selected} yielded empty pool after filtering "
                f"— falling back to full pool (reward update suppressed)."
            )
            self._ucb_selected = -1   # no reward update this epoch
            return pool

        self.logger.info(
            f"UCB: pool {len(pool)} → {len(filtered)} schedules "
            f"(partition {self._ucb_selected} of {self._ucb_num_partitions})"
        )
        return filtered

    def _ucb_update_reward(self, quality: float) -> None:
        """Update reward and visit count for the selected partition."""
        k = self._ucb_selected
        if k < 0:
            return
        self._ucb_rewards[k]  = max(self._ucb_rewards.get(k, 0.0), quality)  # keep best
        self._ucb_visits[k]   = self._ucb_visits.get(k, 0) + 1
        self._ucb_total_epochs += 1
        self.logger.info(
            f"UCB partition {k} updated: reward={self._ucb_rewards[k]:.4f}, "
            f"visits={self._ucb_visits[k]}, total_ucb_epochs={self._ucb_total_epochs}"
        )

    def train(self, resume_from: Optional[str] = None) -> None:
        """Collect, train_epoch, validate_epoch per round; each round has its own seed and ends with a checkpoint."""
        if resume_from:
            raise ValueError("train(resume_from=...) is gone: resume a run with `train ... --resume RUN_DIR`")
        start_epoch = 0 if self._resume is None else self._resume.round + 1

        mini_epochs  = int(getattr(self.config, 'active_mini_epochs', 1))
        use_pipeline = getattr(self.config, 'active_pipeline', False)
        if mini_epochs < 0 or (mini_epochs == 0 and not use_pipeline):
            raise ValueError(f"active_mini_epochs = {mini_epochs}: expected N >= 1, "
                             f"or 0 (no cap) with active_pipeline")
        serial_passes = max(1, mini_epochs)

        self._run_start_time = time.monotonic()
        self._run_completion_reason = 'matched_epochs' if self._matched_epochs else 'max_epochs'
        if self._matched_epochs:
            m = self._matched_epochs
            (self.logger.info if m['converged'] else self.logger.warning)(
                f"Stopping: {m['epochs']} rounds, matched to {m['source']} "
                f"(sha256 {m['sha256'][:12]}, {m['completion_reason']}, seed {m['seed']}"
                f"{'' if m['converged'] else ', NOT CONVERGED'}); early stops off")
        self.logger.info(f"Seed: {self.config.seed}")

        self.logger.info("Starting active learning training...")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(
            f"Epochs: {self._round_limit}"
            + (f" (from round {start_epoch})" if start_epoch else "")
            + f", mini_epochs per round: {mini_epochs}, "
            f"pipeline: {'enabled' if use_pipeline else 'disabled'}"
        )
        self.logger.info(
            f"Early stopping — speedup: "
            f"{'enabled (primary)' if self.config.active_use_speedup_stopping else 'disabled'}, "
            f"loss: {'enabled' if self.config.use_val_loss else 'disabled'}"
        )

        self._begin_session()
        old_handlers = self._install_signal_handlers()
        try:
            self._run_rounds(start_epoch, mini_epochs, use_pipeline, serial_passes)
        except MeasurerUnavailable as e:
            self._end_session('measurer_lost', str(e))
            stop = RunInterrupted('measurer_lost', str(e))
            stop.run_dir = self.model_save_dir
            raise stop from e
        except RunInterrupted as e:
            self._end_session(e.reason, e.detail)
            e.run_dir = self.model_save_dir
            raise
        except BaseException as e:
            self._end_session('error', f"{type(e).__name__}: {e}")
            raise
        finally:
            self._restore_signal_handlers(old_handlers)

    def _run_rounds(self, start_epoch: int, mini_epochs: int, use_pipeline: bool, serial_passes: int) -> None:
        """The rounds from start_epoch to the limit, then the closing round, the final model and the run's record."""
        for epoch in range(start_epoch, self._round_limit):
            set_seed(derive_seed(self.config.seed, 'train', epoch))
            try:
                if (use_pipeline
                        and epoch > 0
                        and self.config.training_type == 'activelearn'):
                    self.logger.info(
                        f"Active learning: collecting data for epoch {epoch} [pipelined]"
                    )
                    train_plan, val_plan = self._select_candidates(epoch)   # Phase A

                    train_loss, val_loss = 0.0, 0.0
                    _epoch_pure_train_s = 0.0   # time in train_epoch + validate_epoch only
                    self.prepare_mini_epochs(epoch)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as _ex:
                        _future = _ex.submit(
                            self._execute_and_update, train_plan, val_plan, epoch
                        )                                                    # Phase B
                        self.logger.info(f"Epoch {epoch} [pipeline]: measuring thread started")
                        if self.measures_on_training_device():
                            _future.result()

                        _mini = 0
                        while True:
                            _t = time.monotonic()
                            train_loss = self.train_epoch(epoch)
                            val_loss   = self.validate_epoch(epoch) if self.config.use_val_loss else 0.0
                            _epoch_pure_train_s += time.monotonic() - _t
                            self.logger.info(
                                f"--- Epoch {epoch}.{_mini} [pipeline]: "
                                f"Train {train_loss:.6f} Valid {val_loss:.6f} ---"
                            )
                            _mini += 1
                            if mini_epochs > 0:
                                if _mini >= mini_epochs:
                                    break
                            elif _future.done():
                                break

                        _future.result()   # wait for Phase B and re-raise any exceptions
                        self.logger.info(
                            f"Epoch {epoch} [pipeline]: {_mini} training pass(es) "
                            f"(mini_epochs={mini_epochs if mini_epochs > 0 else '0: until measured'})"
                        )
                    self._epoch_training_times.append(_epoch_pure_train_s)
                    self._epoch_passes.append(_mini)
                    self._log_prequential(epoch)

                else:
                    self.on_epoch_end(epoch)   # Phase A + B sequentially

                    self.prepare_mini_epochs(epoch)

                    _epoch_train_start = time.monotonic()
                    train_loss, val_loss = 0.0, 0.0
                    for mini in range(serial_passes):
                        train_loss = self.train_epoch(epoch)
                        val_loss   = self.validate_epoch(epoch) if self.config.use_val_loss else 0.0
                        _tag = f".{mini}" if serial_passes > 1 else ""
                        self.logger.info(
                            f"--- Epoch {epoch}{_tag}: "
                            f"Train {train_loss:.6f} Valid {val_loss:.6f} ---"
                        )
                    self._epoch_training_times.append(time.monotonic() - _epoch_train_start)
                    self._epoch_passes.append(serial_passes)

            except (torch.cuda.OutOfMemoryError, RuntimeError) as _cuda_err:
                if isinstance(_cuda_err, RuntimeError) and 'CUDA' not in str(_cuda_err):
                    raise  # not a CUDA error
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                _reason = 'oom' if isinstance(_cuda_err, torch.cuda.OutOfMemoryError) else 'cuda_error'
                self.logger.error(
                    f"CUDA error at epoch {epoch} — saving current state and stopping. "
                    f"Error: {_cuda_err}"
                )
                self._run_completion_reason = _reason
                break

            self._last_round = epoch
            self._rounds.append({'round': epoch, 'end_s': round(self._elapsed_s(), 3),
                                 'snapshot': self._save_round_snapshot(epoch)})

            stop: Optional[str] = None
            if self.config.use_val_loss and val_loss > 0.0:
                if self.config.early_stopping_enabled and self._apply_loss_early_stopping(epoch, train_loss, val_loss):
                    stop = 'early_stop_loss'
            elif epoch % self.config.save_interval == 0:
                self.save_checkpoint(epoch, train_loss, val_loss)

            if stop is None and self.config.active_use_speedup_stopping and self._should_stop_active:
                self.logger.info(
                    f"Early stopping (speedup) triggered after epoch {epoch}. "
                    f"Best speedup: {self._best_valid_speedup:.4f}x"
                )
                stop = 'early_stop_speedup'

            self._checkpoint_round(epoch)
            if stop is not None:
                self._run_completion_reason = stop
                break

        self._closing_round(serial_passes)
        self.logger.info("Training completed!")
        if self._best_model_path:
            self.logger.info(
                f"Best model by speedup: {self._best_model_path} "
                f"(speedup={self._best_valid_speedup:.4f}x)"
            )
        try:
            self.save_final_model()
        except Exception as _e:
            self.logger.error(f"save_final_model failed (CUDA context may be corrupted): {_e}")
        self._end_session('completed' if self._run_completion_reason not in rs.UNFINISHED
                          else self._run_completion_reason, self._run_completion_reason)
        self._save_run_stats()

    def _closing_round(self, passes: int) -> None:
        """Train once more on every label without measuring, so a pipelined run's last labels are trained on."""
        last = self._last_round
        if (not getattr(self.config, 'active_pipeline', False) or last < 1
                or self._run_completion_reason in ('oom', 'cuda_error')):
            return
        set_seed(derive_seed(self.config.seed, 'train-closing', last))
        t = time.monotonic()
        self.prepare_mini_epochs(last)
        for mini in range(passes):
            train_loss = self.train_epoch(last)
            val_loss = self.validate_epoch(last) if self.config.use_val_loss else 0.0
            self.logger.info(f"--- Closing round after epoch {last}.{mini}: "
                             f"Train {train_loss:.6f} Valid {val_loss:.6f} ---")
        self._closing_round_s = time.monotonic() - t
        self._closing_round_passes = passes

    def _save_run_stats(self) -> None:
        """Write AL run statistics to the model save directory and to the global DB."""
        import json

        total_time_s     = self._elapsed_s()
        total_collect_s  = sum(self._epoch_collection_times)
        total_train_s    = sum(self._epoch_training_times)
        epochs_completed = len(self._epoch_hit_rates)
        final_hit_rate   = self._epoch_hit_rates[-1] if self._epoch_hit_rates else 0.0
        final_samples    = self._epoch_sample_counts[-1] if self._epoch_sample_counts else 0

        exec_sticky_epochs = len(self._epoch_exec_sticky_stats)
        exec_sticky_from_data    = [e[0] for e in self._epoch_exec_sticky_stats]
        exec_sticky_from_fallback= [e[1] for e in self._epoch_exec_sticky_stats]
        exec_sticky_coverage     = (
            round(sum(exec_sticky_from_data) /
                  max(sum(exec_sticky_from_data) + sum(exec_sticky_from_fallback), 1), 4)
            if exec_sticky_epochs > 0 else None
        )

        stats: Dict[str, Any] = {
            'timestamp':            self.timestamp,
            'completion_reason':    self._run_completion_reason,
            'epochs_completed':     epochs_completed,
            'total_time_s':         round(total_time_s, 3),
            'total_collection_s':   round(total_collect_s, 3),
            'total_training_s':     round(total_train_s, 3),
            'collection_time_per_epoch_s': [round(t, 3) for t in self._epoch_collection_times],
            'training_time_per_epoch_s':   [round(t, 3) for t in self._epoch_training_times],
            'final_total_samples':  final_samples,
            'samples_per_epoch':    list(self._epoch_sample_counts),
            'final_hit_rate':       round(final_hit_rate, 4),
            'hit_rate_per_epoch':   [round(h, 4) for h in self._epoch_hit_rates],
            'best_speedup':         round(self._best_valid_speedup, 4),
            'speedup_per_epoch':    [round(s, 4) for s in self._train_speedups],
            'exec_sticky_enabled':               exec_sticky_epochs > 0,
            'exec_sticky_epochs_active':         exec_sticky_epochs,
            'exec_sticky_coverage':              exec_sticky_coverage,
            'exec_sticky_from_data_per_epoch':     exec_sticky_from_data,
            'exec_sticky_from_fallback_per_epoch': exec_sticky_from_fallback,
            'skipped_inputs':       dict(self._skipped_inputs),
            'skipped_input_count':  len(self._skipped_inputs),
            'seed':                 self.config.seed,
            'matched_epochs':       self._matched_epochs,
            'best_epoch':           self._best_epoch,
            'best_checkpoint_sha256': self._best_checkpoint,
            'pipelined':            bool(getattr(self.config, 'active_pipeline', False)),
            'closing_round_passes': self._closing_round_passes,
            'closing_round_s':      round(self._closing_round_s, 3),
            'mini_epochs':          int(getattr(self.config, 'active_mini_epochs', 1)),
            'passes_per_epoch':     list(self._epoch_passes),
            'prequential_per_epoch': list(self._prequential),
            'run_id':               self.run_id,
            'startup_s':            round(self._startup_first if self._startup_first is not None else self._startup_s, 3),
            'rounds':               [dict(r) for r in self._rounds],
            'spend':                [{'round': r, 'kind': k, 'ok': int(v['ok']), 'failed': int(v['failed']),
                                      'machine_s': round(v['machine_s'], 3), 'costed': int(v['costed'])}
                                     for (r, k), v in sorted(self._spend.items())],
            'sessions':             list((self._sessions_doc or {}).get('sessions') or []),
            'gaps':                 rs.gaps((self._sessions_doc or {}).get('sessions') or []),
            'round_limit':          self._round_limit,
            'training_type':        self.config.training_type,
            'num_epochs_config':    self.config.num_epochs,
            'model_save_dir':       self.model_save_dir,
        }

        stats_path = os.path.join(self.model_save_dir, 'al_run_stats.json')
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        self.logger.info(
            f"AL run stats saved: {stats_path} "
            f"(epochs={epochs_completed}, total={total_time_s:.1f}s, "
            f"collect={total_collect_s:.1f}s, train={total_train_s:.1f}s, "
            f"final_hit_rate={final_hit_rate:.3f}, samples={final_samples}, "
            f"best_speedup={self._best_valid_speedup:.4f}x, "
            f"reason={self._run_completion_reason})"
        )

        self._persist_run_stats_to_db(stats)
        self._log_validation_look(stats)

    def _log_validation_look(self, stats: Dict[str, Any]) -> None:
        """Training-time validation is one look per run, not one per round."""
        val = self.get_val_inputs()
        if not val:
            return
        desc = looks.describe_inputs(val)
        looks.append("training-validation", looks.split_of(desc, "validation"), **desc,
                     run_id=self.run_id, run_dir=self.model_save_dir, config_sha256=looks.command_config_sha256(),
                     metric="validation quality per round (geomean speedup of the round's best label)",
                     values=list(self._train_speedups), rounds=stats.get("epochs_completed"),
                     best_epoch=stats.get("best_epoch"), completion_reason=stats.get("completion_reason"))

    def _persist_run_stats_to_db(self, stats: Dict[str, Any]) -> None:
        """Insert this AL run summary into the global ExecutionDatabase."""
        try:
            db = get_global_db()
            db.record_al_run(stats)
        except Exception as e:
            self.logger.warning(f"Failed to persist AL run stats to DB: {e}")

    def on_epoch_end(self, epoch: int) -> None:
        """Collect step (non-pipelined): select candidates then execute them sequentially."""
        if self.config.training_type != 'activelearn':
            return
        self.logger.info(f"Active learning: collecting data for epoch {epoch}")
        train_plan, val_plan = self._select_candidates(epoch)
        self._execute_and_update(train_plan, val_plan, epoch)
        self._log_prequential(epoch)

    def _select_candidates(
        self, epoch: int
    ) -> Tuple[
        List[Tuple[str, str, List[str]]],   # train: [(input_path, input_name, candidates)]
        List[Tuple[str, str, List[str]]],   # val:   [(input_path, input_name, candidates)]
    ]:
        """Phase A: model-guided selection per input. Nothing runs here, so _execute_and_update can overlap training."""
        pool = self.get_candidate_pool(epoch)
        if not pool:
            self.logger.warning(f"Epoch {epoch}: empty candidate pool — no candidates selected.")
            return [], []

        self.model.eval()

        if getattr(self.config, 'active_use_ucb_partition', False) and epoch > 0:
            pool = self._ucb_apply(pool)

        self._selection_round = epoch
        if epoch == 0:
            selector = RandomSelector(self.round_seed('bootstrap'))
        else:
            selector = self.get_candidate_selector()
            schedule_space = self._get_schedule_space_for_index()
            selector.build_index(self.model, pool, schedule_space)
        checkpoint = self._model_checkpoint_hash()
        self._selection_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        self._selection_checkpoint = checkpoint

        def note(input_name: str, scheds, chooser, explore: bool) -> None:
            for s in scheds:
                self._lineage[(input_name, s)] = {"selector": type(chooser).__name__, "al_round": epoch,
                                                  "checkpoint": checkpoint, "explore": explore}

        _expl_hnsw   = getattr(self.config, 'active_exploration_hnsw', 0)
        _expl_random = self._effective_exploration_random
        _use_exploration = (epoch > 0 and _expl_hnsw > 0 and _expl_random > 0)
        _exploration_selector = RandomSelector(self.round_seed('explore-train')) if _use_exploration else None

        topk_per_input = getattr(self.config, 'active_topk_per_matrix', 10)

        try:
            from tqdm import tqdm as _tqdm
            _has_tqdm = True
        except ImportError:
            _has_tqdm = False

        train_plan: List[Tuple[str, str, List[str]]] = []
        _train_src = self.get_train_inputs()
        train_iter = (
            _tqdm(_train_src, desc=f"Epoch {epoch:>3} [select]", unit="inp", leave=False)
            if _has_tqdm else _train_src
        )

        for input_path in train_iter:
            input_name = self.get_input_name(input_path)
            with torch.no_grad():
                input_emb = self.get_input_embedding(input_path)
            if input_emb is None:
                self._skipped_inputs.setdefault(input_name, {'train': [], 'val': []})['train'].append(epoch)
                self.logger.warning(f"Epoch {epoch}: skipped train input '{input_name}' (embedding returned None)")
                continue

            invalid_for_input = self._build_invalid_set_for_input(pool, input_path)
            chooser = (self.random_picker(selector, input_path, 'bootstrap' if epoch == 0 else 'random')
                       if isinstance(selector, RandomSelector) else selector)
            candidates = chooser.select(
                self.model, input_emb, pool,
                k=self._effective_topk,
                excluded=invalid_for_input,
            )
            note(input_name, candidates, chooser, explore=False)

            if _use_exploration:
                n_random = max(1, round(self._effective_topk * _expl_random / _expl_hnsw))
                explorer = self.random_picker(_exploration_selector, input_path, 'explore-train')
                rand_candidates = explorer.select(
                    self.model, input_emb, pool,
                    k=n_random,
                    excluded=invalid_for_input | set(candidates),
                )
                note(input_name, rand_candidates, explorer, explore=True)
                if rand_candidates:
                    self.logger.debug(
                        f"Exploration mix: {len(candidates)} HNSW + {len(rand_candidates)} random"
                        f" (ratio {_expl_hnsw}:{_expl_random})"
                    )
                candidates = list(candidates) + rand_candidates

            train_plan.append((input_path, input_name, list(candidates)))

        val_plan: List[Tuple[str, str, List[str]]] = []

        _val_mode    = getattr(self.config, 'active_val_mode', 'iterative')
        _val_topk    = getattr(self.config, 'active_val_topk_per_matrix', 0) or topk_per_input
        _val_initial = getattr(self.config, 'active_val_initial_samples_per_input', 20)

        # fixed: collect once at epoch 0 only.
        if _val_mode == 'fixed' and epoch > 0:
            return train_plan, val_plan

        _val_src = self.get_val_inputs()
        val_iter = (
            _tqdm(_val_src, desc=f"Epoch {epoch:>3} [sel-v ]", unit="inp", leave=False)
            if _has_tqdm else _val_src
        )

        _val_selector = selector
        _val_exploration_selector = (
            RandomSelector(self.round_seed('explore-val')) if (_val_mode == 'iterative' and _use_exploration) else None
        )

        for input_path in val_iter:
            input_name = self.get_input_name(input_path)
            with torch.no_grad():
                input_emb = self.get_input_embedding(input_path)
            if input_emb is None:
                self._skipped_inputs.setdefault(input_name, {'train': [], 'val': []})['val'].append(epoch)
                self.logger.warning(f"Epoch {epoch}: skipped val input '{input_name}' (embedding returned None)")
                continue

            invalid_for_val = self._build_invalid_set_for_input(pool, input_path)

            if _val_mode == 'iterative':
                already_executed_val = {s for (n, s) in self._val_runtime if n == input_name}
                invalid_for_val = invalid_for_val | already_executed_val

            k_val = _val_initial if _val_mode == 'fixed' else _val_topk
            val_chooser = (self.random_picker(_val_selector, input_path,
                                              'bootstrap-val' if epoch == 0 else 'random-val')
                           if isinstance(_val_selector, RandomSelector) else _val_selector)
            val_candidates = val_chooser.select(
                self.model, input_emb, pool,
                k=k_val,
                excluded=invalid_for_val,
            )
            note(input_name, val_candidates, val_chooser, explore=False)

            if _val_mode == 'iterative' and _val_exploration_selector is not None:
                n_random = max(1, round(_val_topk * _expl_random / _expl_hnsw))
                val_explorer = self.random_picker(_val_exploration_selector, input_path, 'explore-val')
                rand_val = val_explorer.select(
                    self.model, input_emb, pool,
                    k=n_random,
                    excluded=invalid_for_val | set(val_candidates),
                )
                note(input_name, rand_val, val_explorer, explore=True)
                val_candidates = list(val_candidates) + rand_val

            val_plan.append((input_path, input_name, list(val_candidates)))

        return train_plan, val_plan

    def _model_checkpoint_hash(self) -> Optional[str]:
        """sha256 over the model's parameters and buffers: which model chose a round's labels."""
        import hashlib
        model = getattr(self, "model", None)
        if model is None or not hasattr(model, "state_dict"):
            return None
        h = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            h.update(name.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def predict_runtimes(self, input_path: str, schedules: List[str]) -> Optional[np.ndarray]:
        """Predicted cost per schedule on one input: lower is faster, NaN if not encodable; None if unsupported."""
        return None

    def _log_prequential(self, epoch: int) -> None:
        """Score the model on this round's new labels before training on them; logged only, never a stopping rule."""
        if not getattr(self.config, 'active_prequential', True) or self.model is None:
            return
        new = self._round_new_labels or {}
        row: Dict[str, Any] = {'epoch': epoch, 'pipelined': bool(getattr(self.config, 'active_pipeline', False)) and epoch > 0}
        was_training = self.model.training
        self.model.eval()
        try:
            for split in ('train', 'val'):
                scores = []
                n_labels = 0
                for (input_path, _name), pairs in sorted(new.get(split, {}).items()):
                    if len(pairs) < 2:
                        continue
                    with torch.no_grad():
                        pred = self.predict_runtimes(input_path, [s for s, _ in pairs])
                    if pred is None:
                        row['unscored'] = f"{type(self).__name__} has no predict_runtimes"
                        break
                    sc = prequential_scores(pred, [r for _, r in pairs])
                    if sc is not None:
                        scores.append(sc)
                        n_labels += sc['n']
                row[split] = _summarise_prequential(scores, n_labels)
        finally:
            if was_training:
                self.model.train()
        self._prequential.append(row)
        parts = []
        for split in ('train', 'val'):
            s = row.get(split) or {}
            if s.get('inputs'):
                parts.append(f"{split}: {s['inputs']} inputs, {s['labels']} labels, "
                             f"tau {s['kendall_tau']}, pairwise {s['pairwise_acc']}, peak@1 {s['peak_at_1']}")
        self.logger.info(f"Epoch {epoch} [preq  ] " + ("; ".join(parts) if parts else
                         row.get('unscored', 'no input with two or more new labels')))

    def lineage_for(self, input_name: str, sched_str: str) -> Dict[str, Any]:
        """What chose this schedule for this input, for its measurement record ({} if unknown)."""
        return dict(self._lineage.get((input_name, sched_str), {}))

    def _execute_and_update(
        self,
        train_plan: List[Tuple[str, str, List[str]]],
        val_plan: List[Tuple[str, str, List[str]]],
        epoch: int,
    ) -> None:
        """Execute pre-selected candidates and update AL state. No model access: safe to run in a background thread."""
        _collection_start = time.monotonic()
        topk_per_input = getattr(self.config, 'active_topk_per_matrix', 10)
        _expl_hnsw   = getattr(self.config, 'active_exploration_hnsw', 0)
        _expl_random = self._effective_exploration_random
        _use_exploration = (epoch > 0 and _expl_hnsw > 0 and _expl_random > 0)

        try:
            from tqdm import tqdm as _tqdm
            _has_tqdm = True
        except ImportError:
            _has_tqdm = False

        epoch_runtimes: List[float] = []
        epoch_references: List[float] = []
        epoch_new = 0
        new_labels: Dict[str, Dict[Tuple[str, str], List[Tuple[str, float]]]] = {'train': {}, 'val': {}}
        epoch_candidates_seen = 0
        epoch_already_seen = 0

        if getattr(self.config, 'active_reorder_inputs', False):
            train_plan = sorted(
                train_plan,
                key=lambda t: sum(1 for s in t[2] if (t[1], s) not in self._existing_runtime),
                reverse=True,
            )
        self._spend_round, self._spend_kind = epoch, 'train'
        self._dispatch_ahead(list(train_plan) + list(val_plan))

        train_iter = (
            _tqdm(train_plan, desc=f"Epoch {epoch:>3} [exec  ]", unit="inp", leave=False)
            if _has_tqdm else train_plan
        )

        for input_path, input_name, candidates in train_iter:
            self._check_stop()
            best_runtime: Optional[float] = None
            best_ref: Optional[float] = None
            self._premeasure(input_name, input_path, candidates)

            for sched_str in candidates:
                key = (input_name, sched_str)

                if key in self._failed_schedules:
                    continue
                if not self.is_schedule_valid_for_input(sched_str, input_path):
                    continue

                epoch_candidates_seen += 1
                if key in self._train_runtime:
                    epoch_already_seen += 1

                runtime_ms, ref_ms = self._execute_and_cache(
                    input_name, input_path, sched_str, is_train=True
                )
                if runtime_ms is None:
                    continue

                if self._persist_train_sample(input_name, sched_str, runtime_ms, epoch):
                    epoch_new += 1
                    new_labels['train'].setdefault((input_path, input_name), []).append((sched_str, runtime_ms))

                if best_runtime is None or runtime_ms < best_runtime:
                    best_runtime = runtime_ms
                    best_ref = ref_ms

            if best_runtime is not None and best_ref is not None:
                epoch_runtimes.append(best_runtime)
                epoch_references.append(best_ref)

        hit_rate = (
            epoch_already_seen / epoch_candidates_seen
            if epoch_candidates_seen > 0
            else 0.0
        )
        self._maybe_update_dynamic_topk(hit_rate, topk_per_input)

        self._epoch_hit_rates.append(hit_rate)
        total_train_samples = len(self._train_runtime)
        self._epoch_sample_counts.append(total_train_samples)

        train_quality = (
            self.compute_quality(epoch_runtimes, epoch_references)
            if epoch_runtimes
            else 0.0
        )
        _expl_tag = f", exploration={_expl_hnsw}:{_expl_random}" if _use_exploration else ""
        self.logger.info(
            f"Epoch {epoch} [exec  ] new={epoch_new}, total_samples={total_train_samples}, "
            f"train_quality={train_quality:.4f}, "
            f"hit_rate={hit_rate:.3f} ({epoch_already_seen}/{epoch_candidates_seen}), "
            f"effective_topk={self._effective_topk}{_expl_tag}"
        )

        if getattr(self.config, 'active_use_ucb_partition', False) and self._ucb_selected >= 0:
            self._ucb_update_reward(train_quality)

        val_runtimes: List[float] = []
        val_references: List[float] = []

        val_iter = (
            _tqdm(val_plan, desc=f"Epoch {epoch:>3} [exec-v]", unit="inp", leave=False)
            if _has_tqdm else val_plan
        )

        self._spend_kind = 'val'
        for input_path, input_name, val_candidates in val_iter:
            self._check_stop()
            best_val_runtime: Optional[float] = None
            best_val_ref: Optional[float] = None
            self._premeasure(input_name, input_path, val_candidates)

            for sched_str in val_candidates:
                key = (input_name, sched_str)
                if key in self._failed_schedules:
                    continue
                if not self.is_schedule_valid_for_input(sched_str, input_path):
                    continue

                runtime_ms, ref_ms = self._execute_and_cache(
                    input_name, input_path, sched_str
                )
                if runtime_ms is None:
                    continue

                if self._persist_val_sample(input_name, sched_str, runtime_ms, epoch):
                    new_labels['val'].setdefault((input_path, input_name), []).append((sched_str, runtime_ms))

                if best_val_runtime is None or runtime_ms < best_val_runtime:
                    best_val_runtime = runtime_ms
                    best_val_ref = ref_ms

            if best_val_runtime is not None and best_val_ref is not None:
                val_runtimes.append(best_val_runtime)
                val_references.append(best_val_ref)

        if val_runtimes:
            valid_quality = self.compute_quality(val_runtimes, val_references)
            self.logger.info(
                f"Epoch {epoch} [exec-v] executions={len(val_runtimes)}, "
                f"valid_quality={valid_quality:.4f}x"
            )
            self._update_active_state(epoch, valid_quality)
        else:
            self.logger.warning(
                f"Epoch {epoch}: no val quality data collected, "
                f"skipping speedup early-stop update"
            )

        self._epoch_collection_times.append(time.monotonic() - _collection_start)
        self._round_new_labels = new_labels

    def _persist_train_sample(
        self,
        input_name: str,
        sched_str: str,
        runtime_ms: float,
        epoch: int,
    ) -> bool:
        """Insert into the session DB. Returns True if newly inserted."""
        selector = self._lineage.get((input_name, sched_str), {}).get('selector')
        return _session_db_of(self).add_train_sample(input_name, sched_str, runtime_ms, epoch, selector)

    def _persist_val_sample(
        self,
        input_name: str,
        sched_str: str,
        runtime_ms: float,
        epoch: int,
    ) -> bool:
        """Insert a validation sample into the session DB. Returns True if newly inserted."""
        selector = self._lineage.get((input_name, sched_str), {}).get('selector')
        return _session_db_of(self).add_val_sample(input_name, sched_str, runtime_ms, epoch, selector)

    def _get_excluded(
        self, input_name: str, samples: Set[Tuple[str, str]]
    ) -> Set[str]:
        """Return schedule strings already collected for this input."""
        return {s for (n, s) in samples if n == input_name}

    def _build_invalid_set_for_input(
        self, pool: List[str], input_path: str
    ) -> Set[str]:
        """Return pool entries that are invalid for input_path; passed as excluded to selector.select()."""
        if type(self).is_schedule_valid_for_input is ActiveLearningPipeline.is_schedule_valid_for_input:
            return set()
        return {s for s in pool if not self.is_schedule_valid_for_input(s, input_path)}

    def _premeasure_plan(self, input_name: str, input_path: str,
                         candidates: List[str]) -> Tuple[List[str], Optional[float]]:
        """What _premeasure measures: the uncached, unfailed, valid candidates, with the best runtime so far as hint."""
        todo = [s for s in dict.fromkeys(candidates)
                if (input_name, s) not in self._existing_runtime
                and (input_name, s) not in self._failed_schedules
                and (input_name, s) not in self._inherited
                and self.is_schedule_valid_for_input(s, input_path)]
        _factor = getattr(self.config, 'active_adaptive_timeout_factor', 0.0)
        _best = self._best_observed_runtime.get(input_name)
        hint = _factor * _best if _factor > 0 and _best is not None else None
        return todo, hint

    def _dispatch_ahead(self, plan: List[Tuple[str, str, List[str]]]) -> None:
        """Submit the round's batches ahead in plan order (train, then validation), each as _premeasure will ask."""
        for input_path, input_name, candidates in plan:
            todo, hint = self._premeasure_plan(input_name, input_path, candidates)
            if todo and not self.submit_schedules(input_name, input_path, todo, timeout_hint_ms=hint):
                return

    def _premeasure(self, input_name: str, input_path: str, candidates: List[str]) -> None:
        """Batched systems: one call measures an input's uncached candidates into the cache the candidate loop reads."""
        todo, hint = self._premeasure_plan(input_name, input_path, candidates)
        if not todo:
            return
        results = self.execute_schedules(input_name, input_path, todo, timeout_hint_ms=hint)
        if results is None:
            return
        if len(results) != len(todo):
            raise RuntimeError(f"execute_schedules returned {len(results)} results for {len(todo)} schedules")
        for sched_str, (runtime_ms, ref_ms) in zip(todo, results):
            key = (input_name, sched_str)
            if runtime_ms is None:
                self._batch_failed.add(key)
                continue
            _current_best = self._best_observed_runtime.get(input_name)
            if _current_best is None or runtime_ms < _current_best:
                self._best_observed_runtime[input_name] = runtime_ms
            self._cache_label(key, runtime_ms)
            if ref_ms is not None:
                self._existing_baseline[key] = ref_ms
                self._matrix_baseline[input_name] = ref_ms

    def _execute_and_cache(
        self,
        input_name: str,
        input_path: str,
        sched_str: str,
        is_train: bool = False,
    ) -> Tuple[Optional[float], Optional[float]]:
        """Return (runtime_ms, ref_ms); cache hit avoids re-execution. is_train=True records in _train_runtime."""
        key = (input_name, sched_str)
        if key in self._batch_failed:
            self._batch_failed.discard(key)
            self._note_failed(key)
            return None, None
        runtime_ms = self._existing_runtime.get(key)
        if runtime_ms is not None:
            if is_train:
                self._train_runtime.add(key)
            else:
                self._val_runtime.add(key)
            ref_ms = (
                self._existing_baseline.get(key)
                or self._matrix_baseline.get(input_name)
            )
            return runtime_ms, ref_ms

        _factor = getattr(self.config, 'active_adaptive_timeout_factor', 0.0)
        timeout_hint_ms = None
        if _factor > 0:
            _best = self._best_observed_runtime.get(input_name)
            if _best is not None:
                timeout_hint_ms = _factor * _best

        inherited = self._inherited.pop(key, None) if self._inherited else None
        if inherited is not None:
            runtime_ms, ref_ms = self._serve_inherited(input_name, key, inherited)
        else:
            runtime_ms, ref_ms = self.execute_schedule(
                input_name, input_path, sched_str, timeout_hint_ms=timeout_hint_ms
            )
        if runtime_ms is None:
            self._note_failed(key)
            return None, None

        _current_best = self._best_observed_runtime.get(input_name)
        if _current_best is None or runtime_ms < _current_best:
            self._best_observed_runtime[input_name] = runtime_ms

        self._cache_label(key, runtime_ms)
        if is_train:
            self._train_runtime.add(key)
        else:
            self._val_runtime.add(key)
        if ref_ms is not None:
            self._existing_baseline[key] = ref_ms
            self._matrix_baseline[input_name] = ref_ms
        return runtime_ms, ref_ms

    def _update_active_state(self, epoch: int, epoch_quality: float) -> None:
        """Update speedup-tracking state and check early-stop condition."""
        self._train_speedups.append(epoch_quality)

        self._reward = epoch_quality + math.log(1 + self._best_valid_speedup) * (
            epoch_quality - self._best_valid_speedup
        )

        if epoch_quality > self._best_valid_speedup:
            self._best_valid_speedup = epoch_quality
            self._epochs_since_improvement = 0
            best_path = os.path.join(self.model_save_dir, "best_model_speedup.pth")
            state = getattr(self, '_selection_state', None)
            torch.save(state if state is not None else self.model.state_dict(), best_path)
            self._best_model_path = best_path
            self._best_epoch = epoch
            self._best_checkpoint = getattr(self, '_selection_checkpoint', None)
            self.logger.info(
                f"Epoch {epoch}: new best quality {epoch_quality:.4f}, "
                f"model saved to {best_path}"
            )
        else:
            self._epochs_since_improvement += 1

        patience = self.config.active_early_stop_patience
        if self._epochs_since_improvement >= patience:
            self.logger.info(
                f"Active learning early stopping at epoch {epoch}: "
                f"no improvement for {patience} epochs "
                f"(best={self._best_valid_speedup:.4f})"
            )
            self._should_stop_active = True

        self._window_size += 1
        self._maybe_decay_exploration_ratio()
        self.logger.info(
            f"AL state: epoch={epoch}, quality={epoch_quality:.4f}, "
            f"best={self._best_valid_speedup:.4f}, reward={self._reward:.4f}, "
            f"patience={self._epochs_since_improvement}/{patience}, "
            f"window={self._window_size}"
        )

    def _maybe_update_dynamic_topk(
        self, hit_rate: float, topk_floor: int
    ) -> None:
        """Grow or shrink _effective_topk based on cache hit rate."""
        if not self.config.active_dynamic_topk:
            return

        if (1.0 - hit_rate) * self._effective_topk <= 1:
            self._effective_topk += self._topk_increase_speed
            if self.config.active_topk_max > 0:
                self._effective_topk = min(
                    self._effective_topk, self.config.active_topk_max
                )
            self._topk_increase_speed *= 2
        else:
            self._topk_increase_speed = 1
            self._effective_topk = max(topk_floor, self._effective_topk - 1)

        self.logger.info(
            f"Dynamic topk: hit_rate={hit_rate:.3f} → "
            f"effective_topk={self._effective_topk}, "
            f"increase_speed={self._topk_increase_speed}"
        )

    def _maybe_decay_exploration_ratio(self) -> None:
        """Per epoch: effective_random = max(min_random, floor(effective_random * (1 - decay_rate)))."""
        if not getattr(self.config, 'active_exploration_decay', False):
            return
        initial_random = getattr(self.config, 'active_exploration_random', 0)
        if initial_random <= 0:
            return
        rate      = getattr(self.config, 'active_exploration_decay_rate', 0.1)
        min_rand  = getattr(self.config, 'active_exploration_min_random', 0)
        decayed   = max(min_rand, int(self._effective_exploration_random * (1.0 - rate)))
        if decayed != self._effective_exploration_random:
            self.logger.info(
                f"Exploration decay: random {self._effective_exploration_random} → {decayed} "
                f"(rate={rate:.2f}, min={min_rand})"
            )
            self._effective_exploration_random = decayed

    def _compute_min_epoch(self, current_epoch: int) -> Tuple[Optional[int], bool]:
        """Session DB window's min_epoch: None at size 0 (all data), 0 at -1 (growing), current_epoch-N+1 at N > 0."""
        wsz = self.config.active_window_size
        if wsz == 0:
            return None, True
        if wsz == -1:
            return 0, False
        return current_epoch - wsz + 1, False

    def _load_existing_executions(
        self,
        system_name: str,
        program_name: str,
        train_input_names: List[str],
        val_input_names: List[str],
        session_db_path: str,
        fast_threshold_ms: float = 1000.0,
    ) -> SessionDatabase:
        """Fill the label cache and failure list from the global DB; returns the session DB, pre-filled at window 0."""
        db = get_global_db()
        all_input_names = set(train_input_names) | set(val_input_names)
        if self._resume is not None:
            return self._restore_executions(db, system_name, program_name, sorted(all_input_names),
                                            session_db_path)

        marks = db.high_water()
        cached = db.cached_runtimes(system_name, program_name, sorted(all_input_names), max_id=marks['results'])
        self._existing_runtime.update(cached)
        failed = db.failed_pairs(system_name, program_name, sorted(train_input_names))
        self._failed_schedules.update(failed)
        self.logger.info(f"Execution DB: {len(cached)} cached measurements and "
                         f"{len(self._failed_schedules)} known failures served for this context")
        if getattr(self, '_clean_start', None) is not None:
            clean_start.check_served(len(cached), len(failed), db.db_path)
        if self.config.training_type == 'activelearn':
            ctx = db.context
            rs.write_init(self.model_save_dir, {
                'schema': rs.SCHEMA, 'run_id': self.run_id, 'marks': marks, 'inputs': sorted(all_input_names),
                'cached_n': len(cached), 'cached_digest': rs.cache_digest(cached), 'failed': sorted(failed),
                'context': ctx.as_dict() if ctx is not None else None})

        session_db = SessionDatabase(session_db_path)

        wsz = self.config.active_window_size
        if wsz == 0:
            own = db.cached_runtimes(system_name, program_name, sorted(all_input_names),
                                     max_id=marks['results'], own_rows=True)
            train_set, val_set = set(train_input_names), set(val_input_names)
            train_samples = [(n, sched, ms) for (n, sched), ms in sorted(own.items())
                             if n in train_set and ms < fast_threshold_ms]
            val_samples = [(n, sched, ms) for (n, sched), ms in sorted(own.items())
                           if n in val_set and ms < fast_threshold_ms]
            inserted = session_db.bulk_add_train_samples(train_samples, epoch=None)
            session_db.bulk_add_val_samples(val_samples, epoch=None)
            self.logger.info(
                f"Session DB: pre-populated {inserted} train + {len(val_samples)} val samples "
                f"from main DB ({len(train_samples)} train candidates; {len(cached) - len(own)} rows of "
                f"names sharing a pattern served as cache hits only)"
            )
        else:
            self.logger.info(
                f"Session DB: skipping pre-population (active_window_size={wsz}, session-only mode); "
                f"{sum(1 for (n, _s) in cached if n in set(train_input_names))} "
                f"main DB records available as cache hits only"
            )

        return session_db

    def _restore_executions(self, db, system_name: str, program_name: str, names: List[str],
                            session_db_path: str) -> SessionDatabase:
        """A resumed session's caches: the checked start-up view, what the run added, and the outcomes to serve once."""
        init, st = self._resume_init, self._resume_state
        ctx = db.context.as_dict() if db.context is not None else {}
        want = st.get('context') or {}
        diff = [k for k in ('host', 'platform', 'build_id', 'protocol', 'numcore') if want.get(k) != ctx.get(k)]
        if diff:
            raise rs.ResumeRefused("the measurement context differs from the run's in "
                                   + ", ".join(f"{k} ({want.get(k)} -> {ctx.get(k)})" for k in diff))
        if names != list(init['inputs']):
            raise rs.ResumeRefused(f"the training and validation inputs differ from the run's "
                                   f"({len(names)} now, {len(init['inputs'])} then)")
        cached = db.cached_runtimes(system_name, program_name, names, max_id=init['marks']['results'])
        if len(cached) != init['cached_n'] or rs.cache_digest(cached) != init['cached_digest']:
            raise rs.ResumeRefused(f"the DB's rows up to the run's start-up mark changed ({len(cached)} served now, "
                                   f"{init['cached_n']} then): this is not the DB the run started on")
        self._existing_runtime.update(cached)
        self._runtime_added = dict(st['runtime_added'])
        self._existing_runtime.update(self._runtime_added)
        self._failed_added = set(st['failed_added'])
        self._failed_schedules = set(map(tuple, init['failed'])) | self._failed_added
        rnd = self._resume.round + 1
        found = db.run_outcomes_after(system_name, program_name, names, self.run_id, st['marks'])
        self._inherited = {k: o for k, o in found.items() if o.get('al_round') == rnd}
        if len(self._inherited) != len(found):
            self.logger.warning(f"Resume: {len(found) - len(self._inherited)} row(s) of this run after the "
                                f"checkpoint name another round than {rnd}; not served")
        rs.restore_session_db(self._resume.round_dir, session_db_path)
        rs.restore_best(self._resume.round_dir, os.path.join(self.model_save_dir, rs.BEST))
        self.logger.info(f"Execution DB: {len(cached)} cached measurements at start-up, {len(self._runtime_added)} "
                         f"added by the run, {len(self._failed_schedules)} known failures, "
                         f"{len(self._inherited)} outcome(s) of the interrupted session")
        return SessionDatabase(session_db_path)

    def _sample_random_schedules(self, n: int, exclude: Set[str] = None) -> List[str]:
        """n unique schedule strings sampled from get_schedule_space(), none of them in exclude."""
        ss = self.get_schedule_space()
        schedule_strings: List[str] = []
        seen: Set[str] = set(exclude) if exclude else set()
        attempts = 0
        max_attempts = n * 10
        while len(schedule_strings) < n and attempts < max_attempts:
            attempts += 1
            try:
                batch = ss.sample(min(32, n - len(schedule_strings)))
            except Exception as e:
                self.logger.warning(f"Schedule sampling failed: {e}")
                break
            for sched in batch:
                if not ss.is_valid(sched):
                    continue
                s = ss.encode_line(sched.assignment)
                if s not in seen:
                    seen.add(s)
                    schedule_strings.append(s)
        return schedule_strings

    def _select_execution_sticky_kept(
        self,
        n_keep: int,
        filter_set: Set[str],
    ) -> List[str]:
        """The n_keep best of filter_set by mean speedup, filled from _sticky_pool; records both counts per epoch."""
        import random as _random

        sched_speedup_sum: Dict[str, float] = {}
        sched_speedup_cnt: Dict[str, int]   = {}
        for (inp, sched), rt in self._existing_runtime.items():
            if sched not in filter_set:
                continue
            ref = (
                self._existing_baseline.get((inp, sched))
                or self._matrix_baseline.get(inp)
            )
            if ref is None or rt <= 0:
                continue
            speedup = ref / rt
            sched_speedup_sum[sched] = sched_speedup_sum.get(sched, 0.0) + speedup
            sched_speedup_cnt[sched] = sched_speedup_cnt.get(sched, 0) + 1

        n_from_exec = 0
        n_from_fallback = 0

        if sched_speedup_sum:
            avg_speedup = {
                s: sched_speedup_sum[s] / sched_speedup_cnt[s]
                for s in sched_speedup_sum
            }
            sorted_scheds = sorted(avg_speedup, key=lambda s: avg_speedup[s], reverse=True)
            exec_kept   = sorted_scheds[:n_keep]
            n_from_exec = len(exec_kept)
            if n_from_exec < n_keep:
                exec_kept_set  = set(exec_kept)
                pool_remaining = [s for s in self._sticky_pool if s not in exec_kept_set]
                n_pad = n_keep - n_from_exec
                pad   = _random.sample(pool_remaining, min(n_pad, len(pool_remaining)))
                n_from_fallback = len(pad)
                kept = exec_kept + pad
            else:
                kept = exec_kept
        else:
            # No measurements yet: fully pool-sticky.
            kept = _random.sample(self._sticky_pool, min(n_keep, len(self._sticky_pool)))
            n_from_fallback = len(kept)

        self._epoch_exec_sticky_stats.append((n_from_exec, n_from_fallback))
        self.logger.info(
            f"Execution-guided sticky: {n_from_exec} from avg-speedup data, "
            f"{n_from_fallback} from pool fallback "
            f"({len(sched_speedup_sum)} schedules have measurement data)"
        )
        return kept

    def _load_predefined_cache(self, predefined_file: str) -> bool:
        """Load predefined file into memory on first call. Returns True if cache is populated."""
        if self._predefined_pool_cache:
            return True
        if not predefined_file or not os.path.exists(predefined_file):
            raise FileNotFoundError(
                f"active_search_space_mode is 'predefined' but active_search_space_file "
                f"is missing or not set: '{predefined_file}'"
            )
        with open(predefined_file, 'r') as f:
            self._predefined_pool_cache = [ln.strip() for ln in f if ln.strip()]
        if not self._predefined_pool_cache:
            raise ValueError(f"active_search_space_file is empty: '{predefined_file}'")
        self._predefined_pool_cache_set = set(self._predefined_pool_cache)
        self.logger.info(
            f"Predefined pool: loaded {len(self._predefined_pool_cache)} schedules "
            f"from {predefined_file}"
        )
        return True

    def _build_candidate_pool(
        self,
        pool_size: int,
        mode: str = 'random',
        predefined_file: str = '',
    ) -> List[str]:
        """The round's pool of schedule strings: from the predefined file, else drawn by _sample_random_schedules."""
        import random as _random

        if pool_size <= 0:
            return []

        pool_mode    = getattr(self.config, 'active_pool_mode', 'resample')
        sticky_type  = getattr(self.config, 'active_pool_sticky_type', 'execution')
        refresh_rate = getattr(self.config, 'active_pool_refresh_rate', 1.0)
        accumulate   = getattr(self.config, 'active_pool_accumulate', False)
        subsample    = getattr(self.config, 'active_pool_accumulate_subsample', True)

        if mode == 'predefined':
            if self._load_predefined_cache(predefined_file):
                def _draw_from_file(n: int, exclude: Set[str] = None) -> List[str]:
                    excl  = exclude or set()
                    avail = [s for s in self._predefined_pool_cache if s not in excl]
                    return _random.sample(avail, min(n, len(avail)))

                if pool_mode == 'fixed':
                    if not self._predefined_fixed_pool:
                        self._predefined_fixed_pool = _draw_from_file(pool_size)
                        self.logger.info(
                            f"Candidate pool (predefined/fixed): "
                            f"{len(self._predefined_fixed_pool)} schedules (locked)"
                        )
                    return self._predefined_fixed_pool

                if accumulate:
                    new = _draw_from_file(pool_size, exclude=self._accumulated_pool)
                    self._accumulated_pool.update(new)
                    pool = list(self._accumulated_pool)
                    if subsample and len(pool) > pool_size:
                        if sticky_type == 'execution':
                            pool = self._select_execution_sticky_kept(
                                pool_size, self._accumulated_pool
                            )
                        else:
                            prev_set = set(self._sticky_pool)
                            kept = [s for s in pool if s in prev_set]
                            rest = [s for s in pool if s not in prev_set]
                            n_fill = pool_size - len(kept)
                            if n_fill > 0:
                                kept += _random.sample(rest, min(n_fill, len(rest)))
                            pool = kept[:pool_size]
                    self._sticky_pool = pool
                    self.logger.info(
                        f"Candidate pool (predefined/resample+accumulate"
                        f"/subsample={subsample},sticky={sticky_type if subsample else 'n/a'}): "
                        f"{len(pool)} schedules (total accumulated={len(self._accumulated_pool)})"
                    )
                    return pool

                # Resample, full refresh.
                if refresh_rate >= 1.0 or not self._sticky_pool:
                    pool = _draw_from_file(pool_size)
                    self._sticky_pool = pool
                    self.logger.info(
                        f"Candidate pool (predefined/resample): {len(pool)} schedules"
                    )
                    return pool

                # Resample, sticky.
                n_keep = int(pool_size * (1.0 - refresh_rate))
                n_new  = pool_size - n_keep
                if sticky_type == 'execution':
                    kept = self._select_execution_sticky_kept(
                        n_keep, self._predefined_pool_cache_set
                    )
                else:
                    kept = _random.sample(self._sticky_pool, min(n_keep, len(self._sticky_pool)))
                new  = _draw_from_file(n_new, exclude=set(kept))
                pool = (kept + new)[:pool_size]
                self._sticky_pool = pool
                self.logger.info(
                    f"Candidate pool (predefined/resample/{sticky_type}-sticky): "
                    f"{len(pool)} schedules "
                    f"({len(kept)} kept, {len(new)} new, refresh_rate={refresh_rate})"
                )
                return pool

        if pool_mode == 'fixed':
            if not self._random_fixed_pool:
                self._random_fixed_pool = self._sample_random_schedules(pool_size)
                self.logger.info(
                    f"Candidate pool (random/fixed): "
                    f"{len(self._random_fixed_pool)} schedules (locked)"
                )
            return self._random_fixed_pool

        if accumulate:
            new_samples = self._sample_random_schedules(pool_size, exclude=self._accumulated_pool)
            self._accumulated_pool.update(new_samples)
            pool = list(self._accumulated_pool)
            if subsample and len(pool) > pool_size:
                if sticky_type == 'execution':
                    pool = self._select_execution_sticky_kept(
                        pool_size, self._accumulated_pool
                    )
                else:
                    prev_set = set(self._sticky_pool)
                    kept = [s for s in pool if s in prev_set]
                    rest = [s for s in pool if s not in prev_set]
                    n_fill = pool_size - len(kept)
                    if n_fill > 0:
                        kept += _random.sample(rest, min(n_fill, len(rest)))
                    pool = kept[:pool_size]
            self._sticky_pool = pool
            self.logger.info(
                f"Candidate pool (random/resample+accumulate"
                f"/subsample={subsample},sticky={sticky_type if subsample else 'n/a'}): "
                f"{len(pool)} schedules (total accumulated={len(self._accumulated_pool)})"
            )
            return pool

        # Resample, full refresh.
        if refresh_rate >= 1.0 or not self._sticky_pool:
            pool = self._sample_random_schedules(pool_size)
            self._sticky_pool = pool
            self.logger.info(f"Candidate pool (random/resample): {len(pool)} schedules")
            return pool

        # Resample, sticky.
        n_keep = int(pool_size * (1.0 - refresh_rate))
        n_new  = pool_size - n_keep
        if sticky_type == 'execution':
            kept = self._select_execution_sticky_kept(n_keep, set(self._sticky_pool))
        else:
            kept = _random.sample(self._sticky_pool, min(n_keep, len(self._sticky_pool)))
        new     = self._sample_random_schedules(n_new)
        new_set = set(new)
        kept    = [s for s in kept if s not in new_set]
        pool    = (kept + new)[:pool_size]
        self._sticky_pool = pool
        self.logger.info(
            f"Candidate pool (random/resample/{sticky_type}-sticky): "
            f"{len(pool)} schedules "
            f"({len(kept)} kept, {len(new)} new, refresh_rate={refresh_rate})"
        )
        return pool

    def _load_pretrained_weights(self, path: str) -> None:
        """Load model weights from a pretrained checkpoint or bare state dict file."""
        checkpoint = load_own(path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        checker = getattr(self, 'check_checkpoint', None)
        if checker is not None:
            checker(state_dict, path)
        self.model.load_state_dict(state_dict)
        self.logger.info(f"Loaded pretrained weights from: {path}")

    def _get_schedule_space_for_index(self):
        """Return the schedule space for selector.build_index()."""
        return self.get_schedule_space()


def _summarise_prequential(scores: List[Dict[str, Any]], n_labels: int) -> Dict[str, Any]:
    """Mean tau and pairwise accuracy, geometric-mean peak@1, over inputs where each is defined."""
    def mean(key):
        vals = [s[key] for s in scores if s.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None
    peaks = [s['peak_at_1'] for s in scores if s.get('peak_at_1')]
    geo = round(math.exp(sum(math.log(p) for p in peaks) / len(peaks)), 4) if peaks else None
    return {'inputs': len(scores), 'labels': n_labels, 'kendall_tau': mean('kendall_tau'),
            'pairwise_acc': mean('pairwise_acc'), 'peak_at_1': geo}


CONVERGED = ('early_stop_speedup', 'early_stop_loss')
MATCHABLE = CONVERGED + ('max_epochs',)


def _match_epochs(config: TrainingConfig) -> Optional[Dict[str, Any]]:
    """Match another run's round count (its al_run_stats.json), early stops off; same seed, and no crashed source."""
    path = getattr(config, 'active_match_epochs_of', None)
    if not path:
        return None
    import hashlib
    import json
    with open(path, 'rb') as f:
        raw = f.read()
    src = json.loads(raw)
    epochs = src.get('epochs_completed')
    reason = src.get('completion_reason')
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError(f"active_match_epochs_of {path}: epochs_completed = {epochs!r}")
    if reason not in MATCHABLE:
        raise ValueError(f"active_match_epochs_of {path}: the run ended by {reason!r}; only a run "
                         f"that stopped by {', '.join(MATCHABLE)} has a round count to match")
    if 'seed' not in src or src['seed'] is None or src['seed'] != config.seed:
        raise ValueError(f"active_match_epochs_of {path}: its seed is {src.get('seed')!r} and this "
                         f"run's is {config.seed!r}; arms are paired by seed")
    config.num_epochs = epochs
    config.early_stopping_enabled = False
    config.active_use_speedup_stopping = False
    return {'source': os.path.abspath(path), 'sha256': hashlib.sha256(raw).hexdigest(),
            'epochs': epochs, 'completion_reason': reason, 'converged': reason in CONVERGED,
            'seed': src['seed']}
