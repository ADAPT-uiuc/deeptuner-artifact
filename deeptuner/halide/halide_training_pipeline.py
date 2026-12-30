from __future__ import annotations

import os
import math
import random
import struct
import subprocess
import tempfile
import logging
import time
import json
import shutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from dataclasses import dataclass, field, replace, asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from ..training.pipeline import TrainingPipeline, TrainingConfig
from ..utils.config import Config
from ..utils.execution_db import get_global_db
from ..evaluation.metrics import (constant_predictor_loss, pairwise_inversion_rate,
                       spearman, top1_regret)

from .halide_executor import HalideExecutor
from .benchmark_workers import load_benchmark_workers
from .dev_benchmark import DevBenchmark
from .program_space import HalideProgramSpace
from .schedule_space import HalideScheduleSpace
from .spaces import Sample, sample_file, short
from .halide_cost_model import *
from .halide_dataset import HalideTrainingDataset, PipelineBatch, HalideSampleParser
from . import step_timing
from .scoring import REGRET_DEPTHS, score_dataset
from concurrent.futures import ThreadPoolExecutor, as_completed
from .sample_info import SampleInfo
from .measurement import start_measurement

BASE_DIR = Path(__file__).resolve().parent
HALIDE_SETTINGS_YAML = BASE_DIR / ".." / ".." / "configs" / "halide_config.yaml"

def training_config_kwargs_from_yaml(cfg: dict[str, any], system: str, training_type: str = 'offline'):
    return cfg['halide']['training']

def al_config_kwargs_from_yaml(cfg: dict[str, any], system: str):
    return cfg['halide']['active_learning']

def _selector_kwargs(block: dict[str, any]) -> dict[str, any]:
    """A selector's config block without the `selector` key; the rest are fields of its SampleInfo subclass."""
    return {k: v for k, v in block.items() if k != 'selector'}


def create_halide_training_config(cfg: dict[str, any], training_type: str = 'offline') -> TrainingConfig:
    training_cfg = cfg.get('halide', {}).get('training',{})
    learning_rate = training_cfg.get('learning_rate', 1e-4)
    lr_decay_percent = training_cfg.get('lr_decay_percent', 0.0)
    lr_schedule = training_cfg.get('lr_schedule')
    batch_size = training_cfg.get('batch_size', 32)
    num_epochs = training_cfg.get('num_epochs', 10)
    training_type = training_cfg.get('training_type', "activelearn")
    device = training_cfg.get('device', 'auto')

    log_interval = training_cfg.get('logging', {}).get('log_every', 1)
    log_level = training_cfg.get('logging', {}).get('log_level', "INFO")
    log_dir = training_cfg.get('logging', {}).get('log_dir', "./logs")
    model_save_dir = training_cfg.get('model_save_dir', './trained_cost_models')

    return TrainingConfig(
        learning_rate=learning_rate,
        lr_decay_percent=lr_decay_percent,
        lr_schedule=lr_schedule,
        batch_size=batch_size,
        num_epochs=num_epochs,
        log_interval=log_interval,
        level=log_level,
        log_dir=log_dir,
        training_type=training_type,
        model_save_dir=model_save_dir,
        device=device
    )


class HalideTrainingPipeline(TrainingPipeline):

    logging_force = True

    def __init__(self, config: TrainingConfig, training_data_path: str, val_data_path: str, cfg: dict[str, any],
                 config_path: str | None = None):
        self.cfg = cfg
        self._config_path = config_path
        self._system_name  = 'halide'
        self._program_name = None
        self.system_config = cfg.get('halide', {})

        if config.device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        start_measurement(cfg, self.timestamp)

        self.run_dir = os.path.join(config.log_dir, f"run_{self.timestamp}")
        self._snapshot_dir = os.path.join(self.run_dir, 'model_snapshots')
        self._manifest_path = os.path.join(self.run_dir, 'model_snapshots.json')
        os.makedirs(self._snapshot_dir, exist_ok=True)
        config.log_file = os.path.join(self.run_dir, 'trainlog.txt')
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(config.log_file),
                logging.StreamHandler(),
            ],
            force=True,
        )

        self._snapshot_config(config)

        self._snapshots: list[dict[str, any]] = []
        self._init_seed: int | None = None
        self._prebuilt_model = None

        self._resume_checkpoint, self._resume_run_dir = self._resolve_resume()
        self._resume_optimizer_state = None
        self._resume_lr_scheduler_state = None
        self._pending_collected: list[tuple[list[Sample], str, int]] = []
        self._collected_samples: dict[str, dict[tuple[str, str], Sample]] = {}
        self._pipeline_first_epoch: dict[str, int] = {}
        self._reuse_val_data = self.system_config.get('training', {}).get(
            'reuse_val_data', False
        )
        training_cfg = self.system_config.get('training', {})
        self._reset_optimizer_each_round = bool(
            training_cfg.get('reset_optimizer_each_round', False))
        self._train_on_accumulated = bool(
            training_cfg.get('train_on_accumulated', True))
        self._min_schedules_per_pipeline = int(
            training_cfg.get('min_schedules_per_pipeline', 1))
        self._holdout_hash_mod = int(training_cfg.get('holdout_hash_mod', 0))
        self._round_base = 0
        self._pause_between_rounds = bool(
            training_cfg.get('pause_between_rounds', False))
        if self._holdout_hash_mod < 0:
            raise ValueError(
                f"halide.training.holdout_hash_mod must be >= 0, got "
                f"{self._holdout_hash_mod}")
        if self._holdout_hash_mod and 'val' in training_cfg.get('sampling', {}):
            raise ValueError(
                "halide.training.holdout_hash_mod is set and sampling.val is "
                "also configured. The holdout *is* the validation set; with "
                "both, one of them would silently replace the other's loader. "
                "Drop the sampling.val block, or set holdout_hash_mod: 0."
            )
        if self._resume_checkpoint is not None and not self.system_config.get(
                'training', {}).get('reuse_old_data', True):
            raise ValueError(
                "halide.training.resume_from is set but reuse_old_data is "
                "false. Resuming means continuing on the corpora and "
                "execution-DB rows the previous run built; reuse_old_data "
                "false is the instruction to delete exactly those. Set "
                "reuse_old_data: true to resume, or drop resume_from to start "
                "a fresh run."
            )

        if self._reuse_val_data:
            val_root = self._corpus_root("val")
            has_corpus = (bool(val_root)
                          and os.path.isdir(val_root)
                          and any(Path(val_root).glob("batch_*")))
            if not has_corpus:
                raise ValueError(
                    f"halide.training.reuse_val_data is true but the "
                    f"validation corpus at {val_root!r} holds no batch_* "
                    f"directories. That setting means 'keep the val set this "
                    f"lineage already has'; with nothing there, the run would "
                    f"skip val collection and then validate against an empty "
                    f"loader. Point VAL_SAMPLES_SAVE_DIR at an existing val "
                    f"corpus, or set reuse_val_data: false to generate one."
                )

        self._replay_run_id = self.system_config.get('training', {}).get(
            'replay_run_id'
        )
        if self._replay_run_id is not None:
            self._validate_replay(config.num_epochs)

        self._executor      = HalideExecutor(cfg)

        self._benchmark_workers = load_benchmark_workers(cfg)
        self.dev_benchmark = DevBenchmark(
            training_cfg.get('dev_benchmark', {}), self.run_dir,
            self._benchmark_workers[0],
            ld_library_path=cfg.get('system', {}).get('env', {}).get(
                'GENERATOR_LD_LIBRARY_PATH', ''),
        )
        logging.info(
            "Benchmarking with %d worker(s): %s",
            len(self._benchmark_workers),
            "; ".join(w.describe() for w in self._benchmark_workers),
        )
        if len(self._benchmark_workers) > 1:
            logging.info(
                "Benchmarks run %d at a time, partitioned by pipeline so that "
                "a program's schedules are always measured on one worker. "
                "Runtimes from this run are therefore not directly comparable "
                "with a corpus collected under a single worker.",
                len(self._benchmark_workers),
            )
        self.program_space  = HalideProgramSpace(cfg)
        self.schedule_space = HalideScheduleSpace(cfg)

        self._training_data_path = training_data_path
        self._val_data_path      = val_data_path

        self._pruned_pipeline_ids: set[str] = set()
        self._load_pruned_pipelines()
        self._current_epoch: int = 0

        self._bench_cache_hits: dict[str, int] = {}
        self._bench_in_round_repeats: dict[str, int] = {}
        self._bench_cache_misses: dict[str, int] = {}
        self._bench_counter_history: list[dict[str, any]] = []
        self._last_val_metrics: dict[str, any] | None = None
        self._last_train_metrics: dict[str, any] | None = None

        if config.training_type == 'activelearn':
            self._initialize_active_learning()

        super().__init__(config, training_data_path, training_data_path)

        if self._resume_optimizer_state is not None:
            self.optimizer.load_state_dict(self._resume_optimizer_state)
            logging.info("Restored optimizer state from %s", self._resume_checkpoint)
            self._resume_optimizer_state = None

        if self._resume_checkpoint is not None:
            self._restore_lr_scheduler_state()

        for samples, corpus, data_epoch in self._pending_collected:
            self.load_training_data(samples, corpus, data_epoch)
        self._pending_collected.clear()

    def _validate_replay(self, num_epochs: int) -> None:
        """Raise before any collection or wipe if reuse_old_data is false or the ledger does not cover num_epochs."""
        if not self.system_config.get('training', {}).get('reuse_old_data', True):
            raise ValueError(
                f"halide.training.replay_run_id is set to {self._replay_run_id!r} "
                f"but reuse_old_data is false. A replay reads the corpora and "
                f"execution-DB rows the replayed run produced; reuse_old_data "
                f"false is the instruction to delete exactly those, and the "
                f"deletion cannot be undone. Set reuse_old_data: true to "
                f"replay, or drop replay_run_id to collect fresh data."
            )

        last_epoch = get_global_db().max_recorded_epoch(
            self._replay_run_id, self._system_name
        )
        if last_epoch is None:
            raise ValueError(
                f"halide.training.replay_run_id is set to {self._replay_run_id!r} "
                f"but the execution DB holds no epoch membership for that run "
                f"under system {self._system_name!r}. Either the id is wrong "
                f"(it is the run directory's timestamp, e.g. '20260731_101500') "
                f"or that run predates the epoch ledger, in which case there is "
                f"nothing recorded to replay."
            )

        if num_epochs > last_epoch + 1:
            raise ValueError(
                f"halide.training.num_epochs is {num_epochs}, but run "
                f"{self._replay_run_id!r} recorded data only through epoch "
                f"{last_epoch} (i.e. {last_epoch + 1} epochs' worth). Epochs "
                f"{last_epoch + 1}..{num_epochs - 1} would train on nothing. "
                f"Set num_epochs to at most {last_epoch + 1}."
            )

        logging.info(
            "Replaying run %s: epoch ledger covers epochs 0..%d, this run is "
            "configured for %d epoch(s)",
            self._replay_run_id, last_epoch, num_epochs,
        )

    def _initialize_active_learning(self) -> None:
        """Build and export W0 before any search, then collect the bootstrap rounds; a resumed run loads instead."""
        if self._resume_checkpoint is not None:
            self._resume_from_checkpoint()
            return

        self._init_seed = self._seed_rng()

        self.create_model()
        self.sync_cost_model_with_system()
        self.snapshot_state(entering_epoch=0, val_loss=None)

        self._run_bootstrap()

        # Recorded only now: true once bootstrap has run.
        self._snapshots[0]['generated_training_data_for_epoch'] = 0
        self._write_manifest()

    def _seed_rng(self) -> int:
        """Seed torch for W0 and, with `python_seed`, `random`; returns the seed. Search seeds follow thread order."""
        training_cfg = self.cfg.get('halide', {}).get('training', {})
        seed = training_cfg.get('seed')
        if seed is None:
            seed = int.from_bytes(os.urandom(4), 'little')
        seed = int(seed)
        torch.manual_seed(seed)
        logging.info("Cost-model initialization seed: %d", seed)

        python_seed = training_cfg.get('python_seed')
        if python_seed is not None:
            random.seed(int(python_seed))
            logging.info("Python random seed: %d", int(python_seed))
        else:
            logging.info("Python random seed: unset (drawn from OS entropy)")
        return seed

    def _resolve_resume(self) -> tuple[str | None, str | None]:
        """(checkpoint, run dir) for resume_from: a checkpoint, a snapshot dir or a run dir; (None, None) if unset."""
        resume_from = self.system_config.get('training', {}).get('resume_from')
        if not resume_from:
            return None, None

        path = Path(resume_from).expanduser()
        if not path.exists():
            raise FileNotFoundError(
                f"halide.training.resume_from is {path}, which does not exist"
            )

        if path.is_file():
            checkpoint = path
        elif (path / 'checkpoint.pt').is_file():
            checkpoint = path / 'checkpoint.pt'
        else:
            manifest_path = path / 'model_snapshots.json'
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"halide.training.resume_from is {path}, which is neither "
                    f"a checkpoint file, nor a snapshot directory holding "
                    f"checkpoint.pt, nor a run directory holding "
                    f"model_snapshots.json"
                )
            manifest = json.loads(manifest_path.read_text())
            snapshots = manifest.get('snapshots') or []
            if not snapshots:
                raise ValueError(
                    f"{manifest_path} records no snapshots, so there is "
                    f"nothing to resume from"
                )
            best = manifest.get('best')
            if best is not None:
                chosen = next(
                    (s for s in snapshots
                     if s['entering_epoch'] == best['entering_epoch']),
                    snapshots[-1],
                )
            else:
                chosen = snapshots[-1]
            checkpoint = Path(chosen['checkpoint'])
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"{manifest_path} names {checkpoint}, which is missing"
                )

        snap_dir = checkpoint.parent
        prev_run_dir = (str(snap_dir.parent.parent)
                        if snap_dir.parent.name == 'model_snapshots' else None)
        return str(checkpoint), prev_run_dir

    def _load_pruned_pipelines(self) -> None:
        """Carry the resumed run's pruned pipelines forward from pruned_pipelines.jsonl; bad lines are skipped."""
        if self._resume_run_dir is None:
            if self._resume_checkpoint is not None:
                logging.warning(
                    "Resuming from %s, which is not inside a run directory's "
                    "model_snapshots/, so no pruning log could be found. Any "
                    "pipeline the previous run pruned will be selected again.",
                    self._resume_checkpoint,
                )
            return

        log_path = Path(self._resume_run_dir) / 'pruned_pipelines.jsonl'
        if not log_path.is_file():
            logging.info("No pruning log at %s; nothing to carry forward",
                         log_path)
            return

        malformed = 0
        for line in log_path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                self._pruned_pipeline_ids.add(json.loads(line)['pipeline_id'])
            except (json.JSONDecodeError, KeyError, TypeError):
                malformed += 1
        if malformed:
            logging.warning("Skipped %d unparseable line(s) in %s",
                            malformed, log_path)
        logging.info("Carried forward %d pruned pipeline(s) from %s",
                     len(self._pruned_pipeline_ids), log_path)

    def _resume_from_checkpoint(self) -> None:
        """Load the checkpoint, export its weights, collect epoch 0's round under the "train" policy; no bootstrap."""
        checkpoint = torch.load(self._resume_checkpoint, map_location=self.device)

        self.create_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self._resume_optimizer_state = checkpoint.get('optimizer_state_dict')
        self._resume_lr_scheduler_state = checkpoint.get('lr_scheduler_state_dict')
        self._init_seed = checkpoint.get('seed')

        entering = checkpoint.get('entering_epoch', checkpoint.get('epoch'))
        self._round_base = int(checkpoint.get('round_base', 0)) + int(entering or 0)
        logging.info("Resumed lineage continues at round %d", self._round_base)
        logging.info(
            "Resuming from %s: state entering epoch %s of the previous run, "
            "val_loss=%s. Skipping random initialization and bootstrap.",
            self._resume_checkpoint, entering, checkpoint.get('val_loss'),
        )
        if self._resume_optimizer_state is None:
            logging.warning(
                "%s holds no optimizer state; Adam will start from scratch",
                self._resume_checkpoint,
            )

        self.sync_cost_model_with_system()
        self.snapshot_state(entering_epoch=0, val_loss=None)

        corpus, collected = self._collect("train", data_epoch=0)

        if not collected:
            raise RuntimeError(
                f"Resuming from {self._resume_checkpoint} collected no "
                f"samples, so epoch 0 would train on nothing. The usual cause "
                f"is that the corpora and the execution DB do not match this "
                f"config: check that SAMPLES_SAVE_DIR ({self._corpus_root('train')}) "
                f"is the tree the previous run filled, and that the execution "
                f"DB still holds its system='halide' rows — reuse_old_data: "
                f"false in an intervening run would have deleted both."
            )

        self._pending_collected.append((collected, corpus, 0))

        self._snapshots[-1]['generated_training_data_for_epoch'] = 0
        self._write_manifest()

        self.record_bench_counters(epoch=0, phase='resume')

    def _restore_lr_scheduler_state(self) -> None:
        """Restore the schedule's position: the loop restarts at epoch 0 on resume, so only last_epoch carries it."""
        state = self._resume_lr_scheduler_state
        self._resume_lr_scheduler_state = None

        configured = (self.config.lr_schedule
                      or (f"lr_decay_percent={self.config.lr_decay_percent}"
                          if self.config.lr_decay_percent else "a constant rate"))

        if state is None:
            if self.lr_scheduler is not None:
                logging.warning(
                    "%s holds no learning-rate schedule state (it predates the "
                    "schedule, or the run that wrote it used a constant rate), "
                    "but this run configures %s. The schedule starts over from "
                    "%g rather than continuing a curve.",
                    self._resume_checkpoint, configured, self.config.learning_rate,
                )
            return

        if self.lr_scheduler is None:
            logging.warning(
                "%s holds learning-rate schedule state (last_epoch=%s) but this "
                "run configures %s. The schedule stops here; training continues "
                "at the restored rate %g, held constant.",
                self._resume_checkpoint, state.get('last_epoch'), configured,
                self.current_lr(),
            )
            return

        self.lr_scheduler.load_state_dict(state)
        for group, lr in zip(self.optimizer.param_groups,
                             self.lr_scheduler.get_last_lr()):
            group['lr'] = lr
        base_lrs = getattr(self.lr_scheduler, 'base_lrs', None)
        if base_lrs and abs(base_lrs[0] - self.config.learning_rate) > 1e-12:
            logging.warning(
                "Restored schedule was built on learning_rate=%g, but this "
                "run's config says %g. The restored value wins — the decay "
                "curve is anchored to the rate the lineage started at. Drop "
                "resume_from to start a fresh lineage at %g.",
                base_lrs[0], self.config.learning_rate, self.config.learning_rate,
            )
        logging.info(
            "Restored learning-rate schedule from %s: %d epoch(s) of decay "
            "already applied, resuming at lr=%.6g",
            self._resume_checkpoint, self.lr_scheduler.last_epoch, self.current_lr(),
        )

    def _target_parallelism(self) -> int:
        """Cores the cost is evaluated at: the search's `autoscheduler.parallelism`, not system.num_cores."""
        return int(
            self.cfg.get('halide', {}).get('training', {}).get(
                'threads_per_generated_bench', 32
            )
        )

    def _corpus_root(self, corpus: str) -> str:
        env = self.cfg['system']['env']
        if corpus == "train":
            return env['SAMPLES_SAVE_DIR']
        if corpus == "val":
            return env['VAL_SAMPLES_SAVE_DIR']
        raise ValueError(f"unknown corpus {corpus!r}; expected 'train' or 'val'")

    def _sampling_block(self, policy: str) -> dict[str, any]:
        sampling = self.cfg['halide']['training']['sampling']
        try:
            return sampling[policy]
        except KeyError:
            raise ValueError(
                f"no sampling policy {policy!r} in halide.training.sampling; "
                f"known: {sorted(sampling)}"
            ) from None

    def _make_sample_infos(self, policy: str, data_epoch: int) -> tuple[SampleInfo, SampleInfo]:
        """The (program, schedule) SampleInfo pair for one round; the corpus is the block's `corpus` or the policy."""
        sampling = self._sampling_block(policy)
        corpus = sampling.get('corpus', policy)

        base = dict(
            system=self._system_name,
            policy=policy,
            corpus=corpus,
            corpus_root=self._corpus_root(corpus),
            epoch=self._current_epoch,
            data_epoch=data_epoch,
            round_index=self._round_base + data_epoch,
            replay_run_id=self._replay_run_id,
            model=getattr(self, 'model', None) or self._prebuilt_model,
            executor=self._executor,
            program_space = self.program_space,
            excluded=set(self._pruned_pipeline_ids),
        )

        program_selector = self.program_space.selector_for(policy)
        schedule_selector = self.schedule_space.selector_for(policy)
        program_info = program_selector.sample_info_cls(
            **base, **_selector_kwargs(sampling['program'])
        )
        schedule_info = schedule_selector.sample_info_cls(
            **base, **_selector_kwargs(sampling['schedule'])
        )
        return program_info, schedule_info

    def _collect(self, policy: str, data_epoch: int,
                 timeout_sec: int | None = None) -> tuple[str, list[Sample]]:
        """One round under `policy`, for the epoch `data_epoch` that trains on it; returns (corpus, collected)."""
        if timeout_sec is None:
            timeout_sec = int(self.system_config.get('training', {}).get(
                'bench_timeout_sec', 180))
        with step_timing.record("phase.data_collection"):
            program_info, schedule_info = self._make_sample_infos(policy, data_epoch)
            corpus = program_info.corpus

            programs = self.program_space.sample(program_info)
            if not programs:
                logging.warning(
                    "_collect(%r): the program selector returned nothing, so this "
                    "round collects no data", policy,
                )
                return corpus, []
            samples = self.schedule_space.sample(programs, schedule_info)
            collected = self._build_and_run_batch(samples, corpus, timeout_sec)
            self._record_epoch_membership(collected, corpus, data_epoch)
            return corpus, collected

    def _record_epoch_membership(self, collected: list[Sample], corpus: str,
                                 data_epoch: int) -> None:
        """Record the round's distinct (program, schedule) pairs from `collected`, cache hits included, for replay."""
        pairs = [(short(sample.program.hash), short(sample.schedule.hash))
                 for sample in collected]
        recorded = get_global_db().record_epoch_membership(
            run_id=self.timestamp,
            epoch=data_epoch,
            corpus=corpus,
            system=self._system_name,
            pairs=pairs,
        )
        logging.info(
            "Epoch ledger: run %s, epoch %d, corpus %r — %d distinct pair(s) "
            "recorded from %d collected sample(s)",
            self.timestamp, data_epoch, corpus, recorded, len(pairs),
        )

    def _already_benchmarked(self, sample, corpus: str) -> Path | None:
        """The .sample file of `sample` in `corpus` if it exists and the DB has a row for the pair, else None."""
        pipeline_id = short(sample.program.hash)
        schedule_id = short(sample.schedule.hash)
        path = sample_file(self._corpus_root(corpus), sample)
        if not path.is_file():
            return None
        if not get_global_db().record_exists(
            system=self._system_name,
            program=pipeline_id,
            input="",
            schedule=schedule_id,
        ):
            return None
        return path

    def _bench_counter_totals(self) -> dict[str, dict[str, int]]:
        """The three bench counters, cumulative, per corpus; a corpus appears once it has been benchmarked."""
        corpora = (set(self._bench_cache_hits)
                   | set(self._bench_in_round_repeats)
                   | set(self._bench_cache_misses))
        return {
            mode: {
                'cache_hits': self._bench_cache_hits.get(mode, 0),
                'in_round_repeats': self._bench_in_round_repeats.get(mode, 0),
                'cache_misses': self._bench_cache_misses.get(mode, 0),
            }
            for mode in sorted(corpora)
        }

    def record_bench_counters(self, epoch: int, phase: str = 'epoch') -> dict[str, any]:
        """Append and log a reading of the bench counters: cumulative values and the delta since the last one."""
        cumulative = self._bench_counter_totals()
        previous = (self._bench_counter_history[-1]['cumulative']
                    if self._bench_counter_history else {})
        delta = {
            mode: {
                key: value - previous.get(mode, {}).get(key, 0)
                for key, value in counts.items()
            }
            for mode, counts in cumulative.items()
        }
        entry = {
            'phase': phase,
            'epoch': epoch,
            'cumulative': cumulative,
            'delta': delta,
        }
        self._bench_counter_history.append(entry)

        label = 'bootstrap' if phase == 'bootstrap' else f"epoch {epoch}"
        if not cumulative:
            logging.info("Bench counters after %s: nothing benchmarked yet", label)
        else:
            for mode, counts in cumulative.items():
                d = delta[mode]
                logging.info(
                    "Bench counters after %s (%s): cache_hits=%d (+%d), "
                    "in_round_repeats=%d (+%d), cache_misses=%d (+%d)",
                    label, mode,
                    counts['cache_hits'], d['cache_hits'],
                    counts['in_round_repeats'], d['in_round_repeats'],
                    counts['cache_misses'], d['cache_misses'],
                )
        return entry

    def _build_and_run_batch(self, samples, mode: str, timeout_sec: int):
        """Compile and benchmark the samples not yet timed; returns every sample whose .sample file exists."""
        total = len(samples)
        collected: list[Sample] = []
        pending: list[Sample] = []
        aliases: dict[tuple[str, str], list[Sample]] = {}
        num_hits = 0
        for sample in samples:
            cached_path = self._already_benchmarked(sample, mode)
            if cached_path is not None:
                num_hits += 1
                collected.append(sample)
                logging.debug(
                    "Cache hit (%s): pipeline %s schedule %s already "
                    "benchmarked, reusing %s",
                    mode, short(sample.program.hash),
                    short(sample.schedule.hash), cached_path,
                )
                continue
            key = (short(sample.program.hash), short(sample.schedule.hash))
            if key in aliases:
                aliases[key].append(sample)
                logging.debug(
                    "In-round repeat (%s): pipeline %s schedule %s found "
                    "again by another search; it will be benchmarked once and "
                    "counted %d times", mode, key[0], key[1], len(aliases[key]),
                )
                continue
            aliases[key] = [sample]
            pending.append(sample)
        num_repeats = total - num_hits - len(pending)
        samples = pending

        self._bench_cache_hits[mode] = (
            self._bench_cache_hits.get(mode, 0) + num_hits
        )
        self._bench_in_round_repeats[mode] = (
            self._bench_in_round_repeats.get(mode, 0) + num_repeats
        )
        self._bench_cache_misses[mode] = (
            self._bench_cache_misses.get(mode, 0) + len(samples)
        )
        if num_hits or num_repeats:
            logging.info(
                "_build_and_run_batch(%s, epoch %d): of %d samples, %d served "
                "from cache and %d are in-round repeats; %d to build and "
                "benchmark (run totals for this corpus: %d hits, %d repeats, "
                "%d misses)",
                mode, self._current_epoch, total, num_hits, num_repeats,
                len(samples),
                self._bench_cache_hits[mode],
                self._bench_in_round_repeats[mode],
                self._bench_cache_misses[mode],
            )

        if not samples:
            return collected

        num_cores = self.cfg.get('system', {}).get('num_cores', os.cpu_count() or 1)
        threads_per_generator = self.cfg.get('halide', {}).get('training', {}).get(
            'threads_per_generator', 4
        )
        concurrent_generators = max(1, num_cores // threads_per_generator)

        max_workers = min(len(samples), concurrent_generators)

        built = [None] * len(samples)  # preserve sample order
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_idx = {
                pool.submit(self._executor.build, sample, mode): i
                for i, sample in enumerate(samples)
            }
            for fut in as_completed(future_to_idx):
                i = future_to_idx[fut]
                try:
                    built[i] = fut.result()
                except Exception as e:
                    logging.warning(
                        "Compile raised for pipeline %s schedule %s: %s",
                        samples[i].program.hash,
                        samples[i].schedule.hash,
                        e,
                    )
                    built[i] = None

        pending = [(i, sample, bench)
                   for i, (sample, bench) in enumerate(zip(samples, built))]

        def _benchmark_one(index: int, sample, bench, worker) -> tuple[int, list]:
            """Run one sample on `worker`; return its collected samples."""
            if bench is None:
                logging.warning(
                    "Compile failed for pipeline %s schedule %s, skipping",
                    sample.program.hash, sample.schedule.hash,
                )
                return index, []
            program_artifact = {
                "pipeline_hash": sample.program.hash,
                "schedule_hash": sample.schedule.hash,
                "binary": bench,
            }
            self._executor.run(program_artifact, "", timeout_sec, mode,
                               cpu_list=worker.cpus_spec,
                               mem_node=worker.mem_node)
            if sample_file(self._corpus_root(mode), sample).is_file():
                return index, list(aliases[(short(sample.program.hash),
                                            short(sample.schedule.hash))])
            logging.warning(
                "Benchmark left no .sample for pipeline %s schedule %s; "
                "it contributes nothing to corpus %r",
                short(sample.program.hash), short(sample.schedule.hash), mode,
            )
            return index, []

        workers = self._benchmark_workers
        if len(workers) == 1:
            results = [_benchmark_one(i, sample, bench, workers[0])
                       for i, sample, bench in pending]
        else:
            queues = self._partition_by_pipeline(pending, len(workers))
            for worker, queue in zip(workers, queues):
                logging.info(
                    "Benchmark %s takes %d samples across %d pipelines",
                    worker.describe(), len(queue),
                    len({s.program.hash for _, s, _ in queue}),
                )

            def _drain(worker, queue) -> tuple[list[tuple[int, list]], float]:
                t0 = time.perf_counter()
                found = [_benchmark_one(i, sample, bench, worker)
                         for i, sample, bench in queue]
                return found, time.perf_counter() - t0

            results = []
            loads = []
            with ThreadPoolExecutor(max_workers=len(workers)) as pool:
                futures = [pool.submit(_drain, worker, queue)
                           for worker, queue in zip(workers, queues)
                           if queue]
                for fut in futures:
                    found, busy_sec = fut.result()
                    results.extend(found)
                    loads.append(busy_sec)
            step_timing.record_worker_loads(loads)

        for _, found in sorted(results, key=lambda r: r[0]):
            collected.extend(found)

        return collected

    @staticmethod
    def _partition_by_pipeline(pending: list, num_workers: int) -> list[list]:
        """One queue per worker, by program hash: a pipeline lands on the same worker in every round and run."""
        queues: list[list] = [[] for _ in range(num_workers)]
        for item in pending:
            program_hash = item[1].program.hash
            queues[int(program_hash, 16) % num_workers].append(item)
        return queues


    def _wipe_old_data(self) -> None:
        """Remove the corpus trees and this system's DB rows together; reuse_val_data keeps the val tree and rows."""
        preserved_val_rows = (self._val_execution_rows()
                              if self._reuse_val_data else [])

        for corpus in ("train", "val"):
            if corpus == "val" and self._reuse_val_data:
                logging.info(
                    "reuse_val_data is true: keeping the val corpus tree at %s "
                    "and its %d execution-DB row(s) across the wipe",
                    self._corpus_root(corpus), len(preserved_val_rows),
                )
                continue
            root = self._corpus_root(corpus)
            if not root:
                logging.warning(
                    "reuse_old_data is false but the %s corpus root is unset; "
                    "nothing wiped for it", corpus,
                )
                continue
            if os.path.isdir(root):
                shutil.rmtree(root)
                logging.info("Wiped %s corpus tree at %s", corpus, root)

        db = get_global_db()
        deleted = db.delete_system_data(self._system_name)
        logging.info(
            "Wiped %d execution_results rows, %d failed_schedules rows and %d "
            "sample_epochs rows for system %r (other systems untouched)",
            deleted['execution_results'], deleted['failed_schedules'],
            deleted['sample_epochs'], self._system_name,
        )

        for row in preserved_val_rows:
            db.log_execution(
                system=self._system_name,
                program=row['program'],
                input=row['input'],
                schedule=row['schedule'],
                runtime_ms=row['runtime_ms'],
                success=row['success'],
                error=row['error'],
                config=row['config'],
                device=row['device'] or 'cpu',
            )
        if preserved_val_rows:
            logging.info(
                "Restored %d execution_results row(s) for the preserved val "
                "corpus", len(preserved_val_rows),
            )

    def _val_execution_rows(self) -> list[dict[str, any]]:
        """Execution-DB rows of the pairs in the val corpus tree, whose directory names are the short hashes."""
        root = self._corpus_root("val")
        if not root or not os.path.isdir(root):
            return []

        pairs = {
            (batch_dir.name.removeprefix("batch_"),
             sample_dir.name.removeprefix("sample_"))
            for batch_dir in Path(root).glob("batch_*") if batch_dir.is_dir()
            for sample_dir in batch_dir.glob("sample_*") if sample_dir.is_dir()
        }
        if not pairs:
            return []

        rows = [row for row in get_global_db().get_system_data(self._system_name)
                if (row['program'], row['schedule']) in pairs]
        if len(rows) < len(pairs):
            logging.warning(
                "Val corpus holds %d (program, schedule) pair(s) on disk but "
                "the execution DB knows only %d of them; the rest will look "
                "un-benchmarked to _already_benchmarked",
                len(pairs), len(rows),
            )
        return rows

    def _run_bootstrap(self):
        """Collect epoch 0's data: the validation set, then the training set under the `bootstrap` policy."""
        if not self.system_config.get('training', {}).get('reuse_old_data', True):
            self._wipe_old_data()

        os.makedirs(self._training_data_path, exist_ok=True)
        os.makedirs(self._val_data_path, exist_ok=True)

        if self._reuse_val_data:
            logging.info(
                "reuse_val_data is true: keeping the existing validation "
                "corpus at %s and skipping the 'val' sampling policy. The "
                "validation loader is built from that tree by the constructor's "
                "corpus walk.", self._corpus_root("val"),
            )
        elif 'val' not in self.system_config.get('training', {}).get('sampling', {}):
            logging.info(
                "No sampling.val policy: no validation corpus is collected%s.",
                " (validation is the hash holdout of each training round)"
                if self._holdout_hash_mod else "",
            )
        else:
            val_corpus, val_collected = self._collect("val", data_epoch=0)
            self._pending_collected.append((val_collected, val_corpus, 0))

        train_corpus, train_collected = self._collect("bootstrap", data_epoch=0)
        self._pending_collected.append((train_collected, train_corpus, 0))

        self.record_bench_counters(epoch=0, phase='bootstrap')
        step_timing.log_summary('bootstrap')


    def load_training_data(self, samples: list[Sample] | None = None,
                           corpus: str = "train",
                           data_epoch: int | None = None):
        """Rebuild both loaders from disk when `samples` is None; else add `samples` to `corpus` and reload it."""
        if samples is None:
            training_dataset = HalideTrainingDataset(self._training_data_path)
            validation_dataset = HalideTrainingDataset(self._val_data_path)
            self.train_loader = self._make_loader(training_dataset, prune=True)
            self.val_loader = self._make_loader(validation_dataset)
            return

        if corpus != "val" and not self._train_on_accumulated:
            self._collected_samples.pop(corpus, None)
        accumulated = self._accumulate(samples, corpus, data_epoch)
        if corpus != "val" and self._holdout_hash_mod:
            accumulated = self._split_holdout(accumulated, corpus)
        dataset = HalideTrainingDataset.from_samples(
            accumulated, self._corpus_root(corpus)
        )
        logging.info(
            "load_training_data(%s): %d new + %d earlier = %d samples -> "
            "%d pipeline batches", corpus, len(samples),
            len(self._collected_samples[corpus]) - len(samples),
            len(accumulated), len(dataset.batches),
        )
        if corpus == "val":
            self.val_loader = self._make_loader(dataset)
        else:
            self.train_loader = self._make_loader(dataset, prune=True)
        if not dataset.batches:
            logging.error(
                "load_training_data(%s): the new loader is empty, so this "
                "epoch has nothing to train on", corpus,
            )

    def _accumulate(self, samples: list[Sample], corpus: str,
                    data_epoch: int | None = None) -> list[Sample]:
        """Add `samples` to the run's store for `corpus`, one per (program, schedule); returns all, oldest first."""
        store = self._collected_samples.setdefault(corpus, {})
        for sample in samples:
            store[(short(sample.program.hash), short(sample.schedule.hash))] = sample
            if corpus != "val":
                self._pipeline_first_epoch.setdefault(
                    short(sample.program.hash), data_epoch or 0
                )
        return list(store.values())

    def _split_holdout(self, accumulated: list[Sample], corpus: str) -> list[Sample]:
        """Move pipelines with hash % holdout_hash_mod == 0 into the val loader once over 16 exist; returns the rest."""
        mod = self._holdout_hash_mod
        pipelines = {short(s.program.hash) for s in accumulated}
        if len(pipelines) <= 16:
            logging.info("Holdout skipped: only %d training pipelines",
                         len(pipelines))
            return accumulated
        held = [s for s in accumulated if int(short(s.program.hash), 16) % mod == 0]
        kept = [s for s in accumulated if int(short(s.program.hash), 16) % mod != 0]
        val_dataset = HalideTrainingDataset.from_samples(
            held, self._corpus_root(corpus))
        self.val_loader = self._make_loader(val_dataset)
        logging.info(
            "Holdout (hash %% %d == 0): %d of %d pipelines -> validation "
            "(%d batches after filtering)",
            mod, len({short(s.program.hash) for s in held}), len(pipelines),
            len(val_dataset.batches),
        )
        return kept

    def _make_loader(self, dataset: HalideTrainingDataset, prune: bool = False) -> DataLoader:
        """batch_size=1 loader: an item is one pipeline with all its schedules; `prune` drops pruned pipelines."""
        if prune and self._pruned_pipeline_ids:
            before = len(dataset.batches)
            dataset.batches = [
                b for b in dataset.batches
                if b.pipeline_id not in self._pruned_pipeline_ids
            ]
            logging.info("Filtered %d permanently pruned pipelines (%d -> %d)",
                         before - len(dataset.batches), before, len(dataset.batches))
        if self._min_schedules_per_pipeline > 1:
            before = len(dataset.batches)
            dataset.batches = [
                b for b in dataset.batches
                if len(b.runtimes) >= self._min_schedules_per_pipeline
            ]
            if before != len(dataset.batches):
                logging.info(
                    "Skipped %d pipelines with fewer than %d schedules (%d -> %d)",
                    before - len(dataset.batches),
                    self._min_schedules_per_pipeline, before, len(dataset.batches))
        return DataLoader(dataset, batch_size=1, shuffle=len(dataset) > 0,
                          collate_fn=lambda x: x[0])

    def create_model(self) -> HalideCostModel:
        """Build the cost model once; the second call, from the parent constructor, returns the same object."""
        if self._prebuilt_model is not None:
            self.model = self._prebuilt_model
            self.model.to(self.device)
            return self.model

        model_cfg = HalideModelConfig()
        self.model = create_halide_cost_model({}, use_random_weights=True)
        self.model.to(self.device)
        self._prebuilt_model = self.model
        return self.model

    SELECTION_METRICS = {
        'top1_regret': 1.0,             # multiple of the true best; lower better
        'pairwise_inversion_rate': 1.0,  # 0 perfect, 0.5 chance; lower better
        'val_loss': 1.0,                 # lower better
        'spearman': -1.0,                # +1 perfect; negated so lower is better
        **{f'regret_at_{k}': 1.0 for k in REGRET_DEPTHS},
    }
    DEFAULT_SELECTION_METRIC = 'top1_regret'

    def _selection_metric(self) -> str:
        """`halide.training.model_selection_metric`; an unknown name raises."""
        name = self.system_config.get('training', {}).get(
            'model_selection_metric', self.DEFAULT_SELECTION_METRIC
        )
        if name not in self.SELECTION_METRICS:
            raise ValueError(
                f"halide.training.model_selection_metric is {name!r}; expected "
                f"one of {sorted(self.SELECTION_METRICS)}"
            )
        return name

    def _snapshot_score(self, snapshot: dict, metric: str) -> float | None:
        """`snapshot`'s value for `metric`, signed so lower is better; None when it was not scored on it."""
        metrics = snapshot.get('val_metrics') or {}
        value = metrics.get(metric)
        if value is None and metric == 'val_loss':
            value = snapshot.get('val_loss')
        if value is None:
            return None
        return self.SELECTION_METRICS[metric] * float(value)

    def _best_snapshot(self) -> tuple[dict | None, str]:
        """The best snapshot so far and the metric that chose it: val_loss when the configured one scored none."""
        metric = self._selection_metric()
        scored = [(self._snapshot_score(s, metric), s) for s in self._snapshots]
        scored = [(v, s) for v, s in scored if v is not None]
        if not scored and metric != 'val_loss':
            fallback = [(self._snapshot_score(s, 'val_loss'), s)
                        for s in self._snapshots]
            fallback = [(v, s) for v, s in fallback if v is not None]
            if fallback:
                logging.warning(
                    "No snapshot has a %s to be selected on; falling back to "
                    "val_loss", metric,
                )
                metric, scored = 'val_loss', fallback
        if not scored:
            return None, metric
        return min(scored, key=lambda pair: pair[0])[1], metric

    def snapshot_state(self, entering_epoch: int, val_loss: float | None,
                       train_losses: list[float] | None = None,
                       val_metrics: dict[str, any] | None = None) -> str:
        """Save the state entering `entering_epoch`: checkpoint.pt and Halide's weights_torchscript.pt."""
        snap_dir = os.path.join(self._snapshot_dir,
                                f"entering_epoch_{entering_epoch:03d}")
        os.makedirs(snap_dir, exist_ok=True)
        checkpoint_path = os.path.join(snap_dir, 'checkpoint.pt')
        weights_path = os.path.join(snap_dir, 'weights_torchscript.pt')

        optimizer = getattr(self, 'optimizer', None)
        lr_scheduler = getattr(self, 'lr_scheduler', None)
        torch.save({
            'entering_epoch': entering_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': (optimizer.state_dict()
                                     if optimizer is not None else None),
            'lr_scheduler_state_dict': (lr_scheduler.state_dict()
                                        if lr_scheduler is not None else None),
            'val_loss': val_loss,
            'val_metrics': val_metrics,
            'train_losses': train_losses,
            'seed': self._init_seed,
            'timestamp': self.timestamp,
            'round_base': self._round_base,
        }, checkpoint_path)
        self._export_schedule_encoder(weights_path)

        self._snapshots.append({
            'entering_epoch': entering_epoch,
            'val_loss': val_loss,
            'val_metrics': val_metrics,
            'train_losses': train_losses,
            'learning_rate': (optimizer.param_groups[0]['lr']
                              if optimizer is not None else None),
            'generated_training_data_for_epoch': None,
            'pruned_pipelines': len(self._pruned_pipeline_ids),
            'checkpoint': checkpoint_path,
            'weights_torchscript': weights_path,
        })
        self._write_manifest()
        logging.info("Snapshot: state entering epoch %d -> %s (val_loss=%s)",
                     entering_epoch, snap_dir,
                     "n/a" if val_loss is None else f"{val_loss:.6f}")
        return snap_dir

    def _snapshot_config(self, config: TrainingConfig) -> None:
        """Write config.yaml (effective), config_source.yaml (verbatim) and training_config.json; never fatal."""
        try:
            with open(os.path.join(self.run_dir, 'config.yaml'), 'w') as f:
                yaml.safe_dump(self.cfg, f, sort_keys=False,
                               default_flow_style=False)
        except Exception as e:
            logging.warning("Could not write config.yaml to %s: %s",
                            self.run_dir, e)
            try:
                with open(os.path.join(self.run_dir, 'config.json'), 'w') as f:
                    json.dump(self.cfg, f, indent=2, default=str)
            except Exception as e2:
                logging.warning("Could not write config.json either: %s", e2)

        if self._config_path:
            try:
                shutil.copyfile(
                    self._config_path,
                    os.path.join(self.run_dir, 'config_source.yaml'),
                )
            except OSError as e:
                logging.warning("Could not copy config source %s: %s",
                                self._config_path, e)

        try:
            payload = asdict(config) if is_dataclass(config) else vars(config)
            with open(os.path.join(self.run_dir, 'training_config.json'), 'w') as f:
                json.dump(payload, f, indent=2, default=str)
        except Exception as e:
            logging.warning("Could not write training_config.json: %s", e)

        logging.info("Config for this run copied to %s", self.run_dir)

    def _write_manifest(self) -> None:
        """Rewrite model_snapshots.json in full, since `best` is recomputed, and atomically."""
        best, metric = self._best_snapshot()
        payload = {
            'run_dir': self.run_dir,
            'seed': self._init_seed,
            'selection_metric': metric,
            'resumed_from': self._resume_checkpoint,
            'best': None if best is None else {
                'entering_epoch': best['entering_epoch'],
                'val_loss': best['val_loss'],
                'val_metrics': best.get('val_metrics'),
                'weights_torchscript': best['weights_torchscript'],
            },
            'snapshots': self._snapshots,
        }
        tmp_path = self._manifest_path + '.tmp'
        with open(tmp_path, 'w') as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, self._manifest_path)

    def restore_snapshot(self, entering_epoch: int | None = None) -> str:
        """Copy a snapshot's TorchScript weights over HL_WEIGHTS_DIR, the best by default; self.model is untouched."""
        if entering_epoch is None:
            snapshot, metric = self._best_snapshot()
            if snapshot is None:
                raise ValueError(
                    "no snapshot has been validated yet, so there is no best "
                    "one to restore; pass entering_epoch explicitly"
                )
        else:
            metric = self._selection_metric()
            matches = [s for s in self._snapshots
                       if s['entering_epoch'] == entering_epoch]
            if not matches:
                raise ValueError(
                    f"no snapshot for entering_epoch={entering_epoch}; have "
                    f"{[s['entering_epoch'] for s in self._snapshots]}"
                )
            snapshot = matches[0]

        weights_dir = self.cfg.get('system', {}).get('env', {}).get('HL_WEIGHTS_DIR', '')
        if not weights_dir:
            raise ValueError("HL_WEIGHTS_DIR not set in config; nowhere to restore to")
        shutil.copyfile(snapshot['weights_torchscript'], weights_dir)
        logging.info(
            "Restored snapshot entering epoch %d (%s=%s, val_loss=%s) to %s",
            snapshot['entering_epoch'], metric,
            (snapshot.get('val_metrics') or {}).get(metric, snapshot.get(metric)),
            snapshot['val_loss'], weights_dir,
        )
        return weights_dir

    def train_epoch(self, epoch: int) -> list[float]:
        self._current_epoch = epoch
        if self._reset_optimizer_each_round:
            self.reset_optimizer()
        logging.info("Epoch %d: lr=%.6g", epoch, self.current_lr())
        train_start = time.perf_counter()
        internal_epochs = self.system_config.get('training', {}).get('internal_epochs', 5)
        num_cores = self._target_parallelism()
        inversion_threshold = float(self.system_config.get('training', {}).get(
            'prune_inversion_threshold', 1.3
        ))
        losses = []

        worst_badness: dict[str, float] = {}
        dev_sec = 0.0

        for ie in range(internal_epochs):
            self.model.train()
            total_loss = 0.0
            num_batches = 0
            fresh_loss, fresh_batches = 0.0, 0
            earlier_loss, earlier_batches = 0.0, 0

            for pipeline_batch in self.train_loader:
                pf = pipeline_batch.pipeline_features.to(self.device)
                sf = pipeline_batch.schedule_features.to(self.device)
                true_runtimes = pipeline_batch.runtimes.to(self.device)
                num_stages = pipeline_batch.num_stages
                num_schedules = len(true_runtimes)

                pre_relu, coefficients = self.model.forward_with_preactivation(
                    pf, sf, num_stages, num_schedules
                )
                predictions = compute_cost_from_coefficients(
                    coefficients, sf, num_stages, num_schedules, num_cores
                )

                err = throughput_loss(
                    predictions, true_runtimes, pre_relu_coefficients=pre_relu,
                    reduction='none',
                )
                loss = err.sum()

                mean_err = err.mean().item()
                if mean_err > 2.0:
                    fastest_runtime = true_runtimes.min()
                    p_scaled = predictions / fastest_runtime
                    r_scaled = true_runtimes / fastest_runtime
                    logging.warning(
                        "High loss %.3f (mean %.3f over %d schedules) | "
                        "p_scaled min=%.4e max=%.4e | "
                        "r_scaled min=%.4f max=%.4f | "
                        "num_clamped=%d/%d | fastest_runtime=%.4e",
                        loss.item(), mean_err, num_schedules,
                        p_scaled.min().item(), p_scaled.max().item(),
                        r_scaled.min().item(), r_scaled.max().item(),
                        (p_scaled < 1e-2).sum().item(), p_scaled.numel(),
                        fastest_runtime.item(),
                    )

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += mean_err
                num_batches += 1

                if self._pipeline_first_epoch.get(pipeline_batch.pipeline_id,
                                                  0) >= epoch:
                    fresh_loss += mean_err
                    fresh_batches += 1
                else:
                    earlier_loss += mean_err
                    earlier_batches += 1

                with torch.no_grad():
                    badness = self._worst_inversion_badness(
                        predictions, true_runtimes, inversion_threshold
                    )
                pid = pipeline_batch.pipeline_id
                if badness > worst_badness.get(pid, 0.0):
                    worst_badness[pid] = badness

            avg_loss = total_loss / max(num_batches, 1)
            losses.append(avg_loss)
            logging.info(
                "Epoch %d, internal epoch %d/%d, train_loss: %.6f "
                "(new this round: %s over %d, earlier: %s over %d)",
                epoch, ie + 1, internal_epochs, avg_loss,
                f"{fresh_loss / fresh_batches:.6f}" if fresh_batches else "n/a",
                fresh_batches,
                f"{earlier_loss / earlier_batches:.6f}" if earlier_batches else "n/a",
                earlier_batches,
            )
            dev_sec += self.run_inner_dev_benchmark(epoch, ie + 1, internal_epochs)

        self._prune_round(epoch, worst_badness)

        step_timing.add("phase.training",
                        time.perf_counter() - train_start - dev_sec)
        return losses

    @staticmethod
    def _worst_inversion_badness(predictions: torch.Tensor,
                                 true_runtimes: torch.Tensor,
                                 threshold: float = 1.3) -> float:
        """How badly the model misranks the fastest schedule: the worst relative inversion beyond `threshold`, or 0."""
        fastest_idx = true_runtimes.argmin()
        fastest_pred = predictions[fastest_idx]
        fastest_rt = true_runtimes[fastest_idx]
        if fastest_pred <= 0 or fastest_rt <= 0:
            return 0.0

        worst = 0.0
        for i in range(len(true_runtimes)):
            if true_runtimes[i] <= threshold * fastest_rt:
                continue
            if predictions[i] < fastest_pred:
                badness = (
                    (true_runtimes[i] / fastest_rt - 1.0)
                    * ((fastest_pred - predictions[i]) / fastest_pred)
                ).item()
                worst = max(worst, badness)
        return worst

    def _prune_round(self, epoch: int, worst_badness: dict[str, float]) -> None:
        """Drop at most one pipeline for the round, under the prune_* config keys, and write inversions.jsonl."""
        cfg = self.system_config.get('training', {})
        enabled = cfg.get('prune_worst_inversion', True)
        min_badness = float(cfg.get('prune_min_badness', 0.0))
        grace_rounds = int(cfg.get('prune_grace_rounds', 0))
        max_fraction = float(cfg.get('prune_max_fraction', 1.0))
        min_pipelines = int(cfg.get('prune_min_pipelines', 10))

        dataset = self.train_loader.dataset
        remaining = len(dataset.batches)
        already_pruned = len(self._pruned_pipeline_ids)
        ever = remaining + already_pruned

        def eligible(pipeline_id: str) -> tuple[bool, str]:
            age = epoch - self._pipeline_first_epoch.get(pipeline_id, 0)
            if age < grace_rounds:
                return False, f"in grace ({age} of {grace_rounds} rounds)"
            if worst_badness[pipeline_id] <= min_badness:
                return False, f"badness <= prune_min_badness ({min_badness})"
            return True, ""

        ranked = sorted(worst_badness.items(), key=lambda kv: -kv[1])
        verdicts = {pid: eligible(pid) for pid, _ in ranked}
        candidate = next((pid for pid, _ in ranked if verdicts[pid][0]), None)

        blocked = None
        if not enabled:
            blocked = "prune_worst_inversion is false"
        elif candidate is None:
            blocked = "no pipeline is eligible"
        elif remaining < min_pipelines:
            blocked = (f"only {remaining} pipeline(s) left, floor is "
                       f"{min_pipelines}")
        elif ever and (already_pruned + 1) > max_fraction * ever:
            blocked = (f"would take {already_pruned + 1} of {ever} pipelines, "
                       f"over the prune_max_fraction cap of {max_fraction:.0%}")

        pruned_id = None
        if blocked is None:
            pruned_id = candidate
            dataset.batches = [b for b in dataset.batches
                               if b.pipeline_id != pruned_id]
            self._pruned_pipeline_ids.add(pruned_id)
            remaining = len(dataset.batches)
            logging.info(
                "Pruned pipeline %s permanently (badness %.4f, %d pipelines "
                "remain, %d total pruned)",
                pruned_id, worst_badness[pruned_id], remaining,
                len(self._pruned_pipeline_ids),
            )
            self._append_jsonl('pruned_pipelines.jsonl', {
                'epoch': epoch,
                'pipeline_id': pruned_id,
                'badness': worst_badness[pruned_id],
                'pipelines_remaining': remaining,
            })
        elif ranked:
            logging.info(
                "No pipeline pruned this round (%s). Worst inversion: %s "
                "(badness %.4f)", blocked, ranked[0][0], ranked[0][1],
            )

        for pid, badness in ranked:
            if badness <= 0.0:
                continue
            is_eligible, reason = verdicts[pid]
            self._append_jsonl('inversions.jsonl', {
                'epoch': epoch,
                'pipeline_id': pid,
                'badness': badness,
                'first_epoch': self._pipeline_first_epoch.get(pid),
                'eligible': is_eligible,
                'ineligible_because': reason or None,
                'pruned': pid == pruned_id,
                'blocked_because': blocked if pid == candidate else None,
                'pipelines_remaining': remaining,
            })

    def _append_jsonl(self, name: str, record: dict[str, any]) -> None:
        """Append one JSON object as one line to a file in the run dir; a killed run costs at most the last line."""
        with open(os.path.join(self.run_dir, name), 'a') as f:
            f.write(json.dumps(record) + '\n')

    def run_dev_benchmark(self, entering_epoch: int, final: bool = False) -> None:
        """Measure the snapshot entering `entering_epoch` on the app benchmarks when due; epochs span resumes."""
        if entering_epoch == 0 and self._resume_checkpoint is not None:
            return
        epochs_trained = self._round_base + entering_epoch
        if not self.dev_benchmark.due(epochs_trained, final):
            return
        snapshot = next((s for s in self._snapshots
                         if s['entering_epoch'] == entering_epoch), None)
        if snapshot is None:
            logging.warning("Dev benchmark: no snapshot entering epoch %d",
                            entering_epoch)
            return
        with step_timing.record("phase.dev_benchmark"):
            self.dev_benchmark.evaluate(epochs_trained,
                                        snapshot['weights_torchscript'])

    def run_inner_dev_benchmark(self, epoch: int, inner_epoch: int,
                                internal_epochs: int) -> float:
        """Measure the weights `inner_epoch` internal epochs into `epoch` when due; returns the seconds it took."""
        if not self.dev_benchmark.inner_due(inner_epoch, internal_epochs):
            return 0.0
        t0 = time.perf_counter()
        with step_timing.record("phase.dev_benchmark"):
            epochs_trained = self._round_base + epoch
            weights_dir = os.path.join(self.run_dir, 'dev_benchmark', 'weights')
            os.makedirs(weights_dir, exist_ok=True)
            weights_path = os.path.join(
                weights_dir, f"E{epochs_trained:03d}I{inner_epoch:02d}.pt")
            self._export_schedule_encoder(weights_path)
            self.dev_benchmark.evaluate(epochs_trained, weights_path,
                                        inner_epoch=inner_epoch,
                                        internal_epochs=internal_epochs)
        return time.perf_counter() - t0

    def wait_between_rounds(self, epoch: int, poll_sec: float = 30.0) -> bool:
        """With pause_between_rounds, wait for a CONTINUE or STOP file in the run dir; returns False for STOP."""
        if not self._pause_between_rounds:
            return True
        run_dir = Path(self.run_dir)
        go, stop, paused = run_dir / "CONTINUE", run_dir / "STOP", run_dir / "PAUSED"
        paused.write_text(f"paused after epoch {epoch}\n")
        step_timing.log_summary(f"epoch {epoch} (paused)")
        logging.info(
            "Paused after epoch %d. To collect the next round: touch %s. "
            "To end the run here: touch %s", epoch, go, stop,
        )
        with step_timing.record("phase.paused"):
            while True:
                if stop.exists():
                    logging.info("STOP found: ending the run after epoch %d", epoch)
                    paused.unlink(missing_ok=True)
                    return False
                if go.exists():
                    go.unlink(missing_ok=True)
                    paused.unlink(missing_ok=True)
                    logging.info("CONTINUE found: resuming after epoch %d", epoch)
                    return True
                time.sleep(poll_sec)

    def on_epoch_end(self, collect: bool = True):
        self.sync_cost_model_with_system()

        if not collect:
            return

        corpus, collected = self._collect("train",
                                          data_epoch=self._current_epoch + 1)

        if self._snapshots:
            self._snapshots[-1]['generated_training_data_for_epoch'] = (
                self._current_epoch + 1
            )
            self._write_manifest()

        self.load_training_data(collected, corpus, self._current_epoch + 1)

    def sync_cost_model_with_system(self) -> None:
        """Export the schedule encoder as TorchScript to HL_WEIGHTS_DIR, where Halide's C++ reads it."""
        weights_dir = self.cfg.get('system', {}).get('env', {}).get('HL_WEIGHTS_DIR', '')
        if not weights_dir:
            logging.warning("HL_WEIGHTS_DIR not set in config; skipping weight sync")
            return

        weights_path = weights_dir

        self._export_schedule_encoder(weights_path)
        logging.info(f"Synced model weights to {weights_path}")

    def _export_schedule_encoder(self, path: str) -> None:
        """TorchScript the schedule encoder to `path` from the CPU: 7 tensors the C++ side matches by name."""
        device = next(self.model.schedule_encoder.parameters()).device
        self.model.schedule_encoder.cpu()
        try:
            scripted = torch.jit.script(self.model.schedule_encoder)
            torch.jit.save(scripted, path)
        finally:
            self.model.schedule_encoder.to(device)


    def verify_encode_to_vector(self) -> bool:
        """Check that encode_to_vector's pipeline features equal those parsed from a benchmarked .sample file."""
        program_info, schedule_info = self._make_sample_infos("bootstrap",
                                                             data_epoch=0)
        program_info = replace(program_info, num_programs=1)
        schedule_info = replace(schedule_info, schedules_per_program=1)
        programs = self.program_space.sample(program_info)
        samples = self.schedule_space.sample(programs, schedule_info)
        if not samples:
            logging.error("verify_encode_to_vector: sampling returned nothing")
            return False
        sample = samples[0]

        self._build_and_run_batch([sample], "train", 180)
        sample_path = sample_file(self._corpus_root("train"), sample)
        if not sample_path.exists():
            logging.error("verify_encode_to_vector: expected sample file %s not found",
                          sample_path)
            return False
        parsed = HalideSampleParser.parse(str(sample_path))
        if parsed is None:
            logging.error("verify_encode_to_vector: failed to parse %s", sample_path)
            return False
        pf_full = parsed["pipeline_features"]   # (HEAD1_W, HEAD1_H, num_stages)

        pf_short = self.program_space.encode_to_vector(sample.program, self._executor)
        if isinstance(pf_short, torch.Tensor):
            pf_short = pf_short.cpu().numpy()

        if pf_short.shape != pf_full.shape and pf_short.ndim == 3:
            try:
                pf_short = np.transpose(pf_short, (1, 2, 0))
            except ValueError:
                pass

        if pf_short.shape != pf_full.shape:
            logging.error("verify_encode_to_vector: shape mismatch (short=%s, full=%s)",
                          pf_short.shape, pf_full.shape)
            return False

        diff = np.abs(pf_short.astype(np.float64) - pf_full.astype(np.float64))
        max_diff = float(diff.max())
        if np.allclose(pf_short, pf_full, rtol=1e-5, atol=1e-6):
            logging.info("verify_encode_to_vector: PASS (max abs diff %.3e)", max_diff)
            return True
        idx = np.unravel_index(int(diff.argmax()), diff.shape)
        logging.error(
            "verify_encode_to_vector: FAIL (max abs diff %.3e at %s; "
            "short=%g full=%g)",
            max_diff, idx, float(pf_short[idx]), float(pf_full[idx]),
        )
        return False


    def _score_loader(self, loader) -> dict:
        """Loss and ranking metrics over every pipeline behind `loader`, from scoring.score_dataset."""
        return score_dataset(self.model, loader, self._target_parallelism(),
                             self.device)

    def evaluate_train_ranking(self, epoch: int) -> dict:
        """The validation metrics on the training corpus, in eval mode; a train-val gap near zero means underfitting."""
        scored = self._score_loader(self.train_loader)
        record = {
            'epoch': epoch,
            'train_loss': scored['loss'],
            'constant_predictor_floor': scored['constant_predictor_floor'],
            'spearman': scored['spearman'],
            'pairwise_inversion_rate': scored['pairwise_inversion_rate'],
            'top1_regret': scored['top1_regret'],
            'pipelines': scored['pipelines'],
        }
        self._last_train_metrics = record
        self._append_jsonl('train_metrics.jsonl', record)

        def show(value, fmt: str = "%.4f") -> str:
            return "n/a" if value is None else fmt % value

        logging.info(
            "Epoch %d training-set ranking over %d pipeline(s): loss %.6f "
            "| spearman %s | inversion rate %s | top-1 regret %sx",
            epoch, record['pipelines'], record['train_loss'],
            show(record['spearman']), show(record['pairwise_inversion_rate']),
            show(record['top1_regret'], "%.3f"),
        )

        val = self._last_val_metrics
        if val is not None and val.get('epoch') == epoch:
            def gap(key: str, sign: float) -> str:
                a, b = record.get(key), val.get(key)
                if a is None or b is None:
                    return "n/a"
                return "%+.4f" % (sign * (a - b))
            logging.info(
                "Epoch %d train-vs-val gap: spearman %s | inversion rate %s "
                "| top-1 regret %s (positive = the model does better on the "
                "data it trained on; near zero across all three means it is "
                "not fitting the corpus it has, so more programs will not "
                "help)",
                epoch, gap('spearman', 1.0),
                gap('pairwise_inversion_rate', -1.0),
                gap('top1_regret', -1.0),
            )
        return record

    def validate_epoch(self, epoch: int) -> float:
        """The validation loss (fit term only, no regularizer); the full record goes to val_metrics.jsonl."""
        scored = self._score_loader(self.val_loader)
        avg_loss = scored['loss']

        self._last_val_metrics = {
            'epoch': epoch,
            'val_loss': avg_loss,
            'constant_predictor_floor': scored['constant_predictor_floor'],
            'spearman': scored['spearman'],
            'pairwise_inversion_rate': scored['pairwise_inversion_rate'],
            'top1_regret': scored['top1_regret'],
            'pipelines': scored['pipelines'],
        }
        num_batches = scored['pipelines']
        self._append_jsonl('val_metrics.jsonl', self._last_val_metrics)

        def show(key: str, fmt: str = "%.4f") -> str:
            value = self._last_val_metrics[key]
            return "n/a" if value is None else fmt % value

        logging.info(
            "Epoch %d validation over %d pipeline(s): loss %.6f "
            "(constant-predictor floor %s) | spearman %s | inversion rate %s "
            "| top-1 regret %sx",
            epoch, num_batches, avg_loss, show('constant_predictor_floor', "%.6f"),
            show('spearman'), show('pairwise_inversion_rate'),
            show('top1_regret', "%.3f"),
        )
        floor = self._last_val_metrics['constant_predictor_floor']
        if floor is not None and avg_loss >= floor:
            logging.warning(
                "Validation loss %.6f is at or above the constant-predictor "
                "floor %.6f: on this objective the model is no better than "
                "predicting one number per pipeline. Read the ranking metrics "
                "above, not the loss curve.", avg_loss, floor,
            )

        return avg_loss

    def get_train_inputs(self) -> List[str]:
        pass

    def get_val_inputs(self) -> List[str]:
        pass

    def get_candidate_pool(self, epoch: int) -> List[str]:
        al_cfg = self.cfg.get('halide', {}).get('active_learning',
                  self.cfg.get('halide', {}).get('training', {}))
        return self._build_candidate_pool(
            pool_size=int(al_cfg.get('active_pool_size', 5000)),
            mode=al_cfg.get('active_search_space_mode', 'random'),
            predefined_file=al_cfg.get('active_search_space_file', ''),
        )

    def get_input_embedding(self, input_path: str) -> Optional[np.ndarray]:
        pass

    def execute_schedule(self, input_name: str, input_path: str, schedule_str: str) -> Tuple[Optional[float], Optional[float]]:
        pass

    def _bootstrap_input(self, input_path: str, n_samples: int) -> None:
        pass


def plot_losses(train_losses: list[float], val_losses: list[tuple[int, float]], save_dir: str) -> None:
    """Plot the loss curves: `train_losses` per internal epoch, `val_losses` as (x, loss) per outer epoch."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(save_dir, exist_ok=True)
    train_x = range(1, len(train_losses) + 1)
    val_x = [pos for pos, _ in val_losses]
    val_y = [loss for _, loss in val_losses]

    plt.figure()
    plt.plot(train_x, train_losses, label='Train')
    plt.plot(val_x, val_y, 'o-', label='Validation')
    plt.xlabel('Epoch (internal)')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
    plt.close()

    if val_losses:
        plt.figure()
        plt.plot(val_x, val_y, 'o-', color='tab:orange')
        plt.xlabel('Epoch (internal)')
        plt.ylabel('Validation Loss')
        plt.title('Validation Loss')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'val_loss_curve.png'))
        plt.close()


def plot_val_ranking(records: list[dict[str, any]], save_dir: str,
                     train_records: list[dict[str, any]] | None = None) -> None:
    """Plot val loss against its floor, top-1 regret and rank agreement; `train_records` are drawn dashed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if not records:
        return
    os.makedirs(save_dir, exist_ok=True)

    def pick(source: list[dict[str, any]], key: str) -> tuple[list[int], list[float]]:
        pairs = [(r['epoch'], r[key]) for r in source if r.get(key) is not None]
        return [x for x, _ in pairs], [y for _, y in pairs]

    def series(key: str) -> tuple[list[int], list[float]]:
        return pick(records, key)

    def train_series(key: str) -> tuple[list[int], list[float]]:
        return pick(train_records or [], key)

    fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)

    epochs, losses = series('val_loss')
    axes[0].plot(epochs, losses, 'o-', label='Validation loss')
    train_loss_x, train_loss_y = train_series('train_loss')
    if train_loss_y:
        axes[0].plot(train_loss_x, train_loss_y, 's--', color='tab:blue',
                     alpha=0.6, label='Training loss (eval pass)')
    floor_x, floor_y = series('constant_predictor_floor')
    if floor_y:
        axes[0].plot(floor_x, floor_y, '--', color='tab:red',
                     label='Constant-predictor floor')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Validation loss against the floor a constant would reach')
    axes[0].legend()

    regret_x, regret_y = series('top1_regret')
    axes[1].plot(regret_x, regret_y, 'o-', color='tab:green', label='Validation')
    train_regret_x, train_regret_y = train_series('top1_regret')
    if train_regret_y:
        axes[1].plot(train_regret_x, train_regret_y, 's--', color='tab:green',
                     alpha=0.6, label='Training set')
    axes[1].axhline(1.0, linestyle='--', color='grey')
    axes[1].set_ylabel('Top-1 regret (x best)')
    axes[1].set_title("Runtime of the model's pick, over the true best")
    axes[1].legend()

    rho_x, rho_y = series('spearman')
    if rho_y:
        axes[2].plot(rho_x, rho_y, 'o-', color='tab:purple', label='Spearman')
    train_rho_x, train_rho_y = train_series('spearman')
    if train_rho_y:
        axes[2].plot(train_rho_x, train_rho_y, 's--', color='tab:purple',
                     alpha=0.6, label='Spearman (train)')
    inv_x, inv_y = series('pairwise_inversion_rate')
    if inv_y:
        axes[2].plot(inv_x, inv_y, 'o-', color='tab:orange',
                     label='Pairwise inversion rate')
    train_inv_x, train_inv_y = train_series('pairwise_inversion_rate')
    if train_inv_y:
        axes[2].plot(train_inv_x, train_inv_y, 's--', color='tab:orange',
                     alpha=0.6, label='Pairwise inversion rate (train)')
    axes[2].axhline(0.5, linestyle='--', color='grey')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Rank agreement')
    axes[2].set_title('How the ordering fails when it does')
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, 'val_ranking_curve.png'))
    plt.close(fig)


def plot_bench_counters(history: list[dict[str, any]], save_dir: str,
                        corpus: str = 'train') -> None:
    """Plot cumulative cache hits (left axis) and in-round repeats (right axis) per epoch for one corpus."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points = [e for e in history
              if e.get('phase') == 'epoch' and corpus in e.get('cumulative', {})]
    if not points:
        return

    os.makedirs(save_dir, exist_ok=True)
    epochs = [e['epoch'] for e in points]
    hits = [e['cumulative'][corpus]['cache_hits'] for e in points]
    repeats = [e['cumulative'][corpus]['in_round_repeats'] for e in points]

    fig, ax_hits = plt.subplots()
    ax_repeats = ax_hits.twinx()

    line_hits, = ax_hits.plot(epochs, hits, 'o-', color='tab:blue',
                              label='Cache hits (cumulative)')
    line_repeats, = ax_repeats.plot(epochs, repeats, 's--', color='tab:red',
                                    label='In-round repeats (cumulative)')

    ax_hits.set_xlabel('Epoch')
    ax_hits.set_ylabel('Cache hits (cumulative)', color='tab:blue')
    ax_repeats.set_ylabel('In-round repeats (cumulative)', color='tab:red')
    ax_hits.tick_params(axis='y', labelcolor='tab:blue')
    ax_repeats.tick_params(axis='y', labelcolor='tab:red')
    ax_hits.set_xticks(epochs)
    for axis in (ax_hits, ax_repeats):
        axis.yaxis.get_major_locator().set_params(integer=True)

    lines = [line_hits, line_repeats]
    ax_hits.legend(lines, [l.get_label() for l in lines], loc='upper left')
    ax_hits.set_title(f'Benchmark reuse over training ({corpus} corpus)')
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, f'bench_counters_{corpus}.png'))
    plt.close(fig)


def train_halide_model(cfg: dict[str, any], training_data_path: str, val_data_path: str,
                    resume_from: Optional[str] = None, training_type: str = 'offline',
                    test_model: bool = False, config_path: Optional[str] = None):
    """Run the Halide training loop; `resume_from` overrides halide.training.resume_from. False on error."""
    try:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", force=True)
        run_start = time.perf_counter()

        if resume_from is not None:
            cfg.setdefault('halide', {}).setdefault('training', {})['resume_from'] = resume_from

        config = create_halide_training_config(cfg, training_type=training_type)

        pipeline = HalideTrainingPipeline(config, training_data_path, val_data_path, cfg,
                                          config_path=config_path)


        train_losses=[]
        val_losses=[]
        val_metrics=[]
        train_metrics=[]
        log_dir = pipeline.run_dir
        num_epochs = cfg.get('halide', {}).get('training', {}).get('num_epochs', 20)

        pipeline.run_dev_benchmark(0)

        for epoch in range(num_epochs):
            print("running epoch ", epoch, "\n")
            epoch_train_losses = pipeline.train_epoch(epoch)
            with step_timing.record("phase.validation"):
                val_loss = pipeline.validate_epoch(epoch)
                pipeline.evaluate_train_ranking(epoch)
            print(f"epoch {epoch}: train_losses={epoch_train_losses}, val_loss={val_loss}\n")

            with step_timing.record("phase.bookkeeping"):
                train_losses.extend(epoch_train_losses)
                val_losses.append((len(train_losses), val_loss))
                if pipeline._last_val_metrics is not None:
                    val_metrics.append(pipeline._last_val_metrics)
                if pipeline._last_train_metrics is not None:
                    train_metrics.append(pipeline._last_train_metrics)

                with open(os.path.join(log_dir, 'losses.json'), 'w') as f:
                    json.dump({'train': train_losses, 'val': val_losses}, f)
                plot_losses(train_losses, val_losses, log_dir)
                plot_val_ranking(val_metrics, log_dir, train_metrics)

                pipeline.step_lr_schedule()

                pipeline.snapshot_state(entering_epoch=epoch + 1,
                                        val_loss=val_loss,
                                        train_losses=epoch_train_losses,
                                        val_metrics=pipeline._last_val_metrics)

            pipeline.run_dev_benchmark(epoch + 1, final=(epoch == num_epochs - 1))

            more_epochs = epoch < num_epochs - 1
            proceed = pipeline.wait_between_rounds(epoch) if more_epochs else True
            pipeline.on_epoch_end(collect=more_epochs and proceed)

            with step_timing.record("phase.bookkeeping"):
                pipeline.record_bench_counters(epoch)
                plot_bench_counters(pipeline._bench_counter_history, log_dir)

            steps = step_timing.summary()
            timing_metrics = {
                'total_wall_sec': time.perf_counter() - run_start,
                'phase_sec': {name[len('phase.'):]: step['slot_sec']
                              for name, step in steps.items()
                              if name.startswith('phase.')},
                'bench_cache_hits': dict(pipeline._bench_cache_hits),
                'bench_in_round_repeats': dict(pipeline._bench_in_round_repeats),
                'bench_cache_misses': dict(pipeline._bench_cache_misses),
                'bench_counters_per_epoch': list(pipeline._bench_counter_history),
                'step_timing': steps,
                'benchmark_worker_balance': step_timing.worker_balance(),
            }
            with open(os.path.join(log_dir, 'timing_metrics.json'), 'w') as f:
                json.dump(timing_metrics, f, indent=2)
            step_timing.log_summary(f"epoch {epoch}",
                                    timing_metrics['total_wall_sec'])
            if not proceed:
                break

        best, metric = pipeline._best_snapshot()
        if best is not None:
            chosen = (best.get('val_metrics') or {}).get(metric,
                                                         best.get(metric))
            logging.info(
                "Best model by %s: state entering epoch %d (%s=%s, "
                "val_loss %s) at %s. Restore it with "
                "pipeline.restore_snapshot() or by copying that file over "
                "HL_WEIGHTS_DIR.",
                metric, best['entering_epoch'], metric, chosen,
                "n/a" if best['val_loss'] is None else f"{best['val_loss']:.6f}",
                best['weights_torchscript'],
            )
        logging.info("Run artifacts: %s", log_dir)

        return True
    except Exception as e:
        logging.error(f"Training failed with error: {e}")
        import traceback
        logging.error(f"Traceback: {traceback.format_exc()}")
        return False


def main():

    halideSettings = Config.load(str(HALIDE_SETTINGS_YAML))
    training_data_path = halideSettings.raw.get('system', {}).get('env', {}).get('SAMPLES_SAVE_DIR', "")
    val_data_path = halideSettings.raw.get('system', {}).get('env', {}).get('VAL_SAMPLES_SAVE_DIR', "")

    if (train_halide_model(cfg = halideSettings.raw,
                       training_data_path=training_data_path,
                       val_data_path=val_data_path, training_type="",
                       config_path=str(HALIDE_SETTINGS_YAML.resolve()))
        ):

        print("training finished successfully!\n")
    else:
        print("oops, something went wrong with training!\n")


if __name__ == "__main__":
    main()
