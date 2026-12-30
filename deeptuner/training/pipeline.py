"""Common training pipeline interface for cost models."""

import os
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import (CosineAnnealingLR, ExponentialLR,
                                      MultiStepLR, StepLR)

from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime
from abc import ABC, abstractmethod

from ..models import CostModel
from ..utils import set_seed
from ..utils.run_record import write_run_record
from ..utils.torch_io import load_own


class HeldLRScheduler:
    """Holds the rate for hold_epochs epochs, then runs inner; SequentialLR's handover would hold one epoch longer."""

    def __init__(self, inner, hold_epochs: int):
        self.inner = inner
        self.hold_epochs = hold_epochs
        self.last_epoch = 0

    @property
    def base_lrs(self):
        return getattr(self.inner, 'base_lrs', None)

    def get_last_lr(self):
        return self.inner.get_last_lr()

    def step(self):
        self.last_epoch += 1
        if self.last_epoch >= self.hold_epochs:
            self.inner.step()

    def state_dict(self):
        return {
            'last_epoch': self.last_epoch,
            'hold_epochs': self.hold_epochs,
            'inner': self.inner.state_dict(),
        }

    def load_state_dict(self, state):
        self.last_epoch = state['last_epoch']
        self.hold_epochs = state.get('hold_epochs', self.hold_epochs)
        self.inner.load_state_dict(state['inner'])


@dataclass
class TrainingConfig:
    """Base training config. Fields marked [active learning only] are used by ActiveLearningPipeline."""

    learning_rate: float = 1e-4
    weight_decay: float = 0.0
    batch_size: int = 32
    num_epochs: int = 80
    margin: float = 1.0  # MarginRankingLoss margin
    lr_decay_percent: float = 0.0
    lr_schedule: Optional[Dict[str, Any]] = None

    train_split: str = 'train'
    validation_split: str = 'validation'
    test_split: str = 'test'

    log_interval: int = 1
    save_interval: int = 1
    log_file: str = 'trainlog.txt'
    level: str = "INFO"
    log_every: int = 10
    log_dir: str = "./logs"

    device: str = 'auto'  # 'auto' | 'cuda' | 'cpu'

    early_stopping_enabled: bool = True  # False = run all epochs regardless of val loss
    patience: int = 5
    min_delta: float = 1e-4
    use_val_loss: bool = True

    weighted_loss: str = 'none'
    weighted_loss_scale: float = 1.0  # 0.0 = uniform, 1.0 = full weighting

    training_type: str = 'offline'  # 'offline' | 'activelearn'
    model_save_dir: str = None      # defaults to <package>/trained_models

    active_window_size: int = 0         # [active learning only]

    active_topk_per_matrix: int = 10
    active_dynamic_topk: bool = False
    active_topk_max: int = 0

    active_use_speedup_stopping: bool = True    # [active learning only]
    active_early_stop_patience: int = 10        # [active learning only]

    active_bootstrap: bool = False
    active_initial_samples_per_input: int = 5  # [active learning only]

    active_exploration_hnsw: int = 0    # [active learning only]
    active_exploration_random: int = 0  # [active learning only]

    active_mini_epochs: int = 1  # [active learning only]

    active_pipeline: bool = False  # [active learning only]

    active_prequential: bool = True  # [active learning only]

    active_match_epochs_of: Optional[str] = None  # [active learning only]

    pretrain_initial_samples_per_input: int = 100  # [pretrain only]

    active_use_ucb_partition: bool = False   # [active learning only]
    active_num_partitions: int = 3           # [active learning only] 0 = auto
    active_num_partitions_max: int = 8       # [active learning only] auto mode upper bound

    active_selector: str = 'hnsw'
    active_thompson_passes: int = 10

    active_val_mode: str = 'iterative'                   # [active learning only]
    active_val_initial_samples_per_input: int = 20       # [fixed] random samples per val input at epoch 0
    active_val_topk_per_matrix: int = 0                  # [iterative] 0 = same as active_topk_per_matrix

    active_adaptive_timeout_factor: float = 0.0          # [active learning only]

    active_reorder_inputs: bool = False                   # [active learning only]

    active_pin_memory: bool = False                       # [active learning only]

    active_pool_mode: str = 'resample'               # [active learning only] fixed | resample
    active_pool_sticky_type: str = 'execution'       # [resample] pool | execution
    active_pool_refresh_rate: float = 1.0
    active_pool_accumulate: bool = False
    active_pool_accumulate_subsample: bool = True

    use_torch_compile: bool = False

    pretrained_model_path: Optional[str] = None

    seed: Optional[int] = None

    clean_start: bool = False

    active_exploration_decay: bool = False
    active_exploration_decay_rate: float = 0.1
    active_exploration_min_random: int = 0        # floor: random count never drops below this


@dataclass
class ActiveLearningConfig(TrainingConfig):
    """TrainingConfig subclass that signals active learning intent at the type level."""
    training_type: str = 'activelearn'


class Trainer(ABC):
    """Base class for system trainers. Subclasses implement train(cfg)."""

    @abstractmethod
    def train(self, cfg: Dict[str, Any]) -> None:
        raise NotImplementedError


class TrainingPipeline(ABC):
    logging_force = False

    def __init__(self, config: TrainingConfig, training_data_path: str, dataset_path: str):
        self.config = config
        self.training_data_path = training_data_path
        self.dataset_path = dataset_path

        if config.device == 'auto':
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

        set_seed(config.seed)

        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if config.model_save_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            config.model_save_dir = os.path.join(base_dir, 'trained_models')

        self.model_save_dir = self._make_run_dir(config)

        self.setup_logging()
        self._write_run_info()

        self.model: Optional[CostModel] = None
        self.optimizer = None
        self.lr_scheduler = None
        self.criterion = None
        self.train_loader = None
        self.val_loader = None

        self.best_val_loss = float('inf')
        self.patience_counter = 0

        self.load_training_data()
        self.create_model()
        self.setup_training_components()

    def _make_run_dir(self, config: TrainingConfig) -> str:
        """A new directory for this run under config.model_save_dir."""
        seed_tag = "" if config.seed is None else f"_s{config.seed}"
        path = os.path.join(config.model_save_dir, f"{config.training_type}_training_{self.timestamp}{seed_tag}")
        os.makedirs(path, exist_ok=True)
        return path

    def _write_run_info(self) -> None:
        """Writes run_info.json and resolved_config.yaml; a subclass with a full config sets self.cfg first."""
        write_run_record(self.model_save_dir, training_config=self.config,
                         full_config=getattr(self, "cfg", None), extra=self.run_record_extra())

    def setup_logging(self):
        """Configure file + stream logging."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.config.log_file),
                logging.StreamHandler()
            ],
            force=self.logging_force,
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Model save directory: {self.model_save_dir}")

    def run_record_extra(self) -> Dict[str, Any]:
        """System-specific facts for run_info.json (binaries, thread counts). None by default."""
        return {}

    @abstractmethod
    def load_training_data(self):
        """Load training data and populate train/val loaders."""
        pass

    @abstractmethod
    def create_model(self) -> CostModel:
        """Create and assign self.model."""
        pass

    def _create_optimizer(self):
        return Adam(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def _create_criterion(self):
        return nn.MarginRankingLoss(margin=self.config.margin)

    def setup_training_components(self):
        self.optimizer = self._create_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()
        self.criterion = self._create_criterion()
        # Per-pair variant needed for weighted loss modes.
        self.criterion_none = nn.MarginRankingLoss(margin=self.config.margin, reduction='none')
        self.logger.info(
            f"Optimizer: {type(self.optimizer).__name__} "
            f"(lr={self.config.learning_rate}, weight_decay={self.config.weight_decay})"
        )
        self.logger.info(
            f"Loss: {type(self.criterion).__name__} "
            f"(margin={self.config.margin}, "
            f"weighted_loss={self.config.weighted_loss}, "
            f"weighted_loss_scale={self.config.weighted_loss_scale})"
        )

    def _build_lr_scheduler(self):
        """The schedule the config names, or None for a constant rate; the epoch loop advances it (step_lr_schedule)."""
        spec = self.config.lr_schedule
        pct = self.config.lr_decay_percent

        if spec is not None and pct:
            raise ValueError(
                f"both lr_schedule and lr_decay_percent are set "
                f"(lr_decay_percent={pct}, lr_schedule={spec!r}). "
                f"lr_decay_percent is the older shorthand for "
                f"{{'type': 'exponential', 'decay_percent': {pct}}}; keep one "
                f"of the two."
            )

        if spec is None:
            spec = ({'type': 'exponential', 'decay_percent': pct} if pct
                    else {'type': 'constant'})

        spec = dict(spec)
        kind = spec.pop('type', 'constant')
        start_epoch = int(spec.pop('start_epoch', 0) or 0)
        if start_epoch < 0:
            raise ValueError(f"lr_schedule.start_epoch must be >= 0, got {start_epoch}")

        inner = self._make_lr_scheduler(kind, spec)

        if inner is None:
            self.logger.info(
                "Learning-rate schedule: constant at %g", self.config.learning_rate,
            )
            return None

        if start_epoch:
            inner = HeldLRScheduler(inner, start_epoch)
            self.logger.info(
                "Learning-rate schedule: %s, held constant at %g for the first "
                "%d epoch(s)", kind, self.config.learning_rate, start_epoch,
            )
        else:
            self.logger.info("Learning-rate schedule: %s from %g",
                             kind, self.config.learning_rate)
        return inner

    def _make_lr_scheduler(self, kind: str, spec: Dict[str, Any]):
        """One torch scheduler from a type and its other keys, None for a constant rate; unknown keys are rejected."""
        def gamma_from(default_required: bool = True) -> float:
            pct, g = spec.pop('decay_percent', None), spec.pop('gamma', None)
            if pct is not None and g is not None:
                raise ValueError(
                    f"lr_schedule type {kind!r} takes decay_percent or gamma, "
                    f"not both (got {pct} and {g}); gamma is 1 - pct/100"
                )
            if g is not None:
                return float(g)
            if pct is None:
                if default_required:
                    raise ValueError(
                        f"lr_schedule type {kind!r} needs decay_percent or gamma"
                    )
                return 1.0
            if not 0.0 <= float(pct) < 100.0:
                raise ValueError(
                    f"lr_schedule.decay_percent must be in [0, 100), got {pct}. "
                    f"It is the percentage the rate drops at each step of the "
                    f"schedule: 0 holds it constant, 100 would pin it to zero, "
                    f"and a negative value would grow it without bound."
                )
            return 1.0 - float(pct) / 100.0

        def done(scheduler):
            if spec:
                raise ValueError(
                    f"unknown key(s) {sorted(spec)} for lr_schedule type "
                    f"{kind!r}"
                )
            return scheduler

        if kind == 'constant':
            return done(None)
        if kind == 'exponential':
            gamma = gamma_from()
            return done(None if gamma == 1.0
                        else ExponentialLR(self.optimizer, gamma=gamma))
        if kind == 'step':
            gamma = gamma_from()
            try:
                step_size = int(spec.pop('step_size'))
            except KeyError:
                raise ValueError("lr_schedule type 'step' needs step_size") from None
            return done(StepLR(self.optimizer, step_size=step_size, gamma=gamma))
        if kind == 'multistep':
            gamma = gamma_from()
            try:
                milestones = [int(m) for m in spec.pop('milestones')]
            except KeyError:
                raise ValueError(
                    "lr_schedule type 'multistep' needs milestones"
                ) from None
            return done(MultiStepLR(self.optimizer, milestones=milestones,
                                    gamma=gamma))
        if kind == 'cosine':
            try:
                t_max = int(spec.pop('t_max'))
            except KeyError:
                raise ValueError("lr_schedule type 'cosine' needs t_max") from None
            eta_min = float(spec.pop('eta_min', 0.0))
            return done(CosineAnnealingLR(self.optimizer, T_max=t_max,
                                          eta_min=eta_min))

        raise ValueError(
            f"unknown lr_schedule type {kind!r}; known: "
            f"['constant', 'cosine', 'exponential', 'multistep', 'step']"
        )

    def current_lr(self) -> Optional[float]:
        """The rate the next optimizer step will use."""
        if self.optimizer is None:
            return None
        return self.optimizer.param_groups[0]['lr']

    def reset_optimizer(self) -> None:
        """Replace the optimizer (moments and step count restart); the rate and the schedule's position carry over."""
        lr = self.current_lr()
        sched_state = (self.lr_scheduler.state_dict()
                       if self.lr_scheduler is not None else None)
        self.optimizer = self._create_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()
        if sched_state is not None and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(sched_state)
        if lr is not None:
            for group in self.optimizer.param_groups:
                group['lr'] = lr
        self.logger.info("Optimizer reset: fresh %s at lr=%g", type(self.optimizer).__name__, self.current_lr())

    def step_lr_schedule(self) -> Optional[float]:
        """Advance the schedule by one epoch; no-op when the rate is constant. Returns the rate in effect."""
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return self.current_lr()

    def prepare_mini_epochs(self, epoch: int) -> None:
        """Called once before the mini-epoch loop. Override to snapshot training/val data."""

    @abstractmethod
    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch; return mean loss."""
        pass

    @abstractmethod
    def validate_epoch(self, epoch: int) -> float:
        """Validate for one epoch; return mean loss."""
        pass

    def on_epoch_end(self, epoch: int) -> None:
        """Inter-epoch hook: collect new execution data before train_epoch(). No-op by default."""
        return

    def save_checkpoint(self, epoch: int, train_loss: float, val_loss: float):
        """Save model + optimizer state to a .pth checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'lr_scheduler_state_dict': (self.lr_scheduler.state_dict()
                                        if self.lr_scheduler is not None else None),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'config': self.config,
            'timestamp': self.timestamp,
            'training_type': self.config.training_type,
        }

        checkpoint_path = os.path.join(self.model_save_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load a save_checkpoint() file or a system's snapshot (entering_epoch, train_losses); optimizer optional."""
        checkpoint = load_own(checkpoint_path, map_location=self.device)
        checker = getattr(self, 'check_checkpoint', None)
        if checker is not None:
            checker(checkpoint['model_state_dict'], checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        optimizer_state = checkpoint.get('optimizer_state_dict')
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
        else:
            self.logger.warning(
                f"{checkpoint_path} holds no optimizer state; "
                f"the optimizer starts from scratch"
            )

        scheduler_state = checkpoint.get('lr_scheduler_state_dict')
        if scheduler_state is not None and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(scheduler_state)
            for group, lr in zip(self.optimizer.param_groups,
                                 self.lr_scheduler.get_last_lr()):
                group['lr'] = lr
            self.logger.info(
                f"Learning-rate schedule restored: "
                f"{self.lr_scheduler.last_epoch} epoch(s) of decay applied, "
                f"resuming at lr={self.current_lr():.6g}"
            )

        epoch = checkpoint.get('epoch', checkpoint.get('entering_epoch', 0))
        train_loss = checkpoint.get('train_loss', checkpoint.get('train_losses'))
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
        return epoch, train_loss, checkpoint.get('val_loss')

    def save_final_model(self):
        """Save final model weights, metadata JSON, and training summary."""
        final_model_path = os.path.join(self.model_save_dir, "final_model.pth")
        torch.save(self.model.state_dict(), final_model_path)

        metadata = {
            'timestamp': self.timestamp,
            'training_type': self.config.training_type,
            'best_val_loss': self.best_val_loss,
            'num_epochs': self.config.num_epochs,
            'learning_rate': self.config.learning_rate,
            'batch_size': self.config.batch_size,
            'device': str(self.device),
            'training_data_path': self.training_data_path,
            'dataset_path': self.dataset_path,
        }

        metadata_path = os.path.join(self.model_save_dir, "model_metadata.json")
        import json
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2, default=str)

        summary_path = os.path.join(self.model_save_dir, "training_summary.txt")
        with open(summary_path, 'w') as f:
            f.write(f"ActiveTuner Cost Model Training Summary\n")
            f.write(f"=====================================\n\n")
            f.write(f"Training Type: {self.config.training_type}\n")
            f.write(f"Timestamp: {self.timestamp}\n")
            f.write(f"Final Loss: {self.best_val_loss:.6f}\n")
            f.write(f"Epochs: {self.config.num_epochs}\n")
            f.write(f"Learning Rate: {self.config.learning_rate}\n")
            f.write(f"Batch Size: {self.config.batch_size}\n")
            f.write(f"Device: {self.device}\n")
            f.write(f"Training Data Path: {self.training_data_path}\n")
            f.write(f"Dataset Path: {self.dataset_path}\n")
            f.write(f"\nModel Files:\n")
            f.write(f"- final_model.pth: Complete trained model\n")
            f.write(f"- model_metadata.json: Model configuration and metadata\n")
            f.write(f"- checkpoint_epoch_*.pth: Training checkpoints\n")

        self.logger.info(f"Final model saved to: {self.model_save_dir}")

    def _apply_loss_early_stopping(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
    ) -> bool:
        """Run one step of loss-based early stopping; save checkpoint if due. Returns True to stop."""
        new_best = False
        if val_loss < self.best_val_loss - self.config.min_delta:
            self.best_val_loss = val_loss
            self.patience_counter = 0
            new_best = True
        else:
            self.patience_counter += 1
            if self.patience_counter >= self.config.patience:
                self.logger.info(
                    f"Early stopping (loss) triggered after epoch {epoch}"
                )
                self.save_checkpoint(epoch, train_loss, val_loss)
                return True

        if epoch % self.config.save_interval == 0 or new_best:
            self.save_checkpoint(epoch, train_loss, val_loss)
        return False

    def train(self, resume_from: Optional[str] = None):
        """Each epoch: on_epoch_end (collection), train_epoch, validate_epoch; a subclass may replace the loop."""
        start_epoch = 0

        if resume_from:
            start_epoch, _, _ = self.load_checkpoint(resume_from)

        self.logger.info("Starting training...")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Number of epochs: {self.config.num_epochs}")

        for epoch in range(start_epoch, self.config.num_epochs):
            self.on_epoch_end(epoch)

            train_loss = self.train_epoch(epoch)
            val_loss = self.validate_epoch(epoch)

            self.logger.info(f"--- Epoch {epoch}: Train {train_loss:.6f} Valid {val_loss:.6f} ---")

            if self.config.early_stopping_enabled and self._apply_loss_early_stopping(epoch, train_loss, val_loss):
                break

            self.step_lr_schedule()

        self.logger.info("Training completed!")
        self.save_final_model()

    def pretrain(self, resume_from: Optional[str] = None) -> bool:
        """Run offline pretraining. training_type must be set to 'pretrain' in config."""
        self.train(resume_from=resume_from)
        return True

    def finetune(self, pretrained_model_path: Optional[str] = None) -> None:
        self.train(resume_from=pretrained_model_path)


def create_default_training_config(training_type: str = 'offline') -> TrainingConfig:
    return TrainingConfig(
        learning_rate=1e-4,
        batch_size=32,
        num_epochs=80,
        margin=1.0,
        log_interval=1,
        save_interval=1,
        patience=5,
        training_type=training_type,
        model_save_dir=None,
    )


def train_model(config_path: str, training_data_path: str, dataset_path: str,
                resume_from: Optional[str] = None, training_type: str = 'offline',
                pipeline_class: type = None):
    if pipeline_class is None:
        raise ValueError("pipeline_class must be specified")

    try:
        config = create_default_training_config(training_type=training_type)
        pipeline = pipeline_class(config, training_data_path, dataset_path)
        pipeline.train(resume_from=resume_from)
        return True
    except Exception as e:
        import traceback
        logging.error(f"Training failed: {e}\n{traceback.format_exc()}")
        return False