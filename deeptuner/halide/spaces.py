"""Value types shared by the Halide program and schedule spaces: Program, Schedule and Sample, named by hash."""
from __future__ import annotations

import abc
import hashlib
import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

if TYPE_CHECKING:
    from .sample_info import SampleInfo


_SHORT_HASH_LEN = 16


def compute_hash(config: Any) -> str:
    """Content hash of a config over its canonical JSON (sorted keys, no whitespace)."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def short(h: str) -> str:
    """Truncate a full hash to the fixed length used for directory names."""
    return h[:_SHORT_HASH_LEN]


def draw_seed() -> int:
    """A generator fallback seed, bounded by int32: the generator takes it as `GeneratorParam<int> seed`."""
    return random.randrange(0, 2 ** 31 - 1)


@dataclass
class Program:
    """A pipeline as its choice stream `config` and fallback `seed`, both hashed; max_stages too if config is empty."""
    config: List[int]
    seed: int = 0
    max_stages: int = 20
    hash: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if self.config:
            self.hash = compute_hash([self.config, self.seed])
        else:
            self.hash = compute_hash([self.config, self.seed, self.max_stages])


@dataclass
class Schedule:
    """A found schedule, identified by `config`, its 39 features per stage; `search_params` is unhashed provenance."""
    search_params: List[int]
    config: Optional[List[List[float]]] = None
    hash: str = field(init=False, default="")

    def __post_init__(self) -> None:
        if self.config is not None:
            self.hash = compute_hash(self.config)

    @property
    def is_finalized(self) -> bool:
        return bool(self.hash)

    def finalize(self, schedule_features: Any) -> None:
        """Set the identity from the parsed feature block (array or nested list); raises on a second call."""
        if self.is_finalized:
            raise RuntimeError(
                "Schedule.finalize() called on an already-finalized schedule "
                f"(hash={self.hash}, search_params={self.search_params})"
            )
        self.config = (
            schedule_features.tolist()
            if hasattr(schedule_features, "tolist")
            else schedule_features
        )
        self.hash = compute_hash(self.config)


@dataclass
class Sample:
    """One (program, schedule) pair: the unit that is built and benchmarked."""
    program: Program
    schedule: Schedule


SAMPLE_FILE_NAME = "random_pipeline.sample"

PIPELINE_FEATS_FILE_NAME = "random_pipeline.pipelinefeats"

PROGRAM_META_FILE_NAME = "program_meta.json"


def write_program_meta(directory: Any, program: "Program") -> Path:
    """Record `program`'s seed and max_stages beside its rng_choices.txt, with the hash for readers to verify."""
    path = Path(directory) / PROGRAM_META_FILE_NAME
    path.write_text(json.dumps({
        "hash": program.hash,
        "seed": program.seed,
        "max_stages": program.max_stages,
    }))
    return path


def read_program_meta(directory: Any) -> Optional[dict]:
    """What write_program_meta wrote, or None if missing or unreadable: the program is then skipped."""
    path = Path(directory) / PROGRAM_META_FILE_NAME
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def sample_dir(corpus_root: Any, sample: Sample) -> Path:
    """Where `sample` lives under `corpus_root`: batch_<program>/sample_<schedule>, by short hashes."""
    if not sample.schedule.is_finalized:
        raise RuntimeError(
            "sample dir requested for a schedule that has not been "
            "finalized — run build(sample, 'sampling:<corpus>') first"
        )
    return (Path(corpus_root)
            / f"batch_{short(sample.program.hash)}"
            / f"sample_{short(sample.schedule.hash)}")


def sample_file(corpus_root: Any, sample: Sample) -> Path:
    """The .sample file for `sample` under `corpus_root` (may not exist)."""
    return sample_dir(corpus_root, sample) / SAMPLE_FILE_NAME


class ProgramSpace(abc.ABC):
    """Search space over programs; sample() returns what the selector for info.policy chose."""

    @abc.abstractmethod
    def sample(self, info: "SampleInfo") -> List[Program]:
        """Return the programs this round's program selector chose."""
        raise NotImplementedError


class ScheduleSpace(abc.ABC):
    """Search space over schedules, relative to programs: a Halide schedule exists only after a search has run."""

    @abc.abstractmethod
    def sample(self, programs: List[Program], info: "SampleInfo") -> List[Sample]:
        """Search for schedules for `programs`; return the Samples that survived."""
        raise NotImplementedError
