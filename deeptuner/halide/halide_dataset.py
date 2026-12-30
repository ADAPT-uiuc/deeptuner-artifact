from __future__ import annotations

import os
import math
import struct
import subprocess
import tempfile
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from torch.utils.data import Dataset, DataLoader
from ..training.pipeline import TrainingPipeline, TrainingConfig
from ..utils.config import Config
from .spaces import Sample, sample_file, short

from torch.utils.data import Dataset, DataLoader

HEAD1_W = 40          # pipeline feature columns
HEAD1_H = 7           # pipeline feature rows
HEAD2_W = 39          # schedule feature width
FEATURES_PER_STAGE = HEAD2_W + (HEAD1_W + 1) * HEAD1_H   # 326
PIPELINE_FEATURES_PER_STAGE = (HEAD1_W + 1) * HEAD1_H    # 287
MAX_RUNTIME_MS = 100_000.0   # samples with runtime > 100 s are discarded

@dataclass
class PipelineBatch:
  """All samples for one pipeline, pre-parsed and ready for the model."""
  pipeline_id: str
  num_stages: int
  pipeline_features: torch.Tensor
  schedule_features: torch.Tensor   # (num_schedules, HEAD2_W, num_stages)
  runtimes: torch.Tensor            # (num_schedules,)

  def select(self, indices) -> "PipelineBatch":
      """This pipeline with only `indices`' schedules, in that order; pipeline features are shared, not copied."""
      index = torch.as_tensor(indices, dtype=torch.long)
      return PipelineBatch(
          pipeline_id=self.pipeline_id,
          num_stages=self.num_stages,
          pipeline_features=self.pipeline_features,
          schedule_features=self.schedule_features[index],
          runtimes=self.runtimes[index],
      )


class HalideTrainingDataset(Dataset):
      """Each item is a PipelineBatch (one pipeline, all its schedules)."""

      def __init__(self, data_dir: str | None = None):
          self.batches: List[PipelineBatch] = []
          if data_dir is not None:
              self._load_from_disk(data_dir)

      @classmethod
      def from_samples(cls, samples: List[Sample], corpus_root: str) -> "HalideTrainingDataset":
          """One batch per program from `samples`' files; unreadable ones skipped with a warning, repeats kept."""
          dataset = cls()
          by_program: Dict[str, List[Sample]] = {}
          for sample in samples:
              by_program.setdefault(short(sample.program.hash), []).append(sample)

          for pipeline_hash, program_samples in by_program.items():
              parsed = []
              seen: Dict[str, Optional[Dict]] = {}
              for sample in program_samples:
                  path = sample_file(corpus_root, sample)
                  if str(path) in seen:
                      fields = seen[str(path)]
                      if fields is not None:
                          parsed.append(fields)
                      continue
                  fields = None
                  if not path.is_file():
                      logging.warning("No .sample file at %s; skipping", path)
                  else:
                      fields = HalideSampleParser.parse(str(path))
                      if fields is None:
                          logging.warning("Unparseable .sample file %s; skipping",
                                          path)
                  seen[str(path)] = fields
                  if fields is not None:
                      parsed.append(fields)
              if not parsed:
                  logging.warning("Pipeline %s contributed no usable samples",
                                  pipeline_hash)
                  continue
              batch = dataset._samples_to_pipeline_batch(parsed, pipeline_hash)
              if batch is not None:
                  dataset.batches.append(batch)
          return dataset

      def _load_from_disk(self, data_dir: str):
          for batch_dir in sorted(glob.glob(os.path.join(data_dir, "batch_*"))):
              samples = HalideSampleParser.parse_batch(batch_dir)
              if not samples:
                  continue
              pipeline_hash = os.path.basename(batch_dir).removeprefix("batch_")
              batch = self._samples_to_pipeline_batch(samples, pipeline_hash)
              if batch is not None:
                  self.batches.append(batch)

      def _samples_to_pipeline_batch(self, samples: List[Dict], pipeline_id: str) -> Optional[PipelineBatch]:
          num_stages = samples[0]['num_stages']

          pf = torch.from_numpy(samples[0]['pipeline_features']).permute(2, 0, 1)

          sfs = torch.stack([
              torch.from_numpy(s['schedule_features']) for s in samples
          ])  # (num_schedules, HEAD2_W, num_stages)

          rts = torch.tensor([s['runtime_ms'] for s in samples])

          return PipelineBatch(
              pipeline_id=pipeline_id,
              num_stages=num_stages,
              pipeline_features=pf,
              schedule_features=sfs,
              runtimes=rts,
          )

      def add_batch(self, batch: PipelineBatch):
          self.batches.append(batch)

      def __len__(self):
          return len(self.batches)

      def __getitem__(self, idx) -> PipelineBatch:
          return self.batches[idx]


class HalideSampleParser:
    """Parses .sample files: float32, 326 a stage (39 schedule features first), then runtime_ms and two int32 ids."""

    @staticmethod
    def parse(path: str) -> Optional[Dict[str, Any]]:
        """One .sample as a dict: features (HEAD1_W, HEAD1_H, S) and (HEAD2_W, S), runtime_ms, ids; None if invalid."""
        try:
            raw = np.fromfile(path, dtype=np.float32)
        except OSError:
            return None

        num_floats = len(raw)

        # The trailer alone is 3 floats.
        if num_floats < 3:
            return None

        num_features = num_floats - 3

        if num_features % FEATURES_PER_STAGE != 0:
            logging.debug(f"Truncated sample (num_features={num_features}): {path}")
            return None

        num_stages = num_features // FEATURES_PER_STAGE

        runtime_ms = float(raw[num_features])
        if runtime_ms > MAX_RUNTIME_MS:
            logging.debug(f"Implausible runtime {runtime_ms:.1f} ms: {path}")
            return None

        pipeline_id = struct.unpack('<i', struct.pack('<f', raw[num_features + 1]))[0]
        schedule_id = struct.unpack('<i', struct.pack('<f', raw[num_features + 2]))[0]

        pipeline_features = np.zeros((HEAD1_W, HEAD1_H, num_stages), dtype=np.float32)
        schedule_features = np.zeros((HEAD2_W, num_stages), dtype=np.float32)

        for i in range(num_stages):
            base = i * FEATURES_PER_STAGE

            sf = raw[base: base + HEAD2_W]
            if np.any(sf < 0) or np.any(np.isnan(sf)):
                logging.debug(f"Invalid schedule feature in stage {i}: {path}")
                return None
            schedule_features[:, i] = sf

            for x in range(HEAD1_W):
                for y in range(HEAD1_H):
                    idx = base + (x + 1) * HEAD1_H + y + HEAD2_W
                    f = raw[idx]
                    if f < 0 or math.isnan(f):
                        logging.debug(
                            f"Negative/NaN pipeline feature x={x} y={y} stage={i}: {path}"
                        )
                        return None
                    pipeline_features[x, y, i] = f

        return {
            "pipeline_features": pipeline_features,   # (40, 7, S)
            "schedule_features": schedule_features,    # (39, S)
            "runtime_ms": runtime_ms,
            "pipeline_id": pipeline_id,
            "schedule_id": schedule_id,
            "num_stages": num_stages,
        }

    @staticmethod
    def parse_schedule_features(path: str) -> Optional[np.ndarray]:
        """Schedule features (HEAD2_W, num_stages) of a .featurization (a .sample without trailer); None if invalid."""
        try:
            raw = np.fromfile(path, dtype=np.float32)
        except OSError:
            return None

        num_floats = len(raw)
        if num_floats == 0 or num_floats % FEATURES_PER_STAGE != 0:
            logging.debug(
                f"Not a whole number of stages (num_floats={num_floats}): {path}"
            )
            return None

        num_stages = num_floats // FEATURES_PER_STAGE
        schedule_features = np.zeros((HEAD2_W, num_stages), dtype=np.float32)

        for i in range(num_stages):
            sf = raw[i * FEATURES_PER_STAGE: i * FEATURES_PER_STAGE + HEAD2_W]
            if np.any(sf < 0) or np.any(np.isnan(sf)):
                logging.debug(f"Invalid schedule feature in stage {i}: {path}")
                return None
            schedule_features[:, i] = sf

        return schedule_features

    @staticmethod
    def parse_pipeline_features_only(path: str) -> Optional[Dict[str, Any]]:
        """HL_PIPELINE_FEATURES_ONLY output: 287 floats a stage, the first 7 (types_in_use) dropped; None if invalid."""
        try:
            raw = np.fromfile(path, dtype=np.float32)
        except OSError:
            return None

        num_floats = len(raw)
        if num_floats == 0:
            return None

        remainder = num_floats % PIPELINE_FEATURES_PER_STAGE
        has_trailer = (remainder == 3)
        if not has_trailer and remainder != 0:
            logging.debug(
                f"Truncated pipeline-features file "
                f"(num_floats={num_floats}, remainder={remainder}): {path}"
            )
            return None

        num_features = num_floats - 3 if has_trailer else num_floats
        num_stages = num_features // PIPELINE_FEATURES_PER_STAGE

        runtime_ms: Optional[float] = None
        pipeline_id: Optional[int] = None
        schedule_id: Optional[int] = None
        if has_trailer:
            runtime_ms = float(raw[num_features])
            if runtime_ms > MAX_RUNTIME_MS:
                logging.debug(f"Implausible runtime {runtime_ms:.1f} ms: {path}")
                return None
            pipeline_id = struct.unpack('<i', struct.pack('<f', raw[num_features + 1]))[0]
            schedule_id = struct.unpack('<i', struct.pack('<f', raw[num_features + 2]))[0]

        pipeline_features = np.zeros((HEAD1_W, HEAD1_H, num_stages), dtype=np.float32)

        for i in range(num_stages):
            base = i * PIPELINE_FEATURES_PER_STAGE
            for x in range(HEAD1_W):
                for y in range(HEAD1_H):
                    idx = base + (x + 1) * HEAD1_H + y
                    f = raw[idx]
                    if f < 0 or math.isnan(f):
                        logging.debug(
                            f"Negative/NaN pipeline feature x={x} y={y} stage={i}: {path}"
                        )
                        return None
                    pipeline_features[x, y, i] = f

        return {
            "pipeline_features": pipeline_features,   # (40, 7, S)
            "schedule_features": np.zeros((39, num_stages), dtype=np.float32),
            "num_stages": num_stages,
            "runtime_ms": runtime_ms,
            "pipeline_id": pipeline_id,
            "schedule_id": schedule_id,
        }        

    @staticmethod
    def parse_batch(batch_dir: str) -> List[Dict[str, Any]]:
        """Every .sample and .pipelinefeats file under batch_dir, parsed; invalid files are left out."""
        samples = []
        for root, _, files in os.walk(batch_dir):
            for fname in files:
                if fname.endswith(".sample"):
                    parsed = HalideSampleParser.parse(os.path.join(root, fname))
                    if parsed is not None:
                        samples.append(parsed)
                elif fname.endswith(".pipelinefeats"):
                    parsed = HalideSampleParser.parse_pipeline_features_only(os.path.join(root, fname))
                    if parsed is not None:
                        samples.append(parsed)
        return samples
