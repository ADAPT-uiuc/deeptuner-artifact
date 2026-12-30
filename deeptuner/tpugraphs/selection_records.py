"""Per-round selections as row indices into each training NPZ, tied to the dataset by a manifest of file hashes."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


MANIFEST = "selection_manifest.json"


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def program_manifest(programs):
    return [
        {
            "filename": program["filename"],
            "n_configs": int(program["n_configs"]),
            "sha256": _file_hash(program["filepath"]),
        }
        for program in programs
    ]


class SelectionRecorder:
    def __init__(self, run_dir, programs):
        self.directory = Path(run_dir) / "selections"
        self.directory.mkdir(parents=True, exist_ok=True)
        manifest = {"version": 1, "programs": program_manifest(programs)}
        path = self.directory / MANIFEST
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise ValueError(f"Selection manifest disagrees with training data: {path}")
        else:
            with tempfile.NamedTemporaryFile(
                mode="w", dir=self.directory, suffix=".tmp", delete=False
            ) as stream:
                temp_path = stream.name
                json.dump(manifest, stream, indent=2)
            os.replace(temp_path, path)
        self.programs = programs

    def record(self, epoch, selected):
        offsets = [0]
        chunks = []
        for i, program in enumerate(self.programs):
            values = selected[i].detach().cpu().numpy().astype(np.int32)
            if np.any(values < 0) or np.any(values >= program["n_configs"]):
                raise ValueError(f"Invalid selection for {program['filename']} at epoch {epoch}")
            chunks.append(values)
            offsets.append(offsets[-1] + len(values))
        indices = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int32)
        destination = self.directory / f"epoch_{epoch:04d}.npz"
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as stream:
            temp_path = stream.name
            np.savez_compressed(stream, offsets=np.asarray(offsets, dtype=np.int64), indices=indices)
        os.replace(temp_path, destination)


def load_recorded_union(source_run):
    """Return the recorded program manifest and per-program sorted unions."""
    source_run = Path(source_run)
    directory = source_run / "selections"
    manifest_path = directory / MANIFEST
    stats_path = source_run / "al_run_stats.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"No exact selection records in {source_run}. Older logs, stats, and "
            "checkpoints contain counts but not selected config IDs."
        )
    if not stats_path.is_file():
        raise ValueError(f"Source run has no completion statistics: {stats_path}")
    stats = json.loads(stats_path.read_text())
    if stats.get("completion_reason") in ("oom", "cuda_error"):
        raise ValueError(f"Source run ended with {stats['completion_reason']}")
    rounds = int(stats.get("epochs_completed", 0))
    if rounds <= 0:
        raise ValueError("Source run has no completed selection rounds")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("programs"), list):
        raise ValueError(f"Unsupported selection manifest: {manifest_path}")
    programs = manifest["programs"]

    unions = [set() for _ in programs]
    for epoch in range(rounds):
        path = directory / f"epoch_{epoch:04d}.npz"
        if not path.is_file():
            raise ValueError(f"Missing selection round {epoch}: {path}")
        with np.load(path, allow_pickle=False) as record:
            offsets = record["offsets"]
            indices = record["indices"]
        if (len(offsets) != len(programs) + 1 or offsets[0] != 0
                or offsets[-1] != len(indices) or np.any(np.diff(offsets) < 0)):
            raise ValueError(f"Invalid selection offsets: {path}")
        for i, program in enumerate(programs):
            values = indices[offsets[i]:offsets[i + 1]]
            if np.any(values < 0) or np.any(values >= program["n_configs"]):
                raise ValueError(f"Out-of-range config index for {program['filename']}: {path}")
            unions[i].update(map(int, values))
    return programs, [np.asarray(sorted(values), dtype=np.int64) for values in unions]


def load_selection_union(source_run, programs):
    """Return selections after checking the current training data matches."""
    recorded_programs, arrays = load_recorded_union(source_run)
    if recorded_programs != program_manifest(programs):
        raise ValueError("Training NPZ files differ from the recorded selection dataset")
    return arrays


def selection_overlap_from_unions(active_record, baseline_record):
    """Micro Jaccard overlap of unique (program, config-index) pairs."""
    active_programs, active = active_record
    baseline_programs, baseline = baseline_record
    if active_programs != baseline_programs:
        raise ValueError("Active and random runs used different training datasets")
    shared = sum(
        len(np.intersect1d(left, right, assume_unique=True))
        for left, right in zip(active, baseline)
    )
    active_count = sum(map(len, active))
    baseline_count = sum(map(len, baseline))
    union_count = active_count + baseline_count - shared
    return shared / union_count if union_count else float("nan")


def selection_overlap(active_run, baseline_run):
    """Load two completed runs and calculate their full-run overlap."""
    return selection_overlap_from_unions(
        load_recorded_union(active_run), load_recorded_union(baseline_run)
    )


def save_selection_union(run_dir, programs, arrays):
    """Save the fixed pool with filenames and offsets for direct inspection."""
    if len(programs) != len(arrays):
        raise ValueError("Program and selection counts differ")
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(values) for values in arrays])
    indices = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int64)
    filenames = np.asarray([program["filename"] for program in programs])
    destination = Path(run_dir) / "selection_union.npz"
    with tempfile.NamedTemporaryFile(dir=run_dir, suffix=".npz", delete=False) as stream:
        temp_path = stream.name
        np.savez_compressed(stream, filenames=filenames, offsets=offsets, indices=indices)
    os.replace(temp_path, destination)
