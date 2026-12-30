"""Program embedders (model, features, config, mixed: one row a program) and stage embedders (a matrix a program)."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

import torch

from .base import CandidateSelector
from ..sample_info import SampleInfo
from ..spaces import Program

_log = logging.getLogger(__name__)

_QUANTILES = (0.0, 0.25, 0.5, 0.75, 1.0)

_NUM_STAGE_TYPES = 17

_NUM_BOUNDARY = 5

CONFIG_EMBED_DIM = 2 * _NUM_STAGE_TYPES + 8 + _NUM_BOUNDARY + 1   # 48


def embed_from_model(vecs: List[torch.Tensor], info: SampleInfo,
                     programs: List[Program]) -> torch.Tensor:
    """The cost model's program-only prefix; its 8 head1 channels correlate at |r| > 0.998, about one direction."""
    del programs
    return CandidateSelector.embed_features(vecs, info.model)


def stage_features(vec: torch.Tensor) -> torch.Tensor:
    """One log1p'd row per stage (counts span orders of magnitude), not standardized: (S, 40, 7) -> (S, 280)."""
    return torch.log1p(vec.float()).reshape(vec.shape[0], -1)


def embed_from_features(vecs: List[torch.Tensor], info: SampleInfo,
                        programs: List[Program]) -> torch.Tensor:
    """Quantiles over stages of the log1p'd features, plus the length: (len(vecs), 5 * 40 * 7 + 1) for Halide."""
    del info, programs

    if not vecs:
        return torch.empty(0, 0)

    quantiles = torch.tensor(_QUANTILES)
    rows: List[torch.Tensor] = []
    for vec in vecs:
        x = stage_features(vec)                                    # (S, F)
        summary = torch.quantile(x, quantiles, dim=0).reshape(-1)  # (5F,)
        length = torch.log1p(torch.tensor([float(vec.shape[0])]))
        rows.append(torch.cat([summary, length]))

    return torch.stack(rows)


def _parse_config(config: List[int]) -> Tuple[int, List[Tuple[int, int, int]]]:
    """(boundary, [(op_idx, i1, i2)]) from the length-prefixed chunks of a serialized RNG spec; raises ValueError."""
    if not config:
        raise ValueError("empty program config: no boundary chunk")

    offset = 0
    count = config[offset]
    offset += 1
    if count < 1 or offset + count > len(config):
        raise ValueError(
            f"program config: boundary chunk at offset 0 claims {count} "
            f"values but only {len(config) - offset} remain"
        )
    boundary = config[offset]
    offset += count

    stages: List[Tuple[int, int, int]] = []
    while offset < len(config):
        start = offset
        count = config[offset]
        offset += 1
        if count < 1 or offset + count > len(config):
            raise ValueError(
                f"program config: stage chunk at offset {start} claims "
                f"{count} values but only {len(config) - offset} remain"
            )
        chunk = config[offset:offset + count]
        offset += count

        position = len(stages)
        if position == 0:
            stages.append((chunk[0], 0, 0))
            continue
        if count < 3:
            raise ValueError(
                f"program config: stage chunk at offset {start} has {count} "
                f"values, too few for the i2/i1/op_idx it must start with"
            )
        i2, i1, op_idx = chunk[0], chunk[1], chunk[2]
        stages.append((op_idx, i1 % position, i2 % position))

    if not stages:
        raise ValueError("program config: boundary chunk but no stages")

    return boundary, stages


def embed_from_config(vecs: List[torch.Tensor], info: SampleInfo,
                      programs: List[Program]) -> torch.Tensor:
    """CONFIG_EMBED_DIM-wide rows from the RNG spec: sqrt operator mix (L2 = Hellinger), presence, wiring, scale."""
    del vecs, info

    if not programs:
        return torch.empty(0, 0)

    rows: List[torch.Tensor] = []
    for program in programs:
        boundary, stages = _parse_config(program.config)
        num_stages = len(stages)

        histogram = torch.zeros(_NUM_STAGE_TYPES)
        for op_idx, _, _ in stages:
            histogram[op_idx % _NUM_STAGE_TYPES] += 1.0

        fanout = torch.zeros(num_stages)
        depth = torch.zeros(num_stages)
        for position, (_, i1, i2) in enumerate(stages):
            if position == 0:
                continue
            fanout[i1] += 1.0
            depth[position] = 1.0 + depth[i1]
            if i2 != i1:
                fanout[i2] += 1.0
                depth[position] = max(depth[position], 1.0 + depth[i2])

        skip = torch.tensor([float(position - i1)
                             for position, (_, i1, _) in enumerate(stages)])
        binary = torch.tensor([1.0 if i1 != i2 else 0.0
                               for _, i1, i2 in stages])

        wiring = torch.stack([
            torch.log1p(skip.mean()),
            torch.log1p(skip.std(unbiased=False)),
            (skip == 1).float().mean(),      # chain-adjacency; a pure chain is 1
            binary.mean(),                   # how often the DAG merges
            (fanout == 0).float().mean(),    # stages nothing consumes
            torch.log1p(fanout.max()),
            torch.log1p(fanout.std(unbiased=False)),
            depth.max() / max(num_stages, 1),
        ])

        row = torch.cat([
            torch.sqrt(histogram / max(num_stages, 1)),
            (histogram > 0).float(),
            wiring,
            torch.eye(_NUM_BOUNDARY)[boundary % _NUM_BOUNDARY],
            torch.log1p(torch.tensor([float(num_stages)])),
        ])
        assert row.numel() == CONFIG_EMBED_DIM, (
            f"config embedding is {row.numel()} wide, "
            f"CONFIG_EMBED_DIM says {CONFIG_EMBED_DIM}"
        )
        rows.append(row)

    return torch.stack(rows)


def embed_mixed(vecs: List[torch.Tensor], info: SampleInfo,
                programs: List[Program]) -> torch.Tensor:
    """`features` and `config` side by side, features first: the order mixed_blocks() relies on."""
    features = embed_from_features(vecs, info, programs)
    config = embed_from_config(vecs, info, programs)

    if features.numel() == 0:
        return config
    if config.numel() == 0:
        return features
    if features.shape[0] != config.shape[0]:
        raise ValueError(
            f"mixed embedding: {features.shape[0]} featurizations but "
            f"{config.shape[0]} programs; they must be in step"
        )
    return torch.cat([features, config], dim=1)


def mixed_blocks(width: int) -> List[slice]:
    """[features | config] slices of an embed_mixed row: framed together, features would take 75% of the distance."""
    if width <= CONFIG_EMBED_DIM:
        raise ValueError(
            f"mixed embedding is {width} wide, which leaves nothing for the "
            f"features block once the {CONFIG_EMBED_DIM}-wide config block is "
            f"taken; was this row produced by embed_mixed?"
        )
    return [slice(0, width - CONFIG_EMBED_DIM),
            slice(width - CONFIG_EMBED_DIM, width)]


def _pooled_frame(mats: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mean and std over every stage of every program; a std near zero is held at 1, so that dimension drops out."""
    every_stage = torch.cat(mats, dim=0).double()
    mean = every_stage.mean(dim=0)
    std = every_stage.std(dim=0)
    return mean, torch.where(std > 1e-8, std, torch.ones_like(std))


def embed_stages_raw(vecs: List[torch.Tensor], info: SampleInfo,
                     programs: List[Program]) -> List[torch.Tensor]:
    """Each program's stages, log1p'd and standardized in one pooled frame: (num_stages, 280) tensors, in step."""
    del info, programs

    if not vecs:
        return []

    mats = [stage_features(vec) for vec in vecs]
    mean, std = _pooled_frame(mats)
    return [((m.double() - mean) / std).float() for m in mats]


def embed_stages_pca(vecs: List[torch.Tensor], info: SampleInfo,
                     programs: List[Program]) -> List[torch.Tensor]:
    """`raw` rotated onto principal directions at unit spread; keeps `info.stage_pca_variance` (default 0.99)."""
    del programs

    if not vecs:
        return []

    var_keep = float(getattr(info, "stage_pca_variance", 0.99))

    mats = [stage_features(vec) for vec in vecs]
    mean, std = _pooled_frame(mats)
    z = (torch.cat(mats, dim=0).double() - mean) / std

    _, singular, vh = torch.linalg.svd(z, full_matrices=False)
    variance = singular ** 2 / max(z.shape[0] - 1, 1)
    total = variance.sum().clamp(min=1e-12)
    keep = int(torch.searchsorted(
        torch.cumsum(variance / total, dim=0),
        torch.tensor(var_keep, dtype=variance.dtype)).item()) + 1
    keep = max(1, min(keep, int((variance > 1e-10).sum())))

    components = vh[:keep]
    scale = 1.0 / torch.sqrt(variance[:keep].clamp(min=1e-10))

    _log.info("stage PCA: %d of %d dimensions carry %.0f%% of the variance "
              "across %d pooled stages",
              keep, z.shape[1], 100 * var_keep, z.shape[0])

    return [((((m.double() - mean) / std) @ components.T) * scale).float()
            for m in mats]


STAGE_EMBEDDERS: Dict[
    str, Callable[[List[torch.Tensor], Any, List[Program]], List[torch.Tensor]]
] = {
    "pca": embed_stages_pca,
    "raw": embed_stages_raw,
}


def make_stage_embedder(name: str):
    try:
        return STAGE_EMBEDDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown stage embedder {name!r}; "
            f"known: {sorted(STAGE_EMBEDDERS)}"
        ) from None


#: Name -> program embedder, as a config names it.
PROGRAM_EMBEDDERS: Dict[
    str, Callable[[List[torch.Tensor], Any, List[Program]], torch.Tensor]
] = {
    "features": embed_from_features,
    "model": embed_from_model,
    "config": embed_from_config,
    "mixed": embed_mixed,
}


def make_program_embedder(name: str):
    """The embedder named `name`; checked at the first select(), since the name arrives on a per-round SampleInfo."""
    try:
        return PROGRAM_EMBEDDERS[name]
    except KeyError:
        raise ValueError(
            f"unknown program embedder {name!r}; "
            f"known: {sorted(PROGRAM_EMBEDDERS)}"
        ) from None
