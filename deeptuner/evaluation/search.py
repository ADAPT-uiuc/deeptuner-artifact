"""Matched search at evaluation time (testing.search): the pool, the search and its settings stated in the config."""
from __future__ import annotations

import hashlib
import random
import sqlite3
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..utils.config import ConfigError

MODES = ("hnsw", "exact")
POOLS = ("measured", "space")
FILLS = ("uniform", "generator", "none")
KEYS = ("mode", "pool", "pool_size", "fill", "seed", "M", "ef_construction", "ef", "k", "slow", "screen")
SLOW = ("budget", "skip")
SCREENS = ("none",)
HNSW_KEYS = ("M", "ef_construction", "ef")


def _int(spec: Mapping[str, Any], key: str, lo: int, null: bool = False) -> Optional[int]:
    v = spec.get(key)
    if v is None and null:
        return None
    if not isinstance(v, int) or isinstance(v, bool) or v < lo:
        raise ConfigError(f"testing.search.{key} = {v!r}; expected an integer >= {lo}" + (" or null" if null else ""))
    return v


def check_spec(spec: Any) -> Dict[str, Any]:
    """The `testing.search` block, checked: every key it needs, none it does not know."""
    if not isinstance(spec, dict):
        raise ConfigError(f"testing.search = {spec!r}; expected a mapping")
    unknown = sorted(set(spec) - set(KEYS))
    if unknown:
        raise ConfigError(f"testing.search: unknown key(s) {unknown}; known: {', '.join(KEYS)}")
    mode, pool = spec.get("mode"), spec.get("pool")
    if mode not in MODES:
        raise ConfigError(f"testing.search.mode = {mode!r}; expected one of {list(MODES)}")
    if pool not in POOLS:
        raise ConfigError(f"testing.search.pool = {pool!r}; expected one of {list(POOLS)}")
    out: Dict[str, Any] = {"mode": mode, "pool": pool, "k": _int(spec, "k", 1), "seed": _int(spec, "seed", 0)}
    slow = spec.get("slow", "budget")
    if slow not in SLOW:
        raise ConfigError(f"testing.search.slow = {slow!r}; expected one of {list(SLOW)}")
    out["slow"] = slow
    screen = spec.get("screen", "none")
    if screen not in SCREENS:
        raise ConfigError(f"testing.search.screen = {screen!r}: the shape screen is gone (a pick is sent to the "
                          f"driver whatever its splits, and one that cannot run is a measured failure); "
                          f"expected one of {list(SCREENS)}")
    out["screen"] = screen
    if pool == "measured":
        out["pool_size"] = _int(spec, "pool_size", 1)
        if spec.get("fill") not in FILLS:
            raise ConfigError(f"testing.search.fill = {spec.get('fill')!r}; expected one of {list(FILLS)} "
                              f"with pool: measured")
        out["fill"] = spec["fill"]
    else:
        if "pool_size" not in spec:
            raise ConfigError("testing.search.pool_size: required (null for the whole space)")
        out["pool_size"] = _int(spec, "pool_size", 1, null=True)
        if "fill" in spec:
            raise ConfigError("testing.search.fill: only with pool: measured")
    if mode == "hnsw":
        for key in HNSW_KEYS:
            out[key] = _int(spec, key, 1)
        if out["ef"] < out["k"]:
            raise ConfigError(f"testing.search.ef = {out['ef']} is below k = {out['k']}")
    else:
        given = sorted(set(HNSW_KEYS) & set(spec))
        if given:
            raise ConfigError(f"testing.search: {given} apply to mode hnsw, not exact")
    return out


def measured_schedules(session_db_path: str) -> Tuple[List[str], Dict[str, int]]:
    """The distinct timed schedules of a run's session DB, training rows first, in first-had order; and the counts."""
    seen: Set[str] = set()
    out: List[str] = []
    counts: Dict[str, int] = {}
    with sqlite3.connect(f"file:{session_db_path}?mode=ro", uri=True) as conn:
        for table in ("training_samples", "val_samples"):
            rows = conn.execute(f"SELECT schedule FROM {table} ORDER BY rowid").fetchall()
            counts[f"{table}_rows"] = len(rows)
            new = 0
            for (s,) in rows:
                if s not in seen:
                    seen.add(s)
                    out.append(s)
                    new += 1
            counts[f"{table}_new"] = new
    counts["distinct"] = len(out)
    return out, counts


def unique_lines(lines: Sequence[str]) -> List[str]:
    """Non-empty stripped lines, the first of each repeat kept, in order."""
    seen: Set[str] = set()
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def subsample(items: Sequence[str], n: int, rng: random.Random) -> List[str]:
    """A uniform sample of n of `items` without replacement, kept in their order."""
    keep = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in keep]


def measured_pool(measured: Sequence[str], size: int, fill: str, seed: int,
                  draw: Callable[[random.Random, int, Set[str]], List[str]]) -> Tuple[List[str], Dict[str, Any]]:
    """The measured set at `size`: filled by draw(rng, n, exclude) (n distinct others) or subsampled in order."""
    rng = random.Random(seed)
    measured = list(measured)
    if len(set(measured)) != len(measured):
        raise ValueError("measured_pool: the measured schedules repeat")
    comp: Dict[str, Any] = {"measured": len(measured), "size": size, "fill": fill, "seed": seed}
    if len(measured) >= size:
        pool = subsample(measured, size, rng) if len(measured) > size else measured
        comp.update(measured_used=len(pool), filled=0)
        return pool, comp
    need = size - len(measured) if fill in ("uniform", "generator") else 0
    extra = draw(rng, need, set(measured)) if need else []
    if len(extra) != need or len(set(extra)) != need or set(extra) & set(measured):
        raise ValueError(f"measured_pool: the space gave {len(extra)} new distinct schedules of the {need} needed")
    comp.update(measured_used=len(measured), filled=len(extra))
    return measured + extra, comp


def draw_from_lines(lines: Sequence[str]) -> Callable[[random.Random, int, Set[str]], List[str]]:
    """A `draw` over a space given as its lines (a space file): uniform without replacement."""
    space = unique_lines(lines)

    def draw(rng: random.Random, n: int, exclude: Set[str]) -> List[str]:
        rest = [s for s in space if s not in exclude]
        if n > len(rest):
            raise ValueError(f"the space has {len(rest)} schedules outside the measured set; {n} needed")
        return rng.sample(rest, n)
    return draw


def space_pool(lines: Sequence[str], size: Optional[int], seed: int) -> Tuple[List[str], Dict[str, Any]]:
    """`pool: space`: a seeded uniform sample of `size` of the space's distinct lines, or all of them."""
    space = unique_lines(lines)
    comp: Dict[str, Any] = {"space": len(space), "size": size, "seed": seed}
    if size is None or size >= len(space):
        return space, comp
    return subsample(space, size, random.Random(seed)), comp


def pool_sha256(pool: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(pool).encode()).hexdigest()


def exact_topk(scores: np.ndarray, k: int) -> List[int]:
    """Indices of the k lowest scores; ties keep the order given, NaN goes last."""
    s = np.asarray(scores, dtype=np.float64)
    s = np.where(np.isnan(s), np.inf, s)
    return [int(i) for i in np.argsort(s, kind="stable")[:k]]
