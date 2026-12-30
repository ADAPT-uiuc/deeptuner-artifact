"""The rank metrics' fixed pool, drawn per input from the pool's seed and the input's name, and its document."""
from __future__ import annotations

import hashlib
import json
import os
import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

Pool = Union[Sequence[str], Sequence[Sequence[str]]]


def input_seed(seed: int, name: str) -> int:
    """The generator seed for one input: from the pool's seed and the input's name only."""
    return int.from_bytes(hashlib.sha256(f"{int(seed)}\0{name}".encode()).digest()[:8], "big")


def draw_one(space: Sequence[str], rows: int, cols: int, screen: Callable[[str, int, int], Optional[str]],
             n: int, rng: random.Random) -> List[str]:
    """n distinct configurations that pass screen for the input's shape, in uniform random order; raises if fewer do."""
    size = len(space)
    tried: set = set()
    out: List[str] = []
    while len(out) < n and len(tried) < size:
        i = rng.randrange(size)
        if i in tried:
            if len(tried) > size // 2:
                rest = [j for j in range(size) if j not in tried]
                rng.shuffle(rest)
                for j in rest:
                    tried.add(j)
                    if screen(space[j], rows, cols) is None:
                        out.append(space[j])
                        if len(out) == n:
                            break
                break
            continue
        tried.add(i)
        if screen(space[i], rows, cols) is None:
            out.append(space[i])
    if len(out) < n:
        raise ValueError(f"only {len(out)} of the space's {size} configurations pass the filter for a "
                         f"{rows} x {cols} input; the pool wants {n}")
    return out


def draw(space: Sequence[str], shapes: Mapping[str, Tuple[int, int]],
         screen: Callable[[str, int, int], Optional[str]], n: int, seed: int) -> Dict[str, List[str]]:
    """Each input's pool, in the order `shapes` lists the inputs."""
    if n < 1:
        raise ValueError(f"a pool needs n >= 1, not {n}")
    if len(set(space)) != len(space):
        raise ValueError("the space lists a configuration twice")
    return {m: draw_one(space, rows, cols, screen, n, random.Random(input_seed(seed, m)))
            for m, (rows, cols) in shapes.items()}


def document(system: str, program: str, seed: int, n: int, space_file: str, space_sha256: str,
             pools: Mapping[str, List[str]], screen_name: str) -> Dict[str, Any]:
    return {"kind": "f6-pool", "version": 1, "system": system, "program": program, "seed": int(seed),
            "n": int(n), "space_file": space_file, "space_sha256": space_sha256, "screen": screen_name,
            "inputs": list(pools), "pools": {m: list(p) for m, p in pools.items()}}


def doc_sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write(doc: Mapping[str, Any], path: str) -> str:
    """Write the document atomically; returns its sha256."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, sort_keys=True, indent=1)
    os.replace(tmp, path)
    return doc_sha256(doc)


def read(path: str) -> Tuple[Dict[str, Any], str]:
    """(document, its sha256), after checking it is a pool document whose pools are what it says."""
    with open(path) as f:
        doc = json.load(f)
    if doc.get("kind") != "f6-pool" or doc.get("version") != 1:
        raise ValueError(f"{path} is not a version-1 F6 pool document")
    pools, n, inputs = doc.get("pools") or {}, doc.get("n"), doc.get("inputs") or []
    if len(set(inputs)) != len(inputs) or set(pools) != set(inputs):
        raise ValueError(f"{path}: its inputs and its pools disagree")
    for m, p in pools.items():
        if len(p) != n or len(set(p)) != n:
            raise ValueError(f"{path}: {m}'s pool has {len(p)} entries ({len(set(p))} distinct), not {n}")
    return doc, doc_sha256(doc)


def pool_sha256(pool: Pool) -> str:
    """The hash an F6 eval records for its pool: one list shared by every input, or one list per input."""
    if pool and not isinstance(pool[0], str):
        return hashlib.sha256(json.dumps([list(p) for p in pool], separators=(",", ":")).encode()).hexdigest()
    return hashlib.sha256("\n".join(pool).encode()).hexdigest()
