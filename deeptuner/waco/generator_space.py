"""The space of WACO's schedule generators (which drew the training corpora, 100 schedules per matrix), and draws."""
from __future__ import annotations

import itertools
import math
import random
from functools import lru_cache
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

PROGRAMS = ("spmm", "sddmm")
LEVELS = ("i1", "i0", "k1", "k0", "j1", "j0")
FIXED_ORDER = ("i1", "k1", "j1", "i0", "k0", "j0")
NCHUNK = 9                     # chunk 2^c, c in range(9)
NDENSE = 8                     # SpMM's jsplit 2^d, d in range(8)
MAX_EXP = 26
THREAD_FIELD = 64
FIXED_SHARE = 32 / 100
PARIDX = {"spmm": ("i1",), "sddmm": ("i1", "j1")}

Attr = Tuple[Tuple[str, ...], Tuple[int, int, int, int], int, str]   # (order, flags, d, paridx)


def _program(program: str) -> str:
    p = str(program).lower()
    if p not in PROGRAMS:
        raise ValueError(f"generator space: no rules for program {program!r}; known: {list(PROGRAMS)}")
    return p


def order_ok(program: str, order: Sequence[str], d: int) -> bool:
    """The random part's order filter."""
    ix = {v: n for n, v in enumerate(order)}
    if _program(program) == "spmm":
        lastj = (ix["j1"] == 4 and ix["j0"] == 5) if (1 << d) < 8 else ix["j0"] == 5
        return ix["i1"] < ix["i0"] and ix["k1"] < ix["k0"] and ix["j1"] < ix["j0"] and lastj and ix["j1"] > ix["i1"]
    return ix["i1"] < ix["i0"] and ix["j1"] < ix["j0"]


def dense_exponents(program: str) -> range:
    return range(NDENSE) if _program(program) == "spmm" else range(1)


@lru_cache(maxsize=None)
def orders(program: str, d: int) -> Tuple[Tuple[str, ...], ...]:
    """The orders the random part may draw for dense-split exponent d, in permutation order."""
    return tuple(p for p in itertools.permutations(LEVELS) if order_ok(program, p, d))


@lru_cache(maxsize=None)
def attributes(program: str) -> FrozenSet[Attr]:
    """Every attribute combination of either part."""
    program = _program(program)
    out: Set[Attr] = set()
    for d in dense_exponents(program):
        for i1f in (0, 1):
            out.add((FIXED_ORDER, (i1f, 1, 0, 1), d, "i1"))
        for p in orders(program, d):
            for f in itertools.product((0, 1), repeat=4):
                for par in PARIDX[program]:
                    out.add((p, f, d, par))
    return frozenset(out)


def split_range(dim: int) -> range:
    """The split exponents drawn for a dimension of size `dim`."""
    return range(int(math.log2(dim)) if dim > 1 else 1)


def _exp(v: Any) -> Optional[int]:
    """log2 of a positive power of two, else None."""
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0 or v & (v - 1):
        return None
    return v.bit_length() - 1


def address_keys(program: str) -> Tuple[str, str]:
    """The assignment keys of the row split and the second sparse split."""
    return ("isplit", "ksplit") if _program(program) == "spmm" else ("isplit", "jsplit")


def check(program: str, a: Mapping[str, Any], shape: Optional[Tuple[int, int]] = None) -> Optional[str]:
    """Why `a` is not a generator schedule, or None; with `shape` it must also lie in that matrix's ranges."""
    program = _program(program)
    ka, kb = address_keys(program)
    ea, eb, ec = _exp(a.get(ka)), _exp(a.get(kb)), _exp(a.get("pchunk"))
    if ea is None or eb is None:
        return f"{ka} {a.get(ka)!r} or {kb} {a.get(kb)!r} is not a positive power of two"
    if ea >= MAX_EXP or eb >= MAX_EXP:
        return f"a split exponent is {max(ea, eb)}; at most {MAX_EXP - 1}"
    if ec is None or ec >= NCHUNK:
        return f"chunk {a.get('pchunk')!r} is not 2^c with c < {NCHUNK}"
    if a.get("pnum") != THREAD_FIELD:
        return f"thread field {a.get('pnum')!r}; the generators write {THREAD_FIELD}"
    if program == "spmm":
        d = _exp(a.get("jsplit"))
        if d is None or d >= NDENSE:
            return f"jsplit {a.get('jsplit')!r} is not 2^d with d < {NDENSE}"
    else:
        if a.get("ksplit") != 1:
            return f"ksplit {a.get('ksplit')!r}; the generator writes 1"
        d = 0
    attr = (tuple(a.get("r") or ()), tuple(a.get("f") or ()), d, a.get("pidx"))
    if attr not in attributes(program):
        return "order, formats and paridx are not a combination either part draws"
    if shape is not None:
        rows, cols = shape
        if ea not in split_range(rows):
            return f"{ka} 2^{ea} is outside the matrix's range (rows {rows}: 2^0..2^{split_range(rows)[-1]})"
        if eb not in split_range(cols):
            return f"{kb} 2^{eb} is outside the matrix's range (cols {cols}: 2^0..2^{split_range(cols)[-1]})"
    return None


def draw(program: str, rows: int, cols: int, rng: random.Random) -> Dict[str, Any]:
    """One schedule for a rows x cols matrix, as an assignment."""
    program = _program(program)
    fixed = rng.random() < FIXED_SHARE
    a = rng.choice(split_range(rows))
    b = rng.choice(split_range(cols))
    d = rng.choice(dense_exponents(program))
    if fixed:
        order, flags, par = FIXED_ORDER, (rng.choice((0, 1)), 1, 0, 1), "i1"
    else:
        order = rng.choice(orders(program, d))
        flags = tuple(rng.choice((0, 1)) for _ in range(4))
        par = rng.choice(PARIDX[program])
    c = rng.choice(range(NCHUNK))
    out = {"isplit": 1 << a, "r": list(order), "f": list(flags), "pidx": par, "pnum": THREAD_FIELD,
           "pchunk": 1 << c}
    if program == "spmm":
        out.update(ksplit=1 << b, jsplit=1 << d)
    else:
        out.update(jsplit=1 << b, ksplit=1)
    return out


def draw_lines(program: str, rows: int, cols: int, n: int, rng: random.Random, encode,
               exclude: Iterable[str] = (), max_attempts: Optional[int] = None) -> List[str]:
    """Up to n distinct schedule lines for one matrix, none in `exclude`; stops after max_attempts draws."""
    seen = set(exclude)
    out: List[str] = []
    limit = max_attempts if max_attempts is not None else max(2000, 50 * n)
    attempts = 0
    while len(out) < n and attempts < limit:
        attempts += 1
        s = encode(draw(program, rows, cols, rng))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def pool_lines(program: str, shapes: Sequence[Tuple[str, int, int]], n: int, seed: int, encode,
               exclude: Iterable[str] = ()) -> Tuple[List[str], Dict[str, Any]]:
    """n distinct lines over many matrices, round-robin in a seeded shuffled order, each on its own seeded stream."""
    if n < 0:
        raise ValueError(f"pool_lines: n = {n}")
    if not shapes and n:
        raise ValueError("pool_lines: no matrices to draw for")
    order = list(shapes)
    random.Random(seed).shuffle(order)
    streams = {name: random.Random(f"{seed}:{name}") for name, _, _ in order}
    seen = set(exclude)
    out: List[str] = []
    per: Dict[str, int] = {}
    idle = 0
    i = 0
    while len(out) < n:
        name, rows, cols = order[i % len(order)]
        i += 1
        s = encode(draw(program, rows, cols, streams[name]))
        if s in seen:
            idle += 1
            if idle > max(10000, 20 * n):
                raise ValueError(f"pool_lines: {len(out)} new distinct schedules of the {n} needed after "
                                 f"{idle} repeated draws")
            continue
        idle = 0
        seen.add(s)
        out.append(s)
        per[name] = per.get(name, 0) + 1
    return out, {"drawn_by": "round-robin over a seeded shuffle of the matrices", "matrices": len(order),
                 "seed": seed, "per_matrix_max": max(per.values()) if per else 0,
                 "matrices_drawn": len(per)}
