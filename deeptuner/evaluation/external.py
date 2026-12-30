"""External ranked lists, measured in the same pass as the model's picks, and their paired comparison."""
from __future__ import annotations

import hashlib
import itertools
import math
import os
import random
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from ..utils.config import ConfigError

CHECKS = ("space", "grammar")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_TOKEN = re.compile(r"^[A-Za-z0-9]+$")
_INDICES = {"i0", "i1", "j0", "j1", "k0", "k1"}
_PAR_INDICES = {"i", "i0", "i1", "j", "j0", "j1", "k", "k0", "k1"}
LABEL_PREFIX = "external:"


class ListRefused(ConfigError):
    """An external list holds a string the check refuses; nothing was measured."""

BANDS = (("<100K", 0, 1e5), ("100K-1M", 1e5, 1e6), (">=1M", 1e6, float("inf")))
SYNTHETIC = frozenset({"dense", "diag", "random", "random1", "random10", "random50", "random90",
                       "randomlarge01", "randomlarge1", "structure_4x4_4", "structure_4x4_4diag", "structure_4x4_8"})


def parse_spec(spec: str) -> Tuple[str, str]:
    """NAME=DIR -> (name, absolute dir)."""
    name, sep, directory = str(spec).partition("=")
    if not sep or not NAME.match(name) or not directory:
        raise ConfigError(f"--external {spec!r}: expected NAME=DIR with NAME of letters, digits, '.', '_', '-'")
    return name, os.path.abspath(directory)


def group_of(name: str) -> str:
    """The lists of one system's seeds share a group: NAME-s<seed> -> NAME."""
    return re.sub(r"-s\d+$", "", name)


def label_of(name: str) -> str:
    return LABEL_PREFIX + name


def _pow2(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0 and v & (v - 1) == 0


def check_line(space: Any, line: str, mode: str) -> Optional[str]:
    """Why `line` is no schedule of `space` under `mode` (`grammar`, or `space`: grammar plus is_valid), or None."""
    from ..spaces import Schedule
    if mode not in CHECKS:
        raise ConfigError(f"external check {mode!r}; expected one of {list(CHECKS)}")
    tokens = line.split()
    if not tokens or any(not _TOKEN.match(t) for t in tokens):
        return "not plain tokens"
    try:
        a = space.parse_schedule_string(line)
    except Exception as e:
        return f"unparsable: {e}"
    try:
        again = space.encode_line(a)
    except Exception as e:
        return f"cannot be written back: {e}"
    if again != " ".join(tokens) or again != line:
        return f"written back as {again!r}"
    if isinstance(a, dict) and "r" in a:
        splits = [a.get(k) for k in ("isplit", "jsplit", "ksplit") if k in a]
        if not all(_pow2(v) for v in splits):
            return f"a split is not a positive power of two: {splits}"
        if sorted(a["r"]) != sorted(_INDICES):
            return f"the loop order is not a permutation of {sorted(_INDICES)}: {a['r']}"
        if len(a.get("f", [])) != 4 or any(x not in (0, 1) for x in a["f"]):
            return f"format flags not 0/1: {a.get('f')}"
        if a.get("pidx") not in _PAR_INDICES:
            return f"parallel index {a.get('pidx')!r}"
        if not (isinstance(a.get("pnum"), int) and a["pnum"] > 0):
            return f"thread field {a.get('pnum')!r}"
        if not _pow2(a.get("pchunk")):
            return f"chunk {a.get('pchunk')!r} is not a positive power of two"
    if mode == "space" and not space.is_valid(Schedule(id=line, assignment=a)):
        return "outside the space's rules"
    return None


def read_lists(directory: str, listed: Sequence[str], k: int) -> Dict[str, Any]:
    """A directory of lists (<input>.txt, schedules by rank): first k strings, missing inputs, extra files, digests."""
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"external list directory {directory} does not exist")
    files = {fn[:-4]: fn for fn in os.listdir(directory) if fn.endswith(".txt") and not fn.startswith("_")}
    lists: Dict[str, List[str]] = {}
    lengths: Dict[str, int] = {}
    h = hashlib.sha256()
    for m in listed:
        if m not in files:
            continue
        with open(os.path.join(directory, files[m])) as f:
            text = f.read()
        h.update(m.encode() + b"\0" + text.encode() + b"\0")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        lengths[m] = len(lines)
        lists[m] = lines[:k]
    return {"lists": lists, "missing": [m for m in listed if m not in files],
            "not_listed": sorted(set(files) - set(listed)), "short": sorted(m for m, n in lengths.items() if n < k),
            "files": len(lists), "digest": h.hexdigest()}


def load(specs: Sequence[str], listed: Sequence[str], k: int, space: Any, mode: str = "space",
         space_lines: Optional[Set[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Every external list by name, read and checked; a refused string stops here."""
    if mode not in CHECKS:
        raise ConfigError(f"--external-check {mode!r}; expected one of {list(CHECKS)}")
    out: Dict[str, Dict[str, Any]] = {}
    refused: List[str] = []
    n_refused = 0
    for spec in specs:
        name, directory = parse_spec(spec)
        if name in out:
            raise ConfigError(f"--external {name} named twice")
        doc = read_lists(directory, listed, k)
        outside = not_in_file = 0
        for m, lines in doc["lists"].items():
            for rank, line in enumerate(lines):
                why = check_line(space, line, mode)
                if why is not None:
                    n_refused += 1
                    if len(refused) < 10:
                        refused.append(f"{name} {m} rank {rank + 1}: {line!r}: {why}")
                    continue
                if mode == "grammar" and check_line(space, line, "space") is not None:
                    outside += 1
                if space_lines is not None and line not in space_lines:
                    not_in_file += 1
        doc.update(name=name, dir=directory, group=group_of(name), label=label_of(name), check=mode,
                   strings=sum(len(v) for v in doc["lists"].values()), outside_space_rules=outside,
                   not_in_space_file=not_in_file if space_lines is not None else None)
        out[name] = doc
    if n_refused:
        raise ListRefused(f"external lists: {n_refused} string(s) refused under check {mode!r} (first "
                         f"{len(refused)}):\n  " + "\n  ".join(refused)
                         + ("\n(--external-check grammar accepts any line the driver reads; the space's rules "
                            "are then only counted)" if mode == "space" else ""))
    return out


def public(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """What a list's record keeps (everything but the lists themselves)."""
    return {k: v for k, v in doc.items() if k != "lists"}


def family(name: str) -> str:
    """A matrix's name family: digits folded, synthetic matrices one family."""
    if name in SYNTHETIC:
        return "<synthetic>"
    f = re.sub(r"\d+", "#", name.lower())
    return name.lower() if f.strip("#") == "" else f


def gm(v: Sequence[float]) -> float:
    return math.exp(sum(math.log(x) for x in v) / len(v))


_DRAWS: Dict[Tuple[int, int, int], np.ndarray] = {}


def _draws(n: int, boot: int, seed: int) -> np.ndarray:
    """The bootstrap's family draws: random.Random(seed).choices(keys, k=n), boot times; cached per (n, boot, seed)."""
    key = (n, boot, seed)
    if key not in _DRAWS:
        if len(_DRAWS) > 16:
            _DRAWS.clear()
        rng = random.Random(seed)
        idx = list(range(n))
        _DRAWS[key] = np.array([rng.choices(idx, k=n) for _ in range(boot)], dtype=np.int64)
    return _DRAWS[key]


def cluster_ci(ratio: Mapping[str, float], boot: int, seed: int = 0) -> Tuple[float, float, int]:
    """95% interval of the geomean ratio from resampling whole families: (lo, hi, families)."""
    fams: Dict[str, List[float]] = {}
    for m, r in ratio.items():
        fams.setdefault(family(m), []).append(math.log(r))
    keys = sorted(fams)
    sums = np.array([sum(fams[f]) for f in keys])
    counts = np.array([len(fams[f]) for f in keys], dtype=np.float64)
    d = _draws(len(keys), boot, seed)
    stats = np.sort(np.exp(sums[d].sum(axis=1) / counts[d].sum(axis=1)))
    return float(stats[int(0.025 * boot)]), float(stats[int(0.975 * boot) - 1]), len(keys)


def verdict(lo: float, hi: float, delta: float) -> str:
    return "beats" if lo > 1 else "comparable" if lo > 1 - delta else "worse" if hi < 1 - delta else "undecided"


def decide(base: Mapping[str, Mapping[str, Optional[float]]], model: Mapping[str, Mapping[str, Optional[float]]],
           nnz: Mapping[str, int], boot: int = 10000, bands: bool = True) -> Dict[str, Any]:
    """Paired comparison: geomean ratio of base over model (above 1 the model is faster), interval, verdict."""
    inputs = sorted(set.intersection(*[set(t) for t in list(base.values()) + list(model.values())]))
    usable = [m for m in inputs if all((t.get(m) or 0) > 0 for t in list(base.values()) + list(model.values()))]
    every = set.union(*[set(t) for t in list(base.values()) + list(model.values())])
    left_out = sorted(every - set(usable))
    if not usable:
        return {"N": 0, "left_out": left_out, "verdict": "undecided"}
    ratio = {m: gm([t[m] for t in base.values()]) / gm([t[m] for t in model.values()]) for m in usable}
    pairs = list(itertools.combinations(sorted(base), 2))
    spread = max((max(g, 1 / g) - 1 for g in (gm([base[x][m] / base[y][m] for m in usable]) for x, y in pairs)),
                 default=float("nan"))
    delta = max(0.02, spread) if pairs else 0.02
    lo, hi, nf = cluster_ci(ratio, boot)
    out = {"N": len(ratio), "families": nf, "ratio": gm(list(ratio.values())), "lo": lo, "hi": hi,
           "delta": delta, "spread": None if math.isnan(spread) else spread, "verdict": verdict(lo, hi, delta),
           "left_out": left_out, "bands": [], "alone": []}
    if bands:
        for bname, b0, b1 in BANDS:
            sub = {m: r for m, r in ratio.items() if b0 <= nnz[m] < b1}
            if len(sub) >= 5:
                slo, shi, snf = cluster_ci(sub, boot)
                out["bands"].append({"band": bname, "N": len(sub), "families": snf, "ratio": gm(list(sub.values())),
                                     "lo": slo, "hi": shi, "verdict": verdict(slo, shi, delta)})
        for ml, t in model.items():
            r1 = {m: gm([b[m] for b in base.values()]) / t[m] for m in usable}
            alo, ahi, _ = cluster_ci(r1, boot)
            out["alone"].append({"list": ml, "ratio": gm(list(r1.values())), "lo": alo, "hi": ahi})
    return out


def times_of(per_input: Mapping[str, Mapping[str, Any]], k: int) -> Dict[str, Optional[float]]:
    """{input: time of the top-k under the valid-pick rule (FixedCSR's when no pick is valid)}."""
    return {m: v["per_k"][k]["time_ms"] for m, v in per_input.items()}


def compare(valid: Mapping[str, Mapping[str, Mapping[str, Any]]], summaries: Mapping[str, Mapping[str, Any]],
            checkpoints: Sequence[str], externals: Mapping[str, Mapping[str, Any]], ks: Sequence[int],
            nnz: Mapping[str, int], boot: int = 10000) -> Dict[str, Any]:
    """One slow view: top-k per external list, geomean and decision per seed group, paired ratio per list."""
    groups: Dict[str, List[str]] = {}
    for name, doc in externals.items():
        groups.setdefault(doc["group"], []).append(name)
    lists = {}
    for name, doc in externals.items():
        s = summaries[doc["label"]]
        lists[name] = {"label": doc["label"], "group": doc["group"], "missing": len(doc["missing"]),
                       "per_k": {str(k): {key: s["per_k"][str(k)][key] for key in ("geomean", "n", "ci95", "fixedcsr")}
                                 for k in ks}}
    seed_gm = {g: {"lists": names, "per_k": {str(k): gm([summaries[externals[n]["label"]]["per_k"][str(k)]["geomean"]
                                                         for n in names]) for k in ks}}
               for g, names in groups.items()}
    decisions: Dict[str, Dict[str, Dict[str, Any]]] = {}
    paired: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for cp in checkpoints:
        decisions[cp], paired[cp] = {}, {}
        for k in ks:
            mt = {cp: times_of(valid[cp], k)}
            for g, names in groups.items():
                bt = {externals[n]["label"]: times_of(valid[externals[n]["label"]], k) for n in names}
                decisions[cp].setdefault(g, {})[str(k)] = decide(bt, mt, nnz, boot)
            for n in externals:
                d = decide({externals[n]["label"]: times_of(valid[externals[n]["label"]], k)}, mt, nnz, boot, bands=False)
                paired[cp].setdefault(n, {})[str(k)] = {key: d.get(key) for key in
                                                       ("N", "families", "ratio", "lo", "hi", "delta", "verdict", "left_out")}
    return {"lists": lists, "groups": seed_gm, "decisions": decisions, "paired": paired, "boot": boot,
            "rule": "family-cluster bootstrap 95%, delta = max(2%, the baseline's seed spread)"}


def compare_from_db(db_path: str, checkpoint_evals: Mapping[str, str], external_evals: Mapping[str, str],
                    nnz: Mapping[str, int], boot: int = 10000, seed: int = 0, n_boot: int = 2000) -> Dict[str, Any]:
    """The comparison recomputed from the eval tables; an input's FixedCSR time is its batch's first baseline."""
    import sqlite3
    from . import scoring
    labels = dict(checkpoint_evals)
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        ext_runs = {name: scoring._run(conn, e) for name, e in external_evals.items()}
        externals = {name: run["config"]["external"] for name, run in ext_runs.items()}
        labels.update({externals[name]["label"]: e for name, e in external_evals.items()})
        runs = {label: scoring._run(conn, e) for label, e in labels.items()}
        rows = {label: scoring._rows(conn, e) for label, e in labels.items()}
    cfg = runs[next(iter(checkpoint_evals))]["config"]
    for label, run in runs.items():
        c = run["config"]
        for key in ("listed", "search", "slow", "budget", "report_ks"):
            if c.get(key) != cfg.get(key):
                raise ValueError(f"eval {labels[label]} ({label}): {key} differs from the other evals of the pass")
    listed = cfg["listed"]
    depth = int(cfg["search"]["k"])
    ks = [int(k) for k in cfg["report_ks"] if int(k) <= depth]
    headline, views, budget = scoring.slow_views(cfg)
    order = list(labels)
    fx = {m: scoring.batch_fixedcsr([rows[label].get(m, []) for label in order]) for m in listed}
    out: Dict[str, Any] = {"headline": headline, "views": {}}
    for v in views:
        valid = {label: scoring.valid_views(rows[label], listed, ks, depth, [v], budget, fx)[v] for label in order}
        summ = {label: scoring.valid_summary(valid[label], listed, ks, depth, seed, n_boot, v, budget) for label in order}
        out["views"][v] = compare(valid, summ, list(checkpoint_evals), externals, ks, nnz, boot)
    return out
