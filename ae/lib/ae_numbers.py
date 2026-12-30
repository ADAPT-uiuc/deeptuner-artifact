"""The artifact's quantities, computed the same way for the expected values and for a reviewer's run."""
import contextlib
import json
import math
import os
import random
import sqlite3
from urllib.parse import quote

KS = (1, 5, 10)
BOOT, SEED = 10000, 42
FILL = 1.0


def gm(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def waco_eval(db, eval_id):
    """Per-matrix Top-k speedups over FixedCSR of one recorded or live WACO pass."""
    from deeptuner.evaluation import scoring
    sc = scoring.score_eval(db, eval_id, seed=SEED, n_boot=2000)
    per = {k: {m: (sc["per_input"][m].get(k) or {}).get("speedup") for m in sc["per_input"]} for k in KS}
    return {"listed": sorted(sc["per_input"]), "per": per, "source": f"{db}:{eval_id}"}


def waco_eval_id(db, checkpoint):
    """The matched pass of `checkpoint` in a DB holding one run's passes."""
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        rows = [(e, json.loads(c or "{}")) for e, ph, c in con.execute("select eval_id, phase, config_json from eval_runs")
                if ph == "matched"]
    hits = [e for e, c in rows if c.get("checkpoint") == checkpoint]
    if len(hits) != 1:
        raise ValueError(f"{db}: {len(hits)} matched passes of checkpoint {checkpoint!r} (of {len(rows)})")
    return hits[0]


def sparsetir_eval(path, checkpoint, how="hnsw"):
    """Per-matrix Top-k speedups over the default configuration from a lookup-eval or live-eval document."""
    doc = json.load(open(path))
    cp = doc["checkpoints"][checkpoint]
    sp = cp["hnsw"]["speedups"] if how == "hnsw" else cp["speedups"]
    per = {k: dict(sp[str(k)]) for k in KS}
    return {"listed": sorted(per[KS[0]]), "per": per, "source": f"{path}:{checkpoint}:{how}"}


def halide_pass(db, eval_id, reference, shipped=True):
    """One finished app-eval pass against the reference pass, per cut. shipped: the reference is the shipped weights."""
    from deeptuner.halide import app_eval
    t = app_eval.tables(db, reference)
    passes = {p["eval_id"]: p for p in t["passes"]}
    for eid in (eval_id, reference):
        if eid not in passes:
            raise ValueError(f"{db}: no finished app-eval pass {eid!r}")
    ref, p = passes[reference], passes[eval_id]
    if shipped and ref["mode"] != "halideAdams2019":
        raise ValueError(f"{db}: the reference {reference} is a {ref['mode']} pass, not Halide's shipped weights")
    label = p["label"]
    if label in t["refused"]:
        raise ValueError(f"{db}: pass {eval_id} differs from the reference in {t['refused'][label]}")
    return {"cuts": {k: c[label] for k, c in t["cuts"].items() if k in KS and c[label]["speedup_n"]},
            "mode": p["mode"], "trials": p["trials"], "warnings": t["warnings"], "source": f"{db}:{eval_id}"}


def read_only(db):
    """An immutable connection: nothing is written to the DB or beside it."""
    if os.path.exists(db + "-wal") and os.path.getsize(db + "-wal"):
        raise ValueError(f"{db}: it has a write-ahead log beside it; checkpoint it before reading")
    return contextlib.closing(sqlite3.connect(f"file:{quote(os.path.abspath(db))}?mode=ro&immutable=1", uri=True))


CENTER_REL = 1e-6


def same_program(a, b, m):
    """Whether two passes read the same data for program m: its configurations, its best runtime, its center."""
    return a["data"][m] == b["data"][m] and math.isclose(a["center"][m], b["center"][m], rel_tol=CENTER_REL)


def tpugraphs_pass(db, eval_id):
    """One finished `eval tpugraphs` pass, its errors recomputed from the rows as `score` does; test split."""
    from deeptuner.evaluation import scoring
    if not os.path.isfile(db):
        raise ValueError(f"no eval DB {db}")
    with read_only(db) as con:
        run = con.execute("select system, phase, config_json, summary_json, finished_at from eval_runs "
                          "where eval_id = ?", (eval_id,)).fetchone()
        if run is None or run[:2] != ("tpugraphs", "replay-topk") or run[4] is None:
            raise ValueError(f"{db}: no finished TPUGraphs eval {eval_id!r}")
        sc = scoring.score_replay_topk(con, eval_id)
        rows = con.execute("select input, schedule, runtime_ms, baseline_ms, detail from eval_results "
                           "where eval_id = ? order by input, rank", (eval_id,)).fetchall()
    cfg = json.loads(run[2])
    diffs = scoring.replay_topk_differences(sc, json.loads(run[3]))
    if diffs:
        raise ValueError(f"{db}: eval {eval_id} stored other numbers than its rows give: {diffs}")
    if not set(KS) <= set(sc["ks"]):
        raise ValueError(f"{db}: eval {eval_id} reports k = {sc['ks']}, not {list(KS)}")
    by_input = {}
    for name, schedule, runtime, center, detail in rows:
        by_input.setdefault(name, []).append((schedule, runtime, center, detail))
    listed = sorted(cfg["splits"]["test"])
    test, data = sc["per_split"]["test"], {}
    for m in listed:
        d = json.loads(by_input[m][0][3])
        data[m] = (d["n_configs"], d["best"])
    return {"listed": listed, "data": data, "center": {m: by_input[m][0][2] for m in listed},
            "best": {k: {m: min(r[1] for r in by_input[m][:k]) for m in listed} for k in KS},
            "picks": {m: [r[0] for r in by_input[m]] for m in listed},
            "error": {k: test["topk_err"][sc["ks"].index(k)] for k in KS},
            "weights_sha256": cfg["weights_sha256"], "source": f"{db}:{eval_id}"}


# stop reasons of a run that ended by its own rule
TPUGRAPHS_FINISHED = ("early_stop_loss", "max_epochs")


def tpugraphs_record(run_dir, reference_labels):
    """A run's record from its al_run_stats.json: distinct configurations read, rounds and hours."""
    path = os.path.join(run_dir, "al_run_stats.json")
    if not os.path.isfile(path):
        raise ValueError(f"no {path}: the run did not finish")
    with open(path) as f:
        st = json.load(f)
    if st["completion_reason"] not in TPUGRAPHS_FINISHED:
        raise ValueError(f"{run_dir}: the run ended with {st['completion_reason']!r}, not by its stopping rule")
    labels = st["final_total_samples"]
    return {"counts": "labels", "counted_labels": labels, "share_pct": 100 * labels / reference_labels,
            "rounds": st["epochs_completed"], "total_h": st["total_time_s"] / 3600}


def _boot(xs):
    rng = random.Random(SEED)
    gs = sorted(gm(rng.choices(xs, k=len(xs))) for _ in range(BOOT))
    return [gs[int(0.025 * BOOT)], gs[BOOT - 1 - int(0.025 * BOOT)]]


def paired(a, b, k):
    if a["listed"] != b["listed"]:
        raise ValueError(f"the two passes listed different matrices ({a['source']}, {b['source']})")
    xs = [(a["per"][k][m] or FILL) / (b["per"][k][m] or FILL) for m in a["listed"]]
    return {"value": gm(xs), "n": len(xs), "ci95": _boot(xs),
            "filled": sum(a["per"][k][m] is None for m in a["listed"]) + sum(b["per"][k][m] is None for m in b["listed"])}


RECORD_FIELDS = {"share_pct": "share_pct", "labels": "counted_labels", "rounds": "rounds", "collect_h": "collect_h",
                 "train_h": "train_h", "total_h": "total_h", "hours_share_pct": "hours_share_pct",
                 "hit_rate_last_pct": "hit_rate_last", "fewer": "fewer"}


HALIDE_RECORD_FIELDS = {"programs": "counted_labels", "share_pct": "share_pct", "rounds": "rounds",
                        "collect_h": "collect_h", "train_h": "train_h", "fewer": "fewer"}


TPUGRAPHS_RECORD_FIELDS = {"labels": "counted_labels", "share_pct": "share_pct", "rounds": "rounds",
                           "total_h": "total_h"}


NOT_TIMED = {"sparsetir": {"collect_h", "total_h", "hours_share_pct"}}


def quantities(system, evals, records, kind="waco"):
    """evals: arm -> per-input results; records: arm -> run record; kind: the system, or `sparsetir-live`."""
    if kind not in ("waco", "sparsetir", "sparsetir-live", "halide", "tpugraphs"):
        raise ValueError(f"unknown system kind {kind!r}")
    q = {}
    for arm, e in evals.items():
        if kind == "halide":
            for what, cuts in (("over_baseline", e["cuts"]), ("over_retrained", e.get("retrained") or {})):
                for k, c in cuts.items():
                    xs = [v for v in c["speedup"].values() if v is not None]
                    q[f"{system}.{arm}.{what}.top{k}"] = {
                        "value": c["speedup_geomean"], "n": c["speedup_n"], "ci95": _boot(xs),
                        "filled": len(c["speedup_missing"])}
            continue
        if kind == "tpugraphs":
            base = evals.get("baseline")
            for k in KS:
                q[f"{system}.{arm}.topk_err.top{k}"] = {"value": e["error"][k], "n": len(e["listed"])}
                if arm == "baseline" or base is None:
                    continue
                if base["listed"] != e["listed"] or not all(same_program(base, e, m) for m in e["listed"]):
                    raise ValueError(f"the two passes read different test programs ({e['source']}, {base['source']})")
                xs = [base["best"][k][m] / e["best"][k][m] for m in e["listed"]]
                q[f"{system}.{arm}.over_baseline.top{k}"] = {"value": gm(xs), "n": len(xs), "ci95": _boot(xs),
                                                             "filled": 0}
            continue
        if arm != "baseline" and "baseline" in evals:
            for k in KS:
                q[f"{system}.{arm}.over_baseline.top{k}"] = paired(e, evals["baseline"], k)
    for arm, r in records.items():
        if kind == "halide" and r.get("counts") != "programs":
            raise ValueError(f"{system}.{arm}: the run record counts {r.get('counts')!r}, not programs")
        fields = {"halide": HALIDE_RECORD_FIELDS, "tpugraphs": TPUGRAPHS_RECORD_FIELDS}.get(kind, RECORD_FIELDS)
        for name, field in fields.items():
            if name in NOT_TIMED.get(kind, ()):
                continue
            v = r.get(field)
            if v is not None:
                q[f"{system}.{arm}.{name}"] = {"value": float(v)}
    return q
