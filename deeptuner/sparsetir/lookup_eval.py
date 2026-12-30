"""Lookup evaluation: Top-1/5/10 over a split from each checkpoint's full ranking of the space (modelled times)."""
import json
import math
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from deeptuner.evaluation import looks, scoring
from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline
from deeptuner.utils.config import Config
from deeptuner.waco.training_pipeline import (_evaluate_pipeline, curve_checkpoints, load_weights,
                                              read_run_stats)

KS = (1, 5, 10)


def load_cfg(path, scratch):
    cfg = dict(Config.load(path).raw)
    sec = dict(cfg["sparsetir"])
    sec["training"] = dict(sec.get("training", {}), model_save_dir=os.path.join(scratch, "model"))
    cfg["sparsetir"] = sec
    cfg["waco"] = sec
    cfg["system"] = dict(cfg.get("system") or {}, schedules_dir=os.path.join(scratch, "schedules"))
    return cfg


def checkpoints(run_dir, which, only=()):
    if not os.path.exists(os.path.join(run_dir, "al_run_stats.json")):
        return [], {}
    stats = read_run_stats(run_dir)
    final = os.path.join(run_dir, "final_model.pth")
    if only and set(only) <= {"final"}:
        return [("final", final)], stats
    out = []
    for label, path in curve_checkpoints(run_dir, stats, final):
        kind = "rounds" if label.startswith("round_") else label
        if kind in which:
            out.append((label, path))
    return out, stats


def hnsw_scores(pipe, pool, names, times, base, exact_first10, scratch, hs):
    """The HNSW test search (hs: M, ef_construction, ef, candidates) scored alike, with recall@10 of the exact ten."""
    sched = os.path.join(scratch, "schedules")
    os.makedirs(sched, exist_ok=True)
    cands, unscored, _ = pipe._test_candidates(pool, names, min(hs["candidates"], len(pool)), sched, hs["ef"],
                                               search={"mode": "hnsw", "M": hs["M"], "ef_construction": hs["ef_construction"]})
    index = {s: j for j, s in enumerate(pool)}
    per_input, reasons, rec = {}, {}, []
    for i, m in enumerate(names):
        if m not in cands:
            per_input[m], reasons[m] = {k: None for k in KS}, unscored.get(m, "no candidate")
            continue
        rows = []
        for rank, s in enumerate(cands[m]):
            t = times[i, index[s]]
            ok = not math.isnan(t)
            rows.append({"rank": rank, "schedule": s, "status": "ok" if ok else "failed",
                         "runtime_ms": float(t) if ok else None, "baseline_ms": base[m]})
        per_input[m], reasons[m] = scoring.topk(rows, KS, "best_row", 10)
        rec.append(len(set(cands[m][:10]) & set(exact_first10[m])) / 10.0)
    s = scoring.summarize(per_input, reasons, names, KS)
    return {"search": dict(hs, mode="hnsw"), "itt": {str(k): s["per_k"][str(k)]["itt"] for k in KS},
            "scored": {str(k): s["per_k"][str(k)]["scored"] for k in KS},
            "recall_at_10": float(np.mean(rec)) if rec else None, "recall_n": len(rec), "flow": s["flow"],
            "speedups": {str(k): {m: (per_input[m].get(k) or {}).get("speedup") for m in names} for k in KS}}


def oracle(names, times, base):
    """The best lookup per matrix over its baseline, ITT (a matrix with no row counts 1.0x)."""
    sp = []
    for i, m in enumerate(names):
        row = times[i]
        ok = row[~np.isnan(row)]
        sp.append(base[m] / float(ok.min()) if len(ok) and base.get(m) else 1.0)
    return {"geomean": float(np.exp(np.mean(np.log(sp)))), "n": len(sp),
            "with_rows": int(sum(1 for i in range(len(names)) if np.any(~np.isnan(times[i]))))}


HNSW_DEFAULT = {"M": 32, "ef_construction": 200, "ef": 200, "candidates": 30}


def lookup_eval(config: str, run_dir: str, split: str, out: str, which: Iterable[str] = ("final", "val_best"),
                only: Sequence[str] = (), also_path: Sequence[Tuple[str, str]] = (), seed: int = 0,
                hnsw: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Score a finished run's checkpoints on `split` and write the result to `out`."""
    scratch = os.path.join(os.path.dirname(os.path.abspath(out)), "score_scratch_" + os.path.basename(out))
    os.makedirs(scratch, exist_ok=True)
    cfg = load_cfg(config, scratch)
    if str(cfg["system"].get("executor") or "lookup") != "lookup":
        raise ValueError("lookup-eval reads the recorded tables; this config names system.executor = "
                         f"{cfg['system']['executor']!r} (use live-eval, or a lookup config)")
    td = cfg["waco"]["training_data"]["path"]
    ds = cfg["waco"]["dataset"]["path"]
    names = [l.strip() for l in open(os.path.join(td, f"{split}.txt")) if l.strip()]
    cps, stats = checkpoints(run_dir, set(which) | ({"rounds", "final", "val_best"} if only else set()), only)
    if only:
        cps = [c for c in cps if c[0] in only]
        if sorted(c[0] for c in cps) != sorted(set(only)):
            raise ValueError(f"checkpoints {list(only)} not all in {run_dir}: found {[c[0] for c in cps]}")
    cps += [tuple(x) for x in also_path]
    looks.require_writable()
    paths = [os.path.join(ds, f"{m}.csr") for m in names]
    looks.check(paths, f"{split} matrix")
    t0 = time.time()
    pipe = _evaluate_pipeline(cfg, td, ds, SparseTIRTrainingPipeline)
    pool, times, desc = SparseTIRTrainingPipeline.space_times(cfg, names)
    ex = pipe._make_executor(pipe._build_system_config())
    base = {m: ex.baseline(m) for m in names}
    final_state = {k: v.clone() for k, v in pipe.model.state_dict().items()}
    res = {"split": split, "n_listed": len(names), "pool": len(pool), "run_dir": run_dir, "config": config,
           "tables": desc, "checkpoints": {}, "oracle": oracle(names, times, base)}
    for label, path in cps:
        load_weights(pipe.model, path, pipe.device)
        pipe.model.eval()
        per_input, reasons, exact_first10 = {}, {}, {}
        for i, m in enumerate(names):
            pred = pipe.predict_runtimes(paths[i], pool)
            if pred is None:
                per_input[m], reasons[m] = {k: None for k in KS}, "not embedded"
                continue
            order = np.argsort(np.where(np.isnan(pred), np.inf, pred), kind="stable")
            rows = []
            for rank, j in enumerate(order):
                t = times[i, j]
                ok = not math.isnan(t)
                rows.append({"rank": rank, "schedule": pool[j], "status": "ok" if ok else "failed",
                             "runtime_ms": float(t) if ok else None, "baseline_ms": base[m]})
            per_input[m], reasons[m] = scoring.topk(rows, KS, "best_row", 10)
            exact_first10[m] = [pool[j] for j in order[:10]]
        s = scoring.summarize(per_input, reasons, names, KS, seed=seed)
        hn = hnsw_scores(pipe, pool, names, times, base, exact_first10, scratch, hnsw) if hnsw else None
        res["checkpoints"][label] = {
            "path": path,
            "per_k": {str(k): {"itt": s["per_k"][str(k)]["itt"], "scored": s["per_k"][str(k)]["scored"]} for k in KS},
            "flow": s["flow"], "hnsw": hn,
            "speedups": {str(k): {m: (per_input[m].get(k) or {}).get("speedup") for m in names} for k in KS}}
        itt = {k: res["checkpoints"][label]["per_k"][str(k)]["itt"]["geomean"] for k in KS}
        res["checkpoints"][label]["S"] = (itt[1] * itt[5] * itt[10]) ** (1 / 3)
        print(f"{split} {label}: top1 {itt[1]:.4f} top5 {itt[5]:.4f} top10 {itt[10]:.4f} "
              f"S {res['checkpoints'][label]['S']:.4f} flow {s['flow']}", flush=True)
    pipe.model.load_state_dict(final_state)
    res["seconds"] = round(time.time() - t0, 1)
    desc_in = looks.describe_inputs(paths)
    looks.append("exact-score", looks.split_of(desc_in, split), **desc_in, system="sparsetir",
                 run_dir=run_dir, run_id=stats.get("run_id"), config_sha256=looks.command_config_sha256(),
                 checkpoints=[c for c, _ in cps], metric="top-1/5/10 ITT geomean, exact ranking",
                 values={c: res["checkpoints"][c]["per_k"]["10"]["itt"]["geomean"] for c, _ in cps})
    tmp = out + ".tmp"
    json.dump(res, open(tmp, "w"), indent=1, sort_keys=True, default=str)
    os.replace(tmp, out)
    return res
