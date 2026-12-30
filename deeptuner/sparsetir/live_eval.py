"""SparseTIR's live evaluation: a checkpoint ranks the space; its picks and the default are timed on this GPU."""
import json
import math
import os
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch

from deeptuner.evaluation import looks, scoring
from deeptuner.sparsetir.lookup_eval import KS, checkpoints, load_cfg
from deeptuner.sparsetir.training_pipeline import SparseTIRTrainingPipeline, executor_kind
from deeptuner.utils.config import ConfigError
from deeptuner.utils.execution_db import get_global_db
from deeptuner.waco.training_pipeline import _evaluate_pipeline, load_weights

KEXEC = 10


def live_cfg(config: str, scratch: str) -> Dict[str, Any]:
    """The config made live: one without system.executor gets the live executor; `executor: lookup` is refused."""
    cfg = load_cfg(config, scratch)
    named = cfg["system"].get("executor")
    if named is not None and executor_kind(cfg["system"]) != "live":
        raise ConfigError(f"live-eval: the config says system.executor = {named!r}; it times on this GPU")
    cfg["system"] = dict(cfg["system"], executor="live")
    return cfg


def rankings_for(pipe, pool: List[str], names: List[str], paths: List[str], sched: str,
                 hnsw: Optional[Dict[str, int]]):
    """Each matrix's ranked candidates, exact and (with hnsw) the index's; also why a matrix has none, and shapes."""
    query = min(hnsw["candidates"] if hnsw else 3 * KEXEC, len(pool))
    out: Dict[str, Dict[str, List[str]]] = {"exact": {}}
    unscored: Dict[str, str] = {}
    dims = {}
    for i, m in enumerate(names):
        rows, cols = (int(x) for x in np.fromfile(paths[i], dtype="<i4", count=2))
        dims[m] = (rows, cols)
        pred = pipe.predict_runtimes(paths[i], pool)
        if pred is None:
            unscored[m] = "not embedded"
            continue
        order = np.argsort(np.where(np.isnan(pred), np.inf, pred), kind="stable")
        out["exact"][m] = [pool[j] for j in order[:query]]
    if hnsw:
        cands, missed, _ = pipe._test_candidates(
            pool, names, query, sched, hnsw["ef"],
            search={"mode": "hnsw", "M": hnsw["M"], "ef_construction": hnsw["ef_construction"]})
        out["hnsw"] = cands
        unscored.update(missed)
    return out, unscored, dims


def live_eval(config: str, run_dir: str, split: str, out: str, which: Iterable[str] = ("final", "val_best"),
              only: Sequence[str] = (), seed: int = 0, hnsw: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Time a finished SparseTIR run's picks on `split` (validation or test) and write the result to `out`."""
    scratch = os.path.join(os.path.dirname(os.path.abspath(out)), "score_scratch_" + os.path.basename(out))
    os.makedirs(scratch, exist_ok=True)
    cfg = live_cfg(config, scratch)
    td = cfg["waco"]["training_data"]["path"]
    ds = cfg["waco"]["dataset"]["path"]
    with open(os.path.join(td, f"{split}.txt")) as f:
        names = [x.strip() for x in f if x.strip()]
    cps, stats = checkpoints(run_dir, set(which) | ({"rounds", "final", "val_best"} if only else set()), only)
    if only:
        cps = [c for c in cps if c[0] in only]
        if sorted(c[0] for c in cps) != sorted(set(only)):
            raise ValueError(f"checkpoints {list(only)} not all in {run_dir}: found {[c[0] for c in cps]}")
    if not cps:
        raise ValueError(f"live-eval: no checkpoint of kind {list(which)} in {run_dir}")
    looks.require_writable()
    paths = [os.path.join(ds, f"{m}.csr") for m in names]
    looks.check(paths, f"{split} matrix")
    t0 = time.time()
    pipe = _evaluate_pipeline(cfg, td, ds, SparseTIRTrainingPipeline)
    program = cfg["waco"].get("program", "spmm")
    executor = pipe._make_executor(pipe._build_system_config())
    executor.info()                                    # a broken stack stops here, before any ranking
    pool = pipe.schedule_space.all_schedules()
    sched = os.path.join(scratch, "schedules")
    os.makedirs(sched, exist_ok=True)

    final_state = {k: v.clone() for k, v in pipe.model.state_dict().items()}
    rankings, unscored, digests = {}, {}, {}
    dims: Dict[str, tuple] = {}
    for label, path in cps:
        load_weights(pipe.model, path, pipe.device)
        pipe.model.eval()
        digests[label] = pipe._model_digest()
        rankings[label], unscored[label], dims = rankings_for(pipe, pool, names, paths, sched, hnsw)
    pipe.model.load_state_dict(final_state)
    pipe._clear_schedule_emb_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    db = get_global_db()
    ctx = executor.context(program)
    hows = ["exact"] + (["hnsw"] if hnsw else [])
    keys = [(label, how) for label, _ in cps for how in hows]
    report_ks = list(KS)
    base_cfg = {"listed": names, "report_ks": report_ks, "topk_execute": KEXEC, "measurement_mode": "batched",
                "split": split, "pool": len(pool), "run_dir": run_dir, "run_id": stats.get("run_id")}
    evals = {(label, how): db.open_eval("sparsetir", program, "test", ctx, model=digests[label],
                                        config=dict(base_cfg, checkpoint=label, ranking=how,
                                                    hnsw=hnsw if how == "hnsw" else None))
             for label, how in keys}
    per_input = {k: {} for k in keys}
    reasons = {k: {} for k in keys}
    first10 = {k: {} for k in keys}
    for i, m in enumerate(names):
        want = {f"{label}/{how}": rankings[label][how][m] for label, how in keys if m in rankings[label][how]}
        rows_by = {}
        if want:
            rows_by, _lines = pipe._test_measure(executor, program, paths[i], m, want, dims[m][0], dims[m][1],
                                                 sched, KEXEC, executor.timeout_sec, True)
        for label, how in keys:
            key = (label, how)
            rows = rows_by.get(f"{label}/{how}", [])
            if m in unscored[label]:
                per_input[key][m], reasons[key][m] = {k: None for k in KS}, unscored[label][m]
                continue
            db.log_eval(evals[key], m, paths[i], rows)
            per_input[key][m], reasons[key][m] = scoring.topk(rows, report_ks, "first_batch", KEXEC)
            first10[key][m] = rankings[label][how][m][:KEXEC]
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            print(f"live-eval: {i + 1}/{len(names)} matrices, {time.time() - t0:.0f} s", flush=True)

    res = {"split": split, "n_listed": len(names), "pool": len(pool), "run_dir": run_dir, "config": config,
           "times": "live", "gpu": executor.info()["gpu"], "stack": executor.info(),
           "context": ctx.as_dict(), "checkpoints": {}}
    for label, path in cps:
        entry: Dict[str, Any] = {"path": path}
        for how in hows:
            key = (label, how)
            s = scoring.summarize(per_input[key], reasons[key], names, KS, seed=seed)
            db.close_eval(evals[key], {
                "checkpoint": label, "ranking": how, "of": len(names), "per_k": s["per_k"], "flow": s["flow"],
                "unscored": unscored[label]})
            part = {"per_k": {str(k): {x: s["per_k"][str(k)][x] for x in ("itt", "scored")} for k in KS},
                    "flow": s["flow"], "eval_id": evals[key],
                    "speedups": {str(k): {m: (per_input[key][m].get(k) or {}).get("speedup") for m in names}
                                 for k in KS}}
            if how == "exact":
                entry.update(part)
            else:
                recall = [len(set(first10[key][m]) & set(first10[(label, "exact")][m])) / float(KEXEC)
                          for m in first10[key] if m in first10[(label, "exact")]]
                entry["hnsw"] = dict(part, search=dict(hnsw, mode="hnsw"),
                                     itt={str(k): s["per_k"][str(k)]["itt"] for k in KS},
                                     recall_at_10=float(np.mean(recall)) if recall else None, recall_n=len(recall))
        itt = {k: entry["per_k"][str(k)]["itt"]["geomean"] for k in KS}
        entry["S"] = (itt[1] * itt[5] * itt[10]) ** (1 / 3)
        res["checkpoints"][label] = entry
        head = entry["hnsw"] if hnsw else entry
        print(f"{split} {label}: " + " ".join(f"top{k} {head['per_k'][str(k)]['itt']['geomean']:.4f}" for k in KS)
              + f" flow {head['flow']}", flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    desc_in = looks.describe_inputs(paths)
    looks.append("exact-score", looks.split_of(desc_in, split), **desc_in, system="sparsetir",
                 run_dir=run_dir, run_id=stats.get("run_id"), config_sha256=looks.command_config_sha256(),
                 checkpoints=[c for c, _ in cps], metric="top-1/5/10 ITT geomean, live timings",
                 values={c: res["checkpoints"][c]["per_k"]["10"]["itt"]["geomean"] for c, _ in cps})
    tmp = out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, out)
    return res
