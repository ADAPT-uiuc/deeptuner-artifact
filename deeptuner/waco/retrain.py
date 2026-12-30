"""Retrain a cost model on a finished run's labels, measuring nothing; retrain.json records every epoch's score."""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import sqlite3
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ..training.active_learning.ranking import peak_at_k
from ..utils import derive_seed, set_seed
from ..utils.config import ConfigError
from ..utils.execution_db import SessionDatabase

SIGNALS = ("top1", "top5", "top10", "loss")
KS = (1, 5, 10)
RECORD = "retrain.json"
BEST = "best_model_retrain.pth"


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _counts(path: str) -> Dict[str, int]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        return {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                for t in ("training_samples", "val_samples")}


def copy_session_db(src: str, dst: str) -> Dict[str, Any]:
    """Copy a finished run's session DB without writing to it; the copy's rows must equal the source's."""
    if os.path.exists(dst):
        raise FileExistsError(f"{dst} exists")
    before = _sha256(src)
    with sqlite3.connect(f"file:{src}?mode=ro", uri=True) as s, sqlite3.connect(dst) as d:
        s.backup(d)
    if _sha256(src) != before:
        raise RuntimeError(f"{src} changed while it was copied")
    rows_src, rows_dst = _counts(src), _counts(dst)
    if rows_src != rows_dst:
        raise RuntimeError(f"the copy of {src} has {rows_dst} rows, the source {rows_src}")
    return {"source": os.path.abspath(src), "source_sha256": before, "copy": os.path.abspath(dst), "rows": rows_src}


def check_select(select: str) -> str:
    if select not in SIGNALS:
        raise ConfigError(f"retrain: select = {select!r}; expected one of {list(SIGNALS)}")
    return select


def check_settings(training: Dict[str, Any]) -> None:
    """The training settings a retrain varies, checked before anything is built."""
    def num(key, lo, hi=None, integer=False):
        if key not in training or training[key] is None:
            return
        v = training[key]
        ok = isinstance(v, int) if integer else isinstance(v, (int, float))
        if not ok or isinstance(v, bool) or v < lo or (hi is not None and v > hi):
            raise ConfigError(f"retrain: training.{key} = {v!r}; expected "
                              + ("an integer" if integer else "a number") + f" >= {lo}"
                              + (f" and <= {hi}" if hi is not None else ""))
    num("batch_size", 2, integer=True)           # pairs are formed within a batch
    num("learning_rate", 0)
    num("margin", 0)
    num("weight_decay", 0)
    num("weighted_loss_scale", 0, 1)


def better(signal: str, value: Optional[float], best: Optional[float]) -> bool:
    """Strictly better under the signal (a None value never is)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if best is None:
        return True
    return value < best if signal == "loss" else value > best


def best_epochs(rows: List[Dict[str, Any]]) -> Dict[str, Optional[int]]:
    """The best epoch under each signal (the earlier on a tie)."""
    out: Dict[str, Optional[int]] = {}
    for sig in SIGNALS:
        best, at = None, None
        for r in rows:
            if better(sig, r.get(sig), best):
                best, at = r[sig], r["epoch"]
        out[sig] = at
    return out


def held_label_scores(pipeline, datasets: Dict[str, Any], paths: Dict[str, str]) -> Dict[str, Any]:
    """Per validation input with two or more labels: its best time over the best among the model's top k."""
    model = pipeline.model
    was_training = model.training
    model.eval()
    per: Dict[str, Dict[int, float]] = {}
    try:
        with torch.no_grad():
            for name, ds in datasets.items():
                if len(ds) < 2:
                    continue
                emb = pipeline.get_input_embedding(paths[name])
                if emb is None:
                    continue
                sched = ds.schedules.to(pipeline.device)
                query = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(pipeline.device).unsqueeze(0)
                pred = model.forward_after_query(query.expand((sched.shape[0], query.shape[1])), sched)
                sc = peak_at_k(pred.detach().cpu().numpy().reshape(-1), ds.runtimes.numpy().reshape(-1), KS)
                if sc is not None:
                    per[name] = sc
    finally:
        if was_training:
            model.train()
    out: Dict[str, Any] = {"inputs": len(per)}
    for k in KS:
        vals = [s[k] for s in per.values()]
        out[f"top{k}"] = math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else None
    return out


def _snapshots(pipeline) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Every label of the copied session DB, as the run's training step reads them (no window)."""
    from .training_pipeline import ScheduleDataset
    sdb = pipeline._session_db
    train = {m: ScheduleDataset(m, pipeline.schedule_space, sdb, min_epoch=None)
             for m in pipeline.train_dataset.matrix_names}
    val = {m: ScheduleDataset(m, pipeline.schedule_space, sdb, min_epoch=None, is_val=True)
           for m in pipeline.val_dataset.matrix_names}
    return train, val


def _label_counts(ds: Dict[str, Any]) -> Dict[str, int]:
    sizes = [len(d) for d in ds.values()]
    return {"labels": sum(sizes), "inputs": len(sizes), "inputs_with_labels": sum(s > 0 for s in sizes),
            "inputs_with_two": sum(s > 1 for s in sizes)}


def _write(path: str, doc: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def _run_val_settings(run_dir: str) -> Dict[str, Any]:
    """How the run collected its validation labels (from its resolved config), for the record."""
    import yaml
    path = os.path.join(run_dir, "resolved_config.yaml")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        al = ((yaml.safe_load(f) or {}).get("waco") or {}).get("active_learning") or {}
    keys = ("active_val_mode", "active_val_topk_per_matrix", "active_val_initial_samples_per_input",
            "active_topk_per_matrix", "active_use_exploration", "active_exploration_ratio")
    return {k: al.get(k) for k in keys if k in al}


def build_pipeline(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, epochs: int,
                   pipeline_cls: Optional[type] = None):
    """A pipeline built without the active-learning start-up (nothing measured), as a retrain run."""
    from .training_pipeline import WacoTrainingPipeline, create_waco_training_config
    config = create_waco_training_config(cfg, training_type='activelearn')
    config.training_type = 'retrain'
    config.num_epochs = int(epochs)
    return (pipeline_cls or WacoTrainingPipeline)(config, training_data_path, dataset_path, cfg)


def retrain_from_run(cfg: Dict[str, Any], training_data_path: str, dataset_path: str, run_dir: str,
                     epochs: int, init: str = "scratch", select: str = "top1",
                     pipeline_cls: Optional[type] = None) -> str:
    """Retrain on a finished run's labels and return the new run's directory; checks come before a pipeline is built."""
    from .training_pipeline import check_same_run_inputs, load_weights, run_checkpoints
    log = logging.getLogger(__name__)
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ConfigError(f"retrain: epochs = {epochs!r}; expected an integer >= 1")
    check_select(select)
    check_settings((cfg.get("waco") or {}).get("training") or {})
    src = os.path.join(run_dir, "session.db")
    if not os.path.isfile(src):
        raise FileNotFoundError(f"retrain: {run_dir} has no session.db")
    check_same_run_inputs(cfg, run_dir)
    init_path = None if init == "scratch" else run_checkpoints(run_dir, [init])[0][1]
    root = ((cfg.get("waco") or {}).get("training") or {}).get("model_save_dir")
    run_abs = os.path.abspath(run_dir)
    if not root:
        raise ConfigError("retrain: waco.training.model_save_dir is not set")
    if os.path.abspath(root) == run_abs or os.path.abspath(root).startswith(run_abs + os.sep):
        raise ConfigError(f"retrain: model_save_dir {root} is inside the source run {run_dir}, which is only read")

    os.makedirs(root, exist_ok=True)
    own = tempfile.mkdtemp(prefix=time.strftime("retrain_%Y%m%d_%H%M%S_"), dir=root)
    cfg = dict(cfg, waco=dict(cfg["waco"], training=dict(cfg["waco"].get("training") or {}, model_save_dir=own)))
    pipeline = build_pipeline(cfg, training_data_path, dataset_path, epochs, pipeline_cls)
    out = pipeline.model_save_dir
    copied = copy_session_db(src, os.path.join(out, "session.db"))
    pipeline._session_db = SessionDatabase(copied["copy"])
    if init_path is not None:
        load_weights(pipeline.model, init_path, pipeline.device)
    train, val = _snapshots(pipeline)
    pipeline._train_snapshot, pipeline._val_snapshot = train, val
    paths = dict(zip(pipeline.val_dataset.matrix_names, pipeline.get_val_inputs()))
    counts = {"train": _label_counts(train), "val": _label_counts(val)}
    if counts["train"]["labels"] == 0:
        raise ValueError(f"retrain: {src} has no training label the training step reads")
    if counts["val"]["inputs_with_two"] == 0:
        raise ValueError(f"retrain: no validation input has two labels; no checkpoint can be chosen")

    c = pipeline.config
    doc: Dict[str, Any] = {
        "source_run": os.path.abspath(run_dir), "session_db": copied, "labels": counts,
        "source_validation_labels": _run_val_settings(run_dir),
        "init": {"from": init, "path": init_path, "sha256": _sha256(init_path) if init_path else None},
        "settings": {"epochs": epochs, "learning_rate": c.learning_rate, "weight_decay": c.weight_decay,
                     "margin": c.margin, "batch_size": c.batch_size, "weighted_loss": c.weighted_loss,
                     "weighted_loss_scale": c.weighted_loss_scale, "seed": c.seed, "device": str(pipeline.device)},
        "select": select, "signals": list(SIGNALS), "epochs": [], "best": {}, "completed": False,
    }
    record = os.path.join(out, RECORD)
    os.makedirs(os.path.join(out, "epochs"), exist_ok=True)
    log.info(f"retrain: {counts['train']['labels']} training labels on {counts['train']['inputs_with_labels']} "
             f"inputs, {counts['val']['labels']} validation labels; {epochs} epochs from {init}; "
             f"checkpoint chosen by {select}")
    best = None
    t0 = time.monotonic()
    for epoch in range(1, epochs + 1):
        set_seed(derive_seed(c.seed, "retrain", epoch))
        train_loss = pipeline.train_epoch(epoch)
        val_loss = pipeline.validate_epoch(epoch)
        ranked = held_label_scores(pipeline, val, paths)
        path = os.path.join(out, "epochs", f"epoch_{epoch}.pth")
        torch.save(pipeline.model.state_dict(), path)
        row = {"epoch": epoch, "train_loss": train_loss, "loss": val_loss, **ranked,
               "elapsed_s": round(time.monotonic() - t0, 3)}
        if better(select, row.get(select), best):
            best = row[select]
            shutil.copyfile(path, os.path.join(out, BEST))
            row["chosen"] = True
        doc["epochs"].append(row)
        doc["best"] = best_epochs(doc["epochs"])
        _write(record, doc)
        log.info(f"retrain epoch {epoch}: train {train_loss:.6f}, validation loss {val_loss:.6f}, "
                 + ", ".join(f"top{k} {ranked[f'top{k}']:.4f}" for k in KS if ranked[f"top{k}"] is not None)
                 + f" over {ranked['inputs']} inputs")
    torch.save(pipeline.model.state_dict(), os.path.join(out, "final_model.pth"))
    doc["completed"] = True
    doc["chosen_epoch"] = doc["best"][select]
    _write(record, doc)
    log.info(f"retrain: done in {time.monotonic() - t0:.0f}s; {select} chose epoch {doc['chosen_epoch']} "
             f"({os.path.join(out, BEST)}); record {record}")
    return out
