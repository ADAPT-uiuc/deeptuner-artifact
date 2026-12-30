"""`eval tpugraphs`: train.py's --eval-only pass, with its picks kept in the DB's eval tables."""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from typing import Any, Dict, List

from ..evaluation import scoring
from ..utils import execution_db
from ..utils.config import Config, ConfigError
from ..utils.measurement_context import file_sha256
from .executor import TPUGraphsLookupExecutor, schedule_name

PHASE = "replay-topk"
SPLITS = (("val", "_val_programs"), ("test", "_test_programs"))


def run_command(args: Any) -> int:
    from . import run_config, run_records
    from .train import check_data_dirs
    from .training_pipeline import TPUGraphsTrainingPipeline

    if args.program not in (None, "tile"):
        raise ConfigError(f"eval tpugraphs: --program {args.program!r}; expected 'tile'")
    for flag in ("input", "sampled", "profile", "timeout"):
        if getattr(args, flag, None) not in (None, False):
            raise ConfigError(f"eval tpugraphs does not take --{flag}")
    if not args.pretrained:
        raise ConfigError("eval tpugraphs needs --pretrained WEIGHTS (a final_model.pth or checkpoint_epoch_N.pth)")
    if not os.path.isfile(args.pretrained):
        raise ConfigError(f"eval tpugraphs: no weights at {args.pretrained}")

    section = Config.load(args.config).get_system_config("tpugraphs")
    training_config, pipeline_cfg, _ = run_config.resolve(section, eval_only=True, pretrained=args.pretrained)
    paths = section["paths"]
    check_data_dirs(paths["train_dir"], paths["val_dir"], paths["test_dir"])
    training_config.model_save_dir = os.path.join(paths["output"], "eval")
    if args.db:
        execution_db._global_db = execution_db.ExecutionDatabase(args.db)

    pipeline = TPUGraphsTrainingPipeline(config=training_config, training_data_path="", dataset_path="",
                                         cfg=pipeline_cfg)
    pipeline._load_weights_for_eval(args.pretrained)
    csv_path = args.eval_csv or os.path.join(pipeline.model_save_dir, "eval.csv")

    predictions: Dict[str, Any] = {}
    predict = pipeline._predict_program_configs

    def keeping(prog, config_indices=None):
        pred = predict(prog, config_indices)
        predictions[prog["filepath"]] = pred.detach()
        return pred

    pipeline._predict_program_configs = keeping
    result = pipeline.evaluate(eval_csv=csv_path)

    manifest = run_records.dataset_manifest(paths["train_dir"])
    eval_id = record(pipeline, execution_db.get_global_db(), predictions, result,
                     weights=args.pretrained, dataset=manifest)
    print(f"eval {eval_id} in {execution_db.get_global_db().db_path}; per-program CSV {csv_path}")
    return 0


def record(pipeline: Any, db: Any, predictions: Dict[str, Any], result: Dict[str, Any], weights: str,
           dataset: Any) -> str:
    """One eval: for every program the picks up to the largest k, with what a score needs."""
    import torch

    ks: List[int] = [int(k) for k in pipeline._EVAL_TOPKS]
    context = TPUGraphsLookupExecutor({}).context(dataset_id=(dataset or {}).get("sha256"))
    config = {
        "report_ks": ks,
        "splits": {split: [f"{split}/{p['filename']}" for p in getattr(pipeline, attr)] for split, attr in SPLITS},
        "unit": "runtime_ms holds the dataset's runtime over its normalizer (no unit); baseline_ms the "
                "program's skew-aware center",
        "weights_sha256": file_sha256(weights), "dataset_manifest": dataset,
        "skew_threshold": pipeline._skew_threshold, "run_dir": pipeline.model_save_dir,
    }
    eval_id = db.open_eval("tpugraphs", "tile", PHASE, context, config=config, model=os.path.abspath(weights))
    for split, attr in SPLITS:
        for prog in getattr(pipeline, attr):
            pred, runtimes = predictions[prog["filepath"]], prog["runtime"]
            picks = torch.topk(pred, min(max(ks), pred.size(0)), largest=False).indices
            center, used_median = pipeline._center_and_skew(runtimes)
            detail = json.dumps({"best": runtimes.min().item(), "n_configs": int(pred.size(0)),
                                 "used_median": bool(used_median)})
            db.log_eval(eval_id, f"{split}/{prog['filename']}", prog["filepath"], [
                {"rank": rank, "schedule": schedule_name(i), "status": "ok", "runtime_ms": runtimes[i].item(),
                 "baseline_ms": center.item(), "detail": detail} for rank, i in enumerate(picks.tolist())])
    keys = ("loss", "topk_err", "topk_speedup_mean", "topk_speedup_best", "topk_speedup_vs_fastest")
    own = {split: {"n": len(getattr(pipeline, attr)), **{k: result[split][k] for k in keys}} for split, attr in SPLITS}
    with contextlib.closing(sqlite3.connect(f"file:{db.db_path}?mode=ro", uri=True)) as conn:
        scored = scoring.score_replay_topk(conn, eval_id)["per_split"]
    db.close_eval(eval_id, {"per_split": {split: {**own[split], **scored[split]} for split in own},
                            "evaluate_pass": own})
    return eval_id
