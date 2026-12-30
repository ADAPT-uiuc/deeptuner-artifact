"""TPUGraphs model-guided training: python -m deeptuner.tpugraphs.train --epochs 500 --selector greedy."""

import os
import argparse
import re
from typing import Any, Dict, List, Optional, Tuple

from ..training.pipeline import TrainingConfig
from .training_pipeline import TPUGraphsTrainingPipeline
from .log_utils import setup_tee_logging
from .paths import data_root, runs_root


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TPUGraphs model-guided training")
    parser.add_argument("--train-dir", default=None)
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--test-dir", default=None)
    parser.add_argument("--ckpt-dir", default=None)
    parser.add_argument("--pretrained", default=None,
                        help="Warm-start model weights only (no optimizer state, restarts from epoch 0)")
    parser.add_argument("--resume-from", default=None,
                        help="Resume full training from a checkpoint (.pth); "
                             "restores model + optimizer + epoch and appends to the existing log file")
    parser.add_argument("--log-file", default=None,
                        help="Path to log file (appended to, never overwritten). "
                             "Defaults to log/<selector>_<k-exploit>_<k-explore>_<mini-epochs>.log")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--eval-only", action="store_true",
                        help="Load a checkpoint (--resume-from or --pretrained) and run a "
                             "single evaluation pass (no training)")
    parser.add_argument("--eval-csv", default=None,
                        help="[eval-only] dump a per-program speedup/skew breakdown to this CSV")
    parser.add_argument("--eval-topks", type=int, nargs="+", default=None,
                        help="override the top-k values used for error/speedup (default: 1 5 10)")
    parser.add_argument("--skew-threshold", type=float, default=1.0,
                        help="|Fisher skewness| above which a program uses median (not mean) "
                             "as the all-configs speedup center")

    parser.add_argument("--selector", default="greedy",
                        choices=[
                            # not model-based
                            "random", "ucb", "sa", "diversity", "all",
                            # model-based (random on epoch 0)
                            "greedy", "exhaustive", "thompson", "farthest",
                            # hybrid
                            "epsilon_greedy",
                            # late-join nearest neighbour (turns late-join on)
                            "hnsw",
                            "knn",
                        ],
                        help="Config selection strategy")
    parser.add_argument("--k-exploit", type=int, default=10)
    parser.add_argument("--k-explore", type=int, default=5)

    parser.add_argument("--mini-epochs", type=int, default=5,
                        help="Training passes per selection round")
    parser.add_argument("--accumulation-steps", type=int, default=128)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--list-mle-weight", type=float, default=1.0)
    parser.add_argument("--mse-weight", type=float, default=0.02)
    parser.add_argument("--pairwise-hinge-weight", type=float, default=0.0,
                        help="Weight for the pairwise hinge ranking loss (0 = off)")
    parser.add_argument("--graph-batch-size", type=int, default=16,
                        help="Programs per forward pass in train_epoch (cross-program batching)")
    parser.add_argument("--use-compile", action="store_true",
                        help="Compile model with torch.compile (PyTorch 2.0+; first epoch slower)")

    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.1)
    parser.add_argument("--epsilon-decay-epochs", type=int, default=20)

    parser.add_argument("--ucb-c", type=float, default=1.0)

    parser.add_argument("--sa-t-start", type=float, default=1.0)
    parser.add_argument("--sa-t-end", type=float, default=0.01)
    parser.add_argument("--sa-decay-epochs", type=int, default=50)
    parser.add_argument("--sa-n-proposals", type=int, default=5)

    # Used only with --selector hnsw.
    parser.add_argument("--hnsw-m", type=int, default=16,
                        help="HNSW M parameter (graph degree)")
    parser.add_argument("--hnsw-ef-construction", type=int, default=200,
                        help="HNSW ef_construction (index build quality)")
    parser.add_argument("--hnsw-ef-query", type=int, default=50,
                        help="HNSW ef at query time")

    return parser


def start_log(args: argparse.Namespace, log_dir: str) -> str:
    """Tee stderr into the run's log file and return its path."""
    os.makedirs(log_dir, exist_ok=True)
    if args.log_file:
        log_file = os.path.join(log_dir, args.log_file)
    else:
        if args.selector == "all":
            log_file = os.path.join(log_dir, "all.log")
        else:
            log_file = os.path.join(
                log_dir,
                f"{args.selector}_{args.k_explore}_{args.k_exploit}_{args.mini_epochs}.log",
            )
    if os.path.exists(log_file):
        base, ext = os.path.splitext(log_file)
        existing_indices = []
        for f in os.listdir(log_dir):
            if f == os.path.basename(log_file):
                continue
            match = re.match(
                re.escape(os.path.basename(base)) + r'_(\d+)' + re.escape(ext),
                f
            )
            if match:
                existing_indices.append(int(match.group(1)))
        next_idx = 1
        while next_idx in existing_indices:
            next_idx += 1
        log_file = f"{base}_{next_idx}{ext}"

    setup_tee_logging(log_file)
    return log_file


def build_run_config(args: argparse.Namespace, train_dir: str, val_dir: str, test_dir: str,
                     ckpt_dir: str) -> Tuple[TrainingConfig, Dict[str, Any]]:
    """The TrainingConfig and the pipeline's `tpugraphs` block for one set of flags."""
    training_config = TrainingConfig(
        num_epochs=args.epochs,
        learning_rate=args.lr,
        device=args.device,
        training_type="activelearn",
        model_save_dir=ckpt_dir,
        pretrained_model_path=None if args.eval_only else args.pretrained,
        active_topk_per_matrix=args.k_exploit + args.k_explore,
        active_mini_epochs=1 if args.selector == "all" else args.mini_epochs,
        active_selector=args.selector,
        use_val_loss=True,
        patience=20,
        use_torch_compile=args.use_compile,
    )

    cfg = {
        "tpugraphs": {
            "train_data_dir": train_dir,
            "val_data_dir": val_dir,
            "test_data_dir": test_dir,
            "accumulation_steps": args.accumulation_steps,
            "grad_clip": args.grad_clip,
            "list_mle_weight": args.list_mle_weight,
            "mse_weight": args.mse_weight,
            "pairwise_hinge_weight": args.pairwise_hinge_weight,
            "K_exploit": args.k_exploit,
            "K_explore": args.k_explore,
            "epsilon_start": args.epsilon_start,
            "epsilon_end": args.epsilon_end,
            "epsilon_decay_epochs": args.epsilon_decay_epochs,
            "ucb_c": args.ucb_c,
            "sa_T_start": args.sa_t_start,
            "sa_T_end": args.sa_t_end,
            "sa_decay_epochs": args.sa_decay_epochs,
            "sa_n_proposals": args.sa_n_proposals,
            "hnsw_M": args.hnsw_m,
            "hnsw_ef_construction": args.hnsw_ef_construction,
            "hnsw_ef_query": args.hnsw_ef_query,
            "seed": args.seed,
            "graph_batch_size": args.graph_batch_size,
            "skew_threshold": args.skew_threshold,
            "eval_topks": args.eval_topks,
        }
    }

    return training_config, cfg


def check_data_dirs(*dirs: str) -> None:
    """A missing or empty split would otherwise load as zero programs."""
    for d in dirs:
        if not os.path.isdir(d) or not any(n.endswith(".npz") for n in os.listdir(d)):
            raise SystemExit(f"no .npz programs in {d}; prepare the dataset or set TPUGRAPHS_DATA")


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    train_dir = args.train_dir or os.path.join(data_root(), "tile/xla_dedup/train")
    val_dir = args.val_dir or os.path.join(data_root(), "tile/xla_dedup/valid")
    test_dir = args.test_dir or os.path.join(data_root(), "tile/xla_dedup/test")
    ckpt_dir = args.ckpt_dir or os.path.join(runs_root(), "checkpoints")
    check_data_dirs(train_dir, val_dir, test_dir)

    start_log(args, os.path.join(runs_root(), "log_new"))
    training_config, cfg = build_run_config(args, train_dir, val_dir, test_dir, ckpt_dir)

    pipeline = TPUGraphsTrainingPipeline(
        config=training_config,
        training_data_path="",
        dataset_path="",
        cfg=cfg,
    )

    if args.eval_only:
        ckpt = args.resume_from or args.pretrained
        if not ckpt:
            parser.error("--eval-only requires --resume-from or --pretrained")
        pipeline._load_weights_for_eval(ckpt)
        pipeline.evaluate(eval_csv=args.eval_csv)
    elif args.resume_from:
        pipeline.train(resume_from=args.resume_from)
    else:
        pipeline.train()


if __name__ == "__main__":
    main()
