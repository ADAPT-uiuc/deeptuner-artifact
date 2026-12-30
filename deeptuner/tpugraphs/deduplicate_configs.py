"""Remove duplicate config rows within each .npz program file.

Configs are duplicates when their config_feat vectors are identical. Within a duplicate group,
high outliers are stripped by the Tukey-fence test of tile_characterization.flag_config_outliers
(k=1.5); the rest collapse to their mean normalized runtime, or the median when heavily skewed.

Usage:
    python -m deeptuner.tpugraphs.deduplicate_configs
    python -m deeptuner.tpugraphs.deduplicate_configs --splits test valid train
    python -m deeptuner.tpugraphs.deduplicate_configs --out-dir data/tile/xla_clean
    python -m deeptuner.tpugraphs.deduplicate_configs --dry-run
"""

import argparse
from pathlib import Path

import numpy as np

from .paths import data_root
from .tile_characterization import flag_config_outliers

BASE_DIR = Path(__file__).parent
DEFAULT_SRC = Path(data_root()) / "tile" / "xla"
DEFAULT_DST = Path(data_root()) / "tile" / "xla_dedup"
DEFAULT_SPLITS = ["test", "valid", "train"]


def dedup_program(src_path: Path, dst_path: Path, dry_run: bool,
                  min_configs: int = 0,
                  skew_threshold: float = 1.0,
                  rel_diff_threshold: float = 0.005) -> tuple[int, int, int, int, int]:
    """Dedup one .npz file; a skipped file returns its original count and zeros."""
    with np.load(src_path) as d:
        node_feat    = d["node_feat"]
        node_opcode  = d["node_opcode"]
        edge_index   = d["edge_index"]
        config_feat  = d["config_feat"]
        config_rt    = d["config_runtime"].astype(float)
        config_norm  = d["config_runtime_normalizers"].astype(float)

    original_n = config_feat.shape[0]

    rt = config_rt / np.where(config_norm == 0, 1.0, config_norm)

    if min_configs and original_n < min_configs:
        return original_n, 0, 0, 0, 0

    # np.unique sorts the rows.
    _, inverse, counts = np.unique(
        config_feat, axis=0, return_inverse=True, return_counts=True
    )
    n_unique = len(counts)

    if min_configs and n_unique < min_configs:
        return original_n, 0, 0, 0, 0

    if n_unique == original_n:
        if not dry_run:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                dst_path,
                node_feat=node_feat,
                node_opcode=node_opcode,
                edge_index=edge_index,
                config_feat=config_feat,
                config_runtime=rt,
                config_runtime_normalizers=np.ones(original_n, dtype=np.float64),
            )
        return original_n, original_n, 0, 0, 0

    collapsed_rt = np.zeros(n_unique, dtype=np.float64)
    n_median = 0
    n_groups_with_outliers = 0
    n_points_removed = 0

    for g in range(n_unique):
        vals = rt[inverse == g]

        if vals.size > 1:
            mask = flag_config_outliers(vals)
            cleaned = vals[~mask] if mask.any() else vals
            if cleaned.size == 0:
                cleaned = vals
            if mask.any():
                n_groups_with_outliers += 1
                n_points_removed += int(mask.sum())
        else:
            cleaned = vals

        mean_val = cleaned.mean()
        central = mean_val

        if cleaned.size >= 3:
            median_val = np.median(cleaned)
            if median_val > 0:
                rel_diff = abs(mean_val - median_val) / median_val
                if rel_diff >= rel_diff_threshold:
                    std = cleaned.std()
                    if std > 0:
                        skew = np.mean(((cleaned - mean_val) / std) ** 3)
                        if abs(skew) > skew_threshold:
                            central = median_val
                            n_median += 1

        collapsed_rt[g] = central

    first_occ: dict[int, int] = {}
    for i, g in enumerate(inverse):
        if g not in first_occ:
            first_occ[g] = i

    order = sorted(first_occ, key=lambda g: first_occ[g])
    unique_feat = config_feat[np.array([first_occ[g] for g in order])]
    unique_rt   = collapsed_rt[np.array(order)]

    if not dry_run:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dst_path,
            node_feat=node_feat,
            node_opcode=node_opcode,
            edge_index=edge_index,
            config_feat=unique_feat,
            config_runtime=unique_rt,
            config_runtime_normalizers=np.ones(n_unique, dtype=np.float64),
        )

    return original_n, n_unique, n_median, n_groups_with_outliers, n_points_removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--splits", nargs="+", default=DEFAULT_SPLITS, metavar="SPLIT",
        help=f"splits to process (default: {' '.join(DEFAULT_SPLITS)})",
    )
    parser.add_argument(
        "--src-dir", default=str(DEFAULT_SRC), metavar="DIR",
        help=f"source data root (default: {DEFAULT_SRC})",
    )
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_DST), metavar="DIR",
        help=f"output data root (default: {DEFAULT_DST})",
    )
    parser.add_argument(
        "--min-configs", type=int, default=0, metavar="N",
        help="skip programs with fewer than N unique configs after dedup (default: 0 = keep all)",
    )
    parser.add_argument(
        "--skew-threshold", type=float, default=1.0, metavar="S",
        help="collapse a duplicate group to its median (instead of mean) "
             "normalized runtime when |skewness| exceeds this and the "
             "rel-diff gate (below) is also met (default: 1.0)",
    )
    parser.add_argument(
        "--rel-diff-threshold", type=float, default=0.005, metavar="R",
        help="only apply the median switch when |mean-median|/median "
             "exceeds this fraction (default: 0.005 = 0.5%%)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="report stats without writing any files",
    )
    args = parser.parse_args()

    src_root = Path(args.src_dir)
    dst_root = Path(args.out_dir)

    total_orig = total_unique = total_files = total_median = 0
    total_groups_with_outliers = total_points_removed = 0

    for split in args.splits:
        src_split = src_root / split
        dst_split = dst_root / split
        if not src_split.is_dir():
            print(f"Skipping '{split}': {src_split} not found")
            continue

        files = sorted(src_split.glob("*.npz"))
        if not files:
            print(f"Skipping '{split}': no .npz files found")
            continue

        print(f"\n[{split}]  {len(files)} files  →  {dst_split}")
        split_orig = split_unique = split_skipped = split_median = 0
        split_groups_with_outliers = split_points_removed = 0

        for src_path in files:
            dst_path = dst_split / src_path.name
            orig_n, uniq_n, median_n, groups_with_outliers, points_removed = dedup_program(
                src_path, dst_path, args.dry_run,
                min_configs=args.min_configs,
                skew_threshold=args.skew_threshold,
                rel_diff_threshold=args.rel_diff_threshold,
            )
            if uniq_n == 0:
                split_skipped += 1
                print(f"  SKIP {src_path.name}: {orig_n} configs "
                      f"(below --min-configs {args.min_configs})")
                continue
            removed = orig_n - uniq_n
            if removed:
                print(f"  {src_path.name}: {orig_n} → {uniq_n} configs "
                      f"({removed} dup rows collapsed, {median_n} via median, "
                      f"{points_removed} outlier points stripped from "
                      f"{groups_with_outliers} groups)")

            split_orig += orig_n
            split_unique += uniq_n
            split_median += median_n
            split_groups_with_outliers += groups_with_outliers
            split_points_removed += points_removed

        print(f"  [{split}] totals: {split_orig} → {split_unique} configs "
              f"({split_orig - split_unique} collapsed, {split_median} via median, "
              f"{split_points_removed} outlier points stripped from "
              f"{split_groups_with_outliers} groups), {split_skipped} files skipped")

        total_orig += split_orig
        total_unique += split_unique
        total_files += len(files)
        total_median += split_median
        total_groups_with_outliers += split_groups_with_outliers
        total_points_removed += split_points_removed

    print(f"\n{'DRY RUN — ' if args.dry_run else ''}TOTAL: {total_files} files, "
          f"{total_orig} → {total_unique} configs "
          f"({total_orig - total_unique} collapsed, {total_median} via median, "
          f"{total_points_removed} outlier points stripped from "
          f"{total_groups_with_outliers} groups)")


if __name__ == "__main__":
    main()
