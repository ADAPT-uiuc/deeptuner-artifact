"""Tile dataset characterization: files per program type, runtime spread per file, duplicate graphs across files."""

import hashlib
import os
from collections import defaultdict

import numpy as np


from .paths import data_root

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.join(data_root(), "tile/xla_dedup/test")

def program_type(filename: str) -> str:
    """Strip trailing hex hash to recover the program family name."""
    stem = filename.removesuffix(".npz")
    parts = stem.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else stem


def compute_graph_hash(node_feat: np.ndarray, node_opcode: np.ndarray,
                       edge_index: np.ndarray) -> str:
    """A hash equal for two programs exactly when their node_feat, node_opcode and (2, E) edge_index are equal."""
    edge_index_T = np.ascontiguousarray(edge_index.T)  # (E,2) -> (2,E)
    h = hashlib.md5(node_feat.tobytes())
    h.update(node_opcode.tobytes())
    h.update(edge_index_T.tobytes())
    return h.hexdigest()

def load_records(data_dir: str) -> list[dict]:
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".npz"))
    print(f"Reading {len(files)} files from {data_dir} ...", flush=True)
    records = []
    for filename in files:
        path = os.path.join(data_dir, filename)
        with np.load(path) as d:
            node_feat   = d["node_feat"]
            node_opcode = d["node_opcode"]
            edge_index  = d["edge_index"]          # shape (E, 2)
            raw_rt      = d["config_runtime"].astype(np.float64)
            normalizers = d["config_runtime_normalizers"].astype(np.float64)

        runtime = raw_rt / np.where(normalizers == 0, 1.0, normalizers)
        records.append({
            "filename":  filename,
            "prog_type": program_type(filename),
            "ghash":     compute_graph_hash(node_feat, node_opcode, edge_index),
            "n_nodes":   node_feat.shape[0],
            "n_configs": runtime.shape[0],
            "runtime":   runtime,
        })
    return records

def report_program_counts(records: list[dict]) -> None:
    counts: dict[str, int] = defaultdict(int)
    for r in records:
        counts[r["prog_type"]] += 1

    print("\n" + "=" * 68)
    print("PROGRAM TYPE FILE COUNTS")
    print("=" * 68)
    print(f"  {'PROGRAM TYPE':<48} {'FILES':>6}")
    print("-" * 68)
    for ptype, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {ptype:<48} {cnt:>6}")
    print("-" * 68)
    print(f"  {'TOTAL FILES':<48} {sum(counts.values()):>6}")
    print(f"  {'UNIQUE PROGRAM TYPES':<48} {len(counts):>6}")

def flag_config_outliers(runtime: np.ndarray, k: float = 1.5) -> np.ndarray:
    """True where a runtime lies outside the Tukey fences Q1 - k*IQR and Q3 + k*IQR; all False below 4 configs."""
    if runtime.size < 4:
        return np.zeros(runtime.size, dtype=bool)
    q1, q3 = np.percentile(runtime, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        return np.zeros(runtime.size, dtype=bool)
    return (runtime < q1 - k * iqr) | (runtime > q3 + k * iqr)


def report_config_outliers(records: list[dict], k: float = 1.5) -> None:
    """Per-program config outlier detection using Tukey fences (k*IQR)."""
    outlier_fracs, flagged_programs = [], []
    total_configs = total_outliers = 0

    for r in records:
        mask = flag_config_outliers(r["runtime"], k=k)
        n_out = int(mask.sum())
        total_configs += r["n_configs"]
        total_outliers += n_out
        frac = n_out / r["n_configs"]
        outlier_fracs.append(frac)
        if n_out:
            flagged_programs.append((r["filename"], r["n_configs"], n_out, frac,
                                     r["runtime"][mask].max(), r["runtime"].median()
                                     if hasattr(r["runtime"], "median")
                                     else float(np.median(r["runtime"]))))

    fracs = np.array(outlier_fracs)
    print("\n" + "=" * 68)
    print(f"CONFIG OUTLIERS PER PROGRAM  (Tukey fences, k={k})")
    print("(outlier = runtime < Q1 - k*IQR  or  > Q3 + k*IQR)")
    print("=" * 68)
    print(f"  Programs with ≥1 outlier : {len(flagged_programs)} / {len(records)}")
    print(f"  Total outlier configs    : {total_outliers} / {total_configs} "
          f"({100*total_outliers/max(total_configs,1):.2f}%)")
    print(f"  Outlier fraction per program:")
    print(f"    median  {np.median(fracs):.4f}")
    print(f"    mean    {np.mean(fracs):.4f}")
    print(f"    90th %  {np.percentile(fracs, 90):.4f}")
    print(f"    max     {fracs.max():.4f}")

    if flagged_programs:
        ranked = sorted(flagged_programs, key=lambda x: -x[2])[:10]
        print(f"\n  Top {len(ranked)} programs by outlier count:")
        print(f"  {'FILENAME':<48} {'N_CFG':>6} {'N_OUT':>6} {'FRAC':>6}  {'MAX_RT':>9}  {'MED_RT':>9}")
        print("  " + "-" * 90)
        for fn, nc, no, fr, mx, md in ranked:
            print(f"  {fn:<48} {nc:>6} {no:>6} {fr:>6.3f}  {mx:>9.3f}  {md:>9.3f}")


def report_config_spread(records: list[dict]) -> None:
    ratios, cvs = [], []
    for r in records:
        rt = r["runtime"]
        mn = rt.min()
        if mn > 0:
            ratios.append(rt.max() / mn)
        med = np.median(rt)
        if med > 0:
            cvs.append(rt.std() / med)

    ratios = np.array(ratios)
    cvs    = np.array(cvs)

    print("\n" + "=" * 68)
    print("CONFIG RUNTIME SPREAD WITHIN EACH FILE")
    print("(how much do runtimes vary across configs for the same graph?)")
    print("=" * 68)
    print("  max/min runtime ratio across configs:")
    print(f"    median  {np.median(ratios):.2f}x")
    print(f"    mean    {np.mean(ratios):.2f}x")
    print(f"    90th %  {np.percentile(ratios, 90):.2f}x")
    print(f"    max     {np.max(ratios):.2f}x")
    print("  coefficient of variation (std / median):")
    print(f"    median  {np.median(cvs):.3f}")
    print(f"    mean    {np.mean(cvs):.3f}")
    print(f"    90th %  {np.percentile(cvs, 90):.3f}")
    print(f"    max     {np.max(cvs):.3f}")

def report_duplicate_graphs(records: list[dict]) -> None:
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_hash[r["ghash"]].append(r)

    dup_groups = {h: rs for h, rs in by_hash.items() if len(rs) > 1}

    print("\n" + "=" * 68)
    print("DUPLICATE GRAPH DETECTION")
    print("(equality: node_features byte-equal AND edge_index byte-equal)")
    print("=" * 68)
    print(f"  Unique graphs           : {len(by_hash)}")
    print(f"  Graphs with > 1 file    : {len(dup_groups)}")
    print(f"  Files in dup groups     : {sum(len(v) for v in dup_groups.values())}")

    if not dup_groups:
        print("  No duplicate graphs found.")
        return

    within_cvs, cross_cvs = [], []
    for group in dup_groups.values():
        per_file_medians = []
        for r in group:
            rt  = r["runtime"]
            med = np.median(rt)
            cv  = rt.std() / med if med > 0 else 0.0
            within_cvs.append(cv)
            per_file_medians.append(med)
        arr = np.array(per_file_medians)
        cross_cvs.append(arr.std() / arr.mean() if arr.mean() > 0 else 0.0)

    print("\n  Runtime variation WITHIN a file (across its configs):")
    print(f"    median CV  {np.median(within_cvs):.3f}")
    print(f"    mean CV    {np.mean(within_cvs):.3f}")
    print(f"    max CV     {np.max(within_cvs):.3f}")

    print("\n  Runtime variation ACROSS files sharing the same graph")
    print("  (identical program, different config sets):")
    print(f"    median CV  {np.median(cross_cvs):.3f}")
    print(f"    mean CV    {np.mean(cross_cvs):.3f}")
    print(f"    max CV     {np.max(cross_cvs):.3f}")

    ranked = sorted(
        dup_groups.items(),
        key=lambda kv: np.std([np.median(r["runtime"]) for r in kv[1]]),
        reverse=True,
    )
    print("\n  Top 5 duplicate groups by cross-file runtime spread:")
    print(f"  {'PROGRAM TYPE':<42} {'N':>3}  {'MIN_MED':>9}  {'MAX_MED':>9}  {'CV':>6}")
    print("  " + "-" * 64)
    for _, group in ranked[:5]:
        medians = [np.median(r["runtime"]) for r in group]
        cv  = np.std(medians) / np.mean(medians) if np.mean(medians) > 0 else 0.0
        pt  = group[0]["prog_type"]
        print(f"  {pt:<42} {len(group):>3}  {min(medians):>9.3f}"
              f"  {max(medians):>9.3f}  {cv:>6.3f}")

def report_repeat_outliers(records: list[dict], k: float = 1.5) -> None:
    """Flag duplicate-graph groups by Tukey fences on repeat count and, separately, on runtime spread across files."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_hash[r["ghash"]].append(r)
    dup_groups = [(h, rs) for h, rs in by_hash.items() if len(rs) > 1]

    print("\n" + "=" * 68)
    print(f"REPEAT OUTLIERS  (Tukey fences, k={k})")
    print("=" * 68)
    if not dup_groups:
        print("  No duplicate graphs found.")
        return

    group_sizes = np.array([len(rs) for _, rs in dup_groups])
    size_flags = flag_config_outliers(group_sizes, k=k)

    cv_flags = np.zeros(len(dup_groups), dtype=bool)
    group_cvs = np.zeros(len(dup_groups), dtype=float)
    group_outlier_files: list[list[tuple[str, float]]] = [[] for _ in dup_groups]

    medians_per_group = []
    for _, rs in dup_groups:
        medians = np.array([float(np.median(r["runtime"])) for r in rs])
        medians_per_group.append(medians)
        group_cvs[len(medians_per_group) - 1] = (
            medians.std() / medians.mean() if medians.mean() > 0 else 0.0
        )

    cv_outlier_flags = flag_config_outliers(group_cvs, k=k)
    for i, ((_, rs), medians) in enumerate(zip(dup_groups, medians_per_group)):
        internal_mask = flag_config_outliers(medians, k=k)
        if internal_mask.any():
            group_outlier_files[i] = [
                (rs[j]["filename"], float(medians[j]))
                for j in np.where(internal_mask)[0]
            ]
        cv_flags[i] = bool(cv_outlier_flags[i]) or bool(internal_mask.any())

    bucket_a, bucket_b, bucket_c = [], [], []
    for i, (h, rs) in enumerate(dup_groups):
        entry = (h, rs, group_sizes[i], group_cvs[i], group_outlier_files[i])
        if size_flags[i] and not cv_flags[i]:
            bucket_a.append(entry)
        if cv_flags[i]:
            bucket_b.append(entry)  # includes groups also in bucket_c
        if size_flags[i] and cv_flags[i]:
            bucket_c.append(entry)

    print(f"  Duplicate groups checked : {len(dup_groups)}")
    print(f"  Bucket A (high repeat count, not scattered)         : {len(bucket_a)}")
    print(f"  Bucket B (scattered runtimes, incl. bucket C)       : {len(bucket_b)}")
    print(f"  Bucket C (both high repeat count and scattered)     : {len(bucket_c)}")

    print("\n  --- Bucket A: high repeat count, runtimes NOT scattered ---")
    if not bucket_a:
        print("  (none)")
    else:
        ranked = sorted(bucket_a, key=lambda e: -e[2])
        print(f"  {'PROGRAM TYPE':<42} {'GHASH':<10} {'N_REPEATS':>9}")
        print("  " + "-" * 64)
        for h, rs, size, _, _ in ranked:
            print(f"  {rs[0]['prog_type']:<42} {h[:8]:<10} {size:>9}")

    print("\n  --- Bucket B: scattered/outlier repeat runtimes (includes bucket C) ---")
    if not bucket_b:
        print("  (none)")
    else:
        ranked = sorted(bucket_b, key=lambda e: -e[3])
        print(f"  {'PROGRAM TYPE':<42} {'GHASH':<10} {'N':>4} {'CV':>6}  OUTLIER FILES (median rt)")
        print("  " + "-" * 90)
        for h, rs, size, cv, outliers, in ranked:
            outlier_str = ", ".join(f"{fn}={md:.3f}" for fn, md in outliers) or "-"
            print(f"  {rs[0]['prog_type']:<42} {h[:8]:<10} {size:>4} {cv:>6.3f}  {outlier_str}")

    print("\n  --- Bucket C: both high repeat count and scattered runtimes ---")
    if not bucket_c:
        print("  (none)")
    else:
        ranked = sorted(bucket_c, key=lambda e: (-e[2], -e[3]))
        print(f"  {'PROGRAM TYPE':<42} {'GHASH':<10} {'N_REPEATS':>9} {'CV':>6}  OUTLIER FILES (median rt)")
        print("  " + "-" * 100)
        for h, rs, size, cv, outliers in ranked:
            outlier_str = ", ".join(f"{fn}={md:.3f}" for fn, md in outliers) or "-"
            print(f"  {rs[0]['prog_type']:<42} {h[:8]:<10} {size:>9} {cv:>6.3f}  {outlier_str}")


def inspect_program(records: list[dict]) -> None:
    """Interactively pick a program type with duplicate graphs and plot its runtimes over the matching files."""
    by_hash: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_hash[r["ghash"]].append(r)

    dup_ptypes: dict[str, list[list[dict]]] = defaultdict(list)
    for group in by_hash.values():
        if len(group) > 1:
            dup_ptypes[group[0]["prog_type"]].append(group)

    if not dup_ptypes:
        print("No program types with duplicate graphs found.")
        return

    options = sorted(dup_ptypes.keys())
    print("\n" + "=" * 68)
    print("PROGRAM TYPES WITH DUPLICATE GRAPHS")
    print("=" * 68)
    for i, pt in enumerate(options):
        n_groups = len(dup_ptypes[pt])
        n_files  = sum(len(g) for g in dup_ptypes[pt])
        print(f"  [{i:2d}] {pt}  ({n_groups} dup group(s), {n_files} files)")

    print()
    try:
        idx = int(input("Pick a program type by index: "))
        chosen = options[idx]
    except (ValueError, IndexError):
        print("Invalid selection.")
        return

    groups = dup_ptypes[chosen]
    print(f"\nProgram: {chosen}")
    print(f"Duplicate graph groups : {len(groups)}")

    for g_idx, group in enumerate(groups):
        all_runtimes = np.concatenate([r["runtime"] for r in group])
        per_file_medians = [np.median(r["runtime"]) for r in group]

        print(f"\n  Group {g_idx} — {len(group)} files, "
              f"{sum(r['n_configs'] for r in group)} total configs")
        print(f"    Files:")
        for r in group:
            print(f"      {r['filename']}  ({r['n_configs']} configs)")
        print(f"    Runtime across all configs:")
        print(f"      min     {all_runtimes.min():.4f}")
        print(f"      25th %  {np.percentile(all_runtimes, 25):.4f}")
        print(f"      median  {np.median(all_runtimes):.4f}")
        print(f"      75th %  {np.percentile(all_runtimes, 75):.4f}")
        print(f"      max     {all_runtimes.max():.4f}")
        print(f"      std     {all_runtimes.std():.4f}")
        print(f"      max/min {all_runtimes.max() / all_runtimes.min():.2f}x")
        print(f"    Per-file medians: "
              f"{', '.join(f'{m:.4f}' for m in per_file_medians)}")


if __name__ == "__main__":
    records = load_records(DEFAULT_DATA_DIR)
    report_program_counts(records)
    report_config_spread(records)
    report_config_outliers(records)
    report_duplicate_graphs(records)
    report_repeat_outliers(records)
    inspect_program(records)
    print()
