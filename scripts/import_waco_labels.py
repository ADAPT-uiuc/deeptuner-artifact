"""Import WACO labels timed elsewhere (one output file per matrix) for a replay run.

Two steps, so that the label table's sha256 can be pinned in the run's config between them.

import_waco_labels.py table SRC OUT --program sddmm --not-before ISO --test-list F --validation-list F --dataset DIR
  Parses SRC/<matrix>.txt, WACO's printed run: a NUMROW/NUMCOL/NNZ header, one "Testing Candidate
  SuperSchedules... <16 tokens> = <ms> ms" line per timed schedule, then "WACO : x ms" and "FixedCSR : y ms".
  Skipped: a file without both summary lines, and a file last written before --not-before (the timing binary's
  build time). The fastest time is kept per (matrix, schedule); every schedule must encode in the program's
  schedule space, or nothing is written.
  Writes OUT/labels.csv (matrix,schedule,runtime_ms), OUT/baselines.csv (matrix,fixedcsr_ms,waco_ms),
  OUT/{train,validation,test,total}.txt and OUT/import.json (counts and sha256s). test is the given test list;
  validation is the given validation list's labelled matrices; train is every other labelled matrix. A matrix
  without a file in --dataset, or a training or validation matrix on the sealed list, is left out and counted.

import_waco_labels.py table SRC.csv OUT --program spmm --test-list F --validation-list F --dataset DIR
  The same from a CSV with spmm_data.csv's columns (matrix, num_row, num_col, nnz, the 16 schedule columns
  isplit..parchunk, time_ms, waco_time_ms, fixedcsr_time_ms). Rows with another column count or a time that is
  not a positive number are skipped and counted. --not-before is not used.

import_waco_labels.py db CONFIG DB
  Writes the train and validation labels under --max-runtime-ms into a new DB, under the measurement context of
  the replay executor that CONFIG's system section states. Test matrices' labels are not written.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime

HEADER_RE = re.compile(r"NUMROW\s*:\s*(\d+)\s*/\s*NUMCOL\s*:\s*(\d+)\s*/\s*NNZ\s*:\s*(\d+)")
SCHED_RE = re.compile(r"Testing Candidate SuperSchedules\.\.\.\s+((?:\S+\s+){15}\S+)\s+=\s+([\d.]+(?:[eE][-+]?\d+)?)\s+ms")
WACO_RE = re.compile(r"^WACO\s*:\s*([\d.]+)\s*ms")
FIXEDCSR_RE = re.compile(r"^FixedCSR\s*:\s*([\d.]+)\s*ms")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_list(path):
    with open(path) as f:
        names = [l.strip() for l in f if l.strip()]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path} names a matrix twice")
    return names


def parse_file(path):
    """(header, {schedule: fastest ms}, waco_ms, fixedcsr_ms); header and the summary times may be None."""
    header, times, waco, fixed = None, {}, None, None
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            m = HEADER_RE.search(line)
            if m:
                header = tuple(int(x) for x in m.groups())
                continue
            m = SCHED_RE.search(line)
            if m:
                sched, ms = " ".join(m.group(1).split()), float(m.group(2))
                if sched not in times or ms < times[sched]:
                    times[sched] = ms
                continue
            m = WACO_RE.search(line)
            if m:
                waco = float(m.group(1))
                continue
            m = FIXEDCSR_RE.search(line)
            if m:
                fixed = float(m.group(1))
    return header, times, waco, fixed


CSV_SCHEDULE = ("isplit", "ksplit", "jsplit", "r0", "r1", "r2", "r3", "r4", "r5", "i1f", "i0f", "k1f", "k0f",
                "paridx", "parnum", "parchunk")


def parse_csv(path):
    """({matrix: (header, {schedule: fastest ms}, waco_ms, fixedcsr_ms)}, rows read per matrix, bad-row count)."""
    out, rows, bad = {}, {}, 0
    with open(path, newline="") as f:
        r = csv.reader(f)
        hdr = next(r)
        need = ("matrix", "num_row", "num_col", "nnz") + CSV_SCHEDULE + ("time_ms", "waco_time_ms", "fixedcsr_time_ms")
        missing = [c for c in need if c not in hdr]
        if missing:
            raise SystemExit(f"{path}: the CSV lacks columns {missing}")
        ix = {c: hdr.index(c) for c in need}
        for row in r:
            if len(row) != len(hdr):
                bad += 1
                continue
            try:
                ms = float(row[ix["time_ms"]])
                header = tuple(int(row[ix[c]]) for c in ("num_row", "num_col", "nnz"))
            except ValueError:
                bad += 1
                continue
            waco, fixed = _num(row[ix["waco_time_ms"]]), _num(row[ix["fixedcsr_time_ms"]])
            if not ms > 0:
                bad += 1
                continue
            m = row[ix["matrix"]].strip()
            sched = " ".join(row[ix[c]].strip() for c in CSV_SCHEDULE)
            h, times, w0, f0 = out.get(m, (header, {}, None, None))
            out[m] = (h, times, waco if w0 is None else w0, fixed if f0 is None else f0)
            rows[m] = rows.get(m, 0) + 1
            if sched not in times or ms < times[sched]:
                times[sched] = ms
    return out, rows, bad


def _num(x):
    try:
        return float(x)
    except ValueError:
        return None


def schedule_space(program):
    from deeptuner.waco.schedule_space import WacoSddmmScheduleSpace, WacoSpmmScheduleSpace
    spaces = {"spmm": WacoSpmmScheduleSpace, "sddmm": WacoSddmmScheduleSpace}
    if program not in spaces:
        raise SystemExit(f"--program {program!r}: expected one of {sorted(spaces)}")
    return spaces[program]({})


def cmd_table(a):
    not_before = datetime.fromisoformat(a.not_before).timestamp() if a.not_before else None
    test, val_list = read_list(a.test_list), read_list(a.validation_list)
    test_set = set(test)
    if test_set & set(val_list):
        raise SystemExit("the test and validation lists share matrices")
    sp = schedule_space(a.program)
    from deeptuner.evaluation import looks
    from_csv = os.path.isfile(a.src)
    if from_csv:
        parsed, csv_rows, bad_rows = parse_csv(a.src)
        files = sorted(parsed)
    else:
        if not_before is None:
            raise SystemExit("--not-before is required for a directory of output files")
        files = sorted(f[:-4] for f in os.listdir(a.src) if f.endswith(".txt"))
        bad_rows = 0
    counts = {"files": len(files), "incomplete": 0, "before_binary": 0, "no_header": 0, "no_dataset_file": 0,
              "sealed": 0, "rows_parsed": 0, "pairs": 0, "duplicate_rows": 0, "bad_rows": bad_rows, "no_summary": 0}
    skipped = {"incomplete": [], "before_binary": [], "no_header": [], "no_dataset_file": [], "sealed": []}
    no_summary = []
    labels, baselines = {}, {}
    for m in files:
        if from_csv:
            header, times, waco, fixed = parsed[m]
        else:
            path = os.path.join(a.src, f"{m}.txt")
            if os.path.getmtime(path) < not_before:
                counts["before_binary"] += 1
                skipped["before_binary"].append(m)
                continue
            header, times, waco, fixed = parse_file(path)
        if (waco is None or fixed is None) and from_csv:
            no_summary.append(m)
        elif waco is None or fixed is None:
            counts["incomplete"] += 1
            skipped["incomplete"].append(m)
            continue
        if header is None:
            counts["no_header"] += 1
            skipped["no_header"].append(m)
            continue
        csr = os.path.join(a.dataset, f"{m}.csr")
        if not os.path.exists(csr):
            counts["no_dataset_file"] += 1
            skipped["no_dataset_file"].append(m)
            continue
        if m not in test_set and looks.is_sealed(csr):
            counts["sealed"] += 1
            skipped["sealed"].append(m)
            continue
        if from_csv:
            counts["rows_parsed"] += csv_rows[m]
        else:
            with open(path, errors="replace") as f:
                counts["rows_parsed"] += sum(1 for line in f if SCHED_RE.search(line))
        labels[m] = times
        baselines[m] = (fixed, waco)
    counts["pairs"] = sum(len(t) for t in labels.values())
    counts["duplicate_rows"] = counts["rows_parsed"] - counts["pairs"]
    bad = []
    for m, times in labels.items():
        for s in times:
            try:
                sp.encode_to_vector(sp.parse_schedule_string(s))
            except (ValueError, KeyError, IndexError) as e:
                bad.append((m, s, str(e)))
    if bad:
        raise SystemExit(f"{len(bad)} schedules do not encode in the {a.program} space, e.g. {bad[:3]}")
    counts["no_summary"] = len(no_summary)
    labelled = set(labels)
    validation = [m for m in val_list if m in labelled]
    train = sorted(labelled - test_set - set(validation))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "schedule", "runtime_ms"])
        for m in sorted(labels):
            for s in sorted(labels[m]):
                w.writerow([m, s, repr(labels[m][s])])
    with open(os.path.join(a.out, "baselines.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["matrix", "fixedcsr_ms", "waco_ms"])
        for m in sorted(baselines):
            w.writerow([m] + ["" if x is None else repr(x) for x in baselines[m]])
    for name, names in (("train", train), ("validation", validation), ("test", test), ("total", train + validation)):
        with open(os.path.join(a.out, f"{name}.txt"), "w") as f:
            f.write("".join(f"{n}\n" for n in names))
    rec = {
        "program": a.program, "src": os.path.abspath(a.src), "not_before": a.not_before,
        "source": "csv" if from_csv else "files", "src_sha256": sha256(a.src) if from_csv else None,
        "counts": dict(counts, matrices_labelled=len(labelled), test_labelled=len(labelled & test_set),
                       validation=len(validation), validation_listed=len(val_list), train=len(train),
                       train_pairs=sum(len(labels[m]) for m in train),
                       validation_pairs=sum(len(labels[m]) for m in validation)),
        "skipped": skipped, "no_summary": sorted(no_summary),
        "sha256": {f: sha256(os.path.join(a.out, f)) for f in
                   ("labels.csv", "baselines.csv", "train.txt", "validation.txt", "test.txt", "total.txt")},
        "lists": {"test": {"path": os.path.abspath(a.test_list), "sha256": sha256(a.test_list)},
                  "validation": {"path": os.path.abspath(a.validation_list), "sha256": sha256(a.validation_list)}},
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(os.path.join(a.out, "import.json"), "w") as f:
        json.dump(rec, f, indent=1)
    c = rec["counts"]
    print(f"{c['files']} files: {c['incomplete']} incomplete, {c['before_binary']} before the binary, "
          f"{c['no_dataset_file']} without a dataset file, {c['sealed']} sealed; {c['matrices_labelled']} matrices, {c['pairs']} pairs "
          f"({c['duplicate_rows']} repeated rows folded); train {c['train']} ({c['train_pairs']} pairs), "
          f"validation {c['validation']} of {c['validation_listed']} ({c['validation_pairs']} pairs), "
          f"test {len(test)} ({c['test_labelled']} labelled, not imported)")
    return 0


def cmd_db(a):
    from deeptuner.utils.config import load_yaml
    from deeptuner.utils.execution_db import ExecutionDatabase
    from deeptuner.waco.replay_executor import WacoReplayExecutor
    cfg = load_yaml(a.config)
    system = {**cfg.get("waco", {}), **cfg.get("system", {})}
    if system.get("executor") != "replay":
        raise SystemExit(f"{a.config}: system.executor is {system.get('executor')!r}, not replay")
    ex = WacoReplayExecutor(system)
    table = ex.build(ex.spec["program"])
    ctx = ex.context(table)
    out = os.path.dirname(table)
    splits = {n: set(read_list(os.path.join(out, f"{n}.txt"))) for n in ("train", "validation", "test")}
    keep = splits["train"] | splits["validation"]
    if keep & splits["test"]:
        raise SystemExit("the table's train or validation list shares matrices with its test list")
    if os.path.exists(a.db):
        raise SystemExit(f"{a.db} exists: the import writes a fresh DB")
    dataset = os.path.expandvars(cfg["waco"]["dataset"]["path"])
    db = ExecutionDatabase(a.db)
    db.set_context(ctx)
    db.register_inputs({m: os.path.join(dataset, f"{m}.csr") for m in sorted(keep)})
    counts = {"rows": 0, "inserted": 0, "slow": 0, "test_rows_left_out": 0}
    batch = []

    def flush():
        counts["inserted"] += db.log_executions(batch)
        batch.clear()

    with open(table, newline="") as f:
        for row in csv.DictReader(f):
            counts["rows"] += 1
            m = row["matrix"]
            if m not in keep:
                counts["test_rows_left_out"] += m in splits["test"]
                continue
            ms = float(row["runtime_ms"])
            if ms >= a.max_runtime_ms:
                counts["slow"] += 1
                continue
            batch.append({"system": "waco", "program": ex.spec["program"], "input": m, "schedule": row["schedule"],
                          "runtime_ms": ms})
            if len(batch) >= 20000:
                flush()
    flush()
    rec = {"db": os.path.abspath(a.db), "config": os.path.abspath(a.config), "context": ctx.as_dict(),
           "max_runtime_ms": a.max_runtime_ms, "counts": counts, "db_sha256": sha256(a.db),
           "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(a.db + ".import.json", "w") as f:
        json.dump(rec, f, indent=1)
    print(f"{counts['inserted']} rows into {a.db} under {ctx.platform} {ctx.protocol} NUMCORE {ctx.numcore} "
          f"(build {ctx.build_id[:12]}); {counts['slow']} at or over {a.max_runtime_ms:g} ms left out, "
          f"{counts['test_rows_left_out']} test rows left out")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("src")
    t.add_argument("out")
    t.add_argument("--program", required=True)
    t.add_argument("--not-before", default=None,
                   help="ISO time: files last written earlier are skipped (required for a directory of files)")
    t.add_argument("--test-list", required=True)
    t.add_argument("--validation-list", required=True)
    t.add_argument("--dataset", required=True, help="directory of <matrix>.csr files")
    d = sub.add_parser("db")
    d.add_argument("config")
    d.add_argument("db")
    d.add_argument("--max-runtime-ms", type=float, default=1000.0,
                   help="rows at or over this are left out, as the trainer leaves them out")
    a = ap.parse_args(argv)
    return cmd_table(a) if a.cmd == "table" else cmd_db(a)


if __name__ == "__main__":
    sys.exit(main())
