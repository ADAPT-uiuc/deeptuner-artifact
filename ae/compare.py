"""Compare a tier's results with expected/numbers.tsv and print the tables.

usage: python ae/compare.py MODE [--systems a,b] [--write-expected]
MODE: quick, quick-infer, full, tier2 or tier3; tier2 and tier3 also with the suffix -recorded or -smoke.

Reads $AE_OUT/MODE/<system>/<arm>/ and writes $AE_OUT/MODE/numbers.tsv (every quantity) and
$AE_OUT/MODE/report.tsv (each quantity beside its expected value, with a verdict):
  exact                            equal to 1e-9
  within 5%                        quick-infer: computed from this machine's picks; a pick without a recorded
                                   time is counted and left out
  within timing spread             full, WACO: within full_tolerance_pct of ae/systems.yaml (kernels timed again)
  within tolerance                 full, Halide and TPUGraphs: within the system's tolerance in ae/systems.yaml
  within run-to-run spread         tier 2: speedups 2.5%, shares 0.5 points, labels 10%, rounds 1, hours 10%,
                                   hit rate 2 points; TPUGraphs within its tier2_tolerance_pct
  live: reported, not compared     a SparseTIR speedup timed on this GPU
  no recorded value to compare     SparseTIR's hours: its labels were recorded, not timed
  reported, not compared           tier 2: Halide's numbers, and TPUGraphs' rounds and hours
  not reproduced                   anything else; the exit status is then 1
Halide and TPUGraphs are compared only over the same number of apps or test programs.

--write-expected replaces expected/numbers.tsv with this run's values and keeps each id's `where` column.
"""
import argparse
import csv
import json
import os
import sys

import yaml

AE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(AE, "lib"))
import ae_numbers as N  # noqa: E402  (ae/lib/ae_numbers.py)
import halide_rows  # noqa: E402

EXPECTED = os.path.join(AE, "expected", "numbers.tsv")
RECORDED_RANGE = os.path.join(AE, "expected", "tpugraphs_recorded_range.tsv")
COLS = ["id", "value", "n", "ci95_lo", "ci95_hi", "filled", "where"]
SPREAD = 0.025
LIVE_SPREAD = None
INFER_SPREAD = 0.05
WITHIN_INFER = "within 5%"
MODES = ["quick", "quick-infer", "full"] + [t + r + s for t in ("tier2", "tier3") for r in ("", "-recorded")
                                            for s in ("", "-smoke")]


def arm_eval(s, x, d):
    doc = json.load(open(os.path.join(d, "eval.json")))
    if s["system"] == "tpugraphs":
        note = {}
        for key in ("model", "picks"):
            if os.path.isfile(os.path.join(d, f"{key}.json")):
                note[key] = json.load(open(os.path.join(d, f"{key}.json")))
        return N.tpugraphs_pass(doc["db"], doc["eval_id"]), note
    if s["system"] == "sparsetir":
        return N.sparsetir_eval(os.path.join(d, "eval.json"), x["checkpoint"], "hnsw"), {
            "recall_at_10": doc["checkpoints"][x["checkpoint"]]["hnsw"]["recall_at_10"],
            "times": doc.get("times", "recorded"), "gpu": (doc.get("gpu") or {}).get("name")}
    if "agreement" in doc:            # a recorded pass (quick)
        return N.waco_eval(doc["db"], doc["eval_id"]), {"agreement": doc["agreement"]}
    cp = doc["checkpoints"][x["checkpoint"]]
    return N.waco_eval(doc["db"], cp["eval_id"]), ({"lookup": doc["lookup"]} if "lookup" in doc else {})


def halide_arm(d):
    """One Halide pass over its two references, with what its row says beside the numbers."""
    with open(os.path.join(d, "eval.json")) as f:
        doc = json.load(f)
    e = N.halide_pass(doc["db"], doc["eval_id"], doc["shipped"])
    note = {"session": doc["session"]}
    second = doc["retrained"]
    if second:
        e["retrained"] = N.halide_pass(second["db"], second["eval_id"], second["reference"], shipped=False)["cuts"]
        note["session_retrained"] = second["session"]
    if e["warnings"]:
        note["warnings"] = e["warnings"]
    if os.path.isfile(os.path.join(d, "schedules.json")):       # full mode
        with open(os.path.join(d, "schedules.json")) as f:
            note["schedules"] = json.load(f)
    return e, note


def collect_halide(mode, name, out):
    evals, records, notes = {}, {}, {}
    top = os.path.join(out, mode, name)
    for arm in sorted(os.listdir(top)) if os.path.isdir(top) else []:
        d = os.path.join(top, arm)
        if arm == "shipped" or not os.path.exists(os.path.join(d, "done")):
            continue
        e, note = halide_arm(d)
        notes[f"{name}.{arm}"] = note
        if arm == "shipped2":
            note["spread"] = {k: c["speedup_geomean"] for k, c in e["cuts"].items()}
            continue
        evals[arm] = e
        if os.path.isfile(os.path.join(d, "records.json")):
            with open(os.path.join(d, "records.json")) as f:
                records[arm] = json.load(f)
    return evals, records, notes


def collect(mode, names, spec, out):
    q, notes = {}, {}
    for name in names:
        s = spec["systems"][name]
        if s["system"] == "halide":
            evals, records, mine = collect_halide(mode, name, out)
            notes.update(mine)
            q.update(N.quantities(name, evals, records, "halide"))
            continue
        evals, records = {}, {}
        for arm, x in s["arms"].items():
            d = os.path.join(out, mode, name, arm)
            if not os.path.exists(os.path.join(d, "done")):
                continue
            evals[arm], notes[f"{name}.{arm}"] = arm_eval(s, x, d)
            if x.get("records"):
                records[arm] = json.load(open(os.path.join(d, "records.json")))
        times = {notes[f"{name}.{arm}"].get("times") for arm in evals}
        if len(times) > 1:
            sys.exit(f"{name}: some arms' passes are live and some recorded; a ratio between them means nothing")
        trained_live = mode.startswith("tier") and "-recorded" not in mode and s["system"] == "sparsetir"
        q.update(N.quantities(name, evals, records, "sparsetir-live" if trained_live else s["system"]))
    return q, notes


def read_expected():
    if not os.path.exists(EXPECTED):
        return {}
    with open(EXPECTED) as f:
        return {r["id"]: r for r in csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t")}


RERUN = {"over_": ("rel", 0.025), "share_pct": ("abs", 0.5), "hours_share_pct": ("abs", 0.5), "labels": ("rel", 0.10),
         "fewer": ("rel", 0.10), "rounds": ("abs", 1.0), "collect_h": ("rel", 0.10), "train_h": ("rel", 0.10),
         "total_h": ("rel", 0.10), "hit_rate_last_pct": ("abs", 2.0), "programs": ("rel", 0.10)}


def tpugraphs_spread(s, mode, qid):
    """The relative tolerance systems.yaml gives this quantity, as a fraction; None: it has none."""
    name = qid.split(".")[2]
    pct = None
    if mode == "full" and name in ("topk_err", "over_baseline"):
        pct = s["eval"]["tolerance_pct"]
    elif mode.startswith("tier2"):
        t = s["tier2_tolerance_pct"]
        pct = {"topk_err": t["error"], "over_baseline": t["speedup"], "labels": t["data"],
               "share_pct": t["data"]}.get(name)
    return None if pct is None else pct / 100


def verdict(mode, system_kind, qid, new, exp, live=False, spread=None):
    """The verdict for one quantity. spread: a relative tolerance."""
    if mode.endswith("-smoke"):
        return "smoke: not compared"
    if system_kind == "sparsetir" and qid.rsplit(".", 1)[-1] in N.NOT_TIMED["sparsetir"]:
        return "no recorded value to compare"
    if exp is None:
        return "no expected value"
    if new is None:
        return "not run"
    e = float(exp)
    if abs(new - e) <= 1e-9 * max(1.0, abs(e)):
        return "exact"
    if mode == "quick-infer" and (".over_" in qid or ".topk_err." in qid):
        return WITHIN_INFER if abs(new - e) <= INFER_SPREAD * abs(e) else "not reproduced"
    if system_kind == "tpugraphs":
        if mode.startswith("tier") and qid.split(".")[2] in ("rounds", "total_h"):
            return "reported, not compared"
        if spread is None or abs(new - e) > spread * abs(e):
            return "not reproduced"
        return "within tolerance" if mode == "full" else "within run-to-run spread"
    if mode == "full" and system_kind == "waco" and ".over_" in qid \
            and abs(new / e - 1) <= (spread or SPREAD):
        return "within timing spread"
    if live and ".over_" in qid:
        if LIVE_SPREAD is None:
            return "live: reported, not compared"
        return "within live tolerance" if abs(new / e - 1) <= LIVE_SPREAD else "not reproduced"
    if system_kind == "halide":
        if mode.startswith("tier"):
            return "reported, not compared"
        if ".over_" in qid and mode != "quick" and abs(new / e - 1) <= spread:
            return "within timing spread"
        return "not reproduced"
    if mode.split("-")[0] in ("tier2", "tier3"):
        key = next(k for k in RERUN if k in qid.split(".", 2)[2])
        how, tol = RERUN[key]
        if (abs(new / e - 1) if how == "rel" else abs(new - e)) <= tol:
            return "within run-to-run spread"
    return "not reproduced"


def missed_note(misses, n, expected_n):
    """What a verdict says beside a speedup that some picks had no recorded time for."""
    other_n = "" if expected_n in (None, "") or str(n) == str(expected_n) else f"; N {n}, expected {expected_n}"
    return f" ({misses} pick{'s' if misses != 1 else ''} without a recorded time in this system{other_n})"


def fmt(v):
    return "" if v is None else f"{v:.10g}"


def print_halide(name, mode, q, notes):
    main = "trained" if mode.startswith("tier") else "paper"
    mine = {k.split(".", 1)[1]: v for k, v in notes.items() if k.split(".")[0] == name}
    print("  speedups over the retrained Adams 2019 baseline (retrained) and over Halide's shipped Adams2019 weights\n"
          "  (shipped); each ratio is inside one session, over the apps N counts; printed is the paper's value")
    block = None
    table = halide_rows.rows(name, q.get, main)
    for i, (title, arm, over, cells, n) in enumerate(table):
        if title != block:
            block = title
            print(f"\n  {halide_rows.TITLES[title]}")
            print(f"  {'':<16}{'over':<11}{'Top-1':>16}{'Top-5':>16}{'Top-10':>16}{'N':>5}  session")
        key = {"shipped": "session", "retrained": "session_retrained"}.get(over)
        session = mine.get(arm, {}).get(key, "")
        body = "".join(f"{c:>16}" for c in cells) if len(cells) == 3 else f"{cells[0]:>16}"
        print(f"  {arm:<16}{over:<11}{body}" + (f"{n:>5}  {session}" if len(cells) == 3 else ""))
        # a model's record goes under its last row
        if title == "baseline" or (i + 1 < len(table) and table[i + 1][:2] == (title, arm)):
            continue
        rec = {k: q.get(f"{name}.{arm}.{k}") for k in ("programs", "share_pct", "rounds", "collect_h", "train_h")}
        if rec["programs"]:
            print(f"  {'':<16}record     training programs {rec['programs']['value']:.0f}"
                  + (f", {rec['share_pct']['value']:.2f}% of the reference" if rec["share_pct"] else "")
                  + (f", {rec['rounds']['value']:.0f} rounds" if rec["rounds"] else "")
                  + (f", collection {rec['collect_h']['value']:.2f} h" if rec["collect_h"] else "")
                  + (f", training {rec['train_h']['value']:.2f} h" if rec["train_h"] else ""))
    print_halide_checks(mine)
    if mode.startswith("tier"):
        print("\n  the trained models' numbers are reported beside ours (report.tsv) and not compared")


def print_halide_checks(notes):
    """What this machine's passes say beside the ratios: schedules found again, warnings, the shipped pass twice."""
    for arm, note in notes.items():
        sch = note.get("schedules")
        if sch and sch["compared"]:
            print(f"  {arm:<16}searches here: {sch['same']} of {sch['compared']} found the recorded schedule"
                  + (f" (not {', '.join(sch['differ'][:5])}{', ...' if len(sch['differ']) > 5 else ''})"
                     if sch["differ"] else ""))
        elif sch:
            print(f"  {arm:<16}searches here: not compared with the recorded pass"
                  + (f" ({sch['note']})" if sch.get("note") else ""))
        for w in note.get("warnings", []):
            print(f"  {arm:<16}warning: {w}")
    spread = notes.get("shipped2", {}).get("spread")
    if spread:
        print("  shipped weights, second pass over the first: "
              + ", ".join(f"Top-{k} {v:.2f}" for k, v in spread.items()))


def print_tpugraphs(name, arm, q, note):
    for label, what, digits in (("baseline", "over_baseline", 2), ("error", "topk_err", 4)):
        v = [q.get(f"{name}.{arm}.{what}.top{k}") for k in N.KS]
        if all(v):
            print(f"  {arm:<10}{label:<10}" + "".join(f"{x['value']:>9.{digits}f}" for x in v) + f"{v[0]['n']:>6}")
    rec = {k: q.get(f"{name}.{arm}.{k}") for k in N.TPUGRAPHS_RECORD_FIELDS}
    if rec["labels"]:
        print(f"  {arm:<10}record    labels read {rec['labels']['value']:.0f}, {rec['share_pct']['value']:.2f}% of the "
              f"training configurations, {rec['rounds']['value']:.0f} rounds, {rec['total_h']['value']:.2f} h")
    m = note.get("model")
    if m:
        errs = lambda x: " / ".join(f"{v:.4f}" for v in x)
        print(f"  {arm:<10}model     round {m['round']} of {m['rounds']} (lowest validation Top-1 error, "
              f"{m['val_top1_err']:.4f}); test error in training {errs(m['test_topk_err'])}, the last round's "
              f"{errs(m['last']['test_topk_err'])}")
    p = note.get("picks")
    if p:
        print(f"  {arm:<10}picks here: {p['same']} of {p['compared']} test programs have the recorded picks"
              + (f"; {p['other_data']} have other data than recorded: check the prepared data" if p["other_data"]
                 else ""))


def print_recorded_range(path=None):
    """Earlier recorded runs of the same settings: other models than the shipped ones, so nothing is compared."""
    path = path or RECORDED_RANGE
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = list(csv.DictReader((l for l in f if not l.startswith("#")), delimiter="\t"))
    print("  earlier recorded runs of these settings (not the shipped models; shown, not compared), lowest to highest:")
    for arm in dict.fromkeys(r["arm"] for r in rows):
        for what, label, digits in (("topk_err", "error", 4), ("over_recorded_reference", "speedup", 2)):
            mine = {int(r["k"]): r for r in rows if (r["arm"], r["quantity"]) == (arm, what)}
            if mine:
                print(f"  {arm:<10}{label:<10}" + ", ".join(
                    f"Top-{k} {float(mine[k]['lowest']):.{digits}f} to {float(mine[k]['highest']):.{digits}f}"
                    for k in N.KS) + f" ({mine[N.KS[0]]['count']} {mine[N.KS[0]]['of']}, N = {mine[N.KS[0]]['n']})")


def print_lookup(arm, lk):
    """WACO quick-infer: how many of this machine's picks the recorded pass had a time for, and where it had none."""
    c, hit, n = lk["agreement"]["counts"], lk["matrices_with_miss"], lk["agreement"]["n"]
    print(f"  {arm:<10}picks looked up: {lk['picks']}; with a recorded time: {lk['hits']}; without: {lk['misses']}"
          + (f" (matrices: {len(hit)} of {n}; the numbers are computed from the picks that have one)" if hit
             else "")
          + f"; matrices with the recorded picks in the recorded order: {c['same']} of {n}"
          + ("" if lk["agreement"]["all_same"] else f" ({c})"))
    for m in hit[:20]:
        print(f"  {'':<10}  {m}: picks without a recorded time: {len(lk['missed'][m])}")
    if len(hit) > 20:
        print(f"  {'':<10}  and {len(hit) - 20} more matrices (notes.json lists them)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--systems", default="all")
    ap.add_argument("--write-expected", action="store_true")
    a = ap.parse_args()
    spec = yaml.safe_load(open(os.path.join(AE, "systems.yaml")))
    names = list(spec["systems"]) if a.systems == "all" else a.systems.split(",")
    out = os.path.abspath(os.environ.get("AE_OUT") or os.path.join(AE, "out"))
    q, notes = collect(a.mode, names, spec, out)
    exp = read_expected()
    os.makedirs(os.path.join(out, a.mode), exist_ok=True)
    rows = []
    misses = {name: sum((n.get("lookup") or {}).get("misses", 0) for k, n in notes.items() if k.split(".")[0] == name)
              for name in names}
    for qid in sorted(set(q) | {i for i in exp if i.split(".")[0] in names}):
        x = q.get(qid) or {}
        sysd = spec["systems"][qid.split(".")[0]]
        kind = sysd["system"]
        spread = sysd["apps"]["tolerance_pct"] / 100 if kind == "halide" else None
        if kind == "tpugraphs":
            spread = tpugraphs_spread(sysd, a.mode, qid)
        elif kind == "waco" and "full_tolerance_pct" in sysd:
            spread = sysd["full_tolerance_pct"] / 100
        ci = x.get("ci95") or [None, None]
        rows.append({"id": qid, "value": fmt(x.get("value")), "n": x.get("n", ""), "ci95_lo": fmt(ci[0]),
                     "ci95_hi": fmt(ci[1]), "filled": x.get("filled", ""), "where": (exp.get(qid) or {}).get("where", ""),
                     "expected": (exp.get(qid) or {}).get("value", ""),
                     "verdict": verdict(a.mode, kind, qid, x.get("value"), (exp.get(qid) or {}).get("value"),
                                        any(n.get("times") == "live" for k, n in notes.items()
                                            if k.split(".")[0] == qid.split(".")[0]), spread)})
        if misses[qid.split(".")[0]] and ".over_" in qid and x.get("value") is not None:
            rows[-1]["verdict"] += missed_note(misses[qid.split(".")[0]], x.get("n"), (exp.get(qid) or {}).get("n"))
        if (kind in ("halide", "tpugraphs") and rows[-1]["verdict"].startswith("within")
                and (".over_" in qid or ".topk_err." in qid)
                and str(x.get("n")) != exp[qid].get("n")):
            rows[-1]["verdict"] = "not reproduced"
    with open(os.path.join(out, a.mode, "numbers.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(r for r in rows if r["value"])
    with open(os.path.join(out, a.mode, "report.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS + ["expected", "verdict"], delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    json.dump(notes, open(os.path.join(out, a.mode, "notes.json"), "w"), indent=1)
    if a.write_expected:
        keep = {i: r for i, r in exp.items() if i.split(".")[0] not in names}
        os.makedirs(os.path.dirname(EXPECTED), exist_ok=True)
        with open(EXPECTED, "w", newline="") as f:
            f.write("# written by ae/compare.py --write-expected from the canonical passes; see ae/README.md\n")
            w = csv.DictWriter(f, fieldnames=COLS, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            w.writerows(sorted(list(keep.values()) + [r for r in rows if r["value"]], key=lambda r: r["id"]))
        print(f"{EXPECTED}: {sum(1 for r in rows if r['value'])} values written for {', '.join(names)}")
    for name in names:
        print(f"\n{name} ({a.mode})")
        if spec["systems"][name]["system"] == "halide":
            print_halide(name, a.mode, q, notes)
            continue
        if spec["systems"][name]["system"] == "sparsetir":
            mine = [n for k, n in notes.items() if k.split(".")[0] == name]
            gpus = sorted({str(n.get("gpu")) for n in mine if n.get("times") == "live"})
            print(f"  times: {'live on ' + ', '.join(gpus) if gpus else 'recorded (lookups in the shipped sweep; modelled)'}")
        print(f"  {'arm':<10}{'over':<10}{'Top-1':>9}{'Top-5':>9}{'Top-10':>9}{'N':>6}")
        for arm in spec["systems"][name]["arms"]:
            if spec["systems"][name]["system"] == "tpugraphs":
                print_tpugraphs(name, arm, q, notes.get(f"{name}.{arm}") or {})
                continue
            v = [q.get(f"{name}.{arm}.over_baseline.top{k}") for k in N.KS]
            if all(v):
                print(f"  {arm:<10}{'baseline':<10}" + "".join(f"{x['value']:>9.2f}" for x in v) + f"{v[0]['n']:>6}")
            rec = {k: q.get(f"{name}.{arm}.{k}") for k in ("labels", "share_pct", "rounds", "collect_h", "train_h")}
            if rec["labels"]:
                which = "training labels" if (spec["systems"][name].get("reference") or {}).get("counts") == "train" \
                    else "labels"
                print(f"  {arm:<10}record    {which} {rec['labels']['value']:.0f}"
                      + (f", {rec['share_pct']['value']:.2f}% of the reference" if rec["share_pct"] else "")
                      + (f", {rec['rounds']['value']:.0f} rounds" if rec["rounds"] else "")
                      + (f", collection {rec['collect_h']['value']:.1f} h" if rec["collect_h"] else "")
                      + (f", training {rec['train_h']['value']:.2f} h" if rec["train_h"] else ""))
            n = notes.get(f"{name}.{arm}") or {}
            if "agreement" in n:
                c = n["agreement"]["counts"]
                print(f"  {arm:<10}picks re-ranked here: {c['same']} of {n['agreement']['n']} the same"
                      + ("" if n["agreement"]["all_same"] else f" ({c})"))
                for m, how in list(n["agreement"].get("not_same", {}).items())[:20]:
                    p = (n["agreement"].get("picks") or {}).get(m)
                    where = ""
                    if p:
                        pos = [i + 1 for i, (x, y) in enumerate(zip(p["recorded"], p["predicted"])) if x != y]
                        where = f" at ranks {', '.join(map(str, pos))}" if pos else ""
                    print(f"  {'':<10}  {m}: {how}{where}")
            if "lookup" in n:
                print_lookup(arm, n["lookup"])
        if spec["systems"][name]["system"] == "tpugraphs":
            print_recorded_range()
    counts = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    if a.mode == "quick-infer" and any(misses.values()):
        print("\npicks without a recorded time: " + ", ".join(f"{k} {v}" for k, v in misses.items() if v)
              + "; they are never timed or filled, and the speedups are computed from the other picks")
    print("\n" + ", ".join(f"{v}: {c}" for v, c in sorted(counts.items())))
    print(f"tables: {os.path.join(out, a.mode, 'report.tsv')}")
    return 1 if any(v.startswith("not reproduced") for v in counts) else 0


if __name__ == "__main__":
    sys.exit(main())
