"""Tier 2: train DeepTuner's two arms with live data collection, score them on every test input, and compare
them with the shipped full-data baseline scored on the same machine.

usage: python ae/lib/tier2.py SYSTEM [--smoke] [--recorded] [--tier tier3]
env:   AE_DATA (with the training inputs: ae/data/fetch.sh --train), AE_OUT, WACO_HOME (WACO),
       SPARSETIR_PYTHON (SparseTIR), TPUGRAPHS_PYTHON and TPUGRAPHS_DATA (TPUGraphs)

DT-I is trained first, then DT-U capped at DT-I's rounds. Every label is measured here: WACO on this CPU (days
per arm on 64 cores), SparseTIR on this GPU, Halide by benchmarking under its stack's Python. TPUGraphs reads
its labels from the prepared data. The baseline's pass is tier 1's full mode, run first if it has not been.
An interrupted WACO or SparseTIR arm continues from its last finished round; a Halide or TPUGraphs arm starts over.

--recorded   SparseTIR only: every time comes from the shipped sweep tables (modelled); writes under
             $AE_OUT/<tier>-recorded and compares with tier 1's quick baseline.
--smoke      a short run on small inputs: it shows that the pipeline runs and gives no paper number.
--tier tier3 used by ae/lib/tier3.py: writes under $AE_OUT/tier3 and compares with the baseline trained there.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import yaml

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(AE)
sys.path.insert(0, os.path.join(AE, "lib"))
import tier1  # noqa: E402

ARMS = ("DT-I", "DT-U")
HALIDE_SMOKE = os.path.join(REPO, "configs", "halide_smoke.yaml")
HALIDE_SMOKE_TRIALS = 2


def run_dir(model_dir):
    found = [os.path.dirname(p) for p in glob.glob(os.path.join(model_dir, "*", "al_run_stats.json"))]
    started = [p for p in glob.glob(os.path.join(model_dir, "*")) if os.path.isdir(p)]
    return (found[0] if len(found) == 1 else None), started


def job_config(s, arm, x, d, smoke, cap, recorded=False):
    cfg = yaml.safe_load(open(os.path.join(AE, x["train_config"])))
    sec = cfg[s["system"]]
    sec.setdefault("training", {})["model_save_dir"] = os.path.join(d, "model")
    cfg.setdefault("system", {})["schedules_dir"] = os.path.join(d, "schedules")
    if s["system"] == "sparsetir":
        cfg["system"].pop("executor", None)
        if not recorded:
            cfg["system"]["executor"] = "live"
    if smoke:
        sec["training_data"]["path"] = "${AE_DATA}/" + s["smoke"]["lists"]
        sec["training_data"].pop("headers", None)
        sec["training"]["num_epochs"] = s["smoke"]["rounds"]
    if cap is not None:
        sec["training"]["num_epochs"] = cap
    p = os.path.join(d, "config.yaml")
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
    return p


def eval_config(s, x, d):
    """The canonical pass's config with the arm's own model settings and training list (d/config.yaml)."""
    cfg = yaml.safe_load(open(os.path.join(AE, x["config"])))
    run = yaml.safe_load(open(os.path.join(d, "config.yaml")))[s["system"]]
    trained = (run.get("training") or {}).get("model")
    sec = cfg[s["system"]].setdefault("training", {})
    sec.pop("model", None)
    if trained is not None:
        sec["model"] = trained
    lists = run.get("training_data") or {}
    if "path" in lists:
        mine = cfg[s["system"]].setdefault("training_data", {})
        mine["path"] = lists["path"]
        mine.pop("headers", None)
        if "headers" in lists:
            mine["headers"] = lists["headers"]
    p = os.path.join(d, "eval.yaml")
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
    return p


def halide_python():
    """The stack's Python, which has the torch a Halide run trains with."""
    sys.path.insert(0, REPO)
    from deeptuner.systems.halide import build
    try:
        shared = build.stack_dirs()["HALIDE_STACK_SHARED"]
    except build.Refused as e:
        sys.exit(f"halide: {e}")
    py = os.path.join(shared, "venv", "bin", "halide-py")
    if not os.path.isfile(py):
        sys.exit(f"halide: no {py}: build the stack first (ae/README.md)")
    return py


def halide_job_config(x, d, smoke):
    """The arm's config with its run directories under d/model; a smoke run takes configs/halide_smoke.yaml's counts."""
    cfg = yaml.safe_load(open(os.path.join(AE, x["train_config"])))
    sec = cfg["halide"]
    sec["paths"]["output"] = os.path.join(d, "model")
    if smoke:
        small = yaml.safe_load(open(HALIDE_SMOKE))["halide"]["training"]
        t = sec["training"]
        t["num_epochs"], t["internal_epochs"] = small["num_epochs"], small["internal_epochs"]
        for policy in ("bootstrap", "train", "val"):
            mine, theirs = t["sampling"][policy], small["sampling"][policy]
            mine["schedule"] = theirs["schedule"]
            if policy == "val":
                continue
            novel, extra = theirs["program"]["num_programs"], theirs["program"]["num_random_programs"]
            if "num_random_programs" in mine["program"]:
                mine["program"].update(num_programs=novel, num_random_programs=extra)
            else:
                mine["program"]["num_programs"] = novel + extra
    p = os.path.join(d, "config.yaml")
    yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
    return p


def halide_weights(rd):
    """The weights a finished run ends with: the snapshot entering the round after its last."""
    rounds = int(json.load(open(os.path.join(rd, "al_run_stats.json")))["epochs_completed"])
    pattern = os.path.join(rd, "logs", "run_*", "model_snapshots", f"entering_epoch_{rounds:03d}",
                           "weights_torchscript.pt")
    found = glob.glob(pattern)
    if len(found) != 1:
        sys.exit(f"halide: expected one final weights file at {pattern}, found {len(found)}")
    return found[0]


def halide_tier2(name, s, smoke, out, env):
    tier1.halide_check(name, s)
    missing = [a for a in ARMS if a not in s["train_configs"]]
    if missing:
        sys.exit(f"{name}: tier 2 trains both arms; systems.yaml has no train_configs for {', '.join(missing)}")
    tier = "tier2" + ("-smoke" if smoke else "")
    top = os.path.join(out, tier, name)
    python = halide_python()
    env = {k: v for k, v in env.items() if k != "DEEPTUNER_DB"}  # a Halide run keeps its DB in its run directory
    runs = {}
    for arm in ARMS:
        x = {"train_config": s["train_configs"][arm]}
        d = os.path.join(top, arm)
        os.makedirs(d, exist_ok=True)
        model = os.path.join(d, "model")
        if not os.path.exists(os.path.join(d, "trained")):
            if os.path.isdir(model):
                os.replace(model, f"{model}.incomplete.{int(time.time())}")
            cmd = [python, "-m", "deeptuner.cli", "train", "activelearn", "halide", "--config",
                   halide_job_config(x, d, smoke), "--program", "all"]
            tier1.log(f"{name} {arm}: training with live benchmarking (log {os.path.relpath(d, out)}/train.log)")
            rc = tier1.run(cmd, os.path.join(d, "train.log"), env)
            if rc != 0:
                sys.exit(f"{name} {arm}: training stopped (exit {rc}); see {d}/train.log. Run the command again to "
                         f"train this arm from the start")
            open(os.path.join(d, "trained"), "w").write(time.strftime("%FT%T\n"))
        runs[arm], _ = run_dir(model)
        if runs[arm] is None:
            sys.exit(f"{name} {arm}: expected one finished run under {model}")
    trials = HALIDE_SMOKE_TRIALS if smoke else s["apps"]["trials"]
    db = os.path.join(top, "apps.sqlite")
    retrained = tier1.halide_models(s)[0]
    refs = {"shipped": None, "retrained": None}
    for arm in ("shipped", "retrained") + ARMS:
        d = os.path.join(top, arm)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "done")):
            tier1.log(f"{name} {arm}: benchmarked before, skipped")
            if arm in refs:
                refs[arm] = tier1.halide_reference(d)
            continue
        if arm == "shipped":
            eval_id = tier1.halide_bench(name, arm, d, db, trials, env)
        elif arm == "retrained":
            x = s["models"][retrained]
            eval_id = tier1.halide_bench(name, arm, d, db, trials, env,
                                         weights=tier1.halide_weights_file(name, retrained, env["AE_DATA"], x),
                                         pass_name=x["recorded"][0]["name"], reference=refs["shipped"])
        else:
            eval_id = tier1.halide_bench(name, arm, d, db, trials, env, weights=halide_weights(runs[arm]),
                                         pass_name=arm.replace("-", ""), reference=refs["shipped"])
            tier1.halide_records(name, s, runs[arm], d, env)
        if arm in refs:
            refs[arm] = eval_id
        tier1.halide_done(d, tier1.halide_here(arm, db, eval_id, refs), run_dir=runs.get(arm))
    return subprocess.call([sys.executable, os.path.join(AE, "compare.py"), tier, "--systems", name],
                           cwd=REPO, env=env)


def tpugraphs_model(rd):
    """(round, weights) of the lowest validation Top-1 error; a tie at four decimals goes to the first round."""
    with open(os.path.join(rd, "al_run_stats.json")) as f:
        rounds = int(json.load(f)["epochs_completed"])
    recs = []
    for path in glob.glob(os.path.join(rd, "training", "round_*.json")):
        with open(path) as f:
            recs.append(json.load(f))
    recs.sort(key=lambda r: r["round"])
    if not recs or [r["round"] for r in recs] != list(range(rounds)):
        sys.exit(f"tpugraphs: {rd} ran {rounds} rounds and records {[r['round'] for r in recs]}")
    last_pass = [r["passes"][-1] for r in recs]
    errors = [p["val"]["topk_err"][0] for p in last_pass]
    best = min(range(rounds), key=lambda i: float(f"{errors[i]:.4f}"))
    weights = os.path.join(rd, "rounds", f"round_{best}.pth")
    if not os.path.isfile(weights):
        sys.exit(f"tpugraphs: no weights of round {best} at {weights}")
    return {"round": best, "rounds": rounds, "val_top1_err": errors[best], "weights": weights,
            "test_topk_err": last_pass[best]["test"]["topk_err"],
            "last": {f"{k}_topk_err": last_pass[-1][k]["topk_err"] for k in ("val", "test")},
            "total_labels": recs[-1]["selection"]["total_labels"]}


def tpugraphs_tier2(name, s, smoke, data, out, env):
    tier1.tpugraphs_check(name, s)
    python = tier1.tpugraphs_python(f"{name}: tier 2")
    prepared = tier1.tpugraphs_data(f"{name}: tier 2")
    env = {k: v for k, v in env.items() if k != "DEEPTUNER_DB"}     # a run keeps its DB in its run directory
    tier = "tier2" + ("-smoke" if smoke else "")
    top = os.path.join(out, tier, name)
    os.makedirs(top, exist_ok=True)
    small = None
    if smoke:
        small = os.path.join(top, "slice")
        cmd = [python, os.path.join(REPO, "systems", "tpugraphs", "make_slice.py"), prepared, small]
        if tier1.run(cmd, os.path.join(top, "slice.log"), env) != 0:
            sys.exit(f"{name}: the slice could not be made; see {top}/slice.log")
    models = {}
    for arm in ARMS:
        d = os.path.join(top, arm)
        os.makedirs(d, exist_ok=True)
        model = os.path.join(d, "model")
        if not os.path.exists(os.path.join(d, "trained")):
            if os.path.isdir(model):
                os.replace(model, f"{model}.incomplete.{int(time.time())}")
            cmd = [python, "-m", "deeptuner.cli", "train", "activelearn", "tpugraphs", "--config",
                   tier1.tpugraphs_config(arm, d, model, small, smoke), "--program", "tile"]
            tier1.log(f"{name} {arm}: training (log {os.path.relpath(d, out)}/train.log)")
            rc = tier1.run(cmd, os.path.join(d, "train.log"), env)
            rd, _ = run_dir(os.path.join(model, "checkpoints"))
            if rc != 0 or rd is None:
                sys.exit(f"{name} {arm}: training stopped (exit {rc}); see {d}/train.log. Run the command again to "
                         f"train this arm from the start")
            tier1.tpugraphs_records(name, s, arm, rd, d)        # refuses a run that stopped on an error
            open(os.path.join(d, "trained"), "w").write(time.strftime("%FT%T\n"))
        rd, _ = run_dir(os.path.join(model, "checkpoints"))
        if rd is None:
            sys.exit(f"{name} {arm}: expected one finished run under {model}")
        models[arm] = tpugraphs_model(rd)
        if not smoke and models[arm]["total_labels"] != s["reference"]["labels"]:
            sys.exit(f"{name} {arm}: the training data has {models[arm]['total_labels']} configurations, "
                     f"systems.yaml says {s['reference']['labels']}: check the prepared data")
        with open(os.path.join(d, "model.json"), "w") as f:
            json.dump(models[arm], f, indent=1)
    for arm in ("baseline",) + ARMS:
        d = os.path.join(top, arm)
        os.makedirs(d, exist_ok=True)
        if os.path.exists(os.path.join(d, "done")):
            tier1.log(f"{name} {arm}: scored before, skipped")
            continue
        x = s["arms"][arm]
        if arm == "baseline":
            weights = tier1.tpugraphs_weights(name, arm, data, x)
            cfg = tier1.tpugraphs_config(arm, d, os.path.join(d, "run"), small, smoke)
            if x["records"]:
                tier1.tpugraphs_records(name, s, arm, os.path.join(data, x["run"]), d)
        else:
            weights = models[arm]["weights"]
            cfg = os.path.join(d, "config.yaml")
        db, eval_id = tier1.tpugraphs_eval(name, arm, d, python, cfg, weights, env)
        tier1.tpugraphs_done(d, db, eval_id, weights=weights)
    return subprocess.call([sys.executable, os.path.join(AE, "compare.py"), tier, "--systems", name],
                           cwd=REPO, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--recorded", action="store_true")
    ap.add_argument("--tier", choices=["tier2", "tier3"], default="tier2")
    a = ap.parse_args()
    data = os.environ.get("AE_DATA")
    if not data or not os.path.isdir(data):
        sys.exit("export AE_DATA=<the downloaded data directory> (ae/data/fetch.sh --train)")
    data = os.path.abspath(data)
    out = os.path.abspath(os.environ.get("AE_OUT") or os.path.join(AE, "out"))
    spec = yaml.safe_load(open(os.path.join(AE, "systems.yaml")))
    if a.system not in spec["systems"]:
        sys.exit(f"unknown system {a.system!r}; one of: {', '.join(spec['systems'])}")
    s = spec["systems"][a.system]
    if a.recorded and s["system"] == "tpugraphs":
        sys.exit("--recorded is SparseTIR's: TPUGraphs' labels are always read from the dataset")
    if a.recorded and s["system"] != "sparsetir":
        sys.exit("--recorded is SparseTIR's: WACO has no recorded labels to train from")
    live = s["system"] == "sparsetir" and not a.recorded
    if live:
        tier1.sparsetir_python(f"{a.system}: {a.tier}")
    tier = a.tier + ("-recorded" if a.recorded else "") + ("-smoke" if a.smoke else "")
    env = dict(os.environ, AE_DATA=data, DEEPTUNER_LOOKS=os.path.join(out, "looks.jsonl"),
               DEEPTUNER_SEALED=os.environ.get("DEEPTUNER_SEALED") or os.path.join(data, "sealed", "patterns.sha256"),
               PYTHONPATH=REPO + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    if s["system"] == "halide":
        if a.tier == "tier3":
            sys.exit(f"{a.system}: there is no tier 3 script for Halide (ae/README.md)")
        sys.exit(halide_tier2(a.system, s, a.smoke, out, env))
    if s["system"] == "tpugraphs":
        if a.tier == "tier3":
            sys.exit(f"{a.system}: there is no tier 3 script for TPUGraphs (ae/README.md)")
        sys.path.insert(0, REPO)
        sys.exit(tpugraphs_tier2(a.system, s, a.smoke, data, out, env))
    if s["system"] == "waco":
        tier1.log(f"WACO build: NUMCORE {tier1.waco_build().get('numcore')}")
    cap = None
    for arm in ARMS:
        x = s["arms"][arm]
        d = os.path.join(out, tier, a.system, arm)
        os.makedirs(d, exist_ok=True)
        if not os.path.exists(os.path.join(d, "trained")):
            cfg = job_config(s, arm, x, d, a.smoke, cap if arm == "DT-U" else None, a.recorded)
            done, started = run_dir(os.path.join(d, "model"))
            cmd = [sys.executable, "-m", "deeptuner.cli", "train", "activelearn", s["system"], "--config", cfg,
                   "--program", s["program"], "--seed", str(x.get("seed", 42))]
            if started:
                cmd += ["--resume", started[0]]
            e = dict(env, DEEPTUNER_DB=os.path.join(d, "db.sqlite"))
            tier1.log(f"{a.system} {arm}: training with live collection (log {os.path.relpath(d, out)}/train.log)")
            rc = tier1.run(cmd, os.path.join(d, "train.log"), e)
            if rc != 0:
                sys.exit(f"{a.system} {arm}: training stopped (exit {rc}); run the command again to continue it")
            open(os.path.join(d, "trained"), "w").write(time.strftime("%FT%T\n"))
        rd, _ = run_dir(os.path.join(d, "model"))
        if arm == "DT-I":
            cap = int(json.load(open(os.path.join(rd, "al_run_stats.json")))["epochs_completed"])
            tier1.log(f"{a.system} DT-I: {cap} rounds; DT-U is capped there")
        if not os.path.exists(os.path.join(d, "done")):
            ev = dict(x, run=os.path.relpath(rd, data) if rd.startswith(data) else rd, checkpoint="final")
            cfg_eval = eval_config(s, x, d)
            e = dict(env, DEEPTUNER_DB=os.path.join(d, "eval.sqlite"))
            if s["system"] == "waco":
                cmd = tier1.waco_cmd(s, dict(ev, run=rd), "full", data, d, cfg_eval)
            else:
                cmd = tier1.sparsetir_cmd(s, dict(ev, run=rd), data, d, cfg_eval, live=live)
            tier1.log(f"{a.system} {arm}: test pass")
            if tier1.run(cmd, os.path.join(d, "eval.log"), e) != 0:
                sys.exit(f"{a.system} {arm}: the test pass failed; see {d}/eval.log")
            rcmd = tier1.records_cmd(a.system, rd, os.path.join(d, "records.json"), s.get("reference") or {})
            if tier1.run(rcmd, os.path.join(d, "records.log"), env) != 0:
                sys.exit(f"{a.system} {arm}: the run record could not be read; see {d}/records.log")
            json.dump({"run_dir": rd}, open(os.path.join(d, "done"), "w"))
    if a.tier == "tier3":
        if not os.path.exists(os.path.join(out, tier, a.system, "baseline", "done")):
            sys.exit(f"{a.system}: tier 3's baseline is not scored yet (ae/lib/tier3.py runs it first)")
    elif not a.smoke:
        mode = "quick" if a.recorded else "full"
        rc = subprocess.call([sys.executable, os.path.join(AE, "lib", "tier1.py"), a.system, mode], cwd=REPO, env=env)
        if rc not in (0, 1):
            sys.exit(rc)
        b = os.path.join(out, tier, a.system, "baseline")
        if not os.path.lexists(b):
            os.symlink(os.path.join(out, mode, a.system, "baseline"), b)
    sys.exit(subprocess.call([sys.executable, os.path.join(AE, "compare.py"), tier, "--systems", a.system],
                             cwd=REPO, env=env))


if __name__ == "__main__":
    main()
