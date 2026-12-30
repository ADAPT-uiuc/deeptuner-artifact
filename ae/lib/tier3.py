"""Tier 3: train the full-data baseline from labels made on this machine, score it on every test input, then
run tier 2 (DT-I and DT-U with live collection) against it.

usage: python ae/lib/tier3.py SYSTEM [--smoke] [--recorded]
env:   AE_DATA (ae/data/fetch.sh --tier3 DIR: the schedule files and the full-data matrices), AE_OUT,
       WACO_HOME (WACO), SPARSETIR_PYTHON (SparseTIR)

WACO (each step continues where it stopped):
  1. time every line of each training and validation matrix's schedule file on this CPU (months on 64 cores)
  2. export the timings as a label table
  3. import it as a replay DB; labels of 1,000 ms or more are left out
  4. train the baseline on it
  5. score its last epoch's weights on every test matrix, timed here
SparseTIR (each step continues where it stopped):
  1. build and time every configuration on each training and validation matrix on this GPU
  2. train the baseline on those labels
  3. score it on every test matrix, its picks timed here

--recorded   SparseTIR only: skips step 1 and takes every time from the shipped sweep tables (modelled), here
             and in tier 2; writes under $AE_OUT/tier3-recorded.
--smoke      the same steps on a few small matrices, then tier 2's smoke; it gives no paper number.
"""
import argparse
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
import tier2  # noqa: E402

SMOKE = {"train": 4, "validation": 2}
SPARSETIR_SMOKE = {"train": 3, "validation": 1}


def read(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def write_list(path, names):
    with open(path, "w") as f:
        f.writelines(f"{m}\n" for m in names)


def smoke_lists(data, s, lists, schedules, d):
    """The smallest training and validation matrices with a schedule file, and tier 2's smoke test matrices."""
    os.makedirs(d, exist_ok=True)
    size = lambda m: os.path.getsize(os.path.join(data, "matrices", f"{m}.csr"))
    pick = {}
    for split in SMOKE:
        have = [m for m in read(os.path.join(lists, f"{split}.txt"))
                if os.path.exists(os.path.join(schedules, f"{m}.txt"))]
        pick[split] = sorted(have, key=size)[:SMOKE[split]]
    pick["test"] = read(os.path.join(data, s["smoke"]["lists"], "test.txt"))
    for split, names in pick.items():
        write_list(os.path.join(d, f"{split}.txt"), names)
    write_list(os.path.join(d, "total.txt"), pick["train"] + pick["validation"])
    return d


def step(name, marker, cmd, logf, env):
    """Run one step unless its marker exists; a failed step stops tier 3 (run it again to continue)."""
    if os.path.exists(marker):
        return
    tier1.log(name)
    rc = tier1.run(cmd, logf, env)
    if rc != 0:
        sys.exit(f"{name}: exit {rc}; see {logf}. Run tier 3 again to continue from here.")
    with open(marker, "w") as f:
        f.write(time.strftime("%FT%T\n"))


def config(src, edit, dest):
    cfg = yaml.safe_load(open(src))
    edit(cfg)
    with open(dest, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return dest


def waco_baseline(a, s, data, b, env):
    t3 = s.get("tier3")
    if not t3:
        sys.exit(f"{a.system}: no tier 3 data in ae/systems.yaml")
    schedules = os.path.join(data, t3["schedules"])
    if not os.path.isdir(schedules):
        sys.exit(f"{schedules} is missing: ae/data/fetch.sh DEST --tier3 DIR")
    build = tier1.waco_build()
    tier1.log(f"WACO build: NUMCORE {build.get('numcore')}, {build.get('platform_class')}")
    lists = os.path.join(data, t3["lists"])
    if a.smoke:
        lists = smoke_lists(data, s, lists, schedules, os.path.join(b, "lists"))
    live = yaml.safe_load(open(os.path.join(AE, s["arms"]["DT-I"]["train_config"])))["system"]

    def measuring(cfg):
        cfg["system"] = dict(live)
        cfg["waco"]["training_data"]["path"] = lists
        if a.smoke:
            cfg["waco"]["training_data"].pop("headers", None)
    base_cfg = os.path.join(AE, t3["train_config"])
    mcfg = config(base_cfg, measuring, os.path.join(b, "measure.yaml"))
    db = os.path.join(b, "labels.sqlite")
    step("1/5 timing every schedule file's lines on this CPU", os.path.join(b, "measured"),
         [sys.executable, "-m", "deeptuner.cli", "schedule-files", "measure", "waco", "--config", mcfg,
          "--program", s["program"], "--db", db, "--schedules", schedules, "--save-dir", os.path.join(b, "measure")],
         os.path.join(b, "measure.log"), env)
    table = os.path.join(b, "table")
    step("2/5 exporting the timings as a label table", os.path.join(b, "exported"),
         [sys.executable, "-m", "deeptuner.cli", "schedule-files", "export", "waco", "--config", mcfg,
          "--program", s["program"], "--db", db, "--out", table], os.path.join(b, "export.log"), env)
    replay = json.load(open(os.path.join(table, "import.json")))["replay"]

    def training(cfg):
        cfg["system"] = {"name": "waco", "executor": "replay", "replay": replay,
                         "schedules_dir": os.path.join(b, "schedules")}
        cfg["waco"]["training_data"]["path"] = table
        if a.smoke:
            cfg["waco"]["training_data"].pop("headers", None)
        cfg["waco"]["training"]["model_save_dir"] = os.path.join(b, "model")
    tcfg = config(base_cfg, training, os.path.join(b, "train.yaml"))
    rdb = os.path.join(b, "replay.sqlite")
    step("3/5 importing the table as a replay DB", os.path.join(b, "imported"),
         [sys.executable, os.path.join(REPO, "scripts", "import_waco_labels.py"), "db", tcfg, rdb],
         os.path.join(b, "import.log"), env)
    step("4/5 training the baseline", os.path.join(b, "trained"),
         [sys.executable, "-m", "deeptuner.cli", "train", "pretrain", "waco", "--config", tcfg,
          "--program", s["program"]], os.path.join(b, "train.log"), dict(env, DEEPTUNER_DB=rdb))
    runs = [os.path.join(b, "model", r) for r in os.listdir(os.path.join(b, "model"))
            if os.path.isdir(os.path.join(b, "model", r))]
    if len(runs) != 1:
        sys.exit(f"{b}/model holds {len(runs)} runs; expected one")
    x = s["arms"]["baseline"]
    kept = "final_model.pth" if x["checkpoint"] == "final" else os.path.join("rounds", f"{x['checkpoint']}.pth")
    if not os.path.exists(os.path.join(runs[0], kept)):
        sys.exit(f"{runs[0]}: no {x['checkpoint']} weights (the baseline keeps its last epoch's)")

    trained = yaml.safe_load(open(tcfg))["waco"]["training"].get("model")

    def scoring(cfg):  # the training config's model settings
        cfg["waco"]["training_data"]["path"] = table
        if a.smoke:
            cfg["waco"]["training_data"].pop("headers", None)
        cfg["waco"].setdefault("training", {}).pop("model", None)
        if trained is not None:
            cfg["waco"]["training"]["model"] = trained
    ecfg = config(os.path.join(AE, x["config"]), scoring, os.path.join(b, "eval.yaml"))
    step("5/5 scoring the baseline on every test matrix (timed here)", os.path.join(b, "scored"),
         tier1.waco_cmd(s, dict(x, run=runs[0]), "full", data, b, ecfg), os.path.join(b, "eval.log"),
         dict(env, DEEPTUNER_DB=os.path.join(b, "eval.sqlite")))
    return runs[0]


def sparsetir_smoke_lists(data, s, lists, d):
    """The smallest training and validation matrices not in tier 2's smoke lists, and tier 2's smoke test matrices."""
    os.makedirs(d, exist_ok=True)
    size = lambda m: os.path.getsize(os.path.join(data, "matrices", f"{m}.csr"))
    smoke = os.path.join(data, s["smoke"]["lists"])
    pick = {}
    for split, n in SPARSETIR_SMOKE.items():
        used = set(read(os.path.join(smoke, f"{split}.txt")))
        have = [m for m in read(os.path.join(lists, f"{split}.txt"))
                if m not in used and os.path.exists(os.path.join(data, "matrices", f"{m}.csr"))]
        pick[split] = sorted(have, key=size)[:n]
    pick["test"] = read(os.path.join(smoke, "test.txt"))
    for split, names in pick.items():
        write_list(os.path.join(d, f"{split}.txt"), names)
    write_list(os.path.join(d, "total.txt"), pick["train"] + pick["validation"])
    return d


def sparsetir_baseline(a, s, data, b, env):
    x = s["arms"]["baseline"]
    if not x.get("train_config"):
        sys.exit(f"{a.system}: the baseline ships no training config")
    cfg = tier2.job_config(s, "baseline", x, b, False, None, recorded=True)
    if a.smoke:
        full = yaml.safe_load(open(cfg))["sparsetir"]["training_data"]["path"].replace("${AE_DATA}", data)
        lists = sparsetir_smoke_lists(data, s, full, os.path.join(b, "lists"))

        def smoke(c):
            c["sparsetir"]["training_data"]["path"] = lists
            c["sparsetir"]["training_data"].pop("headers", None)
            c["sparsetir"]["training"]["num_epochs"] = s["smoke"]["rounds"]
        config(cfg, smoke, cfg)
    n = 2 if a.recorded else 3
    if not a.recorded:
        sweep = os.path.join(b, "sweep")
        mcfg = config(cfg, lambda c: c["system"].update(executor="live"), os.path.join(b, "measure.yaml"))
        sec = yaml.safe_load(open(cfg))["sparsetir"]["training_data"]["path"].replace("${AE_DATA}", data)
        step(f"1/{n} timing every configuration on the training and validation matrices (this GPU)",
             os.path.join(b, "swept"),
             [sys.executable, "-m", "deeptuner.cli", "sweep", "sparsetir", "--config", mcfg,
              "--matrices", os.path.join(sec, "train.txt"), "--matrices", os.path.join(sec, "validation.txt"),
              "--out", sweep], os.path.join(b, "sweep.log"), env)

        def own_tables(c):
            c["system"].update(runtime_csv=os.path.join(sweep, "runtime.csv"),
                               baseline_csv=os.path.join(sweep, "baseline.csv"))
            c["system"].pop("test_csv", None)
        config(cfg, own_tables, cfg)
    step(f"{n - 1}/{n} training the baseline on every training label", os.path.join(b, "trained"),
         [sys.executable, "-m", "deeptuner.cli", "train", "activelearn", "sparsetir", "--config", cfg,
          "--program", s["program"], "--seed", str(x.get("seed", 42))], os.path.join(b, "train.log"),
         dict(env, DEEPTUNER_DB=os.path.join(b, "db.sqlite")))
    rd, _ = tier2.run_dir(os.path.join(b, "model"))
    ecfg = tier2.eval_config(s, x, b)
    step(f"{n}/{n} scoring the baseline on every test matrix ({'recorded times' if a.recorded else 'timed here'})",
         os.path.join(b, "scored"),
         tier1.sparsetir_cmd(s, dict(x, run=rd), data, b, ecfg, live=not a.recorded),
         os.path.join(b, "eval.log"), dict(env, DEEPTUNER_DB=os.path.join(b, "eval.sqlite")))
    return rd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--recorded", action="store_true")
    a = ap.parse_args()
    data = os.environ.get("AE_DATA")
    if not data or not os.path.isdir(data):
        sys.exit("export AE_DATA=<the downloaded data directory> (ae/data/fetch.sh --tier3 DIR)")
    data = os.path.abspath(data)
    out = os.path.abspath(os.environ.get("AE_OUT") or os.path.join(AE, "out"))
    spec = yaml.safe_load(open(os.path.join(AE, "systems.yaml")))
    if a.system not in spec["systems"]:
        sys.exit(f"unknown system {a.system!r}; one of: {', '.join(spec['systems'])}")
    s = spec["systems"][a.system]
    if s["system"] == "halide":
        sys.exit(f"{a.system}: there is no tier 3 script for Halide (ae/README.md)")
    if s["system"] == "tpugraphs":
        sys.exit(f"{a.system}: there is no tier 3 script for TPUGraphs (ae/README.md)")
    if a.recorded and s["system"] != "sparsetir":
        sys.exit("--recorded is SparseTIR's: WACO's tier 3 times its labels here")
    if s["system"] == "sparsetir" and not a.recorded:
        tier1.sparsetir_python(f"{a.system}: tier 3")
    tier = "tier3" + ("-recorded" if a.recorded else "") + ("-smoke" if a.smoke else "")
    b = os.path.join(out, tier, a.system, "baseline")
    os.makedirs(b, exist_ok=True)
    env = dict(os.environ, AE_DATA=data, DEEPTUNER_LOOKS=os.path.join(out, "looks.jsonl"),
               DEEPTUNER_SEALED=os.environ.get("DEEPTUNER_SEALED") or os.path.join(data, "sealed", "patterns.sha256"),
               PYTHONPATH=REPO + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    if not os.path.exists(os.path.join(b, "done")):
        rd = (waco_baseline if s["system"] == "waco" else sparsetir_baseline)(a, s, data, b, env)
        with open(os.path.join(b, "done"), "w") as f:
            json.dump({"run_dir": rd}, f)
    tier1.log(f"{a.system}: baseline scored; tier 2's arms next")
    cmd = [sys.executable, os.path.join(AE, "lib", "tier2.py"), a.system, "--tier", "tier3"] \
        + (["--smoke"] if a.smoke else []) + (["--recorded"] if a.recorded else [])
    sys.exit(subprocess.call(cmd, cwd=REPO, env=env))


if __name__ == "__main__":
    main()
