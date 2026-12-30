"""Tier 1: score the shipped models on every test input, then compare with expected/numbers.tsv.

usage: python ae/lib/tier1.py SYSTEM MODE
SYSTEM: a name in ae/systems.yaml, or all
MODE:   kick-tires, quick, quick-infer or full

env: AE_DATA           the downloaded data directory (not needed by kick-tires)
     AE_OUT            where results go (default ae/out)
     WACO_HOME         the WACO build (full, WACO: ae/env/build_waco.sh)
     SPARSETIR_PYTHON  the SparseTIR stack's python (full, SparseTIR: ae/env/build_sparsetir.sh)
     TPUGRAPHS_PYTHON, TPUGRAPHS_DATA  the TPUGraphs env and prepared tile data (full and quick-infer)
     TPUGRAPHS_DEVICE  cpu or cuda, in place of the configs' cuda

kick-tires   the paper's tables and plots from ae/expected/: no download, no inference, nothing compared.
quick        the recorded test passes, read from the shipped eval DBs; nothing is timed. WACO also ranks the
             pool here to check that the picks agree; SparseTIR ranks the space here and reads the recorded
             sweep's times (modelled).
quick-infer  the shipped weights rank here and every runtime is a recorded one. A WACO pick without a recorded
             time is a counted miss. TPUGraphs runs its full mode; Halide has no such mode.
full         a new test pass into a DB of its own (hours per model). WACO's picks are timed on this CPU and
             SparseTIR's on this GPU. Halide times every model in one session on this CPU, the shipped weights
             first and last. TPUGraphs scores the prepared data.

quick, quick-infer and full also read each DeepTuner arm's run record (labels, rounds, hours). A finished arm
is skipped on a rerun; an unfinished pass is moved aside and started again. After the comparison,
ae/plots/make.py draws the run's figures from its numbers.tsv.
"""
import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time

import yaml

AE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(AE)


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def run(cmd, logf, env):
    with open(logf, "w") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO, env=env)


MODES = ("kick-tires", "quick", "quick-infer", "full")
WACO_RECORDED = {"quick": "--recorded", "quick-infer": "--lookup"}
WACO_PASS = {"quick": "recorded pass", "quick-infer": "lookup pass"}
TPUGRAPHS_SCORED_HERE = ("quick-infer", "full")
HALIDE_NO_INFER = ("no quick-infer mode: its search writes schedules that must be compiled and timed, so there is "
                   "nothing to look up; its modes are kick-tires, quick and full")


def waco_cmd(s, x, mode, data, d, cfg):
    cmd = [sys.executable, "-m", "deeptuner.cli", "search-eval", "waco", "--run-dir", os.path.join(data, x["run"]),
           "--split", "test", "--save-dir", os.path.join(d, "eval"), "--config", cfg, "--program", s["program"],
           "--checkpoint", x["checkpoint"], "--out", os.path.join(d, "eval.json")]
    if mode in WACO_RECORDED:
        cmd += [WACO_RECORDED[mode], os.path.join(data, x["recorded"])]
    return cmd


def sparsetir_cmd(s, x, data, d, cfg, live=False):
    h = s["hnsw"]
    return [sys.executable, "-m", "deeptuner.cli", "live-eval" if live else "lookup-eval", "sparsetir", "--config", cfg,
            "--run-dir", os.path.join(data, x["run"]), "--split", "test", "--out", os.path.join(d, "eval.json"),
            "--only", x["checkpoint"], "--reason", "artifact tier 1", "--hnsw", "--hnsw-M", str(h["M"]),
            "--hnsw-efc", str(h["ef_construction"]), "--hnsw-ef", str(h["ef"]), "--hnsw-candidates", str(h["candidates"])]


def sparsetir_python(why):
    python = os.environ.get("SPARSETIR_PYTHON")
    if not python or not os.path.exists(python):
        sys.exit(f"{why} builds and times SparseTIR kernels on this GPU: build the stack first "
                 "(bash ae/env/build_sparsetir.sh PREFIX) and export SPARSETIR_PYTHON=PREFIX/env/bin/python")
    return python


def records_cmd(name, run_dir, out_json, ref):
    """The `records` call for one run: labels, rounds, hours and its share of the system's reference count."""
    cmd = [sys.executable, "-m", "deeptuner.cli", "records", run_dir, "--json", out_json]
    if ref.get("programs"):
        cmd += ["--reference-labels", str(ref["programs"]), "--count", "programs"]
    elif ref.get("labels"):
        if ref.get("counts") not in ("all", "train"):
            sys.exit(f"{name}: systems.yaml reference.counts is {ref.get('counts')!r}; expected all or train")
        cmd += ["--reference-labels", str(ref["labels"]), "--count", ref["counts"]]
    if ref.get("hours"):
        cmd += ["--reference-hours", str(ref["hours"])]
    return cmd


def waco_build():
    home = os.environ.get("WACO_HOME")
    info = os.path.join(home or "", "executables", "BUILD_INFO.json")
    if not home or not os.path.exists(info):
        sys.exit("full mode times WACO kernels: build them first (bash ae/env/build_waco.sh) and export WACO_HOME")
    return json.load(open(info))


HALIDE_ARMS = ("DT-I", "DT-U")


def exactly(name, node, keys, where):
    have = set(node) if isinstance(node, dict) else set()
    if have != set(keys):
        sys.exit(f"{name}: systems.yaml {where} holds {sorted(have)}; expected {sorted(keys)}")


def halide_models(s):
    """(the retrained baseline's label, {arm: label}): one model an arm, each with its run directory."""
    baselines, arms = [], {}
    for label, x in s["models"].items():
        if x["arm"] == "baseline":
            baselines.append(label)
        elif x["arm"] in arms or "run" not in x:
            sys.exit(f"halide: systems.yaml models.{label}: expected one {x['arm']} model, with its run directory")
        else:
            arms[x["arm"]] = label
    if len(baselines) != 1 or not arms:
        sys.exit(f"halide: systems.yaml needs one baseline model and DT-I, DT-U or both; it has baselines "
                 f"{baselines} and {sorted(arms)}")
    return baselines[0], arms


def halide_check(name, s):
    """Halide's entry of systems.yaml holds these keys, and every pass it names belongs to a listed session."""
    exactly(name, s, {"system", "default", "reference", "apps", "models", "train_configs"}, "entry")
    exactly(name, s["reference"], {"programs"}, "reference")
    exactly(name, s["apps"], {"trials", "tolerance_pct", "sessions", "shipped"}, "apps")
    sessions = s["apps"]["sessions"]
    for session, x in sessions.items():
        exactly(name, x, {"db"}, f"apps.sessions.{session}")
    for session, rows in s["apps"]["shipped"].items():
        for row in rows:
            exactly(name, row, {"session", "eval_id", "name"}, f"apps.shipped.{session}")
    if set(s["apps"]["shipped"]) - set(sessions) or set(s["train_configs"]) - set(HALIDE_ARMS):
        sys.exit(f"{name}: systems.yaml names an unlisted session in apps.shipped, or an unknown arm in train_configs")
    for label, x in s["models"].items():
        keys = {"arm", "weights", "sha256", "recorded_sha256", "recorded"} | ({"run", "records"} if "run" in x else set())
        exactly(name, x, keys, f"models.{label}")
        if x["arm"] not in HALIDE_ARMS + ("baseline",) or not x["recorded"]:
            sys.exit(f"{name}: systems.yaml models.{label}: arm {x['arm']!r}, {len(x['recorded'])} recorded passes")
        for row in x["recorded"]:
            exactly(name, row, {"session", "eval_id", "name"}, f"models.{label}.recorded")
            if row["session"] not in s["apps"]["shipped"]:
                sys.exit(f"{name}: systems.yaml models.{label}: session {row['session']!r} has no shipped-weights pass")
    halide_models(s)


def halide_rows_of(s, label):
    """The recorded passes a model's two ratios are read from, each from the first session that holds them; or None."""
    retrained = halide_models(s)[0]

    def at(model, session):
        return next((r for r in s["models"][model]["recorded"] if r["session"] == session), None)

    order = [n for n in s["apps"]["sessions"] if n in s["apps"]["shipped"]]
    one = next(n for n in order if at(label, n))
    first = (one, at(label, one), s["apps"]["shipped"][one][0])
    full = next((n for n in order if at(label, n) and at(retrained, n)), None)
    if label == retrained or full is None:
        return first, None
    return first, (full, at(label, full), s["apps"]["shipped"][full][0], at(retrained, full))


def halide_done(d, doc, **more):
    """Write d/eval.json. doc: session, db, eval_id, shipped, and retrained (the same keys, or None)."""
    with open(os.path.join(d, "eval.json"), "w") as f:
        json.dump(doc, f, indent=1)
    with open(os.path.join(d, "done"), "w") as f:
        json.dump(more, f, indent=1, default=str)


def halide_here(arm, db, eval_id, refs):
    """eval.json's content for a pass timed here: one session, both references."""
    second = refs["retrained"] if arm != "retrained" else None
    return {"session": "here", "db": db, "eval_id": eval_id, "shipped": refs["shipped"],
            "retrained": second and {"session": "here", "db": db, "eval_id": eval_id, "reference": second}}


def halide_reference(d):
    """The pass an earlier invocation kept in `d`."""
    with open(os.path.join(d, "eval.json")) as f:
        return json.load(f)["eval_id"]


def halide_records(name, s, run_dir, d, env):
    cmd = records_cmd(name, run_dir, os.path.join(d, "records.json"), s["reference"])
    rc = run(cmd, os.path.join(d, "records.log"), env)
    if rc != 0:
        sys.exit(f"{name}: the run record could not be read (exit {rc}); see {d}/records.log")


def halide_same_schedules(db, eval_id, recorded_db, recorded_id):
    """Of the searches timed here, how many found the recorded schedule; the bundle's DB is read as immutable."""
    out = {"recorded": recorded_id, "compared": 0, "same": 0, "differ": []}
    if not os.path.isfile(recorded_db):
        return dict(out, note=f"no {recorded_db}")

    def ids(path, eid, flags):
        with sqlite3.connect(f"file:{path}?mode=ro{flags}", uri=True) as con:
            return {(app, trial): sched for app, trial, sched in con.execute(
                "select input, rank, schedule from eval_results where eval_id = ? and status = 'ok' "
                "and schedule != 'unhashed'", (eid,))}
    here, recorded = ids(db, eval_id, ""), ids(recorded_db, recorded_id, "&immutable=1")
    both = sorted(set(here) & set(recorded))
    differ = [f"{app} trial {trial}" for app, trial in both if here[(app, trial)] != recorded[(app, trial)]]
    return dict(out, compared=len(both), same=len(both) - len(differ), differ=differ)


def halide_bench(name, arm, d, db, trials, env, weights=None, pass_name=None, reference=None):
    """One app-eval pass into `db`: the shipped weights (no `weights`) or `weights`. Returns its eval id."""
    out = os.path.join(d, "pass")
    if os.path.isdir(out) and os.listdir(out):
        os.replace(out, f"{out}.incomplete.{int(time.time())}")
    cmd = [sys.executable, "-m", "deeptuner.cli", "app-eval", "halide"]
    cmd += ["--strategy", "halideAdams2019"] if weights is None else \
        ["--weights", weights, "--name", pass_name, "--reference", reference]
    cmd += ["--trials", str(trials), "--db", db, "--out", out]
    logf = os.path.join(d, "eval.log")
    log(f"{name} {arm}: benchmarking the 15 apps, {trials} trials each (log {logf})")
    rc = run(cmd, logf, env)
    ids = []
    if rc in (0, 1) and os.path.isfile(db):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            ids = [e for e, c in con.execute("select eval_id, config_json from eval_runs where phase = 'app-eval' "
                                             "and finished_at is not null") if json.loads(c)["out"] == out]
    if len(ids) != 1:
        sys.exit(f"{name} {arm}: the pass failed (exit {rc}); see {logf}")
    if rc == 1:
        log(f"{name} {arm}: some trials have no runtime (see {logf}); the tables name the apps they lack")
    return ids[0]


def halide_weights_file(name, label, data, x):
    path = os.path.join(data, x["weights"])
    if not os.path.isfile(path):
        sys.exit(f"{name} {label}: no weights file {path}")
    with open(path, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != x["sha256"]:
            sys.exit(f"{name} {label}: {path} is not the file systems.yaml names")
    return path


def halide_copy(name, s, session, data, top):
    """A recorded session's eval DB, copied: the bundle's file is never opened."""
    db = os.path.join(top, f"{session}.sqlite")
    src = os.path.join(data, s["apps"]["sessions"][session]["db"])
    if not os.path.isfile(src):
        sys.exit(f"{name}: no {src}")
    if not os.path.isfile(db):
        for suffix in ("", "-wal"):
            if os.path.exists(src + suffix):
                shutil.copyfile(src + suffix, db + suffix)
    return db


def halide_quick(name, s, data, top, env):
    """Every model's row from the recorded passes; nothing is timed."""
    retrained, models = halide_models(s)
    arms = {"retrained": retrained, **{a: models[a] for a in HALIDE_ARMS if a in models}}
    reported = set()
    for arm, label in arms.items():
        x, d = s["models"][label], os.path.join(top, arm)
        if os.path.exists(os.path.join(d, "done")):
            log(f"{name} {arm}: done before, skipped")
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        halide_weights_file(name, label, data, x)
        (session, row, shipped), second = halide_rows_of(s, label)
        passes = [(session, row, shipped)] + ([second[:3]] if second else [])
        for n, mine, ref in passes:
            db = halide_copy(name, s, n, data, top)
            if n not in reported:
                reported.add(n)
                logf = os.path.join(top, f"{n}.tables.log")
                cmd = [sys.executable, "-m", "deeptuner.cli", "app-eval", "halide", "--recorded", db,
                       "--reference", ref["eval_id"]]
                log(f"{name}: recorded passes of session {n} (log {logf})")
                if run(cmd, logf, env) != 0:
                    sys.exit(f"{name}: the recorded passes could not be reported; see {logf}")
            check_recorded(name, arm, db, mine["eval_id"], ref["eval_id"], s["apps"]["trials"], x["recorded_sha256"])
        doc = {"session": session, "db": halide_copy(name, s, session, data, top), "eval_id": row["eval_id"],
               "shipped": shipped["eval_id"], "retrained": None}
        if second:
            n, mine, _, base = second
            doc["retrained"] = {"session": n, "db": halide_copy(name, s, n, data, top), "eval_id": mine["eval_id"],
                                "reference": base["eval_id"]}
        if x.get("records"):
            halide_records(name, s, os.path.join(data, x["run"]), d, env)
        halide_done(d, doc, mode="quick", seconds=round(time.time() - t0, 1))
        log(f"{name} {arm}: done in {time.time() - t0:.0f} s")


def halide_full(name, s, data, top, env):
    """One session here: the shipped weights, the retrained baseline, DT-I, DT-U, the shipped weights again."""
    retrained, models = halide_models(s)
    models = {"retrained": retrained, **{a: models[a] for a in HALIDE_ARMS if a in models}}
    db = os.path.join(top, "apps.sqlite")
    trials = s["apps"]["trials"]
    refs = {"shipped": None, "retrained": None}
    for arm, label in [("shipped", None), *models.items(), ("shipped2", None)]:
        d = os.path.join(top, arm)
        if os.path.exists(os.path.join(d, "done")):
            log(f"{name} {arm}: done before, skipped")
            if arm in refs:
                refs[arm] = halide_reference(d)
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        if label is None:
            session, _, row = halide_rows_of(s, retrained)[0]
            eval_id = halide_bench(name, arm, d, db, trials, env)
        else:
            x = s["models"][label]
            session, row, _ = halide_rows_of(s, label)[0]
            eval_id = halide_bench(name, arm, d, db, trials, env, weights=halide_weights_file(name, label, data, x),
                                   pass_name=row["name"], reference=refs["shipped"])
        if arm in refs:
            refs[arm] = eval_id
        recorded = os.path.join(data, s["apps"]["sessions"][session]["db"])
        with open(os.path.join(d, "schedules.json"), "w") as f:
            json.dump(halide_same_schedules(db, eval_id, recorded, row["eval_id"]), f, indent=1)
        if label and s["models"][label].get("records"):
            halide_records(name, s, os.path.join(data, s["models"][label]["run"]), d, env)
        halide_done(d, halide_here(arm, db, eval_id, refs), mode="full", seconds=round(time.time() - t0, 1))
        log(f"{name} {arm}: done in {time.time() - t0:.0f} s")


def halide_tier1(name, s, mode, data, out, env):
    if mode not in ("quick", "full"):
        sys.exit(f"{name}: {HALIDE_NO_INFER}")
    halide_check(name, s)
    top = os.path.join(out, mode, name)
    os.makedirs(top, exist_ok=True)
    if mode == "quick":
        halide_quick(name, s, data, top, env)
    else:
        halide_full(name, s, data, top, env)


def check_recorded(name, arm, db, eval_id, shipped_id, trials, weights_sha256):
    """A recorded pass is what systems.yaml says it is: the stated weights and trials, over the shipped weights."""
    import ae_numbers
    try:
        e = ae_numbers.halide_pass(db, eval_id, shipped_id)
    except ValueError as err:
        sys.exit(f"{name} {arm}: {err}")
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
        config = json.loads(con.execute("select config_json from eval_runs where eval_id = ?", (eval_id,)).fetchone()[0])
    sha = (config.get("weights") or {}).get("sha256")
    if e["mode"] in ("halideAdams2019", "manual") or e["trials"] != trials or sha != weights_sha256:
        sys.exit(f"{name} {arm}: the recorded pass {eval_id} is a {e['mode']} pass of {e['trials']} trials on weights "
                 f"{str(sha)[:12]}; systems.yaml expects {trials} trials on {weights_sha256[:12]}")


TPUGRAPHS_CONFIGS = {"baseline": "configs/tpugraphs_tile_all_5_10_1.yaml",
                     "DT-I": "configs/tpugraphs_tile_hnsw_5_10_10.yaml",
                     "DT-U": "configs/tpugraphs_tile_hnsw_15_0_10.yaml"}
TPUGRAPHS_SPLITS = ("train", "valid", "test")


def tpugraphs_check(name, s):
    """TPUGraphs' entry of systems.yaml holds exactly these keys."""
    exactly(name, s, {"system", "reference", "eval", "tier2_tolerance_pct", "arms"}, "entry")
    exactly(name, s["reference"], {"labels"}, "reference")
    exactly(name, s["eval"], {"db", "tolerance_pct"}, "eval")
    exactly(name, s["tier2_tolerance_pct"], {"speedup", "error", "data"}, "tier2_tolerance_pct")
    exactly(name, s["arms"], set(TPUGRAPHS_CONFIGS), "arms")
    for arm, x in s["arms"].items():
        exactly(name, x, {"run", "weights", "recorded", "records"}, f"arms.{arm}")


def tpugraphs_python(why):
    python = os.environ.get("TPUGRAPHS_PYTHON")
    if not python or not os.path.exists(python):
        sys.exit(f"{why} runs TPUGraphs: build its env first (bash ae/env/build_tpugraphs.sh PREFIX) and export "
                 "TPUGRAPHS_PYTHON=PREFIX/env/bin/python")
    return python


def tpugraphs_data(why):
    """The prepared tile data's directory, holding train/, valid/ and test/."""
    root = os.environ.get("TPUGRAPHS_DATA")
    tile = os.path.join(os.path.abspath(root), "tile", "xla_dedup") if root else ""
    if not root or not all(os.path.isdir(os.path.join(tile, s)) for s in TPUGRAPHS_SPLITS):
        sys.exit(f"{why} reads the prepared tile data: prepare it (ae/README.md, TPUGraphs) and export "
                 "TPUGRAPHS_DATA to the directory holding tile/xla_dedup/")
    return tile


def tpugraphs_config(arm, d, output, data=None, smoke=False):
    """Write d/config.yaml: the arm's config with run directories under `output`; a smoke run reads `data` on CPU."""
    with open(os.path.join(REPO, TPUGRAPHS_CONFIGS[arm])) as f:
        cfg = yaml.safe_load(f)
    sec = cfg["tpugraphs"]
    sec["paths"]["output"] = output
    device = os.environ.get("TPUGRAPHS_DEVICE")
    if device not in (None, "", "cpu", "cuda"):
        sys.exit(f"TPUGRAPHS_DEVICE is {device!r}; expected cpu or cuda")
    if device:
        sec["training"]["device"] = device
    if smoke:
        sec["paths"].update({k: os.path.join(data, split) for k, split in
                             zip(("train_dir", "val_dir", "test_dir"), TPUGRAPHS_SPLITS)})
        with open(os.path.join(REPO, "configs", "tpugraphs_tile_smoke.yaml")) as f:
            small = yaml.safe_load(f)["tpugraphs"]["training"]
        sec["training"].update({k: small[k] for k in ("epochs", "mini_epochs", "device")})
    p = os.path.join(d, "config.yaml")
    with open(p, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return p


def tpugraphs_eval(name, arm, d, python, cfg, weights, env):
    """One `eval tpugraphs` pass of `weights` into d/eval.sqlite. Returns (db, eval id)."""
    db = os.path.join(d, "eval.sqlite")
    if os.path.exists(db):              # an interrupted pass: scored again from the start
        os.replace(db, f"{db}.incomplete.{int(time.time())}")
    cmd = [python, "-m", "deeptuner.cli", "eval", "tpugraphs", "--config", cfg, "--pretrained", weights, "--db", db,
           "--eval-csv", os.path.join(d, "eval.csv"), "--reason", "artifact"]
    logf = os.path.join(d, "eval.log")
    log(f"{name} {arm}: scoring the validation and test programs (log {logf})")
    rc = run(cmd, logf, env)
    ids = []
    if rc == 0 and os.path.isfile(db):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            ids = [e for e, in con.execute("select eval_id from eval_runs where phase = 'replay-topk' "
                                           "and finished_at is not null")]
    if len(ids) != 1:
        sys.exit(f"{name} {arm}: the eval failed (exit {rc}); see {logf}")
    return db, ids[0]


def tpugraphs_pass(name, arm, db, eval_id):
    import ae_numbers
    try:
        return ae_numbers.tpugraphs_pass(db, eval_id)
    except ValueError as err:
        sys.exit(f"{name} {arm}: {err}")


def tpugraphs_records(name, s, arm, run_dir, d):
    import ae_numbers
    try:
        rec = ae_numbers.tpugraphs_record(run_dir, s["reference"]["labels"])
    except ValueError as err:
        sys.exit(f"{name} {arm}: {err}")
    with open(os.path.join(d, "records.json"), "w") as f:
        json.dump(rec, f, indent=1)


def tpugraphs_done(d, db, eval_id, **more):
    with open(os.path.join(d, "eval.json"), "w") as f:
        json.dump({"db": db, "eval_id": eval_id}, f, indent=1)
    with open(os.path.join(d, "done"), "w") as f:
        json.dump(more, f, indent=1)


def tpugraphs_weights(name, arm, data, x):
    weights = os.path.join(data, x["weights"])
    if not os.path.isfile(weights):
        sys.exit(f"{name} {arm}: no weights file {weights}")
    return weights


def tpugraphs_same_picks(here, recorded):
    """Of the test programs, how many got the recorded picks here, and how many have other data than recorded."""
    import ae_numbers
    both = [m for m in here["listed"] if m in recorded["data"]]
    other = len(here["listed"]) + len(recorded["listed"]) - 2 * len(both) \
        + sum(not ae_numbers.same_program(here, recorded, m) for m in both)
    return {"compared": len(both), "same": sum(here["picks"][m] == recorded["picks"][m] for m in both),
            "other_data": other}


def tpugraphs_tier1(name, s, mode, data, out, env):
    tpugraphs_check(name, s)
    if mode in TPUGRAPHS_SCORED_HERE:
        python = tpugraphs_python(f"{name}: {mode} mode")
        tpugraphs_data(f"{name}: {mode} mode")
    recorded_db = os.path.join(data, s["eval"]["db"])
    for arm in TPUGRAPHS_CONFIGS:
        x = s["arms"][arm]
        d = os.path.join(out, mode, name, arm)
        if os.path.exists(os.path.join(d, "done")):
            log(f"{name} {arm}: done before, skipped")
            continue
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        weights = tpugraphs_weights(name, arm, data, x)
        if mode == "quick":
            db, eval_id = recorded_db, x["recorded"]
            with open(weights, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            if tpugraphs_pass(name, arm, db, eval_id)["weights_sha256"] != sha:
                sys.exit(f"{name} {arm}: the recorded eval {eval_id} did not score {weights}")
        else:
            cfg = tpugraphs_config(arm, d, os.path.join(d, "run"))
            db, eval_id = tpugraphs_eval(name, arm, d, python, cfg, weights, env)
            picks = tpugraphs_same_picks(tpugraphs_pass(name, arm, db, eval_id),
                                         tpugraphs_pass(name, arm, recorded_db, x["recorded"]))
            with open(os.path.join(d, "picks.json"), "w") as f:
                json.dump(picks, f, indent=1)
        if x["records"]:
            tpugraphs_records(name, s, arm, os.path.join(data, x["run"]), d)
        tpugraphs_done(d, db, eval_id, mode=mode, seconds=round(time.time() - t0, 1))
        log(f"{name} {arm}: done in {time.time() - t0:.0f} s")


def kick_tires(system):
    """ae/lib/kick_tires.py SYSTEM: it needs no AE_DATA; its exit status is this command's."""
    script = os.path.join(AE, "lib", "kick_tires.py")
    if not os.path.isfile(script):
        sys.exit(f"kick-tires: {script} is missing from this tree")
    sys.exit(subprocess.call([sys.executable, script, system], cwd=REPO))


def figures(out, mode, env):
    """Draw the run's figures from its numbers.tsv. A failure is a warning: it never changes the mode's result."""
    make = os.path.join(AE, "plots", "make.py")
    numbers = os.path.join(out, mode, "numbers.tsv")
    if not os.path.isfile(make) or not os.path.isfile(numbers):
        return
    dest = os.path.join(out, mode, "figures")
    try:
        rc = subprocess.call([sys.executable, make, "--numbers", numbers, "--out", dest], cwd=REPO, env=env)
    except OSError as err:
        rc = err
    print(f"figures: {dest}" if rc == 0 else
          f"warning: the figures were not drawn (ae/plots/make.py: {rc}); the numbers and verdicts above stand")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("system")
    ap.add_argument("mode", choices=MODES)
    a = ap.parse_args()
    if a.mode == "kick-tires":
        kick_tires(a.system)
    data = os.environ.get("AE_DATA")
    if not data or not os.path.isdir(data):
        sys.exit("export AE_DATA=<the downloaded data directory> (ae/data/fetch.sh)")
    data = os.path.abspath(data)
    out = os.path.abspath(os.environ.get("AE_OUT") or os.path.join(AE, "out"))
    listing = os.path.join(AE, "systems.yaml")
    if not os.path.isfile(listing):
        sys.exit(f"no {listing}: the artifact package writes it; a bare checkout of the repository does not have it")
    spec = yaml.safe_load(open(listing))
    names = list(spec["systems"]) if a.system == "all" else [a.system]
    unknown = [n for n in names if n not in spec["systems"]]
    if unknown:
        sys.exit(f"unknown system {unknown[0]!r}; one of: all, {', '.join(spec['systems'])}")
    if a.mode == "quick-infer":
        halide = [n for n in names if spec["systems"][n]["system"] == "halide"]
        if halide and a.system != "all":
            sys.exit(f"{halide[0]}: {HALIDE_NO_INFER}")
        for n in halide:
            log(f"{n}: left out of quick-infer ({HALIDE_NO_INFER})")
        names = [n for n in names if n not in halide]
        if not names:
            sys.exit(0)
    env = dict(os.environ, AE_DATA=data, DEEPTUNER_LOOKS=os.path.join(out, "looks.jsonl"),
               DEEPTUNER_SEALED=os.environ.get("DEEPTUNER_SEALED") or os.path.join(data, "sealed", "patterns.sha256"),
               PYTHONPATH=REPO + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
    for name in names:
        s = spec["systems"][name]
        if s["system"] == "halide":
            sys.path.insert(0, REPO)
            halide_tier1(name, s, a.mode, data, out, env)
            continue
        if s["system"] == "tpugraphs":
            sys.path.insert(0, REPO)
            tpugraphs_tier1(name, s, a.mode, data, out, env)
            continue
        build = waco_build() if (a.mode == "full" and s["system"] == "waco") else None
        if a.mode == "full" and s["system"] == "sparsetir":
            sparsetir_python(f"{name}: full mode")
        if build:
            log(f"{name}: WACO build NUMCORE {build.get('numcore')} on {build.get('cpu') or build.get('platform_class')}")
        for arm, x in s["arms"].items():
            d = os.path.join(out, a.mode, name, arm)
            if os.path.exists(os.path.join(d, "done")):
                log(f"{name} {arm}: done before, skipped")
                continue
            os.makedirs(d, exist_ok=True)
            cfg = os.path.join(AE, x["config"])
            e = dict(env)
            if s["system"] == "waco":
                cmd = waco_cmd(s, x, a.mode, data, d, cfg)
            else:
                cmd = sparsetir_cmd(s, x, data, d, cfg, live=a.mode == "full")
            lookup = a.mode == "quick-infer" and s["system"] == "waco"
            if a.mode == "full" or lookup:
                db = os.path.join(d, "db.sqlite")
                if os.path.exists(db):
                    os.replace(db, f"{db}.incomplete.{int(time.time())}")
                e["DEEPTUNER_DB"] = db
            what = WACO_PASS.get(a.mode) if s["system"] == "waco" else None
            log(f"{name} {arm}: {what or 'test pass'}, "
                f"checkpoint {x['checkpoint']} (log {os.path.relpath(d, out)}/eval.log)")
            t0 = time.time()
            rc = run(cmd, os.path.join(d, "eval.log"), e)
            if rc != 0:
                sys.exit(f"{name} {arm}: the pass failed (exit {rc}); see {d}/eval.log")
            if x.get("records"):
                rcmd = records_cmd(name, os.path.join(data, x["run"]), os.path.join(d, "records.json"),
                                   s.get("reference") or {})
                rc = run(rcmd, os.path.join(d, "records.log"), e)
                if rc != 0:
                    sys.exit(f"{name} {arm}: the run record could not be read (exit {rc}); see {d}/records.log")
            json.dump({"mode": a.mode, "seconds": round(time.time() - t0, 1), "cmd": cmd, "build": build},
                      open(os.path.join(d, "done"), "w"), indent=1)
            log(f"{name} {arm}: done in {time.time() - t0:.0f} s")
    rc = subprocess.call([sys.executable, os.path.join(AE, "compare.py"), a.mode, "--systems", ",".join(names)],
                         cwd=REPO, env=env)
    figures(out, a.mode, env)
    sys.exit(rc)


if __name__ == "__main__":
    main()
