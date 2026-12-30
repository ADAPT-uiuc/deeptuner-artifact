"""`app-eval halide`: Top-k of cost-model weights on the 15 Halide apps, timed by halide-data's scripts. No torch."""
from __future__ import annotations

import dataclasses
import fcntl
import glob
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..evaluation import looks
from ..utils.config import ConfigError
from ..utils.execution_db import ExecutionDatabase
from ..utils.interrupts import RunRefused
from ..utils.measurement_context import file_sha256
from .config_schema import path_defaults
from .measurement import AUTOSCHEDULER, GENERATOR, measurement_context, read_build_info

PHASE = "app-eval"
PROTOCOL = "halide-apps-topk-1"
THREADS = 28
APPS = ("stencil_chain", "interpolate", "camera_pipe", "hist", "lens_blur", "bilateral_grid", "harris",
        "conv_layer", "iir_blur", "bgu", "unsharp", "depthwise_separable_conv", "nl_means", "max_filter",
        "local_laplacian")
FIXED = ("halideAdams2019", "manual")
TOP_K = (1, 5, 10)
RESULTS = "results_benchapp_topk"
PINNED = "run_pinned_topk_benchmark.sh"
PATH_SCRIPTS = ("run_benchapp_samples_topk.sh", "run_benchapp_baseline.sh")   # they name the Halide build
SCRIPTS = (PINNED, "benchmark_topk.sh") + PATH_SCRIPTS
HL_ENV = {"HL_USE_LIBTORCH_COST_MODEL": "1", "HL_COST_MODEL_TYPE": "custom"}


def stack() -> Dict[str, str]:
    """The stack's directories: the environment, else the layout under ${DEEPTUNER_DATA}."""
    defaults = path_defaults()
    out = {}
    for key in ("HALIDE_STACK_HOST", "HALIDE_ROOT", "HALIDE_INSTALL_ROOT", "HALIDE_DATA_ROOT"):
        value = os.environ.get(key) or defaults.get(key)
        if not value:
            raise ConfigError(f"{key} is unknown: export it, or DEEPTUNER_DATA")
        out[key] = value
    return out


def build_info(paths: Dict[str, str]) -> Dict[str, Any]:
    """BUILD_INFO.json of this stack, checked against its generator and autoscheduler."""
    generator = os.path.join(paths["HALIDE_DATA_ROOT"], "build_x86_generator_deeptuner", "random_pipeline",
                             "bin", GENERATOR)
    return read_build_info({
        "halide": {"paths": {"build_info": os.path.join(paths["HALIDE_STACK_HOST"], "BUILD_INFO.json")}},
        "system": {"env": {"GENERATOR": generator,
                           "AUTOSCHED_BIN": os.path.join(paths["HALIDE_INSTALL_ROOT"], "lib")}}})


def _read(path: str) -> str:
    if not os.path.isfile(path):
        raise ConfigError(f"no {path}")
    with open(path) as f:
        return f.read()


def check_scripts(paths: Dict[str, str]) -> Dict[str, Dict[str, str]]:
    """Raises unless the scripts fit this stack; returns each one's sha256, plain and with the path lines blanked."""
    data = paths["HALIDE_DATA_ROOT"]
    hashes: Dict[str, Dict[str, str]] = {}
    for name in SCRIPTS:
        text = _read(os.path.join(data, name))
        if name in PATH_SCRIPTS:
            for key in ("HALIDE_ROOT", "HALIDE_INSTALL_ROOT"):
                found = re.findall(rf"^[ \t]*(?:export[ \t]+)?{key}=(.*)$", text, re.M)
                value = found[0].strip().strip("\"'") if len(found) == 1 else None
                if value is None or os.path.realpath(value) != os.path.realpath(paths[key]):
                    raise ConfigError(
                        f"{os.path.join(data, name)} must set {key}={paths[key]} on exactly one line, and sets "
                        f"{found or 'nothing'}: edit the line (docs/halide/setup-from-scratch.md, section 5)")
        blanked = re.sub(r"^([ \t]*(?:export[ \t]+)?HALIDE_(?:INSTALL_)?ROOT)=.*$", r"\1=", text, flags=re.M)
        hashes[name] = {"sha256": file_sha256(os.path.join(data, name)),
                        "sha256_without_paths": hashlib.sha256(blanked.encode()).hexdigest()}
    listed = re.findall(r"^BENCHMARKS=\((.*?)\)", _read(os.path.join(data, "benchmark_topk.sh")), re.M)
    apps = tuple(re.findall(r'"([^"]+)"', listed[0])) if len(listed) == 1 else ()
    if apps != APPS:
        raise ConfigError(f"benchmark_topk.sh runs {list(apps)}, not the {len(APPS)} apps {list(APPS)}")
    return hashes


def check_commit(paths: Dict[str, str], info: Dict[str, Any]) -> None:
    """The halide-data checkout is the commit the build recorded."""
    data = paths["HALIDE_DATA_ROOT"]
    git = subprocess.run(["git", "-C", data, "rev-parse", "--show-toplevel", "HEAD"], capture_output=True, text=True)
    out = git.stdout.split()
    if git.returncode == 0 and os.path.realpath(out[0]) == os.path.realpath(data):
        if out[1] != info["halide_data"]["commit"]:
            raise ConfigError(f"{data} is at {out[1]}, BUILD_INFO.json records {info['halide_data']['commit']}")


def check_host(info: Dict[str, Any], env: Dict[str, str]) -> Dict[str, str]:
    """What the scripts need of this host. Returns the compiler's version line."""
    with open("/proc/cpuinfo") as f:
        if not re.search(r"^flags\b.*\bavx512f\b", f.read(), re.M):
            raise ConfigError("this CPU has no AVX-512; the scripts compile the apps for it")
    for tool in ("numactl", "lscpu", "cmake", "clang++"):
        if not shutil.which(tool, path=env.get("PATH")):
            raise ConfigError(f"no {tool} on PATH: source the stack's env.sh")
    version = subprocess.run(["clang++", "--version"], env=env, capture_output=True, text=True).stdout.split("\n")[0]
    want = (info.get("llvm") or {}).get("version")
    if not want or f"version {want}" not in version:
        raise ConfigError(f"clang++ on PATH is {version!r}, the stack was built with LLVM {want}: source its env.sh")
    return {"clang": version}


def script_env() -> Tuple[Dict[str, str], List[str]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HL_")}
    dropped = sorted(k for k in os.environ if k.startswith("HL_") and os.environ[k] != HL_ENV.get(k))
    env.update(HL_ENV)
    return env, dropped


_RUNTIME = re.compile(r"^Runtime for (\S+): ([0-9.eE+-]+) (?:sec|ms)\b", re.M)   # seconds under either label
_HASH = re.compile(r"^Schedule hash for (\S+): ([0-9a-f]{32})", re.M)
_WEIGHTS_PATH = re.compile(rb"autoscheduler\.weights_path=\S+")
_WEIGHTS = re.compile(r"^Weights in use: .* \(md5 ([0-9a-f]{32}), from ", re.M)


def parse_log(text: str, app: str, mode: str, trial: int, weights_md5: Optional[str]) -> Dict[str, Any]:
    """One trial's log; a trial with any timing is "ok", its runtime the mean of the timings it has."""
    found = _RUNTIME.findall(text)
    where = "/build_benchapp_samples/samples/" if mode == "manual" else \
        f"/build_benchapp_samples_topk/samples/{app}/{mode}/trial_{trial}/"
    foreign = [d for d, _ in found if where not in d]
    batches = sorted({m.group(1) for d, _ in found for m in [re.search(r"/(batch_\d+)/", d)] if m})
    runtimes = [float(x) for _, x in found]
    out: Dict[str, Any] = {"runtimes_s": runtimes, "batches": batches, "notes": [], "status": "ok"}
    seconds = {k: re.findall(rf"^\s*{k} time: (\d+) seconds", text, re.M) for k in ("Compilation", "Benchmarking")}
    out["compile_s"] = sum(map(int, seconds["Compilation"])) if seconds["Compilation"] else None
    out["bench_s"] = sum(map(int, seconds["Benchmarking"])) if seconds["Benchmarking"] else None
    hashes = _HASH.findall(text)
    out["sample_dir"], out["schedule_md5"] = hashes[0] if len(hashes) == 1 and where in hashes[0][0] else (None, None)
    expected = 8 if mode == "manual" else 5
    md5 = _WEIGHTS.findall(text)
    if foreign or len(batches) > 1:
        out["notes"].append(f"timings of another run: {foreign[:1] or batches}")
        out["status"] = "harness_error"
    elif runtimes and weights_md5 is not None and md5 != [weights_md5]:
        out["notes"].append(f"weights md5 in the log is {md5 or 'absent'}, not {weights_md5}")
        out["status"] = "harness_error"
    elif not runtimes:
        if "compilation failed" in text or "Generator failed" in text:
            out["status"] = "compile_failed"
        elif "Benchmarking failed or timed out" in text or "Could not extract runtime" in text:
            out["status"] = "crashed"
        elif "Generator not found" in text:
            out["status"] = "harness_error"
        else:
            out["status"] = "no_result"
        tail = [ln for ln in text.strip().split("\n") if re.search(r"ERROR|fail|timed out|Error", ln)]
        out["notes"].append(tail[-1][:300] if tail else "no runtime in the log")
    elif len(runtimes) != expected:
        out["notes"].append(f"{len(runtimes)} of {expected} timings")
    return out


def schedule_id(path: str, printed_md5: str) -> Optional[str]:
    """sha256 of the `.schedule.h` without the weights path; None when the file is gone or not the one hashed."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.md5(data).hexdigest() != printed_md5:
        return None
    return hashlib.sha256(_WEIGHTS_PATH.sub(b"autoscheduler.weights_path=", data)).hexdigest()


def _row(trial: int, parsed: Dict[str, Any], log: str) -> Dict[str, Any]:
    ok = parsed["status"] == "ok"
    runtimes = parsed.get("runtimes_s") or []
    cost = {}
    if parsed.get("compile_s") is not None:
        cost["compile_ms"] = parsed["compile_s"] * 1000.0
    if parsed.get("bench_s") is not None:
        cost["timing_ms"] = parsed["bench_s"] * 1000.0
    cost["repetitions"] = len(runtimes)
    detail = {k: parsed.get(k) for k in ("runtimes_s", "batches", "compile_s", "bench_s", "notes", "schedule_md5")}
    detail["log"] = log
    return {"rank": trial, "schedule": parsed.get("schedule") or "unhashed", "status": parsed["status"],
            "runtime_ms": 1000.0 * sum(runtimes) / len(runtimes) if ok else None, "cost": cost,
            "detail": json.dumps(detail, sort_keys=True)}


def _digest(path: str, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pass_logs(results: str, mode: str) -> List[str]:
    found = glob.glob(os.path.join(results, f"*_{mode}_trial*.log")) + glob.glob(os.path.join(results, f"*_{mode}.log"))
    return sorted(found)


@contextmanager
def _one_pass_at_a_time(results: str):
    """The checkout's sample trees and timing files take one pass at a time."""
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, ".app-eval.lock"), "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RunRefused(f"another app-eval pass is running in {os.path.dirname(results)}") from None
        yield


def _run_script(args: Sequence[str], cwd: str, env: Dict[str, str], log: str) -> int:
    """Run the pinned script, copying its output to `log`. An interrupt or SIGTERM stops its process group."""
    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with open(log, "w") as out, subprocess.Popen(
                ["bash", PINNED, *args], cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors="replace", start_new_session=True) as proc:
            try:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    sys.stdout.write(line)
                return proc.wait()
            except BaseException:
                os.killpg(proc.pid, signal.SIGTERM)
                raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def _keep_logs(results: str, mode: str, out: str) -> List[str]:
    """Move the pass's logs and timing file into out/logs and write their SHA256SUMS."""
    files = _pass_logs(results, mode)
    timings = os.path.join(results, f"benchmark_timings_{mode}.csv")
    files += [timings] if os.path.exists(timings) else []
    dest = os.path.join(out, "logs")
    os.makedirs(dest, exist_ok=True)
    sums = {os.path.basename(p): _digest(p, "sha256") for p in files}
    for p in files:
        shutil.move(p, os.path.join(dest, os.path.basename(p)))
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        for name in sorted(sums):
            f.write(f"{sums[name]}  logs/{name}\n")
    bad = [n for n, d in sums.items() if _digest(os.path.join(dest, n), "sha256") != d]
    if bad:
        raise RuntimeError(f"logs changed while moving to {dest}: {bad}")
    return sorted(sums)


def _shared_artifacts(paths: Dict[str, str], mode: str) -> Dict[str, Optional[str]]:
    """The two things a pass reuses from earlier passes: the runtime library and the apps' generators."""
    tree = "build_benchapp_samples" if mode == "manual" else "build_benchapp_samples_topk"
    files = {"runtime": os.path.join(paths["HALIDE_DATA_ROOT"], tree, "auto_schedule_runtime.a")}
    for app in APPS:
        files[app] = os.path.join(paths["HALIDE_ROOT"], "apps", app, "build", f"{app}.generator")
    return {k: _digest(p, "sha256") if os.path.isfile(p) else None for k, p in files.items()}


def measure(db_path: str, out: str, trials: Optional[int] = None, weights: Optional[str] = None,
            name: Optional[str] = None, strategy: Optional[str] = None, reference: Optional[str] = None) -> int:
    """One pass, custom weights or a fixed `strategy`; returns 1 when the script failed or a trial has no runtime."""
    if strategy is None:
        if not weights or not name:
            raise RunRefused("give --weights and --name, or --strategy")
        if not re.fullmatch(r"[A-Za-z0-9]+", name):
            raise RunRefused(f"--name {name!r}: letters and digits only (log names are split on '_')")
        if not os.path.isfile(weights):
            raise RunRefused(f"no weights file {weights}")
    elif weights or name:
        raise RunRefused(f"--strategy {strategy} takes neither --weights nor --name")
    elif strategy not in FIXED:
        raise RunRefused(f"--strategy {strategy!r}: expected one of {list(FIXED)}")
    if strategy == "manual":
        if trials not in (None, 1):
            raise RunRefused("manual schedules have no search: the script runs trial 1 only")
        trials = 1
    if trials is None or trials < 1:
        raise RunRefused("--trials must be a positive integer")
    if os.path.isdir(out) and os.listdir(out):
        raise RunRefused(f"--out {out} is not empty")

    paths = stack()
    info = build_info(paths)
    scripts = check_scripts(paths)
    check_commit(paths, info)
    sources = {app: os.path.join(paths["HALIDE_ROOT"], "apps", app, f"{app}_generator.cpp") for app in APPS}
    for source in sources.values():
        if not os.path.isfile(source):
            raise ConfigError(f"no {source}")
    env, dropped = script_env()
    tools = check_host(info, env)
    looks.require_writable()
    if reference is not None:
        _find(_passes(db_path), reference)

    data = paths["HALIDE_DATA_ROOT"]
    results = os.path.join(data, RESULTS)
    run_name = strategy or name + secrets.token_hex(3)     # unique: no two passes share a sample tree
    mode = strategy or f"customAdams2019{run_name}"
    context = dataclasses.replace(
        measurement_context({"halide": {"training": {"threads_per_generated_bench": THREADS}}}, info),
        protocol=PROTOCOL)

    with _one_pass_at_a_time(results):
        held = _pass_logs(results, mode)
        if held:
            raise RunRefused(f"{results} already holds {len(held)} logs of mode {mode} (e.g. "
                             f"{os.path.basename(held[0])}): move them elsewhere first")
        os.makedirs(out, exist_ok=True)
        config: Dict[str, Any] = {
            "name": name or strategy, "strategy": strategy, "mode": mode, "trials": trials, "apps": list(APPS),
            "scripts": scripts, "build_info": info, "tools": tools, "dropped_environment": dropped,
            "out": os.path.abspath(out)}
        weights_arg, md5 = "-", None
        if strategy is None:
            weights_arg = os.path.abspath(os.path.join(out, "weights.pt"))
            shutil.copyfile(weights, weights_arg)
            config["weights"] = {"source": os.path.abspath(weights), "sha256": file_sha256(weights_arg)}
            md5 = _digest(weights_arg, "md5")
        elif strategy == "halideAdams2019":
            shipped = os.path.join(data, "weights_archive", "baseline.weights")
            if not os.path.isfile(shipped):
                raise ConfigError(f"no {shipped}")
            config["weights"] = {"source": shipped, "sha256": file_sha256(shipped)}
            md5 = _digest(shipped, "md5")

        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        db = ExecutionDatabase(db_path)
        eval_id = db.open_eval("halide", "apps", PHASE, context, config=config,
                               model=(config.get("weights") or {}).get("sha256"))
        print(f"eval {eval_id}: mode {mode}, trials 1..{trials}, output {out}")
        rc: Optional[int] = None
        try:
            rc = _run_script([weights_arg, run_name, str(trials)], data, env, os.path.join(out, "harness.log"))
        finally:
            try:
                kept = _keep_logs(results, mode, out)
                status, shared = _store(db, eval_id, paths, out, mode, trials, md5)
                if rc == 0:
                    db.close_eval(eval_id, {"status": status, "logs": len(kept), "shared_artifacts": shared})
            finally:
                _look("app-eval", db_path, [eval_id], mode=mode, exit=rc,
                      weights_sha256=(config.get("weights") or {}).get("sha256"), inputs=len(APPS))

    if rc != 0:
        print(f"the benchmark script exited {rc}: eval {eval_id} is left unfinished and enters no table; "
              f"its logs are in {out}")
        return 1
    failed = {k: v for k, v in status.items() if k != "ok"}
    print(f"\n{status.get('ok', 0)} of {len(APPS) * trials} trials have a runtime"
          + (f"; without one: {failed}" if failed else ""))
    report(db_path, reference if reference is not None else _default_reference(db_path, eval_id), look=False)
    return 1 if failed else 0


def _store(db: ExecutionDatabase, eval_id: str, paths: Dict[str, str], out: str, mode: str, trials: int,
           md5: Optional[str]) -> Tuple[Dict[str, int], Dict[str, Optional[str]]]:
    status: Dict[str, int] = {}
    for app in APPS:
        rows = []
        for trial in range(1, trials + 1):
            log = f"{app}_{mode}_trial{trial}.log"
            path = os.path.join(out, "logs", log)
            if os.path.isfile(path):
                with open(path, errors="replace") as f:
                    parsed = parse_log(f.read(), app, mode, trial, md5)
                if parsed.get("schedule_md5"):
                    parsed["schedule"] = schedule_id(os.path.join(parsed["sample_dir"], f"{app}.schedule.h"),
                                                     parsed["schedule_md5"])
                    if parsed["schedule"] is None:
                        parsed["notes"].append("the schedule file is gone or not the one the script hashed")
            else:
                parsed = {"status": "no_result", "notes": ["no log"], "runtimes_s": []}
            rows.append(_row(trial, parsed, log))
            status[parsed["status"]] = status.get(parsed["status"], 0) + 1
        db.log_eval(eval_id, app, os.path.join(paths["HALIDE_ROOT"], "apps", app, f"{app}_generator.cpp"), rows)
    return status, _shared_artifacts(paths, mode)


def _look(kind: str, db_path: str, evals: List[str], **fields: Any) -> None:
    looks.append(kind, "test" if kind == PHASE else "as recorded", db=os.path.abspath(db_path), evals=evals,
                 **fields)


def _passes(db_path: str) -> List[Dict[str, Any]]:
    """Every finished app-eval pass: its config, context and per-app trial runtimes."""
    if not os.path.isfile(db_path):
        raise RunRefused(f"no database at {db_path}")
    out = []
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        for eval_id, config, context, summary, finished in conn.execute(
                "SELECT eval_id, config_json, context_json, summary_json, finished_at FROM eval_runs "
                "WHERE phase = ? ORDER BY started_at, eval_id", (PHASE,)).fetchall():
            p = {"eval_id": eval_id, "config": json.loads(config), "context": json.loads(context),
                 "summary": json.loads(summary or "{}"), "finished": finished is not None, "trials": {}}
            for app, trial, status, ms in conn.execute(
                    "SELECT input, rank, status, runtime_ms FROM eval_results WHERE eval_id = ?", (eval_id,)):
                if status == "ok":
                    p["trials"].setdefault(app, {})[int(trial)] = ms
            out.append(p)
    return out


def _find(passes: List[Dict[str, Any]], wanted: str) -> Dict[str, Any]:
    finished = [p for p in passes if p["finished"]]
    for key in (lambda p: p["eval_id"], lambda p: p["config"]["mode"], lambda p: p["config"]["name"]):
        hits = [p for p in finished if key(p) == wanted]
        if len(hits) == 1:
            return hits[0]
        if hits:
            raise RunRefused(f"--reference {wanted!r} names {len(hits)} passes; give one eval id: "
                             f"{[p['eval_id'] for p in hits]}")
    raise RunRefused(f"--reference {wanted!r}: no finished pass of that id, mode or name")


def _default_reference(db_path: str, eval_id: str) -> Optional[str]:
    """The one finished halideAdams2019 pass, if there is exactly one."""
    hits = [p["eval_id"] for p in _passes(db_path) if p["finished"] and p["config"]["mode"] == "halideAdams2019"]
    return hits[0] if len(hits) == 1 else None


def cuts_of(passes: Sequence[Dict[str, Any]]) -> List[int]:
    """Top 1, 5 and 10 as far as the trials reach, and the widest budget, as halide-data's analysis cuts."""
    widest = max([p["config"]["trials"] for p in passes if p["config"]["mode"] != "manual"] or [1])
    return sorted({k for k in TOP_K if k <= widest} | {widest})


def top(p: Dict[str, Any], app: str, k: int) -> Optional[float]:
    """Top-k runtime of an app, ms; None with no timed trial in 1..k or a budget under k. A manual pass fits every k."""
    if p["config"]["mode"] != "manual" and p["config"]["trials"] < k:
        return None
    eligible = [ms for t, ms in p["trials"].get(app, {}).items() if t <= k]
    return min(eligible) if eligible else None


def _geomean(values: Dict[str, Optional[float]]) -> Tuple[Optional[float], int, List[str]]:
    have = [v for v in values.values() if v is not None]
    missing = [a for a, v in values.items() if v is None]
    return (math.exp(sum(map(math.log, have)) / len(have)) if have else None), len(have), missing


def incomparable(p: Dict[str, Any], ref: Dict[str, Any]) -> List[str]:
    """What differs between two passes' measurements that rules out a ratio of their runtimes."""
    keys = ("platform", "host", "build_id", "protocol", "numcore")
    diff = [k for k in keys if p["context"].get(k) != ref["context"].get(k)]
    for name in SCRIPTS:
        a, b = (x["config"]["scripts"][name]["sha256_without_paths"] for x in (p, ref))
        if a != b:
            diff.append(name)
    return diff


def tables(db_path: str, reference: Optional[str]) -> Dict[str, Any]:
    """Per cut, each finished pass's per-app Top-k runtime and k-matched speedup over the reference, geomeans with N."""
    every = _passes(db_path)
    passes = [p for p in every if p["finished"]]
    if not passes:
        raise RunRefused(f"{db_path} holds no finished app-eval pass")
    ref = None if reference is None else _find(every, reference)
    order = {"manual": 0, "halideAdams2019": 1}
    passes.sort(key=lambda p: order.get(p["config"]["mode"], 2))
    labels: Dict[str, str] = {}
    for p in passes:
        label, n = p["config"]["name"], 1
        while label in labels.values():
            n += 1
            label = f"{p['config']['name']}#{n}"
        labels[p["eval_id"]] = label
    out: Dict[str, Any] = {
        "passes": [{"label": labels[p["eval_id"]], "eval_id": p["eval_id"], "mode": p["config"]["mode"],
                    "trials": p["config"]["trials"], "out": p["config"]["out"]} for p in passes],
        "reference": None if ref is None else labels[ref["eval_id"]], "cuts": {}, "refused": {}, "warnings": [],
        "unfinished": [p["eval_id"] for p in every if not p["finished"]]}
    if ref is not None:
        for p in passes:
            diff = incomparable(p, ref)
            if diff:
                out["refused"][labels[p["eval_id"]]] = diff
            elif p["config"]["mode"] != "manual" and ref["config"]["mode"] != "manual":
                a, b = (x["summary"].get("shared_artifacts") or {} for x in (p, ref))
                changed = sorted(k for k in a if a[k] != b.get(k))
                if changed:
                    out["warnings"].append(f"{labels[p['eval_id']]} and the reference used different builds of "
                                           f"{changed}")
    for k in cuts_of(passes):
        cut: Dict[str, Any] = {}
        for p in passes:
            label = labels[p["eval_id"]]
            ms = {app: top(p, app, k) for app in APPS}
            entry: Dict[str, Any] = {"runtime_ms": ms}
            entry["runtime_geomean"], entry["runtime_n"], entry["runtime_missing"] = _geomean(ms)
            if ref is not None and label not in out["refused"]:
                base = {app: top(ref, app, k) for app in APPS}
                ratio = {a: base[a] / ms[a] if base[a] is not None and ms[a] is not None else None for a in APPS}
                entry["speedup"] = ratio
                entry["speedup_geomean"], entry["speedup_n"], entry["speedup_missing"] = _geomean(ratio)
            cut[label] = entry
        out["cuts"][k] = cut
    return out


def _grid(title: str, labels: List[str], rows: List[Tuple[str, List[str]]]) -> str:
    width = max(len(r[0]) for r in rows)
    widths = [max(len(label), *(len(r[1][i]) for r in rows)) for i, label in enumerate(labels)]
    lines = [title, " " * width + "".join(f"  {label:>{w}}" for label, w in zip(labels, widths))]
    lines += [f"{name:<{width}}" + "".join(f"  {c:>{w}}" for c, w in zip(cells, widths)) for name, cells in rows]
    return "\n".join(lines)


def format_tables(t: Dict[str, Any]) -> str:
    fmt = lambda v, f: "-" if v is None else format(v, f)
    lines = [f"{p['label']}: {p['mode']}, {p['trials']} trials, eval {p['eval_id']}, logs under {p['out']}"
             for p in t["passes"]]
    for label, diff in t["refused"].items():
        lines.append(f"no speedup for {label}: it differs from the reference in {diff}")
    lines += [f"warning: {w}" for w in t["warnings"]]
    if t["unfinished"]:
        lines.append(f"unfinished passes, left out: {t['unfinished']}")
    blocks = ["\n".join(lines)]
    for k, cut in t["cuts"].items():
        for kind, digits, title in (("speedup", ".3f", f"Top-{k} speedup over {t['reference']}"),
                                    ("runtime_ms", ".4g", f"Top-{k} runtime, ms")):
            geo, n = ("speedup_geomean", "speedup_n") if kind == "speedup" else ("runtime_geomean", "runtime_n")
            labels = [label for label, e in cut.items() if kind in e]
            if not labels:
                continue
            rows = [(app, [fmt(cut[label][kind][app], digits) for label in labels]) for app in APPS]
            rows.append(("geomean", [fmt(cut[label][geo], digits) for label in labels]))
            rows.append(("N", [f"{cut[label][n]}/{len(APPS)}" for label in labels]))
            block = _grid(title, labels, rows)
            for label in labels:
                missing = cut[label]["speedup_missing" if kind == "speedup" else "runtime_missing"]
                if missing:
                    block += f"\n  {label} lacks: {', '.join(missing)}"
            blocks.append(block)
    return "\n\n".join(blocks)


def report(db_path: str, reference: Optional[str], look: bool = True) -> int:
    """Print the tables from the stored rows. `look`: log the reading of recorded test numbers."""
    if look:
        looks.require_writable()
    t = tables(db_path, reference)
    print()
    print(format_tables(t))
    if look:
        _look("rescore", db_path, [p["eval_id"] for p in t["passes"]], phases=[PHASE])
    return 0


def run_command(args: Any) -> int:
    """`app-eval halide` from the command line."""
    try:
        if args.recorded:
            if args.weights or args.name or args.strategy or args.db or args.out or args.trials:
                raise RunRefused("--recorded only takes --reference")
            if not args.reference:
                raise RunRefused("--recorded needs --reference (an eval id, a mode or a pass name)")
            return report(args.recorded, args.reference)
        if not args.db or not args.out:
            raise RunRefused("give --db and --out, or --recorded")
        return measure(args.db, args.out, trials=args.trials, weights=args.weights, name=args.name,
                       strategy=args.strategy, reference=args.reference)
    except ConfigError as e:
        raise RunRefused(str(e)) from None
