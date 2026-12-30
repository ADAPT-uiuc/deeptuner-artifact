"""Sweep SparseTIR's whole space over a list of matrices on this GPU and write the tables the lookup executor reads."""
import csv
import json
import os
import time
from typing import Any, Dict, List, Sequence

from ..evaluation import looks
from ..utils.config import Config, ConfigError
from ..utils.run_record import sha256_file
from ..waco.utils import matrix_name
from .live_executor import SparseTIRLiveExecutor
from .schedule_space import COLS, SDDMM_COLS
from .training_pipeline import _schedule_space, executor_kind


def _write(path: str, header: Sequence[str], rows: List[Sequence[Any]]) -> None:
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def sweep(config: str, lists: Sequence[str], out: str) -> Dict[str, Any]:
    """Time the config's whole space on every listed matrix, skipping those with a .csv; returns the counts."""
    cfg = dict(Config.load(config).raw)
    section = cfg.get("sparsetir") or {}
    program = section.get("program")
    system = dict(section, **(cfg.get("system") or {}))
    if system.get("executor") is not None and executor_kind(system) != "live":
        raise ConfigError(f"sweep: the config says system.executor = {system['executor']!r}; a sweep times on this GPU")
    system.update(executor="live", schedules_dir=out)
    space = _schedule_space(program, section)
    configs = space.all_schedules()
    cols = list(SDDMM_COLS if program == "sddmm" else COLS)
    names: List[str] = []
    for path in lists:
        with open(path) as f:
            names += [matrix_name(x.strip()) for x in f if x.strip()]
    names = list(dict.fromkeys(names))
    if not names:
        raise ConfigError(f"sweep: the lists {list(lists)} name no matrix")
    dataset = os.path.expandvars(str((section.get("dataset") or {}).get("path", "")))
    paths = {m: os.path.join(dataset, f"{m}.csr") for m in names}
    missing = [m for m in names if not os.path.exists(paths[m])]
    if missing:
        raise FileNotFoundError(f"sweep: {len(missing)} matrices are not in {dataset}, e.g. {missing[:3]}")
    looks.check(list(paths.values()), "swept matrix")
    executor = SparseTIRLiveExecutor(system)
    ctx = executor.context(program)
    pin = {"program": program, "build_id": ctx.build_id, "platform": ctx.platform, "protocol": ctx.protocol,
           "space_sha256": sha256_file(space.space_file()), "baseline_config": executor.baseline_config}
    each = os.path.join(out, "matrices")
    os.makedirs(each, exist_ok=True)
    meta = os.path.join(out, "sweep.json")
    if os.path.exists(meta):
        with open(meta) as f:
            was = json.load(f)["pin"]
        if was != pin:
            diff = {k: (was.get(k), pin[k]) for k in pin if was.get(k) != pin[k]}
            raise ConfigError(f"sweep: {out} was started under something else ({diff}); use a new directory")
    else:
        with open(meta, "w") as f:
            json.dump({"pin": pin, "gpu": executor.info()["gpu"], "stack": executor.info(),
                       "evidence_type": ctx.evidence_type, "host": ctx.host}, f, indent=1, default=str)
    t0 = time.time()
    todo = [m for m in names if not os.path.exists(os.path.join(each, f"{m}.csv"))]
    print(f"sweep: {len(configs)} configurations on {len(names)} matrices, {len(names) - len(todo)} done before",
          flush=True)
    base = executor.baseline_config
    for i, m in enumerate(todo):
        got, _processes = executor.measure(paths[m], configs + [base])
        ok, bad = [], []
        for line in dict.fromkeys(configs + [base]):
            o = got[line]
            if o.status == "ok":
                ok.append([m, *line.split(","), o.runtime_ms])
            else:
                bad.append([m, *line.split(","), o.status, o.detail[-600:]])
        _write(os.path.join(each, f"{m}.fail.csv"), ["name", *cols, "status", "detail"], bad)
        _write(os.path.join(each, f"{m}.csv"), ["name", *cols, "time"], ok)      # last: it marks the matrix done
        print(f"sweep: {i + 1}/{len(todo)} {m}: {len(ok)} timed, {len(bad)} failed, {time.time() - t0:.0f} s",
              flush=True)
    rows, baseline, failed, no_base = [], [], 0, []
    for m in names:
        with open(os.path.join(each, f"{m}.csv"), newline="") as f:
            mine = list(csv.reader(f))[1:]
        rows += mine
        with open(os.path.join(each, f"{m}.fail.csv"), newline="") as f:
            failed += sum(1 for _ in csv.reader(f)) - 1
        default = [r[9] for r in mine if ",".join(r[1:9]) == base]
        if default:
            baseline.append([m, default[0]])
        else:
            no_base.append(m)
    _write(os.path.join(out, "runtime.csv"), ["name", *cols, "time"], rows)
    _write(os.path.join(out, "baseline.csv"), ["name", "time"], baseline)
    done = {"matrices": len(names), "configurations": len(configs), "timed": len(rows), "failed": failed,
            "without_default": no_base, "seconds": round(time.time() - t0, 1)}
    print(f"sweep: {done}", flush=True)
    return done
