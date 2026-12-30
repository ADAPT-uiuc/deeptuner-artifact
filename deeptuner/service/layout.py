"""Where the service's files live: one queue per timing host, <root>/<host>/{worker,runs/<run>,models}."""
from __future__ import annotations

import os
import re

SCHEMA_REQUEST = "deeptuner.measure.request/1"
SCHEMA_RESULT = "deeptuner.measure.result/1"
SCHEMA_REGISTER = "deeptuner.measure.register/1"
SCHEMA_WORKER_STATUS = "deeptuner.measure.worker-status/1"
SCHEMA_RUN = "deeptuner.measure.run/1"
SCHEMA_SUBMITTED = "deeptuner.measure.submitted/1"

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def check_name(what: str, name: str) -> str:
    if not _NAME.match(name or ""):
        raise ValueError(f"{what} {name!r}: letters, digits, '.', '_' and '-' only")
    return name


def seq_name(seq: int) -> str:
    return f"{int(seq):08d}"


def _mkdirs(*paths: str) -> None:
    for p in paths:
        os.makedirs(p, mode=0o700, exist_ok=True)


class HostQueue:
    def __init__(self, root: str, host: str):
        self.root = root
        self.host = check_name("timing host", host)
        self.base = os.path.join(root, host)
        self.worker_dir = os.path.join(self.base, "worker")
        self.register = os.path.join(self.worker_dir, "register.json")
        self.status = os.path.join(self.worker_dir, "status")
        self.runs_dir = os.path.join(self.base, "runs")
        self.tmp = os.path.join(self.worker_dir, "tmp")

    def make(self) -> "HostQueue":
        _mkdirs(self.worker_dir, self.tmp, self.runs_dir, os.path.join(self.base, "models"))
        return self

    def run(self, name: str) -> "RunQueue":
        return RunQueue(os.path.join(self.runs_dir, check_name("run", name)), name)


class RunQueue:
    PARTS = ("pending", "claimed", "log", "results", "closed", "tmp", "bad")

    def __init__(self, base: str, name: str):
        self.base = base
        self.name = name
        self.run_json = os.path.join(base, "run.json")
        self.submitted = os.path.join(base, "submitted")
        for part in self.PARTS:
            setattr(self, part + "_dir", os.path.join(base, part))
        self.tmp = self.tmp_dir

    def make(self) -> "RunQueue":
        _mkdirs(self.base, *(getattr(self, p + "_dir") for p in self.PARTS))
        return self

    def pending(self, seq: int) -> str:
        return os.path.join(self.pending_dir, seq_name(seq) + ".json")

    def claimed(self, seq: int) -> str:
        return os.path.join(self.claimed_dir, seq_name(seq) + ".json")

    def closed(self, seq: int) -> str:
        return os.path.join(self.closed_dir, seq_name(seq) + ".json")

    def log(self, seq: int) -> str:
        return os.path.join(self.log_dir, seq_name(seq) + ".jsonl")

    def result(self, seq: int) -> str:
        return os.path.join(self.results_dir, seq_name(seq) + ".json")

    def bad(self, name: str) -> str:
        return os.path.join(self.bad_dir, name)
