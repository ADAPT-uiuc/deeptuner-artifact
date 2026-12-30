"""The looks log (one JSON line per evaluation on validation, test or sealed inputs) and the sealed guard."""
import hashlib
import json
import os
import socket
import sys
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..utils.config import ConfigError


class SealedInputError(RuntimeError):
    """An input on the sealed list, in a command that did not open it."""


def _data_path(env: str, *default: str) -> str:
    p = os.environ.get(env)
    if p:
        return os.path.expandvars(p)
    root = os.environ.get("DEEPTUNER_DATA")
    if not root:
        raise ConfigError(f"{env} is unset and so is DEEPTUNER_DATA: no {' '.join(default[-1:])} to use")
    return os.path.join(root, *default)


def looks_path() -> str:
    return _data_path("DEEPTUNER_LOOKS", "looks", "looks.jsonl")


def sealed_path() -> str:
    return _data_path("DEEPTUNER_SEALED", "inputs", "sealed", "patterns.sha256")


_hash_cache: Dict[Tuple[str, int, int], str] = {}


def file_sha256(path: str, data: Optional[bytes] = None) -> str:
    """A file's sha256, cached per process by path, size and mtime; `data` is its bytes if already read."""
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _hash_cache:
        if data is not None:
            _hash_cache[key] = hashlib.sha256(data).hexdigest()
        else:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            _hash_cache[key] = h.hexdigest()
    return _hash_cache[key]


class SealedList:
    """The sealed patterns, with file sizes when the sealed files sit beside the list: other sizes are never hashed."""

    def __init__(self, path: str):
        if not os.path.exists(path):
            raise ConfigError(f"the sealed list {path} is missing: no evaluation runs without it "
                              f"(DEEPTUNER_SEALED names another)")
        with open(path) as f:
            self.hashes: Set[str] = {ln.split()[0].lower() for ln in f if ln.strip() and not ln.startswith("#")}
        bad = [h for h in self.hashes if len(h) != 64 or any(c not in "0123456789abcdef" for c in h)]
        if bad:
            raise ConfigError(f"the sealed list {path} has lines that are not sha256 digests: {bad[:2]}")
        self.path = path
        self.sizes: Optional[Set[int]] = None
        csr = os.path.join(os.path.dirname(path), "csr")
        if os.path.isdir(csr):
            files = [os.path.join(csr, n) for n in os.listdir(csr) if n.endswith(".csr")]
            if len(files) == len(self.hashes):
                self.sizes = {os.stat(p).st_size for p in files}

    def may_hold(self, size: int) -> bool:
        return self.sizes is None or size in self.sizes

    def holds(self, digest: str) -> bool:
        return digest.lower() in self.hashes


class _State:
    sealed: Optional[SealedList] = None
    opened: Optional[Dict[str, Any]] = None
    reason: Optional[str] = None


_state = _State()


def reset() -> None:
    """Forget the loaded list, an opening and the reason (tests; a new command)."""
    _state.sealed, _state.opened, _state.reason = None, None, None
    _hash_cache.clear()


def sealed_list() -> SealedList:
    if _state.sealed is None or _state.sealed.path != sealed_path():
        _state.sealed = SealedList(sealed_path())
    return _state.sealed


def is_sealed(path: str, data: Optional[bytes] = None) -> bool:
    """Whether the file's pattern is on the sealed list; a path with no file is not read, so it is not a look."""
    lst = sealed_list()
    if not os.path.isfile(path) or not lst.may_hold(os.stat(path).st_size):
        return False
    return lst.holds(file_sha256(path, data))


def check(paths: Iterable[str], what: str = "input") -> List[str]:
    """Stop if any file is sealed and the list was not opened; return the sealed ones (opened)."""
    hits = [p for p in paths if is_sealed(p)]
    if hits and _state.opened is None:
        raise SealedInputError(
            f"{len(hits)} {what}(s) on the sealed list, e.g. {os.path.basename(hits[0])}: the sealed set is "
            f"opened only with --open-sealed and a file of frozen config hashes")
    return hits


def check_bytes(path: str, data: bytes) -> bool:
    """The loader's check: the file's bytes are already in memory."""
    hit = is_sealed(path, data)
    if hit and _state.opened is None:
        raise SealedInputError(f"{os.path.basename(path)} is on the sealed list: the sealed set is opened only "
                               f"with --open-sealed and a file of frozen config hashes")
    return hit


def opened() -> bool:
    return _state.opened is not None


def set_reason(reason: Optional[str]) -> None:
    _state.reason = reason


def reason() -> str:
    return (_state.reason or os.environ.get("DEEPTUNER_LOOK_REASON") or os.environ.get("DEEPTUNER_EXPERIMENT")
            or "unstated")


def require_writable() -> str:
    """The log must take a row before a command looks at anything."""
    path = looks_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    os.close(fd)
    return path


def append(kind: str, split: str, **fields: Any) -> Dict[str, Any]:
    """Append one look; the time, host, code, evidence type, experiment and reason are added here."""
    from ..utils.run_record import code_revision
    row = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "kind": kind, "split": split}
    row.update(fields)
    code = code_revision()
    row.update(host=socket.gethostname(), code=code.get("commit"), code_dirty=code.get("dirty"),
               evidence_type=os.environ.get("DEEPTUNER_EVIDENCE_TYPE"),
               experiment=os.environ.get("DEEPTUNER_EXPERIMENT"), reason=reason(),
               sealed_opened=opened(), argv=list(sys.argv))
    line = json.dumps(_finite(row), sort_keys=True, default=str, allow_nan=False) + "\n"
    path = require_writable()
    fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    try:
        os.write(fd, line.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    return row


def _finite(v: Any) -> Any:
    """NaN and infinities as None, so every row is strict JSON."""
    if isinstance(v, float):
        return v if v == v and v not in (float("inf"), float("-inf")) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


def inputs_digest(digests: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(digests)).encode()).hexdigest()


def command_config_sha256() -> Optional[str]:
    """The sha256 of the --config file this command was given, if any."""
    from ..utils.run_record import config_file_from_argv
    path = config_file_from_argv(sys.argv)
    return file_sha256(path) if path and os.path.isfile(path) else None


def describe_inputs(paths: Sequence[str], digests: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Count, pattern digest and number of sealed inputs of a list of input files; `digests`: known sha256 values."""
    digests = list(digests) if digests is not None else [file_sha256(p) for p in paths]
    lst = sealed_list()
    sealed = sum(lst.holds(d) for d in digests)
    return {"inputs": len(digests), "inputs_digest": inputs_digest(digests), "sealed_inputs": sealed}


def split_of(desc: Dict[str, Any], default: str) -> str:
    return "sealed" if desc.get("sealed_inputs") else default


def open_sealed(frozen_file: str, config_sha256s: Sequence[Optional[str]]) -> Dict[str, Any]:
    """Open the sealed list for this command: every config hash must be in the frozen file; logged before scoring."""
    if not os.path.exists(frozen_file):
        raise ConfigError(f"--open-sealed: {frozen_file} does not exist")
    with open(frozen_file) as f:
        frozen = {ln.split()[0].lower() for ln in f if ln.strip() and not ln.startswith("#")}
    shas = [s for s in config_sha256s if s]
    if not shas:
        raise ConfigError("--open-sealed: this command has no config whose hash could be checked")
    missing = [s for s in shas if s.lower() not in frozen]
    if missing:
        raise ConfigError(f"--open-sealed: config {missing[0][:12]} is not among the {len(frozen)} frozen in "
                          f"{frozen_file}")
    sealed_list()
    rec = {"frozen_file": os.path.abspath(frozen_file), "frozen_sha256": file_sha256(frozen_file),
           "configs": shas, "sealed_list": sealed_path(), "sealed_list_sha256": file_sha256(sealed_path())}
    _state.opened = rec
    append("sealed-opening", "sealed", **rec)
    return rec
