"""Records on the shared filesystem: sealed JSON, published by rename or rewritten in place, read past NFS caches."""
from __future__ import annotations

import errno
import hashlib
import json
import mmap
import os
import uuid
from typing import Any, Dict, List, Optional, Tuple

BLOCK = 4096
READ_CHUNK = 1 << 20


class BadRecord(ValueError):
    """A record that does not parse, lacks its seal, or fails it."""


def canonical(body: Dict[str, Any]) -> bytes:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def seal(body: Dict[str, Any]) -> Dict[str, Any]:
    """The body with "sha256" set over its canonical form without that field."""
    b = {k: v for k, v in body.items() if k != "sha256"}
    b["sha256"] = sha256_hex(canonical(b))
    return b


def unseal(data: bytes, schema: Optional[str] = None) -> Dict[str, Any]:
    """Parse a sealed record; BadRecord unless it parses, its seal holds and its schema matches."""
    try:
        rec = json.loads(data.decode().strip())
    except (UnicodeDecodeError, ValueError) as e:
        raise BadRecord(f"not JSON: {e}") from None
    if not isinstance(rec, dict) or "sha256" not in rec:
        raise BadRecord("no seal")
    want = rec["sha256"]
    body = {k: v for k, v in rec.items() if k != "sha256"}
    if sha256_hex(canonical(body)) != want:
        raise BadRecord("seal does not match")
    if schema is not None and rec.get("schema") != schema:
        raise BadRecord(f"schema {rec.get('schema')!r}, expected {schema!r}")
    return rec


def _fsync_dir(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_all(fd: int, data: bytes, offset: Optional[int] = None) -> None:
    """Write every byte, then fsync: on NFS ENOSPC may surface only at fsync or close."""
    view = memoryview(data)
    pos = 0
    while pos < len(view):
        n = os.pwrite(fd, view[pos:], offset + pos) if offset is not None else os.write(fd, view[pos:])
        pos += n
    os.fsync(fd)


def publish(path: str, body: Dict[str, Any], tmp_dir: str) -> Dict[str, Any]:
    """Seal body and publish it at path (temp file, fsync, rename); returns the record."""
    rec = seal(body)
    data = canonical(rec) + b"\n"
    tmp = os.path.join(tmp_dir, f".{os.path.basename(path)}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # a unique name: no O_EXCL on NFS
    try:
        write_all(fd, data)
    except BaseException:
        os.close(fd)
        _unlink_quiet(tmp)
        raise
    try:
        os.close(fd)    # close can report ENOSPC on NFS too
    except OSError:
        _unlink_quiet(tmp)
        raise
    try:
        os.rename(tmp, path)
    except FileNotFoundError:
        if not (os.path.exists(path) and read_fresh(path) == data):
            raise
    _fsync_dir(os.path.dirname(path))
    return rec


def move(src: str, dst: str) -> bool:
    """Rename src to dst; False if src was gone (another party's rename won)."""
    try:
        os.rename(src, dst)
    except FileNotFoundError:
        return os.path.exists(dst)
    _fsync_dir(os.path.dirname(dst))
    return True


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def read_fresh(path: str) -> bytes:
    """The file's bytes as the server holds them: O_DIRECT into an aligned buffer, or a plain read on EINVAL."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise
        with open(path, "rb") as f:
            return f.read()
    try:
        out = bytearray()
        buf = mmap.mmap(-1, READ_CHUNK)
        try:
            offset = 0
            while True:
                try:
                    n = os.preadv(fd, [buf], offset)
                except OSError as e:
                    if e.errno != errno.EINVAL:
                        raise
                    with open(path, "rb") as f:
                        return f.read()
                out += buf[:n]
                if n < READ_CHUNK:
                    return bytes(out)
                offset += n
        finally:
            buf.close()
    finally:
        os.close(fd)


def read_record(path: str, schema: Optional[str] = None) -> Dict[str, Any]:
    """A sealed record published at path (FileNotFoundError, BadRecord)."""
    return unseal(read_fresh(path), schema)


class StatusFile:
    """A record its one writer rewrites in place (pwrite at 0, fsync), block-padded so a shorter one leaves no tail."""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        self.size = os.fstat(self.fd).st_size

    def write(self, body: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        """Seal and write body; returns the record and the file's mtime, the NFS server's clock (telemetry only)."""
        rec = seal(body)
        data = canonical(rec) + b"\n"
        padded = data + b" " * ((-len(data)) % BLOCK)
        write_all(self.fd, padded, offset=0)
        if len(padded) < self.size:
            os.ftruncate(self.fd, len(padded))
            os.fsync(self.fd)
        self.size = len(padded)
        return rec, os.fstat(self.fd).st_mtime

    def close(self) -> None:
        os.close(self.fd)


def read_status(path: str, schema: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """A status record as the server holds it, or None if missing or torn (read again next poll)."""
    try:
        return unseal(read_fresh(path), schema)
    except (FileNotFoundError, BadRecord):
        return None


def parse_log(data: bytes) -> Tuple[List[Dict[str, Any]], int]:
    """(events, bytes consumed) of an append-only JSON-lines log, up to the first bad or out-of-sequence line."""
    events: List[Dict[str, Any]] = []
    pos = 0
    while True:
        end = data.find(b"\n", pos)
        if end < 0:
            break
        try:
            e = json.loads(data[pos:end].decode())
        except (UnicodeDecodeError, ValueError):
            break
        if not isinstance(e, dict) or e.get("n") != len(events):
            break
        events.append(e)
        pos = end + 1
    return events, pos


def log_line(n: int, event: Dict[str, Any]) -> bytes:
    return json.dumps(dict(event, n=n), sort_keys=True, separators=(",", ":")).encode() + b"\n"
