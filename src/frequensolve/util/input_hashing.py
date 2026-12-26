"""Process-wide policy for external job input fingerprints."""

from __future__ import annotations

import hashlib
import os
import time
from collections import OrderedDict
from pathlib import Path
from threading import Lock, RLock
from typing import Callable, Optional

__all__ = ["configure_input_hashing"]

_DEFAULT_MODE = "auto"
_DEFAULT_LIMIT = 256 * 1024**2
_MODES = ("full", "auto", "light", "off")
_cache: OrderedDict[tuple, tuple[str, tuple]] = OrderedDict()
_lock = RLock()
# Concurrent planners for the same file share one read. A bounded set of
# locks avoids retaining file names or futures after an evaluation.
_read_locks = tuple(Lock() for _ in range(64))


def configure_input_hashing(
    mode: str = _DEFAULT_MODE, *, max_bytes: Optional[int] = None
) -> None:
    """Configure external input reads before constructing problems or running jobs.

    By default, auto hashes files up to and including 256 MiB and uses
    metadata above that limit. Full hashes content regardless of size.
    Both reuse cached digests for unchanged file versions in this process.
    Recently written files may be reread to disambiguate coarse timestamps.
    Light uses metadata for every file. Off also forces job execution.
    Metadata alone cannot verify the contents of a file.
    Model state, solver contracts and small job descriptions are still checked.
    Settings apply to this process and subsequently launched child processes.
    """
    if mode not in _MODES:
        raise ValueError(f"Input hashing must be one of {_MODES}")
    if max_bytes is not None:
        if mode != "auto" or not isinstance(max_bytes, int) or max_bytes < 0:
            raise ValueError("max_bytes requires auto mode and a nonnegative integer")
        os.environ["FS_INPUT_HASH_MAX_BYTES"] = str(max_bytes)
    else:
        os.environ.pop("FS_INPUT_HASH_MAX_BYTES", None)
    os.environ["FS_INPUT_HASHING"] = mode


def hashing_mode() -> str:
    mode = os.environ.get("FS_INPUT_HASHING", _DEFAULT_MODE).lower()
    if mode not in _MODES:
        raise ValueError(f"FS_INPUT_HASHING must be one of {_MODES}")
    return mode


def _version(path: Path) -> tuple:
    status = path.stat()
    return (
        status.st_dev,
        status.st_ino,
        status.st_size,
        status.st_mtime_ns,
        status.st_ctime_ns,
    )


def _recent(version: tuple) -> bool:
    # A Linux filesystem can stamp two writes with the same clock tick.
    # Treat the first second as ambiguous, including any future timestamp.
    return time.time_ns() - version[4] <= 1_000_000_000


def _witness(path: Path) -> str:
    """Check only the bytes of an input whose timestamp may still be reused."""
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return f"sha256:{checksum.hexdigest()}"


def _remember(key: tuple, digest: str, witnesses: tuple) -> None:
    with _lock:
        _cache[key] = (digest, witnesses)
        _cache.move_to_end(key)
        if len(_cache) > 4096:
            _cache.popitem(last=False)


def remember_published_file(path: Path, digest: str) -> None:
    """Carry the digest of a private staged file across its atomic rename."""
    version = _version(path)
    # Use the staged bytes as the witness. Reading the destination here
    # could pair a replaced file with the digest of the original.
    check = digest if _recent(version) else None
    _remember(("file", version, None), digest, (check, None))


def file_identity(
    path: Path,
    read: Callable[[Path], str],
    *,
    scope: str = "file",
    companion: Optional[Path] = None,
) -> str:
    """Memoize only the digest, never an open handle, array or job object."""
    version = _version(path)
    other = _version(companion) if companion is not None else None
    mode = hashing_mode()
    if mode in ("light", "off") or (
        mode == "auto"
        and max(version[2], other[2] if other else 0)
        > int(os.environ.get("FS_INPUT_HASH_MAX_BYTES", str(_DEFAULT_LIMIT)))
    ):
        metadata = (
            scope,
            path.name,
            version[2],
            version[3],
            (companion.name, other[2:4]) if companion and other else None,
        )
        return "stat:" + hashlib.sha256(repr(metadata).encode()).hexdigest()
    key = (scope, version, other)
    with _read_locks[hash(key) % len(_read_locks)]:
        return _cached_digest(key, path, read, companion)


def _cached_digest(
    key: tuple, path: Path, read: Callable[[Path], str], companion: Optional[Path]
) -> str:
    with _lock:
        cached = _cache.get(key)
        if cached is not None:
            _cache.move_to_end(key)
            if cached[1] == (None, None):
                return cached[0]

    # A cache hit spanning the end of the ambiguity window needs one last
    # content check. Keep I/O outside the global lock and inside the read lock.
    previous = cached[1] if cached is not None else (None, None)
    recent = (_recent(key[1]), companion is not None and _recent(key[2]))
    files = (path, companion)
    check = tuple(
        _witness(file) if file is not None and (new or old is not None) else None
        for file, new, old in zip(files, recent, previous)
    )
    if cached is not None and previous == check:
        digest = cached[0]
    else:
        digest = read(path)
        if any(
            file is not None and marker is not None and _witness(file) != marker
            for file, marker in zip(files, check)
        ):
            raise RuntimeError(f"Job input changed while being hashed: {path}")
    if _version(path) != key[1] or (
        companion is not None and _version(companion) != key[2]
    ):
        raise RuntimeError(f"Job input changed while being hashed: {path}")
    _remember(key, digest, tuple(v if new else None for v, new in zip(check, recent)))
    return digest
