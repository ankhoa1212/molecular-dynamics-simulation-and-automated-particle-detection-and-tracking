"""Crash-safe writes and input fingerprints for files other steps trust on rerun.

A file that marks work as done or caches a result must never be left half-written: a
crash mid-write would leave a truncated file the next run trusts. ``atomic_write_text``
and ``atomic_savez`` write to a temporary file in the same directory and rename it into
place, which is atomic on POSIX filesystems.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _new_file_mode() -> int:
    """Mode a plain ``open(path, "w")`` would give a new file (0o666 minus the umask)."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        # mkstemp creates the file owner-only (0o600); give it a normal file's mode.
        os.chmod(tmp, _new_file_mode())
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_savez(path: Path, compressed: bool = False, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".npz")
    try:
        os.chmod(tmp, _new_file_mode())
        with os.fdopen(fd, "wb") as fh:
            (np.savez_compressed if compressed else np.savez)(fh, **arrays)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def file_identity(path: Path) -> dict | None:
    """Name, size and modification time of ``path``, or None if it doesn't exist."""
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return {"name": path.name, "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def fingerprint(value: Any) -> str:
    """Stable hash of a JSON-serializable value (dict keys sorted)."""
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run_entropy(run: str) -> int:
    """A run name as seed entropy, so runs with different names hold different frames."""
    return int(fingerprint(run), 16)
