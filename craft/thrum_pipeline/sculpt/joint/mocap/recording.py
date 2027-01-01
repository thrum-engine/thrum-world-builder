"""Identify the filmed performance independently of the shape that performs it.

A clip name is allowed to survive a retake. Its landmarks, measured floor and
bone solution must all refer to the same bytes, even when a copy preserves mtime.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def measurement(path: Path) -> str:
    """Version the detector output separately from the skeletal fit."""
    return "landmarks-1:" + digest(path)


def solution(source: str, *, kind: str, lo: int = 0, hi: int | None = None, first: Path | None = None) -> str:
    """Only inputs to tracking. Changes of speed or mood reuse the same track."""
    return json.dumps(["pose-2" if kind == "cycle" else "pose-3", source, kind, lo, hi, digest(first / "found.npz") if first else None],
                      separators=(",", ":"))


def current(file: Path, key: str, expected: str) -> bool:
    if not file.is_file():
        return False
    try:
        with np.load(file) as data:
            return key in data and str(data[key]) == expected
    except (BadZipFile, ValueError, EOFError, OSError):
        return False


@contextmanager
def writing(file: Path):
    """Readers in another build see the last complete pass until this one succeeds."""
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, prefix=f".{file.name}.", delete=False) as out:
        tmp = Path(out.name)
        try:
            yield out
            out.close()
            tmp.replace(file)
        finally:
            tmp.unlink(missing_ok=True)

