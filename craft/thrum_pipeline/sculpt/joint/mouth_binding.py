"""Persist portrait displacements in body vertex order across dental refits."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile

import numpy as np


def bind(shape: dict, character: str, count: int, vertices) -> dict:
    """The working set includes the lining and changes with the arches.

    Positions in that set are temporary. Body vertex numbers survive changes
    to the dental cast on this same head. Keep the original table so a
    temporarily omitted point also works when it comes back.
    """
    ids = np.asarray(vertices)
    if (ids.ndim != 1 or ids.dtype.kind not in "ui" or len(ids) == 0
            or len(ids) != shape["count"] or np.any(ids < 0) or np.any(ids >= count)
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Invalid source vertices for photographed lips")
    if len(base64.b64decode(shape["move"], validate=True)) != 6 * len(ids):
        raise ValueError("Lip displacements and source vertices differ in length")
    if not character or not np.isfinite(shape["unit"]) or shape["unit"] <= 0:
        raise ValueError("Invalid lip measurement scale or character")
    return dict(shape, character=character, body=int(count), vertex=ids.tolist())


def write(file: Path, contents: dict):
    """The viewer can read a portrait during a build."""
    with tempfile.TemporaryDirectory(dir=file.parent) as tmp:
        pending = Path(tmp)/file.name
        pending.write_text(json.dumps(contents, separators=(",", ":"), allow_nan=False))
        pending.replace(file)


def preserve(folder: Path, character: str, log=print) -> bool:
    """Upgrade an older portrait while the actual source table still exists."""
    file = folder/"portrait.json"
    if not file.exists():
        return False
    portrait = json.loads(file.read_text())
    shape = portrait.get("shape")
    if not shape or "vertex" in shape:
        return False
    descriptor, binary = folder/"fitted.json", folder/"fitted.bin"
    if not (descriptor.exists() and binary.exists()):
        return False
    about = json.loads(descriptor.read_text())
    table = about["arrays"]["vertex"]
    if (about["character"] != character or table["type"] != "uint32"
            or table["shape"] != [shape["count"]]):
        log("[lips] Missing original vertex order. Remeasure with mouth_shape.")
        return False
    vertices = np.fromfile(binary, dtype="<u4", offset=table["at"], count=shape["count"])
    portrait["shape"] = bind(shape, character, about["vertices"], vertices)
    write(file, portrait)
    log(f"[lips] Saved {len(vertices)} body vertex numbers for the portrait before remeshing")
    return True

