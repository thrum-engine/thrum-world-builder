"""Publish the mouth comparison crops beside the local development viewer.

Only the decoded region passed to the fit is needed. Never give the viewer
a workspace path, the complete source photograph or an unfiltered folder.
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ...contract import ROOT
from .mocap.receipt import child


def publish(actor: str, rows: list[dict], crops: list[np.ndarray], *, web: Path | None = None) -> Path:
    root = (web if web is not None else ROOT / "web") / ".local-reference"
    target = child(root, actor) / "mouth"
    if not target.resolve().is_relative_to(root.resolve()) or root.is_symlink():
        raise ValueError("Mouth comparisons must stay in the local reference folder")
    target.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        for row, crop in zip(rows, crops, strict=True):
            if crop.shape != (*reversed(row["crop"]), 3) or crop.dtype != np.uint8 or not crop.size:
                raise ValueError("The mouth crop must match the fitted view")
            data = io.BytesIO()
            Image.fromarray(crop).save(data, format="PNG")
            name = hashlib.sha256(data.getvalue()).hexdigest() + ".png"
            (stage / name).write_bytes(data.getvalue())
            records.append({**row, "picture": name})
        doc = stage / "views.json"
        doc.write_text(json.dumps(records, allow_nan=False, separators=(",", ":")) + "\n")
        for png in stage.glob("*.png"):
            png.replace(target / png.name)
        doc.replace(target / doc.name)
    return target / doc.name
