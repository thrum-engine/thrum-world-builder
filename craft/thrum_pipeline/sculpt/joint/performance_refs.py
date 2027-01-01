"""Translate two accepted studio sheets into inputs of the facial performance solvers.

Only labelled face and expression cells are read. The source sheets and portrait
directory are never changed. A failed view cannot become an observation of teeth.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from PIL import Image

DENTAL = {
    "teeth": "bared_front", "teeth_left": "bared_left45", "teeth_right": "bared_right45",
    "mouth_open": "open_front", "mouth_open_left": "open_left45", "mouth_open_right": "open_right45",
}


def fingerprint(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fields(folder: Path, sheet: str, names: dict) -> tuple[dict, dict]:
    meta = json.loads((folder / f"order_{sheet}.json").read_text())
    if meta["sheet"] != sheet:
        raise ValueError(f"Expected {sheet} data at {folder}")
    tested = json.loads((folder / f"{sheet}_check.json").read_text())
    cells = {c["id"]: c for c in meta["fields"]}
    if len(cells) != len(meta["fields"]):
        raise ValueError(f"Duplicate fields in {sheet}")
    fails = [c for c in tested["checks"] if not c["ok"]]
    if (not tested["ok"] and not fails) or any(c.get("field") not in cells for c in fails):
        raise ValueError(f"{sheet} needs a new check")
    ignored = {c["field"]: c["meaning"] for c in fails if c["field"] in names}
    if sheet == "expressions" and (ignored or set(names) - cells.keys()):
        raise ValueError(f"Incomplete or failed expression cells in {folder}: {ignored or set(names) - cells.keys()}")
    usable = {k: cells[k] for k in names if k in cells and k not in ignored}
    if sheet == "face" and "teeth" not in usable:
        raise ValueError(f"Missing reliable front view of the teeth at {folder}")
    with Image.open(folder / f"{sheet}.png") as im:
        sx, sy = im.width / meta["width"], im.height / meta["height"]
        if abs(sx - sy) > 1 / min(meta["height"], meta["width"]):
            raise ValueError(f"Unexpected aspect ratio for {sheet}")
        boxes = {}
        for k, f in usable.items():
            x, y = f["x"], f["y"]
            a, b, c, d = (round(x * sx), round(y * sy), round((x + f["w"]) * sx), round((y + f["h"]) * sy))
            if not (0 <= a < c <= im.width and 0 <= b < d <= im.height):
                raise ValueError(f"Invalid bounds for {k}")
            boxes[k] = (a, b, c, d)
        # One lens is fitted to every expression. The studio rounds each tile's
        # edges independently. Trim to the common frame without stretching it.
        if sheet == "expressions":
            widths, heights = zip(*[(r-l, b-t) for l, t, r, b in boxes.values()])
            w, h = min(widths), min(heights)
            if max(widths) > w * 1.01 or max(heights) > h * 1.01:
                raise ValueError(f"Cannot use one frame for the expression cells in {folder}")
            for k, (l, t, r, b) in boxes.items():
                x, y = (l + r - w) // 2, (t + b - h) // 2
                boxes[k] = x, y, x + w, y + h
    return boxes, ignored


def selected(root: Path) -> dict[str, Path]:
    """Resolve the accepted face and expression runs or a frozen pair of folders."""
    index = root / "accepted.json"
    runs = json.loads(index.read_text()) if index.is_file() else {}
    selected = {}
    for key in ("face", "expressions"):
        if index.is_file() and (key not in runs or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", runs[key])):
            raise ValueError(f"No accepted {key} sheet in {index}")
        selected[key] = root / key / runs.get(key, "")
    return selected


def layout(who: str, sheets: dict[str, Path], root: Path) -> tuple[Path, dict, dict]:
    """Read the checks and pixel bounds without decoding the large sheets."""
    from .expression_library import PICTURED
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", who):
        raise ValueError(f"Invalid actor key {who!r}")
    mapping = {"expressions": {f"feel_{k}": k for k in ("neutral", *PICTURED)}, "face": DENTAL}
    record = {}
    for sheet, names in mapping.items():
        folder = sheets[sheet]
        boxes, omitted = fields(folder, sheet, names)
        record[sheet] = dict(sha256=fingerprint(folder / f"{sheet}.png"), boxes=boxes, omitted=omitted)
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:20]
    return root / who / key, record, mapping


def prepare(who: str, sheets: dict[str, Path], root: Path) -> Path:
    """Return a cache directory containing <who>/ and picks.json for the facial solvers."""
    dest, record, mapping = layout(who, sheets, root)
    if (dest / "observations.json").is_file():
        outputs = json.loads((dest / "observations.json").read_text())["outputs"]
        if outputs and all((dest / k).is_file() and fingerprint(dest / k) == v for k, v in outputs.items()):
            return dest
        raise ValueError(f"Damaged performance references at {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / dest.name
        out = staging / who
        out.mkdir(parents=True)
        for sheet, names in mapping.items():
            with Image.open(sheets[sheet] / f"{sheet}.png") as im:
                for k, box in record[sheet]["boxes"].items():
                    tile = im.crop(box).convert("RGB")
                    stem = out / f"{who}_{names[k]}"
                    tile.save(stem.with_suffix(".png"))
                    tile.resize(tuple(round(x / 2) for x in tile.size), Image.Resampling.LANCZOS).save(out / (stem.name + "_half.png"))
        chosen = f"{who}_bared_front"
        (staging / "picks.json").write_text(json.dumps({chosen: chosen + ".png"}))
        record["outputs"] = {str(f.relative_to(staging)):fingerprint(f) for f in sorted(staging.rglob("*")) if f.is_file()}
        (staging / "observations.json").write_text(json.dumps(record, indent=1))
        staging.rename(dest)
    return dest


if __name__ == "__main__":
    from ...contract import ROOT

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("subject")
    ap.add_argument("sheets", type=Path)
    opt = ap.parse_args()
    print(prepare(opt.subject, selected(opt.sheets), ROOT / "workspace/performance/refs"))
