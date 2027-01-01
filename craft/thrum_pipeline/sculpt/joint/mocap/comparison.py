"""Private, camera-synchronised reference movies for verified motion clips.

A clip can use a fraction of a loop, speed changes or a hold. Its source
has a second clock, which can repeat an exposure or skip one. Keep both
mappings. Discard cameras rejected by the solve even if they look useful.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

import numpy as np


def placement(camera: dict) -> dict:
    """Project the fixed ground origin in the retargeted camera's metre scale."""
    pos, right, up, back = (np.asarray(camera[k], dtype=float) for k in ("position","right","up","back"))
    angle, aspect = camera["fov_y"], camera["aspect"]
    if (not 0 < angle < 180 or not 0 < aspect < math.inf or any(
            x.shape != (3,) or not np.isfinite(x).all() for x in (pos, right, up, back))):
        raise ValueError("Invalid motion reference calibration")
    field = 2 * float(pos @ back) * math.tan(math.radians(angle)/2)
    if not 0 < field < math.inf:
        raise ValueError("The reference origin is behind its camera")
    return dict(field=field, floor=[.5-float(pos @ right)/(field*aspect), .5+float(pos @ up)/field])


def timeline(sheet: dict, row: dict, info: dict) -> dict:
    ticks = np.asarray(info["ticks"])
    n, hz, fps, rate = row["samples"], row["fps"], info["fps"], info["rate"]
    if (ticks.ndim != 1 or len(ticks) < 2 or ticks.dtype.kind not in "iu" or
            ticks[0] != 0 or ticks[-1] != len(ticks)-1 or not np.isin(np.diff(ticks), [0, 1, 2]).all() or
            not isinstance(n, int) or n < 2 or not all(0 < v < math.inf for v in (fps, hz, rate)) or
            row["loop"] != info["loop"]):
        raise ValueError("Invalid motion reference clock")
    if row["loop"]:
        # The missing seam sample sits one interval beyond the last key.
        path = np.linspace(info["from"], info["to"], n+1)
    else:
        from .sphere import source_clock
        path = source_clock(info, ticks, n, hz)
    if not (0 <= path[0] < path[-1] <= ticks[-1] and np.isfinite(path).all() and (np.diff(path) >= 0).all()):
        raise ValueError("Motion clip outside its recording")
    cams = sheet["cameras"]
    selected = info["retained"]
    if (len(selected) < 2 or len(set(selected)) != len(selected)
            or any(type(i) is not int or i < 0 or i >= len(cams) for i in selected)):
        raise ValueError("Missing or repeated reference camera")
    width, height = sheet["size"]
    offset, panels = 0, []
    for camera in cams:
        w, h, angle = camera["width"], camera["height"], camera["yaw"]
        if (type(w) is not int or w <= 0 or type(h) is not int or h != height or h <= 0
                or not math.isfinite(angle) or not math.isfinite(info["head"])):
            raise ValueError("Invalid reference camera")
        yaw = round(math.degrees(angle))
        panels.append(dict(yaw=(yaw+180) % 360-180, bearing=angle-info["head"], panel=[offset,0,w,h]))
        offset += w
    if "cameras" in info:
        for panel, camera in zip(panels, info["cameras"], strict=True):
            panel.update(placement(camera))
    views = [panels[i] for i in selected]
    if width != offset or len({v["yaw"] for v in views}) != len(views):
        raise ValueError("Motion reference panels do not match the slate")
    return dict(views=views, size=sheet["size"], loop=row["loop"], path=path.tolist(),
                hz=hz, fps=fps, ticks=ticks.tolist())


def prepare(root: Path, verified: dict) -> dict:
    """Run after verify() has checked the original films and archived cameras.

    Only previously verified multi-view transfers get a film, never an idle,
    a splice, a generated transition or a clip from an unknown folder.
    """
    if not verified["transfers"]:
        return {}
    from ..speech import comparison as media
    from .plates import first
    from .receipt import child
    from .recording import digest

    web, home = root/"web", root/"workspace/studies/motion"
    actor, source = verified["actor"], verified["performer"]
    library = child(home, source)
    index = child(web/"public/lab/motion", actor)/"clips.json"
    initial = digest(index)
    rows = {r["name"]: r for r in json.loads(index.read_text())}
    out = child(web/".local-reference", actor)/"motion"
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for key, proof in sorted(verified["transfers"].items()):
            row = rows[key]
            src = row["source"]
            code = src["film"]
            sheet = child(library, code+".json")
            movie = sheet.with_suffix(".mp4")
            meta = first(sheet)
            info = json.loads(child(child(home/"solve", code)/actor, key+".json").read_text())
            track = proof["track"]
            if (not meta.get("wear") or row["body"] != verified["body"] or info["target"] != row["body"]
                    or src["performer"] != source or track != src["track_sha256"] or track != info["track_sha256"]
                    or proof["cameras"] != info["retained"] or proof["exposures"] != len(info["ticks"])
                    or not info["source"].endswith(":"+digest(sheet)+":"+digest(movie))):
                raise ValueError(f"{key} reference no longer belongs to the verified performance")
            record = timeline(meta, row, info)
            file = child(stage, track[:16]+".mp4")
            if not file.exists():
                media.muted(movie, file)
            times = np.arange(len(record["ticks"])) / record["fps"]
            stream = media.indexed(file, times) if record["fps"] == media.perform.RATE else None
            records[key] = dict(record, file=file.name, clip=row["file"], track=track, body=row["body"], stream=stream)
        if digest(index) != initial:
            raise ValueError("Clips changed while exporting the source movies")
        doc = stage/"index.json"
        doc.write_text(json.dumps(records, allow_nan=False, separators=(",",":"))+"\n")
        for file in stage.glob("*.mp4"):
            file.replace(out/file.name)
        doc.replace(out/doc.name)
    return {key: row["file"] for key, row in records.items()}
