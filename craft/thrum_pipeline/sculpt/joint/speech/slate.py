"""Prepare one locked multi-view facial performance slate.
Use only checked, dressed head photographs. No body pictures are read.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess as sp

import numpy as np


def centres(sheet, fields):
    """The same Google landmark detector as the film reader, on dressed head fields only."""
    from .. import face_reader

    labels = "".join(f"[p{i}]" for i in range(len(fields)))
    filters = [f"[0:v]split={len(fields)}{labels}"]
    for i, f in enumerate(fields):
        x, y, w, h = (f[k] for k in ("x", "y", "w", "h"))
        filters.append(
            f"[p{i}]crop={w}:{h}:{x}:{y}:exact=1,scale=1024:896:flags=area:"
            f"force_original_aspect_ratio=decrease,pad=1024:896:0:0:white[v{i}]")
    outputs = "".join(f"[v{i}]" for i in range(len(fields)))
    filters.append(f"{outputs}vstack=inputs={len(fields)}[plate]")
    raw = sp.check_output([
        "ffmpeg", "-nostdin", "-threads", "1", "-v", "error", "-i", str(sheet/"hair.png"),
        "-filter_complex_threads", "1", "-filter_complex", ";".join(filters), "-map", "[plate]",
        "-pix_fmt", "rgb24", "-frames:v", "1", "-f", "rawvideo", "-"])
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(len(fields), 896, 1024, 3)
    p, _, ids = face_reader.landmarks(list(frames), follow=False)
    rigid = face_reader.Head(ids).rigid
    boxes = []
    for f, xy in zip(fields, p[:, rigid], strict=True):
        scale = max(f["w"]/1024., f["h"]/896.)
        # Discard isolated distant marks on the inferred hidden side.
        a, b = np.quantile(xy, [.01, .99], axis=0)*scale
        if not (np.all(a >= 0) and np.all(b > a) and np.all(b <= [f["w"], f["h"]])):
            raise ValueError(f"Unreliable face bounds for {f['id']}")
        boxes.append(((a+b)/2, (b-a)*f["mm_per_px"]))
    return boxes


def close_views(fields, boxes, width, height):
    """Keep a quarter face of travel to either side in the tightest view."""
    scale = 1.5 * max(max(w/width, h/height) for _, (w,h) in boxes)
    frames = []
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid measured face dimensions")
    for f, (centre, _) in zip(fields, boxes, strict=True):
        w, h = map(round, np.array([width, height])*scale/f["mm_per_px"])
        dx, dy = map(round, np.asarray(centre) - [w/2, h/2])
        if not 0 < w <= f["w"] or not 0 < h <= f["h"]:
            raise ValueError("Insufficient portrait margin for the common camera crop")
        x = f["x"] + max(0, min(f["w"]-w, dx))
        y = f["y"] + max(0, min(f["h"]-h, dy))
        frames.append((x, y, w, h))
    return frames, scale


def prepare(sheet: Path, folder: Path, yaws=(0, 45), *, height=736, width=640, close=False):
    """Preserve the field framing or centre measured equal-scale crops on the face."""
    order = json.loads((sheet/"order_hair.json").read_text())
    checks = json.loads((sheet/"hair_check.json").read_text())["checks"]
    if (order["sheet"] != "hair" or len(yaws) not in (2,3) or yaws[0] != 0
            or not 25 <= abs(yaws[1]) <= 60 or (len(yaws) == 3 and abs(yaws[2]) != 90)):
        raise ValueError("Expected frontal and three-quarter head tiles with an optional profile")
    if min(width, height) <= 0 or width % 32 or height % 32:
        raise ValueError("Use positive multiples of 32 for capture panels")
    fields, frames = [], []
    for yaw in yaws:
        candidates = [s for s in order["fields"] if s["group"] == "head" and not s["pitch"] and s["yaw"] == yaw]
        if len(candidates) != 1:
            raise ValueError(f"Need one head field for yaw {yaw}")
        f = candidates[0]
        if any(not c["ok"] and c.get("field") == f["id"] for c in checks):
            raise ValueError(f"Needs review before capture: {f['id']}")
        x, y, w, h = (f[k] for k in ("x", "y", "w", "h"))
        if min(x,y) < 0 or w <= 0 or h <= 0 or x+w > order["width"] or y+h > order["height"]:
            raise ValueError("Head field outside sheet")
        if close and (not np.isfinite(f["mm_per_px"]) or f["mm_per_px"] <= 0):
            raise ValueError("A common close crop requires calibrated fields")
        fields.append(f)
        frames.append((x, y, w, h))

    tags = "abc"[:len(fields)]
    filters = [f"[0:v]split={len(tags)}" + "".join(f"[{tag}]" for tag in tags)]
    specs = []
    if close:
        frames, scale = close_views(fields, centres(sheet, fields), width, height)
    for tag, f, bounds in zip(tags, fields, frames, strict=True):
        x, y, w, h = bounds
        specs.append(dict(field=f["id"], yaw=f["yaw"], panel=[len(specs)*width,0,width,height], crop=list(bounds)))
        pad = "" if close else f":force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:white"
        filters.append(f"[{tag}]crop={w}:{h}:{x}:{y}:exact=1,scale={width}:{height}:flags=lanczos{pad},setsar=1[{tag}out]")
    folder.mkdir(exist_ok=True, parents=True)
    filters.append("".join(f"[{tag}out]" for tag in tags) + f"hstack=inputs={len(tags)}[plate]")
    output = folder / "angles.png"
    sp.run(["ffmpeg","-v","error","-nostdin","-y","-threads","1","-i",str(sheet/"hair.png"),
            "-filter_complex_threads","1","-filter_complex",";".join(filters),"-map","[plate]","-frames:v","1",str(output)],check=True)
    details = dict(version=1, size=[len(tags)*width,height], views=specs, first_sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    if close:
        details["mm_per_px"] = scale
    output.with_suffix(".json").write_text(json.dumps(details,indent=2)+"\n")
    return details


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("portrait_sheet",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--angle",type=int,default=45)
    p.add_argument("--profile", type=int, choices=(-90,90))
    p.add_argument("--close", action="store_true", help="Centre equal-scale fields on the face")
    a = p.parse_args()
    views = (0, a.angle, a.profile) if a.profile else (0, a.angle)
    shape = dict(width=512, height=640) if a.profile else {}
    print(prepare(a.portrait_sheet, a.output, views, close=a.close, **shape))

