"""Audit one marked split-screen performance, before fitting or resampling it.

    python -m thrum_pipeline.sculpt.joint.mocap.paired sheet.json recording.mp4 output

sheet.json is from the two fixed review cameras at the initial pose. A calibration
movie may contain a list of such poses. Never use later poses as observations.
The optional clocks report explicitly compares left and right foot lifts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .cadence import compare_lifts
from .multiview import BANDS, BAND_VERSION, View, bands, band_centres, time_test, triangulate
from .recording import writing, current, digest


def cameras(meta: dict) -> tuple[View, ...]:
    views = tuple(View.load(x) for x in meta["cameras"])
    if len(views) < 2:
        raise ValueError("Provide at least two calibrated cameras")
    a = views[0]
    if any(v.size != a.size for v in views) or tuple(meta["size"]) != (len(views)*a.size[0], a.size[1]):
        raise ValueError("All panels must match their calibrated size")
    for i, cam in enumerate(views):
        if any(np.linalg.norm(cam.eye - b.eye) < 1e-6 for b in views[:i]):
            raise ValueError("Two panels have the same camera centre")
    return views


def observations(movie: Path, folder: Path, meta: dict) -> dict:
    from . import look

    views = cameras(meta)
    stamp = BAND_VERSION + ":" + digest(movie)
    file = folder / "observations.npz"
    if not current(file, "source", stamp):
        rgb, fps = look.film(movie)
        if tuple(rgb.shape[1:3][::-1]) != tuple(meta["size"]):
            raise ValueError("Recording size differs from the original calibration")
        rows = []
        for panel in np.split(rgb, len(views), axis=2):
            tracked = look.body(panel)
            marked = np.stack([bands(frame, moments=True, pose=p) for frame,p in zip(panel, tracked["pose"])])
            rows.append((marked, tracked["pose"], tracked["deep"]))
        marks, pose, deep = [np.stack(views) for views in zip(*rows)]
        with writing(file) as target:
            np.savez(target, source=stamp, marks=marks, pose=pose, deep=deep, fps=fps, size=meta["size"])
    with np.load(file) as f:
        if not np.array_equal(f["size"], meta["size"]):
            raise ValueError("Calibration changed without changing the movie")
        return dict(f)


def timing(a: View, u: np.ndarray, b: View, v: np.ndarray, fps: float) -> dict:
    _, miss = triangulate(a, u, b, v)
    visible = np.isfinite(miss)
    result = dict(valid=int(visible.sum()), total=int(miss.size))
    if not visible.any():
        return result
    distances = 1000 * np.abs(miss[visible])
    scores = time_test(a, u, b, v, fps)
    result.update(median_mm=float(np.median(distances)), p90_mm=float(np.quantile(distances,.90)))
    if scores:
        result["best"] = min(scores, key=lambda x: (x["median"], abs(x["lag"])))
        result["zero"] = next((x for x in scores if x["lag"] == 0), None)
    return result


def compare(meta: dict, data: dict) -> dict:
    views = cameras(meta)
    reports = [compare_views(views[0], b, data, i) for i, b in enumerate(views[1:],1)]
    if len(reports) > 1:
        reports[0]["additional"] = reports[1:]
    return reports[0]


def compare_views(a: View, b: View, data: dict, second: int):
    m, p, fps = data["marks"][[0,second]], data["pose"][[0,second]], float(data["fps"])
    if m.shape[:2] != p.shape[:2] or len(p) != 2 or p.shape[1] == 0:
        raise ValueError("Missing or unequal exposures")
    p[(p[..., 2] < .4) | (p[..., 0] == 0)] = np.nan
    axes = p[:, :, [13,14,25,26], :2]
    u, v = band_centres(a, m[0], b, m[1], axes[0], axes[1])
    result = dict(fps=fps, frames=len(u), steps=compare_lifts(m, fps, a.size[1]))
    for k, name in enumerate(BANDS):
        result[name] = timing(a,u[:,k],b,v[:,k],fps)
    result["ankles"] = timing(a,u[:,2:],b,v[:,2:],fps)
    result["opposite_ankles"] = timing(a,u[:,2:],b,v[:,3:1:-1],fps)
    result["wrists"] = timing(a,u[:,:2],b,v[:,:2],fps)
    body = p[:,:,[11,12,13,14,15,16,25,26,27,28,29,30,31,32],:2]
    result["joints"] = timing(a,body[0],b,body[1],fps)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("movie", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    meta = json.loads(args.calibration.read_text())
    if isinstance(meta, list):
        meta = meta[0]
    data = observations(args.movie,args.out,meta)
    report = compare(meta,data)
    report.update(source=str(data["source"]), calibration=digest(args.calibration))
    raw = json.dumps(report,indent=2,allow_nan=False)
    with writing(args.out/"timing.json") as f:
        f.write((raw+"\n").encode())
    print(raw)


if __name__ == "__main__":
    main()
