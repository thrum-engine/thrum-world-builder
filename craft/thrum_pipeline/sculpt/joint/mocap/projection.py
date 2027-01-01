"""Check a captured skeleton against the film before transferring it.

This uses the actual angular track, before a receiving character, contacts
or interpolation can obscure a bad measurement. Compare the projected wrist
and ankle markers with the raw coloured patches in each retained view,
including measurements omitted by a detector or discounted in the fit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import multiview
from .recording import digest, writing


def review(observed: np.ndarray, predicted: np.ndarray, seen: np.ndarray,
           cameras: list[int], fps: float, rays: np.ndarray) -> dict:
    """Pixel errors and sustained misses, separately by view and joint.

    A rectangle of width w has transverse variance w²/12. The two
    principal variances give the RMS dimension of the observed patch.
    Use the larger of that and its usual width in this view so a sliver
    seen during occlusion never creates a tiny tolerance. A sustained
    error spans at least two distinct exposures, about 1/12 s. Record
    disagreements separately when two other views both support the fit.
    These are gross tracking checks. Passing does not establish likeness.
    """
    shape = (len(cameras), len(seen), len(multiview.BANDS))
    if (observed.shape != (*shape, 6) or predicted.shape != (*shape, 2)
            or rays.shape != (*shape, 3) or not np.isfinite(rays[:, seen]).all()
            or len(cameras) < 2 or len(set(cameras)) != len(cameras)
            or not np.isfinite(fps) or fps <= 0 or seen.dtype != bool or seen.ndim != 1
            or not np.isfinite(predicted[:, seen]).all()):
        raise ValueError("Inconsistent marker projections or exposure clock")
    found = (observed[..., 2] > 0) & np.isfinite(observed).all(-1) & seen[None, :, None]
    span = np.sqrt(np.maximum(0., 6 * (observed[..., 3] + observed[..., 5])))
    error = np.linalg.norm(predicted - observed[..., :2], axis=-1)
    scale = np.full(shape, np.inf)
    rows, faults, conflicts = [], [], []
    for view, camera in enumerate(cameras):
        for j, joint in enumerate(multiview.BANDS):
            valid = found[view, :, j]
            row = dict(camera=int(camera), marker=joint, observed=int(valid.sum()))
            rows.append(row)
            if not valid.any():
                continue
            size = span[view, valid, j]
            distance = error[view, valid, j]
            width = max(1., float(np.median(size)))
            scale[view, valid, j] = distance / np.maximum(width, size)
            row.update(typical_px=round(width, 2), median_px=round(float(np.median(distance)), 2),
                       p95_px=round(float(np.percentile(distance, 95)), 2),
                       worst_px=round(float(distance.max()), 2),
                       worst_tick=int(np.flatnonzero(valid)[distance.argmax()]))
    missing = [name for j, name in enumerate(multiview.BANDS)
               if not found[:, :, j].any()]
    need = max(2, round(fps / 12))
    # Two panels looking along the same axis cannot independently
    # establish depth. Require a baseline that limits the transverse
    # error amplification to a factor of five (1 / sin(angle)).
    support = np.zeros(shape[1:], dtype=bool)
    for i, d in enumerate(rays):
        for k in range(i):
            angle = np.linalg.norm(np.cross(d, rays[k]), axis=-1)
            support |= (scale[i] <= 1) & (scale[k] <= 1) & (angle > .2)
    for view, camera in enumerate(cameras):
        for j, joint in enumerate(multiview.BANDS):
            bad = found[view, :, j] & (scale[view, :, j] > 1.5)
            edges = np.flatnonzero(np.diff(np.r_[False, bad, False]))
            for a, b in edges.reshape(-1, 2):
                if b-a < need:
                    continue
                miss = scale[view, a:b, j]
                # Other views are evidence only where this one failed.
                # A missing camera or a repeated exposure never votes.
                peers = support[a:b, j]
                dest = conflicts if peers.all() else faults
                dest.append(dict(camera=int(camera), marker=joint, first=int(a), last=int(b-1),
                                 worst=int(a+miss.argmax()), widths=round(float(miss.max()), 2)))
    return dict(observed=int(seen.sum()), rows=rows, missing=missing, misses=faults, conflicts=conflicts)


def compare(body, meta: dict, data: dict, track: dict) -> dict:
    """Replay the recorded rotations on the calibration rig, with no tracking model."""
    import torch

    from . import paired, plates, solve, stereo

    motion = solve.Moves(body)
    if body.sha != meta["model"] or not np.array_equal(track["channels"], motion.names):
        raise ValueError("The projection check needs the original capture skeleton")
    original = paired.cameras(meta)
    kept = [int(i) for i in track.get("retained", range(len(original)))]
    views = [original[i] for i in kept]
    sheet = dict(meta, cameras=[meta["cameras"][i] for i in kept])
    index = track["index"]
    marks = data["marks"][kept][:, index]
    pose = plates.limbs(data["pose"][kept][:, index], marks, views)
    centre, parent, _ = stereo.cuffs(body, sheet, pose, marks, views)
    now = motion.pose(stereo.tensor(track["th"]), torch.zeros(len(solve.GROW), dtype=solve.D))
    # A cuff is rigidly attached along the forearm or shin. Reconstruct
    # its position independently of the projection Jacobian in stereo.py.
    local = centre.numpy() - body.pivot[parent.numpy()]
    bands = now["P"][:, parent].numpy() + np.einsum("ftij,tj->fti", now["G"][:, parent].numpy(), local)
    pixels = np.array([view.project(bands) for view in views])
    seen = np.isin(np.arange(len(index)), track["ticks"])
    rays = np.array([view.rays(uv) for view, uv in zip(views, pixels, strict=True)])
    return review(marks, pixels, seen, kept, float(track["fps"]), rays)


def require(report: dict):
    if report["missing"]:
        raise ValueError("No visible marker for " + ", ".join(report["missing"]))
    if report["misses"]:
        r = report["misses"][0]
        raise ValueError(f"{r['marker']} misses the film in view {r['camera']} at ticks "
                         f"{r['first']}–{r['last']} by up to {r['widths']} marker widths")


def check(body, movie: Path, sheet: Path, folder: Path, track: dict, proof: str, log=print) -> dict:
    from . import plates

    with np.load(folder/"observations.npz", allow_pickle=False) as observed:
        code = str(observed["source"])
        if (code != multiview.BAND_VERSION + ":" + digest(movie)
                or len(track["index"]) != observed["marks"].shape[1]
                or not np.isclose(float(track["fps"]), float(observed["fps"]))):
            raise ValueError("Camera measurements belong to another film or frame rate")
        report = compare(body, plates.first(sheet), observed, track)
    report.update(source=str(track["source"]), track=proof, observations=code)
    with writing(folder/"projection.json") as f:
        f.write((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    log(f"[projection] {movie.stem}: {report['observed']} exposures, "
        f"{len(report['misses'])} missed segments, {len(report['conflicts'])} conflicting views")
    require(report)
    return report
