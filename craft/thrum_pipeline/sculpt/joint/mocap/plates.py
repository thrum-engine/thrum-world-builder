"""Observations for a marked double view of one movement.

The left and right panels show front and side views, respectively. Their
cameras have a common ground plane. The plate is made in the viewer on an
achromatic backdrop with chromatic clothing and four colour cuffs. A take
may miss exposures. Keep one clock and never fill gaps with synthetic points.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import exposures, multiview, paired
from .recording import writing, current, digest


def first(path: Path) -> dict:
    """The control movie supplies ground truth separately, after the solve."""
    info = json.loads(path.read_text())
    if isinstance(info, list):
        if not info:
            raise ValueError("Missing starting pose")
        info = info[0]
    if not isinstance(info, dict) or not info.get("wear") or not info.get("model"):
        raise ValueError("Expected the dressed starting pose and calibrated camera pair")
    cameras = paired.cameras(info)
    for name in multiview.BANDS:
        if np.shape(info.get("pose", {}).get(name)) != (3,) or not np.isfinite(info["pose"][name]).all():
            raise ValueError(f"Missing starting position for {name}")
    for meta, camera in zip(info["cameras"], cameras):
        names = ("LeftForeArm", "RightForeArm", "LeftLeg", "RightLeg")
        for name in names:
            if np.shape(meta.get("joints", {}).get(name)) != (2,) or not np.isfinite(meta["joints"][name]).all():
                raise ValueError(f"Missing starting projection for {name}")
        # A stale image, changed crop or a mirrored camera must not silently
        # put the marker on another limb. Allow a pixel for JSON rounding.
        for name in multiview.BANDS:
            if name in meta["joints"]:
                uv = camera.project(np.asarray(info["pose"][name]))
                if not np.isfinite(uv).all() or np.linalg.norm(uv - meta["joints"][name]) > 1:
                    raise ValueError(f"Starting projection disagrees with {name}")
    return info


def check(report: dict) -> None:
    """Require direct evidence for both sides on a gait plate."""
    for name in ("LeftFoot", "RightFoot"):
        if report[name]["valid"] < 3:
            raise ValueError(f"Too few visible {name} markers in both views")
    same, opposite = report["ankles"], report["opposite_ankles"]
    if "median_mm" not in opposite or same["median_mm"] >= opposite["median_mm"]:
        raise ValueError("Cannot verify left and right from the ankle bands")
    if "best" not in same or same["best"]["lag"] != 0:
        raise ValueError("The two panels disagree on time. Inspect timing.json before using this take.")


@dataclass
class Clock:
    ticks: np.ndarray
    index: np.ndarray
    seen: np.ndarray

    @classmethod
    def from_marks(cls, marks, change):
        n = len(change)+1
        xy = marks[..., :2].transpose(1, 0, 2, 3).reshape(n, -1, 2)
        ticks = exposures.exposures(xy, change)
        if ticks[0] != 0 or ticks[-1] != n-1 or not np.isin(np.diff(ticks), [0, 1, 2]).all():
            raise ValueError("Invalid shared exposure clock")
        times, original = np.unique(ticks, return_index=True)
        index = np.arange(n)
        seen = np.zeros(n, bool)
        index[times] = original
        seen[times] = True
        return cls(ticks, index, seen)

    def edges(self, edge):
        raw = edge[:, 0].astype(int)
        keep = self.index[self.ticks[raw]] == raw
        out = edge[keep].copy()
        out[:, 0] = self.ticks[raw[keep]]
        return out

    def track(self, values):
        out = values[self.index].copy()
        out[~self.seen] = np.nan
        return out


def edges(rgb, pose):
    """Edges of coloured clothing and skin below the shoulders.

    The hair has its own dynamics. A moving lock of hair cannot tell us
    where the upper skull is.
    """
    import cv2
    from . import look

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rows = []
    for frame, (image, body) in enumerate(zip(rgb, pose)):
        shoulders = body[11:13, 1]
        if not np.isfinite(shoulders).any():
            continue
        # A dark mat can be almost neutral and still have high HSV saturation.
        # Exclude the *actual* chromatic range of the backdrop and mat, using
        # the two clear margins and the strip of floor beyond the performer.
        colour = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (0, 28, 30), (179, 255, 255))
        ab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 1:]
        margin = max(3, image.shape[1] // 16)
        strip = max(2, image.shape[0] // 80)
        border = np.vstack([band.reshape(-1, 2) for band in
                            (ab[:, :margin], ab[:, -margin:], ab[-strip:])])
        lo, hi = np.percentile(border, [.25, 99.75], axis=0)
        background = cv2.inRange(ab, tuple(lo-1), tuple(hi+1))
        colour[background != 0] = 0
        closed = cv2.morphologyEx(colour, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)
        line = look.edges((mask > 0).astype(np.uint8) * look.SKIN)
        if not len(line):
            continue
        line[:, :2] += .5
        use = (line[:, 0] > 3) & (line[:, 0] < image.shape[1]-3) & (line[:, 1] > np.nanmin(shoulders))
        if use.any():
            rows.append(np.column_stack([np.full(use.sum(), frame), line[use]]))
    if not rows:
        raise ValueError("No body outline found against the studio backdrop")
    return np.concatenate(rows)


def check_motion(views, data, kind: str) -> dict:
    """Compare moving markers in the two cameras on the same exposure clock.

    A planted ankle has no timing signal in a wave. At each visible wrist
    and ankle, the component perpendicular to both viewing rays should agree.
    Prefer the features that actually moved during this performance.
    """
    a, b = views
    fps = float(data["fps"])
    marks = data["marks"]
    # A cuff can be fully visible with the elbow behind the torso. Timing
    # measures the coloured bands themselves. Keep their uncorrected centres
    # here. The position solve still needs the neighbouring joint to recover
    # the material centre of a cylindrical band.
    u, v = marks[0, ..., :2], marks[1, ..., :2]
    xyz, _ = multiview.triangulate(a, u, b, v)
    enough = np.isfinite(xyz).all(-1).sum(0) >= max(4, round(.2 * len(xyz)))
    if not enough.any():
        return {"ok": False, "reason": "No shared markers visible for long enough"}
    axis = np.cross(a.rays(u), b.rays(v))
    axis /= np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1.e-9)
    q = np.nanmedian(axis[:, enough], axis=0)
    signal = np.sum(xyz[:, enough] * q, axis=-1)
    span = np.diff(np.nanpercentile(signal, [5, 95], axis=0), axis=0)[0]
    useful = np.flatnonzero(enough)[span > .05]
    if not len(useful):
        # Even two flawless pictures of a stationary subject cannot tell
        # us their time offset. Never label this as a synchronized gesture.
        return {"ok": kind == "still", "reason": "No changing shared marker with 5 cm of projected travel"}
    elapsed = paired.timing(a,u[:,useful],b,v[:,useful],fps)
    result = dict(elapsed, measurement="visible bands", markers=[multiview.BANDS[i] for i in useful])
    zero, best = elapsed.get("zero"), elapsed.get("best")
    if not zero or not best:
        return dict(result, ok=False, reason="Insufficient visible overlap")
    # Reject a better-supported different instant. For a weak depth baseline
    # a one-pixel difference in median miss cannot distinguish adjacent ticks.
    resolution = float(np.nanmedian(np.linalg.norm(xyz[:, useful]-a.eye,axis=-1))/a.focal)*1000
    ok = (abs(best["lag"]) <= 1 and zero["median"] - best["median"] <= resolution
          and zero["median"] <= 12 * resolution)
    return dict(result, ok=bool(ok), resolution_mm=resolution)


def cycle_panels(pairs):
    """Retain a complete trio or one independently corroborated pair.

    Selecting a winning lag after averaging panels can silently retime a
    limb. A split vote between two pairs cannot identify the bad panel.
    A unique surviving pair needs independent support from arms and body.
    """
    sound = []
    for ids, report in pairs.items():
        try:
            check(report)
        except ValueError:
            continue
        sound.append(ids)
    if len(sound) == len(pairs) == 3:
        return [0, 1, 2]
    if len(sound) == 1:
        row = pairs[sound[0]]
        if all(row.get(k, {}).get("best", {}).get("lag") == 0 for k in ("joints", "wrists")):
            return list(sound[0])
    raise ValueError("No unambiguous simultaneous camera group. Inspect timing.json")


def restrict(meta, data, frames, selected):
    """Carry the selected calibration, image sequence and observations together."""
    cameras = meta["cameras"]
    panels = np.split(frames, len(cameras), axis=2)
    if len(set(selected)) != len(selected) or len(selected) < 2 or not all(0 <= i < len(cameras) for i in selected):
        raise ValueError("Expected distinct calibrated panels")
    size = [panels[0].shape[2]*len(selected), panels[0].shape[1]]
    sheet = dict(meta, cameras=[cameras[i] for i in selected], size=size)
    record = dict(data, size=np.asarray(size))
    for k in ("marks", "pose", "deep"):
        record[k] = data[k][selected]
    return sheet, record, np.concatenate([panels[i] for i in selected], axis=2)


def read(movie: Path, sheet: Path, folder: Path, log=print, *, kind="cycle"):
    """Cache only image observations here. A new skeleton can reuse them."""
    from . import look

    meta = first(sheet)
    data = paired.observations(movie, folder, meta)
    report = paired.compare(meta, data)
    report.update(source=str(data["source"]), calibration=digest(sheet))
    frames, fps = look.film(movie)
    if fps != float(data["fps"]) or len(frames) != data["pose"].shape[1]:
        raise ValueError("Recording changed while it was measured")
    if len(frames) < 16:
        raise ValueError("Too few frames to estimate the shared motion")
    # Evaluate all three pairs before allowing any one panel to influence
    # the exposure clock, contours, or even the pelvis initialization.
    selected = list(range(len(meta["cameras"])))
    if kind == "cycle" and len(selected) == 3:
        views = paired.cameras(meta)
        extra = {k: data[k][[1,2]] for k in ("marks", "pose")}
        last = paired.compare_views(views[1], views[2], dict(extra, fps=fps), 1)
        pairs = {(0,1): {k: v for k,v in report.items() if k != "additional"},
                 (0,2): report["additional"][0], (1,2): last}
        audit = [dict(panels=list(ij), **r) for ij,r in pairs.items()]
        try:
            selected = cycle_panels(pairs)
        except ValueError:
            with writing(folder / "timing.json") as f:
                f.write((json.dumps(dict(report, pairs=audit, retained=[]), indent=2, allow_nan=False)+"\n").encode())
            raise
        if len(selected) != 3:
            meta, data, frames = restrict(meta, data, frames, selected)
            report = dict(pairs[tuple(selected)], source=report["source"], calibration=report["calibration"])
            log(f"[plates] Synchronous cameras {selected}, retaining all original views for review")
        report.update(pairs=audit, retained=selected)
    clock = Clock.from_marks(data["marks"], exposures.differences(frames))
    report["ticks"] = clock.ticks.tolist()
    report["unique"] = int(clock.seen.sum())
    cameras = paired.cameras(meta)
    if kind != "cycle":
        for i, r in enumerate([report, *report.get("additional", [])], 1):
            subset = {k: data[k][[0, i]] for k in ("marks", "pose")}
            r["motion"] = check_motion((cameras[0], cameras[i]), dict(subset, fps=fps), kind)
    with writing(folder / "timing.json") as f:
        f.write((json.dumps(report, indent=2, allow_nan=False)+"\n").encode())
    for r in [report, *report.get("additional", [])]:
        if kind == "cycle":
            check(r)
        elif not r["motion"]["ok"]:
            raise ValueError(f"Unverified multi-view motion, inspect {folder / 'timing.json'}")
    log(f"[plates] {report['unique']} distinct exposures in {len(frames)} frames at {fps:g} fps")
    scans = []
    for i, panel in enumerate(np.split(frames, len(cameras), axis=2)):
        panel_id = selected[i]
        name = ("front", "side")[panel_id] if panel_id < 2 else f"camera{panel_id+1}"
        pose = data["pose"][i]
        out = folder / (name + "_fine.npz")
        key = "fine-1:" + report["source"].split(":", 1)[1]
        if not current(out, "source", key):
            detail = look.face(panel, pose, log) | look.hands(panel, pose, log)
            with writing(out) as f:
                np.savez(f, source=key, **detail)
        with np.load(out) as f:
            seen = {k: clock.track(f[k]) for k in ("face", "hand", "hand_deep")}
        seen["edge"] = clock.edges(edges(panel, pose))
        scans.append(seen)
    return meta, data, frames, clock, scans, report


def limbs(pose, marks, views):
    """Resolve opposing limb labels with *both* visible bands. Never flip a hidden limb."""
    pose = pose.copy()
    for i, parts in enumerate(((15, 16), (27, 28))):
        for panel, view in enumerate(views):
            band = marks[panel, :, 2*i:2*i+2, :2]
            end = pose[panel][:, parts, :2]
            normal = np.linalg.norm(end-band, axis=-1).sum(axis=1)
            swapped = np.linalg.norm(end-band[:, ::-1], axis=-1).sum(axis=1)
            wrong = swapped + .10*view.size[1] < normal
            for j in ((13,15,17,19,21), (25,27,29,31))[i]:
                pose[panel, wrong, j:j+2] = pose[panel, wrong, j:j+2][:, ::-1]
    return pose

