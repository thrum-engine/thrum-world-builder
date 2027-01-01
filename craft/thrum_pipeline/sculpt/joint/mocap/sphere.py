"""A marked sphere at rest on the ground, lifted in a single multiview film.

Learn the marker colour and projected size from the dressed calibration pose.
Measure arcs separately, including partial outlines behind fingers. Only
simultaneous observations with parallax can locate the object in space.
"""
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from . import paired, plates
from .multiview import triangulate


def calibration(meta):
    prop = meta.get("prop")
    if not isinstance(prop, dict) or prop.get("shape") != "sphere":
        raise ValueError("A marked sphere needs its starting position and radius")
    start = np.asarray(prop.get("position"), float)
    radius = float(prop.get("radius", 0.))
    if (start.shape != (3,) or not np.isfinite(start).all() or not np.isfinite(radius)
            or radius <= 0 or abs(start[1] - radius) > .1 * radius):
        raise ValueError("The opening sphere must rest on the floor")
    return start, radius


def paint(view, panel, start, radius):
    uv = view.project(start)
    size = radius * view.focal / ((view.eye - start) @ view.world[:, 2])
    if not (size >= 6 and np.isfinite(uv).all() and (uv >= size).all()
            and (uv + size <= view.size).all()):
        raise ValueError("The entire starting ball must be visible and large enough to track")
    y, x = np.ogrid[:panel.shape[0], :panel.shape[1]]
    centre = (x + .5 - uv[0])**2 + (y + .5 - uv[1])**2 < (.36 * size)**2
    bgr = np.median(panel[centre], axis=0).round().astype(np.uint8)
    hue, sat, val = cv2.cvtColor(bgr[None, None], cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    if sat < 96 or val < 64:
        raise ValueError("Use a distinctly coloured ball against the floor and wardrobe")
    return hue, sat, val, size, bgr


def coloured(frame, sample):
    hue, sat, val, size, _ = sample
    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    dh = abs(h.astype(np.int16) - hue)
    return ((np.minimum(dh, 180-dh) < 12) & (s > sat * .48) & (v > val * .24)).astype(np.uint8)


def outline(frame, sample, mask=None):
    from .ball import arc_fit
    size = sample[3]
    if mask is None:
        mask = coloured(frame, sample)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    best = None
    for ring in contours:
        area = cv2.contourArea(ring)
        if not .14 < area / (np.pi * size**2) < 1.65:
            continue
        (x, y), r = cv2.minEnclosingCircle(ring)
        if not .5 < r / size < 1.35:
            continue
        found = arc_fit(ring[:, 0].astype(float) + .5, np.array([x+.5, y+.5, size]))
        if found is None:
            continue
        circle, support = found
        if support > .25 and (best is None or support > best[-1]):
            best = np.r_[circle, support]
    return np.full(4, np.nan) if best is None else best


def read(path, views, start, radius, covered=None):
    cap = cv2.VideoCapture(str(path))
    try:
        observed = []
        w, h = views[0].size
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if (h, w * len(views)) != frame.shape[:2]:
                raise ValueError("Ball and motion cameras differ")
            panels = np.split(frame, len(views), axis=1)
            if not observed:
                samples = [paint(v, p, start, radius) for v, p in zip(views, panels)]
                if covered is not None:
                    # Use an inset disc to ignore the moving, antialiased edge.
                    y, x = np.ogrid[:h, :w]
                    discs = []
                    for v, m in zip(views, samples):
                        u = v.project(start)
                        discs.append(np.nonzero((x+.5-u[0])**2 + (y+.5-u[1])**2 < (.9*m[3])**2))
            masks = [coloured(p, m) for p, m in zip(panels, samples)]
            if covered is not None:
                covered.append([1. - a[d].mean() for a, d in zip(masks, discs)])
            observed.append([outline(p, m, a) for p, m, a in zip(panels, samples, masks)])
    finally:
        cap.release()
    if not observed:
        raise ValueError("No frames in the sphere film")
    b, g, r = np.rint(np.median([s[-1] for s in samples], axis=0)).astype(int)
    return np.stack(observed), int(r * 65536 + g * 256 + b)


def locate(views, obs, radius):
    """Choose consistent pairs, then intersect all corroborating rays."""
    result = np.full((len(obs), 3), np.nan)
    residual = np.full(obs.shape[:2], np.nan)
    for t, frame in enumerate(obs):
        idx = np.flatnonzero(np.isfinite(frame).all(axis=1))
        if len(idx) < 2:
            continue
        scores = []
        for i, j in combinations(idx, 2):
            xyz, error = triangulate(views[i], frame[i, :2], views[j], frame[j, :2])
            if not abs(error) < .6 * radius:
                continue
            proj = np.stack([views[k].project(xyz) for k in idx])
            gap = np.linalg.norm(proj - frame[idx, :2], axis=-1) / frame[idx, 2]
            good = idx[gap < .32]
            if len(good) < 2:
                continue
            score = np.sum(frame[good, 3] * (1-(gap[gap < .32]/.32)**2))
            scores.append((score, good))
        if not scores:
            continue
        good = max(scores, key=lambda a: a[0])[1]
        rays = np.array([views[k].rays(frame[k, :2]) for k in good])
        eyes = np.array([views[k].eye for k in good])
        planes = (np.eye(3) - rays[:, :, None] * rays[:, None, :]) * frame[good, 3, None, None]**2
        if np.linalg.cond(planes.sum(0)) > 100:
            continue
        p = np.linalg.solve(planes.sum(0), np.einsum("ijk,ik->j", planes, eyes))
        projected = np.stack([views[k].project(p) for k in good])
        sizes = np.array([views[k].focal * radius / ((views[k].eye - p) @ views[k].world[:, 2]) for k in good])
        if not np.all(abs(sizes - frame[good, 2]) < .25 * sizes):
            continue
        result[t] = p
        residual[t, good] = np.linalg.norm(projected - frame[good, :2], axis=1)
    return result, residual


def measure_grasp(path, meta, marks, keep, ticks, fps):
    """Use only the original views and their measured cuff locations."""
    from . import grip

    views = paired.cameras(meta)
    start, radius = calibration(meta)
    covered = []
    observed, _ = read(path, views, start, radius, covered)
    selected = [views[k] for k in keep]
    q, _ = locate(selected, observed[:, keep], radius)
    if len(q) != len(ticks) or marks.shape != (len(views), len(q), 2, 2):
        raise ValueError("Body and ball observations have different clocks or cameras")
    _, one = np.unique(ticks, return_index=True)
    lifted = one[q[one, 1] > 1.25 * radius]
    if not len(lifted):
        raise ValueError("No visible sphere lift")
    i = int(lifted[0])
    q[:i] = start
    distances = grip.wrist_distances(selected, marks[keep], q, radius)
    return grip.events(np.asarray(covered)[:, keep], distances, grip.reach_lengths(meta),
                       radius, ticks, i, fps)


def source_clock(info, ticks, n, fps):
    """Where every body sample falls on the source clock, including a final hold."""
    if "clock" in info:
        samples = np.asarray(info["clock"], float)
        if samples.ndim != 1 or len(samples) == 0 or len(samples) > n or not np.isfinite(samples).all() or np.any(np.diff(samples) < 0):
            raise ValueError("Invalid body clock")
        samples = np.pad(samples, (0, n-len(samples)), mode="edge")
    else:
        count = round(ticks[-1] * fps / (info["fps"] * info["rate"])) + 1
        if n < count:
            raise ValueError("Body ends before the sphere")
        samples = np.pad(np.linspace(0, ticks[-1], count), (0, n-count), mode="edge")
    return samples


def trajectory(q, start, radius, info, n, fps):
    """Resample the same exposures as the body, including a final hold."""
    ticks = np.asarray(info["ticks"], int)
    if (ticks.shape != (len(q),) or len(ticks) < 6 or ticks[0] != 0 or ticks[-1] != len(q)-1
            or not np.isin(np.diff(ticks), [0, 1, 2]).all()):
        raise ValueError("Invalid shared sphere clock")
    time, one = np.unique(ticks, return_index=True)
    visible = np.isfinite(q[one]).all(axis=-1)
    time, p = time[visible], q[one[visible]]
    if (len(time) < .85 * len(ticks) or time[0] != 0 or time[-1] != ticks[-1]
            or np.diff(time).max() > max(2, info["fps"] * .15)):
        raise ValueError("Too many missing two-view sphere measurements")
    if np.max(np.linalg.norm(p[:3]-start, axis=1)) > .3 * radius:
        raise ValueError("Sphere does not match the initial camera calibration")
    lift = np.flatnonzero(p[:, 1] > 1.25 * radius)
    if not len(lift) or lift[0] < 3 or p[-1, 1] < 2 * radius:
        raise ValueError("A pick-up requires an initial rest and a visible lift")
    i = lift[0]
    if np.max(np.linalg.norm(p[:i] - start, axis=1)) > .5 * radius:
        raise ValueError("Sphere moved before the lift")
    rest = i
    if "grasp" in info:
        from . import grip
        intervals = np.asarray(info["grasp"])
        use = grip.check(intervals, ticks)
        # 1.25 radii confirms a lift. The hand can already have rolled
        # the ball and started raising it over the previous exposures.
        rest = int(np.searchsorted(time, intervals[use, 0].min()))
        if rest >= i:
            raise ValueError("The sphere lifts before the hand arrives")
    p[:rest] = start
    p[:rest, 1] = radius
    p[rest:i, 1] = p[rest:i, 1].clip(radius)
    samples = source_clock(info, ticks, n, fps)
    path = PchipInterpolator(time, p)(samples.clip(0, time[-1]))
    path[:, 1] = path[:, 1].clip(radius)
    scale = float(info["scale"])
    a, b = info["origin"]
    x, z = info["mid"]
    turn = Rotation.from_euler("y", -info["head"])
    centres = turn.apply(scale*path - [a, 0, b]) - [x, 0, z]
    return radius * scale, centres, int(np.searchsorted(samples, time[i]))


def carrying(hands, radius, centres, first, fps):
    """Infer which hand travels with the sphere. Never assume a dominant hand."""
    from .ball import ease
    if first < 1 or first >= len(centres):
        raise ValueError("Missing pickup time")
    # Require proximity through the lift, not a single crossing at the floor.
    distances = np.linalg.norm(hands - centres[:, None, None], axis=-1)
    near = np.partition(distances, 3, axis=-1)[:, :, 3]
    hold = near[first:]
    if len(hold) < 3:
        raise ValueError("The clip ends during the lift")
    grip = np.zeros_like(near)
    for i, trace in enumerate(near.T):
        if np.percentile(hold[:, i], 85) > 3 * radius:
            continue
        if np.median(trace[max(0, first - round(.12 * fps)):first+1]) > 3 * radius:
            continue
        # The hand can settle around the object before it moves.
        distant = np.flatnonzero(trace[:first] > 2 * radius)
        touch = int(distant[-1]) + 1 if len(distant) else 0
        grip[:, i] = ease(max(0, touch - .2 * fps), min(first, touch + .12 * fps), np.arange(len(centres)))
    if not grip[first].any():
        raise ValueError("Neither hand follows the measured ball through the lift")
    return grip


def pick_up(m, take, info, path: Path, log=print):
    """Fit fingers to the calibrated ball in the receiving character's coordinates."""
    import torch
    from . import ball
    if not info.get("paired") or take.loop:
        raise ValueError("A marked sphere requires a complete multiview action")
    meta = plates.first(path.with_suffix(".json"))
    views = paired.cameras(meta)
    start, radius = calibration(meta)
    obs, colour = read(path, views, start, radius)
    keep = info["retained"]
    q, errors = locate([views[k] for k in keep], obs[:, keep], radius)
    radius, centres, first = trajectory(q, start, radius, info, len(take.th), take.fps)
    hand = ball.hand_indices(m.body)
    if "grasp" in info:
        from . import grip
        ticks = np.asarray(info["ticks"], int)
        clock = source_clock(info, ticks, len(take.th), take.fps)
        contact = grip.sample(np.asarray(info["grasp"]), ticks, clock, first)
    else:
        # Legacy films carry no source wrist measurements.
        pose = m.pose(ball.T(take.th), torch.zeros(len(ball.GROW), dtype=ball.D))
        contact = carrying(pose["P"][:, hand].numpy(), radius, centres, first, take.fps)
    log("[sphere] measured", int(np.isfinite(q[:, 0]).sum()), "of", len(q),
        "median error", round(float(np.nanmedian(errors)), 2), "px",
        "lift", round(first / take.fps, 3), "s", "grip", contact[first].tolist())
    return ball.fit_pickup(m, take, (radius, centres, contact, hand), colour, log)

