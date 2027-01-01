"""Identify the grasp once on the source movie.

An approaching hand hides part of the coloured disc before it moves. Require
this in two retained views and triangulate the observed wrist cuffs to tell
which hand stays with the ball. Store only two exposure times per hand.
"""
from itertools import combinations

import numpy as np
from scipy.ndimage import median_filter

from .multiview import BANDS, triangulate


def check(a, ticks):
    """The two times are ticks on the camera clock. -1 on both means unused."""
    a = np.asarray(a)
    if a.shape != (2, 2) or a.dtype.kind not in "iu":
        raise ValueError("Invalid source grip times")
    use = (a != -1).any(axis=1)
    if not (use.any() and np.isin(a[use], ticks).all() and (a[use, 0] < a[use, 1]).all()):
        raise ValueError("Invalid source grip interval")
    return use


def sample(a, ticks, clock, lift):
    from .ball import ease

    active = check(a, ticks)
    if not 0 < lift < len(clock):
        raise ValueError("Missing lift on the body clock")
    out = np.zeros((len(clock), 2))
    for k in np.flatnonzero(active):
        begin, end = a[k]
        if end > clock[lift]:
            raise ValueError("Recorded contact starts after the lift")
        out[:, k] = ease(begin, end, clock)
    return out


def events(covered, distance, reach, radius, ticks, first, fps):
    """The final sustained covering of the grounded disc, before lift.

    'first' is the index of the first lifted *source exposure*. 'covered'
    is loss of marker area inside its original rim, in each retained view.
    """
    if first < 4 or first > len(ticks) - 3 or covered.shape[0] != len(ticks):
        raise ValueError("Incomplete sphere pickup")
    # Keep one sample per actual exposure. A duplicated panel cannot confirm
    # a contact and a missing exposure cannot be chosen as an event.
    time, one = np.unique(ticks, return_index=True)
    split = int(np.searchsorted(time, ticks[first]))
    if split < 4 or len(time) - split < 3:
        raise ValueError("Incomplete sphere pickup clock")
    width = max(2, round(.15 * fps))
    steady = slice(max(0, split - width), split)
    cover = median_filter(covered[one[:split]], size=(3, 1), mode="nearest")
    # The disc is eroded before use. Measure lost area relative to both
    # opening and held silhouettes, allowing for colour quantization noise.
    base = np.median(cover[:3], axis=0)
    loss = np.maximum(cover - base, 0)
    plateau = np.median(loss[steady], axis=0)
    reliable = plateau > np.maximum(.025, 3 * loss[:3].max(axis=0))
    if reliable.sum() < 2:
        raise ValueError("Grasp obscuration needs two retained cameras")
    fraction = loss[:, reliable].sum(axis=1) / plateau[reliable].sum()
    last_clear = np.flatnonzero(fraction < .1)
    if not len(last_clear):
        raise ValueError("No unobscured lead-in to grasp")
    start = int(last_clear[-1]) + 1
    settled = np.flatnonzero((fraction >= .9) & (np.sum(loss[:, reliable] >= .5 * plateau[reliable], axis=1) >= 2))
    settled = settled[settled >= start]
    if not len(settled):
        raise ValueError("No confirmed grip before lift")
    finish = int(settled[0])
    result = np.full((2, 2), -1, dtype=int)
    near = distance[one] <= reach[None, :] + radius
    for side, trace in enumerate(near.T):
        if trace[split:].mean() < .6 or not trace[steady].any():
            continue
        # A second hand can arrive later. Do not bend it onto the ball
        # until its measured band is within the source hand's reach.
        arrival = np.flatnonzero(trace[start:split])
        if not len(arrival):
            continue
        begin = start + int(arrival[0])
        result[side] = time[[begin, max(finish, begin + 1)]]
    if (result < 0).all():
        raise ValueError("No measured hand stays with the sphere")
    check(result, ticks)
    return result


def wrist_distances(views, bands, centres, radius):
    """Use the best intersecting cuff rays on every exposure and side."""
    shape = len(centres), 2
    distance = np.full(shape, np.nan)
    quality = np.zeros(shape)
    for i, j in combinations(range(len(views)), 2):
        a, b = views[i], views[j]
        u, v = bands[i], bands[j]
        x, miss = triangulate(a, u, b, v)
        baseline = np.linalg.norm(np.cross(a.rays(u), b.rays(v)), axis=-1)
        score = baseline / (1 + (miss / radius)**2)
        use = (np.abs(miss) < radius) & (score > quality)
        quality[use] = score[use]
        distance[use] = np.linalg.norm(x - centres[:, None], axis=-1)[use]
    return distance


def recorded(movie, meta, folder, data):
    """Use the verified measurements of the original performer, once."""
    from . import paired, sphere
    from .recording import digest

    if "grasp" in data:
        check(data["grasp"], data["ticks"])
        return data["grasp"]
    path = folder / "observations.npz"
    if not path.is_file():
        raise ValueError(f"{movie.name}: fit the wrist markers before archiving the pickup")
    with np.load(path, allow_pickle=False) as captures:
        if (str(captures["source"]) != paired.BAND_VERSION + ":" + digest(movie)
                or not np.array_equal(captures["size"], meta["size"])
                or float(captures["fps"]) != float(data["fps"])):
            raise ValueError("Grasp observations do not match the calibrated film")
        marks = captures["marks"][:, :, :2, :2]
    selected = np.asarray(data.get("retained", np.arange(len(meta["cameras"]))))
    return sphere.measure_grasp(movie, meta, marks, selected, data["ticks"], float(data["fps"]))


def reach_lengths(meta):
    lengths = []
    pose = meta["pose"]
    for name in BANDS[:2]:
        wrist = np.array(pose[name])
        fingertips = [p for k, p in pose.items() if k.startswith(name) and k.endswith("4")]
        if not fingertips or name not in meta.get("bands3d", {}):
            raise ValueError("Missing calibrated wrist or finger lengths")
        span = np.max(np.linalg.norm(fingertips - wrist, axis=-1))
        lengths.append(span + np.linalg.norm(wrist - meta["bands3d"][name]))
    return np.array(lengths)

