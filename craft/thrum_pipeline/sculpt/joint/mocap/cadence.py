"""Ankle lift timing from marked gait films. Measure each camera independently.

The largest vertical displacement of an ankle precedes footfall. A peak here is
only the instant of highest visible lift. It must not be used as first contact.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment


def lifts(mark_y: np.ndarray, fps: float, height: int) -> list[int]:
    """Frames of distinct lifts. Preserve absences and reject isolated tips."""
    y = np.asarray(mark_y, dtype=float)
    if y.ndim != 1 or fps <= 0 or height <= 0 or not np.isfinite(fps):
        raise ValueError("Expected one track and the positive camera dimensions")
    valid = np.flatnonzero(np.isfinite(y))
    if len(valid) < 3:
        return []
    # Connect a one-frame detector gap for peak finding only. A long occlusion
    # cannot constitute evidence for either side of a peak.
    groups = np.split(valid, np.flatnonzero(np.diff(valid) > 2) + 1)
    events = []
    for group in groups:
        if len(group) < 3:
            continue
        i = np.arange(group[0], group[-1]+1)
        z = -np.interp(i, group, y[group]) / height
        # A marker that vanishes for a few frames can be detected on clothing.
        # Require a full excursion and temporal support on both sides.
        peaks, _ = find_peaks(z, prominence=.022, distance=max(1., .30*fps), width=max(1.25, .055*fps))
        events += i[peaks].tolist()
    return events


def match_events(a: list[int], b: list[int], fps: float) -> dict:
    """One-to-one matches. Keep rejected observations and the signed offset."""
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("Expected one positive frame rate")
    dt = np.subtract.outer(b, a)
    # First maximize the count of plausible pairs, then minimize disagreement.
    # An ankle cannot swing twice in the matching interval in ordinary walking.
    allowed = np.abs(dt) <= .25*fps
    cost = np.where(allowed, np.abs(dt), (max(len(a),len(b))+1)*fps)
    ib, ia = linear_sum_assignment(cost)
    use = allowed[ib, ia]
    ia, ib = ia[use], ib[use]
    return dict(front=a, side=b, offsets=dt[ib,ia].astype(int).tolist(),
                unpaired_front=np.delete(a,ia).astype(int).tolist(),
                unpaired_side=np.delete(b,ib).astype(int).tolist())


def compare_lifts(cuffs: np.ndarray, fps: float, height: int) -> dict:
    """Compare same-side and opposite-side ankle lift clocks on the raw panels."""
    if cuffs.ndim != 4 or cuffs.shape[0] != 2 or cuffs.shape[2] != 4 or cuffs.shape[3] < 2:
        raise ValueError("Expected two camera sequences of four marked limbs")
    events = [[lifts(camera[:, j, 1], fps, height) for j in (2,3)] for camera in cuffs]
    out = {}
    for swap, name in enumerate(("same", "opposite")):
        out[name] = {side: match_events(events[0][j], events[1][j ^ swap], fps)
                     for j, side in enumerate(("left", "right"))}
    return out
