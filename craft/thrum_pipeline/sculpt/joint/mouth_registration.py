"""Visible lip contact in the registered front and profile cameras.

Coordinates are millimetres on the actual exported body. The wet seam
between the lips and its projected silhouette are different curves. Fit
the visible contact, preserve the two surfaces and bind the result to body
vertices. A changed set of teeth can change the lining vertex table.

The front camera determines width and height. The profile constrains depth
relative to the meeting point. Two independent portraits can disagree on
the nose-to-mouth distance, so fit the profiles in contact coordinates and
retain that offset in the diagnostic report.
"""

from __future__ import annotations

import base64

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks


def arc(d, p):
    t = d["share"]
    return (1 - t) * p[d["edge"][:, :, 0]] + t * p[d["edge"][:, :, 1]]


def project(m, a):
    h = a @ m[:, :3].T + m[:, 3]
    return h[..., :2] / h[..., 2:]


def silhouette(d, p, m, levels, limit=None):
    """First visible surface along each row, and the vertices that span it."""
    f = d["faces"]
    e = f[~d["inside"][f].any(1)]
    if limit is not None:
        e = e[limit[e].any(1)]
    s = e.reshape(-1)
    t = np.roll(e, 1, axis=1).reshape(-1)
    xy = project(m, p)
    low = np.minimum(xy[s, 1], xy[t, 1])
    high = np.maximum(xy[s, 1], xy[t, 1])
    use = (low <= levels.max()) & (high >= levels.min()) & (high - low > 1.0e-6)
    i, j = np.where((low[None, use] <= levels[:, None]) & (levels[:, None] < high[None, use]))
    a, b = s[use][j], t[use][j]
    q = (levels[i] - xy[a, 1]) / (xy[b, 1] - xy[a, 1])
    u = xy[a, 0] + q * (xy[b, 0] - xy[a, 0])
    order = np.lexsort((u if d["left"] else -u, i))
    rows, idx = np.unique(i[order], return_index=True)
    best = order[idx]
    return rows, u[best], a[best], b[best], q[best]


def outline(d, im=None):
    """Subpixel point of transition between skin and even background at each profile row."""
    view = d["side"] if im is None else im
    if not d["left"]:
        view = view[:, ::-1]
    # Local background. Distances include saturation so a pale, brightly lit lip is retained.
    x = np.arange(view.shape[1])
    s = max(round(0.009 * len(x)), 1)
    ref = np.median(view[:, :s], axis=1)
    y = np.linalg.norm(view.astype(np.float32) - ref[:, None], axis=-1)
    y = uniform_filter1d(y, max(1, s // 4), axis=1, mode="nearest")
    sure = y > np.maximum(16.0, 6.0 * np.percentile(y[:, :s], 90, axis=1))[:, None]
    index = np.argmax(sure, axis=1)
    rg = np.arange(-max(s // 2, 2), max(s // 2, 3))
    q = np.clip(index[:, None] + rg, 0, len(x) - 1)
    z = np.take_along_axis(y, q, axis=1)
    edge = 0.5 * (np.median(z[:, :2], axis=1) + np.median(z[:, -2:], axis=1))
    rising = (z[:, :-1] <= edge[:, None]) & (z[:, 1:] > edge[:, None])
    v = np.argmax(rising, axis=1)
    a = np.arange(len(y))
    u = q[a, v] + (edge - z[a, v]) / np.maximum(z[a, v + 1] - z[a, v], 0.1)
    good = (index > 0) & rising.any(axis=1) & (edge > 9.0) & (index < len(x) - 1)
    u[~good] = np.nan
    if not d["left"]:
        u = len(x) - 1 - u
    r = d["profileScale"] if im is None else np.ones(2)
    return (np.arange(len(u)) + 0.5) * r[1] - 0.5, (u + 0.5) * r[0] - 0.5


def front(d, p, m, x):
    """Frontmost point along the visible contact between lips at each x."""
    f = d["faces"]
    follow = d["follow"]
    e = f[(~d["inside"][f].any(1)) & ((follow[:, 1] + follow[:, 2])[f].min(1) > 0.38)]
    up = (follow[e, 1] - follow[e, 2]).mean(axis=1) > 0
    pair = arc(d, p).mean(0)
    near = project(m, pair)
    y = np.arange(np.min(near[:, 1]) - 10.0, np.max(near[:, 1]) + 10.0, 0.125)
    q = p @ m[:, :3].T + m[:, 3]
    pt = q[:, :2] / q[:, 2:]
    surface = []
    for keep in (up, ~up):
        tri = e[keep]
        corners = pt[tri]
        hi, lo = corners.max(axis=1), corners.min(axis=1)
        v, j = np.where(
            (x[:, None] >= lo[None, :, 0])
            & (x[:, None] <= hi[None, :, 0])
            & (hi[None, :, 1] > y[0])
            & (lo[None, :, 1] < y[-1])
        )
        tri = tri[j]
        a, b, c = corners[j].transpose(1, 0, 2)
        det = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        valid = det < -1.0e-7
        a, b, c, v, tri, det = [u[valid] for u in (a, b, c, v, tri, det)]
        area = det[:, None]
        dx = x[v, None] - a[:, 0, None]
        dy = y[None] - a[:, 1, None]
        s = (dx * (c - a)[:, 1, None] - dy * (c - a)[:, 0, None]) / area
        t = (dy * (b - a)[:, 0, None] - dx * (b - a)[:, 1, None]) / area
        r = 1.0 - s - t
        ok = (r >= -1.0e-7) & (s >= -1.0e-7) & (t >= -1.0e-7)
        z = 1.0 / q[tri, 2]
        inv = r * z[:, 0, None] + s * z[:, 1, None] + t * z[:, 2, None]
        trace = np.zeros((len(x), len(y)))
        np.maximum.at(trace, v, np.where(ok, inv, 0))
        surface.append(trace)
    upper, lower = surface
    front = upper > lower
    last = len(y) - 1 - np.argmax(front[:, ::-1], axis=1)
    first = np.argmax((lower > upper), axis=1)
    valid = front.any(1) & (lower > upper).any(1)
    result = (y[last] + y[first]) * 0.5
    return np.where(valid, result, np.nan)


def smooth(a, b, z):
    t = np.clip((z - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def basis(q, grid):
    t = np.clip((q[:, None] - grid[None, :]) / (grid[1] - grid[0]), -2.0, 2.0)
    t = np.abs(t)
    return np.where(t <= 1.0, (4.0 - 6.0 * t * t + 3.0 * t**3) / 6.0, (2.0 - t) ** 3 / 6.0)


def pixels(m, c):
    return float(np.mean([np.linalg.norm(project(m, c + u) - project(m, c - u)) * 0.5 for u in np.eye(3)[[1, 2]]]))


def notch(ys, x, at, unit):
    good = np.isfinite(x)
    if np.count_nonzero(good) < 10:
        raise ValueError("No visible profile")
    sample = np.arange(-10.0, 10.1, 0.1) * unit + at
    levels = gaussian_filter1d(np.interp(sample, ys[good], x[good]), 2.0)
    high, info = find_peaks(levels, prominence=0.65 * unit)
    if not len(high):
        raise ValueError("No visible contact")
    k = np.argmax(info["prominences"] * np.exp(-0.5 * ((sample[high] - at) / (unit * 4.0)) ** 2))
    peak = sample[high[k]]
    if abs(peak - at) > 6.0 * unit:
        raise ValueError("No nearby contact")
    return peak


def corners(d, M):
    """Register the two material ends before solving their visible intersection."""
    p = d["pos"]
    mid = arc(d, p).mean(0)
    a, b = mid[[0, -1]]
    ends = project(M[0], mid[[0, -1]])
    target = d["want"][[0, -1]]
    towards = project(M[0], mid[[0, -1]] + [1, 0, 0]) - ends
    step = (target[:, 0] - ends[:, 0]) / towards[:, 0]
    if np.max(abs(step)) / (b[0] - a[0]) > 0.15:
        raise ValueError("Mouth width inconsistent with the portrait")
    x = p[:, 0]
    u = np.clip((x - a[0]) / (b[0] - a[0]), 0, 1)
    y = p[:, 1] - np.interp(x, mid[:, 0], mid[:, 1])
    z = p[:, 2] - np.interp(x, mid[:, 0], mid[:, 2])
    outside = np.maximum.reduce([a[0] - x, x - b[0], np.zeros(len(x))])
    taper = smooth(18.0, 4.0, abs(y)) * smooth(-11.0, -2.0, z) * smooth(14.0, 0.0, outside)
    q = p.copy()
    q[:, 0] += taper * ((1.0 - u) * step[0] + u * step[1])
    return q


def trace(d, m, p, uv, *, binding=False):
    """Ray through a portrait sample onto the front surface."""
    f = d["faces"]
    f = f[~d["inside"][f].any(1)]
    h = p @ m[:, :3].T + m[:, 3]
    projected = h[:, :2] / h[:, 2:]
    q = projected[f]
    c0, c1 = q.min(axis=1), q.max(axis=1)
    rows, tri = np.where(((uv[:, None] >= c0) & (uv[:, None] <= c1)).all(-1))
    a, b, c = q[tri].transpose(1, 0, 2)
    orient = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    area = orient(b - a, c - a)
    front = area < -1.0e-7
    v = uv[rows] - a
    s = orient(v, c - a) / np.where(front, area, 1.0)
    t = orient(b - a, v) / np.where(front, area, 1.0)
    bary = np.stack([1 - s - t, s, t], axis=1)
    ok = front & (bary >= -1.0e-6).all(1)
    ids = f[tri[ok]]
    inv = bary[ok] / h[ids, 2]
    selected = np.lexsort((-inv.sum(1), rows[ok]))
    r, i = np.unique(rows[ok][selected], return_index=True)
    j = selected[i]
    weights = inv[j] / inv[j].sum(1, keepdims=True)
    if binding:
        return r, ids[j], weights
    out = np.full((len(uv), 3), np.nan)
    out[r] = np.einsum("ni,nij->nj", weights, p[ids[j]])
    return out


def border(d, M, p):
    m = M[0]
    a, b = arc(d, p).mean(0)[[0, -1]]
    line = d["want"]
    x = np.linspace(a[0], b[0], len(line))
    curves = []
    fade = []

    def world(q):
        skin = trace(d, m, p, q)
        i = np.isfinite(skin).all(1)
        if i.sum() < len(q) * 0.7:
            raise ValueError("Unseen aperture")
        return np.interp(x, skin[i, 0], skin[i, 1])

    seam = world(line)
    for k, s in enumerate((-1.0, 1.0)):
        uv = line.copy()
        uv[:, 1] += s * d["red"][k]
        y = world(uv)
        height = s * (seam - y)
        # Distance between 20% and 80% in the shader smoothstep domain.
        # The source stores the 20-to-80% span divided by .6.
        h = uv.copy()
        h[:, 1] += s * d["soft"][k] * 0.3
        w = world(h)
        h[:, 1] -= s * d["soft"][k] * 0.6
        span = np.abs(w - world(h))
        u = np.linspace(0, 1, 1001)
        full = np.interp([0.2, 0.8], u * u * (3 - 2 * u), u)
        if not (span > 0.1).any():
            raise ValueError("No visible pigment falloff")
        width = np.median(span[span > 0.1]) / np.diff(full)[0]
        if not np.isfinite(width) or not 0.1 < width < 14:
            raise ValueError("Uncertain boundary fade")
        fade.extend([0.0, round(width, 3)])
        curves.append((np.maximum(height, 0.0) * 0.001).round(7).tolist())
    return dict(red=curves, fade=fade, ends=(np.stack((x, seam), 1)[[0, -1]] * 0.001).tolist())


def contact(d, M):
    """Use a single smooth deformation on both lips to retain closure."""
    p = corners(d, M)
    mid = arc(d, p).mean(0)
    L, R = mid[0], mid[-1]
    x = p[:, 0]
    target = d["want"]
    # Both lips move together, with exactly the same field on the lining seam.
    dy = p[:, 1] - np.interp(x, mid[:, 0], mid[:, 1])
    dz = p[:, 2] - np.interp(x, mid[:, 0], mid[:, 2])
    outside = np.maximum.reduce([L[0] - x, x - R[0], np.zeros(len(x))])
    taper = smooth(15.0, 1.0, abs(dy)) * smooth(-8.0, -2.0, dz) * smooth(8.0, 1.0, outside)
    grid = np.linspace(L[0], R[0], 25)
    pen = np.diff(np.eye(len(grid)), n=2, axis=0)
    mat = taper[:, None] * basis(np.clip(x, L[0], R[0]), grid)
    across = np.linspace(*target[[0, -1], 0], 129)
    wish = CubicSpline(target[:, 0], target[:, 1])(across)
    delta = np.zeros(len(grid))
    after = p.copy()
    for i in range(5):
        old = front(d, after, M[0], across)
        ok = np.isfinite(old)
        if ok.sum() < len(old) * 0.75:
            raise ValueError("Insufficient neutral contact")
        gap = wish[ok] - old[ok]
        if i == 4:
            break
        q = arc(d, after).mean(0)
        rx = project(M[0], q)[:, 0]
        u = np.interp(across[ok], rx, q[:, 0])
        b = basis(u, grid)
        J = (project(M[0], q[16] + [0.0, 1.0, 0.0]) - project(M[0], q[16]))[1]
        weight = 1.0 / np.maximum(1.0, abs(gap) / (1.75 * abs(J)))
        delta = np.linalg.lstsq(
            np.vstack((weight[:, None] * b, pen * 0.55, np.eye(len(grid)) * 0.16)),
            np.r_[weight * (gap / J + b @ delta), np.zeros(len(pen) + len(grid))],
            rcond=None,
        )[0]
        after[:, 1] = p[:, 1] + mat @ delta
    return after


def section(d, M, after):
    """Match the two lip peaks and hollow with a regularised depth spline."""
    m = M[1]
    x0 = arc(d, after).mean(0)
    centre = x0[16]
    prof = project(m, centre)
    unit = pixels(m, centre)
    levels = prof[1] + np.arange(-19, 20, 0.18) * unit
    r, a, i, j, t = silhouette(d, after, m, levels)
    sy, sx = outline(d)
    sgn = 1.0 if d["left"] else -1.0
    observed = notch(sy, sx * sgn, prof[1], unit)
    joint = notch(levels[r], a * sgn, prof[1], unit)
    # Centre along the visible ridge; the same section at all longitudes
    # would produce uniform horizontal grooves across the entire mouth.
    x = after[:, 0]
    midline = np.interp(x, x0[:, 0], x0[:, 1])
    along = after[:, 1] - midline
    frontmost = after[:, 2] - np.interp(x, x0[:, 0], x0[:, 2])
    w = np.abs((x - centre[0]) / (x0[-1, 0] - x0[0, 0]) * 2.0)
    window = smooth(20.0, 13.0, np.abs(along)) * smooth(-5.0, 2.0, frontmost) * smooth(0.94, 0.15, w)
    grid = np.arange(-20.0, 20.01, 1.25)
    B = basis(along, grid) * window[:, None]
    penalty = np.diff(np.eye(len(grid)), n=2, axis=0)
    l2 = np.eye(len(grid))
    # Keep the measured lip heights and roll. The two sheets' nose-to-lip
    # distance must not flatten the lip section.
    target = np.interp(levels + observed - joint, sy, sx)
    coeff = np.zeros(len(grid))
    p = after.copy()
    for k in range(7):
        r, x, i, j, t = silhouette(d, p, m, levels)
        weight = smooth(16.5, 12.0, np.abs(levels[r] - joint) / unit)
        keep = np.isfinite(target[r]) & (weight > 1.0e-5)
        i, j, t, r, x, weight = [v[keep] for v in (i, j, t, r, x, weight)]
        if len(r) < 100:
            raise ValueError("Insufficient profile evidence")
        ab = project(m, p[j]) - project(m, p[i])
        dh = np.clip(ab[:, 0] / ab[:, 1], -2.0, 2.0)
        u = p[i] * (1.0 - t[:, None]) + p[j] * t[:, None]
        J = project(m, u + [0, 0, 1]) - project(m, u)
        slope = J[:, 0] - J[:, 1] * dh
        f = (1 - t[:, None]) * B[i] + t[:, None] * B[j]
        b = f * (slope / unit)[:, None]
        gap = (target[r] - x) / unit
        w = weight / np.hypot(dh, 1.0) / np.maximum(1.0, np.abs(gap) / 2.0)
        if k == 6:
            break
        guess = np.linalg.lstsq(
            np.vstack((w[:, None] * b, penalty * 1.65, l2 * 0.19)),
            np.r_[w * (gap + b @ coeff), np.zeros(len(penalty) + len(l2))],
            rcond=None,
        )[0]
        coeff += 0.7 * (guess - coeff)
        p[:, 2] = after[:, 2] + B @ coeff
    retained = np.abs(gap[weight > 0.5])
    if not len(retained):
        raise ValueError("Insufficient mid-lip support in profile")
    return p, {
        "profile_offset_px": round(float(observed - joint), 3),
        "profile_p90_mm": round(float(np.percentile(retained, 90)), 3),
    }


def quality(d, p):
    """Reject inverted triangles and splits across coincident UVs before publication."""

    def normals(x):
        a, b, c = x[d["faces"]].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    if not np.isfinite(p).all():
        raise ValueError("Lip solution is not finite")
    old = normals(d["pos"])
    new = normals(p)
    opposing = np.sum(old * new, axis=1) < 0
    if np.any(opposing):
        raise ValueError(f"{opposing.sum()} inverted triangles at rest")
    moved = p - d["pos"]
    dup = np.argsort(d["skin"])
    same = np.diff(d["skin"][dup]) == 0
    if np.any(np.abs(np.diff(moved[dup], axis=0)[same]) > 0.0005):
        raise ValueError("Coincident vertices split in the portrait fit")
    return {"max_move_mm": np.max(abs(moved), axis=0).round(3).tolist()}


def shape(d, p, actor, count):
    """Store sparse micrometre displacements once, indexed by GLB vertex."""
    from .mouth_binding import bind

    move = np.rint((p - d["pos"]) * 1000.0)
    if not np.isfinite(move).all() or np.max(np.abs(move)) > 32767:
        raise ValueError("Out of range lip displacements")
    move = move.astype("<i2")
    pick = np.any(move != 0, axis=1)
    if not pick.any():
        return {}
    offsets = dict(count=int(pick.sum()), unit=0.000001, move=base64.b64encode(move[pick].tobytes()).decode())
    return {"shape": bind(offsets, actor, count, d["vertex"][pick])}


def solve(d, matrices):
    p, stats = section(d, matrices, contact(d, matrices))
    stats.update(quality(d, p))
    err = front(d, p, matrices[0], d["want"][:, 0]) - d["want"][:, 1]
    if np.isfinite(err).sum() < 0.75 * len(err):
        raise ValueError("Insufficient contact after fitting the profile")
    stats["front_rms_px"] = round(float(np.nanmean(err**2) ** 0.5), 3)
    return p, stats
