"""How far a person's jaw is open in each of their expressions, and how much of their teeth shows, read from their teeth in the pictures.

    python -m thrum_pipeline.sculpt.joint.mouth_moods <name>=<workspace>/<tag> [expression ...] [--pictures DIR] [--out DIR] [--outlines]

The page learns how far the jaw is open from the chin. In a smile the chin's skin is pulled as well, so the chin alone says the mouth hangs further
open than it does, and the lower teeth sink out of sight. Here the teeth `mouth_fit` found for this person are laid on each picture of an expression
without being changed; only the camera, the face and the lower row may move. What the pictures support is written to DIR/<name>/moods.json, which
`mouth_data` hands to the page. An expression whose pictures show no lower teeth, or do not support any place for them, is left out.

The picture of a dropped jaw is read as well. It says how far apart this person's lips hang when nobody holds them.

Where the mouth is open, the outline of the opening is kept too, with the camera that goes with the picture, so that the page can lay its own lips on
it. Which teeth show, and how much of them, is most of what one sees of a mouth, and lips two millimetres off change that completely.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np

from ...contract import ROOT
from .expression_library import PICTURED
from .model import Skin
from .mouth import Arches, Dental, landmarks, turned
from .mouth_data import Character
from .mouth_fit import FAILED, folder, miss, overlay, picture
from .teeth import SEEN, Fit, Moves

AGAIN = ("", "_s1", "_s2", "_s3")  # the same expression drawn again
ASK = {**PICTURED, "jaw_open": "JawOpen"}


def lower_seen(fit: Fit, s, v) -> int:
    """How many places on the lower row's outline show between the lips."""
    o = fit.outlines(v, s, 0.8)
    return 0 if o is None or "rim_number" not in o else int((o["rim_number"] > 30).sum())


def incisal(fit: Fit, s, v, edges, reach: float = 7.0, *, lower: bool = False) -> tuple[float | None, float]:
    """Signed vertical error of the central biting edges, in mm, and contrast.

    Stack columns relative to the predicted edges. A bright to dark step
    identifies the upper row. For the lower row look for the reverse step
    and discount red light, since the tongue is often as bright as enamel
    in the red channel. Only sample inside the visible opening.
    """
    from scipy.ndimage import gaussian_filter1d, map_coordinates

    if edges is None:
        return None, 0.0
    a, k = fit.arches, s.scale
    p, mm = in_picture(fit.rows(v), s, v)
    blurred = cv2.GaussianBlur(s.crop, (0, 0), max(0.6, 0.06 * mm * k)).astype(float)
    light = np.log((blurred[..., 1:] if lower else blurred).mean(-1) / 255 + 0.02)
    step, down = 0.05, np.arange(-reach, reach + 0.01, 0.05)
    all_, columns = [], 24
    for n in ((41, 31) if lower else (11, 21)):
        q = p[np.unique(a.quads[a.number == n])]
        lo, hi = np.percentile(q[:, 0], [2, 98])
        for x in np.linspace(lo + 0.2 * (hi - lo), hi - 0.2 * (hi - lo), columns):
            near = q[abs(q[:, 0] - x) < 0.06 * (hi - lo)]
            if not len(near):
                continue
            y = (near[:, 1].min() if lower else near[:, 1].max()) + down * mm
            lip, low = (float(np.interp(x + s.corner[0], edges[e][:, 0], edges[e][:, 1])) - s.corner[1] for e in ("upper", "lower"))
            line = gaussian_filter1d(map_coordinates(light, [y * k - 0.5, np.full(len(y), x) * k - 0.5], order=1, mode="nearest"), 0.08 / step)
            all_.append(np.where((y > lip + 0.25 * mm) & (y < low - 0.25 * mm), line, np.nan))
    if not all_:
        return None, 0.0
    L = np.array(all_)
    w = round(0.45 / step)
    drop = np.full(L.shape, np.nan)
    for i in range(w, L.shape[1] - w):  # the brightest there is just above against the darkest just below
        drop[:, i] = np.nanmean(L[:, i - w : i - 2], axis=1) - np.nanmean(L[:, i + 2 : i + w], axis=1)
    if lower:
        drop = -drop
    many = np.isfinite(drop).mean(0) >= 0.6
    if not many.any():
        return None, 0.0
    clear = np.full(len(down), -np.inf)
    clear[many] = np.nanmedian(drop[:, many], axis=0)
    i = int(np.argmax(clear - 0.03 * abs(down)))
    # The median of half a dark row and half a bright row can pass the
    # contrast test even with only one incisor visible. Count supported
    # columns across both teeth before offering to move the lower jaw.
    if clear[i] < 0.45 or (lower and np.count_nonzero(drop[:, i] >= 0.45) < .6 * 2 * columns):
        return None, float(clear[i])
    return float(down[i]), float(clear[i])


def lifted(fit: Fit, s, v, edges, log=None):
    """The head moved so that the upper teeth's edges lie where the picture has them, and the lower row set back to where it was found."""
    from .teeth import View

    off, clear = incisal(fit, s, v, edges)
    if log:
        log("   edge of the upper middle teeth", None if off is None else round(off, 2), "clear", round(clear, 2))
    if off is None or abs(off) < 0.6 or abs(off) > 5:  # where a fit is right the two agree to a third of a millimetre
        return v, 0.0
    arc = np.arange(-3.0, 40.0, 0.25)
    path, now = fit.arc(arc), opening(fit, s, v)
    w = View(v.R.copy(), v.t + v.R @ [0, -off * 1e-3, 0], v.f, v.z.copy(), v.low.copy())
    w.low = path[int(np.argmin(abs(arc - now + off / 1.6)))].copy()  # about 1.6 mm at the front teeth for every degree
    if lower_seen(fit, s, v) >= 40:
        w = fit.run([s], plan=((0.8, 3, 3), (0.6, 3)), views=[w], frozen=True, still=True)[0]
    return w, -off


def in_picture(p: np.ndarray, s, v) -> tuple[np.ndarray, float]:
    """Pixels in the picture's crop, and how many of them a millimetre is there."""
    q = p @ v.R.T + v.t
    h, w = s.whole.shape[:2]
    return np.stack([v.f * q[:, 0] / q[:, 2] + w / 2, v.f * q[:, 1] / q[:, 2] + h / 2], 1) - s.corner, v.f / q[:, 2].mean() / 1000


def middle_edges(fit: Fit) -> tuple[np.ndarray, np.ndarray]:
    """The biting edges of the middle two teeth of each row, before either row is moved."""
    a, fine = fit.arches, fit.fine0 + fit.arches.basis @ fit.tau
    up, low = (fine[np.unique(a.quads[np.isin(a.number, n)])] for n in ((11, 21), (31, 41)))
    return up[up[:, 1] <= np.percentile(up[:, 1], 3)], low[low[:, 1] >= np.percentile(low[:, 1], 97)]


def opening(fit: Fit, s, v, down: float = 0.0) -> float:
    """Degrees the jaw is open from the bite: where on its path the lower middle teeth's edges stand as high as they do in the picture. The turn of
    the lower row by itself is no measure of it. Where little of the row shows, a fit may as well shift it down as turn it."""
    _, low = middle_edges(fit)
    at = lambda z: in_picture(turned(low, z, fit.cl), s, v)[0][:, 1].mean()
    angles = np.arange(-3.0, 40.0, 0.25)
    path = np.array([at(z) for z in fit.arc(angles)])
    rising = np.maximum.accumulate(path) + 1e-9 * np.arange(len(path))
    return float(np.interp(at(v.low) + down, rising, angles))


def lower_edge(fit: Fit, s, v, edges):
    """Test a second jaw placement when the tooth bottoms match the biting edges.

    A row can fit a few dark lines with entire crowns suspended above the
    visible teeth. Project the measured edge back to this person's jaw arc.
    Require the visible row as a whole to support the new placement too.
    """
    from .teeth import View

    off, _ = incisal(fit, s, v, edges, 12.0, lower=True)
    if off is None or abs(off) < 0.6:
        return v
    _, low = middle_edges(fit)
    _, pixels = in_picture(turned(low, v.low, fit.cl), s, v)
    target = opening(fit, s, v, off * pixels)
    w = View(v.R.copy(), v.t.copy(), v.f, v.z.copy(), fit.arc([target])[0])
    if lower_seen(fit, s, w) < 40 or fit.support([s], [w])[0] >= fit.support([s], [v])[0]:
        return v
    return w


def rim_slots(skin: Skin) -> tuple[np.ndarray, np.ndarray]:
    """The face detector's points that lie on the edge where the lips meet, upper and lower, from the right corner to the left one."""
    from .mouth_data import lip_loop

    slot, at = landmarks(skin.adapter)
    x, out = skin.v0.numpy(), []
    for loop in lip_loop(skin):
        on = np.flatnonzero(np.isin(at, loop))
        out.append(slot[on[np.argsort(x[at[on], 0])]])
    return out[0], out[1]


def incisors(fit: Fit, s, v):
    """Says of points of the picture whether they lie on the four upper incisors, or within a third of a millimetre of them."""
    from scipy.ndimage import map_coordinates

    a, h, w = fit.arches, *s.crop.shape[:2]
    p, mm = in_picture(fit.rows(v), s, v)
    mask = np.zeros((h, w), np.uint8)
    for poly in np.rint(p[a.quads[np.isin(a.number, (11, 12, 21, 22))]] * s.scale - 0.5).astype(np.int32):
        cv2.fillConvexPoly(mask, poly, 1)
    r = max(1, round(0.35 * mm * s.scale))
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(float)
    return lambda q: map_coordinates(mask, [(q[..., 1] - s.corner[1]) * s.scale - 0.5, (q[..., 0] - s.corner[0]) * s.scale - 0.5], order=1)


def closed_ends(colour: np.ndarray, dark: np.ndarray, upper: np.ndarray, lower: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Lips that part only in the middle touch on both sides of it. There the picture shows lip above, lip below and a thin dark line between them,
    and both edges belong on that line. Looked for from the middle outwards, up to the first place where only lips show. Past it the fold of the corner
    is dark again, and high, but no opening."""
    from scipy.ndimage import gaussian_filter1d, map_coordinates, median_filter

    xs = np.linspace(upper[0, 0], upper[-1, 0], 161)
    yu, yl = (np.interp(xs, np.maximum.accumulate(l[:, 0]) + 1e-6 * np.arange(len(l)), l[:, 1]) for l in (upper, lower))
    band, shut, seam = 0.9 * mm, np.zeros(len(xs), bool), np.zeros(len(xs))
    for i, (x, a, b) in enumerate(zip(xs, yu, yl)):
        a, b = min(a, b), max(a, b)
        if b - a > 5 * mm:
            continue
        y = np.arange(a - 0.3 * mm - band, b + 0.3 * mm + band, 0.5)
        c = np.stack([map_coordinates(colour[..., k], [y, np.full(len(y), x)], order=1, mode="nearest") for k in range(3)], -1)
        over, under = c[y < a - 0.3 * mm].mean(0), c[y > b + 0.3 * mm].mean(0)
        t = np.clip((y - a) / max(b - a, 1.0), 0, 1)[:, None]
        other = np.linalg.norm(c - over * (1 - t) - under * t, axis=1) > 0.62
        shut[i] = other.sum() * 0.5 < 0.8 * mm
        inner = (y > a - 0.4 * mm) & (y < b + 0.4 * mm)
        d = map_coordinates(dark, [y[inner], np.full(int(inner.sum()), x)], order=1, mode="nearest")
        seam[i] = y[inner][int(np.argmin(d))]
    middle, shut = len(xs) // 2, median_filter(shut.astype(np.uint8), 5) > 0
    left = next((i + 1 for i in range(middle - 1, -1, -1) if shut[i]), 0)
    right = next((i - 1 for i in range(middle + 1, len(xs)) if shut[i]), len(xs) - 1)
    for part in (slice(0, left), slice(right + 1, len(xs))):
        if part.stop - part.start > 3:
            line = gaussian_filter1d(np.sort(np.stack([np.roll(np.pad(seam[part], 3, mode="edge"), k)[3:-3] for k in range(-3, 4)]), axis=0)[3], 3, mode="nearest")  # without its stray places
            yu[part] = yl[part] = line
    even = np.linspace(0, len(xs) - 1, len(upper))
    if left or right < len(xs) - 1:  # the lines now go straight across, so they can be given by columns
        return tuple(np.stack([np.interp(even, np.arange(len(xs)), q) for q in (xs, y)], 1) for y in (yu, yl))
    return upper, lower


INWARD, OUTWARD, HIGH = 4.0, 7.0, 4.0  # millimetres about the end of an outline in which its corner is looked for


def tips(img: np.ndarray, upper: np.ndarray, lower: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """The outline of an open mouth taken on to where its corners really end. `rim` joins the opening's edge to one smooth closed curve, which cuts the sharp corners off a smile: three
    millimetres on each side of a broad one, so the page's mouth was taught to be five millimetres narrower than hers. Here the dark between the lips is followed outwards from the curve's
    end, in the red channel, because lips and skin are both bright there and only the opening is not. (Found by the expressions study, tools/lip_tips.py.)
    upper, lower: the two lines from the picture's left to its right, in pixels; mm: pixels to a millimetre. Gives the lines, and how far each end moved out, in millimetres."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, map_coordinates

    red = gaussian_filter(np.log((np.clip(img[..., 0].astype(float), 0, 255) / 255) ** 2.2 + 0.004), 0.10 * mm)
    moved = []
    upper, lower = upper.astype(float).copy(), lower.astype(float).copy()
    for side in (-1, 1):  # left, right
        k = 0 if side < 0 else -1
        ex, ey = (upper[k] + lower[k]) / 2
        step = max(0.25, mm / 12)
        u = np.arange(-INWARD * mm, OUTWARD * mm, step)
        w = np.arange(-HIGH * mm, HIGH * mm, step)  # out from the end, and down
        g = map_coordinates(red, [ey + w[:, None] + 0 * u[None], ex + side * u[None] + 0 * w[:, None]], order=1, mode="nearest")
        order = lambda l: l[np.argsort(l[:, 0], kind="stable")]
        top, low = (np.interp(ex + side * u, order(l)[:, 0], order(l)[:, 1]) - ey for l in (upper, lower))
        within = (w[:, None] > top + 0.2 * mm) & (w[:, None] < low - 0.2 * mm) & (u[None] < -1.0 * mm)
        beyond = (np.abs(w[:, None]) < 3 * mm) & (u[None] > 4.5 * mm)
        if within.sum() < 12:
            moved.append(0.0)
            continue
        dark, light = np.median(g[within]), np.percentile(g[beyond], 60)
        level = (dark + light) / 2
        if light - dark < 0.8:
            moved.append(0.0)
            continue
        lab, _ = label(g < level)
        at = lab[within]
        at = at[at > 0]
        if not len(at):
            moved.append(0.0)
            continue
        hole = lab == np.bincount(at).argmax()
        cols = np.flatnonzero(hole.any(0))
        end = cols.max()
        if u[end] > (OUTWARD - 0.6) * mm:
            moved.append(0.0)
            continue  # it runs into some other shade
        first = np.searchsorted(u, -2.2 * mm)
        if end < first + 4:
            moved.append(0.0)
            continue  # the lips touch there already
        cols = np.arange(first, end + 1)
        cols = cols[hole[:, cols].any(0)]
        mid = np.array([w[hole[:, c]].mean() for c in cols])
        a, b = (np.array([f(w[hole[:, c]]) for c in cols]) for f in (np.min, np.max))
        a, b = (gaussian_filter1d(v, 0.25 * mm / step, mode="nearest") for v in (a, b))
        a[-1] = b[-1] = mid[-1]
        out = u[cols]
        if out[-1] < 0.3 * mm:
            moved.append(0.0)
            continue  # it ends there already
        keep = lambda l: l[(l[:, 0] - ex) * side < out[0] - 0.3 * mm]
        new = []
        for l, v in ((upper, a), (lower, b)):
            more = np.stack([ex + side * out, ey + v], 1)
            more = more if side > 0 else more[::-1]
            new.append(np.vstack([keep(l), more] if side > 0 else [more, keep(l)]))
        upper, lower = new
        moved.append(float(out[-1] / mm))
    return upper, lower, moved


def rim(img: np.ndarray, top: np.ndarray, low: np.ndarray, on_teeth=None, places: int = 41, reach: float = 1.3) -> dict | None:
    """The outline of the opening between the lips on the picture itself, in its pixels: `upper` and `lower`, each from corner to corner.

    top, low: the detector's points there. It knows where the edge runs to about a millimetre and cuts its bends. So its points are joined to one smooth closed curve, and
    along that curve's normals the place is looked for where the lip's colour ends: into the dark, onto a tooth, onto the tongue. on_teeth says which points
    lie on the upper incisors: their edges are the strongest lines in a smile, and the lower lip's edge is never there."""
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d, map_coordinates

    from .mouth_lips import linear, way

    ring = np.vstack([top, low[::-1]])
    mm = np.ptp(ring[:, 0]) / 48.0  # only a scale for the filters
    if np.median(low[len(low) // 2 - 1 : len(low) // 2 + 2, 1]) - np.median(top[len(top) // 2 - 1 : len(top) // 2 + 2, 1]) < 1.5 * mm:
        return None  # as good as closed
    f = np.log(linear(np.clip(img.astype(float), 0, 255) / 255) + 0.012)
    colour = np.stack([0.8 * f.mean(-1), 1.5 * (f[..., 0] - f[..., 1]), 0.7 * (f[..., 1] - f[..., 2])], -1)
    for wide in (reach, 0.5 * reach):
        closed = np.vstack([ring, ring[:1]])
        way_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        n = int(way_[-1])
        curve = CubicSpline(way_, closed, bc_type="periodic")
        at = np.linspace(0, way_[-1], n, endpoint=False)
        p, d = curve(at), curve(at, 1)
        out = np.stack([d[:, 1], -d[:, 0]], 1) / np.linalg.norm(d, axis=1, keepdims=True)
        out *= np.sign(((p - p.mean(0)) * out).sum())  # away from the opening
        r = np.arange(-round(wide * mm), round(wide * mm) + 1)  # from inside to outside
        grid = p[None] + r[:, None, None] * out[None]
        strip = np.stack([map_coordinates(colour[..., c], [grid[..., 1], grid[..., 0]], order=1, mode="nearest") for c in range(3)], -1)
        strip = gaussian_filter1d(strip, 0.35 * mm, axis=1, mode="wrap")
        edge = np.linalg.norm(gaussian_filter1d(strip, 0.13 * mm, axis=0, order=1), axis=-1) * mm
        # Just outside it has to look like lip: like what lies a millimetre and a half further out along this stretch.
        near = gaussian_filter1d(strip, 0.3 * mm, axis=0)
        lip = gaussian_filter1d(np.median(near[-round(0.8 * mm) :], axis=0), 2.5 * mm, axis=0, mode="wrap")
        for part in (out[:, 1] > 0.3, out[:, 1] < -0.3):  # and like the rest of that lip, or a row of teeth out there would pass for one
            lip[part] = 0.5 * lip[part] + 0.5 * np.median(lip[part], axis=0)
        k = round(0.45 * mm)
        outside = np.linalg.norm(np.concatenate([near[k:], np.repeat(near[-1:], k, 0)]) - lip[None], axis=-1)
        cost = -np.minimum(edge / (np.percentile(edge, 98) + 1e-6), 1) + 0.55 * np.minimum(outside, 1.2) + 0.40 * (r[:, None] / (wide * mm)) ** 2
        if on_teeth is not None:
            cost += 1.5 * on_teeth(grid) * (out[:, 1] > 0.3)
        twice = way(np.hstack([cost, cost]), 1)[n // 2 : n // 2 + n]  # once round without a seam
        found = gaussian_filter1d(r[np.r_[twice[n - n // 2 :], twice[: n - n // 2]]].astype(float), 0.9 * mm, mode="wrap")
        q = p + found[:, None] * out
        ring = q[:: max(1, n // 60)]
    left, right = int(q[:, 0].argmin()), int(q[:, 0].argmax())
    part = lambda a, b: q[np.arange(a, b if b > a else b + n) % n]
    one, two = part(left, right), part(right, left)[::-1]
    even = lambda c: np.stack([np.interp(np.linspace(0, 1, places), np.linspace(0, 1, len(c)), c[:, i]) for i in (0, 1)], 1)
    one, two = even(one), even(two)
    if one[:, 1].mean() > two[:, 1].mean():
        one, two = two, one
    one, two = closed_ends(colour, gaussian_filter1d(f.mean(-1), 0.1 * mm, axis=0), one, two, mm)
    one, two, _ = tips(img, one, two, mm)
    along = lambda c: np.stack([np.interp(np.linspace(0, 1, places), (w := np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]) / w[-1], c[:, i]) for i in (0, 1)], 1)
    return {"upper": along(one), "lower": along(two)}


def seen_lips(s, v, edges, slots, rest_x) -> dict | None:
    """The opening's outline in the picture, where on it the detector's points lie (rest_x: how far across the resting mouth those are, in metres),
    and the camera: a point p of the resting body falls on f * (R p + t).xy / z + c."""
    if edges is None:
        return None
    out = {"R": v.R.ravel().round(6).tolist(), "t": np.round(v.t, 6).tolist(), "f": round(float(v.f), 2), "c": [s.whole.shape[1] / 2, s.whole.shape[0] / 2]}
    for name, k, x in zip(("upper", "lower"), slots, rest_x):
        line = edges[name]
        a, d = line[:-1], np.diff(line, axis=0)
        places = []
        for p in s.uv[k]:
            t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            i = int(np.argmin(np.linalg.norm(a + t[:, None] * d - p, axis=1)))
            places.append((i + t[i]) / (len(line) - 1))
        places = np.maximum.accumulate(np.array(places))
        places[0], places[-1] = 0.0, 1.0
        out[name] = {"line": line.round(1).tolist(), "x": np.round(x, 5).tolist(), "at": places.round(4).tolist()}
    return out


def shows(fit: Fit, s, v, edges) -> dict:
    """How many millimetres of the middle teeth show between the lips, above and below, and how far the lips are apart."""
    up, low = middle_edges(fit)
    (u, mm), (d, _) = in_picture(turned(up, fit.up, fit.cu), s, v), in_picture(turned(low, v.low, fit.cl), s, v)
    if edges is not None:
        x = (u[:, 0].mean() + d[:, 0].mean()) / 2 + s.corner[0]
        top, low = (float(np.interp(x, edges[k][:, 0], edges[k][:, 1])) - s.corner[1] for k in ("upper", "lower"))
        return {"upper": round(float(u[:, 1].mean() - top) / mm, 2), "lower": round(float(low - d[:, 1].mean()) / mm, 2), "apart": round((low - top) / mm, 2)}
    x = int(round((u[:, 0].mean() + d[:, 0].mean()) / 2 * s.scale))
    y = np.flatnonzero((fit.opening(s)[:, max(0, x - 3) : x + 4] > 0).mean(1) > 0.5) / s.scale
    if not len(y):
        return {"upper": None, "lower": None, "apart": 0.0}
    return {"upper": round((u[:, 1].mean() - y.min()) / mm, 2), "lower": round((y.max() - d[:, 1].mean()) / mm, 2), "apart": round((y.max() - y.min()) / mm, 2)}


def main() -> None:
    import torch

    torch.set_num_threads(2)
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("person")
    ask.add_argument("expressions", nargs="*")
    ask.add_argument("--pictures", type=Path, default=ROOT / "workspace/studies/pictures")
    ask.add_argument("--out", type=Path, default=ROOT / "workspace/studies/mouth/real")
    ask.add_argument("--outlines", action="store_true", help="only look for the lips' outlines again; cameras and jaws stay as they were found")
    a = ask.parse_args()
    name, body = a.person.split("=")
    pictures = folder(a.pictures)
    skin = Skin()
    dental = Dental(skin.adapter)
    arches = Arches(dental).allow_single(SEEN).allow_arch()
    ch = Character.load(skin, dental, name, ROOT / "workspace/joint" / body.removeprefix("workspace/joint/"))
    fit = Fit(skin, dental, arches, ch.v, Moves(skin.adapter, landmarks(skin.adapter)[1]))
    out = a.out.resolve() / name
    known = np.load(out / "joint.npz")
    fit.tau, fit.up, fit.bite, fit.H = known["tau"], known["up"], known["bite"], known["H"]
    slots = rim_slots(skin)
    slot, at = landmarks(skin.adapter)
    rest_x = [ch.v[at[[int(np.flatnonzero(slot == k)[0]) for k in q]], 0] for q in slots]
    who = name if (pictures / name).is_dir() else re.sub(r"-v\d+$", "", name)
    file = out / "moods.json"
    found = json.loads(file.read_text()) if file.exists() else {}
    for stem, mood in ASK.items():
        if a.expressions and mood not in a.expressions:
            continue
        rows, before = [], {r["picture"]: r for r in found.get(mood, {}).get("pictures", [])}
        for more in AGAIN:
            path = pictures / who / f"{who}_{stem}{more}_half.png"
            if not path.exists():
                continue
            t0, r = time.monotonic(), before.get(path.name)
            if a.outlines and r and not r.get("lips"):  # closed lips
                rows.append(r)
                continue
            s = picture(fit, path, False)
            if a.outlines and r:
                v, c = fit.start(s), r["lips"]
                v.R, v.t, v.f, v.low = np.reshape(c["R"], (3, 3)), np.array(c["t"]), c["f"], fit.arc(np.array([r["open"]]))[0]
                edges = rim(s.whole, *(s.uv[k] for k in slots), incisors(fit, s, v))
                rows.append({**r, **shows(fit, s, v, edges), "lips": seen_lips(s, v, edges, slots, rest_x)})
                print(mood, {k: q for k, q in rows[-1].items() if k != "lips"}, f"{time.monotonic() - t0:.0f} s", flush=True)
                continue
            v = fit.run([s], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, lens_sd=60.0)[0]
            v = fit.run([s], plan=((0.8, 3), (0.6, 2)), views=[fit.place_jaw(s, v)], frozen=True, lens_sd=60.0)[0]
            edges = rim(s.whole, *(s.uv[k] for k in slots), incisors(fit, s, v))
            v, up = lifted(fit, s, v, edges)
            if up:
                edges = rim(s.whole, *(s.uv[k] for k in slots), incisors(fit, s, v))
            v = lower_edge(fit, s, v, edges)
            assert np.allclose(fit.bite, known["bite"]), "the bite moved, and every angle is counted from it"
            sure = fit.support([s], [v])[1].get(s.name, 9.0)
            rows.append({"picture": path.name, "raised": round(up, 2), "open": round(opening(fit, s, v), 2), **shows(fit, s, v, edges), "support": sure, "lower_places": lower_seen(fit, s, v), **miss(fit, s, v), "lips": seen_lips(s, v, edges, slots, rest_x)})
            overlay(fit, s, v, out / f"mood_{s.name}.png")
            print(mood, {k: q for k, q in rows[-1].items() if k != "lips"}, f"{time.monotonic() - t0:.0f} s", flush=True)
        good = [r for r in rows if r["support"] < FAILED and r["lower_places"] >= 40]
        middle = lambda k: round(float(np.median([r[k] for r in good if r[k] is not None] or [0.0])), 2)
        found[mood] = {**({k: middle(k) for k in ("open", "upper", "lower", "apart")} if good else {"open": None}), "pictures": rows}
        file.write_text(json.dumps(found, indent=1))
    print({k: v["open"] for k, v in found.items()})


if __name__ == "__main__":
    main()
