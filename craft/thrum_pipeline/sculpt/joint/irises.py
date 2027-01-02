"""What an eye looks like: this person's own iris, and the white and its veins, which are the same for everybody.

The resting portrait says how much light the iris sends back from the pupil to the rim, in each colour, and how strongly fibres and patches stand out. The close-up of one
open eye shows those fibres sharply enough to fill a screen: its iris is unrolled, freed of the light that fell on it, and what lids and lamp hide there is filled in from
the parts that show (own_pattern). Where that shows too little, or with drawn=True, fibres, folds and pits are drawn from a seed instead and no pixel of a picture ends up in
the character: that is the way for a character whose pictures may not be passed on. Two more files are the same for everybody: the white of the eye, and a table of where the
cornea sends the light that falls on it.

    python -m thrum_pipeline.sculpt.joint.irises ciara --picture close_up_of_an_open_eye.png
"""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from . import film
from .eyelids import BALL, IRIS, LIMBUS, ROOT, pupil_circle

HOME = ROOT / "web/public/lab/eyes"
VERSION = 2  # of the files written here. Raise it when their meaning changes, here and in web/lab/eyes/ball.js, which refuses any other
WHITE = np.array([0.70, 0.66, 0.62])  # what the white of an eye reflects: lightness by judgement, hue corrected by each photograph
LUM = np.array([0.2126, 0.7152, 0.0722])
RINGS = 48  # samples from pupil to rim
HALF = 0.5  # an iris with its white as bright as paper would be too bright for the table of colours; IRIS in web/lab/eyes/ball.js counts on this
SHOWN = np.array([1.07, 0.954, 0.975])  # the hue that the page gives the white over its own: EYE_WHITE in web/lab/eyes/ball.js
THROUGH = 0.64  # the light of web/lab/eyes/ball.js falls that much more strongly on the iris than on the white beside it; the picture's colours have it in them already
WIDE, TALL = 2048, 512  # iris pattern: around, and from the pupil outward
FIELD = 18.0  # half width of the picture of the white, mm on the measured eye
LIGHT = 48, 48, 16  # table of focused light: across the iris, across it, tilt of the light


def linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ---------------------------------------------------------------- what the photograph shows


def circles(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pupil and iris of a close-up, as x, y, radius."""
    k = 768 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.float32).mean(2)
    h, w = small.shape
    best = None
    y, x = np.mgrid[:h, :w]
    # The pupil is the largest dark spot with a round middle; lashes are dark too, but thin.
    for size in (9, 13, 19, 27):
        full = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * size + 1,) * 2))
        score = full + 60 * np.hypot((x - w / 2) / w, (y - h / 2) / h)
        i = np.unravel_index(np.argmin(score), score.shape)
        if full[i] < 45:
            best = (i[1], i[0], size)
    if best is None:
        raise SystemExit("no pupil found in this picture")
    x, y, r = best
    around = np.radians(np.arange(-200, 21, 4))
    pupil = _ring(small, np.array([x, y, 1.6 * r]), [around], 0.8 * r, (0.7 * r, 3.2 * r), 0.06)
    pupil = _pupil(small, pupil)
    # The rim shows at both sides of the iris, where no lid covers it, and lies nearly round the pupil.
    sides = [np.radians(np.arange(-28, 13, 3)), np.radians(np.arange(168, 209, 3))]
    iris = _ring(small, np.array([pupil[0], pupil[1], 3.2 * pupil[2]]), sides, 0.45 * pupil[2], (2.0 * pupil[2], 5.5 * pupil[2]), 0.07)
    return pupil / k, iris / k


def _pupil(grey, rough):
    """The edge of the black itself. The iris is dark beside it, so the clearest step can lie further out."""
    g = cv2.GaussianBlur(grey, (0, 0), 0.8)
    a, q = np.radians(np.arange(0, 360, 3)), np.arange(1, 1.8 * rough[2], 0.25)
    x, y, r = rough
    for _ in range(6):
        ray = map_coordinates(g, [y + q[None] * np.sin(a)[:, None], x + q[None] * np.cos(a)[:, None]], order=1, mode="nearest")
        dark = np.median(ray[:, q < 0.5 * r])
        beyond = np.median(ray[:, (q > 1.3 * r) & (q < 1.7 * r)])
        over = ray > dark + 0.22 * (beyond - dark)
        edge = np.where(over.any(1), q[over.argmax(1)], np.nan)
        ok = np.isfinite(edge) & (abs(edge - np.nanmedian(edge)) < 0.25 * np.nanmedian(edge))  # a highlight on the edge falls out here
        px, py = x + edge[ok] * np.cos(a[ok]), y + edge[ok] * np.sin(a[ok])
        for _ in range(4):
            c = np.linalg.lstsq(np.stack([2 * px, 2 * py, np.ones_like(px)], 1), px**2 + py**2, rcond=None)[0]
            r = np.sqrt(c[2] + c[0] ** 2 + c[1] ** 2)
            miss = abs(np.hypot(px - c[0], py - c[1]) - r)
            near = miss <= max(np.percentile(miss, 85), 0.3)
            px, py = px[near], py[near]
        x, y = c[0], c[1]
    return np.array([x, y, r])


def _ring(grey, start, arcs, stray, radii, band):
    """The circle near `start` with the clearest step from dark inside to light outside, on every one of the arcs."""

    def score(p, blur):
        r = p[2]
        if not radii[0] <= r <= radii[1] or np.hypot(*(p[:2] - start[:2])) > stray:
            return -99.0
        out = []
        for a in arcs:
            at = lambda q: map_coordinates(blur, [p[1] - q * np.sin(a), p[0] + q * np.cos(a)], order=1, mode="nearest")
            out.append(np.median(at(r * (1 + band)) - at(r * (1 - band))))
        return min(out)

    p, best = start, -99.0
    for sigma, span in ((2.5, 1.0), (1.0, 0.12)):
        g = cv2.GaussianBlur(grey, (0, 0), sigma)
        lo, hi = max(radii[0], p[2] * (1 - span)), min(radii[1], p[2] * (1 + span))
        far = stray if span == 1.0 else 0.15 * stray
        tries = [np.array([p[0] + dx, p[1] + dy, r]) for r in np.linspace(lo, hi, 60) for dx in np.linspace(-far, far, 7) for dy in np.linspace(-far, far, 7)]
        p = max(tries, key=lambda q: score(q, g))
        best, h = score(p, g), far / 3 + 0.5
        while h > 0.1:
            q = max((p + d * h * np.eye(3)[k] for k in range(3) for d in (-1, 1)), key=lambda q: score(q, g))
            if score(q, g) > best:
                p, best = q, score(q, g)
            else:
                h /= 2
    return p


def beside_white(lens, eyes: list) -> tuple[np.ndarray, np.ndarray, float]:
    """The iris in the resting portrait, both eyes: at places from the pupil to the rim, how much light it sends back in each colour beside the white of the same eye. A lamp
    right before a close-up makes an iris more colourful and its rim and collar stronger than anybody ever sees them, so the close-up gives the pattern and this the colours.
    And how wide the pupils stand there, in millimetres."""
    light, k = film.scene(linear(cv2.GaussianBlur(lens.image, (0, 0), 0.05 * lens.per_mm) / 255)), lens.per_mm
    rho, all_, wide = np.linspace(0.06, 0.94, 23), [], []
    for eye in eyes:
        x, y = lens(eye.gaze * LIMBUS * eye.size / 1000 + eye.centre) + lens.shift
        R = IRIS * eye.size * k
        look = lambda a, q: np.stack([map_coordinates(light[..., c], [y + q * R * np.sin(a), x + q * R * np.cos(a)], order=1, mode="nearest") for c in range(3)], -1)
        around, edge = np.radians(np.r_[np.arange(-18, 199, 1.5)]), pupil_of(light @ LUM, x, y, R)
        wide.append(2 * IRIS * edge)
        a, q = np.meshgrid(np.radians(np.r_[np.arange(-10, 22), np.arange(158, 190)]), np.linspace(1.14, 1.34, 24), indexing="ij")
        s = look(a, q).reshape(-1, 3)
        y_ = s @ LUM
        white = np.median(s[(y_ > np.percentile(y_, 40)) & (y_ < np.percentile(y_, 88))], 0)
        rings = []
        for r in rho:
            s = look(around, np.full(len(around), edge + (1 - edge) * r))[np.abs(np.sin(around)) < (0.6 if r > 0.6 else 1.1)]
            rings.append(np.median(s[s @ LUM < np.percentile(s @ LUM, 85)], 0))  # without the picture of the window
        all_.append(np.log(np.array(rings) / white))
    return rho, np.exp(np.mean(all_, 0)), float(np.mean(wide))


def pupil_of(light: np.ndarray, x: float, y: float, R: float) -> float:
    """How far the pupil reaches in an iris of radius R around x, y, as a share of R: where the light is halfway from the black to the iris beside it."""
    around, q = np.radians(np.arange(-18, 199, 1.5)), np.linspace(0.05, 0.6, 56)
    A, Q = np.meshgrid(around, q, indexing="ij")
    dark = np.median(map_coordinates(light, [y + Q * R * np.sin(A), x + Q * R * np.cos(A)], order=1, mode="nearest"), 0)
    return float(np.interp(0.5 * (dark[:6].mean() + dark[35:45].mean()), np.maximum.accumulate(dark), q))


def measure(path: Path, portrait: tuple[np.ndarray, np.ndarray, float] | None = None, log=print) -> dict:
    rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1]
    pupil, iris = circles(rgb)
    lin = film.scene(linear(rgb.astype(np.float32) / 255))  # amounts of light: a photograph shows dark things darker and more colourful than they are
    lum = lin @ [0.2126, 0.7152, 0.0722]
    pick = lambda im, a, r, c: np.stack([cv2.remap(im[..., k].astype(np.float32), (c[0] + r * np.cos(a)).astype(np.float32), (c[1] + r * np.sin(a)).astype(np.float32), cv2.INTER_LINEAR) for k in range(3)], -1)
    # The white beside the iris, brightest part that is not a highlight.
    a, q = np.meshgrid(np.radians(np.r_[np.arange(-14, 26), np.arange(154, 194)]), np.linspace(1.14, 1.34, 24), indexing="ij")
    s = pick(lin, a, q * iris[2], iris).reshape(-1, 3)
    y = s @ [0.2126, 0.7152, 0.0722]
    dull = (s.max(1) - s.min(1)) / np.maximum(y, 1e-4)  # skin and veins are redder than the white itself
    bright = (y > np.percentile(y, 40)) & (y < np.percentile(y, 88))
    keep = bright & (dull < np.percentile(dull[bright], 45))
    white = np.median(s[keep], 0)
    # Colour from pupil to rim. Pupil and rim are not quite concentric, so the centre moves with the radius. Only the lower two thirds: lids shade the rest.
    a = np.radians(np.arange(-30, 211, 0.5))
    rho = np.linspace(0, 0.92, RINGS)  # the last bit is veiled by the white, which is drawn separately
    A, P = np.meshgrid(a, rho)
    cx, cy, r = (pupil[k] + (iris[k] - pupil[k]) * P for k in range(3))
    r = pupil[2] * 1.03 + (iris[2] - pupil[2] * 1.03) * P
    got = np.stack([cv2.remap(lin[..., k].astype(np.float32), (cx + r * np.cos(A)).astype(np.float32), (cy + r * np.sin(A)).astype(np.float32), cv2.INTER_LINEAR) for k in range(3)], -1)
    y = got @ [0.2126, 0.7152, 0.0722]
    fibre, gap = np.zeros((RINGS, 3)), np.zeros((RINGS, 3))
    for i in range(RINGS):
        side = abs(np.sin(a)) < (0.55 if rho[i] > 0.6 else 1.1)  # further out only beside the pupil: the lower lid covers the rest
        glint = side & (y[i] < min(np.percentile(y[i][side], 97), 2.2 * np.median(y[i][side])))
        lo, hi = np.percentile(y[i][glint], [14, 82])
        fibre[i] = got[i][glint & (y[i] > hi)].mean(0)
        gap[i] = got[i][glint & (y[i] < lo)].mean(0)
    hue = white / white.mean()
    own = WHITE * (1 + 0.5 * (hue / (WHITE / WHITE.mean()) - 1))
    scale = THROUGH * WHITE.mean() / white.mean() * (own / own.mean() / hue) ** 0.25  # so that iris and white stand to each other as in the picture, seen in the same light
    if portrait is not None:
        there = HALF * np.stack([np.interp(rho, portrait[0], gaussian_filter1d(portrait[1], 0.8, axis=0)[:, c]) for c in range(3)], 1) * own * SHOWN
        off = np.log(there / np.maximum(np.sqrt(fibre * gap) * scale, 1e-4))  # the page draws the middle between fibres and gaps where a pattern is even
        scale = scale * np.exp(np.clip(gaussian_filter1d(off, 1.5, axis=0), -1.2, 1.2))
        log(f"[irises] the portrait changes the close-up's colours by {np.round(np.exp(off[[4, 14, 26, 38, 46]]), 2).tolist()} from the pupil to the rim; there the pupils stand {portrait[2]:.2f} mm wide")
    fibre, gap = (gaussian_filter1d(np.clip(c * scale, 0.002, 0.7), 0.8, axis=0) for c in (fibre, gap))
    out = {
        "picture": path.name, "pupil_mm": round(float(2 * IRIS * pupil[2] / iris[2]) if portrait is None else portrait[2], 2), "white": np.round(own, 4).tolist(),
        "fibre": np.round(fibre, 4).tolist(), "gap": np.round(gap, 4).tolist(),
    }
    log(f"[irises] {path.name}: iris {2 * iris[2]:.0f} pixels wide, pupil {out['pupil_mm']:.1f} mm, white {np.round(own, 2).tolist()}, fibres at mid iris {np.round(fibre[RINGS // 2], 3).tolist()}, gaps {np.round(gap[RINGS // 2], 3).tolist()}")
    return out


# ---------------------------------------------------------------- the pattern of an iris

LEAST = 70  # pixels that an iris is wide, in a picture its pattern can be read from
SPREAD = 2.4, 1.6  # what the texture holds from black to white: brightness against the mean of its ring, and red and blue against green, as logarithms


def _unrolled(light: np.ndarray, pupil, iris) -> np.ndarray:
    """An iris as a sheet: from the pupil outward, and around it from the side of the temple of a left eye over the top. The last bit is veiled by the white, which is drawn separately."""
    H, W = TALL // 2, WIDE
    rho, a = (np.arange(H)[:, None] + 0.5) / H * 0.92, (np.arange(W)[None] + 0.5) / W * 2 * np.pi
    x, y = (pupil[k] + (iris[k] - pupil[k]) * rho for k in range(2))
    r = pupil[2] * 1.03 + (iris[2] - pupil[2] * 1.03) * rho
    return np.stack([cv2.remap(light[..., k].astype(np.float32), (x + r * np.cos(a)).astype(np.float32), (y - r * np.sin(a)).astype(np.float32), cv2.INTER_LINEAR) for k in range(light.shape[2])], -1)


def _freed(sheet: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Brightness, red and blue against the mean of each ring, as logarithms. The slow change of brightness around the eye is the lamp's and the lid's, not the iris's."""
    H, W = seen.shape
    y = np.log(np.maximum(sheet @ LUM, 1e-4))
    out = np.stack([y, np.log(np.maximum(sheet[..., 0], 1e-4) / np.maximum(sheet[..., 1], 1e-4)), np.log(np.maximum(sheet[..., 2], 1e-4) / np.maximum(sheet[..., 1], 1e-4))], -1)
    for c in range(3):
        ring = np.array([np.median(out[i, seen[i], c]) if seen[i].sum() > 40 else np.nan for i in range(H)])
        ok = np.isfinite(ring)
        out[..., c] -= gaussian_filter1d(np.interp(np.arange(H), np.flatnonzero(ok), ring[ok]), 2.0)[:, None]
    a = (np.arange(W) + 0.5) / W * 2 * np.pi
    slow = np.stack([np.ones(W), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], 1)
    fit = np.zeros((H, 5))
    for i in range(H):
        if seen[i].sum() > 40:
            fit[i] = np.linalg.lstsq(np.r_[slow[seen[i]], 6 * np.eye(5)], np.r_[np.clip(out[i, seen[i], 0], -0.5, 0.5), np.zeros(5)], rcond=None)[0]
    out[..., 0] -= gaussian_filter1d(fit, 14, axis=0) @ slow.T
    return out * seen[..., None]


def _bands(a: np.ndarray, seen: np.ndarray, sizes, middle: float) -> list[np.ndarray]:
    """What a sheet holds between sizes in mm, where it is seen. `middle` is the radius in mm at which its width counts."""
    H, W = seen.shape
    around, out_ = W / (2 * np.pi * middle), H / (0.92 * (IRIS - 1.6))
    soft = lambda s: gaussian_filter(a * seen, (s * out_, s * around), mode=("nearest", "wrap")) / np.maximum(gaussian_filter(seen * 1.0, (s * out_, s * around), mode=("nearest", "wrap")), 0.05)
    steps = [soft(s) for s in sizes]
    return [p - q for p, q in zip(steps, steps[1:])] + [steps[-1]]


def eye_of(cast: Path) -> np.ndarray | None:
    """Her left eye cut from a picture of her head, as large as a close-up shows it; None where its iris is less than LEAST pixels wide."""
    from .portrait import pupils

    rgb = cv2.imread(str(cast), cv2.IMREAD_COLOR)[..., ::-1]
    found = pupils(np.ascontiguousarray(rgb))
    if found is None:
        return None
    right, left = (np.array(p) * [rgb.shape[1], rgb.shape[0]] for p in found)
    wide = 2 * IRIS / 63.0 * np.linalg.norm(left - right)  # pupils are some 63 mm apart, which is near enough to cut by
    if wide < LEAST:
        return None
    x, y, h = *np.rint(left).astype(int), round(1.5 * wide)
    return cv2.resize(rgb[max(0, y - h) : y + h, max(0, x - h) : x + h], None, fx=340 / wide, fy=340 / wide, interpolation=cv2.INTER_LANCZOS4)


def own_pattern(path: Path | np.ndarray, lens, eyes: list, log=print) -> np.ndarray | None:
    """Around by outward: brightness, height, red and blue of this person's iris, from a picture of one eye, standing out as much as they do in the resting portrait; without one (no eyes), as they
    do in the picture itself."""
    rgb, path = (path, Path("the casting picture")) if isinstance(path, np.ndarray) else (cv2.imread(str(path), cv2.IMREAD_COLOR)[..., ::-1], path)
    pupil, iris = circles(rgb)
    light = film.scene(linear(cv2.GaussianBlur(rgb, (0, 0), 0.0012 * iris[2]).astype(np.float32) / 255))
    H, W = TALL // 2, WIDE
    up = np.sin((np.arange(W)[None] + 0.5) / W * 2 * np.pi) * (pupil[2] * 1.03 + (iris[2] - pupil[2] * 1.03) * (np.arange(H)[:, None] + 0.5) / H * 0.92) / iris[2]

    def shows(light, pupil, iris):
        """What is iris, and neither the picture of the lamp nor a lid nor the shade right under one."""
        y, (X, Y) = light @ LUM, np.meshgrid(np.arange(light.shape[1]), np.arange(light.shape[0]))
        disc = np.hypot(X - iris[0], Y - iris[1]) < 0.96 * iris[2]
        below = disc & (Y > pupil[1]) & (Y < iris[1] + 0.8 * iris[2]) & (np.hypot(X - pupil[0], Y - pupil[1]) > 1.2 * pupil[2])
        bright = (cv2.GaussianBlur(y.astype(np.float32), (0, 0), 0.006 * iris[2]) > 2.1 * np.median(y[below])) & disc
        # The mirrored lashes cut the picture of the lamp in pieces: what lies close together is one lamp.
        disc_ = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(n * iris[2]) | 1,) * 2)
        n, lab = cv2.connectedComponents(cv2.dilate(bright.astype(np.uint8), disc_(0.14)))
        lamp = np.zeros(y.shape, np.uint8)
        for i in range(1, n):
            points = np.argwhere((lab == i) & bright)[:, ::-1].astype(np.int32)
            if len(points) > 0.0006 * iris[2] ** 2:
                cv2.fillConvexPoly(lamp, cv2.convexHull(points), 1)
        lamp = cv2.dilate(lamp, disc_(0.09))
        sheet = _unrolled(np.stack([1.0 - lamp, y], -1), pupil, iris)
        seen = (sheet[..., 0] > 0.99) & (up < 0.34)
        # Down there the iris ends at the lower lid with its wet line, which are both brighter than its rim.
        soft = gaussian_filter(sheet[..., 1], (2, 6), mode=("nearest", "wrap"))
        ring = np.median(np.where((up < 0.2) & (up > -0.6), soft, np.nan)[:, ~np.isnan(np.where((up < 0.2) & (up > -0.6), soft, np.nan)).any(0)], 1)
        low = np.maximum.accumulate((up < -0.5) & (soft > 1.45 * ring[:, None]), 0)
        near = cv2.dilate(low.astype(np.uint8), np.ones((int(0.16 * H) | 1, int(0.05 * W) | 1), np.uint8)) > 0
        return seen & ~near

    seen = shows(light, pupil, iris)
    share = float(seen.mean())
    if share < 0.35:
        log(f"[irises] only {share:.0%} of the iris can be read in {path.name}, so its fibres are drawn instead")
        return None
    own = _freed(_unrolled(light, pupil, iris), seen)

    # ---- how much stands out: like the portrait, where a lamp right before the eye does not make more of it than there is
    k, sizes, gains = lens.per_mm if eyes else 0, (0.07, 0.22, 0.9), [] if eyes else [np.ones((3, 3))]
    there = film.scene(linear(lens.image.astype(np.float32) / 255)) if eyes else None
    for eye in eyes:
        x, y = lens(eye.gaze * LIMBUS * eye.size / 1000 + eye.centre) + lens.shift - 0.5
        R = IRIS * eye.size * k
        p = pupil_of(there @ LUM, x, y, R) * R
        a, b = np.array([x, y, p]), np.array([x, y, R])
        s = shows(there, a, b)
        sheet = _unrolled(there, a, b)
        if eye.side == "right":
            sheet, s = sheet[:, (W // 2 - 1 - np.arange(W)) % W], s[:, (W // 2 - 1 - np.arange(W)) % W]
        there_, both = _freed(sheet, s), s & seen
        blur = 0.45 / k  # the close-up as softly as the portrait shows it
        ring = slice(int(0.12 * H), int(0.85 * H))
        std = lambda v: float(np.std(v[ring][both[ring]]))
        row = []
        for c in range(3):
            soft = gaussian_filter(own[..., c], (blur * H / (0.92 * (IRIS - 1.6)), blur * W / (2 * np.pi * 4)), mode=("nearest", "wrap"))
            row.append([std(p_) / max(std(q_), 1e-3) for p_, q_ in zip(_bands(there_[..., c], s, sizes, 4.0), _bands(soft, seen, sizes, 4.0))])
        gains.append(row)
    gain = np.clip(np.exp(np.mean(np.log(gains), 0)), 0.3, 1.5)
    gain[1:] *= 0.9 if eyes else 1
    gain[1:, 2] = np.minimum(gain[1:, 2], 0.7)  # sky above and cheek below colour a real eye broadly as well
    gain[0, 0] *= 0.8  # the page lights the relief of the fibres as well, which does its share
    log(f"[irises] {share:.0%} of the iris read in {path.name}; in the portrait its fibres, patches and broad fields stand out {gain[0].round(2).tolist()} times as much, their colours {gain[1:].round(2).tolist()} times")
    for c in range(3):
        fine, patch, broad = _bands(own[..., c], seen, (0.0001, 0.22, 0.9), 4.0)
        own[..., c] = (gain[c, 0] * fine + gain[c, 1] * patch + gain[c, 2] * broad) * seen

    # ---- what lids, lashes and lamp hide, from the same place below, or on the other side
    j = np.arange(W)
    weight = seen * np.clip(gaussian_filter(seen * 1.0, (4, 26), mode=("nearest", "wrap")) * 2 - 1, 0, 1)
    full, left = np.zeros_like(own), np.ones((H, W))
    for of in (j, (W - 1 - j) % W, (W // 2 - 1 - j) % W, (j + W // 2) % W, (j + W // 5) % W, (j - W // 5) % W, (j + W // 3) % W, (j - W // 3) % W):
        w = left * weight[:, of]
        full += w[..., None] * own[:, of]
        left -= w
    full /= np.maximum(1 - left, 0.3)[..., None]

    fine, _ = _bands(full[..., 0], np.ones((H, W)), (0.05, 0.5), 4.0)
    height = np.clip(0.55 + 0.15 * fine / fine.std(), 0, 1)  # bright fibres stand up, dark pits lie deep
    return np.stack([0.5 + full[..., 0] / SPREAD[0], height, 0.5 + full[..., 1] / SPREAD[1], 0.5 + full[..., 2] / SPREAD[1]], -1)


def _lines(shape, lines, scale=1.0):
    """Soft lines drawn with their own width and strength, around the seam as well. Each is (x, y, width, strength) arrays."""
    h, w = shape
    out = np.zeros((h, w), np.float32)
    for x, y, width, strength in lines:
        layer_pts = np.stack([x, y], -1)
        for shift in (-w, 0, w):
            p = layer_pts + [shift, 0]
            if p[:, 0].max() < 0 or p[:, 0].min() > w:
                continue
            q = np.round(p * 16).astype(np.int32)
            for i in range(len(q) - 1):
                cv2.line(out, tuple(q[i].tolist()), tuple(q[i + 1].tolist()), float(strength[i]), max(1, int(round(width[i] * scale))), cv2.LINE_AA, 4)
    return out


def _wander(rng, n, count, smooth):
    v = gaussian_filter1d(rng.standard_normal((count, n + 8 * smooth)), smooth, axis=1)[:, 4 * smooth : 4 * smooth + n]
    return v / v.std()


def pattern(seed: int) -> np.ndarray:
    """Around by outward: bright fibre, height, where colour strays along a fibre, depth of the pits; each 0..1."""
    rng = np.random.default_rng(seed)
    W, H = WIDE, TALL
    turn = np.arange(W) / W * 2 * np.pi
    ring = lambda waves, amp: sum(amp / k**0.8 * np.cos(k * turn + rng.uniform(0, 6.28)) for k in waves)
    collar = 0.30 + ring(range(3, 9), 0.020) + ring(range(14, 46, 3), 0.030)  # the zigzag ring where inner and outer fibres meet
    at = lambda x: np.interp(np.mod(x, W), np.arange(W + 1), np.r_[collar, collar[0]])
    n = 56
    s = np.linspace(0, 1, n)

    # Pits: the outer ones just beyond the collar are the large ones. Fibres go round them.
    pits = []
    for count, lo, hi, wide, tall in ((int(rng.integers(12, 18)), 0.06, 0.26, 0.036, 0.13), (int(rng.integers(26, 38)), 0.10, 0.52, 0.022, 0.09), (int(rng.integers(8, 12)), -0.20, -0.08, 0.030, 0.07)):
        for _ in range(count):
            a = rng.uniform(0, W)
            pits.append((a, at(a) + rng.uniform(lo, hi), wide * rng.uniform(0.4, 1.35) * W / 6.28, tall * rng.uniform(0.5, 1.6)))
    pits = np.array(pits)

    def push(x, y):
        for a, r, w, h in pits:
            dx = np.mod(x - a + W / 2, W) - W / 2
            f = np.exp(-((dx / (1.1 * w)) ** 2) - ((y - r) / h) ** 2)
            x = x + np.sign(dx) * f * w * 0.75
        return x

    layers = []
    for count, width, bend, bright, fine in ((190, 9.0, 13, (0.35, 0.8), 6), (330, 5.0, 10, (0.35, 0.95), 5), (520, 2.6, 8, (0.3, 1.0), 4)):
        lines = []
        base = (np.arange(count) + rng.uniform(-0.45, 0.45, count)) / count * W
        way = _wander(rng, n, count, fine + 4) * bend
        lean = rng.normal(0, 12, count)
        for i in range(count):
            y0, y1 = at(base[i]) * rng.choice([rng.uniform(0.05, 0.4), rng.uniform(0.6, 1.25)]), 1.02  # half of them start inside the zigzag ring
            if rng.random() < 0.35:
                y1 = y0 + (y1 - y0) * rng.uniform(0.35, 0.95)
            y = y0 + (y1 - y0) * s
            x = push(base[i] + way[i] * (0.25 + 0.75 * s) + lean[i] * s, y)
            b = rng.uniform(*bright) * (0.55 + 0.45 * np.sin(np.pi * np.clip(s * 1.05, 0, 1)) ** 0.5)
            lines.append((x, y * H, width * rng.uniform(0.6, 1.3) * (1.1 - 0.45 * s), b))
        layers.append(_lines((H, W), lines))
    inner = []
    for i in range(300):  # inside the collar: short, straight, close together
        x = (i + rng.uniform(-0.4, 0.4)) / 300 * W
        y = np.linspace(0.015, at(x) * rng.uniform(0.6, 1.5), 14)
        inner.append((x + np.cumsum(rng.normal(0, 0.9, 14)), y * H, np.full(14, 5 * rng.uniform(0.5, 1.2)), np.full(14, rng.uniform(0.35, 0.95))))
    inner = _lines((H, W), inner)

    soft = lambda a, sy, sx: gaussian_filter(a, (sy, sx), mode=("nearest", "wrap"))
    rho = (np.arange(H) + 0.5) / H
    out_ = 0.35 + 0.65 / (1 + np.exp(-(rho[:, None] - collar[None]) / 0.05))
    fibre = np.maximum.reduce([soft(layers[0], 2, 2.2) * 0.8, soft(layers[1], 1.2, 1.4) * 0.95, soft(layers[2], 0.8, 0.8)]) * out_
    fibre = np.maximum(fibre, soft(inner, 1.2, 1.2) * np.minimum(1, 1.6 * (1 - out_)) * 0.95)
    zig = np.exp(-(((rho[:, None] - collar[None]) / 0.05) ** 2)) * np.clip(0.55 + ring(range(2, 11), 0.55), 0.1, 1.2)
    fibre = np.clip(fibre + 0.10 * zig * (0.6 + 0.4 * soft(rng.standard_normal((H, W)), 4, 9) * 20), 0, 1.2)

    hole = np.zeros((H, W))
    x = np.arange(W)
    for a, r, w, h in pits:
        dx = (np.mod(x - a + W / 2, W) - W / 2) / w
        d = np.abs(dx)[None] ** 1.7 + (np.abs(rho - r) / h)[:, None] ** 1.7
        hole = np.maximum(hole, np.clip(1.25 - d, 0, 1) ** 1.5 * rng.uniform(0.2, 0.9))
    hole = soft(hole, 5, 4)
    fibre *= 1 - 0.55 * hole

    furrow = np.zeros((H, W))  # folds that appear when the pupil opens: broken circles in the outer half
    for r in np.sort(rng.uniform(0.50, 0.82, 4)):
        line = r + ring(range(2, 7), 0.008)
        part = np.clip(ring(range(1, 5), 0.8) + 0.4, 0, 1)
        furrow = np.maximum(furrow, np.exp(-(((rho[:, None] - line[None]) / 0.018) ** 2)) * part[None])

    height = 0.42 * soft(fibre, 2, 2.5) + 0.20 * zig + 0.20 * np.exp(-((rho / 0.045) ** 2))[:, None] - 0.45 * hole - 0.05 * furrow - 0.10 * rho[:, None]
    height = (height - height.min()) / np.ptp(height)
    # Colour from near the pupil runs outward along single fibres, further along some than others.
    even = lambda a: a / a.std(1, keepdims=True)
    stray = 0.5 + 0.5 * np.tanh(0.9 * even(soft(rng.standard_normal((H, W)), 60, 7)) + 0.5 * even(soft(rng.standard_normal((H, W)), 90, 60)))
    levels = np.sort(fibre.ravel())
    fibre = np.interp(fibre, levels[:: len(levels) // 512], np.linspace(0, 1, len(levels[:: len(levels) // 512])))  # evenly spread, so the measured colours keep their share
    return np.stack([np.clip(fibre, 0, 1), height, stray, np.clip(hole + 0.16 * furrow, 0, 1)], -1)


# ---------------------------------------------------------------- the white


def white(seed: int = 5) -> np.ndarray:
    """Fine veins, deeper blurred ones, uneven colour and the tiny relief of the membrane over it; x runs from the inner corner (left) to the outer."""
    rng = np.random.default_rng(seed)
    N = 4096
    per = N / 2 / FIELD
    fine, deep = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    todo = []
    for side, count in ((np.pi, 11), (0, 9)):  # most enter from the two corners
        for a in side + rng.normal(0, 0.42, count):
            todo.append((17.6 * np.cos(a), 17.6 * np.sin(a), rng.uniform(0.07, 0.15), 0, rng.random() < 0.6))
    for a in rng.uniform(0, 2 * np.pi, 14):
        todo.append((17.6 * np.cos(a), 17.6 * np.sin(a), rng.uniform(0.05, 0.10), 0, rng.random() < 0.35))
    drawn = 0
    while todo and drawn < 900:
        x, y, w, level, top = todo.pop()
        drawn += 1
        stop, bend, way = rng.uniform(6.3, 9.5) if level < 3 else rng.uniform(6.5, 12), 0.0, None
        length = 0
        far = rng.uniform(2, 14) if level else 99
        while length < far:
            r = np.hypot(x, y)
            if r < stop or r > 18.2:
                break
            aim = np.arctan2(-y, -x)
            bend = 0.90 * bend + rng.normal(0, 0.20)
            if level:
                aim += way_off
            way = aim + 0.9 * np.tanh(bend)
            step = 0.11
            nx, ny = x + step * np.cos(way), y + step * np.sin(way)
            fade = np.clip((r - stop) / 1.8, 0, 1) * (np.clip((far - length) / 1.5, 0, 1) if level else 1)
            p, q = ((np.array([x, y]) + FIELD) * per * 16).round().astype(int), ((np.array([nx, ny]) + FIELD) * per * 16).round().astype(int)
            cv2.line(fine if top else deep, tuple(p.tolist()), tuple(q.tolist()), float(np.clip(0.25 + 5.0 * w, 0, 1) * (0.25 + 0.75 * fade)), max(1, int(round(w * per))), cv2.LINE_AA, 4)
            x, y, length = nx, ny, length + step
            w *= 0.9985
            if rng.random() < 0.016 and w > 0.024 and level < 4:  # what flows in flows out: the cubes of the widths add up
                part = rng.uniform(0.25, 0.75)
                a, b = w * part ** (1 / 3), w * (1 - part) ** (1 / 3)
                way_off = rng.choice([-1, 1]) * rng.uniform(0.35, 1.1)
                todo.append((x, y, min(a, b), level + 1, top))
                w = max(a, b)
        way_off = rng.uniform(-0.9, 0.9)
    small = lambda a: cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA)
    f = small(cv2.GaussianBlur(fine, (0, 0), 1.0)) + 0.45 * small(cv2.GaussianBlur(deep, (0, 0), 5))
    d = small(cv2.GaussianBlur(deep, (0, 0), 14)) + 0.5 * small(cv2.GaussianBlur(fine, (0, 0), 22))
    cloud = sum(gaussian_filter(rng.standard_normal((1024, 1024)), s, mode="wrap") * s * a for s, a in ((90, 1.0), (34, 0.6), (12, 0.25)))
    cloud = 0.5 + 0.18 * cloud / cloud.std()
    bump = sum(gaussian_filter(rng.standard_normal((1024, 1024)), s, mode="wrap") * s * a for s, a in ((14, 1.0), (5, 0.5), (2, 0.25)))
    bump = 0.5 + 0.16 * bump / bump.std()
    return np.clip(np.stack([f / np.percentile(f, 99.7), d / np.percentile(d, 99.7) * 0.9, cloud, bump], -1), 0, 1)


# ---------------------------------------------------------------- light behind the cornea


def _refract(d, n, ratio):
    c = -(d * n).sum(-1, keepdims=True)
    k = 1 - ratio**2 * (1 - c * c)
    return ratio * d + (ratio * c - np.sqrt(np.maximum(k, 0))) * n


def focus() -> np.ndarray:
    """How bright each place of the iris is for light from the side, against a flat surface facing it: the cornea is a lens and throws a bright patch opposite the lamp."""
    nx, ny, nt = LIGHT
    out = np.zeros((nt, ny, nx))
    from .eyelids import bulge

    g = np.linspace(-13, 13, 1000)
    X, Y = np.meshgrid(g, g)
    cell = (g[1] - g[0]) ** 2
    pixel = (2 * 6.2 / nx) ** 2
    for i in range(nt):
        t = i / (nt - 1) * np.radians(105)
        l = np.array([np.sin(t), 0, np.cos(t)])  # toward the lamp
        u = np.array([np.cos(t), 0, -np.sin(t)])
        o = X[..., None] * u + Y[..., None] * np.array([0, 1.0, 0]) + 30 * l
        o = o.reshape(-1, 3)
        s = np.full(len(o), 30.0 - 12.7)
        for _ in range(30):  # walk down each ray to the front of the eye
            p = o - s[:, None] * l
            r = np.linalg.norm(p, axis=1)
            th = np.arccos(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1, 1))
            s = s + 0.8 * (r - BALL - bulge(th))
        p = o - s[:, None] * l
        r = np.linalg.norm(p, axis=1)
        th = np.arccos(np.clip(p[:, 2] / np.maximum(r, 1e-9), -1, 1))
        ok = (np.abs(r - BALL - bulge(th)) < 0.02) & (th < np.arcsin(6.05 / BALL))
        p, th = p[ok], th[ok]
        e = 1e-3
        slope = (bulge(th + e) - bulge(np.abs(th - e))) / (2 * e) / (BALL + bulge(th))
        d = p / np.linalg.norm(p, axis=1)[:, None]
        away = (d * np.cos(th)[:, None] - [0, 0, 1]) / np.maximum(np.sin(th), 1e-6)[:, None]
        n = d - slope[:, None] * away
        n /= np.linalg.norm(n, axis=1)[:, None]
        cos = np.clip(n @ l, 0, 1)
        front = cos > 0.02
        p, n, cos = p[front], n[front], cos[front]
        T = _refract(np.tile(-l, (len(p), 1)), n, 1 / 1.336)
        hit = p + T * ((p[:, 2] - 9.35) / np.maximum(-T[:, 2], 1e-3))[:, None]
        through = 1 - (0.021 + 0.979 * (1 - cos) ** 5)
        inside = (np.abs(hit[:, :2]) < 6.2).all(1) & (T[:, 2] < -0.02)
        ix, iy = (((hit[inside, k] + 6.2) / 12.4) * (nx, ny)[k] for k in range(2))
        h, _, _ = np.histogram2d(iy, ix, bins=(ny, nx), range=((0, ny), (0, nx)), weights=through[inside] * cell / pixel)
        out[i] = gaussian_filter(h, 0.7, mode="nearest")
    return out


# ---------------------------------------------------------------- files


def save(path: Path, a: np.ndarray, quality: int):
    """The channels of a pattern as grey pictures one below the other. Next to colour, a picture file would blur them into each other."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.round(np.clip(np.concatenate(list(np.moveaxis(a, -1, 0))), 0, 1) * 255).astype(np.uint8)).save(path, quality=quality, method=6)


def as_cast(name: str, cast: Path, log=print, pupil: float | None = None) -> bool:
    """The pattern of her irises, and how wide the pupils stand, as in the picture she was cast by, laid into the files that are there. Whenever an eye is drawn again it gets other fibres, and the larger
    picture is often the softer one: with the close-up's pattern her irises were flat, and a pupil too small was made up for by a dark ring around it. settle_face.py then sets the colours ring by ring.
    pupil: how wide it is beside the iris, where both eyes of the picture have been read together."""
    eye = eye_of(cast)
    a = own_pattern(eye, None, (), log) if eye is not None else None
    if a is None:
        log(f"[irises] {cast.name} does not show an iris well enough: the close-up's pattern stays")
        return False
    _, iris = circles(eye)
    about = json.loads((HOME / name / "iris.json").read_text())
    hole, sure = pupil_circle(cv2.cvtColor(eye, cv2.COLOR_RGB2GRAY), *iris)
    wide = 2 * IRIS * (pupil if pupil else hole[2] / iris[2] if sure > 0.3 else pupil_of(film.scene(linear(eye.astype(np.float32) / 255)) @ LUM, *iris))
    log(f"[irises] pattern and pupils as in {cast.name}: the pupils stand {wide:.2f} mm wide, {about['pupil_mm']:.2f} until now")
    mean = np.round(np.sqrt(np.array(about["fibre"]) * about["gap"]), 4).tolist()
    about |= {"pupil_mm": round(wide, 2), "own": list(SPREAD), "fibre": mean, "gap": mean, "pattern": cast.name, "size": [a.shape[1], a.shape[0]]}
    save(HOME / name / "iris.webp", a, 88)
    (HOME / name / "iris.json").write_text(json.dumps(about))
    return True


def build(name: str, picture: Path, lens=None, eyes: list = (), drawn: bool = False, log=print):
    portrait = beside_white(lens, eyes) if lens is not None else None
    own, seed = measure(picture, portrait, log), zlib.crc32(name.encode())
    a = own_pattern(picture, lens, eyes, log) if lens is not None and not drawn else None
    if a is not None:
        mean = np.round(np.sqrt(np.array(own["fibre"]) * own["gap"]), 4).tolist()  # the pattern says itself what is brighter and what darker
        own |= {"own": list(SPREAD), "fibre": mean, "gap": mean}
    else:
        a = pattern(seed)
        a = a.reshape(TALL // 2, 2, WIDE // 2, 2, 4).mean((1, 3))
    save(HOME / name / "iris.webp", a, 88)
    own |= {"amounts": True, "version": VERSION, "size": [a.shape[1], a.shape[0]], "seed": seed, "field": FIELD, "light": LIGHT}
    (HOME / name / "iris.json").write_text(json.dumps(own))
    if not (HOME / "white.webp").exists():
        save(HOME / "white.webp", white(), 86)
    if not (HOME / "light.bin").exists():
        (HOME / "light.bin").write_bytes(focus().astype(np.float16).tobytes())
    log(f"[irises] {name}: written to {HOME / name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", help="folder of the character under web/public/lab/eyes")
    ap.add_argument("--picture", type=Path, help="close-up of one open eye, sharp, in even light")
    ap.add_argument("--cast", type=Path, help="the picture she was cast by: its pattern and pupils take the place of the close-up's")
    a = ap.parse_args()
    if a.picture:
        build(a.name, a.picture)
    if a.cast:
        as_cast(a.name, a.cast)
