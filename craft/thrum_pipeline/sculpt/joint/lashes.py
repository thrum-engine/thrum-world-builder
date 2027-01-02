"""The lashes of one person, hair by hair, read off the portrait the lids were measured in. brow_hairs.py does the same for the brows.

At 13 pixels to a millimetre single lashes are dark strokes on the skin. In a sharp portrait each stroke is followed from the lid to its tip and lifted off the picture
into a hair that looks the same from there (strokes.py). In a coarser one thousands of lashes that could grow on the edge of the sculpted lid are tried, each a natural
shape, and those are kept that together draw the same strokes. So both eyes get their own, and the spikes and gaps are where the person has them.
What a picture cannot show comes from anatomy: how far a lash reaches toward the viewer, how many stand behind one stroke, and the short new ones between them.

The hairs are the hair study's strands (workspace/studies/hair/STRANDS.md); its page draws them, moves them with the wind and wets them. Where on the lids
each one stands is written beside the lids, because the lids are finer than the body the strands are tied to.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree

from . import film
from .eyelids import EDGE, IRIS, LIMBUS, TABLE, TAIL, Portrait, Socket, Strip, limbus, ramp, thick, unit
from .hair_face import Short, triangle_frame
from .hair_head import Head
from .strokes import STEP, drawn_wide, flat_picture, follow, trimmed

LUMA = np.array([0.25, 0.45, 0.30], np.float32)
VERSION = 2  # of lashes.json; the same number stands in web/lab/eyes.js

# Lengths along the hair in mm and which way it sets out, by place on the lid: 0 the outer corner, 1 the inner. Published averages are 8 to 12 mm above, 6 to 8 below.
LONG = {True: ([-0.1, 0.0, 0.10, 0.25, 0.40, 0.60, 0.75, 0.90], [6.4, 9.4, 13.6, 14.6, 13.2, 11.2, 8.0, 4.4]), False: ([0, 0.15, 0.40, 0.70, 0.90], [5.6, 6.9, 6.7, 5.2, 3.4])}
SPAN = {True: (-0.10, 0.84), False: (0.04, 0.78)}  # no lashes at the inner corner; the upper ones go on past the outer one, where the upper lid overlaps the lower, ever fewer of them
BEYOND = 0.2  # the line of the lashes runs on past the outer corner, over the skin, by this share of 30 mm: `tail` in eyelids.py
PER_MM = {True: 8.0, False: 6.0}  # hairs to a millimetre of lid
HIDES = {True: 0.90, False: 0.55}  # how much of the skin the darkest strokes hide at this size: above several hairs stand behind one another, below one or two
ROWS = {True: ([0.10, 0.45, 0.85, 1.25], [0.40, 0.32, 0.20, 0.08]), False: ([0.10, 0.45, 0.80], [0.55, 0.32, 0.13])}  # mm above the lash line, and shares
# Degrees over the horizon at the root and at the tip, by place on the lid, and how much single ones differ. Read in pictures of the far eye before a bright wall, where
# one sees them from the side: the upper ones leave the lid straight ahead and curl up, the outer ones hang down first and only level out.
RISE = {
    True: ([-0.10, 0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.90], [-54, -57, -57, -49, -34, -13, 1, 5], [34, 40, 45, 50, 55, 60, 62, 58]),
    False: ([-0.10, 0.90], [-34, -34], [-70, -70]),
}
SPREAD = (8, 13)
TEMPLE = 0.25, 0.55  # up to there on the lid, from the outer corner, all of a person's own way counts, and from there on none of it
RAISED, LENGTHS = (-10.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0), (0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2)
USUAL = 0.0, 0.0, 1.0, 1.0  # a person's own way: degrees higher at the root and at the tip, beside the temple; length there, and elsewhere
SPIKES = 0.5  # so many of the hairs behind a stroke lie against it and end where it ends, as one thicker line with a fine point; the others stand by themselves
HOODED = ([-0.10, 0.90], [-17, -17], [0, 0])  # under a fold that hangs over them they are pressed down
SLIMS = 0.84, 4.0  # a lash loses so much of its thickness on the way to its tip, and with this power of the way: it is nearly as thick as at its root for two thirds of it. short.js has the same
SLENDER = {True: 0.72, False: 0.62}  # of the width a stroke has in the picture. Few thick hairs hide as much of the lid as many fine ones do, but they look like false lashes
BEHIND = {True: 1.35, False: 0.6}  # hairs behind a stroke. With 1.9 and twice the undergrowth the edge of the lid was one dark band, and it looked painted on
UNDER = {True: 0.38, False: 0.3}  # short new hairs for each of the others
SAMPLES = 22
GAPS = 0.6  # nowhere on the lid stand fewer strokes than this share of the usual number
# Toward the outer corner the upper lashes part into single fine lines instead of standing together in points: up to so many to a millimetre, by place on the lid; how far
# apart they run in mm, on the average over their outer two thirds; how thick they are, against the others.
SINGLE = [0.24, 0.42], [4.6, 0.0], 0.36, 0.72
TRACED = 14  # pixels to a millimetre from which on single strokes are followed
A_MM = 4.5  # lashes to a millimetre of the lower lid, in two or three rows: 70 to 80 on a lid
ROW = 0.42, 0.35, 1.5  # mm between two strokes of the lower lid at least; the share of the usual darkness that makes one; and mm of lid that may stay without, if the picture shows none there
CROWD = 0.5, 1.2  # beside a stroke another one is worth so much less, and that within so many mm of its root


def linear(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def unfilm(shown: np.ndarray) -> np.ndarray:
    """How much light it was that a picture shows as this, on linear numbers: film.py. Which share of the light something keeps can only be told from that: a photograph shows
    half the light as a good deal less than half as bright."""
    return film.scene(np.maximum(shown, 1e-5)).astype(np.float32)


@dataclass
class Edge:
    """The line one lid's lashes grow from, as the page has it, and the ways from there. Places on it run from -BEYOND to 1; 0 is the outer corner."""

    t: np.ndarray
    p: np.ndarray  # mm from the eyeball's centre
    along: np.ndarray  # toward the inner corner
    out: np.ndarray  # out of the skin
    up: np.ndarray  # over the skin, away from the opening
    turned: np.ndarray  # 1 or -1: whether the page's third axis runs the same way as `up`

    @classmethod
    def of(cls, strip: Strip, upper: bool) -> "Edge":
        p = strip.open
        across = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        down = np.gradient(p, axis=1)
        n = unit(np.cross(across, down))
        n *= np.sign((n[:, EDGE + 2 : EDGE + 6] * unit(p[:, EDGE + 2 : EDGE + 6])).sum())
        c = np.flatnonzero(strip.cols.up == upper)
        c = c[np.argsort(strip.cols.t[c], kind="stable")]
        t = np.linspace(-BEYOND, 1, 64)
        lay = lambda a: np.stack([np.interp(t, strip.cols.t[c], a[c, k]) for k in range(3)], 1)
        line, out = lay(p[:, EDGE - 2]), unit(lay(n[:, EDGE - 2]))
        # Past the corner it goes on over the skin, as `grow` in lids.js has it.
        if upper and strip.tail:
            past, k = t < 0, np.array([q[:3] for q in strip.tail], int)
            w = np.array([q[3:] for q in strip.tail])[..., None]
            far = -np.r_[0, TAIL[: len(k)]] / 30
            for a, whole in ((line, p), (out, n)):
                there = np.r_[[np.array([np.interp(0.0, t, a[:, c_]) for c_ in range(3)])], (whole.reshape(-1, 3)[k] * w).sum(1)]
                a[past] = np.stack([np.interp(t[past], far[::-1], there[::-1, c_]) for c_ in range(3)], 1)
            out = unit(out)
        else:  # nothing grows there
            far, start = 30 * np.maximum(-t, 0)[:, None], np.array([np.interp([0, 0.07], strip.cols.t[c], p[c, EDGE - 2, k]) for k in range(3)]).T
            line = line - far * unit(start[1] - start[0]) - far**2 / 28 * out
        along = unit(np.gradient(line, axis=0))
        third = unit(np.cross(out, along))
        out = np.cross(along, third)
        beyond = lay(p[:, EDGE + 3]) - line
        s = np.sign((third * beyond).sum(1).sum())
        return cls(t, line, along, out, third * s, np.full(len(t), s))

    def at(self, t: np.ndarray, off: np.ndarray) -> tuple[np.ndarray, ...]:
        lay = lambda a: np.stack([np.interp(t, self.t, a[:, k]) for k in range(3)], 1)
        along, out, up = lay(self.along), lay(self.out), lay(self.up)
        return lay(self.p) + off[:, None] * unit(up), unit(along), unit(out), unit(up)

    @property
    def long(self) -> float:
        return float(np.linalg.norm(np.diff(self.p[self.t > 0], axis=0), axis=1).sum())


def opening_of(lens: Portrait, eye: Socket, origin: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """The open eye in a window of the portrait, as a mask, and the line of its upper edge in pixels, from the outer corner to the inner."""
    t = np.linspace(0, 1, TABLE)
    lam = eye.lam(t)
    px = lambda q: lens(q / 1000 + eye.centre) + lens.shift - origin
    line = lambda phi, h: px((lambda d: d * (eye.R + eye.height(d) + h)[:, None])(eye.from_polar(lam, phi)))
    top, low = line(eye.upper, thick(t)), line(eye.lower, 0.02 + 0 * t)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(np.r_[top, low[::-1]] * 16).astype(np.int32)], 1, shift=4)
    return mask, top


def tail_points(strip: Strip) -> np.ndarray:
    p = strip.open.reshape(-1, 3)
    return np.array([(p[q[:3]] * np.array(q[3:])[:, None]).sum(0) for q in strip.tail]).reshape(-1, 3)


@dataclass
class Shot:
    """A window of the portrait around one eye: how much of each pixel is hidden by hair."""

    origin: np.ndarray
    per_mm: float
    target: dict[bool, np.ndarray]  # for the upper and the lower lid: hair width laid down per area, for thin hairs that overlap at random
    care: np.ndarray  # where a hair drawn on nothing is wrong: not over the eye itself, which has dark lines of its own
    dark: float  # how dark the thickest hair is against skin, natural logarithm
    colour: np.ndarray  # of the hair, as a share of the skin beside it, in amounts of light
    skin: np.ndarray  # that skin
    fine: np.ndarray  # how much darker each place is than what lies half a millimetre beside it, natural logarithm

    @classmethod
    def of(cls, lens: Portrait, eye: Socket, hooded: bool, tint: np.ndarray | None, tail: np.ndarray | None = None) -> "Shot":
        """`tail` is where the line of the upper lashes runs on past the outer corner, mm from the eyeball's centre."""
        k = lens.per_mm
        px = lambda q: lens(np.atleast_2d(q) / 1000 + eye.centre) + lens.shift
        middle = px(eye.F * eye.R)[0]
        origin = np.floor(middle - np.array([27, 19]) * k).astype(int)
        size = (np.array([54, 34]) * k).astype(int)
        rgb = linear(lens.image[origin[1] : origin[1] + size[1], origin[0] : origin[0] + size[0]])
        log = np.log(unfilm(np.maximum(cv2.GaussianBlur(rgb, (0, 0), 0.4), 2e-3)))  # amounts of light: only those say how much of it a hair takes
        grey = log @ LUMA
        disc = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(round(mm * k)) | 1,) * 2)
        skin = lambda mm, soft: cv2.GaussianBlur(cv2.morphologyEx(grey, cv2.MORPH_CLOSE, disc(mm)), (0, 0), soft * k)
        fine = skin(1.0, 0.3) - grey
        # Where the lashes leave the lid they are a solid band, which only a wider view tells from skin.
        opening, top = opening_of(lens, eye, origin, grey.shape)
        t = np.linspace(0, 1, TABLE)
        out = cv2.distanceTransform(1 - opening, cv2.DIST_L2, 5) / k
        yy = np.mgrid[: grey.shape[0], : grey.shape[1]][0]
        past = (np.arange(grey.shape[1]) - top[0, 0]) * np.sign(top[0, 0] - top[-1, 0]) / k  # mm past the outer corner, where the last lashes of the upper lid droop before they rise
        if tail is not None and len(tail):
            top = np.r_[(px(tail) - origin)[::-1], top]
        above = yy < (np.interp(np.arange(grey.shape[1]), *(top[np.argsort(top[:, 0])].T)) + (1.3 if tail is None else 0.9) * k * ramp((past + 0.3) / 1.2))[None]
        wide = np.clip(skin(4.0, 0.8) - grey - 0.22, 0, None) * (not hooded)  # under a fold that hangs over it, such a band is shade
        wide *= ramp((19 - k) / 5)  # in a sharp picture one sees single roots there, and the shade between them
        dark = np.maximum(np.clip(fine - 0.05, 0, None), wide * np.where(above, ramp((2.0 - out) / 1.0), 0))
        zone = (out > 0) & (out < 7)
        # The dark wedge in the inner corner is no hair.
        x, beside_nose = np.arange(grey.shape[1])[None], np.interp(SPAN[True][1], t, top[-len(t) :, 0])
        away = (beside_nose - x) * np.sign(beside_nose - top[-len(t), 0]) / k
        dark = dark * ramp((away + 0.3) / 2.0)
        full = {u: float(np.clip(np.percentile(dark[zone & (out < 3.5) & (above == u)], q), 0.26, 1.9)) for u, q in ((True, 99), (False, 98.5))}
        if tint is not None:  # where the darkest strokes are paler than this person's lashes, they are too thin to hide the skin
            full = {u: max(d, float(-np.log(tint @ LUMA))) for u, d in full.items()}
        inside = 1 - ramp((cv2.distanceTransform(opening, cv2.DIST_L2, 5) / k) / 0.4)
        if hooded:  # they hang in front of the eye there
            under = cv2.distanceTransform(opening, cv2.DIST_L2, 5) / k
            inside = np.maximum(inside, np.where(yy < np.interp(np.arange(grey.shape[1]), *(top[np.argsort(top[:, 0])].T))[None] + 3 * k, 1.0, 0.0) * (under < 3))
        care = inside * (out < 14)
        core = zone & (dark > 0.8 * full[True])
        beside = np.exp(cv2.morphologyEx(log.astype(np.float32), cv2.MORPH_CLOSE, disc(4.0)))
        ratio, bare = np.median(np.exp(log)[core] / beside[core], axis=0), np.median(beside[core], axis=0)
        # Seen from afar, hairs lie over each other at random and some skin always shows. Where single ones are drawn sharply, one hair alone hides it.
        sharp = float(ramp((k - 13) / 6))

        def laid(u):
            hidden = np.clip((1 - np.exp(-dark)) / (1 - np.exp(-full[u])), 0, 1)
            return (-np.log(1 - HIDES[u] * hidden) * (1 - sharp) + hidden * sharp) * care * (above == u)

        return cls(origin, k, {u: laid(u) for u in (True, False)}, care, full[True], ratio, bare, np.clip(fine - 0.05, 0, 1.1).astype(np.float32))


def shape(root, out_way, turn, sweep, rise0, rise1, long):
    """Middle and tip of hairs that set out at one angle to the horizon and end at another. `turn` is the angle from straight ahead toward `out_way`."""
    way = lambda a, e: np.stack([np.cos(e) * np.sin(a) * out_way, np.sin(e), np.cos(e) * np.cos(a)], 1)
    mid = root + 0.5 * long[:, None] * way(turn, rise0)
    return mid, mid + 0.5 * long[:, None] * way(turn + sweep, rise1)


def curve(root, mid, tip, s):
    s = np.asarray(s)
    return ((1 - s) ** 2)[None, :, None] * root[:, None] + (2 * s * (1 - s))[None, :, None] * mid[:, None] + (s**2)[None, :, None] * tip[:, None]


def lay_down(at: np.ndarray, mass: np.ndarray, shape_: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Cells and shares for points shared between their four nearest pixels; points off the picture weigh nothing."""
    i, j = np.floor(at[..., 0]).astype(int), np.floor(at[..., 1]).astype(int)
    f, g = at[..., 0] - i, at[..., 1] - j
    cells, share = [], []
    for di, dj, w in ((0, 0, (1 - f) * (1 - g)), (1, 0, f * (1 - g)), (0, 1, (1 - f) * g), (1, 1, f * g)):
        a, b = i + di, j + dj
        ok = (a >= 0) & (a < shape_[1]) & (b >= 0) & (b < shape_[0])
        cells.append(np.where(ok, b * shape_[1] + a, 0))
        share.append(np.where(ok, w * mass, 0))
    return np.concatenate(cells, 1), np.concatenate(share, 1)


def grain(inked: np.ndarray, per_mm: float):
    """How well lines in a picture lie along its strokes at each of their points: 1 along one, -1 across it, 0 where there is none. For a hair that is to follow
    one stroke and not cross to the next."""
    fine = cv2.GaussianBlur(inked.astype(np.float32), (0, 0), 0.05 * per_mm)
    gx, gy = cv2.Sobel(fine, cv2.CV_32F, 1, 0), cv2.Sobel(fine, cv2.CV_32F, 0, 1)
    J = [cv2.GaussianBlur(a, (0, 0), 0.13 * per_mm) for a in (gx * gx, gx * gy, gy * gy)]
    across = np.stack([J[0] - J[2], 2 * J[1]], 2) / (J[0] + J[2] + 1e-4)[..., None]

    def lie(at):
        d = np.gradient(at, axis=1)
        d /= np.maximum(np.linalg.norm(d, axis=2, keepdims=True), 1e-6)
        look = lambda a: map_coordinates(a, [at[..., 1], at[..., 0]], order=1)
        return -(look(across[..., 0]) * (d[..., 0] ** 2 - d[..., 1] ** 2) + look(across[..., 1]) * 2 * d[..., 0] * d[..., 1])

    return lie


def crosses(path: np.ndarray, one: np.ndarray, least: float = 0.35) -> np.ndarray:
    """Which of many lines in a picture cross one of them, at an angle with a sine above `least`."""
    a, d = path[:, :-1, None], np.diff(path, axis=1)[:, :, None]
    b, e = one[None, None, :-1], np.diff(one, axis=0)[None, None]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    turn = cross(d, e)
    safe = np.where(np.abs(turn) < 1e-9, 1e-9, turn)
    p, q = cross(b - a, e) / safe, cross(b - a, d) / safe
    steep = np.abs(turn) > least * np.linalg.norm(d, axis=-1) * np.linalg.norm(e, axis=-1)
    return (steep & (p > 0) & (p < 1) & (q > 0) & (q < 1)).any((1, 2))


def choose(at: np.ndarray, mass: np.ndarray, target: np.ndarray, care: np.ndarray, root: np.ndarray, soft: float, apart: float, most: int, like: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Pick hairs one after another, always the one that makes the drawing most like the picture, until one more would make it worse.
    `like` prefers some over others that would do as well, and then hairs that cross those already there come last, and before them those that crowd together at the roots: a stroke
    far out can be met from several places, and without this they all came from the corner and left the lid bare beside it. Also returns what the finished drawing still lacks."""
    path = at[:, np.linspace(0, at.shape[1] - 1, 5).astype(int)]
    n, both = len(at), soft * np.sqrt(2)
    cells, share = lay_down(at, mass, target.shape)
    A = sparse.csr_matrix((share.ravel(), (np.repeat(np.arange(n), cells.shape[1]), cells.ravel())), shape=(n, target.size))
    d2 = ((at[:, :, None] - at[:, None]) ** 2).sum(-1)
    empty = cv2.GaussianBlur((np.exp(-target / 0.10) * care).astype(np.float64), (0, 0), 1.0) * 1.0
    own = A @ empty.ravel() + (mass[:, :, None] * mass[:, None] * np.exp(-d2 / (2 * both**2))).sum((1, 2)) / (2 * np.pi * both**2)
    left = target.astype(np.float64).copy()
    near = cKDTree(root).query_ball_point(root, apart)
    free, picked = np.ones(n, bool), []
    while len(picked) < most:
        gain = np.where(free, 2 * (A @ cv2.GaussianBlur(left, (0, 0), both, borderType=cv2.BORDER_CONSTANT).ravel()) - own, -np.inf)
        if like is not None:
            gain = np.where(gain > 0, gain * like, gain)
        order, took = np.argsort(-gain)[:12], []
        for j in order:
            if gain[j] <= 0 or gain[j] < 0.75 * gain[order[0]]:
                break
            if free[j] and all(np.linalg.norm(root[j] - root[i]) > 6 for i in took):
                took.append(int(j))
                free[near[j]] = False
                left -= np.bincount(cells[j], share[j], left.size).reshape(left.shape)
                if like is not None:
                    like = np.where(crosses(path, path[j]), 0.4, 1.0) * (1 - CROWD[0] * np.exp(-(((root - root[j]) ** 2).sum(1)) / CROWD[1] ** 2)) * like
        if not took:
            break
        picked += took
    return np.array(picked, int), left


def close_look(picture: Path | None, size: float, say=print) -> tuple[dict[bool, float], np.ndarray | None]:
    """How thick single lashes are, in mm, and their colour as a share of the skin beside them, from the close-up of one open eye: from the dark strokes that
    cross level lines over the lid and under it."""
    usual = {True: 0.105, False: 0.078}
    if picture is None or not picture.is_file():
        return usual, None
    image = cv2.cvtColor(cv2.imread(str(picture), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    grey = image.mean(2).astype(np.float32)
    h, w = grey.shape
    small = cv2.resize(grey, None, fx=512 / w, fy=512 / w, interpolation=cv2.INTER_AREA)
    best = max((limbus(small, x, y, r) for r in (45, 58) for x in (225, 256, 285) for y in (205, 235, 262)), key=lambda f: f[1])[0] * w / 512
    k = best[2] / (IRIS * size)
    log = np.log(np.maximum(linear(image) @ LUMA, 2e-3))
    log = cv2.GaussianBlur(log, (0, 0), 0.012 * k)
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.8 * k) | 1,) * 2)
    out, tints = {}, []
    rgb = np.log(unfilm(np.maximum(cv2.GaussianBlur(linear(image), (0, 0), 0.012 * k), 2e-3))).astype(np.float32)
    for upper in (True, False):
        found = []
        for y in np.arange(*((-8.0, -5.4) if upper else (6.9, 8.4)), 0.1):  # mm from the pupil
            row = int(best[1] + y * k)
            a, b = int(best[0] - 5 * k), int(best[0] + 5 * k)
            if not (disc.shape[0] < row < h - disc.shape[0] and 0 <= a and b < w):
                continue
            band = log[row - disc.shape[0] : row + disc.shape[0] + 1, a:b]
            line = (cv2.morphologyEx(band, cv2.MORPH_CLOSE, disc) - band)[disc.shape[0]]
            tone = rgb[row - disc.shape[0] : row + disc.shape[0] + 1, a:b]
            tint = (tone - cv2.morphologyEx(tone, cv2.MORPH_CLOSE, disc))[disc.shape[0]]
            deep = line > 0.45
            edges = np.flatnonzero(np.diff(np.r_[0, deep.astype(int), 0]))
            for i, j in edges.reshape(-1, 2):
                top = line[i:j].max()
                lo, hi = i, j
                while lo > 0 and line[lo - 1] > top / 2:
                    lo -= 1
                while hi < len(line) and line[hi] > top / 2:
                    hi += 1
                found.append((hi - lo) / k)
                tints.append(tint[i + int(line[i:j].argmax())])
        thin = np.array([f for f in found if 0.03 < f < 0.30])
        # Half way up a lash is three quarters as thick as at the root.
        out[upper] = float(np.clip(np.percentile(thin, 20) / 0.78, 0.05, 0.13 if upper else 0.09)) if len(thin) > 25 else usual[upper]
        say(f"[lashes] {'upper' if upper else 'lower'} strokes in the close-up: {len(thin)}, {np.percentile(thin, [10, 20, 50]).round(3).tolist() if len(thin) else ''} mm wide")
    if len(tints) < 25:
        return out, None
    # Pale skin and light from behind get between some of them, so the darker third tells the colour.
    tints = np.array(tints)
    tints = tints[tints @ LUMA <= np.percentile(tints @ LUMA, 33)]
    return out, np.exp(np.median(tints, axis=0))


def traced(shot: Shot, lens: Portrait, eye: Socket, edge: Edge, upper: bool, usual, sets_out, ends, rng: np.random.Generator) -> dict | None:
    """Lashes along the strokes of a sharp portrait: from there each looks just like its stroke. How far it comes toward the viewer on its way no picture taken from the front
    shows. That follows from how long lashes are at its place and how steeply they set out. None where the picture is too coarse or shows too few."""
    k = shot.per_mm
    if k < TRACED:
        return None
    px = lambda p: lens(p / 1000 + eye.centre) + lens.shift - shot.origin - 0.5
    # The edge of the lid as the picture has it, a place for every STEP, and beyond the outer corner straight on: the last lashes lie over the temple.
    t = np.linspace(0.0 if upper else SPAN[upper][0] - 0.05, SPAN[upper][1] + 0.05, 400)
    line = px(edge.at(t, np.zeros(400))[0])
    run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] / k
    n = np.arange(0, run[-1], STEP)
    e = np.stack([np.interp(n, run, line[:, i]) for i in range(2)], 1)
    before = int(9 / STEP) if upper else 0
    ahead = unit(e[int(3 / STEP)] - e[0])
    e = np.r_[e[0] - ahead * np.arange(before, 0, -1)[:, None] * STEP * k, e]
    e = gaussian_filter1d(e, 1.2 / STEP, axis=0, mode="nearest")
    g = unit(np.gradient(e, axis=0))
    out = np.stack([-g[:, 1], g[:, 0]], 1)
    out *= np.sign((out[:, 1] * (-1 if upper else 1)).sum())
    place = lambda a: np.where(a < before * STEP, (a - before * STEP) / 30 + t[0], np.interp(a - before * STEP, run, t))

    flat = flat_picture(shot.fine, e, out, k, 8.0 if upper else 6.5)
    # How dark a stroke must be to count goes by the darkest ones: light brown lashes draw paler ones than black.
    pale = float(np.clip(np.percentile(flat, 99.5) / (1.0 if upper else 0.6), 0.45, 1.0))
    wide = drawn_wide(flat)
    clear = float(np.interp(wide, [0.065, 0.12], [1.0, 0.7]))  # drawn that wide, a pale stroke is still plain
    found = follow(flat, *((0.10 * pale * clear, 0.22 * pale * clear, 2.0) if upper else (0.07 * pale * clear, 0.14 * pale * clear, 1.6)), int((3.6 if upper else 2.0) * edge.long), hair=wide)
    found = [s for s in map(trimmed, found) if s.away[-1] - s.away[0] > (1.5 if upper else 1.2) and 0.3 < s.along[0] < len(e) * STEP - 0.3]
    if not upper:  # below, only the outermost lie aside: what runs along the lid is the shade of its edge
        found = [s for s in found if abs(s.along[-1] - s.along[0]) < np.interp(float(place(s.along[0])), [0.1, 0.35], [2.2, 1.1]) * (s.away[-1] - s.away[0])]
    if len(found) < (0.7 if wide < 0.09 else 0.4) * edge.long:
        return None
    hairs = []
    for s in found:
        m = min(len(s.along), int(0.8 / STEP))
        lean = np.polyfit(s.away[:m], s.along[:m], 1)[0]
        off = float(np.clip(min(s.away[0], rng.choice(ROWS[upper][0], p=ROWS[upper][1])) + rng.uniform(-0.1, 0.1), 0.0, 1.3))
        t0 = float(place(np.array(s.along[0] - np.clip(0.7 * lean * (s.away[0] - off), -1.6, 1.6))))
        if upper and t0 < 0.02:  # one that is first seen beyond the corner has come along the lid from further in: nothing grows on the temple
            t0 = 0.02 - 0.45 * (t0 - 0.02) + 0.012 * rng.normal()
        t0 = float(np.clip(t0, *((-0.01, SPAN[True][1] + 0.04) if upper else (SPAN[False][0] - 0.04, SPAN[False][1] + 0.04))))
        root = edge.at(np.array([t0]), np.array([off]))[0][0]
        R = px(root[None])[0]
        j = s.along / STEP
        way = np.stack([np.interp(j, np.arange(len(e)), e[:, i] ) for i in range(2)], 1) + np.stack([np.interp(j, np.arange(len(e)), out[:, i]) for i in range(2)], 1) * s.away[:, None] * k
        way = (way - R) / k * [1, -1]  # mm to the right and up, from the root
        seen = np.linalg.norm(np.diff(way, axis=0), axis=1).sum()
        way = np.r_[way, way[-1:] + min(0.2 + 0.05 * seen, 1.0) * unit(way[-1:] - way[-min(len(way), 9)][None])]  # a tip fades before it ends
        X, H = way[-1]
        if np.hypot(X, H) > 1.15 * usual(t0):  # no lash is that long there: the path has run along a fold
            continue
        long = usual(t0) * rng.uniform(0.58, 0.78 if upper else 0.95)
        r0, r1 = np.radians(sets_out(t0) + 5 * rng.normal()), np.radians(ends(t0) + 7 * rng.normal())
        if abs(X) < 1.3 * abs(H) and H * np.sin(r1) > 0:
            both = np.sin(r0) + np.sin(r1)
            long = float(np.clip(2 * H / both if both * H > 0 else long, 0.5 * long, (1.1 if upper else 1.3) * long))
            most = 0.97 * np.sign(np.sin(r1))
            first = np.sin(r0) if abs(2 * H / long - np.sin(r0)) < abs(most) else 2 * H / long - most
            V = 0.5 * long * float(np.clip(first, -0.95, 0.95))
            V = max(V, -1.8) if upper else V  # seen from the front they dip hardly over the eye before they rise
            bow = H - 2 * V
            y = np.clip(way[:, 1] / H, 0, 1) * H
            q = (np.sqrt(np.maximum(V * V + bow * y, 0)) * np.sign(H) - V) / bow if abs(bow) > 0.05 * abs(H) else y / (2 * V)
            q = np.clip(q, 0, 1)
            w = 2 * q * (1 - q)
            mid = np.array([(w * (way[:, 0] - q * q * X)).sum() / max((w * w).sum(), 1e-6), V])
        else:
            q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
            q = (q + np.linalg.norm(way[0])) / (q[-1] + np.linalg.norm(way[0]))
            w = 2 * q * (1 - q)
            mid = (w[:, None] * (way - (q * q)[:, None] * way[-1])).sum(0) / max((w * w).sum(), 1e-6)
            long = 2.25 * max(np.linalg.norm(mid), np.linalg.norm(way[-1] - mid))  # those that lie aside come little toward the viewer: read off the far eye in a three-quarter portrait
        tip = way[-1]
        long = max(long, 2.05 * np.linalg.norm(mid), 2.05 * np.linalg.norm(tip - mid))
        x = root / 1000 + eye.centre
        J = np.linalg.pinv(np.stack([(lens(x + d) - lens(x)) / 1e-5 for d in np.eye(3) * 1e-5], -1))
        near = unit(lens.eye - x)
        lay = lambda v, z: root + 1000 * J @ (v * [k, -k]) + near * z
        z1 = np.sqrt(max(0.25 * long**2 - mid @ mid, 0))
        z2 = np.sqrt(max(0.25 * long**2 - (tip - mid) @ (tip - mid), 0))
        hairs.append((t0, off, root, lay(mid, z1), lay(tip, z1 + z2), long, (0.92 if upper else float(np.interp(t0, [0.4, 0.7], [1.2, 0.95]))) * float(np.clip(0.52 + 0.85 * s.dark[: max(4, int(0.6 * len(s.dark)))].mean(), 0.6, 1.15))))
    return {key: np.array([h[i] for h in hairs]) for i, key in enumerate(("t", "off", "root", "mid", "tip", "long", "slim"))}


def peaks(v: np.ndarray, apart: float, least: float) -> np.ndarray:
    """The places of a row where it is highest, the highest first taken, none within `apart` of another and none under `least`. In order."""
    out: list[int] = []
    for i in np.argsort(-v, kind="stable"):
        if v[i] < least:
            break
        if all(abs(i - j) >= apart for j in out):
            out.append(int(i))
    return np.array(sorted(out), int)


def in_a_row(shot: Shot, lens: Portrait, eye: Socket, edge: Edge, usual, sets_out, ends, rng: np.random.Generator) -> dict:
    """The lashes of the lower lid as a picture shows them that is too coarse for single ones: a row of short dark strokes, each of a hair or a few. Every place along the lid and every lean is tried,
    and a stroke stands where it is darkest. Looked for freely, as the long ones of the upper lid are, two hairs crossed in every stroke, and between them was nothing."""
    side, (lo, hi), k = (1.0 if eye.side == "left" else -1.0), SPAN[False], shot.per_mm
    t, lean = np.arange(lo, hi, 0.07 / edge.long), np.radians(np.arange(-24, 25, 6))
    T, S = len(t), (np.arange(SAMPLES) + 0.5) / SAMPLES

    def hairs(t: np.ndarray, lean: np.ndarray, long: np.ndarray, off: np.ndarray, vary: float = 0.0) -> dict:
        root, _, out, _ = edge.at(t, off)
        fan = np.radians(np.interp(t, [0, 0.35, 0.65, 1], [16, 10, 0, -16]))
        turn = np.clip(np.arctan2(out[:, 0] * side, np.maximum(out[:, 2], 0.2)), -0.6, 0.95) + 0.5 * fan + lean + vary * np.radians(3) * rng.normal(size=len(t))
        sweep = fan + np.radians(np.interp(t, [0, 0.5, 1], [8, 0, -6])) + vary * np.radians(8) * rng.normal(size=len(t))
        rise0, rise1 = (np.radians(f(t)) + vary * np.radians(5) * rng.normal(size=len(t)) for f in (sets_out, ends))
        mid, tip = shape(root, side, turn, sweep, rise0, rise1, long)
        return dict(t=t, off=off, root=root, mid=mid, tip=tip, long=long, turn=turn, sweep=sweep, rise0=rise0, rise1=rise1)

    tt, ll = np.repeat(t, len(lean)), np.tile(lean, T)
    c = hairs(tt, ll, usual(tt), np.full(len(tt), 0.3))
    at = (lens(curve(c["root"], c["mid"], c["tip"], S).reshape(-1, 3) / 1000 + eye.centre) + lens.shift - shot.origin - 0.5).reshape(len(tt), SAMPLES, 2)
    far = np.cumsum(np.linalg.norm(np.diff(at, axis=1, prepend=at[:, :1]), axis=2), axis=1) / k  # mm from the lid, as the picture shows them
    ink = np.minimum(shot.target[False], 1.0)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.07 * k) - cv2.GaussianBlur(ink, (0, 0), 0.9 * k)
    v = map_coordinates(ink, [at[..., 1], at[..., 0]], order=1)
    w = ((far > 0.4) & (far < 2.6)).astype(float)
    score = ((v * w).sum(1) / np.maximum(w.sum(1), 1)).reshape(T, -1)
    score = score - 0.15 * np.percentile(score, 90) * (lean / np.radians(18)) ** 2
    best = score.argmax(1)
    high = score[np.arange(T), best]
    dark = float(np.percentile(high, 85))
    step = float(np.median(np.diff(t))) * edge.long
    i = peaks(high, ROW[0] / step, ROW[1] * dark)
    # How long each stroke is: as far as it stays dark.
    path = gaussian_filter1d(v.reshape(T, len(lean), -1)[i, best[i]], 1.2, axis=1)
    reach = far.reshape(T, len(lean), -1)[i, best[i]]
    on = path > 0.3 * path.max(1, keepdims=True)
    last = np.array([r[np.flatnonzero(o)[-1]] if o.any() else r[-1] for o, r in zip(on, reach)])
    share = np.clip(last / reach[:, -1], 0.5, 1.05)
    told, much = t[i], high[i] / dark
    # No lid has a gap in its row, but where the picture shows nothing, what stands there is faint.
    ends_ = np.sort(np.r_[lo, told, hi])
    more = np.array([a + (b - a) * (j + 1) / (n + 1) for a, b in zip(ends_[:-1], ends_[1:]) if (b - a) * edge.long > ROW[2] for n in [int((b - a) * edge.long / (0.6 * ROW[2]))] for j in range(n)])
    tall, leans = np.r_[share, np.full(len(more), 0.6)], np.r_[lean[best[i]], np.interp(more, told, lean[best[i]]) if len(told) else 0 * more]
    told, much = np.r_[told, more], np.r_[much, np.full(len(more), 0.4)]
    # A stroke that so coarse a picture shows is two or three lashes, whose tips lie together. Drawn as one each, half of them were missing, and the lid looked bare between lines of ink.
    each = np.full(len(told), 1)
    lack = max(0, round(A_MM * (hi - lo) * edge.long) - len(told))
    for n in range(lack):
        each[rng.choice(len(told), p=(w := much / each**2) / w.sum())] += 1
    of = np.repeat(np.arange(len(told)), each)
    first = np.r_[True, of[1:] != of[:-1]]
    told, tall, leans, much = told[of], tall[of], leans[of], much[of]
    beside = np.where(first, 0, rng.normal(0, 0.16, len(of)))  # mm along the lid
    told = np.clip(told + beside / edge.long, lo, hi)
    leans = leans - np.sign(beside) * np.radians(4) + np.where(first, 0, np.radians(3) * rng.normal(size=len(of)))
    tall = tall * np.where(first, 1, rng.uniform(0.6, 1.0, len(of)))
    off = rng.choice(ROWS[False][0], len(told), p=ROWS[False][1]) + rng.uniform(-0.12, 0.12, len(told))
    out = hairs(told, leans, usual(told) * tall * rng.uniform(0.92, 1.08, len(told)), np.clip(off, 0, 1.4), 1.0)
    return out | {"slim": np.clip(0.75 * much**0.5, 0.45, 1.0) * np.where(each[of] > 1, 0.8, 1.0) * rng.uniform(0.9, 1.1, len(told)), "much": much}


def grow_lid(shot: Shot, lens: Portrait, eye: Socket, edge: Edge, upper: bool, hooded: bool, width: float, rng: np.random.Generator, habit: tuple = USUAL, judge: bool = False) -> dict:
    """The lashes of one lid: root, middle and tip in mm from the eyeball's centre, place along the lid, mm above the lash line, thickness. `habit`: how this person's differ from the usual
    ones (habits). `judge`: only say how well lashes of that habit lie on the strokes of the picture, by place on the lid."""
    side = 1.0 if eye.side == "left" else -1.0  # toward the temple
    where, start, end = HOODED if upper and hooded else RISE[upper]
    outer = lambda t: np.interp(t, TEMPLE, [1, 0])
    sets_out, ends = lambda t: np.interp(t, where, start) + habit[0] * outer(t), lambda t: np.interp(t, where, end) + habit[1] * outer(t)
    usual = lambda t: np.interp(t, *LONG[upper]) * (0.8 if upper and hooded else 1.0) * (habit[3] + (habit[2] - habit[3]) * outer(t))
    lo, hi = SPAN[upper]

    held = lambda rise0, t: np.clip(rise0, np.radians(sets_out(t) - 1.6 * SPREAD[0]), None) if upper else np.clip(rise0, None, np.radians(sets_out(t) + 1.6 * SPREAD[0]))
    bent = lambda rise1, t: np.clip(rise1, np.radians(ends(t) - 1.2 * SPREAD[1]), None) if upper else rise1

    def pool(n, t=None, short=None):
        t = lo + (hi - lo) * rng.random(n) if t is None else t
        off = rng.choice(ROWS[upper][0], len(t), p=ROWS[upper][1]) + rng.uniform(-0.12, 0.12, len(t))
        root, along, out, up = edge.at(t, off)
        ahead = np.arctan2(out[:, 0] * side, np.maximum(out[:, 2], 0.2))
        fan = np.radians(np.interp(t, [0, 0.35, 0.65, 1], [10, 6, -6, -20] if upper else [16, 10, 0, -16]))
        # They leave the lid the way it faces and part company on the way. Turned aside from the start, they would begin with a hook when seen from the front.
        aside = np.radians(np.interp(t, [0.0, 0.05, 0.14], [4, 2, 0])) if upper else 0  # never straight to the side: there they would lie along the skin of the temple like a drawn line
        turn = np.clip(ahead, -0.6, 0.95) + 0.5 * fan + aside + np.radians(8) * rng.normal(size=len(t))
        sweep = fan + np.radians(np.interp(t, [0, 0.5, 1], [8, 0, -6]) + 15 * rng.normal(size=len(t)))
        long = usual(t) * (rng.uniform(0.72, 1.15, len(t)) if short is None else short)
        rise0, rise1 = (np.radians(m + s * rng.normal(size=len(t))) for m, s in ((sets_out(t), SPREAD[0]), (ends(t), SPREAD[1])))
        rise0, rise1 = held(rise0, t), bent(rise1, t)
        mid, tip = shape(root, side, turn, sweep, rise0, rise1, long)
        slim = rng.uniform(0.50, 1.12, len(t))  # faint strokes are thin hairs
        return dict(t=t, off=off, root=root, mid=mid, tip=tip, long=long, turn=turn, sweep=sweep, rise0=rise0, rise1=rise1, slim=slim)

    def hook(c, at):
        """How far a hair strays sideways from the straight way between its ends, as the viewer sees it, against what lashes do. Seen from the front most of
        them are nearly straight; only the outermost swing round."""
        a, b, c_ = at[:, 0], at[:, -1], at[:, len(at[0]) // 2]
        way = b - a
        long = np.maximum(np.linalg.norm(way, axis=1), 1.6 * shot.per_mm)
        return np.abs(way[:, 0] * (c_ - a)[:, 1] - way[:, 1] * (c_ - a)[:, 0]) / long**2 / (np.interp(c["t"], [-0.08, 0.05, 0.30], [0.17, 0.14, 0.08]) if upper else 0.13)

    border = lens(edge.p / 1000 + eye.centre) + lens.shift - shot.origin - 0.5
    border = np.stack([np.interp(np.linspace(0, 63, 400), np.arange(64), border[:, i]) for i in range(2)], 1)

    def lies(at):
        """Whether a hair stays beside the edge it grows from, as a dark line along the lid would have it."""
        return np.clip(1 - np.linalg.norm(at[:, -1, None] - border[None], axis=2).min(1) / (1.8 * shot.per_mm), 0, 1)

    def comma(at):
        """One that points at the viewer looks like a comma: not wrong, but no picture asks for it."""
        return np.clip(1 - np.linalg.norm(at[:, -1] - at[:, 0], axis=1) / ((2.4 if upper else 1.6) * shot.per_mm), 0, 1)

    def odd(c, usual_, at):
        """How far a hair has gone from the shapes that lashes have at its place. From the front a long one that points at the viewer looks like a short one, so a short stroke
        says how steeply a lash rises and not how long it is."""
        return hook(c, at) ** 2 + (np.log(c["long"] / usual_["long"]) / 0.12) ** 2 + 12 * lies(at) + 8 * comma(at) + sum(((c[k] - usual_[k]) / np.radians(d)) ** 2 for k, d in (("turn", 9), ("sweep", 15), ("rise0", 7), ("rise1", 14)))

    def moved(c, much, which=slice(None)):
        """The same hairs, each a little different."""
        vary = lambda k, by: c[k][which] + much * by * rng.normal(size=len(c[k][which]))
        t, off = np.clip(vary("t", 0.4 / edge.long), lo, hi), np.clip(vary("off", 0.15), 0, 1.4)
        turn, sweep, rise0, rise1 = (vary(k, np.radians(d)) for k, d in (("turn", 5), ("sweep", 5), ("rise0", 5), ("rise1", 7)))
        rise0, rise1 = held(rise0, t), bent(rise1, t)
        long = c["long"][which] * np.exp(0.08 * much * rng.normal(size=len(t)))
        root = edge.at(t, off)[0]
        mid, tip = shape(root, side, turn, sweep, rise0, rise1, long)
        return dict(t=t, off=off, root=root, mid=mid, tip=tip, long=long, turn=turn, sweep=sweep, rise0=rise0, rise1=rise1, slim=c["slim"][which])

    # ---- hairs that together draw what the picture shows
    s = (np.arange(SAMPLES) + 0.5) / SAMPLES

    def drawn(c, s=s):
        q = curve(c["root"], c["mid"], c["tip"], s)
        at = (lens(q.reshape(-1, 3) / 1000 + eye.centre) + lens.shift - shot.origin - 0.5).reshape(*q.shape[:2], 2)
        step = np.linalg.norm(np.diff(at, axis=1, prepend=at[:, :1]), axis=2)
        step[:, 0] = step[:, 1]
        return at, step

    if judge:
        few = (np.arange(14) + 0.5) / 14
        inked = np.minimum(shot.target[upper], 1.0)
        inked = inked - cv2.GaussianBlur(inked, (0, 0), 0.75 * shot.per_mm)
        c = pool(3000)
        at, step = drawn(c, few)
        ink = cv2.GaussianBlur(inked, (0, 0), 0.08 * shot.per_mm)
        usual_ink = float(np.percentile(ink[ink > 0.02], 80))
        on = ((map_coordinates(ink, [at[..., 1], at[..., 0]], order=1) * (0.5 + 0.5 * grain(inked, shot.per_mm)(at)) - 0.25 * usual_ink) * (1 - SLIMS[0] * few ** SLIMS[1]) * step).sum(1) / usual_ink / shot.per_mm
        return np.array([np.mean(np.sort(v)[-max(len(v) // 6, 1) :]) if len(v := on[(c["t"] >= a) & (c["t"] < a + 0.1)]) else 0.0 for a in np.arange(lo, hi - 0.05, 0.1)])

    def climbed(c):
        """A thin stroke is met by few hairs drawn by chance. So each one climbs onto the stroke nearest to it first: it is changed a little again and again,
        and keeps what makes it lie on a stroke more of its length, over a picture that starts out blurred. The solid band at the roots is no stroke."""
        few = (np.arange(14) + 0.5) / 14
        first = {k: v.copy() for k, v in c.items()}
        inked = np.minimum(shot.target[upper], 1.0)
        inked = inked - cv2.GaussianBlur(inked, (0, 0), 0.75 * shot.per_mm)
        lie = grain(inked, shot.per_mm)
        ROUNDS, thin = 40, 1 - SLIMS[0] * few ** SLIMS[1]

        def worth(c):
            at, step = drawn(c, few)
            # Length costs a little, so that a hair ends where its stroke does.
            return ((map_coordinates(blur, [at[..., 1], at[..., 0]], order=1) * (0.5 + 0.5 * lie(at)) - 0.18 * usual_ink) * thin * step).sum(1) - 0.2 * usual_ink * shot.per_mm * odd(c, first, at)

        for n in range(ROUNDS):
            done = n / (ROUNDS - 1)
            if n % 10 == 0:
                blur = cv2.GaussianBlur(inked, (0, 0), (0.20 - 0.14 * done) * shot.per_mm)
                usual_ink = float(np.percentile(blur[blur > 0.02], 80))
                had = worth(c)
            new = moved(c, 1.0 - 0.82 * done)
            got = worth(new)
            better = got > had
            for k in c:
                c[k][better] = new[k][better]
            had = np.maximum(had, got)
        return c

    follows = None if upper and hooded else traced(shot, lens, eye, edge, upper, usual, sets_out, ends, rng)
    if follows is not None:
        # No lid has a gap in its row: where no stroke could be followed for more than some 1.5 mm, usual ones stand.
        lo, rows = max(lo, 0.0), 0.75 if upper else 1.05
        ends_ = np.sort(np.r_[lo, follows["t"].clip(lo, hi), hi])
        fill = [a + (b - a) * (np.arange(1, n + 1) + 0.5 * rng.uniform(-1, 1, n)) / (n + 1) for a, b in zip(ends_[:-1], ends_[1:]) if (b - a) * edge.long > 1.7 * rows for n in [int((b - a) * edge.long / rows)]]
        if fill:
            few = pool(sum(map(len, fill)), np.concatenate(fill))
            follows = {k: np.concatenate([v, few[k]]) for k, v in follows.items()}
        kept, seen = follows, len(follows["t"])
        short_of = np.zeros(seen)
    elif not upper:
        kept = in_a_row(shot, lens, eye, edge, usual, sets_out, ends, rng)
        seen, short_of, much = len(kept["t"]), np.zeros(len(kept["t"])), kept.pop("much")
    elif upper and hooded:  # nothing to read: they hang in the shade of the fold. So they grow the usual way, evenly but for chance.
        seen = int(0.72 * PER_MM[upper] * edge.long * (hi - lo))
        kept, short_of = pool(seen, lo + (hi - lo) * (np.arange(seen) + rng.random(seen)) / seen), np.zeros(seen)
    else:
        c = climbed(pool(6000 if upper else 3500))
        at, step = drawn(c)
        mass = width * c["slim"][:, None] * shot.per_mm * (1 - SLIMS[0] * s ** SLIMS[1]) * step
        like = 1 / (1 + 0.5 * hook(c, at) ** 2 + 6 * lies(at) + 3 * comma(at)) * (np.interp(c["t"], [-0.10, -0.04, 0.03], [0.10, 0.28, 1.0]) if upper else 1)
        pick, left = choose(at, mass, shot.target[upper], shot.care, c["root"], max(0.55, 0.045 * shot.per_mm), 0.16, int((1.05 if upper else 0.85) * PER_MM[upper] * edge.long), like)
        # No lid has a gap in its row. Where the picture was explained from beside a place, the hairs of that place which lie best on dark strokes stand there all the same.
        step_mm, usual_n = 1.5, len(pick) / (edge.long * (hi - lo))
        usual_ink_ = float(np.mean((map_coordinates(np.minimum(shot.target[upper], 1.0), [at[pick][..., 1], at[pick][..., 0]], order=1) * mass[pick]).sum(1) / mass[pick].sum(1)))
        lie_ = (map_coordinates(np.minimum(shot.target[upper], 1.0), [at[..., 1], at[..., 0]], order=1) * mass).sum(1) / mass.sum(1) * like
        for a in np.arange(0, 0.72 * edge.long, step_mm) / edge.long:
            inside = (c["t"] >= a) & (c["t"] < a + step_mm / edge.long)
            lack = int(np.ceil(GAPS * usual_n * step_mm)) - int(inside[pick].sum())
            for j in np.argsort(-lie_ * inside):
                if lack <= 0 or not inside[j]:
                    break
                if np.linalg.norm(c["root"][pick] - c["root"][j], axis=1).min() > 0.25:
                    pick, lack = np.append(pick, j), lack - 1
        if upper:
            few = at[:, [7, 11, 15, 18, 21]] / shot.per_mm
            along = (map_coordinates(np.minimum(shot.target[upper], 1.0), [at[..., 1], at[..., 0]], order=1) * mass).sum(1) / mass.sum(1) / (1 + 0.5 * hook(c, at) ** 2 + 6 * lies(at) + 3 * comma(at))
            pick, others = [j for j in pick if c["t"][j] >= SINGLE[0][0]], [j for j in pick if c["t"][j] < SINGLE[0][0]]
            clear = lambda j: not pick or (np.linalg.norm(few[pick] - few[j], axis=2).mean(1).min() > SINGLE[2] and np.linalg.norm(c["root"][pick] - c["root"][j], axis=1).min() > 0.06)
            for a in np.arange(max(lo, -0.05), SINGLE[0][1], step_mm / edge.long):
                inside = (c["t"] >= a) & (c["t"] < a + step_mm / edge.long)
                room = int(np.interp(a, *SINGLE[:2]) * step_mm * np.interp(a, [-0.05, 0.03], [0.3, 1.0])) - int(inside[pick].sum())
                for j in [j for j in others if inside[j]] + np.argsort(-along * inside).tolist():
                    if room <= 0 or not inside[j] or along[j] < 0.2 * usual_ink_:
                        break
                    if clear(j):
                        pick, room = pick + [int(j)], room - 1
            pick = np.array(pick)
            c["slim"] = c["slim"] * np.interp(c["t"], SINGLE[0], [SINGLE[3], 1])
        kept = {k: v[pick] for k, v in c.items()}
        seen = len(pick)
        # How much darker the picture is than the drawing along each of them: there more hairs stand behind the stroke.
        lacks = cv2.GaussianBlur(left, (0, 0), 0.22 * shot.per_mm)
        short_of = np.clip(map_coordinates(lacks, [at[pick][:, 5:20, 1], at[pick][:, 5:20, 0]], order=1).mean(1), 0, None)

    # ---- a stroke in the picture is one hair, or a few that stand side by side on the lid and lie against each other all the way. Were they to come from further apart
    # and meet in points, they would stand in tents, as a doll's do.
    want = int(PER_MM[upper] * edge.long * (hi - lo))

    def join(root, lead, f):
        """Middle and tip of hairs that set out at `root` and run beside others for a share f of their way."""
        a, b, c, f = kept["root"][lead], kept["mid"][lead], kept["tip"][lead], f[:, None]
        apart = np.where(close, rng.uniform(0.0, 0.6, len(a)), rng.uniform(0.6, 1.3, len(a)))[:, None]
        tip = (1 - f) ** 2 * a + 2 * f * (1 - f) * b + f**2 * c + np.where(close, 0.03, 0.12 + 0.55 * alone)[:, None] * rng.normal(size=a.shape) + apart * (root - a)
        return a + f * (b - a) + (0.5 + 0.5 * apart + 0.12 * rng.normal(size=(len(a), 1))) * (root - a) + (np.where(close, 0, 0.30 * alone)[:, None] * rng.normal(size=a.shape)), tip

    group, free = np.arange(seen), np.ones(seen, bool)
    tree = cKDTree(kept["tip"]) if seen else None
    for i in np.argsort(-kept["long"]):
        if not free[i]:
            continue
        free[i] = False
        near = np.array([j for j in tree.query_ball_point(kept["tip"][i], 0.6) if free[j] and np.linalg.norm(kept["mid"][j] - kept["mid"][i]) < 1.3], int)
        if len(near):  # these run to a point together when they are wet; dry, each keeps the shape it was read with
            free[near], group[near] = False, i
    # The darker a stroke is than the hair drawn for it, the more stand behind it.
    # They stand closest toward the outer corner.
    thick_ = lambda t: np.interp(t, [-0.08, -0.03, 0.03, 0.10, 0.35, 0.65, 0.85], [0.1, 0.2, 0.4, 0.5, 1.8, 1.4, 0.35]) if upper else np.interp(t, [0.2, 0.6, 0.9], [1.1, 1.0, 0.8])
    behind = BEHIND[upper] * thick_(kept["t"]) * np.interp(kept["long"] / np.maximum(usual(kept["t"]), 1), [0.4, 1.0], [0.4, 1.2]) + np.clip(short_of * np.sqrt(2 * np.pi) * 0.22 / width, 0, 3)
    if follows is not None:  # those that stand together were followed one by one
        behind *= 0.9 if upper else 0.8
    elif not upper:  # a stroke of a coarse picture is two or three that lie together, and `in_a_row` has made as many of it. More of them make spikes, as mascara does.
        behind = np.clip(0.5 * much, 0, 0.8)
    lead = np.repeat(np.arange(seen), (behind + rng.random(seen)).astype(int))
    lead = rng.permutation(lead)[: max(0, int(2.8 * want) - seen)]
    m = len(lead)
    alone = np.interp(kept["t"][lead], SINGLE[0], [1, 0]) if upper else np.zeros(m)
    close = rng.random(m) < SPIKES * (1 - 0.85 * alone)
    apart = np.where(close, 0.07, 0.26 + 0.24 * alone)  # most stand close to it, some come from further along
    t = np.clip(kept["t"][lead] + apart * rng.normal(size=m) / edge.long, lo, hi)
    off = np.clip(kept["off"][lead] + 1.4 * apart * rng.normal(size=m), 0, 1.4)
    more = {"t": t, "off": off, "root": edge.at(t, off)[0], "slim": rng.uniform(0.50, 0.95, m) * (1 - (1 - SINGLE[3]) * alone), "group": group[lead], "young": np.zeros(m, bool)}
    f = rng.uniform(0.70 if follows is None else 0.80, 1.0, m)
    more["mid"], more["tip"] = join(more["root"], lead, f)
    more["long"] = f * kept["long"][lead]

    # ---- the undergrowth: new hairs a few millimetres long. No picture shows them one by one, but between the roots it is dark with them.
    m = int(UNDER[upper] * want)
    t = lo + (hi - lo) * rng.random(3 * m)
    dense = np.interp(t, [-0.08, -0.03, 0.03, 0.10, 0.35, 0.65, 0.85], [0.2, 0.8, 3.1, 3.7, 2.6, 1.4, 0.35]) if upper else thick_(t)
    t, off = t[rng.random(3 * m) * 2.4 < dense][:m], 1.3 * rng.random(m) ** 1.7  # most of them right at the edge
    m, off = len(t), off[: len(t)]
    root, _, out, _ = edge.at(t, off)
    turn = np.clip(np.arctan2(out[:, 0] * side, np.maximum(out[:, 2], 0.2)), -0.6, 0.95) + np.radians(np.interp(t, [0.55, 0.75], [24, 13])) * rng.normal(size=m)
    rise = np.radians(sets_out(t) + rng.uniform(-6, 26, m) * (1 if upper else -1))
    long = (0.7 + 4.2 * rng.random(m) ** 1.5) * (1.0 if upper else 0.5)
    mid, tip = shape(root, side, turn, np.radians(13) * rng.normal(size=m), rise, rise + np.radians(rng.uniform(5, 45, m)) * (1 if upper else -1), long)
    under = {"t": t, "off": off, "root": root, "mid": mid, "tip": tip, "long": long, "slim": rng.uniform(0.34, 0.64, m) * np.interp(t, [0.6, 0.84], [1.0, 0.7]), "group": np.full(m, -1), "young": np.ones(m, bool)}

    kept["group"], kept["young"] = group, np.zeros(seen, bool)
    out = {k: np.concatenate([kept[k], more[k], under[k]]) for k in under}
    n = len(out["t"])
    out["radius"] = 0.5 * SLENDER[upper] * width * out["slim"] * rng.uniform(0.94, 1.06, n)
    # Wet, whole spikes run together, two or three to a point.
    out["wet"] = out["tip"].copy()
    line = np.argsort(out["t"])
    for a in range(0, n, 7):
        m = line[a : a + 7]
        out["wet"][m] = 0.12 * out["tip"][m] + 0.88 * out["tip"][m].mean(0)
    out["seen"] = seen
    return out


def habits(shots: list, log=print) -> tuple[float, ...]:
    """How somebody's upper lashes differ from the usual ones: how many degrees higher those beside the temple set out, and end, how long they are against the usual ones, and how long all the
    others are. The usual ones hang down at the temple before they level out; one whose lashes leave the lid level would look tired with them. Her picture decides, both eyes together: whose
    lashes lie best along its strokes."""
    told = lambda h: float(np.mean([grow_lid(*q, np.random.default_rng(7), habit=h, judge=True).mean() for q in shots]))
    first = told(USUAL)
    had, best = first, USUAL
    for _ in range(3):
        for k, ways in ((3, LENGTHS), (2, LENGTHS), (0, RAISED), (1, RAISED)):
            tried = [(told(h), h) for h in (tuple(w if i == k else best[i] for i in range(4)) for w in ways)]
            had, best = max(tried + [(had, best)])
    log(f"[lashes] those beside the temple set out {best[0]:+.0f} and end {best[1]:+.0f} degrees higher than usual and are {best[2]:.2f} times as long, the others {best[3]:.2f}: "
        f"they lie on {had:.2f} of her strokes, usual ones on {first:.2f}")
    return best


def tie(head: Head, side: str, world: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The body's triangle nearest to each root, for whoever draws these lashes without the fine lids."""
    centre = head.eyes[side][0]
    keep = (np.linalg.norm(head.x - centre, axis=1) < 0.034) & (head.groups["skin_exterior"] > 0.99) & (head.groups["eye_sockets"] < 0.01)
    patch = head.patch(keep)
    t, b, _ = patch.nearest(world)
    return patch.tris[t], b, patch.at(t, b)[0]


# What the page makes of a hair of each absorption: its light beside that of the skin it stands on is A / skin + B in each colour. Measured on the page itself, in the
# light of a photograph, with web/lab/eyes/hairtone.js; to be measured anew when the light on hairs changes in web/lab/hair. In amounts of light (`unfilm`).
ABSORBS = np.array([0.005, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 8.0])
BROWN = np.array([0.52, 0.80, 1.30])  # what brown lashes absorb: less coloured than the pigment itself ([.42, .70, 1.37], d'Eon et al. 2011), for they are the darkest hair there is and wear dust, grease or paint; seen beside a photograph, 31 December
WEIGH = np.array([0.2, 0.5, 0.3])  # of the colours in how dark something is
PALER = 2.8
SEEN = {
    # A hair of the brows is a filter over the skin beneath it and has only white shine of its own (short.js): a share of .55 exp(-1.7 a) goes through it. Checked on the
    # page with `single`, by how much light one hair takes in all.
    "brow": ([0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186, 0.0186], [0.4908, 0.4785, 0.4625, 0.4321, 0.3771, 0.2873, 0.1668, 0.0562, 0.0064, 0.0001, 0.0]),
    # Lashes as they stand and not made thick, in a picture as coarse as the portrait, read as `Shot.of` reads it (`strokes` in that file): a stroke is a few thin hairs with skin between them.
    "lash": ([0.0021, 0.0026, 0.0035, 0.0040, 0.0073, 0.0205, 0.0146, 0.0128, 0.0126, 0.0125, 0.0125], [0.8809, 0.8772, 0.8743, 0.8719, 0.8343, 0.5564, 0.3329, 0.1590, 0.0778, 0.0680, 0.0666]),
}


def pigment(kind: str, ratio: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """How much a hair must absorb to look, on the page, this dark beside the skin. Read off a picture, so a red that no pigment has stays the red of the picture.
    Where the picture is darker than any hair can be drawn, the absorption follows from the colour before: hair always takes more of the green, and most of the blue."""
    a, b = (np.array(v) for v in SEEN[kind])
    sigma = np.zeros(3)
    for i in range(3):
        curve = a / skin[i] + b
        sigma[i] = np.exp(np.interp(-np.log(ratio[i]), -np.log(curve), np.log(ABSORBS)))
        if i and ratio[i] < 1.35 * curve[-1]:
            sigma[i] = max(min(sigma[i], 2.2), 1.7 * sigma[i - 1])
    return np.clip(sigma, 0.005, 8)


def hue_of(sigma: np.ndarray) -> np.ndarray:
    """The hue of lashes that look as if they absorbed this, for an amount of 1. Much of the red a portrait shows between them is light of the lid, and before a bright wall, where that is not, such lashes
    would glow: none are redder than brown ones. But black ones, and painted ones, are black."""
    t = float(np.clip(np.log(max(sigma[2] / sigma[0], 1.0)) / np.log(BROWN[2] / BROWN[0]), 0.1, 1.0))
    hue = BROWN**t
    return hue / (hue @ WEIGH)


def look_of(kind: str, sigma: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """The other way round: what a hair that absorbs this much looks like beside the skin."""
    a, b = (np.interp(np.log(np.maximum(sigma, 0.005)), np.log(ABSORBS), v) for v in SEEN[kind])
    return a / skin + b


def darkest(kind: str, skin: np.ndarray) -> np.ndarray:
    """What the darkest hair of this kind still sends back beside this skin, on the page: the white shine of its surface, which no pigment takes away."""
    a, b = (np.array(v) for v in SEEN[kind])
    return a[-1] / skin + b[-1]


def make_lashes(name: str, lens: Portrait, eyes: list[tuple[Socket, Strip]], head: Head, close: Path | None, seed: int = 5, log=print) -> tuple[Short, list, dict]:
    """All four lids. Returns the strands, where each stands on the fine lids (place along, which lid, mm above the lash line), and what was measured."""
    rng = np.random.default_rng(seed)
    width, tint = close_look(close, float(np.mean([e.size for e, _ in eyes])), log)
    parts, places, hoods, notes, ratios, darks = [], [], [], {"thickness_mm": {("upper" if k else "lower"): round(v, 3) for k, v in width.items()}}, [], []
    skins = []
    low = [float(np.median(s.show[s.cols.up][(s.cols.t[s.cols.up] > 0.3) & (s.cols.t[s.cols.up] < 0.7)])) < 2.4 for _, s in eyes]  # hardly any of the lid shows: the fold hangs over its lashes
    shots = [Shot.of(lens, eye, hooded, tint, tail_points(strip)) for (eye, strip), hooded in zip(eyes, low)]
    habit = USUAL if any(low) else habits([(shot, lens, eye, Edge.of(strip, True), True, False, width[True]) for shot, (eye, strip) in zip(shots, eyes)], log)
    notes["habit"] = list(habit)
    for i, ((eye, strip), hooded, shot) in enumerate(zip(eyes, low, shots)):
        hoods.append(hooded)
        ratios.append(shot.colour)
        skins.append(shot.skin)
        darks.append(shot.dark)
        for upper in (True, False):
            edge = Edge.of(strip, upper)
            h = grow_lid(shot, lens, eye, edge, upper, hooded, width[upper], rng, habit if upper else USUAL)
            world = {k: h[k] / 1000 + eye.centre for k in ("root", "mid", "tip", "wet")}
            corner, bary, stand = tie(head, eye.side, world["root"])
            F = triangle_frame(head.x[corner])
            local = lambda p: np.einsum("nij,nj->ni", F, p - world["root"])
            parts.append((corner, bary, corner, local(world["mid"]), local(world["tip"]), local(world["wet"]), h["radius"] * 1e-3, h["young"]))
            sign = np.interp(h["t"], edge.t, edge.turned)
            places.append(np.c_[(h["t"] + BEYOND) / (1 + BEYOND), np.full(len(h["t"]), 2 * i + (0 if upper else 1)), h["off"] * np.sign(sign)])
            long = h["long"][~h["young"]]
            notes[f"{eye.side} {'upper' if upper else 'lower'}"] = {
                "hairs": len(h["t"]), "seen": int(h["seen"]), "to_a_mm": round(len(h["t"]) / edge.long / (SPAN[upper][1] - SPAN[upper][0]), 1),
                "length_mm": np.percentile(long, [10, 50, 90]).round(1).tolist(), "spikes_to_a_cm": round(10 * len(np.unique(h["group"][h["group"] >= 0])) / edge.long, 1), "hooded": bool(hooded and upper),
            }
            log(f"[lashes] {eye.side} {'upper' if upper else 'lower'}: {notes[f'{eye.side} ' + ('upper' if upper else 'lower')]}")
    log(f"[lashes] colour against skin, in amounts of light: {np.mean(ratios, 0).round(3).tolist()} in the portrait, {None if tint is None else tint.round(3).tolist()} in the close-up")
    if tint is None or not any(hoods):  # the band at the roots is the darkest thing in a portrait, unless a fold throws its shadow there
        seen, close_ = np.mean(ratios, 0), tint
        tint = seen
        if close_ is not None:  # how dark they are the portrait says; their hue it shows too red, as light that comes through the lid gets between them. Half way to the close-up
            tint = seen[1] * np.sqrt(seen / seen[1] * close_ / close_[1])
    sigma = pigment("lash", tint, np.mean(skins, 0))
    # And a stroke is one to three pixels wide there, with light from both sides in it: beside the photograph, at its own sharpness, hairs have to hold nearly three times the pigment before they are as
    # dark as hers.
    sigma = hue_of(sigma) * float(np.clip(PALER * sigma @ WEIGH, 0.4, 2.4))
    log(f"[lashes] so they absorb {sigma.round(2).tolist()}")
    notes["against_skin"], notes["absorbs"], notes["darkness"] = tint.round(3).tolist(), sigma.round(2).tolist(), round(float(np.mean(darks)), 2)
    c, b, fr, mid, tip, tuft, radius = (np.concatenate([p[i] for p in parts]) for i in range(7))
    pale = np.concatenate([np.where(p[7], 0.75, 1.0) for p in parts])  # new hairs are finer and let more light through
    tone = np.minimum(sigma * (pale * np.exp(0.22 * rng.normal(size=len(c))))[:, None], 8)
    place = np.concatenate(places)
    # The strands are written in this order anyway; sorted here, the places stay beside their hairs.
    k = np.lexsort((c[:, 1], head.glb_of[c[:, 0]].astype(np.int64)))
    return Short("lash", c[k], b[k], fr[k], mid[k], tip[k], tuft[k], radius[k], tone[k], notes), place[k].round(4).tolist(), notes
