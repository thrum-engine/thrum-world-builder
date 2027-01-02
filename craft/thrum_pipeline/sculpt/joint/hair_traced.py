"""Her hair in the picture she was cast with: where it is, where the wall shows through it, which way it runs, what colour it has. And the file of single hairs that the page draws.

What grows on her head is grown from the roots (hair_groom.py), not followed in a picture: no picture shows a whole strand, and hair laid along what one does show was a sheet of lines and no hair. So this
only reads. The picture gives the outline and the run of the hair to hair_outline.py and its colour to hair_groom.py, which writes what came out of it with `write`: own.bin beside the hair and a note in
hair.json, drawn hair by hair by web/lab/hair/strands.js.
"""

from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import film
from .onto_cast import JAW, OVAL, points, project
from .settle_face import BROWS as BROWS_

ROOT = Path(__file__).resolve().parents[3]
HAIR = 0.072  # width of a hair, mm; strands.js has half of it
POINTS = 25  # of each hair; strands.js has the same
SCALE = 0.0125  # mm: the unit places are kept in
STEP = 0.5  # mm of one step along a strand
IN_HER = 1.5  # mm under the skin: as deep a hair may lie, for the two are not known any better
LONGEST = 220.0  # mm that one strand is followed
THIN = 0.1  # of the skin covered: where fewer hairs lie none is followed
ROUND = 6  # points of a lock to either side whose line is the way it goes: its own waves would turn what it holds about
DEEP = 26.0  # mm of hair behind what one sees, where no head is
FINE = 96  # places along each hair that know how light the picture is there, strands.js again: one a millimetre
LIT = 4  # of these points, each so many hold a colour: strands.js again
FRINGE = 3.0, 9.0  # mm behind the hairline: as far as no strand sets out, for the hairs there are read onto the scalp, and from where on hair hides it
ACROSS = 0.35, 0.6  # of the way hair runs is away from the skin beside it: below that it hangs past the face, above it grows out of what one sees
STRAY = 0.1  # radians squared by which single hairs of a strand lean away from it
BROWS = tuple(BROWS_.values())
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)
DARK = 0.02, 0.05, 0.1, 0.2, 0.4, 0.8  # what a hair may absorb, as the page is asked about it


def ease(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def blur(a: np.ndarray, s: float) -> np.ndarray:
    """A bell of so many pixels; a wide one in a smaller copy, where nobody can tell and it takes a tenth of the time."""
    a = np.asarray(a, np.float32)
    k = int(s // 5)
    if k < 2:
        return cv2.GaussianBlur(a, (0, 0), s)
    h, w = a.shape[:2]
    small = cv2.GaussianBlur(cv2.resize(a, (max(2, w // k), max(2, h // k)), interpolation=cv2.INTER_AREA), (0, 0), s / k)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def sampled(m: np.ndarray, at: np.ndarray, beyond: float = 0.0) -> np.ndarray:
    """A map read at many places (pixels, right and down); OpenCV takes no more than 32,000 rows of them at once."""
    m, q = np.asarray(m, np.float32), at.reshape(-1, at.shape[-2] if at.ndim > 2 else 1, 2).astype(np.float32)
    out = np.concatenate([cv2.remap(m, q[i : i + 20000, :, 0], q[i : i + 20000, :, 1], cv2.INTER_LINEAR, borderValue=beyond) for i in range(0, len(q), 20000)])
    return out.reshape(at.shape[:-1])


class View:
    """The picture, its camera, and what lies where in it: skin, laid locks, hair."""

    CELL = 8  # pixels of one cell of the depth maps
    begins = None  # how far away hair beside the face begins, as the pictures from the side have it (hair_sides.begins)
    facing = 1.0  # a picture of the face: beside it hair comes from behind

    def __init__(self, im: np.ndarray, cam: dict, x: np.ndarray, quads: np.ndarray, middle: np.ndarray, locks: np.ndarray):
        self.im, self.cam, self.middle = im, cam, middle
        self.high, self.wide = im.shape[:2]
        self.f = 0.5 * self.high / np.tan(np.radians(cam["fov_y_deg"]) / 2)
        self.mm = cam["metres_away"] * 1000 / self.f
        self.lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        self.light = film.scene(film.linear(np.arange(256)))[im].astype(np.float32)  # what its colours stand for
        self.own = None  # the same where it is the light of hair, once one knows where hair is
        self.axes = [np.asarray(cam[k], float) for k in ("right", "up", "back", "position")]
        # Skin: the front of every patch that looks at the camera, in points that lie close enough to leave no cell without one.
        c = x[quads[(x[quads][:, :, 1] > middle[1] - 0.32).all(1)]]
        n = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
        n *= np.sign(np.median((n * (c.mean(1) - middle))[c.mean(1)[:, 1] > middle[1]].sum(1)))
        c = c[(n * (self.axes[3] - c.mean(1))).sum(1) > 0]
        u, v = (a.ravel()[None, :, None] for a in np.meshgrid((np.arange(6) + 0.5) / 6, (np.arange(6) + 0.5) / 6))
        skin = (1 - u) * (1 - v) * c[:, None, 0] + u * (1 - v) * c[:, None, 1] + u * v * c[:, None, 2] + (1 - u) * v * c[:, None, 3]
        near = self.front(skin.reshape(-1, 3))
        self.body = self.up(cv2.morphologyEx(np.isfinite(near).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(np.float32)) > 0.5
        self.skin_cells = near
        self.skin = self.up(self.filled(near, 1.0))
        self.flesh = x, quads
        self.behind(locks)

    def behind(self, locks: np.ndarray) -> None:
        lock = cv2.erode(np.where(np.isfinite(g := self.front(locks)), g, 1e5).astype(np.float32), np.ones((3, 3)))
        self.lock_cells = self.filled(np.where(lock < 1e4, lock, np.inf), 2.2)
        self.lock = self.up(self.lock_cells)
        # And how far away the middle of them is: where a head of hair ends to the side one looks past the middle of it, not past its front.
        uv, z = project(locks, self.cam, self.high)
        h, w = self.lock_cells.shape
        i, j = (uv[:, 1] / self.CELL).astype(int), (uv[:, 0] / self.CELL).astype(int)
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        sums, count = np.zeros((h, w)), np.zeros((h, w))
        np.add.at(sums, (i[ok], j[ok]), z[ok] * 1000)
        np.add.at(count, (i[ok], j[ok]), 1)
        self.amid = self.up(self.filled(np.where(count > 0, sums / np.maximum(count, 1), np.inf), 4.0))

    def within(self, x: np.ndarray, low: float) -> np.ndarray:
        """Which of these points, in mm from the middle of the head, lie in her body below the height `low`: no hair one sees goes there, and the shade of one that did would lie on the skin before it."""
        if isinstance(self.flesh, tuple):
            skin, quads = self.flesh
            n = np.zeros_like(skin)
            c = np.cross(skin[quads[:, 2]] - skin[quads[:, 0]], skin[quads[:, 3]] - skin[quads[:, 1]])
            for k in range(4):
                np.add.at(n, quads[:, k], c)
            some = np.unique(quads)
            some = some[abs(skin[some, 1] - self.middle[1]) < 0.9]
            p, n = (skin[some] - self.middle) * 1000, unit(n[some])
            self.flesh = SimpleNamespace(tree=cKDTree(p), p=p, n=n * np.sign(np.median((n * (p - p.mean(0))).sum(1))))
        out = np.zeros(x.shape[:-1], bool)
        i = np.flatnonzero((x[..., 1] < low).ravel())
        q = x.reshape(-1, 3)[i]
        far, k = self.flesh.tree.query(q, distance_upper_bound=60.0)
        ok = np.isfinite(far)
        out.reshape(-1)[i[ok]] = ((q[ok] - self.flesh.p[k[ok]]) * self.flesh.n[k[ok]]).sum(1) < -IN_HER
        return out

    def front(self, x: np.ndarray) -> np.ndarray:
        """Millimetres from the camera to the nearest of these points, in every cell; none: infinite."""
        uv, z = project(x, self.cam, self.high)
        h, w = self.high // self.CELL, self.wide // self.CELL
        i, j = (uv[:, 1] / self.CELL).astype(int), (uv[:, 0] / self.CELL).astype(int)
        ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
        g = np.full((h, w), np.inf)
        np.minimum.at(g, (i[ok], j[ok]), z[ok] * 1000)
        return g

    @staticmethod
    def filled(g: np.ndarray, s: float) -> np.ndarray:
        """The same, smooth, and with the nearest values where there were none."""
        ok = np.isfinite(g)
        v, o = np.where(ok, g, 0).astype(np.float32), ok.astype(np.float32)
        out, have = np.zeros_like(v), np.zeros_like(v)
        for k in (s, 2 * s, 4 * s, 8 * s, 16 * s):
            q = blur(o, k)
            take = np.clip(q * 4, 0, 1) * (1 - have)
            out, have = out + take * blur(v, k) / np.maximum(q, 1e-6), have + take
        return out / np.maximum(have, 1e-6)

    def up(self, g: np.ndarray) -> np.ndarray:
        x, y = np.meshgrid((np.arange(self.wide, dtype=np.float32) + 0.5) / self.CELL - 0.5, (np.arange(self.high, dtype=np.float32) + 0.5) / self.CELL - 0.5)
        return cv2.remap(np.asarray(g, np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def lifted(self, at: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Places in the picture that lie z mm away, in mm from the middle of the head."""
        r, u, b, p = self.axes
        m = z / 1000
        return (p + r * ((at[..., 0] - 0.5 * self.wide) / self.f * m)[..., None] - u * ((at[..., 1] - 0.5 * self.high) / self.f * m)[..., None] - b * m[..., None] - self.middle) * 1000


def hair_in(v: View) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where there is hair: the mass of it, single hairs before the wall, and the face."""
    L, a, b = (v.lab[..., k] for k in range(3))
    wall = (L > 90) & (np.hypot(a, b) < 7)
    v.points = p = points(v.im, 6)
    face = np.zeros(L.shape, np.uint8)
    cv2.fillPoly(face, [np.rint(p[list(OVAL)]).astype(np.int32)], 1)
    within = cv2.distanceTransform(face, cv2.DIST_L2, 5) * v.mm
    chin, mid = p[152, 1], p[1, 0]
    y, x = np.mgrid[: v.high, : v.wide].astype(np.float32)
    warm = b / np.maximum(L, 1)
    # Skin is smooth and hair is not, whatever the light: the neck is what hangs together smoothly below the chin.
    rough = blur(abs(L - blur(L, 0.4 / v.mm)), 1.5 / v.mm)
    throat = L[int(chin + 12 / v.mm) : int(chin + 30 / v.mm), int(mid - 15 / v.mm) : int(mid + 15 / v.mm)]
    calm = cv2.erode(((rough < 1.7) & v.body & (y > chin - 8 / v.mm) & ((L > 0.62 * np.median(throat)) | (warm < 0.5))).astype(np.uint8), np.ones((3, 3)), iterations=2)  # hair in its own shade is calm too
    n, parts = cv2.connectedComponents(calm)
    most = np.bincount(parts[int(chin + 12 / v.mm) : int(chin + 30 / v.mm), int(mid - 15 / v.mm) : int(mid + 15 / v.mm)].ravel(), minlength=n)
    most[0] = 0
    neck = cv2.dilate((parts == most.argmax()).astype(np.uint8), np.ones((3, 3)), iterations=int(1.6 / v.mm)) > 0 if most.max() else np.zeros(L.shape, bool)
    neck &= (L > 0.62 * np.median(throat)) | (warm < 0.5)  # as far as it has the look of skin: the first of the hair beside it is the darkest of all
    # From the chin down to there is the shade under it.
    jaw = p[list(JAW)]
    low = np.interp(x[0], *jaw[np.argsort(jaw[:, 0])].T, left=-1e9, right=-1e9)
    shade = (y > low - 3 / v.mm) & (y < chin + 16 / v.mm) & (abs(x - mid) < 0.5 * np.ptp(jaw[:, 0]) - 14 / v.mm) & v.body
    never = (neck | shade) & (face == 0)
    told = np.full(L.shape, cv2.GC_PR_FGD, np.uint8)
    told[wall | never | ((within > 6) & (y > p[151, 1] - 4 / v.mm))] = cv2.GC_BGD
    sure = (face == 0) & ~wall & ~never & (warm > 0.52) & (L < 66) & (L > 12)
    told[cv2.erode(sure.astype(np.uint8), np.ones((3, 3)), iterations=2) > 0] = cv2.GC_FGD
    half = (v.wide // 2, v.high // 2)
    small = cv2.resize(told, half, interpolation=cv2.INTER_NEAREST)
    cv2.setRNGSeed(1)
    cv2.grabCut(cv2.resize(v.im, half, interpolation=cv2.INTER_AREA), small, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    hair = blur(cv2.resize(((small == 1) | (small == 3)).astype(np.float32), (v.wide, v.high), interpolation=cv2.INTER_LINEAR), 0.25 / v.mm) > 0.5
    # An ear between the locks is smooth and paler in colour than they are, like all skin.
    sides = np.zeros(L.shape, np.uint8)
    for k in (234, 454):
        cv2.circle(sides, tuple(np.rint(p[k]).astype(int).tolist()), round(32 / v.mm), 1, -1)
    ear = (rough < 1.9) & v.body & (sides > 0) & (blur(b, 0.4 / v.mm) / np.maximum(blur(L, 0.4 / v.mm), 1) < 0.58) & (L > 34) & (face == 0)
    ear = cv2.morphologyEx(ear.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)), iterations=max(1, round(0.6 / v.mm)))
    _, parts, size, _ = cv2.connectedComponentsWithStats(ear)
    large = size[:, 4] > 25 / v.mm**2
    large[0] = False
    large_ear = large[parts]
    hair &= cv2.dilate(large_ear.astype(np.uint8), np.ones((3, 3)), iterations=round(0.8 / v.mm)) == 0
    _, parts, size, _ = cv2.connectedComponentsWithStats((hair & ~wall & ~never).astype(np.uint8))
    large = size[:, 4] > 60 / v.mm**2
    large[0] = False
    mass = large[parts]
    # Before the wall even the palest line is a hair; the wall itself is nowhere quite as white as everywhere.
    far = blur(np.where(wall, L, 0).astype(np.float32), 4 / v.mm) / np.maximum(blur(wall.astype(np.float32), 4 / v.mm), 0.05)
    v.ear = cv2.dilate(large_ear.astype(np.uint8), np.ones((3, 3)), iterations=round(3 / v.mm)) > 0
    return mass, ~v.body & ~mass & ((L < 89) | (blur(L, 0.08 / v.mm) < far - 1.6)), face > 0


def shines(v: View, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of each pixel is wall that shines through between hairs, and the picture without it. The wall is white and hair is not, so the blue in a pixel says how much of it is wall."""
    seen = film.linear(np.arange(256))[v.im].astype(np.float32)
    inner = cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=round(5 / v.mm)) > 0
    blue = 1.15 * float(np.median(seen[inner][:, 2] / np.maximum(seen[inner][:, 0], 1e-3)))
    wall = cv2.distanceTransform((~((v.lab[..., 0] > 90) & ~v.body)).astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    through = np.clip((seen[..., 2] - blue * seen[..., 0]) / (1 - blue), 0, 0.97) * ease(9, 4, wall)
    light = film.scene(np.clip((seen - through[..., None]) / (1 - through[..., None]), 0.002, 1)).astype(np.float32)
    # Its colour is that of the hair further in, and it is darker than that, as single hairs before the wall are: what the wall leaves of a pixel says little of either.
    mean = np.dstack([blur(v.light[..., c] * inner, 7 / v.mm) for c in range(3)]) / np.maximum(blur(inner.astype(np.float32), 7 / v.mm), 1e-3)[..., None]
    bright, usual = light @ LUM, np.maximum(mean @ LUM, 1e-4)
    own = mean * (np.minimum(bright, (1.2 - 0.4 * ease(0.1, 0.4, through)) * usual) / usual)[..., None]
    k = ease(0.03, 0.14, blur(through.astype(np.float32), 0.2 / v.mm))[..., None]
    return through.astype(np.float32), (v.light * (1 - k) + own * k).astype(np.float32)


def alone(v: View, mass: np.ndarray, through: np.ndarray, light: np.ndarray) -> np.ndarray:
    """The light of the picture where it is that of hair. At the border of the mass a pixel shows cheek or wall as well, and strands that took its colour were white lines: it takes the nearest that is hair."""
    L, warm = blur(v.lab[..., 0], 0.1 / v.mm), blur(v.lab[..., 2], 0.1 / v.mm) / np.maximum(blur(v.lab[..., 0], 0.1 / v.mm), 1)
    edge = cv2.distanceTransform(mass.astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    usual = blur(warm * mass, 4 / v.mm) / np.maximum(blur(mass.astype(np.float32), 4 / v.mm), 0.05)
    hairy = mass & (edge > 0.35) & (through < 0.6) & ((warm > 0.72 * usual) | (L < 38) | (edge > 9) | (through > 0.05))
    _, near = cv2.distanceTransformWithLabels((~hairy).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    flat = np.zeros((near.max() + 1, 3), np.float32)
    flat[near[hairy]] = light[hairy]
    # A single hair before the wall is finer than a pixel and so mostly wall: it has the colour of those it comes from.
    fill = np.zeros_like(v.light)
    have = np.zeros(mass.shape, np.float32)
    for s in (3, 8, 20, 60):
        b = blur(hairy.astype(np.float32), s / v.mm)
        take = np.clip(b * 6, 0, 1) * (1 - have)
        fill += (take / np.maximum(b, 1e-6))[..., None] * np.dstack([blur(light[..., c] * hairy, s / v.mm) for c in range(3)])
        have += take
    return np.where(mass[..., None], np.where(hairy[..., None], light, flat[near]), fill / np.maximum(have, 1e-6)[..., None]).astype(np.float32)


def sparse(v: View, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much of the skin beside the mass is covered by single hairs: a hairline is no edge. Read from how much darker it is there than skin further in, as a share of how much darker hair is. And how many
    hairs to a millimetre that takes, there and along the first millimetres of the mass."""
    p, L = v.points, blur(v.lab[..., 0], 0.2 / v.mm)
    away = cv2.distanceTransform((~mass).astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    brows = np.zeros(mass.shape, np.uint8)
    for ids in BROWS:
        cv2.fillPoly(brows, [cv2.convexHull(np.rint(p[list(ids)]).astype(np.int32))], 1)
    brows = cv2.distanceTransform(1 - brows, cv2.DIST_L2, 5) * v.mm < 6
    skin = ~mass & v.body & ~brows
    # Of the forehead, and of the temples as far down as the eyes: below that hair hangs over the edge of the face, and what is dark there is its shade.
    ends = sorted((p[list(ids), 0].min(), p[list(ids), 0].max()) for ids in BROWS)
    brow, eye = min(p[105, 1], p[334, 1]) - 12 / v.mm, 0.5 * (p[33, 1] + p[263, 1]) + 6 / v.mm
    low = np.interp(np.arange(v.wide), [ends[0][0] - 2 / v.mm, ends[0][0] + 8 / v.mm, ends[-1][1] - 8 / v.mm, ends[-1][1] + 2 / v.mm], [eye, brow, brow, eye])
    skin &= np.arange(v.high)[:, None] < low[None]
    mean = lambda m: blur(L * m, 8 / v.mm) / np.maximum(blur(m.astype(np.float32), 8 / v.mm), 0.02)
    bare, hair = mean(skin & (away > 5)), mean(cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=round(2 / v.mm)) > 0)
    covered = np.clip(((bare - L) / np.maximum(bare - hair, 12) - 0.12) / 0.88, 0, 1)
    soft = np.where(skin & (away < 6), covered * ease(6, 3, away), 0).astype(np.float32)
    deep = cv2.distanceTransform((~skin).astype(np.uint8), cv2.DIST_L2, 5) * v.mm  # into the mass, from the skin that is bare
    # But at the edge of the face there is no more skin to read them onto: there the strands come up to it.
    v.rim = (ease(*FRINGE[::-1], deep) * ease(0.5, 3.0, cv2.distanceTransform(v.body.astype(np.uint8), cv2.DIST_L2, 5) * v.mm)).astype(np.float32)
    # Down the temples hair hangs past the face, if it runs along its edge, and the skin it hides there is dark.
    v.rim *= np.maximum(ease(-6 / v.mm, 0, min(p[105, 1], p[334, 1]) - np.arange(v.high, dtype=float))[:, None], ease(*ACROSS, across(v, mass, deep))).astype(np.float32)
    share = np.where(mass, np.minimum(np.maximum(covered, ease(1, 8, deep)), 0.7 + 0.3 * ease(0, 5, deep)), np.minimum(soft, 0.7)) * (1 - v.rim) ** 1.5  # what stands at the very edge is read onto the scalp, every hair of it
    v.deep = np.where(mass, deep, 0).astype(np.float32)
    v.stain = np.where(mass, np.maximum(0.15 * covered, ease(5, 13, deep)), 0.1 * soft).astype(np.float32)  # the rest of what makes it darker there lies on the skin: shade, and hairs too fine to draw
    return soft, (-np.log(1 - np.minimum(share, 0.98)) / (0.5 * HAIR) * (1 + 40 * ease(7, 15, deep))).astype(np.float32)


def across(v: View, mass: np.ndarray, deep: np.ndarray) -> np.ndarray:
    """How far hair beside the bare skin runs away from it, 1, or along it, 0."""
    within = np.where(mass, ease(1.0, 2.5, cv2.distanceTransform(mass.astype(np.uint8), cv2.DIST_L2, 5) * v.mm) * ease(14, 9, deep), 0).astype(np.float32)
    g = blur(v.lab[..., 0], 0.15 / v.mm)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    c, s, e = (blur(w * within, 4 / v.mm) for w in (gy * gy - gx * gx, -2 * gx * gy, gx * gx + gy * gy))  # the way of the hair, as cosine and sine of twice the angle
    d = blur(np.minimum(deep, 30).astype(np.float32), 2.5 / v.mm)
    nx, ny = cv2.Sobel(d, cv2.CV_32F, 1, 0), cv2.Sobel(d, cv2.CV_32F, 0, 1)
    k = np.maximum(nx * nx + ny * ny, 1e-9)
    return np.sqrt(np.clip(0.5 + 0.5 * (c * (nx * nx - ny * ny) + s * 2 * nx * ny) / (np.maximum(np.hypot(c, s), 1e-6) * k), 0, 1)).astype(np.float32)


def inward(v: View, mass: np.ndarray) -> np.ndarray:
    """The colour of hair, and along the hairline that of the hair further in. There the picture shows skin between single hairs, and hairs that took the colour of both lay on the forehead as pale ribbons. How
    dark the edge is as a whole is the business of what lies on the scalp (face_traced.py)."""
    sure = (mass & (v.rim < 0.001)).astype(np.float32)
    out, have = np.zeros_like(v.own), np.zeros(mass.shape, np.float32)
    for s in (4, 10, 30):
        b = blur(sure, s / v.mm)
        take = np.clip(b * 6, 0, 1) * (1 - have)
        out += (take / np.maximum(b, 1e-6))[..., None] * np.dstack([blur(v.own[..., c] * sure, s / v.mm) for c in range(3)])
        have += take
    k = (v.rim * np.minimum(have, 1))[..., None]
    return v.own * (1 - k) + out / np.maximum(have, 1e-6)[..., None] * k


def spread(v: View, locks: np.ndarray, live: np.ndarray, mass: np.ndarray) -> np.ndarray:
    """The laid locks, spread or drawn in until from the front they reach as far to every side as the hair in the picture: what it does not show has to belong to the same head of hair."""
    c = project(v.middle[None], v.cam, v.high)[0][0]
    far = lambda uv: (np.degrees(np.arctan2(c[1] - uv[:, 1], uv[:, 0] - c[0])) % 360, np.linalg.norm(uv - c, axis=1) * v.mm)
    ink = np.argwhere(cv2.resize(mass.astype(np.uint8), (v.wide // 4, v.high // 4), interpolation=cv2.INTER_AREA) > 0)[:, ::-1] * 4.0 + 2
    hers, ours = far(ink), far(project(locks[live] / 1000 + v.middle, v.cam, v.high)[0])
    bins, k, least = 72, np.full(72, np.nan), np.zeros(72)
    whole = np.minimum(ink, [v.wide, v.high] - ink).min(1) > 1.5 / v.mm
    for b in range(bins):
        near = [abs((a - (b + 0.5) * 360 / bins + 180) % 360 - 180) < 5 for a, _ in (hers, ours)]
        q = [r[n] for (_, r), n in zip((hers, ours), near)]
        if 200 < (b + 0.5) * 360 / bins < 340:
            k[b] = 1  # what hangs is cut by the picture's lower border, and by no other measure known
        elif min(len(q[0]), len(q[1])) > 40 and whole[near[0]][q[0] > np.percentile(q[0], 97)].mean() > 0.6:  # and so may the top be; there the sides of it tell
            k[b] = np.clip(np.percentile(q[0], 98) / np.percentile(q[1], 96), 0.8, 1.3)
        elif min(len(q[0]), len(q[1])) > 40:  # cut off: it reaches that far at least
            least[b] = np.clip(np.percentile(q[0], 98) / np.percentile(q[1], 96), 0.8, 1.3)
    known = np.flatnonzero(np.isfinite(k))
    k = np.maximum(np.interp(np.arange(bins), known, k[known], period=bins), least)
    at = (np.arange(-2, 3))
    k = sum(np.roll(k, int(i)) * w for i, w in zip(at, (0.1, 0.25, 0.3, 0.25, 0.1)))
    a = np.degrees(np.arctan2(locks[..., 1], locks[..., 0])) % 360 / (360 / bins) - 0.5
    i = np.floor(a).astype(int)
    f = a - i
    much = k[i % bins] * (1 - f) + k[(i + 1) % bins] * f
    w = ease(20, 75, np.hypot(locks[..., 0], locks[..., 1]))
    print(f"[strands] the older hair is spread {k.min():.2f} to {k.max():.2f} times to reach as far as hers", flush=True)
    return locks * (1 + (much - 1) * w)[..., None]


def runs(v: View, mass: np.ndarray, single: np.ndarray, soft: np.ndarray, locks: np.ndarray, live: np.ndarray) -> tuple[np.ndarray, ...]:
    """Which way hair runs at every pixel, as cosine and sine of twice the angle and as long as it is sure, and the way from root to tip as the laid locks have it."""
    L = v.lab[..., 0]
    dense = mass | (soft > THIN)
    inner = np.where(dense, ease(0, 0.6, cv2.distanceTransform(dense.astype(np.uint8), cv2.DIST_L2, 5) * v.mm), 1.0).astype(np.float32) * (dense | single)  # the border of the face is no strand
    g = blur(L, 0.09 / v.mm)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    c = s = 0
    for wide, much in ((0.28, 1.0), (0.8, 0.6), (2.5, 0.25)):
        p, q, t = (blur(w * inner, wide / v.mm) for w in (gx * gx - gy * gy, 2 * gx * gy, gx * gx + gy * gy))
        k = much / (t + 6.0)
        c, s = c - p * k, s - q * k
    # Along the hairline what one sees best is the border of it, and no hair runs along that: they go the way of the hair they grow into.
    sure = (mass & (v.deep > 5)).astype(np.float32)
    within = blur(sure, 6 / v.mm)
    far = ease(6, 2, v.deep) * dense * ease(0.01, 0.1, within)
    c, s = (w + (blur(w * sure, 6 / v.mm) / np.maximum(within, 1e-3) - w) * far * 0.85 for w in (c, s))
    a, b = (w[live[:, 1:]] for w in (locks[:, :-1], locks[:, 1:]))
    (ua, z), (ub, _) = project(a, v.cam, v.high), project(b, v.cam, v.high)
    h, w = v.lock_cells.shape
    i, j = (ua[:, 1] / v.CELL).astype(int), (ua[:, 0] / v.CELL).astype(int)
    ok = (i >= 0) & (i < h) & (j >= 0) & (j < w)
    ok[ok] &= z[ok] * 1000 < v.lock_cells[i[ok], j[ok]] + 14
    d = np.zeros((h, w, 2), np.float32)
    np.add.at(d, (i[ok], j[ok]), (ub - ua)[ok].astype(np.float32))
    d = np.dstack([blur(d[..., k], 3.0) for k in (0, 1)])
    d /= np.linalg.norm(d, axis=2, keepdims=True) + 1e-3
    return c.astype(np.float32), s.astype(np.float32), v.up(d[..., 0]), v.up(d[..., 1] + 0.15)


def frames(locks: np.ndarray, side: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where on its lock every point of a hair is held, and the lock's own axes there: along, beside, above. The same lines are in strands.js."""
    K, c = locks.shape[1], hold[:, 0].astype(int)[:, None]
    f = np.clip(hold[:, 1:2] + hold[:, 2:3] * np.arange(POINTS)[None], 0, K - 1)
    i = np.minimum(f.astype(int), K - 2)
    t = (f - i)[..., None]
    line = lambda q, k: q[c, np.clip(i + k, 0, K - 1)] * (1 - t) + q[c, np.clip(i + 1 + k, 0, K - 1)] * t
    w = unit(line(locks, ROUND) - line(locks, -ROUND))
    s = line(side, 0) + line(side, ROUND // 2) + line(side, -(ROUND // 2))
    s = unit(s - w * (s * w).sum(-1, keepdims=True))
    return line(locks, 0), np.stack([w, s, np.cross(w, s)], -2)


TAKE = """async name=>{const l=beside.stage.others.hair.long,r=beside.renderer,u=l.uniforms,out={middle:u.skullMiddle.value.toArray(),toHead:u.toHead.value.elements.slice(),wide:l.shape.width,high:l.shape.height,points:l.size.points,count:u.clumps.value};
  const s=beside.stage.surface,M=u.toHead.value.elements,m=out.middle,P=new Float32Array(3*s.count);for(let v=0;v<s.count;v++){const o=s.pose(v),x=s.p[o],y=s.p[o+1],z=s.p[o+2];for(let a=0;a<3;a++)P[3*v+a]=1e3*(M[a]*x+M[4+a]*y+M[8+a]*z+M[12+a]-m[a])}
  const text=a=>{const b=new Uint8Array(a.buffer);let t='';for(let i=0;i<b.length;i+=32768)t+=String.fromCharCode(...b.subarray(i,i+32768));return btoa(t)};out.skin=text(P);out.grows=text(beside.stage.body.geometry.attributes.scalp.array.slice());
  for(const k of [0,1]){const a=new Float32Array(4*l.shape.width*l.shape.height);await r.readRenderTargetPixelsAsync(l.shape,0,0,l.shape.width,l.shape.height,a,undefined,k);
    const b=new Uint8Array(a.buffer);let t='';for(let i=0;i<b.length;i+=32768)t+=String.fromCharCode(...b.subarray(i,i+32768));out[k]=btoa(t)}
  return out}"""


def settled(page) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where the locks hang on the page once they have come to rest: their points, in mm from the middle of the head, the side of each there, and that middle."""
    q = page.page.evaluate(TAKE)
    place, side = (np.frombuffer(base64.b64decode(q[str(k)]), "<f4").reshape(q["high"], q["wide"], 4)[..., :3].astype(float) for k in (0, 1))
    K, n, M = q["points"], q["count"], np.array(q["toHead"]).reshape(4, 4).T
    c = np.arange(n)
    row, col = (c % q["high"])[:, None], (c // q["high"])[:, None] * K + np.arange(K)[None]
    skin, grows = np.frombuffer(base64.b64decode(q["skin"]), "<f4").reshape(-1, 3).astype(float), np.frombuffer(base64.b64decode(q["grows"]), np.uint8).reshape(-1, 4)[:, 0]
    return (place[row, col] @ M[:3, :3].T + M[:3, 3] - q["middle"]) * 1000, side[row, col] @ M[:3, :3].T, np.array(q["middle"]), skin, grows


def growing(v: View, skin: np.ndarray, grows: np.ndarray) -> np.ndarray:
    """How thick hair grows at every point of the body's surface: as it was, and no further into the face than the picture shows."""
    uv, z = project(skin / 1000 + v.middle, v.cam, v.high)
    ok = (uv > 2).all(1) & (uv[:, 0] < v.wide - 2) & (uv[:, 1] < v.high - 2)
    i, j = np.clip((uv[:, 1] / v.CELL).astype(int), 0, v.skin_cells.shape[0] - 1), np.clip((uv[:, 0] / v.CELL).astype(int), 0, v.skin_cells.shape[1] - 1)
    ok &= z * 1000 < v.skin_cells[i, j] + 3
    there = sampled(blur(v.stain, 0.8 / v.mm), uv[None].transpose(1, 0, 2))[:, 0]
    return np.where(ok, np.minimum(grows, 255 * there), grows).round().astype(np.uint8)


ASK = """async([cols,dark,lit])=>{const l=beside.stage.others.hair.long,o=l.own,r=beside.renderer,u=o.uniforms,w=%d*cols,h=4096,out=[],keep=['ownAbsorbs','ownLook','ownTint'].map(k=>[u[k],u[k].value.clone()]),was=[u.ownSun.value,u.ownDyed.value],target=r.getRenderTarget();
  const read=async(s,sun,look)=>{u.ownAbsorbs.value.set(s,s,s);u.ownSun.value=sun;u.ownLook.value.set(...look,0);u.ownTint.value.set(1,1,1);u.ownDyed.value=0;const t=r.getRenderTarget();l.render(l.sheet,o.paint,o.colour);r.setRenderTarget(t);
    const a=new Uint16Array(4*w*h);await r.readRenderTargetPixelsAsync(o.colour,0,0,w,h,a);const b=new Uint8Array(a.buffer);let x='';for(let i=0;i<b.length;i+=32768)x+=String.fromCharCode(...b.subarray(i,i+32768));return btoa(x)};
  for(const s of dark)out.push(await read(s,1,[0,0,0]));out.push(await read(1e-6,0,[1,0,0]),await read(1e-6,0,[0,1,0]));
  for(const [k,v] of keep)k.value.copy(v);[u.ownSun.value,u.ownDyed.value]=was;r.setRenderTarget(target);return out}""" % POINTS


def coloured(page, v: View, x: np.ndarray, kind: np.ndarray, mass: np.ndarray, columns: int = 8) -> tuple[dict, np.ndarray]:
    """How dark her hair is and how much of each light it gives back, so that the page comes as near to the picture as it can by that alone; and what the picture then shows more or less of each colour, as a
    map of the picture: in doublings."""
    from scipy.optimize import least_squares

    a = [np.frombuffer(base64.b64decode(t), "<f2").reshape(4096, columns, POINTS, 4).transpose(1, 0, 2, 3).reshape(-1, 4).astype(float) for t in page.page.evaluate(ASK, [columns, list(DARK), LIT])]
    n = min(len(x), 4096 * columns)
    a = [b[: n * POINTS] for b in a]
    light = blur(v.own, 0.25 / v.mm)
    uv, _ = project(x[:n].reshape(-1, 3) / 1000 + v.middle, v.cam, v.high)
    inner = cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=max(1, round(0.8 / v.mm))).astype(np.float32)
    ok = (a[0][:, 3] > 0.5) & np.repeat((kind[:n] & 3) == 1, POINTS) & (sampled(inner, uv) > 0.5) & (np.tile(np.arange(POINTS), n) % (POINTS - 1) > 0)
    uv, want = uv[ok], np.stack([sampled(light[..., c], uv[ok]) for c in range(3)], 1).astype(float)
    D, room, white = np.stack([b[ok, :3] for b in a[:6]]), a[6][ok, :3], a[7][ok, :3]
    steps = np.log(DARK)

    def made(s, sun, much, shine, i=slice(None)):
        q = np.clip(np.interp(np.log(s), steps, np.arange(len(DARK))), 0, len(DARK) - 1.001)
        k, f = q.astype(int), q - q.astype(int)
        return np.maximum(sun * np.stack([D[k[c]][i, c] * (1 - f[c]) + D[k[c] + 1][i, c] * f[c] for c in range(3)], 1) + much * room[i] * np.exp(-5.888 * np.sqrt(s)) + shine * white[i], 1e-4)

    some = np.random.default_rng(2).choice(len(want), min(20000, len(want)), replace=False)
    goal = np.log(np.maximum(want[some], 1e-4))
    fit = least_squares(lambda p: np.r_[(np.log(made(np.exp(p[:3]), *np.exp(p[3:]), some)) - goal).ravel(), 20 * (p[3:] - np.log([0.5, 1.2, 0.03]))], np.log([0.05, 0.11, 0.2, 0.5, 1.2, 0.03]), loss="soft_l1", f_scale=0.3, bounds=(np.log([0.021] * 3 + [0.2, 0.5, 0.004]), np.log([0.79] * 3 + [1.5, 3, 0.1])))
    best = np.exp(fit.x)
    left = np.log2(np.maximum(want, 1e-4) / made(best[:3], *best[3:]))
    # Laid out over the picture, a cell to half a millimetre, and smooth over two
    cell = 0.5 / v.mm
    h, w = int(v.high / cell) + 1, int(v.wide / cell) + 1
    i, j = (uv[:, 1] / cell).astype(int), (uv[:, 0] / cell).astype(int)
    total, much = np.zeros((h, w, 3)), np.zeros((h, w))
    np.add.at(total, (i, j), np.clip(left, -4, 4))
    np.add.at(much, (i, j), 1.0)
    out, have = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for s in (3.0, 6, 12, 24, 60):
        b = blur(much.astype(np.float32), s)
        take = np.clip(b * 3, 0, 1) * (1 - have)
        out, have = out + (take / np.maximum(b, 1e-6))[..., None] * blur(total.astype(np.float32), s), have + take
    # How much faster each colour goes than the light as a whole from a dark strand to a bright one beside it
    full, lum = np.log(np.maximum(v.light, 1e-4)), np.array([0.2126, 0.7152, 0.0722], np.float32)
    w_ = np.where(inner > 0.5, 1.0, 0.0).astype(np.float32)
    part = blur(w_, 1.5 / v.mm)
    fine = full - np.dstack([blur(full[..., c] * w_, 1.5 / v.mm) for c in range(3)]) / np.maximum(part, 0.05)[..., None]
    d, e = np.log(np.maximum(v.light @ lum, 1e-4)), fine[inner > 0.5]
    d = (d - blur(d * w_, 1.5 / v.mm) / np.maximum(part, 0.05))[inner > 0.5]
    follows = [float((e[:, c] * d).sum() / (d * d).sum()) for c in range(3)]
    look = {"absorbs": best[:3].round(4).tolist(), "sun": round(best[3], 3), "parts": [round(best[4], 3), round(best[5], 4), 0.0, 1.0], "stray": STRAY, "follows": np.round(follows, 3).tolist()}
    print(f"[strands] absorbs {look['absorbs']}, light {look['sun']}, room {look['parts'][0]}, white {look['parts'][1]}; still off by {np.sqrt((left**2).mean()):.2f} doublings, which the picture's own colours fill; strands by colour {look['follows']}", flush=True)
    return look, out / np.maximum(have, 1e-6)[..., None]


DYES = """([t,look])=>{const o=beside.stage.others.hair.long.own,u=o.uniforms,s=atob(t),n=o.count,K=%d,cols=Math.ceil(n/4096),d=o.dye.image.data;
  for(let i=0;i<n;i++){const c=Math.floor(i/4096),r=i%%4096,a=4*(r*K*cols+c*K);for(let k=0;k<4*K;k++)d[a+k]=s.charCodeAt(4*K*i+k)}o.dye.needsUpdate=true;
  u.ownAbsorbs.value.set(...look.absorbs);u.ownLook.value.set(...look.parts);u.ownSun.value=look.sun;u.ownStray.value=look.stray;u.ownFollows.value.set(...look.follows)}""" % ((POINTS - 1) // LIT + 1)


# A picture of this size is drawn with some of them, and what the others send to the eye would be read from a time before they were lit.
ALL = """()=>{const o=beside.stage.others.hair.long.own;o.far=()=>{o.mesh.geometry.instanceCount=o.count;o.uniforms.ownThick.value=%g};o.far()}""" % (HAIR / 2000)


def bytes_of(dye: np.ndarray) -> bytes:
    d = np.clip(np.rint(dye * 32 + 128), 0, 255)
    return np.dstack([d, np.full(d.shape[:2], 255)]).astype(np.uint8).tobytes()


def write(out: Path, picture: Path, parts: dict, look: dict | None = None) -> None:
    with open(out / "own.bin.new", "wb") as f:
        f.write(np.dstack([np.clip(np.rint(parts["beside"] / SCALE), -32767, 32767), np.zeros(parts["beside"].shape[:2])]).astype("<i2").tobytes())
        f.write(np.c_[parts["hold"], parts["kind"]].astype("<f4").tobytes())
        if "dye" in parts:
            f.write(bytes_of(parts["dye"]))
            f.write(np.clip(np.rint(parts["tone"] * 64 + 128), 0, 255).astype(np.uint8).tobytes())
            f.write(parts["grows"].tobytes())
    note = json.loads((out / "hair.json").read_text())
    note["own"] = {"hairs": len(parts["kind"]), "points": POINTS, "scale": SCALE, "picture": picture.name, "made": int(time.time()), "dyed": "dye" in parts, "hangs": bool(parts.get("hangs")), **({"grown": parts["grown"]} if "grown" in parts else {}), **({"look": look} if look else {})}
    (out / "hair.json.new").write_text(json.dumps(note))
    for name in ("own.bin", "hair.json"):
        os.replace(out / f"{name}.new", out / name)


def looked(character: str) -> SimpleNamespace:
    """The casting picture and what there is of hair in it, and the laid locks as they hang on the page: what carries her hair, and where it grows."""
    from .eyes_make import PICTURES, locked, origin, person
    from .form import shown
    from .hair_form import Laid
    from .model import Skin
    from .settle_face import Face

    ws, tag = origin(character)
    cam, who = locked(ws / tag), person(character)
    picture = PICTURES / who / f"{who}_cast.png"
    if not cam or not picture.is_file():
        raise SystemExit("[strands] the face has to be laid onto the picture she was cast with first (onto_cast.py)")
    out = ROOT / "web/public/lab/hair" / character
    book = json.loads((ROOT / "web/public/actors" / character / "targets.json").read_text())
    Face.extra = "&only=skin,eyes,hair&fine=1&ownhair=0"
    page = Face(character, None, "targets", 400, picture.stem)
    try:
        page.draw(picture.stem, book[picture.stem]["lamp"], 4.0)
        locks, side, middle, surface, grows = settled(page)
        from .hair_hang import body_of  # it stands on hair_outline, and that on this file

        body = body_of(character, page.page)
    finally:
        page.close()
    skin, laid = Skin(), Laid(ROOT / "workspace/studies/hair" / character / "laid")
    x = np.load(shown(ws / tag)).astype(float)[: len(skin.index)]
    live = laid.load > 0
    last = np.where(live.any(1), locks.shape[1] - 1 - np.argmax(live[:, ::-1], 1), 0)
    v = View(cv2.cvtColor(cv2.imread(str(picture)), cv2.COLOR_BGR2RGB), cam, x, skin.quads, middle, locks[live] / 1000 + middle)
    mass, single, face = hair_in(v)
    through, clear = shines(v, mass)
    # Where as much wall is seen as hair, single hairs are followed and no mass.
    thin = mass & (blur(through, 0.4 / v.mm) > 0.2)
    mass, single = mass & ~thin, single | (thin & (v.lab[..., 0] < 89))
    v.own = alone(v, mass, through, clear)
    soft, cover = sparse(v, mass)
    v.seen, v.own = v.own, inward(v, mass)
    wide = spread(v, locks, live, mass)
    v.behind(wide[live] / 1000 + middle)
    return SimpleNamespace(**{k: w for k, w in locals().items() if k in "v x skin laid locks side middle surface grows live last wide mass single face through soft cover picture out book body".split()})
