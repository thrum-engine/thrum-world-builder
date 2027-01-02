"""Her hair, strand by strand, as it lies in the picture she was cast with.

    python -m thrum_pipeline.sculpt.joint.hair_traced <id> [--look folder] [--hairs 300000]

Hair that was laid along other drawings of her is other hair. So here it is followed in the one picture that decides: wherever there is hair, its lines say which way it runs, and thousands of strands are
walked along them from root to tip, single flying hairs too. Each is lifted to where hair lies in depth there: on the skin where it sets out, and further out as the locks of the older steps have it. Copies
of each strand fill the room between it and the head, the more the deeper it is. What the picture cannot show, sides and back, comes from the laid locks, drawn as a groom is: guides, locks that run together,
wisps, single hairs.

Every hair is held by one of the 5,000 laid locks, so whatever moves those moves it too. The page draws them one by one (web/lab/hair/strands.js). Writes own.bin beside the hair and a note in hair.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import film
from .onto_cast import JAW, OVAL, points, project
from .settle_face import BROWS as BROWS_

ROOT = Path(__file__).resolve().parents[3]
HAIR = 0.072  # width of a hair, mm; strands.js has half of it
FREE = 30.0  # mm along a strand over which it keeps to where the laid locks have it, while it goes forward and back as it does in the picture from the side
LEAN = 1.2  # mm at most that a hair comes forward or goes back on each millimetre that it runs on in the picture
ROUNDED = 26  # mm from its outline at which a head of hair shows its front
POINTS = 25  # of each hair; strands.js has the same
SCALE = 0.0125  # mm: the unit places are kept in
PIECE = 105.0  # mm: what is longer is drawn in pieces, or its points would lie too far apart for its waves
STEP = 0.5  # mm of one step along a strand
WAVE = 55.0  # mm from one curl to the next, about
STRANDS, BATCHES = 40000, 8
IN_HER = 1.5  # mm under the skin: as deep a hair may lie, for the two are not known any better
THICK = 1.5, 0.6  # how fast a head of hair grows thick behind its outline where only the picture shows it, and where hair from the sides goes on behind that
EARLY = 6.0  # mm that hair before the edge of the cheek may begin further forward than in her pictures from the side
OVER = 2.6  # mm: hair in the picture that covers less of a cheek than this hangs behind its edge; brought before it, it stood on the cheek like a comb when seen from the side
LONGEST = 220.0  # mm that one strand is followed
THIN = 0.1  # of the skin covered: where fewer hairs lie none is followed
ROUND = 6  # points of a lock to either side whose line is the way it goes: its own waves would turn what it holds about
TURN = 16.0  # degrees between two steps: where the lines turn more sharply another strand lies over this one
DEEP = 26.0  # mm of hair behind what one sees, where no head is
PER = 3.6  # mm of depth for each copy of a strand
RELIEF = 2.2  # mm between light and dark locks: what lies deeper is darker
FILL = 7000  # of those, where her hair sheet shows the sides and the back: only to fill what lies under them, each twelve times as broad (strands.js)
BEHIND = 40000  # hairs from the laid locks for what the picture does not show
FINE = 96  # places along each hair that know how light the picture is there, strands.js again: one a millimetre
HAIRS, SHARES = 300000, (0.6, 0.05, 0.35)  # that are drawn; of them those seen in the picture, those that fill, those seen from the sides and behind
LIT = 4  # of these points, each so many hold a colour: strands.js again
ROUNDS = 2  # of looking at the page and giving the strands what it still lacks
FRINGE = 3.0, 9.0  # mm behind the hairline: as far as no strand sets out, for the hairs there are read onto the scalp, and from where on hair hides it
ACROSS = 0.35, 0.6  # of the way hair runs is away from the skin beside it: below that it hangs past the face, above it grows out of what one sees
NET = 0.08  # of the wall seen through the hair: from there on single hairs are told apart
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


def followed(v: View, mass: np.ndarray, single: np.ndarray, soft: np.ndarray, way: tuple[np.ndarray, ...], rng: np.random.Generator, strands: int = STRANDS) -> list[np.ndarray]:
    """Strands along those ways, from root to tip, in pixels: set out where few have passed yet."""
    c, s, dx, dy = way
    hairy, step = (mass | single | (soft > THIN)).astype(np.float32), STEP / v.mm
    least = np.cos(np.radians(TURN))

    def going(q, d):
        a, b = sampled(c, q), sampled(s, q)
        t = 0.5 * np.arctan2(b, a)
        w = np.stack([np.cos(t), np.sin(t)], 1)
        return w * np.where((w * d).sum(1) < 0, -1, 1)[:, None], np.clip(np.hypot(a, b) / 1.2, 0, 1)

    def walk(q, d, sign):
        track, alive, d, blind = [q.copy()], np.ones(len(q), bool), d * sign, np.zeros(len(q))
        for _ in range(int(LONGEST / STEP)):
            w, k = going(q, d)
            ok = ((w * d).sum(1) > least) & (k > 0.12)
            blind = np.where(ok, np.maximum(blind - 0.5, 0), blind + 1)
            d = np.where(alive[:, None], unit(np.where(ok[:, None], d + (w - d) * (0.25 + 0.45 * k)[:, None], d + 0.01 * np.array([0, 1]) * sign)), d)
            new = q + d * step
            alive &= (sampled(hairy, new) > 0.35) & (blind < 8 / STEP)
            q = np.where(alive[:, None], new, q)
            track.append(q.copy())
            if not alive.any():
                break
        return np.stack(track, 1)

    half = (v.wide // 2, v.high // 2)
    wants, cover, out = cv2.resize(mass + 2.2 * single.astype(np.float32) + 1.6 * soft, half, interpolation=cv2.INTER_AREA).astype(np.float32), np.zeros(half[::-1], np.float32), []
    for _ in range(BATCHES):
        share = np.cumsum((wants * np.exp(-1.1 * cover)).ravel())
        pick = np.searchsorted(share, rng.random(strands // BATCHES) * share[-1])
        q = np.stack([pick % half[0], pick // half[0]], 1) * 2.0 + rng.uniform(0, 2, (len(pick), 2))
        d = going(q, unit(np.stack([sampled(dx, q), sampled(dy, q)], 1)))[0]
        ink = np.zeros_like(cover)
        for there, back in zip(walk(q, d, 1), walk(q, d, -1)):
            done = lambda t: t[: max(2, 1 + np.flatnonzero(np.r_[True, np.linalg.norm(np.diff(t, axis=0), axis=1) > 1e-6])[-1])]
            t = np.r_[done(back)[::-1], done(there)[1:]]
            if len(t) * STEP > 5:
                out.append(t)
                cv2.polylines(ink, [np.rint(t * 4).astype(np.int32)], False, 1.0, 1, cv2.LINE_8, shift=3)
        cover += blur(ink, 0.8) * 1.6
    return out


def over_the_shoulder(v: View, mass: np.ndarray) -> np.ndarray:
    """Where hair lies over our shoulder that in the picture goes down behind hers: below it one sees her shoulder again."""
    if not v.facing:
        return np.zeros(mass.shape, bool)
    low = np.where(mass.any(0), v.high - 1 - np.argmax(mass[::-1], axis=0), 0)
    under = np.minimum(low + round(3 / v.mm), v.high - 1)
    hers = (low > v.points[152, 1] + 25 / v.mm) & (low < v.high - 12 / v.mm) & (v.lab[under, np.arange(v.wide), 0] < 90)
    hers = cv2.morphologyEx(hers.astype(np.uint8)[None], cv2.MORPH_CLOSE, np.ones((1, 2 * round(6 / v.mm) + 1)))[0] > 0
    rows = np.arange(v.high)[:, None]
    return hers[None] & v.body & (rows > np.maximum(low - 75 / v.mm, v.points[152, 1] + 8 / v.mm)[None]) & (abs(np.arange(v.wide) - v.points[152, 0]) > 38 / v.mm)[None]


def led(near: np.ndarray, inner: np.ndarray, step: float) -> np.ndarray:
    """Depths `near` (1e5 where none is given) carried on over `inner`, `step` deeper with every cell: from what lies there to what lies beside it, without a leap."""
    for _ in range(90):
        grown = near
        for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            grown = np.minimum(grown, np.roll(near, (di, dj), (0, 1)) + step * np.hypot(di, dj))
        near = np.where(inner, grown, 1e5).astype(np.float32)
    return near


def seen(v: View, strands: list[np.ndarray], mass: np.ndarray, soft: np.ndarray, cover: np.ndarray, face: np.ndarray, rng: np.random.Generator, most: int = 14, sides: dict | None = None) -> dict:
    """The strands of the picture in space, with as many copies behind each as there is room for, in pieces of POINTS points. `sides`: how her hair runs as seen from either side (hair_sides.lines)."""
    L = v.lab[..., 0]
    within = np.maximum(mass, ease(0.5 * THIN, THIN, soft)).astype(np.float32)
    flying = np.array([sampled(within, t[::4]).mean() < 0.5 for t in strands])
    kept = []
    for t, f in zip(strands, flying):  # of a single hair only what stands off: where it runs on over the others its lines are theirs
        if f:
            out_ = np.flatnonzero(sampled(within, t) < 0.5)
            t = t[max(0, out_[0] - round(4 / STEP)) : out_[-1] + round(4 / STEP)]
        kept.append(t)
    # A strand ends where it reaches bare forehead, at whichever end: those first millimetres are read onto the scalp, hair by hair.
    bald = ((v.rim > 0.6) | (v.body & (within < 0.5))).astype(np.float32) * v.facing
    for i, t in enumerate(kept):
        free = sampled(bald, t) < 0.5
        edge_ = np.flatnonzero(np.diff(np.r_[False, free, False].astype(int))).reshape(-1, 2)
        x0, x1 = max(edge_, key=lambda r: r[1] - r[0]) if len(edge_) else (0, 2)
        kept[i] = t[x0 : max(x1, x0 + 2)] if x1 - x0 > 1 else t[:2]
    strands = kept
    ok = np.array([len(t) * STEP > (16 if f else 5) for t, f in zip(strands, flying)])
    strands, flying = [t for t, k in zip(strands, ok) if k], flying[ok]
    solid = mass.astype(np.float32)
    young = np.array([sampled(solid, t[: max(4, len(t) // 3) : 2]).mean() < 0.5 for t in strands]) & ~flying  # it sets out from the skin before the mass begins
    away = cv2.distanceTransform((~(face & ~mass)).astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    # Beside cheek and jaw hair comes from behind them, so what lies under it there is not the face but what one would see without it: the furthest skin within a few millimetres. Where it grows from the
    # forehead it lies on that.
    p = v.points
    below = v.facing * ease(p[1, 1] - 55 / v.mm, p[1, 1] - 20 / v.mm, np.arange(v.high, dtype=float))[:, None].astype(np.float32)
    far = np.where(np.isfinite(v.skin_cells), v.skin_cells, 0).astype(np.float32)
    reach = round(5 / (v.CELL * v.mm))
    far = v.up(cv2.dilate(far, np.ones((2 * reach + 1, 2 * reach + 1))))
    skin = v.skin + (np.maximum(far, v.skin) - v.skin) * below
    # Where the picture shows hair and there is cheek or neck behind it, it lies on them: a lock falls over the edge of the face, and with it behind, the face is some three millimetres too wide to either side.
    wide = round(OVER / v.mm) | 1
    lies = cv2.morphologyEx((mass & v.body).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide, wide))) > 0
    if v.begins is not None:
        lies &= (v.skin > v.begins - EARLY) | (below < 0.5) | (np.arange(v.high)[:, None] >= p[152, 1])
    skin = np.where(lies, v.skin, skin)
    # Hair that ends at a shoulder in the picture goes down behind it. Ours stands a little higher than hers, and hair kept before it was cut off there in a line. Behind it means behind its top, which is the
    # furthest one sees of it: a few millimetres under its skin hair would show at the top again, and its shade would lie on the shoulder.
    sunk = over_the_shoulder(v, mass)
    top = np.maximum.accumulate(np.where(sunk, v.skin, 0), axis=0).astype(np.float32)
    # And what covers no more than the very edge of a cheek hangs behind it.
    past = mass & v.body & ~lies & (below > 0.5) & (np.arange(v.high)[:, None] < p[152, 1])
    if v.begins is not None:
        behind_ = np.where(past & (v.begins < 9e4), v.begins - 0.5 * EARLY, 0)
    else:
        behind_ = np.zeros(mass.shape)
    wall = (v.body | mass).astype(np.uint8)
    wall = cv2.copyMakeBorder(wall, 1, 0, 0, 0, cv2.BORDER_CONSTANT, value=0)  # above the picture there is not much more of her
    off = cv2.distanceTransform(wall, cv2.DIST_L2, 5)[1:] * v.mm
    lock = v.lock + np.clip(v.amid - v.lock, 0, 90) * (1 - np.sqrt(1 - np.clip(1 - off / ROUNDED, 0, 1) ** 2))
    z = np.where(v.body & ~sunk & ~past, np.minimum(skin - 0.8, np.maximum(lock, skin - (1.0 + 0.55 * away))), np.where(sunk, np.maximum(lock, top + 5), np.maximum(lock, behind_))).astype(np.float32)
    # Hair that lies on the chest has come forward over the shoulder on its way there, not in one leap.
    cells = (z.shape[1] // v.CELL, z.shape[0] // v.CELL)
    inner = cv2.resize(mass.astype(np.float32), cells, interpolation=cv2.INTER_AREA) > 0.5
    small = cv2.resize(z, cells, interpolation=cv2.INTER_AREA)
    inner &= cv2.resize(sunk.astype(np.float32), cells, interpolation=cv2.INTER_AREA) < 0.5
    low, cheek = np.arange(cells[1])[:, None] > p[152, 1] / v.CELL, cv2.resize(lies.astype(np.float32), cells, interpolation=cv2.INTER_AREA) > 0.5
    near = led(np.where(inner & (low | cheek), small, 1e5).astype(np.float32), inner, 0.9 * v.CELL * v.mm)  # and the lock on the cheek has come there from beside it, not in one leap either
    z = np.minimum(z, np.where(mass, v.up(np.minimum(cv2.erode(near, np.ones((3, 3))), 1e4)), 1e5))
    if sunk.any():  # as what goes down behind a shoulder has gone back on its way there
        free = cv2.resize((mass & (sunk | ~v.body)).astype(np.float32), cells, interpolation=cv2.INTER_AREA) > 0.5
        deep = cv2.resize(sunk.astype(np.float32), cells, interpolation=cv2.INTER_AREA) > 0.5
        far_ = -led(np.where(deep, -small, 1e5).astype(np.float32), free, 0.9 * v.CELL * v.mm)
        z = np.maximum(z, np.where(mass & (sunk | ~v.body), v.up(np.maximum(cv2.dilate(far_, np.ones((3, 3))), -1e4)), -1e5))
    z = blur(z, 2.0 / v.mm)
    inside = mass.astype(np.float32)
    mean = lambda a, mm: blur(a * inside, mm / v.mm) / np.maximum(blur(inside, mm / v.mm), 0.05)
    z -= np.clip((mean(L, 1.0) - mean(L, 7.0)) / 12, -1.5, 1.5) * RELIEF * inside
    head = np.where(v.body & ~sunk & ~past, skin, 1e6).astype(np.float32)
    edge = cv2.distanceTransform(mass.astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    # A curl that sways to the right and left in the picture sways to the front and back as much, a quarter of its length later. Which of the two comes first the picture does not say; neighbours agree on it.
    field = cv2.resize(rng.normal(0, 1, (max(2, round(v.high * v.mm / 45)), max(2, round(v.wide * v.mm / 45)))).astype(np.float32), (v.wide // 8, v.high // 8), interpolation=cv2.INTER_CUBIC)
    sway = []
    for t in strands:
        line = gaussian_filter1d(t, 13 / STEP, axis=0, mode="nearest")
        n = unit(np.gradient(line, axis=0)) @ np.array([[0, 1], [-1, 0]])
        d = gaussian_filter1d(((t - line) * n).sum(1) * v.mm, 3 / STEP, mode="nearest")
        h = np.tanh(3 * sampled(field, t / 8 - 0.5))
        sway.append(np.clip(np.gradient(d) / STEP * WAVE / (2 * np.pi), -9, 9) * h * ease(0, 25, np.arange(len(t)) * STEP))
    # Pieces
    bits = []
    for i, t in enumerate(strands):
        n = int(np.ceil((len(t) - 1) * STEP / PIECE))
        cut = np.linspace(0, len(t) - 1, n + 1)
        if n > 1:
            cut[1:-1] += rng.uniform(-0.2, 0.2, n - 1) * len(t) / n
        bits += [(i, a, b, k == n - 1, k == 0) for k, (a, b) in enumerate(zip(cut[:-1], cut[1:]))]
    q = np.stack([np.stack([np.interp(np.linspace(a, b, POINTS), np.arange(len(strands[i])), strands[i][:, k]) for k in (0, 1)], 1) for i, a, b, *_ in bits])
    long = np.array([(b - a) * STEP for _, a, b, *_ in bits])
    fly = flying[[b[0] for b in bits]]
    held_in = np.clip(q, 1, [v.wide - 2, v.high - 2])  # past the border of the picture as at its border
    depth, limit = sampled(z, held_in), sampled(head, held_in, 1e6)
    u = np.arange(POINTS)
    run = (long / (POINTS - 1))[:, None]
    # What hangs along the cheek hangs straight down. By the skin it happens to cover there and not to cover a little further down it would go forward and back like a comb.
    bare_ = cv2.distanceTransform((~(v.body & ~mass)).astype(np.uint8), cv2.DIST_L2, 5) * v.mm
    along_face = ease(14, 7, sampled(bare_, held_in, 99)) * v.facing * (q[..., 1] > p[1, 1] - 30 / v.mm)
    walked = np.c_[np.zeros(len(q)), np.cumsum((LEAN * run * (1 - 0.4 * along_face))[:, 1:], 1)]
    depth = (depth[:, None] + abs(walked[:, :, None] - walked[:, None])).min(2)
    swings = np.stack([np.interp(np.linspace(a, b, POINTS), np.arange(len(strands[i])), sway[i]) for i, a, b, *_ in bits])
    if sides:
        depth, told = beside_lines(v, sides, q, depth, run, ease(ROUNDED + 12, 6, sampled(off, held_in)) * ~fly[:, None])
        swings = swings * (1 - told)
    depth += swings
    k = np.exp(-0.5 * ((u[None, :, None] - u[None, None]) * (long / (POINTS - 1))[:, None, None] / 6) ** 2)
    depth = np.minimum(np.einsum("nij,nj->ni", k, depth) / k.sum(2), limit - 0.6)
    # And none leaps from one depth to another: it comes forward as it runs.
    depth = (depth[:, None] + LEAN * abs(u[None, :, None] - u[None, None]) * (long / (POINTS - 1))[:, None, None]).min(2)
    room = np.clip(np.where(limit < 1e5, limit - depth - 0.6, DEEP), 0, DEEP)
    inside_ = np.clip(sampled(edge, held_in), 0, 25)
    thick = THICK[0] + (THICK[1] - THICK[0]) * ease(30, 12, sampled(off, held_in)) * bool(sides)  # toward the wall; at the hairline what lies behind is scalp
    room = np.minimum(room, 0.3 + thick * np.sqrt(inside_ * (50 - inside_)))  # a head of hair is round: at its outline it is thin
    far = np.exp(-0.5 * ((u[None, :, None] - u[None, None]) * (long / (POINTS - 1))[:, None, None] / 14) ** 2)
    room = np.minimum(np.einsum("nij,nj->ni", far, room) / far.sum(2), room + 2)  # and no hair leaps from one depth to another
    each = np.where(fly | young[[b[0] for b in bits]], 2, np.clip(np.rint(2.0 + np.median(room, 1) / PER), 2, most).astype(int))
    a = np.repeat(np.arange(len(q)), each)
    nth = np.arange(len(a)) - np.repeat(np.cumsum(each) - each, each)
    first, m, v_ = nth == 0, len(a), np.linspace(0, 1, POINTS)[None]
    wave = lambda lo, hi: np.sin(2 * np.pi * v_ * long[a][:, None] / rng.uniform(lo, hi, (m, 1)) + rng.uniform(0, 6.3, (m, 1)))
    down = np.where(fly[a] | first, 0, ((nth - 1 + rng.random(m)) / np.maximum(each[a] - 1, 1)) ** 1.2)[:, None] * room[a]
    # At the hairline every hair has its own pore, and only further in they come together.
    beside = np.where(first[:, None], 0, (0.14 + 0.10 * down + 0.5 * sampled(v.rim, held_in)[a]) * rng.normal(0, 1, (m, 1))) * np.where(fly[a], 0.4, 1)[:, None] + 0.05 * wave(6, 16) + np.where(first[:, None], 0, 0.10) * wave(25, 60)
    t = unit(np.gradient(q[a], axis=1))
    at = q[a] + np.stack([-t[..., 1], t[..., 0]], 2) * (beside / v.mm)[..., None]
    x = v.lifted(at, depth[a] + down + (0.15 * wave(10, 30) + 0.05 * down * wave(40, 90)) * np.minimum(room[a], 1))
    # Along the hairline no two hairs set out in the same line, and there are few: each begins where as many are wanted as would come before it.
    fine = np.linspace(0, 1, 97)
    k = np.minimum((fine * (POINTS - 1)).astype(int), POINTS - 2)
    f = fine * (POINTS - 1) - k
    small, each_ = (v.wide // 4, v.high // 4), (long[a] / (POINTS - 1))[:, None].repeat(POINTS, 1)
    have, cell = np.zeros(small[::-1]), (at / 4).astype(int)
    fit = (cell >= 0).all(2) & (cell[..., 0] < small[0]) & (cell[..., 1] < small[1])
    np.add.at(have, (cell[..., 1][fit], cell[..., 0][fit]), each_[fit])
    have = blur((have / (4 * v.mm) ** 2).astype(np.float32), 1.5 / (4 * v.mm))  # hairs to a millimetre
    chance = np.clip(cv2.resize(cover, small, interpolation=cv2.INTER_AREA) / np.maximum(have, 1), 0, 1).astype(np.float32)
    i = np.flatnonzero(np.array([b[4] for b in bits])[a] & ~fly[a])
    dense = np.maximum.accumulate(sampled(chance, (at[i][:, k] * (1 - f)[None, :, None] + at[i][:, k + 1] * f[None, :, None]) / 4 - 0.5, 1.0), axis=1)
    enough = dense >= rng.random((len(i), 1)) * 0.98
    spare = np.zeros(m, bool)  # those for which there is room nowhere
    spare[i] = ~enough[:, :86].any(1)
    from_ = np.where(spare[i], 0, np.maximum(fine[np.argmax(enough, axis=1)], rng.random(len(i)) * np.minimum(8.0 / long[a[i]], 0.3)))
    new = from_[:, None] + (1 - from_)[:, None] * np.linspace(0, 1, POINTS)[None]
    k = np.minimum((new * (POINTS - 1)).astype(int), POINTS - 2)
    f = new * (POINTS - 1) - k
    for w in (x, at, down):
        g = f if w.ndim == 2 else f[..., None]
        w[i] = w[i][np.arange(len(i))[:, None], k] * (1 - g) + w[i][np.arange(len(i))[:, None], k + 1] * g
    young = young[[b[0] for b in bits]][a] & np.array([b[4] for b in bits])[a]
    young[i] |= sampled(v.deep, at[i][:, :1], 99)[:, 0] < 7
    return {"spare": spare, "x": x, "of": a, "at": at, "down": down, "first": first, "young": young, "tip": np.array([b[3] for b in bits])[a], "root": np.array([b[4] for b in bits])[a], "flying": fly[a], "front": z}


def beside_lines(v: View, sides: dict, q: np.ndarray, depth: np.ndarray, run: np.ndarray, turned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far forward and back strands go that one sees from the side as well: so that from there they run as her hair does in the picture of that side. The picture from the front leaves it open. `turned`:
    how much each place faces sideways. Returns the new depth and how much of it was read there."""
    r, u, b = v.axes[:3]
    down = np.gradient(q[..., 1], axis=1) * v.mm  # mm a step
    eye, D = np.eye(POINTS), np.diff(np.eye(POINTS), axis=0)
    out, told = depth, np.zeros(depth.shape)
    for _ in range(3):
        x = v.lifted(q, out) / 1000 + v.middle
        slope, sure = np.zeros(depth.shape), np.zeros(depth.shape)
        for w, c, s, good in sides.values():
            uv, _ = project(x.reshape(-1, 3), w.cam, w.high)
            there = ((x - v.middle) @ w.axes[2]).ravel() > 0.01  # on the side of her that this picture shows
            a, e = sampled(c, uv), sampled(s, uv)
            t = 0.5 * np.arctan2(e, a)
            way = np.cos(t)[:, None] * w.axes[0] - np.sin(t)[:, None] * w.axes[1]
            fall, back = -(way @ u), -(way @ b)
            k = np.clip(np.hypot(a, e) / 1.2, 0, 1) * ease(0.1, 0.35, abs(fall)) * there * (sampled(good, uv) > 0.5)
            slope += (k * np.clip(back / np.where(abs(fall) < 0.1, 0.1, fall), -LEAN, LEAN)).reshape(depth.shape)
            sure += k.reshape(depth.shape)
        sure = sure * turned
        slope = np.where(sure > 1e-3, slope / np.maximum(sure / np.maximum(turned, 1e-3), 1e-3), 0)
        want = (slope * down)[:, 1:] * 0.5 + (slope * down)[:, :-1] * 0.5
        k = sure[:, 1:] * 0.5 + sure[:, :-1] * 0.5
        hold = (run / FREE) ** 2 * np.ones(depth.shape)
        # Each step as the side picture has it, and as a whole where the strand lay before
        base = np.diff(depth, axis=1)
        g = k * want + (1 - k) * base
        new = np.empty_like(out)
        for i in np.array_split(np.arange(len(q)), max(1, len(q) // 8000)):
            A = D.T @ D + eye[None] * hold[i][:, :, None]
            new[i] = np.linalg.solve(A, (g[i] @ D + hold[i] * depth[i])[..., None])[..., 0]
        out, told = new, sure
    return out, told


def net(v: View, through: np.ndarray, got: dict, rng: np.random.Generator) -> np.ndarray:
    """At the outline of a head of hair the wall shines through: single hairs lie there, a net of them, and each can be told from the next. Strands with as many copies as anywhere else made thick brushes
    of it that broke off all at once. So they are laid down one after the other, those first that were followed in the picture, each only as far as the picture is still darker there than what lies there
    already. What is left of each ends in a fine tip. Changes `got`, and returns how dark all of it together is, as the picture was read: natural logarithm of how much less of the wall one sees."""
    ask = -np.log(np.clip(through, 0.03, 1)).astype(np.float32)
    open_ = blur(through, 0.3 / v.mm)
    zone = (open_ > NET).astype(np.float32)
    have, each = np.zeros_like(ask), HAIR / v.mm  # what one hair takes of a pixel it crosses
    at, step = got["at"], 0.7  # pixels
    here = sampled(zone, at.reshape(-1, 2)).reshape(at.shape[:2])
    length = np.linalg.norm(np.diff(at, axis=1), axis=2).sum(1)
    some = np.flatnonzero((here.mean(1) * length * v.mm > 2.0) & ~got["spare"])
    if not len(some):
        return have
    # First those that are seen hairs of hers, the darkest lines before the rest.
    line = sampled(ask - blur(ask, 0.6 / v.mm), at[some].reshape(-1, 2)).reshape(-1, POINTS).mean(1)
    some = some[np.argsort(-(2.0 * got["first"][some] + line + 0.3 * rng.random(len(some))))]
    high, wide = ask.shape
    bell = np.exp(-0.5 * (np.arange(-19, 20) * step * v.mm / 0.8) ** 2)  # a millimetre or two along a hair
    for i in some:
        n = max(40, int(length[i] / step))
        u = np.linspace(0, POINTS - 1, n)
        q = np.stack([np.interp(u, np.arange(POINTS), at[i, :, k]) for k in (0, 1)], 1)
        j = np.clip(np.rint(q).astype(int), 0, (wide - 1, high - 1))
        z = zone[j[:, 1], j[:, 0]]
        left = (ask[j[:, 1], j[:, 0]] - have[j[:, 1], j[:, 0]]) * z
        mean = np.convolve(left, bell, "same") / np.maximum(np.convolve(z, bell, "same"), 1e-3)
        good = (mean > each * (0.2 + 0.4 * rng.random())) | (z < 0.5)
        # Its longest stretch without a break
        edge = np.flatnonzero(np.diff(np.r_[False, good, False].astype(int)))
        runs_ = edge.reshape(-1, 2)
        a, b = max(runs_, key=lambda r: r[1] - r[0]) if len(runs_) else (0, 0)
        if (b - a) * step * v.mm < 5 or z[a:b].mean() * (b - a) * step * v.mm < 0.5 and b - a < 0.5 * n:
            got["spare"][i] = True
            continue
        if a > 0 or b < n:
            new = np.linspace(u[a], u[b - 1], POINTS)
            k = np.minimum(new.astype(int), POINTS - 2)
            f = new - k
            for name in ("x", "at", "down"):
                w = got[name]
                g = f if w.ndim == 2 else f[:, None]
                w[i] = w[i][k] * (1 - g) + w[i][k + 1] * g
            got["tip"][i] |= b < n
            got["young"][i] |= a > 0
        got["flying"][i] |= z[a:b].mean() > 0.6
        q, much = q[a:b], z[a:b] * each * step
        j = np.floor(q).astype(int)
        f = q - j
        for dx, dy, w in ((0, 0, (1 - f[:, 0]) * (1 - f[:, 1])), (1, 0, f[:, 0] * (1 - f[:, 1])), (0, 1, (1 - f[:, 0]) * f[:, 1]), (1, 1, f[:, 0] * f[:, 1])):
            np.add.at(have, (np.clip(j[:, 1] + dy, 0, high - 1), np.clip(j[:, 0] + dx, 0, wide - 1)), w * much)
    told = (zone > 0) & (open_ < 0.9)
    if told.any():
        a, b = (1 - np.exp(-blur(m, 0.5 / v.mm)[told]) for m in (ask, have))
        print(f"[strands] at the outline hair hides {100 * b.mean():.0f} % of the wall, {100 * a.mean():.0f} in the picture, alike {np.corrcoef(a, b)[0, 1]:.2f}; {len(some)} strands come there, {int(got['spare'][some].sum())} of them are left out", flush=True)
    return have


def behind(v: View, laid, locks: np.ndarray, last: np.ndarray, mass: np.ndarray, cover: np.ndarray, face: np.ndarray, front: np.ndarray, rng: np.random.Generator, count: int = BEHIND) -> tuple[np.ndarray, ...]:
    """Hairs for what the picture does not show: from the laid locks, as a groom is made. None of them comes before the strands of the picture or out of their outline."""
    D, keep = 4.0, np.flatnonzero(last > 5)
    most = int(np.ceil(max(np.linalg.norm(np.diff(locks[i, : last[i] + 1], axis=0), axis=1).sum() for i in keep) / D)) + 2
    G, size, far = np.zeros((len(keep), most, 3)), np.zeros(len(keep)), np.arange(most) * D
    for n, i in enumerate(keep):  # every lock without its waves, a point every 4 mm
        q = locks[i, : last[i] + 1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        m = max(4, int(s[-1] / D) + 1)
        u = np.arange(m) * D
        c = np.stack([np.interp(u, s, q[:, k]) for k in range(3)], 1)
        pad = min(m - 1, 14)
        e, x = np.r_[2 * c[0] - c[pad:0:-1], c, 2 * c[-1] - c[-2 : -pad - 2 : -1]], np.arange(-pad, m + pad) * D
        w = np.exp(-0.5 * ((u[:, None] - x[None]) / np.minimum(22.0, 3 + 0.5 * u)[:, None]) ** 2)
        g = (w / w.sum(1, keepdims=True)) @ e
        g += (c[0] - g[0]) * np.exp(-u / 12)[:, None]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g, axis=0), axis=1))]
        size[n] = s[-1]
        G[n] = np.stack([np.interp(far, s, g[:, k]) for k in range(3)], 1)
        past = far > s[-1]
        G[n][past] = g[-1] + (far[past] - s[-1])[:, None] * unit(g[-1] - g[-3])
    bundles = min(300, len(keep))
    told = np.concatenate([G[:, min(int(a / D), most - 1)] * w for a, w in ((0, 1.2), (30, 1), (60, 1), (100, 1), (150, 0.8), (200, 0.6), (260, 0.4))], 1)
    _, of = kmeans2(told, told[rng.choice(len(keep), bundles, replace=False)], iter=20, minit="matrix")
    mid = np.stack([np.stack([np.bincount(of, G[:, j, k], bundles) for j in range(most)], 1) for k in range(3)], 2) / np.maximum(np.bincount(of, minlength=bundles), 1)[:, None, None]
    G = mid[of] + (G - mid[of]) * (1 - (1 - rng.uniform(0.1, 0.4, bundles))[of][:, None] * ease(12, 95, far)[None])[..., None]
    t = unit(np.gradient(mid, axis=1))
    A = np.zeros_like(mid)
    x = unit(mid[:, 0] - (mid[:, 0] * t[:, 0]).sum(1, keepdims=True) * t[:, 0])
    for j in range(most):
        x = unit(x - (x * t[:, j]).sum(1, keepdims=True) * t[:, j])
        A[:, j] = x
    B = np.cross(t, A)
    a = np.repeat(np.arange(len(keep)), int(np.ceil(count / len(keep))))[:count]
    l, n, K = of[a], len(a), 64
    u = np.linspace(0, 1, K)[None] * (size[a] * rng.uniform(0.8, 1.0, n))[:, None]
    j = np.clip(u / D, 0, most - 1.001)
    j0, f = j.astype(int), (j - j.astype(int))[..., None]
    at = lambda Q, i: Q[i[:, None], j0] * (1 - f) + Q[i[:, None], j0 + 1] * f
    along = u / size[a][:, None]

    def coil(wide, turn, phase, hand, start):
        p = phase + hand * 2 * np.pi * u / (turn * (1.25 - 0.4 * np.clip(along, 0, 1)))
        r = wide * ease(*start, u) * (1 + 0.2 * along)
        return r * np.cos(p), 0.85 * r * np.sin(p)

    hand = np.where(rng.random(bundles) < 0.5, 1.0, -1.0)
    first = coil((np.clip(rng.normal(4, 1.5, bundles), 1, 8)[l] * rng.uniform(0.8, 1.2, n))[:, None], np.clip(rng.normal(75, 10, bundles), 45, 110)[l][:, None], (rng.uniform(0, 6.3, bundles)[l] + rng.normal(0, 0.3, n))[:, None], hand[l][:, None], (14, 85))
    wisp = coil(np.clip(rng.normal(1.2, 0.6, len(keep)), 0.2, 4)[a][:, None], np.clip(rng.normal(48, 10, len(keep)), 20, 90)[a][:, None], (rng.uniform(0, 6.3, len(keep))[a] + rng.normal(0, 0.25, n))[:, None], hand[l][:, None], (10, 60))
    own = rng.normal(0, 1, (n, 2)) * np.where(rng.random(n) < 0.05, 3.0, rng.uniform(0.35, 1.25, len(keep))[a])[:, None]
    grow = ease(4, 40, u) * (1 - 0.35 * ease(40, 140, u) + 0.5 * ease(0.75, 1.0, along))
    x = at(G, a) + unit(at(A, l)) * (first[0] + wisp[0] + own[:, :1] * grow)[..., None] + unit(at(B, l)) * (first[1] + wisp[1] + own[:, 1:] * grow)[..., None]
    tree = cKDTree(laid.skin)
    out = laid.out[tree.query(G[a, 0])[1]]
    r = rng.normal(0, 1, (n, 3)) * np.median(cKDTree(G[:, 0]).query(G[:, 0], 2)[0][:, 1]) * 0.75
    x += (r - (r * out).sum(1, keepdims=True) * out)[:, None] * (1 - ease(0, 30, u))[..., None]
    for _ in range(2):  # out of the skin
        q = x.reshape(-1, 3)
        d, i = tree.query(q, workers=4, distance_upper_bound=30)
        ok = d < 30
        i = np.where(ok, i, 0)
        deep = 0.5 * np.minimum(1, u.ravel() / 6) - ((q - laid.skin[i]) * laid.out[i]).sum(1)
        x = (q + np.where(ok & (deep < 7), np.maximum(deep, 0), 0)[:, None] * laid.out[i]).reshape(n, K, 3)  # further in the nearest skin is that of another side
    # Before the camera of the picture: not where it shows none, and behind what it shows.
    uv, z = project(x.reshape(-1, 3) / 1000 + v.middle, v.cam, v.high)
    uv, z = uv.reshape(n, K, 2), z.reshape(n, K) * 1000
    hidden = (sampled(np.where(v.body, v.skin, 1e6), uv, 1e6) < z - 2) | (uv < 1).any(2) | (uv[..., 0] > v.wide - 2) | (uv[..., 1] > v.high - 2)
    wide = lambda m, mm: cv2.dilate(m.astype(np.uint8), np.ones((3, 3)), iterations=round(mm / v.mm)) > 0
    # Inside the mass, and on from it behind an ear and behind the edge of the face, or one would see the wall between them.
    ok = hidden | (sampled((cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=int(0.8 / v.mm)) > 0) | v.ear | (wide(face, 2.5) & wide(mass, 3.5)), uv) > 0.5)
    ok &= hidden | (sampled(cover, uv, 1e3) > 60)  # and not in the hairline, where the few of the picture stand alone
    ok[:, :-1] &= ok[:, 1:]  # a point early: they are five millimetres apart
    since = np.where(ok[:, :14].any(1), np.argmax(ok, 1), K)
    later = np.arange(K)[None] >= since[:, None]
    upto = np.where((ok | ~later).all(1), K, np.argmin(ok | ~later, 1))
    need = np.where(~hidden & ok, np.maximum(sampled(front, uv) + np.clip(0.6 * sampled(np.where(v.body, v.skin - front, 99), uv, 99), 1, 12) - z, 0), 0)
    k = np.exp(-0.5 * ((np.arange(K)[:, None] - np.arange(K)[None]) / 2.0) ** 2)
    x -= v.axes[2] * np.maximum(need @ (k / k.sum(1, keepdims=True)).T, 0.8 * need)[..., None]
    # In pieces of POINTS points
    pieces, tips, roots, hold = [], [], [], []
    for i in np.flatnonzero(upto - since > 10):
        b = since[i]
        q = x[i, b : upto[i]]
        long = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        m = int(np.ceil(long / PIECE))
        cut = np.linspace(0, len(q) - 1, m + 1)
        for h in range(m):
            s = np.linspace(cut[h], cut[h + 1], POINTS)
            pieces.append(np.stack([np.interp(s, np.arange(len(q)), q[:, c]) for c in range(3)], 1))
            tips.append(h == m - 1)
            roots.append(h == 0)
            c = np.minimum(np.interp(s[[0, -1]] + b, np.arange(K), u[i]), size[a[i]]) / size[a[i]] * last[keep[a[i]]]
            hold.append((keep[a[i]], c[0], (c[1] - c[0]) / (POINTS - 1)))
    return np.array(pieces), np.array(tips), np.array(roots), np.array(hold, np.float32)


def carried_on(v: View, x: np.ndarray, at: np.ndarray, tips: np.ndarray, hold: np.ndarray, locks: np.ndarray, last: np.ndarray, rng: np.random.Generator, most: float = np.inf) -> tuple[np.ndarray, ...]:
    """Where the picture ends hair does not. Strands that leave it run on beside the lock that holds them, down to its end or for `most` mm: their pieces, which hair each goes on from, whether it ends there, and its hold."""
    e = at[:, -1]
    gone = tips & (e[:, 1] > v.high - 3 / v.mm)
    pieces, of, ends, tied = [], [], [], []
    for i in np.flatnonzero(gone):
        # Not all at the border, or one would see a line across the hair: up to two and a half centimetres before it.
        k0 = POINTS - 1 - int(rng.uniform(0, min(POINTS / 2, 25 / max(np.linalg.norm(x[i, -1] - x[i, -2]), 0.3))))
        c, k = int(hold[i, 0]), min(hold[i, 1] + hold[i, 2] * k0, last[int(hold[i, 0])] - 1)
        q = locks[c, int(k) : last[c] + 1]
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        long = min(s[-1], most) * rng.uniform(0.4 if s[-1] > most else 0.75, 1.0)
        if long < 12:
            continue
        m = int(np.ceil(long / PIECE))
        for h in range(m):
            u = np.linspace(h * long / m, (h + 1) * long / m, POINTS)
            line = np.stack([np.interp(u, s, q[:, a]) for a in range(3)], 1)
            # Strands of a lock draw together toward its end, as they do everywhere else.
            pieces.append(line + (x[i, k0] - q[0]) * (0.25 + 0.75 * np.exp(-u / 60))[:, None])
            of.append(i)
            ends.append(h == m - 1)
            j = np.interp(u[[0, -1]], s, np.arange(len(q))) + int(k)
            tied.append((c, j[0], (j[1] - j[0]) / (POINTS - 1)))
    print(f"[strands] {len(pieces)} go on below the picture", flush=True)
    return np.array(pieces).reshape(-1, POINTS, 3), np.array(of, int), np.array(ends, bool), np.array(tied, np.float32).reshape(-1, 3)


def held(x: np.ndarray, locks: np.ndarray, last: np.ndarray) -> np.ndarray:
    """The laid lock that runs nearest to each hair, and where along it the hair begins and how much further on each next point of it lies: lock, place, step."""
    at, of = np.concatenate([q[: e + 1] for q, e in zip(locks, last)]), np.repeat(np.arange(len(locks)), last + 1)
    where = np.concatenate([np.arange(e + 1) for e in last]).astype(float)
    some = np.array([0, 8, 16, 24])
    d, i = cKDTree(at).query(x[:, some].reshape(-1, 3), 8, workers=6)
    d, lock, pos = (a.reshape(len(x), len(some), 8) for a in (d, of[i], where[i]))
    cand = lock[:, :, :4].reshape(len(x), -1)
    miss = np.where(lock[:, None] == cand[:, :, None, None], d[:, None], 40.0).min(3).sum(2)
    best = cand[np.arange(len(x)), miss.argmin(1)]
    mine = np.where(lock == best[:, None, None], d, np.inf)
    pick, ok = mine.argmin(2), np.isfinite(mine.min(2))
    p = np.where(ok, np.take_along_axis(pos, pick[..., None], 2)[..., 0], 0)
    w = ok / (1 + np.where(ok, mine.min(2), 0))
    t = some[None] / (POINTS - 1)
    tw, pw = (w * t).sum(1) / w.sum(1), (w * p).sum(1) / w.sum(1)
    K = locks.shape[1]
    slope = np.clip((w * (t - tw[:, None]) * (p - pw[:, None])).sum(1) / np.maximum((w * (t - tw[:, None]) ** 2).sum(1), 1e-3), -K, K) * (ok.sum(1) > 1)
    return np.stack([best, np.clip(pw - slope * tw, 0, K - 1), slope / (POINTS - 1)], 1).astype(np.float32)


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


def strokes(v: View, mass: np.ndarray, at: np.ndarray, deep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """How much lighter than what lies round about the picture is along every hair, in doublings: each hair where it lies itself. Those it does not show take that of some strand it shows."""
    light, inside = v.seen @ LUM, mass.astype(np.float32)
    usual = blur(light * inside, 1.5 / v.mm) / np.maximum(blur(inside, 1.5 / v.mm), 0.05)
    map_ = np.where(mass, np.clip(np.log2(np.maximum(light, 1e-4) / np.maximum(usual, 1e-4)), -2, 2), 0).astype(np.float32) * (1 - 0.7 * v.rim)  # at the edge the skin between them is what is light
    u, out = np.linspace(0, POINTS - 1, FINE), np.zeros((len(at), FINE), np.float32)
    i = np.minimum(u.astype(int), POINTS - 2)
    f = (u - i).astype(np.float32)
    known = np.flatnonzero(np.isfinite(at[:, 0, 0]))
    for k in np.array_split(known, max(1, len(known) // 20000)):
        q, d = at[k].astype(np.float32), deep[k].astype(np.float32)
        out[k] = sampled(map_, q[:, i] * (1 - f)[:, None] + q[:, i + 1] * f[:, None]) * np.exp(-(d[:, i] * (1 - f) + d[:, i + 1] * f) / 8.0)
    front, rest = known[deep[known].max(1) < 0.5], np.setdiff1d(np.arange(len(at)), known)
    out[rest] = out[rng.choice(front, len(rest))] + rng.normal(0, 0.12, (len(rest), 1))
    return out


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


SENDS = """async cols=>{const l=beside.stage.others.hair.long,o=l.own,r=beside.renderer,u=o.uniforms,w=%d*cols,h=4096,was=[u.ownDyed.value,u.ownLook.value.w],t=r.getRenderTarget();u.ownDyed.value=0;u.ownLook.value.w=0;
  l.render(l.sheet,o.paint,o.colour);r.setRenderTarget(t);[u.ownDyed.value,u.ownLook.value.w]=was;
  const a=new Uint16Array(4*w*h);await r.readRenderTargetPixelsAsync(o.colour,0,0,w,h,a);const b=new Uint8Array(a.buffer),out=[];for(let i=0;i<b.length;i+=32766)out.push(btoa(String.fromCharCode(...b.subarray(i,i+32766))));return out.join('')}""" % POINTS
DYES = """([t,look])=>{const o=beside.stage.others.hair.long.own,u=o.uniforms,s=atob(t),n=o.count,K=%d,cols=Math.ceil(n/4096),d=o.dye.image.data;
  for(let i=0;i<n;i++){const c=Math.floor(i/4096),r=i%%4096,a=4*(r*K*cols+c*K);for(let k=0;k<4*K;k++)d[a+k]=s.charCodeAt(4*K*i+k)}o.dye.needsUpdate=true;
  u.ownAbsorbs.value.set(...look.absorbs);u.ownLook.value.set(...look.parts);u.ownSun.value=look.sun;u.ownStray.value=look.stray;u.ownFollows.value.set(...look.follows)}""" % ((POINTS - 1) // LIT + 1)


# A picture of this size is drawn with some of them, and what the others send to the eye would be read from a time before they were lit.
ALL = """()=>{const o=beside.stage.others.hair.long.own;o.far=()=>{o.mesh.geometry.instanceCount=o.count;o.uniforms.ownThick.value=%g};o.far()}""" % (HAIR / 2000)


def modest(dye: np.ndarray, common: np.ndarray, most) -> np.ndarray:
    """One head has hair of one colour: a place of it may be darker or lighter than the rest, and only a little redder or yellower."""
    d = dye - common
    light = (d @ np.array([0.3, 0.5, 0.2]))[..., None]
    return common + np.clip(light, -1.7, most) + np.clip(d - light, -0.3, 0.3)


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


def gathered(v: View, views: dict, strands: list[np.ndarray], mass: np.ndarray, soft: np.ndarray, cover: np.ndarray, face: np.ndarray, through: np.ndarray, laid, wide: np.ndarray, last: np.ndarray, rng: np.random.Generator, hairs: int = HAIRS) -> SimpleNamespace:
    """All the hairs in space: those of the casting picture, those of the pictures from the sides and behind, and what fills the inside. `of` tells which: 0, 2 and 1."""
    from . import hair_sides

    v.begins = hair_sides.begins(v, views, mass)
    got = seen(v, strands, mass, soft, cover, face, rng, sides=hair_sides.lines(views))
    low = float(v.lifted(v.points[152][None], np.array([v.skin[int(v.points[152, 1]) - 8, int(v.points[152, 0])]]))[0, 1]) - 5
    hair_sides.cut(got, ~v.within(got["x"], low))
    net(v, through, got, rng)
    round_ = hair_sides.strands(v, views, mass, got["front"], rng, low)
    back, tips, roots, tied = behind(v, laid, wide, last, mass, cover, face, got["front"], rng, FILL if round_ else BEHIND)
    broad = 0
    if round_:  # only what fills: broad, and well below everything one sees from any side
        for n, w in views.items():
            if n != "front":
                back, ok = hair_sides.behind(w, back, w.ink, w.front_z, 7.0)
                _, _, _, back = hair_sides.kept(back, ok & ~v.within(back, low))
        tips, roots, tied, broad = np.zeros(len(back), bool), np.zeros(len(back), bool), held(back, wide, last), 32
    print(f"[strands] {len(got['x'])} hairs of what one sees and {len(back)} behind them", flush=True)
    mine = held(got["x"][got["first"]], wide, last)[got["of"]]
    on, parent, ends, tied_on = carried_on(v, got["x"], got["at"], got["tip"], mine, wide, last, rng, 60.0 if "front" in views else np.inf)  # further down her hair sheet shows it
    got["tip"][parent] = False
    back, tips, roots, tied = np.concatenate([back, on]), np.r_[tips, ends], np.r_[roots, np.zeros(len(on), bool)], np.concatenate([tied, tied_on])
    parent = np.r_[np.full(len(got["x"]) + len(back) - len(on), -1), parent]  # whose colour each has at its end
    none, side_hairs = np.zeros((0, POINTS, 3)), len(round_["x"]) if round_ else 0
    all_ = np.concatenate([got["x"], back, round_["x"] if round_ else none])
    hold = np.concatenate([mine, tied, held(round_["x"], wide, last) if round_ else np.zeros((0, 3), np.float32)])
    kind = np.concatenate([1 * got["first"] + 2 * got["flying"] + 4 * got["tip"] + 8 * got["root"] + 16 * got["young"], 4 * tips + 8 * roots + broad * (np.arange(len(back)) < len(back) - len(on)), round_["kind"] if round_ else np.zeros(0, int)]).astype(np.uint8)
    of = np.repeat([0, 1, 0, 2], [len(got["x"]), len(back) - len(on), len(on), side_hairs])  # seen in the picture, filling, seen from the sides and behind
    parent = np.r_[parent, np.full(side_hairs, -1)]
    # None that leaps from one depth to another: where the face ends before the neck such a hair would stand out from the cheek like a bristle.
    step = np.diff(all_, axis=1)
    leap = abs(step @ v.axes[2])
    fine = (of == 2) | ~((leap > 12) & (leap > 4 * np.linalg.norm(step - (step @ v.axes[2])[..., None] * v.axes[2], axis=2))).any(1)
    fine[: len(got["x"])] &= ~got["spare"]
    # Where there are too many, those one sees first stay.
    chance = rng.random(len(all_)) - 0.35 * np.r_[got["first"] | got["flying"], np.zeros(len(back), bool), round_["first"] if round_ else np.zeros(0, bool)]
    room = [np.inf] * 3 if fine.sum() <= hairs else [hairs * s for s in (SHARES if round_ else (1 - len(back) / max(fine.sum(), 1), len(back) / max(fine.sum(), 1), 0))]
    for k in range(3):
        i = np.flatnonzero(fine & (of == k))
        if len(i) > room[k]:
            fine[i[np.argsort(chance[i])[int(room[k]) :]]] = False
    order = rng.permutation(np.flatnonzero(fine))  # who draws only some of them draws a fair sample: with more of the outermost ones each would stand in more shade
    all_, kind, hold, of = all_[order], kind[order], hold[order], of[order]
    # Where each hair lies in the picture, and how deep behind what that shows
    at = np.concatenate([got["at"], np.full((len(back) + side_hairs, POINTS, 2), np.nan)])[order]
    new = np.full(len(parent), -1)
    new[order] = np.arange(len(order))
    parent = np.where(parent[order] >= 0, new[parent[order]], -1)
    deep = np.concatenate([got["down"], np.full((len(back) + side_hairs, POINTS), 99.0)])[order]
    aside = np.flatnonzero(of == 2)
    from_ = order[aside] - len(got["x"]) - len(back)  # which of theirs
    tone = strokes(v, mass, at, deep, rng)
    if round_:
        tone[aside] = round_["tone"][from_]
    return SimpleNamespace(x=all_, kind=kind, hold=hold, of=of, at=at, deep=deep, tone=tone, parent=parent, aside=aside, var=round_["var"][from_] if round_ else None)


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character")
    ap.add_argument("--hairs", type=int, default=HAIRS, help="at most")
    ap.add_argument("--look", type=Path, help="a folder for a picture of the strands")
    a = ap.parse_args()
    from . import hair_sides
    from .settle_face import Face

    a_ = looked(a.character)
    v, x, skin, laid, locks, side, middle, surface, grows = a_.v, a_.x, a_.skin, a_.laid, a_.locks, a_.side, a_.middle, a_.surface, a_.grows
    live, last, wide, mass, single, face, through, soft, cover = a_.live, a_.last, a_.wide, a_.mass, a_.single, a_.face, a_.through, a_.soft, a_.cover
    picture, out, book, rng = a_.picture, a_.out, a_.book, np.random.default_rng(1)
    views = hair_sides.pictures(a.character, v, x, skin.quads, wide[live] / 1000 + middle)
    for w in views.values():
        hair_sides.read(w, wide, live)
    strands = followed(v, mass, single, soft, runs(v, mass, single, soft, wide / 1000 + middle, live), rng)
    print(f"[strands] {len(strands)} strands followed in {picture.name}, {np.percentile([len(t) * STEP for t in strands], [10, 50, 90]).round().tolist()} mm long", flush=True)
    g = gathered(v, views, strands, mass, soft, cover, face, through, laid, wide, last, rng, a.hairs)
    all_, kind, hold, of, at, deep, tone, parent, round_ = g.x, g.kind, g.hold, g.of, g.at, g.deep, g.tone, g.parent, g.var is not None
    p, F = frames(locks, side, hold)
    beside = np.einsum("nkij,nkj->nki", F, all_ - p)
    parts = {"beside": beside, "tone": tone, "hold": hold, "kind": kind, "grows": growing(v, surface, grows)}
    write(out, picture, parts)
    Face.extra = "&only=skin,eyes,hair&fine=1"
    page = Face(a.character, None, "targets", 1215, picture.stem)
    lamp = book[picture.stem]["lamp"]
    cell = 0.5 / v.mm
    try:
        page.page.evaluate(ALL)
        page.draw(picture.stem, lamp, 2.0)
        look, map_ = coloured(page, v, all_, np.where(of == 0, kind, 0), mass)  # by those that the picture shows
        # Each strand takes the colours of its place in the picture; the deeper behind it a hair lies the more it has only what they have in common.
        known = np.isfinite(at[..., :1])
        at = np.nan_to_num(at)
        common = np.median(map_[cv2.resize(mass.astype(np.uint8), map_.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0], axis=0)
        look["common"] = [round(float(c), 3) for c in common]  # seen from the side nothing is much darker than that (strands.js)
        read = lambda m: np.stack([sampled(m[..., c], at / cell - 0.5) for c in range(3)], -1)
        share = np.exp(-deep / 8.0)[..., None] * known
        dye = read(map_) * share + common * (1 - share)
        if round_:
            dye[g.aside] += g.var  # one head, one colour: that of the casting picture. What these pictures add is how strands differ
        page.page.evaluate(DYES, [base64.b64encode(bytes_of(dye[:, ::LIT])).decode(), look])
        cols = int(np.ceil(len(all_) / 4096))
        sent = np.frombuffer(base64.b64decode(page.page.evaluate(SENDS, cols)), "<f2").reshape(4096, cols, POINTS, 4).transpose(1, 0, 2, 3).reshape(-1, POINTS, 4)[: len(all_)].astype(np.float32)
        smooth = blur(v.own, 1.5 / v.mm)
        want = np.stack([sampled(smooth[..., c], at) for c in range(3)], -1)
        own = np.clip(np.log2(np.maximum(want, 1e-4) / np.maximum(sent[..., :3], 1e-4)), -3.5, 3.5)
        mine = (np.exp(-deep / 1.0) * (sent[..., 3] > 0.5))[..., None] * known  # those one sees, for themselves
        dye += (own - dye) * mine
        bright = sent[..., :3] @ LUM
        sure = ease(0.12, 0.5, bright / np.median(bright[deep.max(1) < 0.5]))[..., None]
        dye = common + (dye - common) * np.where(mine > 0, sure, 1)
        # In the deepest shade of this one picture a little more or less light is a great share of it. Taken for the colour of the hair it would shine out of the dark as soon as she turns.
        dye = modest(dye, common, 1.1)
        k = np.exp(-0.5 * ((np.arange(0, POINTS, LIT)[:, None] - np.arange(POINTS)[None]) / (LIT / 2)) ** 2)
        dye = np.einsum("kp,npc->nkc", k / k.sum(1, keepdims=True), dye)
        where = at[:, ::LIT] / cell - 0.5
        sure_ = np.einsum("kp,npc->nkc", k / k.sum(1, keepdims=True), sure)
        on, fade = np.flatnonzero(parent >= 0), np.exp(-np.linspace(0, 1, dye.shape[1]) * 1.5)[None, :, None]
        inner = cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=2).astype(np.float32)
        for turn in range(ROUNDS + 1):
            dye[on] = common + (dye[parent[on], -1:] - common) * fade  # what goes on below the picture begins in the colour it had there
            page.page.evaluate(DYES, [base64.b64encode(bytes_of(dye)).decode(), look])
            ours = page.draw(picture.stem, lamp, 0.2)[1]
            ours = film.scene(film.linear(np.arange(256)))[cv2.resize(ours.astype(np.uint8), (v.wide, v.high), interpolation=cv2.INTER_LINEAR)].astype(np.float32)
            wide = blur(inner, 2.0 / v.mm)
            off = np.dstack([np.log2(np.maximum(blur(v.own[..., c] * inner, 2.0 / v.mm), 1e-5) / np.maximum(blur(ours[..., c] * inner, 2.0 / v.mm), 1e-5)) for c in range(3)])
            told = np.abs(off[wide > 0.5])
            print(f"[strands] page beside picture, two millimetres at a time: off by {np.percentile(told, [50, 90]).round(2).tolist()} doublings", flush=True)
            if turn < ROUNDS:
                small = cv2.resize(np.where(wide[..., None] > 0.15, np.clip(off, -1.5, 1.5), 0).astype(np.float32) * (1 - v.rim)[..., None], map_.shape[1::-1], interpolation=cv2.INTER_AREA)
                dye += 0.8 * np.stack([sampled(small[..., c], where) for c in range(3)], -1) * (known * np.exp(-deep / 20.0)[..., None])[:, ::LIT]
                dye = modest(dye, common, 0.2 + 1.1 * sure_)
        if round_:  # the page's light makes hair a little paler from the side and from behind than it is in the picture
            linear = lambda im: film.scene(film.linear(np.arange(256)))[im].astype(np.float32)
            for turn in range(2):
                dye[of > 0] += (0.9 if turn == 0 else 0.5) * hair_sides.as_a_whole(page.page, views, v, mass, all_, of == 2, of == 0, picture.stem, lamp, linear)
                page.page.evaluate(DYES, [base64.b64encode(bytes_of(dye)).decode(), look])
    finally:
        page.close()
    parts["dye"] = dye
    write(out, picture, parts, look)
    # And as strong from strand to strand, asked at the full size of the picture: what hairs that lie over each other blur is given back.
    page = Face(a.character, None, "targets", v.high, picture.stem)
    try:
        deep_ = cv2.erode(mass.astype(np.uint8), np.ones((3, 3)), iterations=round(3 / v.mm)) > 0
        strong = []
        for turn in range(2):
            ours = page.draw(picture.stem, lamp, 1.0)[1].astype(np.uint8)
            told = [np.std((blur(q, 0.08 / v.mm) - blur(q, 0.8 / v.mm))[deep_]) for q in (v.lab[..., 0], cv2.cvtColor(cv2.resize(ours, (v.wide, v.high)).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0])]
            strong.append(told[1] / told[0])
            if turn == 0:
                look["parts"][3] = round(float(np.clip(1 / strong[0], 0.7, 1.6)), 3)
                page.page.evaluate(DYES, [base64.b64encode(bytes_of(dye)).decode(), look])
        print(f"[strands] strands stand out {strong[0]:.2f} times as much as in the picture, with {look['parts'][3]} of it {strong[1]:.2f} times", flush=True)
    finally:
        page.close()
    write(out, picture, parts, look)
    print(f"[strands] {len(all_)} hairs written, {(out / 'own.bin').stat().st_size / 1e6:.0f} MB; from the lock that holds them, mm 50/90/99 %: {np.percentile(np.linalg.norm(beside[:, 12], axis=1), [50, 90, 99]).round(1).tolist()}")
    if a.look:
        a.look.mkdir(parents=True, exist_ok=True)
        np.savez(a.look / "strands.npz", x=all_.astype(np.float32), middle=middle, kind=kind, cover=cover[::2, ::2], mass=mass[::2, ::2])
        im = v.im.copy()
        im[~(mass | single)] = im[~(mass | single)] // 4 + 190
        cv2.imwrite(str(a.look / "strands_mask.jpg"), cv2.resize(im[..., ::-1], (900, int(900 * v.high / v.wide)), interpolation=cv2.INTER_AREA))


if __name__ == "__main__":
    main()
