"""Give the hair the waves and folds it has in the portraits.

    python -m thrum_pipeline.sculpt.joint.hair_form <id> <portraits with hair> [--rounds 4] [--trial] [--look folder]

`hair_lay` lays every lock by the strokes, the outline and the length that the pictures show. None of them says how the surface of the hair rises and falls between its edges: that it stands up from the
hairline in a thick roll, dips, and comes down over the temple in a wave. Without that it lies on the head like a cap, however right each strand is.

How a surface bends is read by one network in both, the portrait and the page's own picture of her in the same camera. What the network reads wrongly in hair it reads wrongly in both, so only the
difference is used, and only what is broader than a few strands. From it comes how far the hair has to come forward or go back along the way the camera looks. How far it has to swing aside comes from
the way the strands run in both: a strand that should lean further to the left here lies further left from here on. All portraits together say where each lock goes. What hangs close behind the surface
goes along; roots stay where they grow, nothing goes into the skin, and where skin shows beside hair in both pictures the surface stays.
Before all that every lock in sight is led along the strands that the portraits show, from the skin to its tip: waves of the right size that lie at places of their own make a mat and no curl. How far
her strands swing about their way is measured, and ours are made to swing as far. How far one curl hangs from the next is measured too, and the locks that fall within one curl all take the way of one of
them. Hollows between locks that hers does not have are filled from behind. A lock that hangs before skin which a portrait shows bare, or before the wall beside her face, is pushed back to where her hair
begins. Every round is looked at, and the best one is kept: no two
portraits show quite the same hair, and at some point what one of them gains another loses.

Starts each time from the hair as `hair_lay` left it (again.bin and rest.bin in workspace/studies/hair/<id>/laid), so it may be run again. Needs the cameras of the portraits (portrait.py) and the page.
About two minutes a round.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ...contract import ROOT
from . import close_ups as C
from . import hair_rest
from .hair_lay import HAIR

HIGH = 1600  # pixels from top to bottom of the pictures that are compared
WINDOWS = ((330.0, 10.0), (430.0, 35.0), (530.0, 60.0))  # mm: how high the pieces are that the network sees, and how far below the face their middle lies
SOFT = 3.0  # mm: what is finer is strands, and no strand lies where hers does
CELL = 2.0  # mm of the layout the surface is worked out on
STEEP = 2.2  # steeper than this (64 degrees) nothing is believed
HOLD = 70.0  # mm: over so much the surface may drift from where it was; the outline and the other portraits know better
DEEP = (14.0, 45.0)  # mm behind the surface: down to the first a lock goes along in full, from the second on not at all
ROOT_MM = 14.0  # of a hair, from the skin on, until it goes along in full
MOST = 22.0  # mm that a lock may go, all rounds together
GRID = 5.0  # mm of the room in which the ways to go are kept
CLEAR = 1.5  # mm that hair keeps from skin
APART = 0.01  # of likeness that a millimetre between the two outlines counts for, when the best round is picked
MOST_TURN = 28.0  # degrees between two pieces of a lock, which are some 4 mm long
TAKE = 0.8  # of what is asked, a round
RIM_MM = 14.0  # of the hair beside the wall that go where her outline is; what lies further in goes along as the strands let it
RIM_HOLDS = 0.3  # how much that counts against strands that would rather run another way
LED = 60.0  # mm: over so much a lock that is led along her strands comes back to where it was laid
OUTER = (5.0, 18.0)  # mm behind the surface: down to the first a lock is led by what the picture shows, from the second on it goes with those before it
WAY = 30.0  # mm of a lock that tell its general way, without its waves
WAVE = 25.0  # mm: what swings about a line as smooth as this is a wave or a curl
MOST_SWING = 2.2  # times as far as it was laid a lock may swing
LEADS = 0.43  # of the way from one curl to the next in her portraits: nearer to each other no two locks lead a curl
OWN = (70.0, 170.0)  # mm of a hair from the skin on: up to the first it goes its own way, from the second on with the curl that it belongs to
CLOSE = (0.5, 0.75)  # of its way to the lock that leads the curl a lock comes closer, along the curl and at its tip
WIDE = 32.0  # mm: a hollow narrower than twice this is one between locks
SHALLOW = 3.0  # mm: so much deeper than hers a hollow may be
ASIDE = 14.0  # mm that a lock is pushed off bare skin at most, with all that hangs below it. One that lies further in stays: thrown further, its end stands off the shoulder as if the wind blew


def dump(file: Path) -> tuple[dict, dict[str, np.ndarray]]:
    """What the page said of the hair and the body it hangs on (`dump` in web/lab/hair/bench.js)."""
    raw = file.read_bytes()
    size = struct.unpack("<I", raw[:4])[0]
    head = json.loads(raw[4 : 4 + size])
    return head, {k: np.frombuffer(raw, "<f4", n, 4 + size + 4 * at) for k, (at, n) in head["arrays"].items()}


class Laid:
    """Every lock as hair_lay left it: points in millimetres from the middle of the head, and the frames in which the page is told of a move."""

    def __init__(self, work: Path) -> None:
        self.file = work / "rest.bin"
        self.head, a = dump(work / "again.bin")
        self.rest = np.fromfile(self.file, "<f4")
        n, points, every = (int(v) for v in self.rest[:3])
        if (n, points, every) != (self.head["count"], self.head["points"], self.head["every"]):
            raise SystemExit("[form] the locks and the picture of them do not belong together: run hair_lay again")
        self.count, self.points = n, points
        unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
        way = unit(a["way"].reshape(-1, 3).astype(float))
        side = a["side"].reshape(-1, 3).astype(float)
        side = unit(side - (side * way).sum(1, keepdims=True) * way)
        self.frame = np.stack([way, side, np.cross(way, side)], 1)  # a lock's own: along, beside, above
        self.raw = a["place"].reshape(-1, 3).astype(float)
        self.at = slice(3 + n, 3 + n + 3 * n * points)
        self.place = self.raw + np.einsum("ni,nij->nj", self.rest[self.at].reshape(-1, 3).astype(float), self.frame)
        self.along, self.load = a["along"].reshape(n, points).astype(float), a["load"].reshape(n, points)
        self.skin, self.out = a["skin"].reshape(-1, 3).astype(float), a["up"].reshape(-1, 3).astype(float)
        self.middle = np.asarray(self.head["middle"], float)

    def moved(self, d: np.ndarray, to: Path) -> Path:
        """The file for hair_rest.py, with every point `d` further."""
        out = self.rest.copy()
        out[self.at] = np.einsum("nij,nj->ni", self.frame, self.place + d - self.raw).astype(np.float32).ravel()
        out.tofile(to)
        return to


def surface(hers: np.ndarray, ours: np.ndarray, sure: np.ndarray, still: np.ndarray, hold: float = HOLD) -> np.ndarray:
    """How much further toward the camera her surface lies than ours, in millimetres, on a layout of CELL: from the normals of both, how sure each place is, and where nothing may move."""
    high, wide = sure.shape
    slope = lambda n: np.clip(np.stack([-n[..., 0], n[..., 1]], -1) / np.maximum(n[..., 2:], 0.25), -STEEP, STEEP)  # to the right and down the picture
    g = (slope(hers) - slope(ours)) * CELL
    at = np.arange(high * wide).reshape(high, wide)
    rows, aim, many = [], [], 0
    for axis, (a, b) in enumerate(((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1], np.s_[1:]))):
        w = np.sqrt(np.minimum(sure[a], sure[b]) + 1e-4).ravel()
        k = np.arange(len(w))
        rows.append(sp.csr_matrix((np.r_[-w, w], (np.r_[k, k], np.r_[at[a].ravel(), at[b].ravel()])), (len(w), high * wide)))
        aim.append(w * 0.5 * (g[a][..., axis] + g[b][..., axis]).ravel())
        many += len(w)
    G, t = sp.vstack(rows), np.concatenate(aim)
    keep = sp.diags(np.where(still, 10.0, (CELL / hold) ** 2).ravel())
    return spsolve((G.T @ G + keep).tocsc(), G.T @ t).reshape(high, wide)


def alike(hers: np.ndarray, ours: np.ndarray, sure: np.ndarray, band: tuple[float, float] = (4.0, 14.0)) -> tuple[float, float]:
    """How well the relief of the two goes together, 0 to 1, and how strong ours is against hers: of waves between about 20 and 90 mm long."""
    slope = lambda n: np.clip(np.stack([-n[..., 0], n[..., 1]], -1) / np.maximum(n[..., 2:], 0.25), -STEEP, STEEP)
    w = (sure > 0.3).astype(np.float32)
    soft = lambda v, s: cv2.GaussianBlur(v * w[..., None], (0, 0), s / CELL) / np.maximum(cv2.GaussianBlur(w, (0, 0), s / CELL), 0.05)[..., None]
    a, b = ((soft(v, band[0]) - soft(v, band[1]))[w > 0] for v in (slope(hers).astype(np.float32), slope(ours).astype(np.float32)))
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())), float(np.sqrt((b * b).sum() / (a * a).sum()))


def strands(im: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Cosine and sine of twice the angle at which strands run over some three millimetres (to the right and down the picture), times how much they run one way; and the picture's light."""
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.4 / mm)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    a, b, c = (cv2.GaussianBlur(v, (0, 0), 3.0 / mm) for v in (x * x, y * y, x * y))
    return np.dstack([b - a, -2 * c]) / (a + b + 1.0)[..., None]  # a strand runs across the steepest way


def edges(im: np.ndarray, hair: np.ndarray, mm: float, rows: int) -> np.ndarray:
    """Where the hair ends before the wall, for every row of the layout: millimetres from the left edge of the picture to its left and its right side, where it covers half of the wall. NaN where
    something else than hair stands there: a shoulder, an ear, the face."""
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    high, wide = lab.shape[:2]
    rim, across = max(2, int(0.03 * wide)), np.linspace(0, 1, wide)[None, :, None]
    wall = np.median(lab[:, :rim], 1)[:, None] * (1 - across) + np.median(lab[:, -rim:], 1)[:, None] * across
    there = np.linalg.norm(lab - cv2.GaussianBlur(wall, (0, 0), 9), axis=2) > 6
    size = (2 * round(2 / mm) + 1, 2 * round(4 / mm) + 1)
    much, own = (cv2.blur(v.astype(np.float32), size) for v in (there, there & hair))
    out, inward = np.full((rows, 2), np.nan), round(8 / mm)
    for r in range(rows):
        y = min(high - 1, round((r + 0.5) * CELL / mm))
        xs = np.flatnonzero(much[y] > 0.5)
        if not len(xs):
            continue
        for side, x, part in ((0, xs[0], np.s_[xs[0] : xs[0] + inward]), (1, xs[-1], np.s_[max(0, xs[-1] - inward) : xs[-1] + 1])):
            if inward < x < wide - inward and own[y, part].sum() > 0.8 * much[y, part].sum():
                out[r, side] = (x + 0.5) * mm
    return out


def outward(hers: np.ndarray, ours: np.ndarray, shape: tuple[int, int], soft: float = 10.0) -> tuple[np.ndarray, np.ndarray, float]:
    """How far to the right the outermost RIM_MM of our hair have to go for it to end where hers does, on the layout, and where that is asked; and by how much the two are apart, the middle of all
    rows. hers, ours: `edges`."""
    to, where, apart = np.zeros(shape), np.zeros(shape), []
    x = (np.arange(shape[1]) + 0.5) * CELL
    for side in (0, 1):
        gap = hers[:, side] - ours[:, side]
        known = np.isfinite(gap) & (np.abs(gap) < 3 * MOST)
        if not known.any():
            continue
        apart.append(np.abs(gap[known]))
        much = gaussian_filter1d(known.astype(float), soft / CELL)
        gap = np.clip(gaussian_filter1d(np.where(known, gap, 0), soft / CELL) / np.maximum(much, 1e-3), -MOST, MOST)
        for r in np.flatnonzero(known):
            inside = (x - ours[r, side]) * (1 if side == 0 else -1)
            on = (inside > -2 * CELL) & (inside < RIM_MM)
            to[r, on], where[r, on] = gap[r], 1
    return to, where, float(np.median(np.concatenate(apart))) if apart else 0.0


def aside(hers: np.ndarray, ours: np.ndarray, sure: np.ndarray, still: np.ndarray, hold: float = HOLD, rim: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """How far to the right and down every place of our hair has to go, in millimetres on a layout of CELL, for its strands to run like hers; and how sure that is.

    hers, ours: `strands`. Going along a strand of ours, its shift across grows by the tangent of the angle between the two. Strands side by side go together. rim: `outward`, where the outline is known."""
    high, wide = sure.shape
    much = np.minimum(np.linalg.norm(hers, axis=-1), np.linalg.norm(ours, axis=-1))
    w = sure * np.clip((much - 0.15) / 0.3, 0, 1)
    turn = 0.5 * np.arctan2(ours[..., 0] * hers[..., 1] - ours[..., 1] * hers[..., 0], (ours * hers).sum(-1))
    lean = np.tan(np.clip(turn, -0.7, 0.7)) * CELL
    angle = 0.5 * np.arctan2(ours[..., 1], ours[..., 0])
    t, n = np.stack([np.cos(angle), np.sin(angle)], -1), np.stack([-np.sin(angle), np.cos(angle)], -1)
    at = np.arange(high * wide).reshape(high, wide)
    inner = np.s_[:-1, :-1]
    here, right, down = at[inner].ravel(), at[:-1, 1:].ravel(), at[1:, :-1].ravel()
    k = np.arange(len(here))
    # The angle turns round by half where strands run level, and so does what is across: the shift is solved as a vector, which does not.
    rows, aim = [], []
    for along, goal, weight in ((t, lean[..., None] * n, np.sqrt(w)), (n, 0 * n, np.sqrt(0.06 * w + 1e-4))):
        q, a = weight[inner].ravel(), along[inner].reshape(-1, 2)
        rows.append(sp.csr_matrix((np.r_[-q * a.sum(1), q * a[:, 0], q * a[:, 1]], (np.r_[k, k, k], np.r_[here, right, down])), (len(k), high * wide)))
        aim.append(q[:, None] * goal[inner].reshape(-1, 2))
    G, b = sp.vstack(rows), np.concatenate(aim)
    keep, pull = np.where(still, 10.0, (CELL / hold) ** 2), np.zeros((high, wide, 2))
    if rim is not None:
        ends = RIM_HOLDS * rim[1] * ~still
        keep, pull[..., 0], w = keep + ends, ends * rim[0], np.maximum(w, rim[1] * ~still)
    return spsolve((G.T @ G + sp.diags(keep.ravel())).tocsc(), G.T @ b + pull.reshape(-1, 2)).reshape(high, wide, 2), w


def run_alike(hers: np.ndarray, ours: np.ndarray, sure: np.ndarray) -> float:
    """How well strands run the same way: 1 where all do, 0 as if by chance."""
    w = sure * np.clip((np.minimum(np.linalg.norm(hers, axis=-1), np.linalg.norm(ours, axis=-1)) - 0.15) / 0.3, 0, 1)
    c = (hers * ours).sum(-1) / np.maximum(np.linalg.norm(hers, axis=-1) * np.linalg.norm(ours, axis=-1), 1e-6)
    return float((w * c).sum() / max(w.sum(), 1e-6))


def depth_of(uv: np.ndarray, z: np.ndarray, shape: tuple[int, int], wide: float = 3.0) -> np.ndarray:
    """How near the camera the foremost hair is, cell by cell of the layout. z: larger is nearer."""
    top = np.full(shape, -1e9, np.float32)
    r, c = np.floor(uv[:, 1] / CELL).astype(int), np.floor(uv[:, 0] / CELL).astype(int)
    on = (r >= 0) & (c >= 0) & (r < shape[0]) & (c < shape[1])
    np.maximum.at(top, (r[on], c[on]), z[on].astype(np.float32))
    k = round(wide / CELL) * 2 + 1
    return cv2.dilate(top, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


class Room:
    """Ways to go, kept in the room around the head, and read anywhere in it."""

    def __init__(self, low: np.ndarray, high: np.ndarray) -> None:
        self.low = low - 2 * GRID
        self.size = tuple(np.ceil((high + 2 * GRID - self.low) / GRID).astype(int) + 1)
        self.way = np.zeros((*self.size, 3))

    def put(self, p: np.ndarray, d: np.ndarray, w: np.ndarray, soft: float = 5.0) -> None:
        i = np.rint((p - self.low) / GRID).astype(int)
        total, much = np.zeros((*self.size, 3)), np.zeros(self.size)
        np.add.at(total, tuple(i.T), d * w[:, None])
        np.add.at(much, tuple(i.T), w)
        s = soft / GRID
        much = gaussian_filter(much, s)
        for a in range(3):
            self.way[..., a] += gaussian_filter(total[..., a], s) / np.maximum(much, 1e-3 * much.max())

    def at(self, p: np.ndarray) -> np.ndarray:
        q = ((p - self.low) / GRID).T
        return np.stack([map_coordinates(self.way[..., a], q, order=1, mode="nearest") for a in range(3)], 1)


def together(asks: list[tuple[np.ndarray, np.ndarray, np.ndarray]], hold: float = 0.15) -> np.ndarray:
    """Where every point goes when each portrait says how far along its own way of looking, and how surely: (way of looking, how far, how sure)."""
    n = len(asks[0][1])
    A, b = np.tile(hold * np.eye(3), (n, 1, 1)), np.zeros((n, 3))
    for toward, far, sure in asks:
        A += sure[:, None, None] * np.outer(toward, toward)
        b += (sure * far)[:, None] * toward
    return np.linalg.solve(A, b[..., None])[..., 0]


def out_of_skin(p: np.ndarray, was: np.ndarray, tree: cKDTree, skin: np.ndarray, out: np.ndarray, rounds: int = 3) -> np.ndarray:
    """No hair goes into the skin, nor nearer to it than CLEAR, or than it was."""
    far = lambda q, i: ((q - skin[i]) * out[i]).sum(1)
    least = np.minimum(CLEAR, far(was, tree.query(was)[1]))
    for _ in range(rounds):
        _, i = tree.query(p)
        p = p + np.maximum(least - far(p, i), 0)[:, None] * out[i]
    return p


def past_face(im: np.ndarray, bare: np.ndarray, mm: float) -> np.ndarray:
    """Where the wall begins right beside the skin of her face: how many millimetres it is back to the face, to the right as plus. Hair of her other side that looks out past the forehead
    or the cheek goes back there. bare: where the picture shows skin."""
    lab = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    high, wide = lab.shape[:2]
    rim, inward = max(2, int(0.03 * wide)), round(8 / mm)
    wall = np.median(np.concatenate([lab[:, :rim], lab[:, -rim:]], 1), 1)[:, None]
    there = cv2.blur((np.linalg.norm(lab - cv2.GaussianBlur(wall, (0, 0), 9), axis=2) > 6).astype(np.float32), (2 * round(2 / mm) + 1,) * 2) > 0.5
    back, x = np.zeros((high, wide), np.float32), np.arange(wide)
    for y in range(high):
        xs = np.flatnonzero(there[y])
        if not len(xs):
            continue
        for end, part, way in ((xs[0], np.s_[xs[0] : xs[0] + inward], 1), (xs[-1], np.s_[max(0, xs[-1] - inward) : xs[-1] + 1], -1)):
            far = (end - x) * way * mm
            if bare[y, part].mean() > 0.5:
                back[y] = np.where((far > 0) & (far < 1.3 * ASIDE), (far + 2) * way, back[y])
    return back


def bare_of(photo: np.ndarray, hair: np.ndarray, mm: float) -> np.ndarray:
    """Skin that the portrait shows and no hair crosses, two and a half millimetres off the next hair. Wall and grey cloth have no colour."""
    lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 0.6 / mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r / mm) + 1,) * 2)
    skin = (np.hypot(lab[..., 1], lab[..., 2]) > 9) & (cv2.dilate(hair.astype(np.uint8), disc(2.5)) == 0)
    return cv2.erode(cv2.morphologyEx(skin.astype(np.uint8), cv2.MORPH_OPEN, disc(2.0)), disc(1.0)) > 0


def carried(push: np.ndarray, along: np.ndarray, slope: float = 0.35) -> np.ndarray:
    """A push on some points of a lock, for all of it. A lock goes one way, the one most of it is asked to: pushed here to the left and there to the right it would lie across the others.
    What hangs below goes along, and above it the push fades by `slope` millimetres a millimetre, so that the lock bends and does not break. push: locks x points x 3."""
    way = push.sum(1)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    far = np.maximum(np.einsum("ijk,ik->ij", push, way), 0)
    far = np.maximum.accumulate(far, 1)
    for j in range(far.shape[1] - 2, -1, -1):
        far[:, j] = np.maximum(far[:, j], far[:, j + 1] - slope * (along[:, j + 1] - along[:, j]))
    return far[..., None] * way[:, None]


def off_bare_skin(p: np.ndarray, views: list, laid: Laid, rounds: int = 5) -> tuple[np.ndarray, list[int]]:
    """Every lock moved to beside the skin that the portraits show bare, and how many points lay before it, round by round."""
    told, grown, first = [], np.clip(laid.along / ROOT_MM, 0, 1), p
    for _ in range(rounds):
        push, many = np.zeros_like(p), np.zeros(len(p))
        for v in views:
            d, on = v.off_bare(p, laid.middle)
            push += d
            many += on
        many[np.ravel(laid.load) <= 0] = 0
        told.append(int((many > 0).sum()))
        if not told[-1]:
            break
        push = (push / np.maximum(many, 1)[:, None] * (many > 0)[:, None]).reshape(laid.count, laid.points, 3) * grown[..., None]
        gone = p + carried(push, laid.along).reshape(-1, 3) - first
        p = first + gone * np.minimum(1, ASIDE / np.maximum(np.linalg.norm(gone, axis=1), 1e-6))[:, None]
    return p, told


def cut_off(p: np.ndarray, laid: Laid, views: list, deep: float = 3.0) -> tuple[np.ndarray, int]:
    """Locks that still cross her bare cheek or neck in a portrait, or look out past her face, end above the place where they do: no picture of hers shows hair there. A curl that only swings over the
    edge, by less than `deep` millimetres, stays. Returns how many were cut as well."""
    n, m = laid.count, laid.points
    there = np.zeros((n, m), bool)
    for v in views:
        far, on = v.off_bare(p, laid.middle)
        there |= (on & (np.linalg.norm(far, axis=1) > deep)).reshape(n, m)
    long = there[:, :-2] & there[:, 1:-1] & there[:, 2:]
    long[:, :6] = False  # at the edge of the hair every root stands before bare skin
    q, which = p.reshape(n, m, 3).copy(), np.flatnonzero(long.any(1))
    for i in which:
        k = max(7, int(np.argmax(long[i])))
        run = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[i, :k], axis=0), axis=1))]
        q[i] = np.stack([np.interp(np.linspace(0, run[-1], m), run, q[i, :k, a]) for a in range(3)], 1)
    return q.reshape(-1, 3), len(which)


def led(laid: Laid, views: list) -> np.ndarray:
    """How far every point goes when each lock is led along her strands from the skin to its tip, as her portraits show them. Waves of the right size had been laid at places of their own, so no
    curl lay where hers does, and side by side they made a slab. What no portrait shows goes with the locks before it."""
    n, m, room = laid.count, laid.points, Room(laid.place.min(0), laid.place.max(0))
    p = laid.place.reshape(n, m, 3)
    step = np.diff(p, axis=1)
    long = np.maximum(np.linalg.norm(step, axis=2), 1e-6)
    wide = np.maximum(WAY / 2.35 / np.median(long), 1)
    way = gaussian_filter1d(step / long[..., None], wide, axis=1, mode="nearest")
    way /= np.maximum(np.linalg.norm(way, axis=2, keepdims=True), 1e-6)
    grows = np.clip(laid.along / ROOT_MM, 0, 1) ** 2
    near, look = [], lambda im, uv: map_coordinates(im, (uv[:, ::-1] / CELL - 0.5).T, order=1, mode="constant")
    for v in views:
        uv, z = v.see(laid.place, laid.middle)
        front = np.take(depth_of(uv, z, v.shape), np.ravel_multi_index(np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(v.shape) - 1).T, v.shape))
        near.append((1 - np.clip((front - z - OUTER[0]) / (OUTER[1] - OUTER[0]), 0, 1)).reshape(n, m))
    q, shown = p.copy(), np.zeros((n, m))
    for t in range(m - 1):
        T, total, much = way[:, t], np.zeros((n, 3)), np.zeros(n)
        for v, front in zip(views, near):
            uv, _ = v.see(q[:, t], laid.middle)
            a, b = (look(v.runs[0][..., i], uv) for i in (0, 1))
            angle = 0.5 * np.arctan2(b, a)
            e, own = np.stack([np.cos(angle), np.sin(angle)], 1), np.stack([T @ v.right, -(T @ v.up)], 1)
            flat = np.linalg.norm(own, axis=1)
            fits = (e * own).sum(1) / np.maximum(flat, 1e-6)
            e *= np.where(fits < 0, -1, 1)[:, None]
            w = front[:, t] * look(v.sure, uv) * np.clip((np.hypot(a, b) - 0.1) / 0.25, 0, 1) * np.clip((np.abs(fits) - 0.2) / 0.3, 0, 1) * flat**2
            total += w[:, None] * ((T @ v.back)[:, None] * v.back + flat[:, None] * (e[:, :1] * v.right - e[:, 1:] * v.up))
            much += w
        take = (np.clip(much / 0.3, 0, 1) * grows[:, t])[:, None]
        D = (1 - take) * step[:, t] / long[:, t, None] + take * total / np.maximum(much, 1e-6)[:, None]
        on = q[:, t] + D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-6) * long[:, t, None]
        q[:, t + 1] = on + (p[:, t + 1] - on) * np.minimum(long[:, t] / LED, 0.5)[:, None]
        shown[:, t + 1] = take[:, 0]
    d, seen = (q - p).reshape(-1, 3), gaussian_filter1d(shown, 2.0, axis=1, mode="nearest").reshape(-1)
    room.put(laid.place, d, seen + 1e-3)
    own = np.clip(seen / 0.25, 0.3, 1)[:, None]
    return own * d + (1 - own) * room.at(laid.place)


def swings(p: np.ndarray, laid: Laid, views: list) -> tuple[float, float]:
    """How far strands swing about their way, in degrees, in her portraits and on ours: over waves up to about 60 mm long, where hair shows in both."""
    soft = lambda e, s: cv2.GaussianBlur(e.real.astype(np.float32), (0, 0), s / CELL) + 1j * cv2.GaussianBlur(e.imag.astype(np.float32), (0, 0), s / CELL)
    way = np.gradient(p.reshape(laid.count, laid.points, 3), axis=1).reshape(-1, 3)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
    hers, ours, much = 0.0, 0.0, 0.0
    for v in views:
        uv, z = v.see(p, laid.middle)
        cell = np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(v.shape) - 1)
        on = (depth_of(uv, z, v.shape)[tuple(cell.T)] - z < OUTER[0]) & (laid.load.ravel() > 0)
        own = np.zeros(v.shape, complex)
        np.add.at(own, tuple(cell[on].T), ((way[on] @ v.right) - 1j * (way[on] @ v.up)) ** 2)
        both = [(v.runs[0][..., 0] + 1j * v.runs[0][..., 1]) * (v.sure > 0.3), own / np.maximum(np.abs(own), 1e-6) * (v.sure > 0.3)]
        off = [0.5 * np.angle(soft(e, 3.0) * np.conj(soft(e, WAVE))) for e in both]
        w = np.abs(both[0]) * (np.abs(own) > 0)
        hers, ours, much = hers + (w * off[0] ** 2).sum(), ours + (w * off[1] ** 2).sum(), much + w.sum()
    return tuple(float(np.degrees(np.sqrt(s / max(much, 1e-6)))) for s in (hers, ours))


def swung(p: np.ndarray, laid: Laid, much: float | np.ndarray) -> np.ndarray:
    """Every lock swings `much` times as far about its own way, one number for all or one for each point. At the skin it keeps its place."""
    n, m = laid.count, laid.points
    q = p.reshape(n, m, 3)
    line = gaussian_filter1d(q, WAVE / np.median(np.linalg.norm(np.diff(q, axis=1), axis=2)), axis=1, mode="nearest")
    more = (np.broadcast_to(np.reshape(much, (n, m)) if np.ndim(much) else much, (n, m)) - 1) * np.clip((laid.along - 20) / 40, 0, 1)
    more = more * np.clip(np.arange(m)[::-1] / 4, 0.5, 1)
    return (q + more[..., None] * (q - line)).reshape(-1, 3)


def further(p: np.ndarray, laid: Laid, views: list, wide: float = 30.0) -> np.ndarray:
    """How many times as far as ours her strands swing round every point of the hair. The weight that hangs below draws a curl out: over the crown her hair lies smooth, and it curls tightest at its
    tips. Swung alike from the skin to the tip it stood off her head in lumps and hung straight where hers ends in hooks."""
    soft = lambda e, s: cv2.GaussianBlur(e.real.astype(np.float32), (0, 0), s / CELL) + 1j * cv2.GaussianBlur(e.imag.astype(np.float32), (0, 0), s / CELL)
    broad = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), wide / CELL)
    way = np.gradient(p.reshape(laid.count, laid.points, 3), axis=1).reshape(-1, 3)
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-6)
    total, sure = np.zeros(len(p)), np.zeros(len(p))
    for v in views:
        uv, z = v.see(p, laid.middle)
        cell = np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(v.shape) - 1)
        behind = depth_of(uv, z, v.shape)[tuple(cell.T)] - z
        on = (behind < OUTER[0]) & (laid.load.ravel() > 0)
        own = np.zeros(v.shape, complex)
        np.add.at(own, tuple(cell[on].T), ((way[on] @ v.right) - 1j * (way[on] @ v.up)) ** 2)
        both = [(v.runs[0][..., 0] + 1j * v.runs[0][..., 1]) * (v.sure > 0.3), own / np.maximum(np.abs(own), 1e-6) * (v.sure > 0.3)]
        hers, ours = (0.5 * np.angle(soft(e, 3.0) * np.conj(soft(e, WAVE))) for e in both)
        w = np.abs(both[0]) * (np.abs(own) > 0)
        ratio = np.sqrt((broad(w * hers**2) + 1e-5) / (broad(w * ours**2) + 1e-5))
        k = broad(w)[tuple(cell.T)] * np.clip(1 - (behind - OUTER[0]) / 15, 0, 1)
        total += k * np.log(np.clip(ratio, 0.3, 3))[tuple(cell.T)]
        sure += k
    room = Room(p.min(0), p.max(0))
    room.put(p, np.repeat((total / np.maximum(sure, 1e-6))[:, None], 3, 1), sure + 1e-4, soft=15.0)
    much = np.exp(room.at(p)[:, 0]).reshape(laid.count, laid.points)
    return gaussian_filter1d(much, 3, axis=1, mode="nearest").ravel()


def spacing(views: list, which: int = 0) -> tuple[float, float]:
    """How many millimetres one curl hangs from the next, and how clearly curls stand apart, from 0 on: how alike the light is so much further across the strands, where hair hangs free.
    In half the way it is darkest, a whole one on bright again. which: 0 for her portraits, 1 for the page's pictures."""
    far, both, own = np.arange(0.0, 50.0), np.zeros(50), np.zeros((50, 2))
    for v in views:
        on = (v.sure > 0.15).astype(np.float32)
        soft = lambda s: cv2.GaussianBlur(v.light[which] * on, (0, 0), s / CELL) / np.maximum(cv2.GaussianBlur(on, (0, 0), s / CELL), 0.05)
        b, run = (soft(1.0) - soft(12.0)) * on, v.runs[which]
        y, x = np.nonzero((np.hypot(run[..., 0], run[..., 1]) > 0.3) & (cv2.erode(on, np.ones((11, 11), np.uint8), borderValue=0) > 0))
        if not len(y):
            continue
        low = y >= np.median(y)
        y, x = y[low], x[low]
        angle = 0.5 * np.arctan2(run[y, x, 1], run[y, x, 0])
        for i, s in enumerate(far / CELL):
            at = np.stack([y + s * np.cos(angle), x - s * np.sin(angle)])
            there, free = map_coordinates(b, at, order=1), map_coordinates(on, at, order=1) > 0.9
            both[i] += (b[y, x] * there)[free].sum()
            own[i] += (b[y, x] ** 2)[free].sum(), (there**2)[free].sum()
    a = both / np.maximum(np.sqrt(own.prod(1)), 1e-9)
    dark = 4 + int(np.argmin(a[4:30]))
    next_ = dark + int(np.argmax(a[dark : dark + 21]))
    return float(far[next_]), float(a[next_] - a[dark])


def gathered(p: np.ndarray, laid: Laid, views: list, apart: float, much: float = 1.0) -> np.ndarray:
    """Locks that hang side by side curl as one. Some lead, the ones that the portraits show best, a curl's width from each other; every other takes the waves of the one it runs beside the
    longest and comes closer to it, closest at the tip. Each lock led on its own curled too, but out of step with its neighbours, and from the front her curls became wool.
    apart: from one curl to the next, in mm. much: 1 for all of it."""
    n, m = laid.count, laid.points
    q = p.reshape(n, m, 3)
    step = np.median(np.linalg.norm(np.diff(q, axis=1), axis=2))
    way = gaussian_filter1d(q, WAVE / step, axis=1, mode="nearest")
    wave, seen = q - way, np.zeros(n * m)
    for v in views:
        uv, z = v.see(p, laid.middle)
        cell = tuple(np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(v.shape) - 1).T)
        seen = np.maximum(seen, v.sure[cell] * np.clip(1 - (depth_of(uv, z, v.shape)[cell] - z - 3) / 9, 0, 1))
    free = np.clip((laid.along - OWN[0]) / 40, 0, 1)
    long = free.sum(1)
    score = (seen.reshape(n, m) * free).sum(1) / np.maximum(long, 1) * np.clip(long / max(np.percentile(long, 95), 1), 0, 1) * (laid.load[:, 0] > 0)
    leads, lines, tree = [], [], None
    for i in np.argsort(-score, kind="stable"):
        a = way[i][free[i] > 0.5]
        if len(a) < 6 or tree is not None and np.median(tree.query(a)[0]) < LEADS * apart:
            continue
        leads.append(i)
        lines.append(a)
        tree = cKDTree(np.concatenate(lines))
    if not leads:
        return p
    use, each = (free > 0.3).ravel(), np.concatenate([np.full(len(a), k) for k, a in enumerate(lines)])
    far, at = tree.query(way.reshape(-1, 3)[use], k=12)
    row = np.repeat(np.arange(n), m)[use]
    beside = np.zeros((n, len(leads)))
    np.add.at(beside, (np.repeat(row, 12), each[np.minimum(at, len(each) - 1)].ravel()), (np.exp(-0.5 * (far / (0.35 * apart)) ** 2) * free.ravel()[use][:, None]).ravel())
    mine, new = np.where(beside.max(1) > 0, beside.argmax(1), -1), q.copy()
    starts = np.clip((laid.along - OWN[0]) / (OWN[1] - OWN[0]), 0, 1)
    starts = much * starts * starts * (3 - 2 * starts)
    tip = np.clip((np.arange(m) - (m - 1)) * step / 60 + 1, 0, 1)[None, :, None]
    for k, lead in enumerate(leads):
        who = np.flatnonzero(mine == k)
        if not len(who):
            continue
        # Beyond its tip a curl is thought to go on the way it came, so that a longer lock has something to follow to its own.
        on = lambda a: np.concatenate([a, 2 * a[-1] - a[-2:-14:-1]])
        line, curl = on(way[lead]), on(wave[lead])
        near = np.maximum.accumulate(cKDTree(line).query(way[who].reshape(-1, 3))[1].reshape(len(who), m), axis=1)
        near = gaussian_filter1d(near.astype(float), 2, axis=1, mode="nearest")
        i = np.clip(near.astype(int), 0, len(line) - 2)
        f = (near - i)[..., None]
        read = lambda a: a[i] * (1 - f) + a[i + 1] * f
        off = way[who] - read(line)
        fits = np.clip((1.3 * apart - np.linalg.norm(off, axis=2)) / (0.5 * apart), 0, 1)
        goes = (starts[who] * gaussian_filter1d(np.maximum.accumulate(fits, axis=1), 3, axis=1, mode="nearest"))[..., None]  # once it has joined a curl it stays with it to the tip
        new[who] = way[who] - (CLOSE[0] + (CLOSE[1] - CLOSE[0]) * tip) * goes * off + (1 - goes) * wave[who] + goes * read(curl)
    return new.reshape(-1, 3)


def hollows(z: np.ndarray, on: np.ndarray) -> np.ndarray:
    """How deep each place lies under a cloth spread over the surface, in millimetres; what is broader than twice WIDE has no cloth over it."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(WIDE / CELL) + 1,) * 2)
    top = cv2.dilate(np.where(on, z, z[on].min() - 1).astype(np.float32), k)
    cloth = cv2.erode(np.where(on, top, top.max()).astype(np.float32), k)
    return np.maximum(cv2.GaussianBlur(cloth, (0, 0), 4 / CELL) - z, 0) * on


def filled(p: np.ndarray, laid: Laid, views: list, rounds: int = 4) -> tuple[np.ndarray, list[int]]:
    """Hollows between the locks that her hair does not have come forward, with all that hangs in them; nothing is pushed back. And how much of the hair in sight lay too deep before, in percent.
    A picture read by its normals shows the gentle hollows of her hair; that a gap between two locks goes a finger deep it does not tell, and such a gap is black on the page."""
    soft = lambda v, s: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s / CELL)
    grows, tree, was, hers, deep = np.clip((laid.along - 10) / 40, 0, 1).ravel(), cKDTree(laid.skin), laid.place, [], []
    for v in views:
        on = v.sure > 0.02
        broad = np.dstack([soft(v.hers[..., i] * on, 45.0) / np.maximum(soft(on, 45.0), 1e-3) for i in range(3)])
        broad /= np.maximum(np.linalg.norm(broad, axis=-1, keepdims=True), 1e-6)
        hers.append(hollows(soft(surface(v.hers, broad, v.sure, ~on), 2.0), on))
    for turn in range(rounds):
        asks = []
        for v, h in zip(views, hers):
            uv, z = v.see(p, laid.middle)
            top = depth_of(uv, z, v.shape)
            near = (v.sure > 0.02) & (top > cv2.dilate(top, np.ones((21, 21), np.uint8)) - 60)  # not the hair on her other side
            near = cv2.morphologyEx(near.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
            lacks = np.maximum(hollows(soft(np.where(near, top, 0), 3.0) / np.maximum(soft(near, 3.0), 1e-3), near) - h - SHALLOW, 0) * near
            if not turn:
                deep.append(round(100 * float((lacks[near] > 4).mean())))
            read = lambda im: map_coordinates(im, (uv[:, ::-1] / CELL - 0.5).T, order=1, mode="constant")
            behind = top[tuple(np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(v.shape) - 1).T)] - z
            goes = 1 - np.clip((behind - DEEP[0]) / (DEEP[1] - DEEP[0]), 0, 1)
            asks.append((v.back, read(soft(lacks, 3.0)), read(soft(v.sure * near, 1.5)) * goes * np.clip(read(soft(lacks, 4.0)) / 3, 0, 1)))
        w = np.clip(sum(k for *_, k in asks), 0, 1)
        room = Room(p.min(0), p.max(0))
        room.put(p, together(asks, hold=0.1) * np.minimum(1, w / 0.2)[:, None], np.maximum(w, 0.02), soft=7.0)
        d = room.at(p) * grows[:, None]
        d *= np.minimum(1, ASIDE / np.maximum(np.linalg.norm(d, axis=1), 1e-6))[:, None]
        p = out_of_skin(supple(p + d, laid), was, tree, laid.skin, laid.out)
    return p, deep


def curled(laid: Laid, views: list) -> tuple[np.ndarray, float]:
    """How far every point goes until the locks in sight hang in the curls of her portraits; and over how many millimetres whatever moves them later has to be smooth, so that a curl goes as one."""
    p = supple(laid.place + led(laid, views), laid)
    hers, was = swings(p, laid, views)
    apart, clear = spacing(views)
    much, whole = np.ones(len(p)), float(np.clip((clear - 0.1) / 0.3, 0, 1))  # hair that hangs in no curls gathers in none
    for turn in range(5):
        q = supple(gathered(supple(swung(p, laid, much), laid), laid, views, apart, whole), laid)
        if turn < 4:
            much = np.clip(much * further(q, laid, views) ** 0.8, 0.3, MOST_SWING)
    q, deep = filled(out_of_skin(q, laid.place, cKDTree(laid.skin), laid.skin, laid.out), laid, views)
    print(f"[form] her curls hang {apart:.0f} mm apart ({clear:.2f} clear), her strands swing {hers:.0f} degrees about their way, ours {was:.0f} as led and {swings(q, laid, views)[1]:.0f} gathered into curls "
          f"({np.percentile(much, 10):.1f} to {np.percentile(much, 90):.1f} times as far as led); of the hair in sight {deep} % lay in hollows hers does not have", flush=True)
    return q - laid.place, 5 + whole * max(0.5 * apart - 5, 0)


def level(p: np.ndarray, load: np.ndarray) -> np.ndarray:
    """How many millimetres every lock has run level, more than 65 degrees off upright, when it gets to each of its points. p: locks x points x 3, the second number is up."""
    step = np.diff(p, axis=1)
    long = np.linalg.norm(step, axis=2)
    flat = (np.abs(step[..., 1]) < 0.42 * long) & (load[:, 1:] > 0)
    out = np.zeros(p.shape[:2])
    for j in range(1, p.shape[1]):
        out[:, j] = np.where(flat[:, j - 1], out[:, j - 1] + long[:, j - 1], 0)
    return out


def hanging(d: np.ndarray, laid: Laid, most: float = 10.0, soft: float = 10.0, start: np.ndarray | None = None) -> np.ndarray:
    """The ways the locks go, smoothed along those that they would make run level for more than `most` millimetres: hair that hangs bends in waves, and one lock that lies across the others is the first thing seen.
    start: where the locks go from, if not from where they were laid. A curl runs level at every turn of its own, and smoothed for that it is none."""
    d = d.reshape(laid.count, laid.points, 3).copy()
    place, load = (laid.place if start is None else start).reshape(d.shape), np.asarray(laid.load).reshape(laid.count, laid.points)
    was = level(place, load)
    step = np.maximum(laid.along[:, -1] / (laid.points - 1), 0.5)
    for _ in range(6):
        bad = np.nonzero(((level(place + d, load) > most) & (was < 0.7 * most)).any(1))[0]
        if not len(bad):
            break
        v = d[bad]
        for _ in range(int(np.ceil(2 * (soft / np.median(step[bad])) ** 2))):
            v[:, 1:-1] = 0.5 * v[:, 1:-1] + 0.25 * (v[:, :-2] + v[:, 2:])
            v[:, -1] = 0.5 * (v[:, -1] + v[:, -2])
        d[bad] = 0.9 * v
    return d.reshape(-1, 3)


def supple(p: np.ndarray, laid: Laid, most: float = MOST_TURN, rounds: int = 80) -> np.ndarray:
    """The points of all locks, with no lock bending by more than `most` degrees from one piece to the next. A lock is drawn in straight pieces: where the weight of the hair, a shoulder or a tight
    curl bends it further, one sees corners, as in wire. Only the points at such places move, toward the line between their neighbours."""
    q = p.reshape(laid.count, laid.points, 3).copy()
    left = np.arange(laid.count)
    for _ in range(rounds):
        v = q[left]
        s = np.diff(v, axis=1)
        long = np.maximum(np.linalg.norm(s, axis=2, keepdims=True), 1e-6)
        bend = (s[:, 1:] * s[:, :-1]).sum(2, keepdims=True) / (long[:, 1:] * long[:, :-1]) < np.cos(np.radians(most))
        bend[:, 0] = False  # a root keeps the way it leaves the skin
        if not bend.any():
            break
        a, b = long[:, :-1], long[:, 1:]
        v[:, 1:-1] += 0.5 * bend * ((v[:, :-2] * b + v[:, 2:] * a) / (a + b) - v[:, 1:-1])
        q[left] = v
        left = left[bend.any((1, 2))]
    return q.reshape(-1, 3)


class View:
    """One portrait beside the page's picture of her hair as it is now."""

    def __init__(self, name: str, photo: np.ndarray, ours: np.ndarray, both: np.ndarray, still: np.ndarray, cam: dict, read) -> None:
        self.name, self.cam = name, cam
        self.back, self.up, self.right, self.eye = (np.asarray(cam[k], float) for k in ("back", "up", "right", "position"))
        self.focus = 0.5 * photo.shape[0] / np.tan(np.radians(cam["fov_y_deg"]) / 2)
        self.pixels = photo.shape[:2]
        self.mm = 1e3 * cam["metres_away"] / self.focus
        small = (round(photo.shape[0] * self.mm / CELL), round(photo.shape[1] * self.mm / CELL))
        down = lambda v: cv2.resize(v.astype(np.float32), small[::-1], interpolation=cv2.INTER_AREA)
        N = [down(cv2.GaussianBlur(v, (0, 0), SOFT / self.mm)) for v in read(photo, ours, self.mm)]
        self.hers, self.ours = (v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6) for v in N)
        k = round(2 / self.mm) | 1
        both = cv2.erode(both.astype(np.uint8), np.ones((k, k), np.uint8))
        facing = np.minimum(self.hers[..., 2], self.ours[..., 2])
        known = (np.linalg.norm(N[0], axis=-1) > 0.5) & (np.linalg.norm(N[1], axis=-1) > 0.5)
        self.sure = down(both) * np.clip((facing - 0.15) / 0.35, 0, 1) * known
        self.still = down(still) > 0.6
        self.runs = [down(strands(v, self.mm)) for v in (photo, ours)]
        self.light = [down(np.log((v[..., :3].astype(np.float32) @ np.float32([0.3, 0.6, 0.1]) / 255) ** 2.2 + 0.004)) for v in (photo, ours)]
        self.shape, self.body, self.rim, self.apart = self.sure.shape, None, None, 0.0

    def shows(self, bare: np.ndarray, hair: np.ndarray, skin: np.ndarray, middle: np.ndarray, beyond: np.ndarray | None = None) -> View:
        """Where the portrait shows bare skin and where hair, and how near the body is there. beyond: how far it is back from the wall to her face, see past_face."""
        uv, near = self.see(skin, middle)
        self.body = depth_of(uv, near, self.shape, 4.0)
        self.hair = cv2.resize(hair.astype(np.float32), self.shape[::-1], interpolation=cv2.INTER_AREA)
        k = 2 * round(2.0 / self.mm) + 1
        hair = cv2.dilate(hair.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0
        y, x = np.mgrid[: bare.shape[0], : bare.shape[1]]
        # Hair hangs: it goes level to the nearest hair on either side. Where there is none in reach the lock only ends lower than hers; lifted to the hair above it would lie in folds.
        left = np.maximum.accumulate(np.where(hair, x, -(10**6)), 1) - x
        right = np.minimum.accumulate(np.where(hair, x, 10**6)[:, ::-1], 1)[:, ::-1] - x
        level = np.where(-left < right, left, right).astype(float) * self.mm
        level[~bare | (np.abs(level) > 60)] = 0
        if beyond is not None:
            level = np.where(beyond != 0, beyond, level)
        self.aside = np.stack([level, 0 * level], -1)
        return self

    def off_bare(self, p: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For points of the hair before such skin the shortest way off it, and which those are."""
        uv, near = self.see(p, middle)
        px, cell = np.floor(uv / self.mm).astype(int), np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(self.shape) - 1)
        on = (px >= 0).all(1) & (px[:, 0] < self.pixels[1]) & (px[:, 1] < self.pixels[0])
        far = np.zeros((len(p), 2))
        far[on] = self.aside[px[on, 1], px[on, 0]]
        on &= (np.abs(far).max(1) > 0) & (np.abs(far).max(1) < 1.5 * ASIDE) & (near > self.body[tuple(cell.T)] - 6)
        return np.where(on[:, None], far[:, :1] * self.right - far[:, 1:] * self.up, 0), on

    def see(self, p: np.ndarray, middle: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where points of the hair lie on the layout, and how near they are (larger is nearer), in millimetres."""
        q = p / 1e3 + middle - self.eye
        far = -(q @ self.back)
        x, y = (self.focus * (q @ a) / far for a in (self.right, self.up))
        return np.stack([x + self.pixels[1] / 2, self.pixels[0] / 2 - y], 1) * self.mm, -1e3 * far

    def asks(self, p: np.ndarray, middle: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """What this portrait wants of every point: how far forward, to the right and up, and how surely."""
        z = surface(self.hers, self.ours, self.sure, self.still)
        uv, near = self.see(p, middle)
        behind = np.take(depth_of(uv, near, self.shape), np.ravel_multi_index(np.clip((uv[:, ::-1] / CELL).astype(int), 0, np.array(self.shape) - 1).T, self.shape)) - near
        read = lambda im: map_coordinates(im, (uv[:, ::-1] / CELL - 0.5).T, order=1, mode="constant")
        goes = 1 - np.clip((behind - DEEP[0]) / (DEEP[1] - DEEP[0]), 0, 1)
        self.z = z
        side, sure = aside(*self.runs, self.sure, self.still, rim=self.rim)
        self.side = side
        say = read(cv2.GaussianBlur(sure.astype(np.float32), (0, 0), 1.5)) * goes
        return [(self.back, read(z), read(cv2.GaussianBlur(self.sure, (0, 0), 1.5)) * goes), (self.right, read(side[..., 0]), say), (self.up, -read(side[..., 1]), say)]


def pictures(who: str, names: list[str], trial: bool, read, laid: Laid) -> list[View]:
    """Every portrait, and the page's picture of her from the same place, with the normals of both."""
    from .hair_shine import shown
    from .skin_light_page import hair_in_both

    book = json.loads((C.WEB / "actors" / who / "targets.json").read_text())

    class Page(C.Close):
        extra = C.Close.extra + ("&hairtry" if trial else "")

    page, out = Page(who, None, "targets", HIGH, names[0]), []
    try:
        for name in names:
            photo, ours = page.draw(name, book[name]["lamp"], 0.8)
            both = hair_in_both(page, name, book[name]["lamp"], ours)
            if both is None:
                raise SystemExit(f"[form] nobody has read the strokes of the hair in {name}: run hair_lay first")
            page.draw(name, book[name]["lamp"], 0.3)
            whole, hair = C.full(who, name, book[name], ours.shape[0]), shown(who, name, ours.shape[:2])
            body = np.isfinite(page.where()[..., 0])
            bare = body & ~hair  # skin in both pictures
            v = View(name, photo, ours, both, bare, book[name]["camera"], read)
            k = 2 * round(3 / v.mm) + 1
            ends = edges(photo, cv2.dilate(hair.astype(np.uint8), np.ones((k, k), np.uint8)) > 0, v.mm, v.shape[0]), edges(ours, ~body, v.mm, v.shape[0])
            *v.rim, v.apart = outward(*ends, v.shape)
            seen = whole if whole is not None and whole.shape == photo.shape else photo
            skin = bare_of(seen, hair, v.mm)
            out.append(v.shows(skin, hair, laid.skin, laid.middle, past_face(seen, skin, v.mm)))
    finally:
        page.close()
    return out


class Reader:
    """Which way everything in two pictures of one camera faces: the mean of what the network says of pieces of several sizes."""

    def __init__(self) -> None:
        from .estimate import Sapiens

        self.net = Sapiens("normal", "1b")

    def __call__(self, photo: np.ndarray, ours: np.ndarray, mm: float) -> list[np.ndarray]:
        from ...playground.sheets.checks import face

        k = min(1.0, 1000 / photo.shape[0])
        found = face(cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        middle = np.asarray(found["points"])[[33, 263, 13], :2].mean(0) / k
        out = []
        for im in (photo, ours):
            total = np.zeros((*im.shape[:2], 3), np.float32)
            for high, down in WINDOWS:
                h = high / mm
                n, M = self.net.crop(im.astype(np.float32), middle[0] - 0.375 * h, middle[1] + down / mm - h / 2, h)
                total += cv2.warpAffine(n, M, im.shape[1::-1], flags=cv2.INTER_LINEAR)
            out.append(total / np.maximum(np.linalg.norm(total, axis=2, keepdims=True), 1e-6))
        return out

    def close(self) -> None:
        self.net.close()


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("portraits", nargs="+", type=Path)
    a.add_argument("--rounds", type=int, default=4)
    a.add_argument("--work", type=Path, help="where hair_lay left its files")
    a.add_argument("--trial", action="store_true", help="leave it in <id>-try, for ?hairtry")
    a.add_argument("--look", type=Path, help="a folder for pictures of the two surfaces")
    o = a.parse_args()
    live, trial = HAIR / o.id, HAIR / f"{o.id}-try"
    work = o.work or ROOT / "workspace/studies/hair" / o.id / "laid"
    laid, names = Laid(work), [f.stem for f in o.portraits]
    for f in ("hair.bin", "hair.json", "face.bin", "face.json"):
        if (live / f).is_file():
            shutil.copy2(live / f, trial / f)
    hair_rest.keep(laid.file, trial)
    tree, room, read = cKDTree(laid.skin), Room(laid.place.min(0), laid.place.max(0)), Reader()
    ramp = np.clip(laid.along / ROOT_MM, 0, 1).ravel()
    ramp = ramp * ramp * (3 - 2 * ramp)
    d, best = np.zeros_like(laid.place), (-9.0, 0, None)
    try:
        for turn in range(o.rounds + 1):
            views = pictures(o.id, names, True, read, laid)
            said = [(v.name, *alike(v.hers, v.ours, v.sure), run_alike(*v.runs, v.sure)) for v in views]
            score = float(np.mean([a_ + c for _, a_, _, c in said])) - APART * float(np.mean([v.apart for v in views]))
            print(f"[form] {'round ' + str(turn) if turn else 'as laid'}: how alike hers and ours are, 1 the same: relief (and ours against hers in strength), way of the strands: "
                  + ", ".join(f"{n} {a_:.2f} ({b:.2f}) {c:.2f}" for n, a_, b, c in said) + "; outlines apart " + ", ".join(f"{v.apart:.1f}" for v in views) + " mm" + (f"; locks moved {np.percentile(np.linalg.norm(d, axis=1), [50, 95]).round(1).tolist()} mm" if turn else ""), flush=True)
            curls = [spacing(views, k)[1] for k in (0, 1)]
            print(f"[form] how clearly her curls stand apart {curls[0]:.2f}, ours {curls[1]:.2f}", flush=True)
            if score > best[0] and (turn or not o.rounds or curls[0] < 0.25):  # locks laid one by one may fit her strands better than curls do, and still be wool
                best = score, turn, d.copy()
            p = laid.place + d
            asks = [q for v in views for q in v.asks(p, laid.middle)]
            if o.look:
                o.look.mkdir(parents=True, exist_ok=True)
                show = lambda n: ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)
                rows = [np.hstack([show(v.hers), show(v.ours), np.repeat((128 + 6 * v.z).clip(0, 255).astype(np.uint8)[..., None], 3, 2) * (v.sure > 0.05)[..., None]]) for v in views]
                wide = max(r.shape[1] for r in rows)
                Image.fromarray(np.vstack([np.pad(r, ((0, 0), (0, wide - r.shape[1]), (0, 0))) for r in rows])).save(o.look / f"form_{turn}.png")
            if turn == o.rounds:
                break
            w = sum(k for *_, k in asks)
            if turn == 0:
                first, broad = curled(laid, views)
                first *= ramp[:, None]
                start = laid.place + first
            else:
                room.put(laid.place, TAKE * together(asks), np.clip(w, 0, 1) + 1e-3, broad)
            d = room.at(laid.place) * ramp[:, None]
            d = first + d * np.minimum(1, MOST / np.maximum(np.linalg.norm(d, axis=1), 1e-6))[:, None]
            at, before = off_bare_skin(laid.place + d, views, laid)
            print(f"[form] points of hair before skin that her portraits show bare: {before}", flush=True)
            d = out_of_skin(supple(start + hanging(at - start, laid, start=start), laid), laid.place, tree, laid.skin, laid.out) - laid.place
            hair_rest.keep(laid.moved(d, work / "form.bin"), trial)
    finally:
        read.close()
    print(f"[form] kept: {'round ' + str(best[1]) if best[1] else 'the hair as it was laid'}", flush=True)
    last, short = cut_off(supple(laid.place + best[2], laid), laid, views)
    print(f"[form] {short} of {laid.count} locks still hung before skin that her portraits show bare, or looked out past her face: they end above it", flush=True)
    hair_rest.keep(laid.moved(last - laid.place, work / "form.bin"), trial)
    if not o.trial:
        for f in ("hair.bin", "hair.json"):
            shutil.copy2(trial / f, live / f"{f}.new")
        for f in ("hair.bin", "hair.json"):
            (live / f"{f}.new").replace(live / f)
        print(f"[form] live in {live.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
