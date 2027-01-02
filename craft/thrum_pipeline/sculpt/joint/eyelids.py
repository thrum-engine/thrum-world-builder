"""Life-size eyeballs, and lids that really close, grown from each character's own photographs.

The sculpt leaves a razor-thin lid in front of a 29 mm ball. This step measures the iris and the lid line in a picture of the head, seats
an eyeball of natural size on the line of sight, and grows a fine strip of lid between the wet edge and the brow: lining, margin, visible
lid, the fold it tucks into, and the skin beyond. The strip stands in for the body's own triangles there and shares the loop of body
vertices around it, so nothing can open up between them. `web/lab/eyes.js` moves it.

Millimetres, measured from each eyeball's centre in the axes of the resting head: X to the character's left, Y up, Z forward.

    python -m thrum_pipeline.sculpt.joint.eyelids workspace/joint/ciara2 v6 ciara --portrait neutral.png

The portrait shows the head alone, from the front, with a resting face that looks at the camera. The pictures of the whole figure that the body was
built from are not read here: a landmark that is one pixel off would be most of a millimetre wrong in them.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy import sparse
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, map_coordinates, spline_filter
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .form import shown
from ..sparse_multires import catmull_clark_operator
from .detail import Fine
from .eyes import lid_edges, sphere
from .model import Skin
from .texture import fine_uv

ROOT = Path(__file__).resolve().parents[3]
EYES = ROOT / "web/public/lab/eyes"
VERSION = 9  # of the files written here. Raise it when their meaning changes, here and in web/lab/eyes/lids.js, which refuses any other

# One measured human eye, for an iris 5.9 mm in radius. Every length scales with the person's own iris.
# How far, in mm, the lids' real edges lie inside a smooth line through the landmarks, from the outer corner to the inner: above, where the lid cuts off
# the view; below, where it touches the eye. The landmarks follow the roots of the lashes instead. Read by eye off all four lids of two people.
INSIDE = np.array([[0, 0.13, 0.27, 0.42, 0.55, 0.70, 0.80, 0.90, 1], [0, 1.25, 1.07, 0.69, 0.68, 1.00, 1.30, 0.95, 0], [0, 1.25, 0.78, 0.20, 0.09, 0.28, 0.19, -0.10, 0]])
IRIS, BALL, LIMBUS = 5.9, 11.6, 10.0  # iris radius, eyeball radius, centre to the plane of the iris rim
# How far the cornea stands out of the ball, by angle from the eye's axis: a smooth union of the ball with a cone section of radius 7.8 mm.
BULGE_END, BULGE = 0.61, (0.99812, 0.67049, -1.47669, 9.77569, -18.95753, 10.92884)
KAPPA = np.radians(5.0)  # an eye that looks at you points this far outward
LID, TIPS = 1.45, (0.6, 0.95)  # thickness at the edge, and what is left of it at the inner corner, where the pink tissue comes right up to the skin, and at the outer
MEET = 0.06  # share of the opening the lower lid closes; the upper lid does the rest. Pictures of two people with their eyes shut show 0 to 5 percent
PRESS = 0.06  # mm the upper lid goes on once it has met the lower one, so that no light passes between them
WAY = 0.05  # radians: where a lid has less than this to travel, shapes and shading change no faster than if it had this much
CORNER = 1.9  # how stiff the skin lies around the corners, mm
FILL = 0.7  # how much of the hollow between brow and lid is gone when the eye is shut and the skin across it pulled straight
BARE = 2.0  # in place of a share of the wet surface: follow the eyeball alone
HANG = 0.45, 1.3  # mm the fold over the upper lid stands proud of it, at least and at most. More, and one sees its underside where a photograph has a thin line
DROOP = 0.15, 0.9  # radians the lines out of the outer corner point down, and over how much of the turn that dies out: the fold over a lid passes below the corner
PAST = 7.0, 5.5  # mm the crease of the upper lid runs on past the first and the last landmark on it, growing shallow: toward the inner corner, and past the outer one
TAIL, LEVEL = np.arange(1, 9) * 0.75, 0.55  # mm past the outer corner where the line of the upper lashes is kept, and how far it turns level on its way: the upper lid overlaps the lower one there
SINK, SINKS = (3.0, 1.1), 8.5  # mm the outer corner goes down when an eye shuts, and the lids beside it toward the nose, for whom nobody has measured it; and how far around, over the skin, it is felt
SUNK = 0.05  # mm the innermost row of a lid lies inside the eyeball
COLUMNS, TABLE = 240, 96  # around the opening; samples along each lid curve
# Cross-section of a lid edge from the lining to the skin: distance from the opening (in units of the shelf, then mm), height above the eye.
LINING = ((4.2, 0.06), (2.2, 0.05), (1.0, 0.04), (0.35, 0.03))
SHELF = ((1.0, 0.02), (1.0, 0.20), (0.75, 0.50), (0.40, 0.82), (0.08, 1.10))
ROUND = ((0.05, 1.27), (0.20, 1.40), (0.42, LID))
SKIN = 28  # rows from there to the body
EDGE = len(LINING) + len(SHELF) + len(ROUND)
ROWS = EDGE + SKIN
# The same strip for whoever stands further away: every so many columns, and only these rows, chosen so that the rim, the lash line and both sides of
# the fold stay. The last one is for drawings that only gather soft light. Beside each, the most pixels to a millimetre it is good for: the last two
# let up to 0.3 square millimetres of the eye through where it looks far aside, which must stay under a pixel.
LEVELS = (
    (1, tuple(range(ROWS)), 1000),
    (2, (0, 2, 4, 5, 6, 8, 9, 11, 13, 15, 17, 19, 21, 23, 24, 25, 26, 28, 30, 32, 34, 36, 39), 18),
    (4, (0, 4, 6, 8, 11, 15, 19, 23, 25, 26, 29, 33, 39), 1.5),
    (6, (0, 8, 11, 19, 26, 32, 39), 0.5),
)
assert all(r[-1] == ROWS - 1 and {EDGE - 1, EDGE + 7, EDGE + 14} <= set(r) and COLUMNS % (2 * s) == 0 for s, r, _ in LEVELS)


def ramp(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def bulge(theta):
    x = np.minimum(1, (theta / BULGE_END) ** 2)
    return (1 - x) ** 2 * np.polyval(BULGE[::-1], x)


def thick(t):
    """Thickness of a lid's edge by its place along the lid: 0 the outer corner, 1 the inner."""
    t = np.asarray(t)
    return LID - (LID - TIPS[0]) * ramp((t - 0.62) / 0.38) - (LID - TIPS[1]) * ramp((0.16 - t) / 0.16)


def broad(theta):
    """The same bulge as it shows through the thickness of a lid."""
    return 0.85 * np.exp(-((theta / 0.42) ** 2))


# ---------------------------------------------------------------- the published body


def read_body(path: Path) -> dict:
    raw = path.read_bytes()
    n = struct.unpack("<I", raw[12:16])[0]
    head, data = json.loads(raw[20 : 20 + n]), memoryview(raw)[28 + n :]
    kind = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def get(i):
        a = head["accessors"][i]
        v = head["bufferViews"][a["bufferView"]]
        assert "byteStride" not in v or v["byteStride"] == width[a["type"]] * np.dtype(kind[a["componentType"]]).itemsize
        return np.frombuffer(data, kind[a["componentType"]], a["count"] * width[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], -1)

    p = next(m for m in head["meshes"] if m["name"] == "Body")["primitives"][0]
    out = {k: get(p["attributes"][a]) for k, a in (("p", "POSITION"), ("n", "NORMAL"), ("t", "TANGENT"), ("uv", "TEXCOORD_0"))}
    image = head["images"][next(i for i, m in enumerate(head["images"]) if m.get("name") == "Skin base")]
    v = head["bufferViews"][image["bufferView"]]
    out["skin"] = cv2.imdecode(np.frombuffer(data, np.uint8, v["byteLength"], v.get("byteOffset", 0)), cv2.IMREAD_COLOR)[..., ::-1]
    return out | {"tri": get(p["indices"]).reshape(-1, 3).astype(np.int64), "sha256": hashlib.sha256(raw).hexdigest()}


@dataclass
class Cut:
    """What the strip replaces, as places on the shared body model, so it is the same for every character."""

    side: str
    loop: np.ndarray  # level-1 vertices around it, anticlockwise seen from the front
    quads: np.ndarray  # level-1 quads inside it, the socket behind the lids included
    ring: np.ndarray  # steps from the model's lid edge, per model vertex; infinite inside the socket
    column: np.ndarray  # nearest place along that edge: 0 inner corner, 20 outer, back to 40 along the lower lid

    def find(self, marks: np.ndarray, ring: int, columns) -> list[int]:
        """Index of the photograph's landmark at each (ring, column)."""
        return [int(np.flatnonzero((self.ring[marks] == ring) & (self.column[marks] == c))[0]) for c in columns]


def cut(skin: Skin, quads1: np.ndarray, x1: np.ndarray, side: str) -> Cut:
    n, v0 = len(skin.index), skin.v0.numpy().astype(np.float64)
    pieces = skin.adapter.split_parts(np.zeros(len(skin.adapter.identity_names)))
    upper, lower = lid_edges(skin, v0, sphere(pieces["Eye" + side.title()].vertices)[0], side)
    edge = np.r_[upper, lower[1:-1][::-1]]
    a, b = skin.quads.ravel(), np.roll(skin.quads, -1, 1).ravel()
    outside = sparse.diags((skin.groups["skin_exterior"] > 0.5).astype(np.float64))
    links = outside @ sparse.csr_matrix((np.ones(len(a)), (a, b)), (n, n)) @ outside
    ring, _, source = dijkstra(links + links.T, indices=edge, unweighted=True, min_only=True, return_predecessors=True)
    place = np.full(n, -1)
    place[edge] = np.arange(len(edge))
    column = np.where(np.isfinite(ring), place[np.maximum(source, 0)], -1)

    # An oval on the resting model: up to the brow, where a blink has died out, and a little way out on the other sides.
    c = v0[edge].mean(0)
    d = (x1[quads1].mean(1) - c) * 1000
    d[:, 0] *= 1 if side == "left" else -1
    inside = np.flatnonzero((d[:, 0] / np.where(d[:, 0] > 0, 23.0, 21.0)) ** 2 + (d[:, 1] / np.where(d[:, 1] > 0, 19.0, 16.0)) ** 2 < 1)
    inside = inside[d[inside, 2] > -40]
    q = quads1[inside]
    _, part = connected_components(sparse.csr_matrix((np.ones(3 * len(q)), (np.repeat(q[:, 0], 3), q[:, 1:].ravel())), (len(x1), len(x1))), directed=False)
    inside = inside[part[q[:, 0]] == part[edge[0]]]
    q = quads1[inside]
    e = np.stack([q, np.roll(q, -1, 1)], -1).reshape(-1, 2)
    _, inv, count = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
    rim = dict(e[count[inv.ravel()] == 1].tolist())
    loop = [next(iter(rim))]
    while rim[loop[-1]] != loop[0]:
        loop.append(rim[loop[-1]])
    assert len(loop) == len(rim), "the cut around the eye must be one closed loop"
    return Cut(side, np.array(loop), inside, ring, column)


def trim(c: Cut, corners: np.ndarray, src: np.ndarray, tris: np.ndarray, x1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The body's triangles that go, and the vertices strictly inside them. Hiding those vertices hides exactly those triangles, whatever order
    a viewer keeps them in. The loop around them is walked anew."""
    inside = set(map(tuple, np.sort(np.concatenate([corners[c.quads][:, k] for k in ([0, 1, 2], [0, 2, 3], [0, 1, 3], [1, 2, 3])]), 1).tolist()))
    verts = np.zeros(len(src), bool)
    verts[corners[c.quads]] = True
    cand = np.flatnonzero(verts[tris].all(1))
    gone = np.array([i for i, k in zip(cand.tolist(), np.sort(tris[cand], 1).tolist()) if tuple(k) in inside])
    assert len(gone) == 2 * len(c.quads)
    while True:
        t = src[tris[gone]]
        e = np.stack([t, np.roll(t, -1, 1)], -1).reshape(-1, 2)
        _, inv, count = np.unique(np.sort(e, 1), axis=0, return_inverse=True, return_counts=True)
        rim = dict(e[count[inv.ravel()] == 1].tolist())
        edge = np.isin(t, list(rim))
        if not edge.all(1).any():
            break
        gone = gone[~edge.all(1)]
    loop = [next(iter(rim))]
    while rim[loop[-1]] != loop[0]:
        loop.append(rim[loop[-1]])
    assert len(loop) == len(rim), "the cut around the eye must be one closed loop"
    x, y = x1[loop, 0], x1[loop, 1]
    c.loop = np.array(loop if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() > 0 else loop[::-1])
    return gone, np.flatnonzero(np.isin(src, np.setdiff1d(t, loop)))


# ---------------------------------------------------------------- what the photograph shows


READ = ROOT / "workspace/studies/eyes/read"


def marks_in(picture: Path, image: np.ndarray, zoom: float) -> tuple[np.ndarray, np.ndarray]:
    """The head model's landmarks in a picture, and how unsure each is. Kept for every picture, because the reader needs a graphics chip it knows and so runs on some machines only."""
    kept = READ / f"{hashlib.sha1(picture.read_bytes()).hexdigest()[:16]}.npz"
    if not kept.is_file():
        from .face_reader import landmarks

        at, unsure, _ = landmarks([cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_AREA)], False)
        kept.parent.mkdir(parents=True, exist_ok=True)
        np.savez(kept, at=at[0], unsure=unsure[0], picture=picture.name)
    d = np.load(kept)
    return d["at"], d["unsure"]


class Portrait:
    """The camera of a picture of the head alone, found by laying the resting head over the face in it. `camera`: it is known already, for the head itself was laid onto this picture (onto_cast.py).
    Then nothing is shifted any more, and what is read in the picture lies on the page where it lies there."""

    def __init__(self, skin: Skin, picture: Path, rest: np.ndarray, log=print, camera: dict | None = None):
        from ..ray_lock_solver import _build_glr_to_body_index_map

        self.image = cv2.cvtColor(cv2.imread(str(picture), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        high, wide = self.image.shape[:2]
        zoom = 2048 / max(high, wide)
        at, unsure = marks_in(picture, self.image, zoom)
        slots, body = _build_glr_to_body_index_map(skin.adapter, "vit_large")
        place = np.full(skin.adapter.num_vertices, -1)
        place[skin.index] = np.arange(len(skin.index))
        idx = place[body]
        keep = (idx >= 0) & (unsure[slots] < 12)
        self.marks, found = idx[keep], at[slots[keep]] / zoom
        x, mid = rest[self.marks], np.array([wide, high]) / 2
        c = x.mean(0)

        def project(p, y):
            q = (y - c) @ Rotation.from_rotvec(p[:3]).as_matrix().T + [p[3], p[4], 0]
            f = np.exp(p[6])
            return mid + f * wide * q[:, :2] * [1, -1] / (f * wide / np.exp(p[5]) - q[:, 2:])

        g = skin.groups
        orbit = (g["left_orbital_region"] > 0.5) | (g["right_orbital_region"] > 0.5)
        o = rest[orbit].mean(0)
        if camera:
            from .onto_cast import project as seen

            self.pose, self.project = None, lambda _, y: seen(y, camera, high)[0]
            self.eye, self.shift = np.asarray(camera["position"], float), np.zeros(2)
            self.per_mm = float(np.linalg.norm(self(o + [0.005, 0, 0]) - self(o - [0.005, 0, 0]))) / 10
            self.found = found
            log(f"[eyelids] {picture.name}: {self.per_mm:.1f} pixels to a millimetre, in the camera the head was laid onto it with, landmarks {np.median(np.linalg.norm(found - self(x), axis=1)) / self.per_mm:.1f} mm from the sculpt")
            return
        # The face in the picture is a little different from the sculpted one, so single points may be off; the pose is what most of them agree on.
        size = np.linalg.norm(found.std(0)) / np.linalg.norm(x[:, :2].std(0))
        start = np.r_[0, 0, 0, (found.mean(0) - mid) / size * [1, -1], np.log(size), np.log(5.0)]
        miss = lambda p: np.r_[((project(p, x) - found) / size * 1000).ravel(), 6 * (p[6] - np.log(5.0))]
        fit = least_squares(miss, start, loss="soft_l1", f_scale=1.0, x_scale=np.r_[0.02, 0.02, 0.02, 0.002, 0.002, 0.01, 0.2])
        self.project, self.pose = project, fit.x
        turn, far = Rotation.from_rotvec(fit.x[:3]).as_matrix(), wide * np.exp(fit.x[6] - fit.x[5])
        self.eye = c + turn.T @ (np.array([0, 0, far]) - [fit.x[3], fit.x[4], 0])
        self.per_mm = float(np.linalg.norm(self(o + [0.005, 0, 0]) - self(o - [0.005, 0, 0]))) / 10
        near = (np.linalg.norm(x - o, axis=1) < 0.075) & ~orbit[self.marks]
        self.shift = np.median((found - self(x))[near], 0)
        self.found = found - self.shift
        away = np.linalg.norm(self.found - self(x), axis=1) / self.per_mm
        log(f"[eyelids] {picture.name}: {self.per_mm:.1f} pixels to a millimetre, camera {far:.2f} m away, head turned {np.degrees(fit.x[:3]).round(1).tolist()}, "
            f"landmarks {np.median(away):.1f} mm from the sculpt, beside the eyes {np.median(away[near]):.1f}")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        p = self.project(self.pose, np.atleast_2d(x))
        return p if np.ndim(x) > 1 else p[0]

    def ray(self, pixel, x):
        """The point nearest to x that is seen at this pixel, and the way from there to the camera."""
        for _ in range(6):
            J = np.stack([(self(x + d) - self(x)) / 1e-5 for d in np.eye(3) * 1e-5], -1)
            x = x + np.linalg.pinv(J) @ (pixel - self(x))
        return x, unit(self.eye - x)


def limbus(grey: np.ndarray, x: float, y: float, r: float) -> tuple[np.ndarray, float]:
    """Centre and radius, in pixels, of the circle with the sharpest dark-to-light step, read at its sides where no lid covers it."""
    a = np.radians(np.r_[np.arange(-38, 39, 3), np.arange(142, 219, 3)])
    ox, oy, w = int(x - 3 * r), int(y - 3 * r), int(6 * r) + 1
    g = spline_filter(cv2.GaussianBlur(grey, (0, 0), max(0.6, 0.08 * r))[oy : oy + w, ox : ox + w].astype(np.float64), 3)

    def score(p):
        at = lambda q: map_coordinates(g, [p[1] - oy + q * np.sin(a), p[0] - ox + q * np.cos(a)], order=3, mode="nearest", prefilter=False)
        d = at(p[2] + 0.11 * r) - at(p[2] - 0.11 * r)
        return np.sort(d)[len(d) // 5 :].mean()

    tries = [np.array([x + dx * r, y + dy * r, q * r]) for dx in np.arange(-0.4, 0.41, 0.08) for dy in np.arange(-0.3, 0.31, 0.1) for q in np.arange(0.82, 1.22, 0.05)]
    p = max(tries, key=score)
    best, h = score(p), 0.06 * r
    while h > 0.003 * r:
        steps = [p + s * h * np.eye(3)[k] for k in range(3) for s in (-1, 1)]
        q = max(steps, key=score)
        if score(q) > best:
            p, best = q, score(q)
        else:
            h /= 2
    return p, float(best)


def both_pupils(grey: np.ndarray, rims: list) -> list[tuple[np.ndarray, float]]:
    """The pupils of two eyes that look at one light: they are as wide as each other. Alone, one that is half hidden by a lamp was found in the dark strip above the lamp, half as wide, and that eye
    was seated more than a millimetre too high. rims: of each iris the middle and the radius, in pixels."""
    share = np.arange(0.18, 0.56, 0.02)
    found = [[pupil_circle(grey, *rim[:3], size=q) for q in share] for rim in rims]
    total = np.array([[sure for _, sure in one] for one in found]).sum(0)
    return [one[int(np.argmax(total))] for one in found]


def pupil_circle(grey: np.ndarray, x: float, y: float, R: float, size: float | None = None) -> tuple[np.ndarray, float]:
    """Middle and radius of the pupil, in pixels, in an iris of radius R around x, y, and how sure that is, from 0 to 1: the circle that is darkest inside beside the iris right round it. A lamp mirrored in
    the eye hides a part of both, and what it hides is not asked: taken for the middle of what is dark, a pupil with a lamp at its top lies most of a millimetre too low."""
    w = int(1.6 * R)
    ox, oy = max(0, int(x) - w), max(0, int(y) - w)
    g = grey[oy : oy + 2 * w + 1, ox : ox + 2 * w + 1].astype(np.float32)
    yy, xx = np.mgrid[: g.shape[0], : g.shape[1]]
    d = np.hypot(xx + ox - x, yy + oy - y) / R
    if (d < 0.45).sum() < 12 or ((d > 0.5) & (d < 0.8)).sum() < 12:
        return np.array([x, y, 0.3 * R]), 0.0
    dark, light = np.percentile(g[d < 0.45], 8), np.median(g[(d > 0.5) & (d < 0.8)])
    v = (g - dark) / max(light - dark, 1e-6)
    clear = 1 - cv2.dilate((v > 1.5).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(0.05 * R))).astype(np.float64)
    v = cv2.GaussianBlur(np.clip(v, 0, 1), (0, 0), max(0.5, 0.02 * R)).astype(np.float64)
    a = np.radians(np.arange(0, 360, 8.0))
    within, round_ = np.array([0.25, 0.5, 0.72, 0.9]), np.array([1.1, 1.25, 1.4])

    def mean(p, k):
        at = [p[1] - oy + np.outer(k * p[2], np.sin(a)), p[0] - ox + np.outer(k * p[2], np.cos(a))]
        much = map_coordinates(clear, at, order=1, mode="nearest") * k[:, None]
        return (much * map_coordinates(v, at, order=1, mode="nearest")).sum() / max(much.sum(), 1e-3)

    score = lambda p: mean(p, round_) - mean(p, within)
    tries = [np.array([x + i * R, y + j * R, q * R]) for i in np.arange(-0.24, 0.25, 0.06) for j in np.arange(-0.24, 0.25, 0.06) for q in (np.arange(0.16, 0.62, 0.05) if size is None else [size])]
    p = max(tries, key=score)
    best, h = score(p), 0.03 * R
    while h > 0.002 * R:
        q = max([p + s * h * np.eye(3)[k] for k in range(2 if size else 3) for s in (-1, 1)], key=score)
        if score(q) > best:
            p, best = q, score(q)
        else:
            h /= 2
    return p, float(best)


def inner_corner(image: np.ndarray, tip: np.ndarray, iris: np.ndarray, per_mm: float) -> np.ndarray:
    """The inner corner as the photograph shows it: where the dark wedge between the lids runs out into the skin of the nose."""
    zoom, w = int(np.clip(round(7 / per_mm), 1, 6)), int(np.ceil(9 * per_mm))
    x0, y0 = np.floor(tip).astype(int) - w
    crop = cv2.resize(image[y0 : y0 + 2 * w, x0 : x0 + 2 * w], None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    lab = cv2.GaussianBlur(cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 0.5 * zoom)
    y, x = np.mgrid[: 2 * w * zoom, : 2 * w * zoom] / zoom
    side = np.sign(tip[0] - iris[0])
    a, b = (x + 0.5 / zoom + x0 - tip[0]) * side / per_mm, (y + 0.5 / zoom + y0 - tip[1]) / per_mm  # mm toward the nose, mm down
    # The skin beyond is lit unevenly, so it is a plane of colour and not one colour.
    m = (a > 3.0) & (a < 6.0) & (abs(b) < 4)
    plane = lambda q: np.stack([np.ones(q.sum()), a[q], b[q]], 1)
    fit = np.linalg.lstsq(plane(m), lab[m], rcond=None)[0]
    fit[1] *= 0.3
    off = np.linalg.norm(lab - (plane(np.ones_like(m)) @ fit).reshape(lab.shape), axis=2)
    near = (a > -3.5) & (a < -0.5) & (abs(b) < 2.5)
    dark = off > 0.5 * np.percentile(off[near], 85)
    _, part = cv2.connectedComponents(dark.astype(np.uint8))
    seed = np.argmax(np.where(near, off, -1))
    blob = (part == part.flat[seed]) & (abs(b) < 4) & (a > -3)
    if not blob.any() or not -2.0 < a[blob].max() < 3.0:
        return tip
    end = a[blob].max()
    c = blob & (a > end - 0.6)
    return tip + np.array([side * end, b[c].mean()]) * per_mm


def nook_lines(image: np.ndarray, tip: np.ndarray, top: np.ndarray, low: np.ndarray, per_mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The inner corner and both lid edges from there to the white, in pixels.

    Pink tissue lies between the lids there, of much the same colour as skin, and with bright glints. But it is redder than the skin beside it, each lid throws a shade on
    it, and where the lower lid touches it there is a thin dark line. `top` and `low` are the places nearest to the corner where the edges are known.
    """
    per = 20
    way = unit((0.5 * (top + low) - tip)[None])[0]
    up = np.array([way[1], -way[0]])
    up = up * -np.sign(up[1])
    flat = lambda q: np.array([(q - tip) @ way, (q - tip) @ up]) / per_mm
    ends = {1: flat(top), -1: flat(low)}
    a, b = np.arange(-2.2, max(ends[1][0], ends[-1][0]) + 0.5 / per, 1 / per), np.arange(-3.4, 4.8, 1 / per)
    if len(a) < 60:
        return None
    q = tip + (a[:, None, None] * way + b[None, :, None] * up) * per_mm - 0.5
    lab = lambda blur: cv2.remap(cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), blur * per_mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB), q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    light, tint = lab(0.07)[..., 0], lab(0.15)
    light = np.minimum(light, np.percentile(light, 70))  # glints on what is wet are no edges
    red = tint[..., 1] - tint[..., 2]
    n = len(b)

    def mean(of, i, j):
        """Of the places from i to j steps above each one."""
        total = np.pad(np.cumsum(of, 1), ((0, 0), (1, 0)))
        lo, hi = np.clip(np.arange(n) + i, 0, n - 1), np.clip(np.arange(n) + j, 1, n)
        return (total[:, hi] - total[:, lo]) / np.maximum(hi - lo, 1)

    line = np.clip(0.5 * (mean(light, 3, 8) + mean(light, -7, -2)) - mean(light, -1, 2), 0, 6) / 6
    chroma = np.hypot(tint[..., 1], tint[..., 2])
    edge = {}
    for side in (1, -1):
        outer = lambda of, i, j: mean(of, 1, i) - mean(of, -j, 0) if side > 0 else mean(of, -i, 0) - mean(of, 1, j)
        pink = 0.6 * np.clip(outer(light, 9, 8) / 12, -1, 1) - 0.7 * np.clip(outer(red, 13, 12) / 5, -1, 1)
        white = 0.9 * np.clip(outer(chroma, 9, 8) / 12, -1, 1)  # further in lies the white, which has less colour than the lid
        edge[side] = np.maximum(pink, white) + (0.5 if side < 0 else 0.1) * line
    # Toward the corner the lids only come together. Steps of a tenth of a millimetre along, so that a slope has many values.
    skip, lines = 4, {}
    rows = np.arange(len(a))[::-1][::skip][::-1]
    d = np.arange(-5, 6)  # change of b over one step, in 1/20 mm
    slope = d / skip
    for side in (-1, 1):
        x, y = ends[side]
        e = sum(edge[side][np.clip(rows + i, 0, len(a) - 1)] for i in range(-1, 2)) / 3
        e[abs(a[rows] - x) < 0.6 * skip / per] -= 60 * (b - y) ** 2
        e[a[rows] > x + 0.6 * skip / per] = 0
        if side > 0:
            e[b[None] < b[lines[-1]][:, None] + 0.1] -= 1
        ok = (side * slope > -0.3) & (side * slope < (1.3 if side > 0 else 0.6))
        # state: place and last slope; a change of slope costs, the slope itself does not
        bend = 0.6 * (slope[:, None] - slope[None]) ** 2
        cost = np.where(ok, 0, 1e6)[:, None] - e[-1][None]
        back = []
        for row in e[-2::-1]:
            come = (cost[None] + bend[..., None])  # new slope, old slope, place on the right
            best = come.argmin(1)
            low_ = np.take_along_axis(come, best[:, None], 1)[:, 0]
            new, here = np.full_like(cost, 1e6), np.arange(n)
            for i, s in enumerate(d):
                if ok[i]:
                    right = here + s  # where this place's neighbour on the right lies
                    fine = (right >= 0) & (right < n)
                    new[i, fine] = low_[i, right[fine]] - row[fine]
            back.append((best, None))
            cost = new
        i, k = np.unravel_index(cost.argmin(), cost.shape)
        out = [k]
        for best, _ in back[::-1]:
            k = k + d[i]
            out.append(k)
            i = best[i, k]
        lines[side] = np.array(out)
    get = {s: gaussian_filter1d(np.interp(a, a[rows], b[k]), 2) for s, k in lines.items()}
    # The corner lies where the lines have come together, or where there is nothing to tell the inside from the skin any more.
    rows, far = np.arange(len(a)), min(ends[1][0], ends[-1][0])
    sure = {s: gaussian_filter1d(edge[s][rows, np.clip(np.searchsorted(b, y), 0, n - 1)], 3) for s, y in get.items()}
    clear = (get[1] - get[-1] > 0.32) & (np.maximum(sure[1], sure[-1]) > 0.25)
    i = int(np.searchsorted(a, min(2.2, 0.5 * far)))
    while i > 0 and clear[i - 1]:
        i -= 1
    end = np.array([a[i], 0.5 * (get[1][i] + get[-1][i])])
    back_ = lambda x, y: tip + (np.asarray(x)[..., None] * way + np.asarray(y)[..., None] * up) * per_mm
    keep = (a > a[i] + 0.15) & (a < far)
    trust = [float(np.mean(sure[s][(a > a[i]) & (a < a[i] + 3)])) for s in (1, -1)]
    if i == 0 or a[i] > 2 or min(trust) < 0.2:
        return None
    return back_(*end), back_(a[keep], get[1][keep]), back_(a[keep], get[-1][keep])


def outer_corner(image: np.ndarray, tip: np.ndarray, upper: np.ndarray, lower: np.ndarray, iris: np.ndarray, per_mm: float) -> tuple[np.ndarray, float, np.ndarray]:
    """The outer corner: a good millimetre past the last of the white. Lashes hide the place itself, and landmarks sit well outside it.

    `upper` and `lower` are points along both lids from the corner inward, `iris` its circle, all in pixels. Also returns how far inside `tip` it lies, in mm, and the way in.
    """
    way = unit(iris[:2] - tip)
    down = np.array([-way[1], way[0]]) * np.sign(way[0])  # across the opening, toward the cheek
    a, b = np.arange(-1.0, np.linalg.norm(iris[:2] - tip) / per_mm - iris[2] / per_mm - 0.4, 0.1), np.arange(-4.0, 4.01, 0.1)
    q = tip + (a[:, None, None] * way + b[None, :, None] * down) * per_mm - 0.5
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), 0.1 * per_mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    see = cv2.remap(lab, q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    line = lambda e: np.interp(a, *(lambda u: (u[:, 0], u[:, 1]))(np.array(sorted([[(x - tip) @ way / per_mm, (x - tip) @ down / per_mm] for x in e]))))
    top, low = line(upper), line(lower)
    tint, light = np.hypot(see[..., 1], see[..., 2]), see[..., 0]
    inside = (b[None] > top[:, None] - 0.3) & (b[None] < low[:, None] + 0.6)
    full = inside & (a[:, None] > a[-1] - 1.5)  # beside the iris all of it is white
    skin = (b[None] > low[:, None] + 1.8) & (b[None] < low[:, None] + 3.4)
    if not full.any() or not skin.any():
        return tip, 0.0, way
    pale, warm = np.percentile(tint[full], 25), np.median(tint[skin])
    usual = np.percentile(light[full], 70)
    rough = np.sqrt(cv2.GaussianBlur((light - cv2.GaussianBlur(light, (0, 0), 2.5)) ** 2, (0, 0), 2.0))  # a tangle of lashes is as grey as shaded white, but not as smooth
    white = inside & (tint < 0.5 * (pale + warm)) & (light > 0.56 * usual) & ((rough < 0.035 * usual) | (light > 0.85 * usual))
    white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, part = cv2.connectedComponents(white)
    share = np.bincount(part[-8:][white[-8:] > 0], minlength=2) if white[-8:].any() else np.zeros(2)
    blob = part == max(1, int(share.argmax()))
    rows = np.flatnonzero(blob.sum(1) >= 3)
    if not share.any() or not len(rows):
        return tip, 0.0, way
    end = a[rows[0]]
    last = rows[(rows >= rows[0]) & (rows < rows[0] + 6)]
    middle = np.average(np.tile(b, (len(last), 1)), weights=blob[last])
    inward = float(np.clip(end - 1.3, 0.0, 4.5))
    return tip + (way * inward + down * middle * min(1.0, inward)) * per_mm, inward, way


def crease(image: np.ndarray, p: np.ndarray, up: np.ndarray, per_mm: float, floor: np.ndarray, marked: tuple[int, int], low: float = -1.2, high: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    """Move a line of points up or down, in mm, onto the dark crease that runs beside it, but no lower than `floor`. `up` are unit steps in pixels.
    Landmarks stand behind the points from the first to the second of `marked`; those before and after are a guess.
    Also returns how much of a crease one sees at each point, 0 to 1: it is darkest in the middle and fades toward both ends, by how much is up to the person."""
    grey = cv2.GaussianBlur(image.astype(np.float32).mean(2), (0, 0), 0.08 * per_mm)
    o, along = np.arange(low - 1.4, high + 1.41, 0.1), np.linspace(-0.9, 0.9, 25)
    q = p[:, None] + up[:, None] * o[None, :, None] * per_mm - 0.5
    # Lashes stand across the crease and are as dark. A crease is dark for a good millimetre along its way, a lash is not: so only what the lighter half of that way shows counts.
    q = q[None] + along[:, None, None, None] * per_mm * (up @ np.array([[0, 1], [-1, 0.0]]))[None, :, None]
    g = cv2.remap(grey, q[..., 0].reshape(-1, len(o)).astype(np.float32), q[..., 1].reshape(-1, len(o)).astype(np.float32), cv2.INTER_LINEAR).reshape(len(along), len(p), len(o))
    g = gaussian_filter1d(gaussian_filter1d(np.percentile(g, 68, axis=0), 1.6, axis=1), 0.8, axis=0)
    deep = np.max([np.minimum(np.roll(g, d, 1), np.roll(g, -d, 1)) - g for d in (6, 9, 13)], axis=0)  # against the skin on both sides, near or further away
    ok = (o >= low - 1e-6) & (o <= high + 1e-6)
    deep, o = np.where(o[None] < floor[:, None], -50, deep)[:, ok], o[ok]
    cost, back = np.zeros_like(deep), np.zeros(deep.shape, np.int64)
    jump = 40.0 * (o[:, None] - o[None]) ** 2
    cost[0] = -deep[0]
    for i in range(1, len(p)):  # the smoothest path through the darkest places
        total = cost[i - 1][None] + jump
        back[i] = total.argmin(1)
        cost[i] = total.min(1) - deep[i]
    k = [int(cost[-1].argmin())]
    for i in range(len(p) - 1, 0, -1):
        k.append(int(back[i, k[-1]]))
    k = np.array(k[::-1])
    # From where it can no longer be made out, it goes on as far beside the line as it was last seen. And beyond the landmarks it does not turn down into the eye.
    seen = deep[np.arange(len(p)), k]
    move, faint = o[k], np.flatnonzero(gaussian_filter1d(seen, 1) < 3.0)
    middle = (marked[0] + marked[1]) // 2
    if middle in faint:
        return np.zeros(len(p)), np.full(len(p), 0.35)
    shows = np.clip(gaussian_filter1d(np.maximum(seen, 0), 0.6 * per_mm / max(1e-6, float(np.linalg.norm(np.diff(p, axis=0), axis=1).mean())), mode="nearest"), 0, None)
    shows = np.clip(shows / np.percentile(shows[marked[0] : marked[1]], 80), 0, 1)
    first, last = max(faint[faint < middle], default=-1) + 1, min(faint[faint > middle], default=len(p)) - 1
    move[:first], move[last + 1 :] = move[first], move[last]
    move[: marked[0]] = np.maximum(move[: marked[0]], move[marked[0]] - 0.2)
    move[marked[1] :] = np.maximum(move[marked[1] :], move[marked[1] - 1] - 0.4)
    return gaussian_filter1d(move, 1.2, mode="nearest"), shows


PLAIN = 0.6  # of how clearly the edge shows over and under the iris itself: as far toward the nose as it still shows so well it is read


def lid_edge(image: np.ndarray, p: np.ndarray, into: np.ndarray, per_mm: float, iris: np.ndarray, usual: np.ndarray, nose: float, upper: bool = False, reach=(-0.6, 1.9)) -> tuple[np.ndarray, np.ndarray]:
    """How far, in mm along `into`, the lid's real edge lies from a line of points, and where that can be believed.

    It is where the colours of the eye take over from those of skin and lashes. Lightness counts little: the upper lid's shade makes white as dark as skin. `iris` is its circle in pixels, `usual` what to expect at each
    point, `nose` 1 or -1 for the side of the picture the nose is on.
    """
    o = np.arange(-2.6, 3.01, 0.05)
    lab = cv2.cvtColor(cv2.GaussianBlur(image, (0, 0), max(0.4, 0.04 * per_mm)).astype(np.float32) / 255, cv2.COLOR_RGB2LAB) * [0.2, 1.0, 1.0]
    q = p[:, None] + into[:, None] * o[None, :, None] * per_mm - 0.5
    see = cv2.remap(lab.astype(np.float32), q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    r = np.linalg.norm(q + 0.5 - iris[:2], axis=2) / iris[2]

    def kinds(x, k):
        x = np.float32(x.reshape(-1, 3))
        return cv2.kmeans(x, k, None, (3, 30, 0.2), 3, cv2.KMEANS_PP_CENTERS)[2]

    cv2.setRNGSeed(1)
    y, x = np.mgrid[: image.shape[0], : image.shape[1]] if image.size < 3e6 else np.mgrid[int(iris[1] - 3 * iris[2]) : int(iris[1] + 3 * iris[2]), int(iris[0] - 3 * iris[2]) : int(iris[0] + 3 * iris[2])]
    dx, dy = (x + 0.5 - iris[0]) / iris[2], (y + 0.5 - iris[1]) / iris[2]
    far = np.hypot(dx, dy)
    color = lab[y, x]
    ring, white = kinds(color[(far > 0.5) & (far < 0.98) & (abs(dy) < 0.4)], 4), kinds(color[(abs(dx) > 1.12) & (abs(dx) < 1.4) & (abs(dy) < 0.12)], 2)
    skin = kinds(see[(slice(None), o < -0.5)], 6)
    off = lambda c: np.linalg.norm(see[:, :, None] - c[None, None], axis=3).min(2)
    eye = np.where(r < 0.9, off(ring), np.where(r > 1.08, off(white), np.minimum(off(ring), off(white))))
    say = np.clip((off(skin) - eye) / 12, -1, 1)  # above 0: looks like the eye
    say = gaussian_filter1d(say, 0.6 * per_mm / np.linalg.norm(np.diff(p, axis=0), axis=1).mean(), axis=0, mode="nearest")
    total = np.cumsum(say, 1)
    ok = (o >= reach[0]) & (o <= reach[1])
    gain = (total[:, -1:] - 2 * total)[:, ok] * 0.05 - 0.1 * (o[ok] - usual[:, None]) ** 2
    jump = 30.0 * (o[ok][:, None] - o[ok][None]) ** 2
    cost, back = -gain[0], []
    for g in gain[1:]:
        all_ = cost[None] + jump
        back.append(all_.argmin(1))
        cost = all_.min(1) - g
    k = [int(cost.argmin())]
    for b in back[::-1]:
        k.append(int(b[k[-1]]))
    found = o[ok][k[::-1]]
    aside = (p[:, 0] - iris[0]) * nose / iris[2]
    # Nearer the corners pink tissue looks like skin. Toward the nose the white still meets the upper lid at a line: as long as it plainly does, that is read too. Left to the landmarks the upper lids came out up
    # to 1.7 mm too high there, and almond eyes round. The lower lid has pink tissue along it there, and where that shows less than it does under the iris nothing is believed.
    side = lambda a, b: np.array([v[(o > f + a) & (o < f + b)].mean() for v, f in zip(say, found)])
    plain = gaussian_filter1d(side(0.1, 0.8) - side(-0.8, -0.1), 1.5)
    plain = plain > PLAIN * np.median(plain[abs(aside) < 1])
    near = (aside < 1.0) | (plain & (aside < 1.95)) if upper else (aside < 0.6) | (plain & (aside < 1.0))
    return found, (aside > -1.55) & near & (found > reach[0] + 0.04) & (found < reach[1] - 0.04)


# ---------------------------------------------------------------- one eye


@dataclass
class Socket:
    side: str
    centre: np.ndarray  # metres, in the resting body
    size: float  # this person's iris over the measured eye's
    gaze: np.ndarray  # where the eye points in the photograph
    tips: np.ndarray  # inner and outer corner, mm from the centre
    A: np.ndarray = field(init=False)  # from inner to outer corner
    F: np.ndarray = field(init=False)
    U: np.ndarray = field(init=False)
    ends: np.ndarray = field(init=False)  # angle from A of the outer and the inner corner
    blush: list | None = None
    nook: np.ndarray = field(init=False)  # inner and outer corner: place on the flat map, way into the opening, height of the floor there
    upper: np.ndarray = field(init=False)  # lid edges by TABLE place, as angles about A
    lower: np.ndarray = field(init=False)
    meet: np.ndarray = field(init=False)
    sink: tuple = SINK

    def __post_init__(self):
        self.R = BALL * self.size
        self.A = unit(self.tips[1] - self.tips[0])
        self.F = unit(self.gaze - self.A * (self.gaze @ self.A))
        self.U = np.cross(self.F, self.A) * (1 if self.side == "left" else -1)
        self.ends = np.arccos(unit(self.tips) @ self.A)[::-1]
        q = self.chart(unit(self.tips))
        way = unit(q[::-1] - q)
        self.nook = np.c_[q, way, np.maximum(np.linalg.norm(self.tips, axis=1) - self.R - thick([1.0, 0.0]), 0)]

    @property
    def K(self):
        """Lids swing about this axis; a positive angle lifts them."""
        return np.cross(self.F, self.U)

    # Angle from the axis between the corners, and angle around it
    def polar(self, d):
        return np.arccos(np.clip(d @ self.A, -1, 1)), np.arctan2(d @ self.U, d @ self.F)

    def from_polar(self, lam, phi):
        s = np.sin(lam)[..., None]
        return np.cos(lam)[..., None] * self.A + s * (np.cos(phi)[..., None] * self.F + np.sin(phi)[..., None] * self.U)

    # A flat map of directions, mm on the ball, x toward the outer corner and y up
    def chart(self, d):
        a = np.arccos(np.clip(d @ self.F, -1, 1))
        k = np.where(a > 1e-6, a / np.maximum(np.sin(a), 1e-9), 1.0) * self.R
        return np.stack([d @ self.A * k, d @ self.U * k], -1)

    def unchart(self, q):
        a = np.linalg.norm(q, axis=-1, keepdims=True) / self.R
        k = np.where(a > 1e-6, np.sin(a) / np.maximum(a, 1e-9), 1.0) / self.R
        return np.cos(a) * self.F + k * (q[..., :1] * self.A + q[..., 1:] * self.U)

    def swing(self, v, angle):
        c, s, K = np.cos(angle)[..., None], np.sin(angle)[..., None], self.K
        return v * c + np.cross(K, v) * s + (v @ K)[..., None] * K * (1 - c)

    @staticmethod
    def sinks(t):
        """How much of the outer corner's way down, and of the way toward the nose, a place along the lids takes part in."""
        return np.clip(1 - t / 0.36, 0, 1.12) ** 2, np.exp(-(((t - 0.25) / 0.27) ** 2))

    def sunk(self, d, much, k):
        """An outer corner goes along with the upper lid, here a share k of its way down. That is why shut lids meet in a nearly level line, and not in one that turns up at the end."""
        k = np.clip(k, -0.6, 1)
        down, in_ = (much * w * s * k * (0.62 + 0.38 * k * k) / (self.R + 1.5) for w, s in zip(self.sinks((self.polar(d)[0] - self.ends[0]) / (self.ends[1] - self.ends[0])), self.sink))
        return unit(d - self.U * down[..., None] - self.A * in_[..., None])

    def lam(self, t):
        return self.ends[0] + (self.ends[1] - self.ends[0]) * t

    def place(self, lam):
        return np.clip((lam - self.ends[0]) / (self.ends[1] - self.ends[0]), 0, 1)

    def taut(self, x, h):
        """Height over the ball of a line that is pulled from the ball up to a corner of height h, at this distance from the corner."""
        a = np.maximum(np.arccos(self.R / (self.R + h)) - np.maximum(x, 0) / self.R, 0)
        return self.R * (1 / np.cos(a) - 1)

    def corner(self, d):
        """Height over the ball at which lids pass the corners, which stand clear of it."""
        q = self.chart(d)
        (x0, y0, wx, wy, h), (x1, y1, vx, vy, k) = self.nook
        x, y = (q[..., 0] - x0) * wx + (q[..., 1] - y0) * wy, (q[..., 1] - y0) * wx - (q[..., 0] - x0) * wy
        u, v = (q[..., 0] - x1) * vx + (q[..., 1] - y1) * vy, (q[..., 1] - y1) * vx - (q[..., 0] - x1) * vy
        return np.maximum(self.taut(x, h) * (1 - ramp((abs(y) - 3) / 4)), self.taut(u, k) * (1 - ramp((abs(v) - 3) / 4)))

    def bare(self, d, gaze=None):
        """Height of the cornea over the ball."""
        return self.size * bulge(np.arccos(np.clip(d @ (self.gaze if gaze is None else gaze), -1, 1)))

    def wet(self, d, tight, gaze=None):
        """The part of a point's height that follows the exact surface of the eye."""
        return np.where(tight > 1, self.bare(d, gaze), np.minimum(tight, 1) * self.height(d, gaze))

    def height(self, d, gaze=None):
        """Height of the wet surface over the ball."""
        th = np.arccos(np.clip(d @ (self.gaze if gaze is None else gaze), -1, 1))
        return np.maximum(self.size * bulge(th), self.corner(d))

    def soft(self, d, gaze=None):
        th = np.arccos(np.clip(d @ (self.gaze if gaze is None else gaze), -1, 1))
        return np.maximum(self.size * broad(th), self.corner(d))


FOLD = (4, 7, 10, 13, 16, 19)  # columns of the marks on the fold, seven steps up from the edge
FRONT = [(11, 4), (3, 4), *((3, c) for c in range(6, 36, 2)), (2, 36)]  # the model's front lid edge: inner tip, along the upper lid, back along the lower


def look(lens: Portrait, cuts: list[Cut], rest: np.ndarray, log=print) -> list[Socket]:
    """Both eyeballs, sized by the irises and placed on the lines of sight, with the lid lines of the photograph."""
    grey = lens.image.mean(2).astype(np.float32)
    rims, edges, ends, fits = [], [], [], []
    for c in cuts:
        k = [c.find(lens.marks, r, [col])[0] for r, col in FRONT]
        p = lens.found[k]
        mid = p[[3, 4, 5, 13, 14, 15]].mean(0)
        fit, step = limbus(grey, *(mid + lens.shift - 0.5), IRIS * lens.per_mm)
        if step < 6:  # no clear rim: trust the average eye
            fit = np.array([*(mid + lens.shift - 0.5), IRIS * lens.per_mm])
        fits.append((k, p, fit, step))
    wide = np.mean([fit[2] for _, _, fit, _ in fits])
    holes = both_pupils(grey, [(*fit[:2], wide) for _, _, fit, _ in fits])
    lens.pupil = holes[0][0][2] / wide if min(sure for _, sure in holes) > 0.3 else None  # of the iris
    for (k, p, fit, step), (hole, sure) in zip(fits, holes):
        if sure > 0.3:  # lids cover an iris above and below, so its sides say little about how high it stands; the pupil in its middle does
            fit[1] = hole[1]
        rims.append(np.array([*(fit[:2] + 0.5 - lens.shift), fit[2] / lens.per_mm, step]))
        p[9] = _meet(p[[7, 8]], p[[11, 10]], p[9], 1.6 * lens.per_mm)  # as far out as it can be
        q, inward, way = outer_corner(lens.image, p[9] + lens.shift, p[[9, 8, 7, 6, 5]] + lens.shift, p[[9, 10, 11, 12, 13]] + lens.shift, np.r_[fit[:2] + 0.5, fit[2]], lens.per_mm)
        p[9] = q - lens.shift
        ends.append((p, inward, way))
        p[0] = inner_corner(lens.image, p[0] + lens.shift, fit[:2] + 0.5, lens.per_mm) - lens.shift
        edges.append((k, p))
    for p, inward, way in ends:  # the two sides of a face steady each other
        p[9] += way * 0.5 * (np.mean([e[1] for e in ends]) - inward) * lens.per_mm
    log(f"[eyelids] outer corners {[round(e[1], 1) for e in ends]} mm inside where the landmarks meet")
    iris = float(np.clip(np.mean([r[2] for r in rims]), 5.2, 6.7))
    size, seats = iris / IRIS, []
    want = size * BALL + LID
    for c, rim, (k, p) in zip(cuts, rims, edges):
        out = 1 if c.side == "left" else -1
        at, g = lens.ray(rim[:2], rest[lens.marks[k[4]]])
        side = unit(np.cross([0, 1, 0], g))
        axis = unit(g * np.cos(KAPPA) + side * out * np.sin(KAPPA))
        rays = [lens.ray(q, rest[lens.marks[i]]) for q, i in zip(p, k)]
        x = np.array([r[0] for r in rays]) * 1000
        need = np.full(len(k), want) + size * np.where(np.isin(np.arange(len(k)), (3, 4, 5, 6)), 0.6, 0.0)
        need[0], need[9] = want + 1.8, want + 0.5
        weight = np.where(np.isin(np.arange(len(k)), (0, 1, 2, 8, 9, 10, 16, 17)), 0.3, 1.0)
        base = at * 1000 - LIMBUS * size * axis
        miss = [(float((weight * (np.linalg.norm(x - base - g * s, axis=1) - need) ** 2).sum()), s) for s in np.arange(-15, 15, 0.05)]
        seats.append([base, g, min(miss)[1], axis, x, np.array([r[1] for r in rays])])
    # Two eyes in one head sit at much the same depth.
    mean = np.mean([(b + g * s)[2] for b, g, s, *_ in seats])
    eyes = []
    for c, rim, own, (base, g, s, axis, x, ways) in zip(cuts, rims, edges, seats):
        s += 0.5 * (mean - (base + g * s)[2]) / g[2]
        centre = base + g * s
        rel = x - centre
        R = size * BALL

        def along(j, height, firm):
            """Slide a lid point along its line of sight to the height it should have over the ball."""
            w = np.arange(-6, 6.01, 0.02)
            q = rel[j] + ways[j] * w[:, None]
            return q[np.argmin(((np.linalg.norm(q, axis=1) - R - height) / firm) ** 2 + (w / 1.5) ** 2)]

        nook = None
        for again in (False, True):
            white = {}
            tips = np.array([along(0, 3.3, 1.2), along(9, 1.7, 0.6)])
            eye = Socket(c.side, centre / 1000, size, axis, tips)
            # The lid lines have their natural shape in the picture, so they are smoothed there and then laid on the eye.
            across = unit(np.cross([0, 1, 0], g)) * (1 if c.side == "left" else -1)
            rise = np.cross(g, across) * (1 if c.side == "left" else -1)
            flat = np.array([along(j, 1.5, 0.5) for j in range(18)]) @ np.stack([across, rise], 1)
            flat[0], flat[9] = tips @ np.stack([across, rise], 1)
            w = (flat[:, 0] - flat[9, 0]) / (flat[0, 0] - flat[9, 0])
            trust = np.where(np.isin(np.arange(18), (8, 10, 17)), 0.15, 1.0)  # these three sit inside the edge
            # A landmark right beside the corner would bend the line sharply there, and one beyond it says nothing.
            trust *= ramp(((flat[9, 0] - flat[:, 0]) * np.sign(flat[9, 0] - flat[0, 0]) - 1.0) / 2.5)
            n = np.linspace(0, 1, 6 * TABLE)
            table = np.linspace(0, 1, TABLE)
            deep = tips @ g
            for name, k_ in (("upper", slice(1, 9)), ("lower", slice(10, 18))):
                base = lambda q: flat[9, 1] + (flat[0, 1] - flat[9, 1]) * q
                line = base(n) + _arc(w[k_], flat[k_, 1] - base(w[k_]), trust[k_], len(n))
                high = thick(n) if name == "upper" else np.full(len(n), 0.02)  # above, the front edge hides the rest; below, one sees the line where the lid touches the eye

                def lay(line):
                    q = across * (flat[9, 0] + (flat[0, 0] - flat[9, 0]) * n)[:, None] + rise * line[:, None]
                    off = (q * q).sum(1)
                    z = deep[1] + (deep[0] - deep[1]) * n
                    for _ in range(30):
                        far = eye.R + eye.height(unit(q + g * z[:, None])) + high
                        z = 0.5 * z + 0.5 * np.where(far**2 > off, np.sqrt(np.maximum(far**2 - off, 0)), z)
                    z[0], z[-1] = deep[1], deep[0]
                    return q + g * gaussian_filter1d(z, 6, mode="nearest")[:, None]

                sign, row = (-1, 1) if name == "upper" else (1, 2)
                usual = PchipInterpolator(INSIDE[0], INSIDE[row])(n)
                p = (lens(lay(line) / 1000 + eye.centre) + lens.shift)[::6]
                step = gaussian_filter1d(np.gradient(p, axis=0), 4, axis=0, mode="nearest")
                into = unit(np.stack([-step[:, 1], step[:, 0]], 1))
                circle = np.r_[rim[:2] + lens.shift, rim[2] * lens.per_mm]
                into *= np.sign(((circle[:2] - p) * into).sum())
                found, ok = lid_edge(lens.image, p, into, lens.per_mm, circle, usual[::6], np.sign((lens(tips / 1000 + eye.centre) @ [1, 0]) @ [1, -1]), name == "upper")
                white[name] = (p + into * found[:, None] * lens.per_mm)[ok]
                sure = ok.sum()
                firm = np.where(ok, 0.2, 0.04)
                if nook:  # in the inner corner the lines read there
                    line_, slide = nook[1 if name == "upper" else 2], np.arange(-2.6, 2.61, 0.02)
                    gap = np.linalg.norm((p[:, None] + into[:, None] * slide[None, :, None] * lens.per_mm)[:, :, None] - line_[None, None, ::2], axis=3).min(2) / lens.per_mm
                    there = (gap.min(1) < 0.08) & ~ok
                    if name == "lower":  # a shade below the pink tissue is easily taken for the lid: further than this from where lids usually lie it was no lid
                        there &= np.abs(slide[gap.argmin(1)] - usual[::6]) < 1.0
                    found, ok, firm = np.where(there, slide[gap.argmin(1)], found), ok | there, np.where(there, 0.5 if name == "upper" else 0.2, firm)
                # A lower lid runs in one sweep from corner to corner. What is read of it near the nose is out by half a millimetre this way or that, and followed closely it had a kink there.
                move = usual + _arc(n[::6], np.where(ok, found - usual[::6], 0), firm, len(n), (10 if name == "upper" else 5) if nook else 7)
                line = line + sign * move * np.sqrt(1 + np.gradient(line, (flat[0, 0] - flat[9, 0]) * n) ** 2)
                log(f"[eyelids] {c.side}: {name} edge {np.round(move[len(n) // 8 :: len(n) // 8][:7], 2).tolist()} mm inside its landmarks, outer to inner, seen at {sure} of {len(n[::6])} places")
                lam, phi = eye.polar(unit(lay(line)))
                t = np.maximum.accumulate(eye.place(lam))
                t[0], t[-1] = 0, 1
                setattr(eye, name, gaussian_filter1d(np.interp(table, t, phi), 1.0, mode="nearest"))
            if again:
                break
            nook = nook_lines(lens.image, lens(eye.tips[0] / 1000 + eye.centre) + lens.shift, white["upper"][-1], white["lower"][-1], lens.per_mm)
            if nook is None:
                break
            log(f"[eyelids] {c.side}: the inner corner lies {np.linalg.norm(nook[0] - lens.shift - lens(eye.tips[0] / 1000 + eye.centre)) / lens.per_mm:.1f} mm from where the dark wedge ends, both edges are read over {len(nook[1]) / 20:.1f} mm")
            at, ways[0] = lens.ray(nook[0] - lens.shift, rest[lens.marks[own[0][0]]])
            rel[0] = at * 1000 - centre
        eye.lower[[0, -1]] = eye.upper[[0, -1]]
        # Toward the inner corner the lids come together and run into it as one line, without a bend.
        middle, half = 0.5 * (eye.upper + eye.lower), np.maximum(0.5 * (eye.upper - eye.lower), 0)
        even = lambda a, how: gaussian_filter1d(np.pad(a, 16, mode="reflect", reflect_type=how), 4.0)[16:-16]
        late = ramp((table - 0.80) / 0.12)
        middle += late * (even(middle, "odd") - middle)
        half += late * (even(half, "odd") - half)
        eye.upper, eye.lower = middle + np.maximum(half, 0), middle - np.maximum(half, 0)
        pts = np.array([along(j, float(eye.height(unit(rel[j])) + thick(eye.place(eye.polar(unit(rel[j]))[0]))), 0.2) for j in range(18)])
        pts[0], pts[9] = tips
        eye.meet = eye.lower + MEET * (eye.upper - eye.lower)
        eye.points = pts
        eyes.append(eye)
        i = TABLE // 2
        log(f"[eyelids] {c.side}: iris {2 * rims[len(eyes) - 1][2]:.1f} mm (step {rims[len(eyes) - 1][3]:.0f}), eyeball {2 * R:.1f} mm, centre {np.round(centre, 1).tolist()}, "
            f"corner to corner {np.linalg.norm(tips[1] - tips[0]):.1f} mm, open {eye.R * (eye.upper[i] - eye.lower[i]):.1f} mm, floors {eye.nook[:, 4].round(1).tolist()} mm")
    return eyes


def opened(eyes: list[Socket], seen: list[Socket], log=print, short: dict | None = None) -> None:
    """A head that is drawn again, larger, holds its eyes more shut or more open than she did when she was cast: 0.7 mm, and she looks tired. So the sharper picture gives the lines of
    the lids, and the one she was cast from how far they stand apart. What is laid over the lines is one smooth swell from corner to corner, the same for both eyes: single places of an
    edge are read wrong in either picture, and nothing may bend a lid.
    short: how many mm higher each lid stood in her photograph than on the page when both were read the same way (lids_open.py). Rims and the roots of lashes cover a little of what is open."""
    t = np.linspace(0, 1, TABLE)
    swell = np.stack([np.sin(np.pi * t), np.sin(2 * np.pi * t)], 1)
    sure = (t > 0.15) & (t < 0.75)  # beside the corners wet spots and shade pass for the edge
    for name in ("upper", "lower"):
        more = np.concatenate([(getattr(b, name) - getattr(a, name))[sure] for a, b in zip(eyes, seen)])
        much = least_squares(lambda k: np.r_[np.tile(swell[sure], (len(eyes), 1)) @ k - more, 0.3 * k[1]], np.zeros(2), loss="soft_l1", f_scale=0.015).x
        add = float(np.clip((short or {}).get(name, 0.0), -0.8, 0.8))
        for e in eyes:
            setattr(e, name, getattr(e, name) + swell @ much + add / e.R * swell[:, 0])
        log(f"[eyelids] {name} lids {eyes[0].R * (swell[len(t) // 2] @ much):+.2f} mm in the middle, as she was cast" + (f", and {add:+.2f} mm that the page showed less" if add else ""))
    for e in eyes:
        half = np.maximum(0.5 * (e.upper - e.lower), 0)
        middle = 0.5 * (e.upper + e.lower)
        e.upper, e.lower = middle + half, middle - half
        e.meet = e.lower + MEET * (e.upper - e.lower)


def _meet(a, b, tip, most):
    """The outer corner, where the two lid lines run together. The landmark there cuts the corner off."""
    da, db = a[1] - a[0], b[1] - b[0]
    s = np.linalg.solve(np.stack([da, -db], 1), b[0] - a[0])
    way = a[0] + s[0] * da - tip
    out = np.sign(da[0]) * way[0]
    return tip + way * min(1, most / np.linalg.norm(way)) if s.min() > 0 and out > 0 else tip


def _arc(t, phi, w, count, waves=6):
    """A smooth lid line through the points that starts and ends at the corners."""
    k = np.arange(1, waves + 1)
    B = np.sin(np.pi * np.outer(t, k))
    c = np.linalg.solve(B.T @ (w[:, None] * B) + 2e-4 * np.diag(k**4), B.T @ (w * phi))
    return np.sin(np.pi * np.outer(np.linspace(0, 1, count), k)) @ c


# ---------------------------------------------------------------- the strip


class Chart:
    """The skin around one eye laid flat the way the body's texture has it: regular, and the same for every character.

    Coordinates are roughly millimetres; x runs toward the outer corner and y up.
    """

    def __init__(self, eye: Socket, c: Cut, lens: Portrait, body: dict, first: np.ndarray):
        uv = body["uv"].astype(np.float64)
        self.front = first[[lens.marks[c.find(lens.marks, r, [col])[0]] for r, col in FRONT]]
        self.P = (body["p"].astype(np.float64) - eye.centre) * 1000
        self.mid = uv[self.front].mean(0)
        x = unit(uv[self.front[9]] - uv[self.front[0]])
        y = np.array([-x[1], x[0]])
        y *= np.sign((uv[self.front[4]] - uv[self.front[14]]) @ y)
        T = body["tri"]
        T = T[(np.linalg.norm(self.P[T].mean(1), axis=1) < 55) & (np.linalg.norm(uv[T].mean(1) - self.mid, axis=1) < 0.06)]
        a, b = self.P[T[:, 1]] - self.P[T[:, 0]], self.P[T[:, 2]] - self.P[T[:, 0]]
        e, f = uv[T[:, 1]] - uv[T[:, 0]], uv[T[:, 2]] - uv[T[:, 0]]
        scale = np.sqrt(np.median(np.linalg.norm(np.cross(a, b), axis=1) / np.maximum(abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]), 1e-12)))
        self.xy = (uv - self.mid) @ np.stack([x, y], 1) * scale
        self.T, self.tree = T, cKDTree(self.xy[T].mean(1))

    def at(self, q: np.ndarray):
        """The triangle under each place on the flat map, and the place in it."""
        shape, q = q.shape[:-1], q.reshape(-1, 2)
        k = self.tree.query(q, 32)[1]  # triangles of much the same size, so the right one is among those whose middles are nearest
        T = self.xy[self.T[k]]
        e, f, w = T[..., 1, :] - T[..., 0, :], T[..., 2, :] - T[..., 0, :], q[:, None] - T[..., 0, :]
        det = e[..., 0] * f[..., 1] - e[..., 1] * f[..., 0]
        u, v = (w[..., 0] * f[..., 1] - w[..., 1] * f[..., 0]) / det, (e[..., 0] * w[..., 1] - e[..., 1] * w[..., 0]) / det
        bary = np.clip(np.stack([1 - u - v, u, v], -1), 0, 1)
        bary /= bary.sum(-1, keepdims=True)
        best = np.linalg.norm((bary[..., None] * T).sum(-2) - q[:, None], axis=-1).argmin(1)
        i = np.arange(len(q))
        return self.T[k[i, best]].reshape(*shape, 3), bary[i, best].reshape(*shape, 3)

    def skin(self, q: np.ndarray) -> np.ndarray:
        tri, bary = self.at(q)
        return (self.P[tri] * bary[..., None]).sum(-2)


@dataclass
class Columns:
    """Lines on the flat map from the lid edge out to the body, with the sculpted skin along each."""

    t: np.ndarray  # place along the lid tables: 0 outer corner, 1 inner
    up: np.ndarray
    turn: np.ndarray  # 0..2 pi around the eye
    q0: np.ndarray
    q1: np.ndarray
    share: np.ndarray  # samples along a line, 0..1
    far: np.ndarray  # millimetres of skin from the edge to each sample
    line: np.ndarray  # those samples in space

    def share_at(self, a):
        return np.stack([np.interp(a[j], self.far[j], self.share) for j in range(len(a))])

    def on(self, a):
        """The sculpted skin this many millimetres out along each column."""
        return np.stack([np.stack([np.interp(a[j], self.far[j], self.line[j, :, k]) for k in range(3)], -1) for j in range(len(a))])

    def nearest(self, p, low, high):
        """How far out along each column the sculpted skin comes nearest to a point."""
        a = low[:, None] + (high - low)[:, None] * np.linspace(0, 1, 81)
        return gaussian_filter1d(a[np.arange(len(a)), np.linalg.norm(self.on(a) - p[:, None], axis=2).argmin(1)], 2, mode="wrap")

    def flat(self, share):
        return self.q0[:, None] + share[..., None] * (self.q1 - self.q0)[:, None]


def columns(eye: Socket, chart: Chart, loop_ids: np.ndarray) -> Columns:
    order = [*range(9, 0, -1), 0, *range(17, 9, -1), 9]
    knots = chart.xy[chart.front[order]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    edge = CubicSpline(s, knots, bc_type="periodic")
    t = eye.place(eye.polar(unit(eye.points))[0])
    t[9], t[0] = 0, 1
    above, below = PchipInterpolator(s[:10], np.maximum.accumulate(t[order[:10]])), PchipInterpolator(s[9:], np.minimum.accumulate(np.r_[t[order[9:-1]], 0]))
    dense = np.linspace(0, s[-1], 6001)
    q0 = edge(dense)

    rim = chart.xy[loop_ids]
    fine = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    ray = np.stack([np.cos(fine), np.sin(fine)], 1)
    e = np.roll(rim, -1, 0) - rim
    det = ray[:, None, 0] * e[None, :, 1] - ray[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        far = (rim[None, :, 0] * e[None, :, 1] - rim[None, :, 1] * e[None, :, 0]) / det
        part = (rim[None, :, 0] * ray[:, None, 1] - rim[None, :, 1] * ray[:, None, 0]) / det
    far = np.where((part >= 0) & (part <= 1) & (far > 0), far, np.inf).min(1)
    # A smooth curve just inside the stepped loop of body vertices.
    smooth = gaussian_filter1d(np.min([np.roll(far, k) for k in range(-12, 13)], 0), 10, mode="wrap") - 0.6

    def spread(q):  # half widths in the four directions
        return np.array([q[:, 0].max(), -q[:, 0].min(), q[:, 1].max(), -q[:, 1].min()])

    a, b = spread(q0), spread(ray * smooth[:, None])
    pick = lambda w, q: np.stack([np.where(q[:, 0] > 0, w[0], w[1]), np.where(q[:, 1] > 0, w[2], w[3])], 1)
    v = q0 / pick(a, q0) * pick(b, q0)
    th = np.arctan2(v[:, 1], v[:, 0])
    th = np.mod(th - DROOP[0] * np.exp(-((th / DROOP[1]) ** 2)), 2 * np.pi)
    q1 = np.interp(th, np.r_[fine, 2 * np.pi], np.r_[smooth, smooth[0]])[:, None] * np.stack([np.cos(th), np.sin(th)], 1)

    at = []
    for m in (dense <= s[9], dense >= s[9]):  # columns crowd toward the corners, where they fan out
        run = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[m], axis=0), axis=1))]
        s0, s1 = run(q0), run(q1)
        at.append(np.interp(np.arange(COLUMNS // 2) / (COLUMNS // 2), 0.55 * s0 / s0[-1] + 0.45 * s1 / s1[-1], dense[m]))
    at = np.concatenate(at)
    up = np.arange(COLUMNS) <= COLUMNS // 2
    pick1 = lambda q: np.stack([np.interp(at, dense, q[:, k]) for k in range(2)], 1)
    q0, q1 = edge(at), pick1(q1)
    share = np.linspace(0, 1, 60) ** 1.15
    line = chart.skin(q0[:, None] + share[None, :, None] * (q1 - q0)[:, None])
    long = np.concatenate([np.zeros((COLUMNS, 1)), np.cumsum(np.linalg.norm(np.diff(line, axis=1), axis=2), 1)], 1)
    # The sculpt's first two millimetres are crushed, so they are replaced by running on from what lies beyond them.
    out = Columns(np.where(up, above(np.minimum(at, s[9])), below(np.maximum(at, s[9]))), up, np.pi * np.where(up, at / s[9], 1 + (at - s[9]) / (s[-1] - s[9])), q0, q1, share, long, line)
    p2, p4 = (out.on(np.full((COLUMNS, 1), k))[:, 0] for k in (2.0, 4.5))
    way = gaussian_filter1d((p4 - p2) / 2.5, 3, axis=0, mode="wrap")
    p2 = gaussian_filter1d(p2, 1.5, axis=0, mode="wrap")
    out.line = np.where((long < 2.0)[..., None], p2[:, None] + (long - 2.0)[..., None] * way[:, None], line)
    # Lashes left ripples in the sculpt beside the lids. Evened out along the lid, less and less toward the corners and further out.
    calm = gaussian_filter1d(gaussian_filter1d(out.line, 5, axis=0, mode="wrap"), 2, axis=1, mode="nearest")
    near = (1 - ramp((long - 5.0) / 5.0)) * ramp(np.sin(out.turn) ** 2 / 0.3)[:, None]
    out.line = out.line + (calm - out.line) * near[..., None]
    return out


@dataclass
class Strip:
    """Grid arrays are (COLUMNS, ROWS, ...), columns running from the outer corner over the upper lid to the inner one and back below."""

    eye: Socket
    cols: Columns
    open: np.ndarray  # mm from the centre
    turn: np.ndarray  # angle about the corners' axis when the lids are shut
    follow: np.ndarray  # how much of the edge's own turn a point takes part in
    lift: np.ndarray  # change of height over the wet surface when shut
    tight: np.ndarray  # follows the exact surface of the eye
    loose: np.ndarray  # follows it softened by the lid's thickness
    clear: np.ndarray  # never nearer to the eye than this
    arc: np.ndarray  # distance from the lid edge along the skin
    drop: np.ndarray  # distance below the rim of the fold: open, shut
    front: np.ndarray  # share of the sky that the front of the fold sees past the lid below it
    share: np.ndarray  # place on the flat map, along its column
    show: np.ndarray  # height of the lid that shows below the fold, nothing where there is no fold
    deep: np.ndarray  # how much of a fold there is: 1 where it hangs over the lid, 0 where it has run out
    mark: np.ndarray  # how much of a crease one sees: it goes on as a line where the fold has run out
    shut: np.ndarray
    outer: np.ndarray  # 0 on the lid, 1 where the body's own surface takes over
    over: np.ndarray  # 1 on the fold, which goes with the brow, 0 on the lid below it, which goes with its edge
    brow: dict  # vertices of the model on the fold, and by TABLE place how much lid shows below it and how much is tucked away behind it, mm
    hang: np.ndarray | None = None  # mm, along the crease of the picture: what `grow` has to raise the fold by so that its edge lies there
    under: dict = field(default_factory=dict)  # the fold below the lower lid: how far from its edge, and how much of it shows at rest
    tail: list = field(default_factory=list)  # where the line of the upper lashes runs on past the outer corner, for each of TAIL: three points of the strip and their shares


NOSE_SIDE = np.array([0.90, 0.88])  # green and blue of the white between iris and inner corner, beside that on the other side of the iris


def blush(eye: Socket, lens: Portrait) -> list | None:
    """How the white of this eye reddens toward its inner corner, at every millimetre from there: what it keeps of each colour beside the white on the other side of the
    iris. How far the red tissue reaches differs from eye to eye, also in one face. None when the picture shows too little of it."""
    from .lashes import linear, unfilm

    tab = np.linspace(0, 1, len(eye.upper))
    picture = unfilm(linear(cv2.GaussianBlur(lens.image, (0, 0), 0.08 * lens.per_mm)))

    def seen(end: int, far: float):
        """Colours of the open eye at places counted from one of its corners."""
        x0, y0, wx, wy, _ = eye.nook[end]
        a, b = (v.ravel() for v in np.meshgrid(np.arange(0.2, far, 0.1), np.arange(-7, 7, 0.1), indexing="ij"))
        d = eye.unchart(np.stack([x0 + a * wx - b * wy, y0 + a * wy + b * wx], 1))
        lam, phi = eye.polar(d)
        k = eye.place(lam)
        low, high = np.interp(k, tab, eye.lower), np.interp(k, tab, eye.upper)
        under, over = eye.R * (high - phi), eye.R * (phi - low)
        t = (phi - low) / np.maximum(high - low, 1e-6)
        clear = np.arccos(np.clip(d @ eye.gaze, -1, 1)) * eye.R - IRIS * eye.size
        ok = (clear > 0.6) & ((under > 0.7) & (over > 0.4) | (abs(t - 0.45) < 0.15) & (high - low > 0.02))
        d, a, clear = d[ok], a[ok], clear[ok]
        q = lens(d * (eye.R + eye.corner(d))[:, None] / 1000 + eye.centre) + lens.shift - 0.5
        return a, clear, np.stack([map_coordinates(picture[..., c], [q[:, 1], q[:, 0]], order=1, mode="nearest") for c in range(3)], 1)

    hue = lambda v: np.median(v[:, 1:] / np.maximum(v[:, :1], 1e-4), axis=0)
    a, clear, v = seen(1, 11)
    best = clear < 2.6
    if best.sum() < 60:
        return None
    white, a_, out = hue(v[best]), *seen(0, 12)[::2]
    for mm in range(12):
        w = out[abs(a_ - mm) < 0.6]
        if len(w) > 25:
            light = w.sum(1)
            w = w[(light > np.percentile(light, 10)) & (light < np.percentile(light, 80))]  # no glints
        out_ = hue(w) / white if len(w) > 15 else np.full(2, np.nan)
        rows = np.array([out_]) if mm == 0 else np.r_[rows, [out_]]
    known = np.flatnonzero(~np.isnan(rows[:, 0]))
    if len(known) < 4:
        return None
    rows = np.stack([np.interp(np.arange(12), known, rows[known, c]) for c in range(2)], 1)
    rows = 0.5 * rows + 0.25 * (rows[np.maximum(np.arange(12) - 1, 0)] + rows[np.minimum(np.arange(12) + 1, 11)])
    # How red the white beside the iris is on this side says more about the lamp than about the eye.
    rows = np.clip(rows * NOSE_SIDE / np.maximum(rows[8:].mean(0), 0.2), 0.25, 1.05)
    return np.round(np.c_[np.clip(0.80 + 0.25 * (rows[:, 0] - 0.35) / 0.65, 0.78, 1.0), rows], 3).tolist()  # and in all it is a little darker


def tail(eye: Socket, lens: Portrait, s: Strip) -> list:
    """In a portrait the lashes of the upper lid do not end at the outer corner of the eye: their line runs on over the skin for about five millimetres and levels out."""
    up = np.flatnonzero(s.cols.up)
    up = up[np.argsort(s.cols.t[up], kind="stable")]
    seen = lambda p: lens(p.reshape(-1, 3) / 1000 + eye.centre).reshape(*p.shape[:-1], 2)
    line, t = seen(s.open[up, EDGE - 2]), s.cols.t[up]
    at = lambda q: np.array([np.interp(q, t, line[:, i]) for i in range(2)])
    start, slope, level = at(0.0), unit((at(0.0) - at(0.15))[None])[0], unit((at(0.0) - at(1.0))[None])[0]
    fine = np.linspace(0, TAIL[-1], 81)
    way = unit(slope + LEVEL * ramp(fine / 3.5)[:, None] * (level - slope))
    path = start + np.r_[np.zeros((1, 2)), np.cumsum(0.5 * (way[1:] + way[:-1]) * np.diff(fine)[:, None], 0)] * lens.per_mm
    j, i = (a.ravel() for a in np.meshgrid(np.arange(COLUMNS), np.arange(EDGE - 1, ROWS - 1), indexing="ij"))
    v = lambda j, i: (j % COLUMNS) * ROWS + i
    tri = np.concatenate([np.stack([v(j, i), v(j + 1, i), v(j + 1, i + 1)], 1), np.stack([v(j, i), v(j + 1, i + 1), v(j, i + 1)], 1)])
    p = s.open.reshape(-1, 3)
    q, near = seen(p)[tri], p[tri].mean(1) @ unit((lens.eye - eye.centre)[None])[0]
    e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    det = e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]
    out = []
    for mm in TAIL:
        g = np.array([np.interp(mm, fine, path[:, c]) for c in range(2)]) - q[:, 0]
        a, b = (g[:, 0] * f[:, 1] - g[:, 1] * f[:, 0]) / det, (e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]) / det
        on = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
        if not on.any():
            break
        k = np.flatnonzero(on)[near[on].argmax()]
        out.append([*tri[k].tolist(), *np.round([1 - a[k] - b[k], a[k], b[k]], 4).tolist()])
    return out


def hollow(front: np.ndarray, path: np.ndarray) -> np.ndarray:
    """How far each column would have to come forward to have no hollow in it: the way up to a string stretched over it."""
    out = np.zeros_like(front)
    for j, (y, x) in enumerate(zip(front, path)):
        top = [0]
        for i in range(1, len(x)):
            while len(top) > 1 and (y[top[-1]] - y[top[-2]]) * (x[i] - x[top[-2]]) <= (y[i] - y[top[-2]]) * (x[top[-1]] - x[top[-2]]):
                top.pop()
            top.append(i)
        out[j] = np.interp(x, x[top], y[top]) - y
    return out


def plate(path: np.ndarray, gaps: np.ndarray, at: np.ndarray, reach: np.ndarray):
    """A thin elastic sheet over the skin rows of the strip. The function it returns takes the edge and the rows, and gives the rows back without
    whatever is shorter than about six times `reach` (mm, one for each place); the edge and the outermost row stay.

    `path` is how far along the skin each place is from the edge, `gaps` how far the next column is at the distances `at`.
    """
    J, I = COLUMNS, SKIN + 1
    s = np.c_[np.zeros(J), path]
    down = np.maximum(np.diff(s, axis=1), 0.03)
    side = np.maximum(np.stack([np.interp(s[j], np.r_[0, at[j]], np.r_[gaps[j, 0], gaps[j]]) for j in range(J)]), 0.03)  # to the next column
    id_ = np.arange(J * I).reshape(J, I)
    wide = 0.5 * (side + np.roll(side, 1, 0))
    tall = np.c_[down[:, :1] / 2, 0.5 * (down[:, 1:] + down[:, :-1]), down[:, -1:] / 2]
    a = np.r_[id_[:, :-1].ravel(), id_.ravel()]
    b = np.r_[id_[:, 1:].ravel(), np.roll(id_, -1, 0).ravel()]
    w = np.r_[(0.5 * (wide[:, 1:] + wide[:, :-1]) / down).ravel(), (0.5 * (tall + np.roll(tall, -1, 0)) / side).ravel()]
    W = sparse.csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (J * I, J * I))
    L = sparse.diags(np.asarray(W.sum(1)).ravel()) - W
    mass = wide * tall
    inside = np.zeros((J, I))
    inside[:, 1:-1] = 1 / mass[:, 1:-1]
    K = (L.T @ sparse.diags(inside.ravel()) @ L).tocsr()
    hold = np.zeros((J, I))
    hold[:, 1:] = mass[:, 1:] / reach**4
    free, fixed = id_[:, 1:-1].ravel(), np.r_[id_[:, 0], id_[:, -1]]
    solve = splu((K[free][:, free] + sparse.diags(hold.ravel()[free])).tocsc())

    def smooth(edge, rows):
        q = np.concatenate([edge, rows], 1).reshape(J * I, -1)
        out = q.copy()
        out[free] = solve.solve(hold.ravel()[free, None] * q[free] - K[free][:, fixed] @ q[fixed])
        return out.reshape(J, I, -1)[:, 1:]

    return smooth


def run_on(q: np.ndarray, steps: int, share: float = 0.7) -> np.ndarray:
    """A flat line of evenly spaced points continued past its last one at the same pace. It bends on as its last stretch did, a little less."""
    d = np.diff(q[-13:], axis=0)
    way = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    bend = share * np.polyfit(np.arange(len(way)), way, 1)[0]
    way = way[-3:].mean() + bend * (1.5 + np.arange(steps))
    return np.r_[q, q[-1] + np.cumsum(np.linalg.norm(d, axis=1).mean() * np.stack([np.cos(way), np.sin(way)], 1), 0)]


EVEN = 2.4, 10.0, 5.0  # mm over which the outer end of the crease is evened along its way; that far from its end it begins, and is in full force so far from it


def evened(q: np.ndarray, way: np.ndarray, here: np.ndarray) -> np.ndarray:
    """Values at the columns `here`, `way` mm along the crease, made even toward its outer end. The end itself keeps its place and its direction."""
    j = np.flatnonzero(here)[np.argsort(way[here])]
    s, y = way[j], q[j].reshape(len(j), -1)
    s, first = np.unique(s, return_index=True)
    fine = np.arange(s[0], s[-1], 0.1)
    v = np.stack([np.interp(fine, s, c) for c in y[first].T], 1)
    n = min(len(fine) - 1, int(3 * EVEN[0] / 0.1))
    v = np.vstack([2 * v[:1] - v[n:0:-1], v, 2 * v[-1:] - v[-2 : -n - 2 : -1]])
    v = gaussian_filter1d(v, EVEN[0] / 0.1, axis=0)[n:-n]
    calm = np.stack([np.interp(way[j], fine, c) for c in v.T], 1)
    much = ramp((way[j] - (s[-1] - EVEN[1])) / (EVEN[1] - EVEN[2]))[:, None]
    new = q.copy()
    new[j] = (q[j].reshape(len(j), -1) * (1 - much) + calm * much).reshape(q[j].shape)
    return new


# mm below the lashes, from the outer corner to the inner one, where the first fold of a lower lid lies on most people. It is shallow at rest and deep in a smile, when the
# muscle round the eye bunches the skin above it into a soft roll.
UNDER = [0, 0.3, 0.6, 0.85, 1.0], [7.0, 6.4, 5.6, 4.4, 3.3]


def under(eye: Socket, lens: Portrait, s: Strip, log=print) -> dict:
    """Where this person's fold below the lower lid lies, in mm over the skin from the lid's edge, at 33 places from the outer corner to the inner one, and how much of it one sees at rest."""
    c = np.flatnonzero(~s.cols.up)
    c = c[np.argsort(s.cols.t[c], kind="stable")]
    arc, grid = s.arc[c][:, EDGE:], np.arange(0, 9.01, 0.1)
    seen = lens((s.open[c][:, EDGE:] / 1000 + eye.centre).reshape(-1, 3)).reshape(*arc.shape, 2) + lens.shift
    fine = np.linspace(0.05, 0.97, 70)
    guess = np.minimum(np.interp(fine, *UNDER), np.interp(fine, s.cols.t[c], arc[:, -1]) - 1.3)
    skin = np.stack([[np.interp(grid, arc[j], seen[j, :, k]) for j in range(len(c))] for k in range(2)], -1)  # columns, distances, x and y in the picture
    skin = np.stack([[np.interp(fine, s.cols.t[c], skin[:, g, k]) for g in range(len(grid))] for k in range(2)], -1).transpose(1, 0, 2)
    at = lambda a: np.stack([[np.interp(a[i], grid, skin[i, :, k]) for i in range(len(fine))] for k in range(2)], 1)
    step = at(guess - 0.5) - at(guess + 0.5)
    long = np.linalg.norm(step, axis=1)
    move, shows = crease(lens.image, at(guess), step / long[:, None], lens.per_mm, np.full(len(fine), -2.2), (4, len(fine) - 4), low=-1.6, high=1.6)
    line = gaussian_filter1d(guess - move / np.maximum(long / lens.per_mm, 0.4), 4, mode="nearest")
    t = np.linspace(0, 1, 33)
    log(f"[eyelids] {eye.side}: the fold below the lower lid lies {np.round(line[::14], 1).tolist()} mm under its edge, outer to inner, and shows {np.round(shows[::14], 1).tolist()}")
    return {"at": np.round(np.interp(t, fine, line), 2).tolist(), "shows": np.round(np.interp(t, fine, gaussian_filter1d(shows, 4, mode="nearest")), 2).tolist()}


def grow(eye: Socket, c: Cut, lens: Portrait, rest: np.ndarray, chart: Chart, loop_ids: np.ndarray, first: np.ndarray, log=print, hung: np.ndarray | None = None) -> Strip:
    """`hung`: how far below the crease of the picture, in mm along its way, the edge of the fold came to lie the last time; it is raised by that."""
    k = columns(eye, chart, loop_ids)
    up, table = k.up, np.linspace(0, 1, TABLE)
    lam = eye.lam(k.t)
    high, low = np.interp(k.t, table, eye.upper), np.interp(k.t, table, eye.lower)
    edge = np.where(up, high, low)
    gap = eye.R * np.sin(lam) * (high - low)
    turn = np.interp(k.t, table, eye.meet) - edge - np.where(up, PRESS * ramp(gap / 0.5) / (eye.R * np.sin(lam)), 0)
    T = np.abs(turn) * eye.R * np.sin(lam)  # how far the edge travels
    width = thick(k.t)
    qe = eye.chart(eye.from_polar(lam, edge))
    tangent = gaussian_filter1d(np.roll(qe, -2, 0) - np.roll(qe, 2, 0), 2, axis=0, mode="wrap")
    away = np.stack([tangent[:, 1], -tangent[:, 0]], 1)
    # Several columns start in the same place at a corner. They fan out there, evenly, from the way of one lid to that of the other.
    good = np.linalg.norm(np.roll(qe, -1, 0) - np.roll(qe, 1, 0), axis=1) > 0.05
    j, a = np.arange(COLUMNS), np.unwrap(np.arctan2(away[good, 1], away[good, 0]))
    once = 2 * np.pi * np.sign(a[-1] - a[0])
    a = np.interp(j, np.r_[j[good] - COLUMNS, j[good], j[good] + COLUMNS], np.r_[a - once, a, a + once])
    away = np.stack([np.cos(a), np.sin(a)], 1)

    # ---- the fold over the upper lid, from the photograph's own landmarks
    at = c.find(lens.marks, 7, FOLD)
    ids, rough = [lens.marks[i] for i in at], lens.found[at]
    u = np.linspace(0, len(at) - 1, 46)
    fine = CubicSpline(np.arange(len(at)), rough)(u)
    # No mark lies as far as the crease goes: in every photograph it passes the outer corner of the eye and ends in the fine lines beside it, and on the
    # other side it runs down almost to the inner corner.
    before, beyond = (int(round(mm * lens.per_mm / np.linalg.norm(np.diff(end, axis=0), axis=1).mean())) for mm, end in zip(PAST, (fine[:12], fine[-12:])))
    longer = lambda a: run_on(run_on(a[::-1], before)[::-1], beyond)
    marked, fine = before + len(u), longer(fine)
    normal = unit(np.gradient(fine, axis=0) @ np.array([[0, 1], [-1, 0.0]]))
    normal *= np.sign((normal @ [0, -1]).sum())
    lash = lens(np.stack([eye.from_polar(eye.lam(q), a) * (eye.R + LID) for q, a in zip(table, eye.upper)]) / 1000 + eye.centre)
    clear = ((fine[:, None] - lash[None]) * normal[:, None]).sum(2)[np.arange(len(fine)), np.linalg.norm(fine[:, None] - lash[None], axis=2).argmin(1)] / lens.per_mm
    floor = np.maximum(0.7 - clear, -1.2)
    floor[marked:] = np.minimum(floor[marked:], floor[marked - 1] - np.minimum(0.35 * np.linspace(0, PAST[1], beyond), 1.6))  # past the corner no lid is in its way
    move, shows = crease(lens.image, fine + lens.shift, normal, lens.per_mm, floor, (before, marked), low=-3.0)
    move = np.maximum(move, floor)
    wanted = fine + normal * move[:, None] * lens.per_mm
    line = wanted if hung is None else wanted + normal * hung[:, None] * lens.per_mm
    log(f"[eyelids] {c.side}: crease in the picture lies {np.round(move[before:marked:9], 1).tolist()} mm above its landmarks, inner to outer, and shows {np.round(shows[:: max(1, len(shows) // 12)], 1).tolist()} along its whole way")
    all_along = lambda a: CubicSpline(np.arange(len(at)), a)(u)
    flat = longer(all_along(chart.xy[first[ids]]))
    skin_there = lambda q: chart.skin(q[None])[0] / 1000 + eye.centre
    near = np.r_[skin_there(flat[:before]), all_along(rest[ids]), skin_there(flat[marked:])]
    rays = [lens.ray(q, x) for q, x in zip(line, near)]
    seen, to = (np.array([r[0] for r in rays]) - eye.centre) * 1000, np.array([r[1] for r in rays])
    # Where that line of sight meets the sculpted skin: back and forth between the two, each time to the nearest place on the other.
    sculpted = cKDTree(k.line.reshape(-1, 3))
    for _ in range(12):
        close = sculpted.query(seen, k=4)[1]
        seen = seen + to * ((sculpted.data[close].mean(1) - seen) * to).sum(1)[:, None]
    # The same place on the flat map. The landmarks lie elsewhere there, by as much as the sculpt differs from the picture.
    flat = gaussian_filter1d((k.q0[:, None] + k.share[None, :, None] * (k.q1 - k.q0)[:, None]).reshape(-1, 2)[close].mean(1), 2, axis=0, mode="nearest")
    # It overhangs the lid below it by a millimetre or two, wherever along the line of sight that is.
    own = np.linalg.norm(seen, axis=1) - eye.R
    want = np.clip(own, *(eye.soft(unit(seen)) + LID + 0.35 + k for k in HANG))
    # Past the side of the eyeball the skin leaves it and runs out over the rim of the socket, as the sculpt has it.
    want += ramp((np.degrees(np.arccos(unit(seen) @ eye.F)) - 46) / 18) * (own - want)
    slide = np.arange(-6, 6.01, 0.02)
    ways = seen[:, None] + to[:, None] * slide[None, :, None]
    seen = ways[np.arange(len(line)), np.argmin(abs(np.linalg.norm(ways, axis=2) - eye.R - want[:, None]) + 0.02 * abs(slide), axis=1)]
    hits, passed = [], np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))] / lens.per_mm
    for m, d, p in zip(flat, unit(np.gradient(flat, axis=0)), np.c_[seen, to, passed, shows]):
        w = k.q1[up] - k.q0[up]
        r = m - k.q0[up]
        a = (r * w).sum(1) / (w * w).sum(1)
        j = int(np.argmin(np.linalg.norm(r - a[:, None] * w, axis=1) + np.where(a > 0, 0, 50)))
        across = abs(d[0] * w[j, 1] - d[1] * w[j, 0]) / np.linalg.norm(w[j])  # beside the eye the crease comes to run along the columns; from there on it has no one place on each
        if a[j] < 0.8 and across > 0.4:
            hits.append((k.turn[up][j], a[j], *p))
    hits = np.array(sorted(hits))
    hits = hits[np.unique(hits[:, 0], return_index=True)[1]]
    along = lambda y: PchipInterpolator(hits[:, 0], y)(np.clip(k.turn, hits[0, 0], hits[-1, 0]))
    share_f, rim, sight = along(hits[:, 1]), *(np.stack([along(hits[:, i + j]) for i in range(3)], 1) for j in (2, 5))
    share_f, rim = (gaussian_filter1d(q, 2, axis=0, mode="wrap") for q in (share_f, rim))
    # How deep the line lies comes from the sculpt, which has bumps of its own beside the eye. From the front they do not show; from the side they would be kinks in the crease.
    out = along(hits[:, 8])
    share_f, rim = (evened(q, out, up & (k.turn >= hits[0, 0]) & (k.turn <= hits[-1, 0])) for q in (share_f, rim))
    skin_at = np.array([np.interp(share_f[j], k.share, k.far[j]) for j in range(COLUMNS)])
    ends = [(up & (k.turn < hits[0, 0]), np.flatnonzero(up & (k.turn >= hits[0, 0]))[0]), (up & (k.turn > hits[-1, 0]), np.flatnonzero(up & (k.turn <= hits[-1, 0]))[-1])]
    for past, last in ends:
        share_f[past] = np.minimum(k.share_at(np.full((COLUMNS, 1), skin_at[last]))[past, 0], 0.7)
    stands, put = np.linalg.norm(rim, axis=1) - eye.R, lambda d, z: d * (eye.R + z)[..., None]
    # Toward its own ends the fold sinks into the lid until only a line is left, and then the line fades too. Millimetres along it in the photograph.
    out_there, visible, run = along(hits[:, 8]), along(hits[:, 9]), np.r_[0, np.cumsum(np.linalg.norm(np.diff(qe[up], axis=0), axis=1))]
    past_ends = (k.turn[up] < hits[0, 0]) | (k.turn[up] > hits[-1, 0])

    def until(outer, inner, corner):
        """0 to 1 over the crease, from (mm before its end, mm that takes) at the outer and the inner end and at the inner corner of the eye."""
        q = np.min([(d - a) / b for d, (a, b) in ((out_there[0] - out_there[up], outer), (out_there[up] - out_there[COLUMNS // 2], inner), (run[-1] - run, corner))], 0)
        out = np.zeros(COLUMNS)
        out[up] = ramp(np.where(past_ends, 0, q))
        return out

    # The line alone lies on the skin as it was sculpted (f = 0): beside the eyeball a height over it says next to nothing about where the skin is.
    mark, f, deep = until((0.0, 3.2), (0, 2.6), (1.2, 2.4)), until((1.6, 4.5), (0.3, 1.4), (1.5, 1.4)), until((2.2, 5.4), (0.9, 3.0), (2.2, 3.0))
    mark = gaussian_filter1d(mark * np.clip(visible, 0, 1), 1.5, mode="wrap")
    # Where the lid faces sideways, near the outer corner, a fold that stands proud shows its flank from the front, so it lies down there.
    front_on = (0.25 + 0.75 * ramp((unit(rim) @ eye.F - 0.36) / 0.22)) * deep
    # How far the fold stands out of the eye follows from the lid below it, and that from where the fold is. So this goes round three times, and each time
    # the fold slides along the line of sight, so that it stays where the photograph has it.
    for _ in range(3):
        qf = eye.chart(unit(rim))
        for past, last in ends:
            qf[past] = qe[past] + away[past] * ((qf[last] - qe[last]) @ away[last])
        # A hooded lid's fold hangs down to the edge or past it. The lid still runs upward from its edge there, with only a little of it left to see.
        rise = np.maximum(((qf - qe) * away).sum(1), 0.6)
        lean = (qf - qe) - ((qf - qe) * away).sum(1)[:, None] * away
        lean *= np.minimum(1, 0.9 * rise / np.maximum(np.linalg.norm(lean, axis=1), 1e-6))[:, None]
        aside = ramp(f / 0.35)[:, None]  # where the fold is running out into a line, that line still lies where the photograph has it, not straight out from the edge
        way = unit(away * rise[:, None] + gaussian_filter1d(lean * aside, 2, axis=0, mode="wrap") * aside)
        wide = np.hypot(rise, np.linalg.norm(lean, axis=1))
        show = gaussian_filter1d(np.minimum(np.where(up, wide, 0.6), 10.0), 2, mode="wrap")
        say = lambda a: eye.unchart(qe[:, None] + a[..., None] * way[:, None])
        flat_lid = lambda a: eye.soft(say(a)) + width[:, None] + 0.35 * ramp(a / 5)
        over = np.maximum(stands - flat_lid(show[:, None])[:, 0] - HANG[1] * front_on, 0) * up
        over = gaussian_filter1d(over, 2, mode="wrap")
        # It rises to a crease that stands off the eyeball: gently at both ends where there is room, and evenly beside the corner, where it goes straight out.
        steep = np.clip(over / np.maximum(show, 0.3) - 0.5, 0, 1)[:, None]
        climb = lambda a, way_up: over[:, None] * (ramp(a / way_up[:, None]) * (1 - steep) + np.clip(a / way_up[:, None], 0, 1) * steep)
        lid = lambda a: flat_lid(a) + climb(a, show)
        lead = lid(show[:, None])[:, 0]
        brim = gaussian_filter1d(np.clip(stands, lead + HANG[0] * front_on, lead + HANG[1] * front_on), 3, mode="wrap")
        b = (rim * sight).sum(1)
        rim = rim + sight * (np.sqrt(np.maximum(b * b - (rim * rim).sum(1) + (eye.R + lead + (brim - lead) * deep) ** 2, 0)) * np.sign(b) - b)[:, None]
    tuck = np.clip(0.36 * T, 0.5, 4.5) * deep * ramp((deep - 0.4) / 0.4)  # a fold that is running out hides nothing: skin tucked away there would lie open as a dark wedge
    root = show + np.maximum(tuck, 0.02)

    # ---- the edge: lining, wet margin, rounded front
    shelf = gaussian_filter1d(np.where(up, -0.32, 0.0), 4, mode="wrap") * np.minimum(1, 1.4 * gap)  # below 0: the front edge hangs lower than the back one
    A, H = np.empty((COLUMNS, ROWS)), np.zeros((COLUMNS, ROWS))
    for i, (a, h) in enumerate(LINING):
        A[:, i], H[:, i] = a - shelf, h
    for i, (a, h) in enumerate(SHELF, len(LINING)):
        A[:, i], H[:, i] = -a * shelf, h
    for i, (a, h) in enumerate(ROUND, len(LINING) + len(SHELF)):
        A[:, i], H[:, i] = a, h
    H[:, len(LINING) :] *= (width / LID)[:, None]
    a0 = ROUND[-1][0]
    p0 = put(say(np.full((COLUMNS, 1), a0)), eye.soft(say(np.full((COLUMNS, 1), a0))) + width[:, None])[:, 0]

    # ---- plain skin: the lower lid and both corners
    # The photographed edge is not quite where the sculpt has it, so the skin beyond begins where the sculpt comes nearest to it. What is left of the
    # difference is mostly depth, and dies out over the next few millimetres.
    L = k.far[:, -1]
    begin = k.nearest(p0, np.zeros(COLUMNS), 0.62 * L)
    s = np.arange(1, SKIN + 1) / SKIN
    plain = a0 + (L - begin)[:, None] * (np.exp(2.3 * s) - 1) / (np.exp(2.3) - 1)
    # Beside the fold the rows are spaced as on it, and find back to their own spacing little by little around the corner. With a sudden change there,
    # the sheet that is laid over both corners further down would be drawn aside and buckle.
    n_lid, n_back, n_round = 8, 4, 3
    n_out = SKIN - n_lid - n_back - n_round
    u, v, half, j = np.arange(1, n_lid + 1) / n_lid, np.arange(1, n_out + 1) / n_out, COLUMNS // 2, np.arange(COLUMNS)
    on_lid, on_out = 0.45 * u + 0.55 * u**1.8, 0.35 * v + 0.65 * v**1.9
    crease_at = np.array([np.interp(share_f[i], k.share, k.far[i]) for i in j]) - begin + a0  # over the skin; beside the eye that is a longer way than round the ball
    high = np.clip(np.where(up, crease_at, np.where(j - half < COLUMNS - j, crease_at[half], crease_at[0])), a0 + 0.4, 0.75 * (L - begin))
    high = gaussian_filter1d(high, 2, mode="wrap")
    beside = np.where(up, 1, 1 - ramp(np.minimum(j - half, COLUMNS - j) / 16))[:, None]
    like = np.concatenate([a0 + (high - a0)[:, None] * on_lid, high[:, None] + 0.02 * np.arange(1, n_back + n_round + 1), high[:, None] + 0.14 + (L - begin + a0 - high - 0.14)[:, None] * on_out], 1)
    plain = plain * (1 - beside) + like * beside
    off0 = p0 - k.on(begin[:, None])[:, 0]
    fade = lambda a, reach: np.clip(1 - a / reach, 0, 1) ** 1.8
    p_plain = k.on(begin[:, None] + plain - a0) + off0[:, None] * fade(plain - a0, np.minimum(8.0, 0.9 * (L - begin))[:, None])[..., None]

    # ---- upper lid: what shows, what is tucked away, and the fold over it
    a_lid = a0 + (root - a0)[:, None] * on_lid
    a_back = root[:, None] + (show - root)[:, None] * np.arange(1, n_back + 1) / n_back
    D = deep[:, None]
    a_round = show[:, None] + np.array([-0.16, -0.17, 0.0]) * D
    under = 0.30 * (0.25 + 0.75 * ramp((unit(rim) @ eye.F - 0.36) / 0.22))[:, None]  # room between the lid and the underside of the fold
    z_round = lead[:, None] + (under + (brim - lead - under[:, 0])[:, None] * np.array([0.22, 0.60, 0.90])) * D
    brim = lead + (brim - lead) * deep
    start = np.stack([np.interp(share_f[j], k.share, k.far[j]) for j in range(COLUMNS)])
    top = put(say(show[:, None]), brim[:, None])[:, 0]
    start = k.nearest(top, np.maximum(start - 2.5, 0), np.minimum(start + 3.5, 0.7 * L))
    s_out = (L - start)[:, None] * on_out
    off1 = top - k.on(start[:, None])[:, 0]
    off1 = gaussian_filter1d(off1, 2, axis=0, mode="wrap")
    p_out = k.on(start[:, None] + s_out) + off1[:, None] * (1 - ramp(s_out / 6.5))[..., None]
    p_fold = np.concatenate([put(say(a_lid), lid(a_lid)), put(say(a_back), lid(a_back) + np.linspace(0.4, 1.0, n_back) * under * D), put(say(a_round), z_round), p_out], 1)
    a_fold = np.concatenate([a_lid, a_back, a_round, show[:, None] + s_out], 1)
    F = f[:, None]
    A[:, EDGE:] = plain * (1 - F) + a_fold * F
    crest = high * (1 - f) + show * f  # how far from the edge the crease is, on this scale
    p = np.empty((COLUMNS, ROWS, 3))
    p[:, EDGE:] = p_plain * (1 - F)[..., None] + p_fold * F[..., None]
    first_out = n_lid + n_back + n_round

    # ---- how the strip follows the eye beneath it
    tight, loose = np.zeros((COLUMNS, ROWS)), np.zeros((COLUMNS, ROWS))
    n_wet = len(LINING) + len(SHELF)
    tight[:, :n_wet] = 1
    for i, w in enumerate((0.5, 0.2, 0.0)):
        tight[:, n_wet + i], loose[:, n_wet + i] = w, 1 - w
    path = np.cumsum(np.abs(np.diff(np.c_[np.full(COLUMNS, a0), A[:, EDGE:]], axis=1)), 1)
    held = f * path[:, n_lid - 1] * ramp(T / 1.8)  # so much of the skin goes along with the edge as one piece; beside a corner, where the edge hardly travels, nothing does
    x = np.clip((path - held[:, None]) / (path[:, -1] - held)[:, None], 0, 1)
    loose[:, EDGE:] = 1 - ramp(x / 0.6)
    clear = np.zeros((COLUMNS, ROWS))
    clear[:, :EDGE] = [h for _, h in LINING] + [h for _, h in SHELF] + [1.12, 1.16, 1.2]
    clear[:, EDGE:] = 1.2 * loose[:, EDGE:]
    clear[:, len(LINING) :] *= (width / LID)[:, None]
    d = say(A[:, :EDGE])
    p[:, :EDGE] = put(d, np.maximum(tight[:, :EDGE] * eye.height(d) + loose[:, :EDGE] * eye.soft(d) + H[:, :EDGE], eye.height(d) + clear[:, :EDGE]))
    # The innermost row dips into the eyeball itself, also where the lid stands away from it, so that no one can look in behind the lid.
    tight[:, 0], clear[:, 0] = BARE, 0
    p[:, 0] = put(d[:, 0], eye.bare(d[:, 0]) - SUNK)
    far = p[:, EDGE:-1]  # settle small steps between neighbouring columns, but not where the strip meets the body
    far[:] = gaussian_filter1d(far, 1.5, axis=0, mode="wrap") * loose[:, EDGE:-1, None] + far * (1 - loose[:, EDGE:-1, None])
    # Around both corners lid, nose and cheek meet in a hollow, not at an edge: the skin there lies as smoothly as a sheet of its stiffness can.
    apart = np.min([np.linalg.norm(p[:, EDGE:] - q, axis=2) for q in (p[0, EDGE - 1], p[COLUMNS // 2, EDGE - 1])], 0)
    fold = D * np.exp(-(((A[:, EDGE:] - show[:, None]) / 1.6) ** 2))  # but the crease that runs down to them stays
    reach = 0.12 + CORNER * (1 - ramp((apart - 3.5) / 6)) * (1 - fold) ** 0.6
    true = np.cumsum(np.linalg.norm(np.diff(p[:, EDGE - 1 :], axis=1), axis=2), 1)
    smooth = plate(true, np.linalg.norm(np.roll(p_plain, -1, 0) - p_plain, axis=2), plain - a0, reach)
    p[:, EDGE:] = smooth(p[:, EDGE - 1 : EDGE], p[:, EDGE:])
    r = np.linalg.norm(p, axis=-1)
    d = p / r[..., None]
    z = r - eye.R
    # Skin that is tucked away stays under the fold, also where the fold comes down on it beside the outer corner.
    tucked = slice(EDGE, EDGE + n_lid + n_back)
    for j in np.flatnonzero(deep > 0.01):
        roof = np.interp(A[j, tucked], A[j, EDGE + first_out - 1 :], z[j, EDGE + first_out - 1 :]) - 0.15
        z[j, tucked] = np.where(A[j, tucked] > show[j] + 0.1, np.minimum(z[j, tucked], roof), z[j, tucked])
    z = np.maximum(z, np.where(clear > 0, eye.height(d) + clear, -np.inf))

    # ---- shut: the tucked skin unrolls, and what is left of the way is stretch
    end = A[:, -1]
    from_ = a0 + held - T
    span = path[:, -1] - held
    m0 = np.clip(2 * (end - from_) / span - 1, 0.5, 2.5) * span
    y = x
    shut_a = (2 * y**3 - 3 * y**2 + 1) * from_[:, None] + (y**3 - 2 * y**2 + y) * m0[:, None] + (3 * y**2 - 2 * y**3) * end[:, None] + (y**3 - y**2) * span[:, None]
    shut_a = np.where(path <= held[:, None] + 1e-9, A[:, EDGE:] - T[:, None], shut_a)
    follow = np.ones((COLUMNS, ROWS))
    follow[:, EDGE:] = np.where(T[:, None] > 0.25, (A[:, EDGE:] - shut_a) / np.maximum(T, 0.25)[:, None], 1 - ramp(y))
    follow[:, EDGE:] = gaussian_filter1d(np.clip(follow[:, EDGE:], -0.3, 1.0), 1.5, axis=0, mode="wrap")
    follow[:, -1] = 0
    turns = turn[:, None] * follow
    d1 = eye.swing(d, turns)
    a1 = A[:, EDGE:] - T[:, None] * follow[:, EDGE:]
    z1 = z - eye.wet(d, tight) - loose * eye.soft(d) + eye.wet(d1, tight) + loose * eye.soft(d1)
    z1[:, EDGE:] += F * (climb(A[:, EDGE:], show + T) - climb(A[:, EDGE:], show))  # its edge is further from the crease then, so it climbs there more gently
    rows, risen = np.arange(SKIN), F * climb(a1 + T[:, None], show + T)
    for j in np.flatnonzero(up):  # over the eyeball the skin lies flat on it; further up it slides along its own shape
        o = rows >= first_out if f[j] * tuck[j] > 0.02 else rows >= 0
        slid = np.interp(a1[j], A[j, EDGE:][o], z[j, EDGE:][o])
        w = ramp((x[j] - 0.04) / 0.62)
        flat = eye.soft(d1[j, EDGE:]) + width[j] + 0.35 + 1.3 * x[j] + risen[j]
        z1[j, EDGE:] = np.where(path[j] <= held[j] + 1e-9, z1[j, EDGE:], np.minimum(flat, np.maximum(slid, flat - 1.5)) * (1 - w) + slid * w)
    z1[:, EDGE:-1] = gaussian_filter1d(z1[:, EDGE:-1], 1.5, axis=0, mode="wrap") * loose[:, EDGE:-1] + z1[:, EDGE:-1] * (1 - loose[:, EDGE:-1])
    z1[:, EDGE:] += FILL * hollow(d1[:, EDGE:] * (eye.R + z1[:, EDGE:])[..., None] @ eye.F, path) * (up * ramp(np.sin(k.turn) / 0.7))[:, None]
    z1[:, EDGE:] = smooth(z1[:, EDGE - 1 : EDGE, None], z1[:, EDGE:, None])[..., 0]
    # Skin that has folded in one place all day keeps a faint line there.
    z1[:, EDGE:] -= 0.07 * D * np.exp(-(((path - path[:, first_out - 1 : first_out]) / 0.55) ** 2))
    z1 = np.maximum(z1, np.where(clear > 0, eye.height(d1) + clear, -np.inf))
    lift = (z1 - eye.wet(d1, tight) - loose * eye.soft(d1)) - (z - eye.wet(d, tight) - loose * eye.soft(d))
    # Close to the corners there is no way to travel, and a face that moves the lids there asks for many times that little. So nothing may change with it.
    lift *= ramp((T - 0.15) / 1.6)[:, None]
    lift[:, :EDGE], lift[:, -1] = 0, 0
    z1 = lift + z - eye.wet(d, tight) - loose * eye.soft(d) + eye.wet(d1, tight) + loose * eye.soft(d1)  # the shut lid as the viewer has it

    # ---- which bit of the old skin each point is, for its texture and for expressions
    share = np.zeros((COLUMNS, ROWS))
    s_fold = np.concatenate([a_lid / root[:, None] * 0.9 * share_f[:, None], np.repeat(share_f[:, None], n_back + n_round, 1), k.share_at(start[:, None] + s_out)], 1)
    share[:, EDGE:] = k.share_at(begin[:, None] + plain - a0) * (1 - F) + s_fold * F
    drop, front = np.full((COLUMNS, ROWS, 2), 40.0), np.ones((COLUMNS, ROWS))
    under = np.where(up[:, None] & (rows[None] < n_lid + n_back), crest[:, None] - A[:, EDGE:], 40.0)
    # A fold half as deep throws a shadow half as long, as if one stood twice as far below it.
    drop[:, EDGE:, 0], drop[:, :EDGE, 0] = under, crest[:, None] - A[:, :EDGE]
    drop[..., 0] = np.where(mark[:, None] > 0, np.clip(drop[..., 0] / np.maximum(D, 0.35), -5, 40), 40)
    beyond = np.where(up[:, None] & (rows[None] >= n_lid + n_back), np.clip(A[:, EDGE:] - (f * crest)[:, None], 0, 20), 0)
    drop[:, EDGE:] += beyond[..., None]  # and on the skin over the fold: 40 and how far it is up from the rim
    front[:, EDGE + n_lid + 1 : EDGE + first_out + 4] = 1 - (mark[:, None] * (0.5 + 0.5 * D)) * (1 - np.array([0.8, 0.5, 0.3, 0.32, 0.56, 0.74, 0.85, 0.92, 0.97, 1.0]))  # the front of the fold turns away from the light the nearer it comes to the lid
    outer = np.zeros((COLUMNS, ROWS))
    outer[:, EDGE:] = np.maximum(ramp((A[:, EDGE:] - (f * crest)[:, None] - 2.5) / 5.0), ramp((x - 0.45) / 0.5)) * np.where((D > 0.3) & (rows[None] < first_out), 0, 1)
    over = np.zeros((COLUMNS, ROWS))
    over[:, EDGE + n_lid :] = np.r_[np.arange(1, n_back + 1) / n_back, np.ones(n_round + n_out)] * D
    by = lambda a: np.interp(table, k.t[up], a[up])
    brow = {"ids": [int(first[i]) for i in ids], "show": by(f * show), "tuck": by(tuck)}
    log(f"[eyelids] {c.side}: visible lid {np.round(show[up][10:-10:18], 1).tolist()} mm from outer to inner corner, edge travels {T[up].max():.1f} mm above and {T[~up].max():.1f} mm below, "
        f"tucked skin {tuck.max():.1f} mm")
    # A fold is round, and its edge lies lower in the picture than the line it was built along. How much lower, for the next time round.
    j = np.flatnonzero(up & (f > 0.5))
    stands_ = put(d, z)
    uv = lens(stands_[j, EDGE + n_lid + n_back : EDGE + first_out + 2].reshape(-1, 3) / 1000 + eye.centre).reshape(len(j), -1, 2)
    edge_ = uv[np.arange(len(j)), uv[..., 1].argmax(1)]
    edge_ = edge_[np.argsort(edge_[:, 0])]
    below = (np.interp(wanted[:, 0], edge_[:, 0], edge_[:, 1]) - wanted[:, 1]) * -normal[:, 1] / lens.per_mm
    inside_ = (wanted[:, 0] > edge_[0, 0]) & (wanted[:, 0] < edge_[-1, 0])
    hang = gaussian_filter1d(np.where(inside_, np.clip(below, -0.5, 1.0), 0.0) + (0 if hung is None else hung), 3, mode="nearest")
    strip = Strip(eye, k, stands_, turns, follow, lift, tight, loose, clear, A, drop, front, share, np.maximum(f, mark) * crest, deep, mark, put(d1, z1), outer, over, brow, hang)
    strip.tail = tail(eye, lens, strip)
    eye.blush = blush(eye, lens)
    return strip


def faces(first: int, loop: np.ndarray, edge: np.ndarray, start: int, step: int = 1, rows=range(ROWS)) -> np.ndarray:
    """Triangles of one strip, and the band that ties its last row to the body's own vertices without a crack."""
    rows, edge, n = np.asarray(rows), edge[::step], COLUMNS // step
    j, i = np.meshgrid(np.arange(n), np.arange(len(rows) - 1), indexing="ij")
    at = lambda j, i: first + (j % n) * step * ROWS + rows[i]
    a, b, c, d = at(j, i), at(j + 1, i), at(j + 1, i + 1), at(j, i + 1)
    tri = np.concatenate([np.stack([a, d, c], -1).reshape(-1, 3), np.stack([a, c, b], -1).reshape(-1, 3)])
    # Walk both rings together, always taking the shorter diagonal.
    m = len(loop)
    k0 = int(np.argmin(np.linalg.norm(loop - edge[0], axis=1)))
    j, k, band = 0, 0, []
    while j < n or k < m:
        J, Kk = edge[j % n], loop[(k0 + k) % m]
        J2, K2 = edge[(j + 1) % n], loop[(k0 + k + 1) % m]
        if k >= m or (j < n and np.linalg.norm(J2 - Kk) <= np.linalg.norm(K2 - J)):
            band.append((at(j, -1), start + (k0 + k) % m, at(j + 1, -1)))
            j += 1
        else:
            band.append((at(j, -1), start + (k0 + k) % m, start + (k0 + k + 1) % m))
            k += 1
    return np.concatenate([tri, np.array(band)])


def normals(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    q = p[tri]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    out = np.zeros_like(p)
    for k in range(3):
        np.add.at(out, tri[:, k], n)
    # In the corners of an eye many points lie in one place, and those with nothing but empty triangles around them face nowhere. A viewer that
    # normalises that gets no number, and loses the point. They share what the others in their place have.
    dead = np.linalg.norm(out, axis=1) < 1e-4
    if dead.any():
        _, place = np.unique(np.round(p, 3), axis=0, return_inverse=True)
        place, both = place.ravel(), np.zeros((len(p), 3))
        np.add.at(both, place, np.where(dead[:, None], 0, out))
        out[dead] = both[place[dead]]
        lost = np.linalg.norm(out, axis=1) < 1e-4
        if lost.any():
            out[lost] = out[~lost][cKDTree(p[~lost]).query(p[lost])[1]]
    return unit(out)


def tissue(eye: Socket) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """The pink floor of both corners: position, normal, (mm from the tip toward the eyeball, mm across), triangles for near and for far.

    The lids bridge the hollow between the eyeball and their corner; this lies at the bottom of it, always under the surface the lids ride on.
    """
    out = []
    for k, (x0, y0, wx, wy, h) in enumerate(eye.nook):
        inner = k == 0
        reach = 0.9 + 0.1 * h
        u, v = np.linspace(-1.5, 9.0 if inner else 5.0, 41 if inner else 25), np.linspace(-5.5, 5.5, 29)
        on = lambda a, b, r: eye.unchart(np.stack([x0 + a * wx - b * wy, y0 + a * wy + b * wx], -1)) * np.asarray(r)[..., None]
        fall = 1 - ramp((np.abs(v) - 2.6) / 2.4)  # it fills the hollow up to the lids, or one looks over its edge from the side and sees them from inside
        start = on(0 * v, v, eye.R + h * fall - 0.1)  # beside the tip, sinking behind the lids
        meet, up = on(reach + 0 * v, v, eye.R + 0 * v), on(reach + 0.9 + 0 * v, v, eye.R + 0 * v)
        floor = np.linalg.norm(meet - start, axis=1, keepdims=True)
        turn = start + (meet - start) * 0.72
        bend = np.linalg.norm(meet - turn, axis=1, keepdims=True) + np.linalg.norm(up - meet, axis=1, keepdims=True)
        p = np.empty((len(u), len(v), 3))
        for i, a in enumerate(u):
            flat = start + (meet - start) / floor * a
            t = np.clip((a - 0.72 * floor) / bend, 0, 1)
            curve = (1 - t) ** 2 * turn + 2 * t * (1 - t) * meet + t**2 * up
            past = np.maximum(a - 0.72 * floor - bend, 0)[:, 0]
            beyond = on(reach + 0.9 + past, v, eye.R - 0.3 * ramp(past / 1.2))
            p[i] = np.where(a < 0.72 * floor, flat, np.where(past[:, None] > 0, beyond, curve))
        out_ = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
        out_ = unit(out_ * np.sign((out_ @ eye.F).sum()))
        uu, vv = np.meshgrid(u, v, indexing="ij")
        sag = -0.25 * np.sin(np.pi * np.clip(uu / floor[None, :, 0], 0, 1))
        if inner:
            sag = sag + 1.15 * np.exp(-(np.abs((uu - 1.2) / 1.45) ** 2.6 + np.abs(vv / 1.35) ** 2.4)) + 0.34 * np.exp(-(((uu - 3.2 - 0.13 * vv * vv) / 0.5) ** 2)) * np.exp(-((vv / 1.9) ** 2))
        p = p + out_ * sag[..., None]
        d, proud = unit(p), p.reshape(-1, 3)
        p = d * np.minimum(np.linalg.norm(p, axis=-1), eye.R + eye.corner(d) - 0.05)[..., None]
        i, j = np.meshgrid(np.arange(len(u) - 1), np.arange(len(v) - 1), indexing="ij")
        at = lambda i, j: (i * len(v) + j).ravel()
        grid = lambda i, j, s: np.concatenate([np.stack([at(i, j), at(i + s, j), at(i + s, j + s)], 1), np.stack([at(i, j), at(i + s, j + s), at(i, j + s)], 1)])
        tri, few = grid(i, j, 1), grid(i[::4, ::4], j[::4, ::4], 4)
        p = p.reshape(-1, 3)
        n = normals(proud, tri)  # lids press the little mound flat, yet it catches the light like the round thing it is
        if (n @ eye.F).sum() < 0:
            tri, few, n = tri[:, ::-1], few[:, ::-1], -n
        out.append((p, n, np.stack([uu + (0 if inner else 50), vv], -1).reshape(-1, 2), (tri, few)))
    return out


# ---------------------------------------------------------------- moving it, the way the viewer does


def pose(strip: Strip, shut: float, gaze: np.ndarray, high=None, low=None) -> np.ndarray:
    """The strip closed by `shut`, 0 to 1, looking along `gaze`, with the edges turned by `high` and `low` (radians at each TABLE place) by a face."""
    e, table = strip.eye, np.linspace(0, 1, TABLE)
    high, low = (np.zeros(TABLE) if a is None else a for a in (high, low))
    over = np.minimum(e.upper + high - e.lower - low, 0)  # a lower lid that is pushed up past the upper one takes it along
    high, low = high - over * (1 - MEET), low + over * MEET
    meet = low + MEET * (high - low)
    own, way = (np.where(strip.cols.up, np.interp(strip.cols.t, table, a), np.interp(strip.cols.t, table, b))[:, None] for a, b in (
        (high * (1 - shut) + meet * shut, low * (1 - shut) + meet * shut), (np.minimum(e.meet - e.upper, -WAY), np.maximum(e.meet - e.lower, WAY))))
    k = np.clip(shut + own / way, -0.6, 1.2)
    r = np.linalg.norm(strip.open, axis=-1)
    d0 = strip.open / r[..., None]
    h = r - e.R - e.wet(d0, strip.tight) - strip.loose * e.soft(d0)
    d = e.swing(d0, strip.turn * shut + strip.follow * own)
    mid = TABLE // 2
    d = e.sunk(d, ramp(1 - np.maximum(strip.arc, 0) / SINKS), shut + (high * (1 - shut) + meet * shut)[mid] / min((e.meet - e.upper)[mid], -WAY))
    z = h + strip.lift * k + e.wet(d, strip.tight, gaze) + strip.loose * e.soft(d, gaze)
    return d * (e.R + np.maximum(z, np.where(strip.clear > 0, e.height(d, gaze) + strip.clear, -np.inf)))[..., None]


def look_along(eye: Socket, yaw: float, pitch: float) -> np.ndarray:
    """The eye's axis after turning away from the photograph's by these angles; yaw is toward the outer corner."""
    g = eye.gaze
    x = unit(np.cross([0, 1, 0], g)) * (1 if eye.side == "left" else -1)
    y = np.cross(g, x) * (1 if eye.side == "left" else -1)
    return unit(g * np.cos(yaw) * np.cos(pitch) + x * np.sin(yaw) * np.cos(pitch) + y * np.sin(pitch))


def check(strip: Strip) -> dict:
    """Sweep the lids over the eye at every point of a blink while it looks around; report the worst of everything that must hold."""
    e, table = strip.eye, np.linspace(0, 1, TABLE)
    front = len(LINING) + len(SHELF) - 1
    worst = {"nearest_mm": 9.0, "gap_when_shut_mm": 0.0, "folded_open_mm2": 0.0, "folded_shut_mm2": 0.0, "turned_mm2": 0.0, "kink_mm": 0.0}
    for yaw in (-32, 0, 32):
        for pitch in (-28, 0, 24):
            g = look_along(e, np.radians(yaw), np.radians(pitch))
            for c in np.linspace(0, 1, 9):
                p = pose(strip, c, g)
                d = unit(p)
                near = np.linalg.norm(p, axis=-1) - e.R - np.where(strip.tight > 1, e.bare(d, g), e.height(d, g))
                worst["nearest_mm"] = min(worst["nearest_mm"], float(near[:, 1:][(strip.loose + strip.tight)[:, 1:] > 0.3].min()))
                if c == 1:
                    lam, phi = e.polar(d[:, front])
                    u, w = strip.cols.up, ~strip.cols.up
                    a = np.interp(table, e.place(lam[u]), phi[u])
                    b = np.interp(table, np.sort(e.place(lam[w])), phi[w][np.argsort(e.place(lam[w]))])
                    worst["gap_when_shut_mm"] = max(worst["gap_when_shut_mm"], float(((a - b) * e.R * np.sin(e.lam(table)))[3:-3].max()))
    # Skin that lies over itself: a patch that faces away from what its neighbourhood faces. The fold over the lid is meant to, so its rows do not count.
    for name, p in (("open", strip.open), ("shut", e.sunk(unit(strip.shut), ramp(1 - np.maximum(strip.arc, 0) / SINKS), 1.0) * np.linalg.norm(strip.shut, axis=-1, keepdims=True))):
        across = np.roll(p, -1, 0)
        n = 0.5 * np.cross(across[:, :-1] - p[:, :-1], p[:, 1:] - p[:, :-1]) + 0.5 * np.cross(p[:, 1:] - across[:, 1:], across[:, :-1] - across[:, 1:])
        wide = gaussian_filter1d(gaussian_filter1d(n, 4, axis=0, mode="wrap"), 1.0, axis=1, mode="nearest")
        rows = np.arange(ROWS - 1)
        plain = np.where(strip.cols.up[:, None] & (strip.show[:, None] > 0.3), (rows >= EDGE + 15), rows >= EDGE)
        worst[f"folded_{name}_mm2"] = float((np.linalg.norm(n, axis=-1) * ((n * wide).sum(-1) < 0) * plain).sum())
        # The lid itself, from its front edge up to where it tucks in, must turn its outer side away from the eye it lies on. Skin in the corners faces
        # sideways, and where the fold runs on past the outer one, beside the eye, it faces forward.
        from_ = unit(p[:, :-1] + p[:, 1:])[:, EDGE : EDGE + 7]
        out = (unit(n)[:, EDGE : EDGE + 7] * from_).sum(-1) * (strip.eye.side == "left" or -1)
        out *= np.sign(out.sum()) * np.where(strip.cols.up, strip.deep > 0, np.sin(strip.cols.turn) < -0.35)[:, None] * (from_ @ e.F > 0.3)
        worst["turned_mm2"] = max(worst["turned_mm2"], float((np.linalg.norm(n, axis=-1)[:, EDGE : EDGE + 7] * (out < -0.2)).sum()))
        line = p[:, EDGE - 1]
        bend = np.linalg.norm(line - 0.5 * (np.roll(line, 1, 0) + np.roll(line, -1, 0)), axis=1)
        bend[(strip.cols.t < 0.04) | (strip.cols.t > 0.95)] = 0  # at the corners the line turns back
        worst["kink_mm"] = max(worst["kink_mm"], float(bend.max()))
    return {k: round(v, 3) for k, v in worst.items()}


# What a strip has to meet: at least, or at most. Of two people's four eyes one comes close: at the very tip of Ciara's right inner corner 0.7 square
# millimetres of skin turn back over it, because her corner lies further down in the photograph than in the sculpt.
LIMITS = {"nearest_mm": (0.004, 9), "gap_when_shut_mm": (0, 0.05), "folded_open_mm2": (0, 0.8), "folded_shut_mm2": (0, 0.8), "turned_mm2": (0, 0.35), "kink_mm": (0, 0.15)}


def faults(report: dict) -> list[str]:
    return [f"{k} is {v}, allowed {LIMITS[k][0]} to {LIMITS[k][1]}" for k, v in report.items() if not LIMITS[k][0] <= v <= LIMITS[k][1]]


# ---------------------------------------------------------------- everything the viewer needs


def clean(k: Columns, chart: Chart, body: dict) -> np.ndarray:
    """For each column a place in the skin texture nearby that shows plain lid: no lashes, no crease, no shadow that the photograph painted there."""
    a = np.linspace(0.9, 6.3, 37)
    tri, bary = chart.at(k.flat(k.share_at(np.tile(a, (COLUMNS, 1)))))
    uv = (body["uv"][tri] * bary[..., None]).sum(-2)
    h, w = body["skin"].shape[:2]
    at = lambda m: cv2.remap(m, (uv[..., 0] * w - 0.5).astype(np.float32), (uv[..., 1] * h - 0.5).astype(np.float32), cv2.INTER_LINEAR)
    grey = cv2.GaussianBlur(body["skin"].astype(np.float32).mean(2), (0, 0), 3)
    g = gaussian_filter1d(gaussian_filter1d(at(grey), 2, axis=1), 4, axis=0, mode="wrap")
    want = gaussian_filter1d(np.percentile(g, 48, axis=1), 12, mode="wrap")[:, None]
    cost = np.abs(g - want) + 0.6 * np.abs(np.gradient(g, a, axis=1))
    jump = 60.0 * (a[:, None] - a[None]) ** 2
    twice = np.concatenate([cost, cost])  # around twice, so that the path closes
    sofar, back = np.zeros_like(twice), np.zeros(twice.shape, np.int64)
    sofar[0] = twice[0]
    for i in range(1, len(twice)):
        total = sofar[i - 1][None] + jump
        back[i], sofar[i] = total.argmin(1), total.min(1) + twice[i]
    j = [int(sofar[-1].argmin())]
    for i in range(len(twice) - 1, 0, -1):
        j.append(int(back[i, j[-1]]))
    j = np.array(j[::-1])
    j = np.r_[j[COLUMNS : COLUMNS + COLUMNS // 2], j[COLUMNS // 2 : COLUMNS]]
    return gaussian_filter1d(uv[np.arange(COLUMNS), j], 3, axis=0, mode="wrap")


# How finely the numbers of each lid vertex are kept, texel by texel: millimetres to half a thousandth, angles to a 200th of that at the eyeball.
KEEP = [5e-4] * 3 + [1e-5] + [1 / 8192] * 3 + [5e-4] + [1 / 4096] * 2 + [5e-4, 1 / 65536] + [1e-6] * 2 + [1 / 1024] * 2 + [1e-3, 2e-3, 2e-3, 1 / 1024] + [1] * 4 + [1 / 4096] * 4 + [1, 1 / 1024, 1 / 1024, 5e-4]


def pack(arrays: dict[str, tuple[np.ndarray, float | list[float], int]]) -> tuple[bytes, dict]:
    """Tables of numbers in a small file. Each comes with its step and with how many rows further up its neighbour in the other direction lies.

    What is kept is how far a number misses the guess from its three neighbours, one byte plane after another, and all of it zipped.
    web/lab/eyes/pack.js reads it.
    """
    out, where = bytearray(), {}
    for name, (a, step, back) in arrays.items():
        wide = int(np.prod(a.shape[1:]))
        steps = np.broadcast_to(np.asarray(step, np.float64), wide)
        q = np.round(a.reshape(-1, wide).astype(np.float64) / steps).astype(np.int64)
        r = q.copy()
        r[1:] -= q[:-1]
        if back:
            r[back:] -= q[:-back]
            r[back + 1 :] += q[: -back - 1]
        z = np.where(r < 0, -2 * r - 1, 2 * r).T
        planes = max(1, (int(z.max()).bit_length() + 7) // 8)
        assert planes <= 4
        where[name] = {"type": a.dtype.name, "at": len(out), "count": len(q), "wide": wide, "planes": planes, "step": steps.tolist() if np.ndim(step) else float(step), "back": back}
        for k in range(planes):
            out += ((z >> (8 * k)) & 255).astype(np.uint8).tobytes()
    return gzip.compress(bytes(out), 9, mtime=0), where


def pile(sheets) -> tuple[np.ndarray, list[list[int]]]:
    """Several sets of triangle lists as one list of indices, and where in it each set starts and how long it is."""
    flat = [np.concatenate(s).astype(np.uint32).ravel() for s in sheets]
    ends = np.cumsum([0] + [len(a) for a in flat])
    return np.concatenate(flat), [[int(a), int(b - a)] for a, b in zip(ends, ends[1:])]


def sinking(eyes: list[Socket], cuts: list[Cut], rest: np.ndarray, open_: Portrait, shut: Portrait, log=print) -> None:
    """Read how far the outer corners go down when the eyes shut, and the lids beside them toward the nose, in a picture of the same face with its eyes shut."""
    got = []
    for eye, c in zip(eyes, cuts):
        out, line = 1 if c.side == "left" else -1, []
        for ring, col in ((3, 16), (3, 18), (3, 20), (3, 22), (3, 24)):
            try:
                i, j = (c.find(l.marks, ring, [col])[0] for l in (open_, shut))
            except IndexError:  # one of the two pictures does not show it well enough
                continue
            v = open_.marks[i]
            way = (shut.found[j] - shut(rest[v])) / shut.per_mm - (open_.found[i] - open_(rest[v])) / open_.per_mm
            t = (eye.polar(unit(rest[v] - eye.centre))[0] - eye.ends[0]) / (eye.ends[1] - eye.ends[0])
            line.append((col, *eye.sinks(t), way[1], -way[0] * out))
        a = np.array(line).reshape(-1, 5)
        tip = a[a[:, 0] == 20]
        if len(tip):
            got.append((tip[0, 3] / tip[0, 1], (a[:, 2] * a[:, 4]).sum() / (a[:, 2] ** 2).sum()))
    if got:  # the two sides of a face steady each other
        down, in_ = np.mean(got, 0)
        for eye in eyes:
            eye.sink = float(np.clip(down, 0, 4.5)), float(np.clip(in_, 0, 2.0))
        log(f"[eyelids] shut, the outer corners lie {[round(float(g[0]), 1) for g in got]} mm lower and the lids {[round(float(g[1]), 1) for g in got]} mm nearer the nose")


def build(ws: Path, tag: str, name: str, portrait: Path, log=print, shut: Path | None = None, cast: Portrait | None = None, camera: dict | None = None) -> tuple[Portrait, list[tuple[Socket, Strip]]]:
    """Writes the lids for the page, and returns what lashes and brows are measured with: the portrait with its camera, and each eye with its lids. `cast`: the picture that says how far
    her eyes are open, where that is another one. `camera`: of the portrait, where the head was laid onto it; then corners, lids and folds are all where that picture has them."""
    skin = Skin()
    fine = Fine(skin)
    n0 = len(skin.index)
    rest = np.load(shown(ws / tag)).astype(np.float64)
    op, quads1 = catmull_clark_operator(n0, skin.quads)
    n1 = op.shape[0]
    even, _ = catmull_clark_operator(n0, skin.quads, smooth=False)
    from .actor import split_corners

    src, _, corners = split_corners(quads1, fine_uv(skin, fine, 1))
    body = read_body(ROOT / f"web/public/actors/{name}/character.glb")
    assert len(src) == len(body["p"]), "the published body was built from another version of the model"
    # The portrait is posed. Check the published geometry against the
    # very same inverse bind as the export, including the four weights
    # per point and any measured changes to the skeleton.
    meta = ROOT / f"web/public/actors/{name}/actor.json"
    active = json.loads(meta.read_text()) if meta.is_file() else {}
    if active.get("rig", {}).get("thrumJointFit"):
        from .actor import bind
        from .fit import State

        if active.get("sha256") != body["sha256"]:
            raise ValueError(f"{name}: the published rig changed after export")
        base = ws / tag
        state = State.load(base / "surface.npz")
        dtype = np.load(base / "detail_rest.npy", mmap_mode="r").dtype
        rest = bind(skin, fine, state, rest.astype(dtype), base / "nails.npz", n1, fit_rig=True)[-1]
    away = np.linalg.norm(body["p"] - rest[:n1][src], axis=1)
    assert np.median(away) < 1e-5, f"the published body does not belong to {ws / tag}"

    x1 = op @ skin.v0.numpy().astype(np.float64)
    cuts = [cut(skin, quads1, x1, side) for side in ("left", "right")]
    lens = Portrait(skin, portrait, rest[:n0], log, camera)
    eyes = look(lens, cuts, rest[:n0], log)
    if cast or camera:
        short = ws / tag / "lids_short.json"
        opened(eyes, look(cast, cuts, rest[:n0], lambda *_: None) if cast else eyes, log, json.loads(short.read_text()) if short.exists() else None)
    if shut and shut.is_file():
        sinking(eyes, cuts, rest[:n0], lens, Portrait(skin, shut, rest[:n0], log), log)
    first = np.full(n1, -1)
    first[src[::-1]] = np.arange(len(src))[::-1]

    parts, hide, inner, strips, base = [], [], [], [], 0
    for c, eye in zip(cuts, eyes):
        gone, deep = trim(c, corners, src, body["tri"], rest[:n1])
        hide.append(gone)
        inner.append(deep)
        chart = Chart(eye, c, lens, body, first)
        loop_ids = first[c.loop if c.side == "left" else c.loop[::-1]]
        loop = (body["p"][loop_ids].astype(np.float64) - eye.centre) * 1000
        s = grow(eye, c, lens, rest[:n0], chart, loop_ids, first, log)
        for _ in range(2):
            s = grow(eye, c, lens, rest[:n0], chart, loop_ids, first, lambda *_: None, s.hang)
        strips.append(s)
        s.under = under(eye, lens, s, log)
        report = check(s)
        log(f"[eyelids] {c.side}: {report}")
        eye.report, eye.front = report, chart.front
        spot = clean(s.cols, chart, body)
        h, w = body["skin"].shape[:2]
        eye.skin = np.median(((body["skin"][(spot[:, 1] * h).astype(int), (spot[:, 0] * w).astype(int)] / 255 + 0.055) / 1.055) ** 2.4, 0)
        from .skin import GLOSS, HOME as BAKED, shown as finished_skin

        if (BAKED / name / "skin.json").is_file():  # the finished skin is nearer to the person than the views the body was painted from, which have the light of their pictures in them
            eye.skin = np.maximum(np.median(finished_skin(name, np.c_[spot[:, 0], 1 - spot[:, 1]]), 0) - GLOSS, 0.01)

        g = COLUMNS * ROWS
        levels = [faces(0, loop, s.open[:, -1], g, step, rows)[:, :: 1 if c.side == "left" else -1] for step, rows, _ in LEVELS]
        tri = levels[0]
        flat = lambda a: a.reshape(g, *a.shape[2:])
        own, bary = (flat(a) for a in chart.at(s.cols.flat(s.share)))
        mix = lambda k: (body[k][own].astype(np.float64) * bary[..., None]).sum(1)
        keep = flat(s.outer)[:, None]
        no, nc = (normals(np.vstack([flat(p), loop]), tri)[:g] for p in (s.open, s.shut))
        for q in (no, nc):  # where the rim meets the eyeball it goes on as it is and does not turn in with the lining, or one sees a black line there
            q = q.reshape(COLUMNS, ROWS, 3)
            q[:, : len(LINING) + 1] = q[:, len(LINING) + 1 : len(LINING) + 2]
        # The rim of the lower lid goes over into the skin below without a groove. With the shading of its rounded front it would look like a ring laid round the eye.
        q, a_ = no.reshape(COLUMNS, ROWS, 3), s.arc
        near = np.exp(-(((a_[:, :, None] - a_[:, None]) / 1.1) ** 2)) * np.gradient(a_, axis=1)[:, None]
        calm = unit(np.einsum("cij,cjk->cik", np.maximum(near, 0) * (np.arange(ROWS) >= EDGE - 1), q))
        q += (calm - q) * (0.9 * ~s.cols.up[:, None] * ramp((a_ + 0.1) / 0.5) * (1 - ramp((a_ - 2.6) / 1.6)) * (np.arange(ROWS) >= EDGE - 1))[..., None]
        no = unit(no)
        # Shut, a lid is drawn smooth over the eye. What is left there of fold and crease would show as outlines round it, so the shading knows little of them.
        q, w = nc.reshape(COLUMNS, ROWS, 3), ramp((ROWS - 1 - np.arange(ROWS)) / 5.0) * (np.arange(ROWS) >= EDGE)
        calm = gaussian_filter1d(gaussian_filter1d(q, 5.0, axis=0, mode="wrap"), 2.0, axis=1, mode="nearest")
        q += (unit(calm) - q) * (0.85 * w)[:, None]
        nc = eye.swing(unit(nc), -flat(s.turn))
        skin_n = unit(mix("n"))
        no, nc = unit(no * (1 - keep) + skin_n * keep), unit(nc * (1 - keep) + skin_n * keep)
        tan = mix("t")
        tan[:, :3] = unit(tan[:, :3] - no * (tan[:, :3] * no).sum(1, keepdims=True))
        tan[:, 3] = np.sign(tan[:, 3])

        links = sparse.csr_matrix((bary.ravel(), (np.arange(g).repeat(3), src[own].ravel())), (g, n1)) @ even
        links.eliminate_zeros()
        who, share = np.zeros((g, 4)), np.zeros((g, 4))
        for i in range(g):
            a, b = links.indptr[i], links.indptr[i + 1]
            top = np.sort(np.argsort(-links.data[a:b])[:4])  # in the body's own order, so that neighbours look alike
            who[i] = first[links.indices[a:b][top[-1]]]
            who[i, : len(top)], share[i, : len(top)] = first[links.indices[a:b][top]], links.data[a:b][top]
        share /= share.sum(1, keepdims=True)
        m = len(loop)
        up = s.cols.up
        r0 = np.linalg.norm(s.open, axis=-1)
        d0 = s.open / r0[..., None]
        rest_h = r0 - eye.R - eye.wet(d0, s.tight) - s.loose * eye.soft(d0)  # its own height over the wet surface
        # What the page is told of the edge: millimetres from its front over the skin, and below 0 back across the rim to the eyeball and on under the lid.
        arc, top = s.arc.copy(), ROUND[0][1]
        arc[:, : len(LINING) + len(SHELF)] = [-(top + a) for a, _ in LINING] + [-(top - h) - 0.02 for _, h in SHELF]
        soak = np.where(up[:, None], 1 - ramp((s.arc - s.show[:, None] - 1.6) / (3.0 + 0.5 * s.show[:, None])), 1 - ramp((s.arc - 0.4) / 2.4))
        long = s.arc[:, -1:] - s.arc
        soak *= ramp(long / np.clip(0.6 * s.arc[:, -1:], 0.8, 4.0))
        lid = np.where(up, 0, 1) + (0 if c.side == "left" else 2)
        spread = lambda a: np.repeat(a, ROWS).astype(np.float64)
        texels = np.stack([
            np.c_[flat(s.open), flat(s.turn)],
            np.c_[nc, flat(s.lift)],
            np.c_[flat(s.tight), flat(s.loose), flat(s.clear), spread(s.cols.t)],
            np.c_[np.repeat(spot, ROWS, 0), flat(s.front), flat(soak)],
            np.c_[flat(arc), flat(s.drop), spread(lid) + 0.45 * flat(s.over)],
            who, share,
            np.c_[own[np.arange(g), bary.argmax(1)], flat(s.follow), spread(np.round(20 * s.mark) + 0.9 * s.deep), flat(rest_h)],
        ], 1)
        rim = np.zeros((m, 8, 4))
        rim[:, 0, :3] = loop
        rim[:, 1, :3] = body["n"][loop_ids]
        rim[:, 2, 2] = -99
        rim[:, 3, 2] = 1
        rim[:, 4] = [20, 40, 40, 0 if c.side == "left" else 2]
        rim[:, 5, 0], rim[:, 6, 0], rim[:, 7, 0] = loop_ids, 1, loop_ids
        place = lambda a, k: np.vstack([a, body[k][loop_ids]])
        parts.append({"p": place(flat(s.open) / 1000 + eye.centre, "p"), "n": place(no, "n"), "t": place(tan, "t"), "uv": place(mix("uv"), "uv"), "lid": np.concatenate([texels, rim]), "tri": [t + base for t in levels]})
        base += g + m

    pink, sheets, many = [], [], 0
    for e in eyes:
        two = tissue(e)
        near, far = zip(*[[t + many + k * len(two[0][0]) for t in q[3]] for k, q in enumerate(two)])
        pink += [(p / 1000 + e.centre, n, q) for p, n, q, _ in two]
        sheets += [near, far]
        many += sum(len(q[0]) for q in two)
    pink_index, spans = pile(sheets)  # for each eye near and far
    # The lamp of a portrait stands to one side, so the inner half of one eye has the light and that of the other the shade, and shade is redder. The mean of both eyes is free of that.
    if all(e.blush for e in eyes):
        mean = np.exp(np.mean([np.log(e.blush) for e in eyes], 0))
        for e in eyes:
            e.blush = np.round(mean, 3).tolist()
    index, levels = pile([[q["tri"][k] for q in parts] for k in range(len(LEVELS))])
    lid = np.concatenate([q["lid"] for q in parts])
    used, inv = np.unique(np.where(lid[:, 6] > 0, lid[:, 5], lid[0, 5, 0]).astype(np.int64), return_inverse=True)
    lid[:, 5] = inv.reshape(-1, 4)
    real = lambda a: np.concatenate(a).astype(np.float32)
    whole = lambda a: np.sort(np.concatenate(a)).astype(np.uint32)
    # Where the vertices lie is not kept: it follows from the first numbers of `lid` and the eye's centre.
    out, where = pack({
        "normal": (real([q["n"] for q in parts]), 1 / 8192, ROWS), "tangent": (real([q["t"] for q in parts]), 1 / 1024, ROWS), "uv": (real([q["uv"] for q in parts]), 1e-6, ROWS),
        "index": (index, 1, 3), "lid": (lid.astype(np.float32), KEEP, ROWS), "carriers": (used.astype(np.uint32), 1, 0), "inner": (whole(inner), 1, 0),
        "pink_position": (real([q[0] for q in pink]), 1e-6, 29), "pink_normal": (real([q[1] for q in pink]), 1 / 4096, 29), "pink_uv": (real([q[2] for q in pink]), 1e-3, 29), "pink_index": (pink_index, 1, 3),
    })
    home = EYES / name
    home.mkdir(parents=True, exist_ok=True)
    (home / "lids.bin").write_bytes(out)
    rim = lid[lid[:, 2, 2] < -50, 7, 0].astype(int)
    r5 = lambda a: np.round(np.asarray(a, np.float64), 5).tolist()
    about = {
        "version": VERSION, "fit": [[int(v), *np.round(body["p"][v].astype(np.float64), 5).tolist()] for v in rim], "body": body["sha256"], "from": f"{ws.name}/{tag}", "portrait": portrait.name, "vertices": base, "columns": COLUMNS, "rows": ROWS, "edge": EDGE, "pink": [spans[:2], spans[2:]], "levels": [[*s, f] for s, (_, _, f) in zip(levels, LEVELS)], "arrays": where,
        "eye": {"iris": IRIS, "ball": BALL, "limbus": LIMBUS, "end": BULGE_END, "bulge": BULGE, "lid": LID, "meet": MEET, "way": WAY, "kappa": KAPPA, "tips": TIPS},
        "eyes": [{"side": e.side, "centre": np.round(e.centre, 7).tolist(), "size": e.size, "gaze": r5(e.gaze), "A": r5(e.A), "F": r5(e.F), "U": r5(e.U), "ends": r5(e.ends),
                  "nook": r5(e.nook), "upper": r5(e.upper), "lower": r5(e.lower), "front": e.front.tolist(), "skin": r5(e.skin), "report": e.report,
                  "fold": {"ids": s.brow["ids"], "show": np.round(s.brow["show"], 2).tolist(), "tuck": np.round(s.brow["tuck"], 2).tolist()}, "tail": s.tail, "tail_step": TAIL[0], "blush": e.blush, "under": s.under, "sink": r5(e.sink)} for e, s in zip(eyes, strips)],
    }
    (home / "lids.json").write_text(json.dumps(about))
    log(f"[eyelids] {base} vertices, {' / '.join(str(n // 3) for _, n in levels)} triangles for {sum(map(len, hide))} of the body's, {len(used)} carriers, {len(out) / 1e6:.1f} MB in {home}")
    return lens, list(zip(eyes, strips))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("tag")
    ap.add_argument("name", help="folder of the published character under web/public/actors")
    ap.add_argument("--portrait", type=Path, required=True, help="the head from the front, resting, looking at the camera; the larger the better")
    a = ap.parse_args()
    torch.set_num_threads(2)
    build(a.workspace, a.tag, a.name, a.portrait)
