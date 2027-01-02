"""A person's skin straight from their character sheet.

    python -m thrum_pipeline.sculpt.joint.skin_sheets workspace/joint/ciara-new --tag v1 --run <run of sheet 1> --grown <run of sheet 6> --as ciara-new-v1

Every picture of the sheet is laid on the sculpt with the camera it was fitted with, and the skin is taken from there. Nothing is painted and nothing is made up where a picture shows it:

- What is broader than about a centimetre comes from all pictures that see a place, once the light is out. The light is what changes in one and the same place when she turns: that needs no guess
  about her skin. What stands still, the shade in hollows and from above, goes by the shape of the sculpt.
- What is finer comes from one picture alone, the one that sees the place best and largest, or freckles would run together. Its pictures are those that were drawn once more and larger from her own
  words (sheet 6, see playground/sheets/grow.py); without them the sheet itself.
- Where no picture sees skin, it goes on from what lies round it, as mottled as the skin beside it. That is also so under brows and lashes: they are hairs of their own on the page.

The page wants melanin, blood and how much lighter a place is than these two make it, so that skin can blush, tan and go pale. Together they are the colour of the picture again.
No picture is opened for anybody to see, and none is written out: the files hold melanin and blood in the layout of the body model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
import torch
from PIL import Image
from scipy.spatial import cKDTree

from . import film
from .ears import Cameras
from .from_sheets import SIDE, TALL, VIEWS, WIDE
from .refine import raster
from .sheet_colour import picture

Image.MAX_IMAGE_PIXELS = None
WEIGHTS = Path(__file__).resolve().parents[3] / "workspace/studies/normals/reader.pt"  # what skin_reader.py learned from a scan
WINDOW = (0.06, 0.08, 0.38)  # the head's own map: left, top and side in the layout. skin.py and the page call it by the same numbers
BROAD = 5.0  # mm: what is broader than this is evened out between pictures, what is finer comes from one alone
NARROW = 2  # rings of points, 2 mm each, over which one picture goes over into the next
FAIR = 1.6  # natural log of light that the whole scale of the third colour stands for, about its middle
EVEN = 0.35  # how much of a limb's difference in tone is kept. On a sheet the light falls off towards the floor, and shins come out 10 to 17 units darker and pinker than arms


def linear(rgb: np.ndarray) -> np.ndarray:
    lut = np.arange(256) / 255.0
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return lut[rgb]


@dataclass
class Shot:
    """One picture of the sheet."""

    key: str
    name: str
    head: bool
    mm: float  # millimetres a pixel of its field on the sheet
    size: tuple[int, int]
    frame: tuple[float, float, float]  # from pixels of the sculpt's camera to pixels of the field: f = (F - x) / k, and the same for y
    fine: Path | None

    def field(self, q: np.ndarray) -> np.ndarray:
        k, x, y = self.frame
        return (q - np.array([x, y])) / k


def shots(ws: Path, run: Path, grown: Path) -> tuple[list[Shot], dict]:
    order = json.loads((run / "order_body.json").read_text())
    cams, out = json.loads((ws / "cameras.json").read_text()), []
    for f in order["fields"]:
        name, head = VIEWS[f["id"].split("_", 1)[1]], f["group"] == "head"
        if head:
            side = max(f["w"], f["h"])
            k = SIDE / side
            frame = (k, k * (side - f["w"]) / 2 + 0.5 * k - 0.5, k * (side - f["h"]) / 2 + 0.5 * k - 0.5)
        else:
            k = WIDE * f["mm_per_px"] / 1000 / cams[name]["camera"]["ortho_scale_m"]
            frame = (k, WIDE / 2 - k * (f["cx"] - f["x"] + 0.5), TALL / 2 - k * (f["cy"] - f["y"] + 0.5))
        fine = grown / f"{f['id']}.png"
        out.append(Shot(f["id"], name, head, f["mm_per_px"], (f["w"], f["h"]), frame, fine if fine.is_file() else None))
    return out, order


def _at(img: np.ndarray, q: np.ndarray, how=cv2.INTER_LINEAR) -> np.ndarray:
    """`img` at many places at once, in pixels counted from the middle of the first."""
    n, m = 30000, q.astype(np.float32)
    pad = -len(m) % n
    g = np.vstack([m, np.zeros((pad, 2), np.float32)]).reshape(-1, n, 2)
    out = [cv2.remap(img, g[i : i + 4000], None, how, borderMode=cv2.BORDER_REPLICATE) for i in range(0, len(g), 4000)]
    return np.concatenate(out).reshape(len(m) + pad, -1)[: len(m)]


def _mask(path: Path) -> np.ndarray | None:
    return np.asarray(Image.open(path).convert("L")) > 127 if path.is_file() else None


def beside(still: np.ndarray, other: np.ndarray, on: np.ndarray, g: float, widths: tuple, *, own: float, odd: float, hold: float = 7e-4, most: float = 2.5) -> np.ndarray:
    """How far `other` lies beside `still`, in mm to the right and down, at every pixel of `g` mm: still(x) = other(x + d). Both may hold any number of numbers a pixel.

    Only what is finer than `own` mm tells, for two pictures may differ in light, or in how steep a normal is, without lying apart. `widths`: how much skin moves together, coarse to fine.
    `hold` keeps bare skin, where nothing tells, in its place; `odd` is a difference that is no shift any more but another thing."""
    soft = lambda a, mm: cv2.GaussianBlur(a, (0, 0), mm / g)
    on = on.astype(np.float32)
    alone = lambda a: (a - soft(a * on[..., None], own) / np.maximum(soft(on, own), 1e-3)[..., None]).astype(np.float32)
    S, O, (h, w) = alone(still), alone(other), on.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    d = np.zeros((h, w, 2), np.float32)
    at = lambda a: cv2.remap(a, x + d[..., 0], y + d[..., 1], cv2.INTER_LINEAR).reshape(h, w, -1)
    for width in widths:
        for _ in range(7):
            now, there = at(O), at(on)[..., 0] * on
            left, mid = S - now, (S + now) / 2
            gx, gy = (cv2.Sobel(mid, cv2.CV_32F, *k, ksize=3).reshape(h, w, -1) / 8 for k in ((1, 0), (0, 1)))
            sure = there / (1 + (np.abs(left).max(-1) / odd) ** 2)
            many = lambda a, b: soft((a * b).sum(-1) * sure, width / 2)
            keep = hold * np.maximum(soft(sure, width / 2), 1e-3)
            a, b, c = many(gx, gx) + keep, many(gx, gy), many(gy, gy) + keep
            e, f = many(gx, left) - keep * d[..., 0], many(gy, left) - keep * d[..., 1]
            d += np.dstack([c * e - b * f, a * f - b * e]) / (a * c - b * b)[..., None]
            d *= np.minimum(1, most / g / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6))
            d = np.dstack([soft(d[..., i] * there, 1.5) for i in (0, 1)]) / np.maximum(soft(there, 1.5), 1e-3)[..., None]
    return d * g


class Seen:
    """Where every point of the fine skin lies in every picture, which way it faces there, and how well it is seen."""

    def __init__(self, ws: Path, tag: str, run: Path, grown: Path, skin, fine, x: np.ndarray, near_eye: np.ndarray, log=print) -> None:
        self.shots, self.order = shots(ws, run, grown)
        n, t0 = len(x), time.monotonic()
        cams = {True: Cameras(ws, tag, skin, own=True), False: Cameras(ws, tag, skin)}
        T, V = torch.as_tensor(fine.tris.astype(np.int64)), len(self.shots)
        self.at, self.n, self.w = np.zeros((V, n, 2), np.float32), np.zeros((V, n, 3), np.float32), np.zeros((V, n), np.float32)
        from ..sparse_multires import compute_vertex_normals

        n0 = compute_vertex_normals(x, fine.tris)
        self.posed, self.turn = None, {}
        for v, s in enumerate(self.shots):
            cam = cams[s.head]
            P, p, z, z0, R = cam.maps(s.name, fine.P, x)
            q, d = np.einsum("nij,nj->ni", P, x) + p, ((z * x).sum(1) + z0) * 1000
            if not s.head and self.posed is None:
                view, M, t, _ = cam.of[s.name]
                self.posed = np.einsum("nij,nj->ni", np.asarray(fine.P @ M).reshape(-1, 3, 3), x) + np.asarray(fine.P @ t)
            self.n[v] = np.einsum("nij,nj->ni", R, n0)
            if s.head:
                self.turn[v] = R.astype(np.float32)
            self.at[v] = s.field(q)
            self.w[v] = self._sure(s, q, d, T, run)
        self.w *= near_eye[None]
        self.fine_at = self.at.copy()  # and in the same view drawn anew, larger, counted in the pixels of the first
        sheet, told = picture(run / "body.png"), {}
        for v, s in enumerate(self.shots):
            told[s.key] = self._settle(v, s, run, sheet)
        log(f"[skin] {V} pictures laid on the sculpt, {time.monotonic() - t0:.0f}s")
        log("[skin] their lines beside those of the sculpt, mm, the middle and the furthest tenth, and those of the larger pictures beside them: " + ", ".join(f"{k} {a}/{b} {c}" for k, (a, b, c) in told.items()))

    def _settle(self, v: int, s: Shot, run: Path, sheet: Image.Image) -> tuple:
        """The sculpt is the middle of ten pictures, and in each of them a lip or a nostril lies up to a millimetre beside it. Left at that, the red of the lips ends beside the lips and the shade of a
        fold lies on the skin next to it. Where the lines of a picture are, its normals say, so the picture is moved by that much. The view drawn anew from it has moved a little once more."""
        path, on = run / "maps/body" / f"{s.key}_normal.png", self.w[v] > 0.02
        if not path.is_file() or on.sum() < 2000:
            return 0, 0, 0
        from ..normal_depth import decode_normal_map

        g, size = (0.4, s.size) if s.head else (1.0, s.size)
        h, w = (int(q * s.mm / g) + 8 for q in size[::-1])
        widths, own = ((10, 6, 4, 3), 6.0) if s.head else ((25, 15, 10), 15.0)
        m = decode_normal_map(np.asarray(Image.open(path).convert("RGB")), blur_sigma=0.0).astype(np.float32)
        read = _at(m, (self.at[v][on] + 0.5) * np.array([m.shape[1] / size[0], m.shape[0] / size[1]]) - 0.5)
        i = np.clip(np.rint(self.at[v][on] * s.mm / g).astype(int), 0, [w - 1, h - 1])
        i = i[:, 1] * w + i[:, 0]
        soft = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.9)
        much = soft(np.bincount(i, minlength=h * w).reshape(h, w))
        lay = lambda n: np.dstack([soft(np.bincount(i, n[:, c], h * w).reshape(h, w)) for c in range(3)]) / np.maximum(much, 1e-4)[..., None]
        there = cv2.erode(np.clip(much / np.quantile(much[much > 0], 0.3), 0, 1), np.ones((3, 3), np.uint8))
        mine = self.n[v] / np.maximum(np.linalg.norm(self.n[v], axis=1, keepdims=True), 1e-9)
        d = beside(lay(mine[on]), lay(read), there, g, widths, own=own, odd=0.35)
        d = _at(d, self.at[v] * s.mm / g)
        lines = np.linalg.norm(mine - _at(cv2.GaussianBlur(lay(mine[on]), (0, 0), own / g), self.at[v] * s.mm / g), axis=1) > 0.12
        far = np.linalg.norm(d, axis=1)[on & lines]
        self.at[v] += d / s.mm
        self.fine_at[v] = self.at[v]
        more = 0.0
        if s.fine is not None:
            f = seen_field(self, v)
            size = round(f["w"] * s.mm / g), round(f["h"] * s.mm / g)
            a, b = (np.asarray(im.resize(size, Image.LANCZOS)) for im in (sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])), picture(s.fine)))
            on_ = cv2.erode((a.min(2) < 244).astype(np.uint8), np.ones((7, 7), np.uint8))
            e = beside(*(cv2.GaussianBlur(film_log(k), (0, 0), 0.8) for k in (a, b)), on_, g, widths[:3], own=own, odd=0.15)
            e = _at(e, (self.at[v] + 0.5) * s.mm / g - 0.5)
            self.fine_at[v] += e / s.mm
            more = round(float(np.quantile(np.linalg.norm(e, axis=1)[on & lines], 0.5)), 2) if (on & lines).any() else 0.0
        return (round(float(np.median(far)), 2), round(float(np.quantile(far, 0.9)), 2), more) if len(far) else (0, 0, more)

    def _sure(self, s: Shot, q: np.ndarray, d: np.ndarray, T: torch.Tensor, run: Path) -> np.ndarray:
        px, v = (SIDE if s.head else TALL), self.shots.index(s)
        shift = np.zeros(2) if s.head else np.array([(TALL - WIDE) / 2, 0])
        Q = q + shift
        tid, front = raster(torch.as_tensor(Q + 0.5 - px / 2, dtype=torch.float32), torch.as_tensor(d, dtype=torch.float32), T, 1.0, px, px / 2)
        z = front.numpy().reshape(px, px)
        z = np.where(np.isfinite(z), z, -1e4).astype(np.float32)
        mm = s.mm / s.frame[0]
        ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        clear = (z > -9e3) & (cv2.dilate(z, ball(max(1, round(1.0 / mm)))) - z < 5.0)  # nothing nearer stands right beside it
        # What the picture itself says: where the person is, and where cloth is.
        k, x0, y0 = s.frame
        M = np.float32([[k, 0, x0 + shift[0]], [0, k, y0 + shift[1]]])
        lay = lambda a, fill: cv2.warpAffine(a.astype(np.uint8) * 255, M, (px, px), flags=cv2.INTER_LINEAR, borderValue=fill) > 127
        maps = run / "maps/body"
        on, cloth = _mask(maps / f"{s.key}_mask.png"), _mask(maps / f"{s.key}_fabric.png")
        clear &= lay(on, 0) if on is not None else True
        clear &= lay(np.ones(s.size[::-1], bool), 0)
        if cloth is not None and cloth.any():
            clear &= ~cv2.dilate(lay(cloth, 0).astype(np.uint8), ball(max(1, round(5.0 / mm)))).astype(bool)
        far = cv2.distanceTransform(np.pad(clear.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1] * mm
        face = self.n[v][:, 2]
        inside = ((Q > 1) & (Q < px - 2)).all(1)
        behind = cv2.erode(z, np.ones((3, 3), np.uint8))
        seen = inside & (face > 0.2) & (d > _at(behind, Q)[:, 0] - 1.2)
        rim = np.clip((_at(far.astype(np.float32), Q)[:, 0] - 0.8) / (4.0 if s.head else 6.0), 0, 1)
        return np.where(seen, np.clip((face - 0.2) / 0.8, 0, 1) ** 1.5 * rim, 0)


class Mesh:
    """The fine skin as a net to smooth over."""

    def __init__(self, fine) -> None:
        n = fine.P.shape[0]
        A = sp.coo_matrix((np.ones(2 * len(fine.i), np.float32), (np.r_[fine.i, fine.j], np.r_[fine.j, fine.i])), (n, n)).tocsr() + sp.eye(n, dtype=np.float32)
        self.A = sp.diags(1 / np.asarray(A.sum(1)).ravel().astype(np.float32)) @ A

    def soft(self, f: np.ndarray, rounds: int) -> np.ndarray:
        for _ in range(rounds):
            f = self.A @ f
        return f


EYES = 12.0, 20.0  # mm from the lids: up to the first all comes from the picture of her face from the front, from the second on from whichever sees a place best
LASHES = 13.0  # mm from the opening of an eye that a lash reaches in a picture


def strokes(g: np.ndarray, mm: float, across: float = 0.06, along: float = 0.32, ways: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """How much darker than its two sides a thin line is at every pixel, in log light, and the way it runs (0 is to the right, a quarter turn is down)."""
    n = max(2, int(np.ceil(2.4 * along / mm)))
    y, x = np.mgrid[-n : n + 1, -n : n + 1].astype(np.float32) * mm
    across = max(across, 0.75 * mm)
    best, way = np.full(g.shape, -np.inf, np.float32), np.zeros(g.shape, np.float32)
    for a in np.arange(ways) * np.pi / ways:
        u, w = x * np.cos(a) + y * np.sin(a), y * np.cos(a) - x * np.sin(a)
        long = np.exp(-(u**2) / (2 * along**2))
        thin, wide = long * np.exp(-(w**2) / (2 * across**2)), long * np.exp(-(w**2) / (2 * (2.6 * across) ** 2))
        r = cv2.filter2D(g, cv2.CV_32F, wide / wide.sum() - thin / thin.sum(), borderType=cv2.BORDER_REFLECT)
        more = r > best
        best[more], way[more] = r[more], a
    return best, way


class Hairy:
    """Where a picture shows lashes and brows instead of skin."""

    def __init__(self, seen: Seen, body, fine, x: np.ndarray) -> None:
        from .eyes import lid_edges

        self.seen, self.quads = seen, fine.quads
        spread = lambda f: np.asarray(fine.P @ np.asarray(f, np.float64)) > 0.5
        self.brow, self.eye = spread(body.face["brow"]), spread(sum(np.asarray(body.skin.groups[f"{s}_orbital_region"]) for s in ("left", "right")))
        skin, own = body.skin, x[: len(body.x)]
        pieces, usual = skin.adapter.split_parts(np.zeros(len(skin.adapter.identity_names))), skin.v0.numpy()
        self.opening, self.corners = {}, {}  # the points round the opening of each eye, in order
        for side in ("left", "right"):
            near = np.asarray(skin.groups[f"{side}_orbital_region"]) > 0.5
            up, low = lid_edges(skin, own, own[near].mean(0) + pieces["Eye" + side.title()].vertices.mean(0) - usual[near].mean(0), side)
            self.opening[side] = np.r_[up, low[::-1]], near
            by = self.opening[side][0][np.argsort(np.abs(own[self.opening[side][0], 0]))]
            self.corners[side] = by[:3], by[-3:]  # beside the nose, and toward the temple
        self.kept: dict = {}

    def _thin_ends(self, v: int, brows: np.ndarray, step: float, mm: float, long: float = 16.0) -> np.ndarray:
        """Where brows run out toward the temples: a strip that opens a little, `long` millimetres on from the last of each. Below a brow the hollow of the eye is as dark, and no hair."""
        out = np.zeros(brows.shape, bool)
        _, label = cv2.connectedComponents(brows.astype(np.uint8), connectivity=8)
        y, x = np.mgrid[: brows.shape[0], : brows.shape[1]].astype(np.float32)
        corner = {s: [np.median(self.seen.at[v][k], 0) * mm / step for k in both] for s, both in self.corners.items()}
        for k in range(1, label.max() + 1):
            q = np.argwhere(label == k)[:, ::-1].astype(np.float64)
            nose, temple = min(corner.values(), key=lambda c: np.linalg.norm((c[0] + c[1]) / 2 - q.mean(0)))
            way = np.linalg.svd(q[:: max(1, len(q) // 2000)] - q.mean(0), full_matrices=False)[2][0]
            way = way if way @ (temple - nose) > 0 else -way
            t = q @ way
            last = q[t > np.percentile(t, 90)]
            bent = last.mean(0) - q[(t > np.percentile(t, 55)) & (t < np.percentile(t, 75))].mean(0)  # a brow comes down toward its end
            bent /= max(np.linalg.norm(bent), 1e-6)
            on = (x - last[:, 0].mean()) * bent[0] + (y - last[:, 1].mean()) * bent[1]
            aside = np.abs((y - last[:, 1].mean()) * bent[0] - (x - last[:, 0].mean()) * bent[1])
            out |= (on > 0) & (on < long / step) & (aside * step < 3.0 + 0.3 * on * step)
        return out

    def _drawn(self, v: int, which: np.ndarray, size: tuple[int, int], step: float) -> np.ndarray:
        q = self.quads[which[self.quads].all(1) & (self.seen.n[v][self.quads, 2] > 0.05).all(1)]
        s, out = self.seen.shots[v], np.zeros(size, np.uint8)
        at = np.rint((self.seen.at[v][q] + 0.5) * s.mm / step * 16 - 8).astype(np.int32)
        for p in at:
            cv2.fillConvexPoly(out, p, 1, shift=4)
        return out

    def __call__(self, v: int, L: np.ndarray, mm: float) -> np.ndarray:
        """0 to 1 at every pixel of picture `v`, whose light is `L` (natural log) and whose pixels are `mm` wide."""
        key = v, L.shape
        if key not in self.kept:
            self.kept[key] = np.rint(255 * self._read(v, L, mm)).astype(np.uint8)
        return self.kept[key].astype(np.float32) / 255

    def of(self, v: int, rgb: np.ndarray, mm: float) -> np.ndarray:
        """The same, 0 to 255, from the picture's bytes: its light is only worked out the first time."""
        if (v, rgb.shape) not in self.kept:
            self(v, film_log(rgb), mm)
        return self.kept[v, rgb.shape]

    def on_sheet(self, v: int, L: np.ndarray, mm: float) -> np.ndarray:
        """The same for a picture as it is on the sheet. Between lashes a pixel is too coarse to tell skin from shade there; where the picture was drawn anew, larger, that one is asked."""
        s = self.seen.shots[v]
        if s.fine is None or not s.head:
            return self(v, L, mm)
        rgb = np.asarray(picture(s.fine))
        return cv2.resize(self(v, film_log(rgb), mm * float(np.sqrt(L.shape[0] * L.shape[1] / (rgb.shape[0] * rgb.shape[1])))), L.shape[1::-1], interpolation=cv2.INTER_AREA)

    def _lashes(self, v: int, L: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every pixel of picture `v` (log light `L`): whether it is a lash or lies in the shade of lashes, whether it is a fold, and how many mm it is from the opening of an eye.
        Lashes stand on the edge of a lid like rays. The fold of a lid and the lines under an eye are just as thin and dark, but run round the eye, and those are hers."""
        s, size = self.seen.shots[v], np.array(L.shape[1::-1], np.float64)
        at = (self.seen.fine_at if size[0] > 1.2 * s.size[0] else self.seen.at)[v]
        ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r / mm)) + 1,) * 2)
        soft = lambda q, r: cv2.GaussianBlur(q, (0, 0), max(0.3, r / mm))
        hair, folds, far = np.zeros(L.shape[:2], bool), np.zeros(L.shape[:2], bool), np.full(L.shape[:2], np.inf, np.float32)
        for ids, near in self.opening.values():
            if self.seen.n[v][: len(near)][near, 2].mean() < 0.05:
                continue
            ring = (at[ids] + 0.5) * size / s.size - 0.5
            lo, hi = np.maximum(ring.min(0) - 1.3 * LASHES / mm, 0).astype(int), np.minimum(ring.max(0) + 1.3 * LASHES / mm, size).astype(int)
            if (hi - lo < 8).any():
                continue
            box = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
            q, eye = soft(L[box] @ np.float32([0.2, 0.4, 0.4]), 0.04), np.zeros((hi - lo)[::-1], np.uint8)
            cv2.fillPoly(eye, [np.rint(ring - lo).astype(np.int32)], 1)
            away = cv2.distanceTransform(1 - eye, cv2.DIST_L2, 5) * mm
            gx, gy = (cv2.Sobel(soft(away, 1.0), cv2.CV_32F, *k, ksize=3) for k in ((1, 0), (0, 1)))
            dark, way = strokes(q, mm)
            ray = np.abs(np.cos(way) * gx + np.sin(way) * gy) / np.maximum(np.hypot(gx, gy), 1e-6)

            def lines(where: np.ndarray, least: float, strong: float, over: float = 0.0) -> np.ndarray:
                """The strokes among `where` that are at least so many mm long, and a quarter of whose pixels are that dark. `over`: gaps up to twice as many mm wide do not break one."""
                whole = where.astype(np.uint8)
                many, label, about, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(whole, cv2.MORPH_CLOSE, ball(over)) if over else whole, connectivity=8)
                label = np.where(where, label, 0)
                keep = np.maximum(about[:, cv2.CC_STAT_WIDTH], about[:, cv2.CC_STAT_HEIGHT]) * mm > least
                keep &= np.bincount(label[dark > strong], minlength=many) > 0.25 * np.bincount(label.ravel(), minlength=many)
                keep[0] = False
                return keep[label]

            lash = lines((dark > 0.025) & (ray > 0.55) & (away < LASHES), 0.7, 0.045) | lines((dark > 0.014) & (ray > 0.6) & (away < 6), 0.7, 0.025)
            fold = cv2.dilate(lines((dark > 0.02) & (ray <= 0.55) & (away > 1.3) & (away < LASHES), 2.0, 0.03, 0.4).astype(np.uint8), ball(0.3)) > 0
            # At their roots they stand so close that the skin between them lies in their shade.
            top = soft(cv2.dilate(soft(q, 0.1), ball(1.5)), 1.0)
            dense = soft(lash.astype(np.float32), 0.6) > 0.3
            wide = soft(cv2.dilate(top, ball(3.0)), 1.0)
            shade = ((top - q > 0.16) & dense & (away < 5) | (top - q > 0.40) & (away < 3.5)) & ~fold
            shade |= cv2.morphologyEx(((wide - q > 0.9) & (away < 6)).astype(np.uint8), cv2.MORPH_OPEN, ball(0.3)) > 0  # no fold is as dark and as wide as that
            shade = cv2.morphologyEx(shade.astype(np.uint8), cv2.MORPH_OPEN, ball(0.08))
            # The fold of the upper lid is there on the page as a real fold, with its own shade. Painted as well it would be there twice.
            above = (fold & (gy < -0.5 * np.hypot(gx, gy))).astype(np.uint8)
            shade |= cv2.morphologyEx(above, cv2.MORPH_CLOSE, ball(0.8))  # on through the lashes that cross it
            hair[box] |= (cv2.dilate(lash.astype(np.uint8), ball(0.13)) > 0) | (cv2.dilate(shade, ball(0.13)) > 0) | (away < 0.25)
            folds[box] |= fold
            far[box] = np.minimum(far[box], away)
        return hair, folds, far

    def _read(self, v: int, L: np.ndarray, mm: float) -> np.ndarray:
        s, high, wide = self.seen.shots[v], *L.shape[:2]
        ball = lambda r, q: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r / q)) + 1,) * 2)
        step = max(0.25, mm)
        size = (round(high * mm / step), round(wide * mm / step))
        brow, eye = self._drawn(v, self.brow, size, step), self._drawn(v, self.eye, size, step)
        up = lambda a, box=None: cv2.resize(a.astype(np.float32), (wide, high), interpolation=cv2.INTER_LINEAR)
        if not brow.any() and not eye.any():
            return np.zeros((high, wide), np.float32)
        if not s.head:
            return up(cv2.dilate(brow, ball(2.0, step)))
        # A brow as a whole: darker than the skin above and below it, and that more in blue light than in red, or else very dark. The hollow beside the nose is dark in all colours alike.
        small = cv2.GaussianBlur(cv2.resize(L, size[::-1], interpolation=cv2.INTER_AREA), (0, 0), 0.3 / step)
        less = lambda a: cv2.GaussianBlur(cv2.morphologyEx(a, cv2.MORPH_CLOSE, ball(8.0, step)), (0, 0), 2.0 / step) - a
        dark, tint = less(small[..., 2]), less(small[..., 2] - small[..., 0])
        body = (((dark > 0.09) & (tint > 0.13) | (dark > 0.7)) & (cv2.dilate(brow, ball(3.5, step)) > 0)).astype(np.uint8)
        lash, folds, far = self._lashes(v, L, mm)
        body &= cv2.resize(np.minimum(far, 99), size[::-1], interpolation=cv2.INTER_AREA) > 5.5  # nearer to the eye it is the fold of the lid
        # A hollow under a brow may be as dark and as red. A brow is made of strokes.
        fine = cv2.GaussianBlur(L @ np.float32([0.2, 0.4, 0.4]), (0, 0), max(0.3, 0.05 / mm))
        fine = np.abs(fine - cv2.GaussianBlur(fine, (0, 0), 0.25 / mm)).astype(np.float32)
        plain = 1 - cv2.dilate((folds | lash).astype(np.uint8), ball(0.3, mm)).astype(np.float32)
        over = lambda q: cv2.GaussianBlur(cv2.resize(q, size[::-1], interpolation=cv2.INTER_AREA), (0, 0), 1.2 / step)
        rough = over(fine * plain) / np.maximum(over(plain), 0.05)
        y, x = np.nonzero(body)
        usual = np.percentile(rough[y, x], 80) if len(y) else 0.0
        body &= rough > 0.45 * usual
        body = cv2.morphologyEx(cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_OPEN, ball(0.5, step)), cv2.MORPH_CLOSE, ball(1.0, step))
        _, label, about, _ = cv2.connectedComponentsWithStats(body, connectivity=8)
        body = (body > 0) & (about[label, cv2.CC_STAT_AREA] * step**2 > 15)  # square millimetres
        # The thin end of a brow is hardly darker than skin, and left in it stays there as a smudge: whatever goes on from a brow, a little dark and drawn in strokes, belongs to it.
        away = cv2.resize(np.minimum(far, 99), size[::-1], interpolation=cv2.INTER_AREA)
        faint = (dark > 0.035) & (tint > 0.05) & (rough > 0.3 * usual) & (away > 5.5) & self._thin_ends(v, body, step, mm)
        _, label = cv2.connectedComponents((body | (cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_OPEN, ball(0.5, step)) > 0)).astype(np.uint8), connectivity=8)
        body = ((label > 0) & np.isin(label, np.unique(label[body]))).astype(np.uint8)
        out = up(cv2.dilate(body, ball(1.6, step)))
        # Lashes, and single hairs round the brow: thin dark strokes.
        near = cv2.dilate(eye | brow, ball(6.0, step))
        y, x = np.nonzero(near)
        k = step / mm
        a, b, c, d = (int(q) for q in (max(0, y.min() * k), min(high, (y.max() + 1) * k), max(0, x.min() * k), min(wide, (x.max() + 1) * k)))
        g = cv2.GaussianBlur(L[a:b, c:d] @ np.float32([0.2, 0.4, 0.4]), (0, 0), max(0.3, 0.04 / mm))
        thin = (cv2.morphologyEx(g, cv2.MORPH_CLOSE, ball(0.5, mm)) - g > 0.07) & (up(near)[a:b, c:d] > 0.5)
        many, label, box, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8)
        long = np.maximum(box[:, cv2.CC_STAT_WIDTH], box[:, cv2.CC_STAT_HEIGHT]) * mm > 0.9  # what is short is a freckle
        long[0] = False
        by_brow = (far[a:b, c:d] > LASHES) | (up(cv2.dilate(body, ball(2.5, step)))[a:b, c:d] > 0.5) & (far[a:b, c:d] > 5.5)
        lash[a:b, c:d] |= by_brow & ~folds[a:b, c:d] & (cv2.dilate(long[label].astype(np.uint8), ball(0.12, mm)) > 0)
        out = np.maximum(out, cv2.GaussianBlur(lash.astype(np.float32), (0, 0), max(0.3, 0.05 / mm)))
        return np.clip(out, 0, 1)


def shares(seen: Seen, mesh: Mesh, up: np.ndarray, by_eye: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every point: how much of its fine detail, and how much of its broad colour, each picture gives. `up`: 1 on head and neck, 0 on the trunk. Where a picture of the head ends, at the
    shoulders, it is a fifth darker than the whole figures are, so their colour goes over slowly along the neck. `by_eye`: 1 round the eyes. Lids, folds and lashes look different from every
    side, and pieces of several pictures do not fit together there: all of it comes from the one that looks her in the face."""
    head = np.array([s.head for s in seen.shots])
    fine = np.array([s.fine is not None for s in seen.shots])
    aside = np.array([s.key != "head_front" for s in seen.shots]) & any(s.key == "head_front" for s in seen.shots)
    kept = 1 - 0.95 * aside[:, None] * by_eye[None]
    score = seen.w * np.where(head, 6.0, 1.0)[:, None] * np.where(fine, 1.0, 0.5)[:, None] * kept
    calm = mesh.soft(score.T, 6) * (seen.w.T > 0.02)  # so that the border between two pictures runs straight
    best = calm.argmax(1)
    W = np.zeros_like(calm)
    W[np.arange(len(best)), best] = calm.max(1) > 0
    W = mesh.soft(W, NARROW) * (seen.w.T > 0.01)
    W /= np.maximum(W.sum(1, keepdims=True), 1e-6)
    much = np.where(head[:, None], 3.0 * up[None], np.maximum(1 - up, 0.15)[None])
    B = mesh.soft((seen.w * much * kept).T, 10) * np.clip(seen.w.T / 0.1, 0, 1)
    return W.T.astype(np.float32), B.T.astype(np.float32)


ENDS = 6.0, 40.0  # mm from where a picture cuts the person off: nothing of its broad colour is taken up to the first, all of it that much further in


def before_the_end(at: np.ndarray, on: np.ndarray, mm: float) -> np.ndarray:
    """0 where a picture ends and the person goes on, 1 well inside. A head's picture stops at the shoulders and is a fifth darker there than the whole figures are: cut off at that line,
    the chest had a pale edge straight across it. Only the sides that do cut through the person count, not the empty ground above a head.

    at: where each point lies in the picture, in its pixels. on: where the person is."""
    h, w = on.shape
    far = np.full(len(at), np.inf)
    for side, way in ((on[:, :3], at[:, 0]), (on[:, -3:], w - 1 - at[:, 0]), (on[:3].T, at[:, 1]), (on[-3:].T, h - 1 - at[:, 1])):
        if side.any(1).mean() > 0.02:
            far = np.minimum(far, way)
    t = np.clip((far * mm - ENDS[0]) / ENDS[1], 0, 1)
    return t * t * (3 - 2 * t)


def light_out(seen: Seen, low: np.ndarray, use: np.ndarray, log=print) -> np.ndarray:
    """What the light does to each point in each picture, natural log. Told by the same point in other pictures, where it faces another way: its skin is the same there.

    low: [pictures, points, 3]. use: how much a point counts in each picture. Heads and whole figures were drawn at different sizes, so each kind has a light of its own."""
    V, n = low.shape[:2]
    head = np.array([s.head for s in seen.shots])
    N = seen.n[:, :n]
    r, u, t = N[..., 0], N[..., 1], N[..., 2]
    basis = np.stack([r, u, r * u, u * t, r * t, r * r - u * u, 3 * t * t - 1, np.clip(1 - t, 0, 1) ** 3], -1)
    K = basis.shape[-1]
    H = np.zeros((V, n, 2 * K + V), np.float32)
    H[..., :K] = basis * head[:, None, None]
    H[..., K : 2 * K] = basis * ~head[:, None, None]
    for v in range(V):
        H[v, :, 2 * K + v] = 1
    w = use.copy()
    w[:, (w > 0.05).sum(0) < 2] = 0
    ridge = np.diag(np.r_[np.full(2 * K, 2e-3), np.full(V, 1e-4)])
    for _ in range(6):
        s = np.maximum(w.sum(0), 1e-6)
        Hc = H - (np.einsum("vn,vnk->nk", w, H) / s[:, None])[None]
        Lc = low - (np.einsum("vn,vnc->nc", w, low) / s[:, None])[None]
        G = np.einsum("vnk,vn,vnl->kl", Hc, w, Hc, optimize=True)
        c = np.linalg.solve(G + ridge * w.sum(), np.einsum("vnk,vn,vnc->kc", Hc, w, Lc, optimize=True))
        off = np.linalg.norm(Lc - Hc @ c, axis=-1)
        w = use / (1 + (off / 0.06) ** 2)
        w[:, (use > 0.05).sum(0) < 2] = 0
    c[2 * K :] -= c[2 * K :].mean(0)
    known = use > 0.2
    spread = lambda a: np.sqrt(np.mean((a[..., 1] ** 2)[known & ((use > 0.2).sum(0) > 1)]))
    log(f"[skin] the same place in different pictures: {100 * spread(low - np.einsum('vn,vnc->nc', use, low) / np.maximum(use.sum(0), 1e-6)[:, None]):.1f}% apart, without the light {100 * spread(Lc - Hc @ c):.1f}%")
    log("[skin] pictures lighter or darker than the rest, %: " + ", ".join(f"{s.key} {100 * v:+.0f}" for s, v in zip(seen.shots, c[2 * K :, 1])))
    return c.astype(np.float32)


def in_light(seen: Seen, v: int, c: np.ndarray, points: slice | np.ndarray = slice(None)) -> np.ndarray:
    N, V = seen.n[v][points], len(seen.shots)
    r, u, t = N.T
    basis = np.stack([r, u, r * u, u * t, r * t, r * r - u * u, 3 * t * t - 1, np.clip(1 - t, 0, 1) ** 3], -1)
    K = basis.shape[-1]
    return basis @ (c[:K] if seen.shots[v].head else c[K : 2 * K]) + c[2 * K + v]


def filled(A: sp.spmatrix, f: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """Values on the coarse skin, carried on to where none are known: never beyond what lies round them. `A`: which points are neighbours."""
    from scipy.sparse.linalg import spsolve

    A = A - sp.diags(A.diagonal())
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    w = np.maximum(sure, 0) * 50.0
    M = (L + sp.diags(w + 1e-7)).tocsc()
    out = np.column_stack([spsolve(M, w * f[:, k]) for k in range(f.shape[1])])
    soft = out.copy()
    for _ in range(3):  # no edge where the known ends
        soft = (A @ soft + soft) / (np.asarray(A.sum(1)) + 1)
    k = np.clip(sure, 0, 1)[:, None]
    return out * k + soft * (1 - k)


class Lay:
    """A square of the layout: which texels lie on the body, and how to bring there what is known at the points of the fine skin."""

    def __init__(self, fine, uv: np.ndarray, window: tuple, size: int) -> None:
        from .texture import atlas

        left, top, side = window
        here = np.column_stack([((uv[..., 0] - left) / side).ravel(), (1 - ((1 - uv[..., 1]) - top) / side).ravel()]).reshape(uv.shape)
        inside = ((here > -0.002) & (here < 1.002)).all((1, 2))
        self.size, self.window, quads = size, window, fine.quads[inside]
        self.rc, q, w = atlas(quads, here[inside], size)
        rows = np.repeat(np.arange(len(q)), 4)
        self.B = sp.csr_matrix((w.astype(np.float32).ravel(), (rows, quads[q].ravel())), (len(q), fine.P.shape[0]))

    def at(self, f: np.ndarray) -> np.ndarray:
        return self.B @ f.astype(np.float32)

    def picture(self, v: np.ndarray, fill: bool = False) -> np.ndarray:
        img = np.zeros((self.size, self.size) + v.shape[1:], np.float32)
        img[self.rc[:, 0], self.rc[:, 1]] = v
        return self.grown(img) if fill else img

    @property
    def on(self) -> np.ndarray:
        out = np.zeros((self.size, self.size), np.uint8)
        out[self.rc[:, 0], self.rc[:, 1]] = 1
        return out

    def grown(self, img: np.ndarray) -> np.ndarray:
        """Carried on past the edge of the body's pieces, so that smaller copies of the picture have no rim."""
        out, on = img.copy(), self.on.astype(np.float32)
        flat = out if out.ndim == 3 else out[..., None]
        for r in (2, 6, 18, 54):
            w = cv2.GaussianBlur(on, (0, 0), r)
            a = cv2.GaussianBlur(flat * on[..., None], (0, 0), r).reshape(flat.shape)
            new = (on < 0.5) & (w > 1e-3)
            flat[new] = (a / np.maximum(w, 1e-6)[..., None])[new]
            on = np.where(new, 1, on).astype(np.float32)
        return flat if out.ndim == 3 else flat[..., 0]

    def texel_mm(self, x: np.ndarray, fine, uv: np.ndarray) -> float:
        left, top, side = self.window
        here = ((uv[..., 0] > left) & (uv[..., 0] < left + side) & (1 - uv[..., 1] > top) & (1 - uv[..., 1] < top + side)).all(1)
        a, b = x[fine.quads[here][:, 0]] - x[fine.quads[here][:, 2]], uv[here][:, 0] - uv[here][:, 2]
        return float(np.median(np.linalg.norm(a, axis=1) * 1000 / np.maximum(np.linalg.norm(b, axis=1), 1e-9)) * side / self.size)


def around(at: np.ndarray, far: float, size: tuple[int, int]) -> tuple[slice, slice]:
    """The rows and columns of a picture that its places `at` lie in, and `far` pixels more to every side. A picture of 61 MP as numbers takes 3 GB, and half of it is the ground behind her."""
    lo, hi = np.floor(at.min(0) - far).astype(int), np.ceil(at.max(0) + far).astype(int) + 1
    return np.s_[max(0, lo[1]) : min(size[0], hi[1]), max(0, lo[0]) : min(size[1], hi[0])]


def fine_colour(lay: Lay, seen: Seen, W: np.ndarray, lows: list, sheet: Image.Image, texel: float, log=print) -> tuple[np.ndarray, np.ndarray]:
    """What is finer than `BROAD` at every texel, from one picture each, natural log, and how surely a picture shows it."""
    out, sure = np.zeros((len(lay.rc), 3), np.float32), np.zeros(len(lay.rc), np.float32)
    for v, s in enumerate(seen.shots):
        w = lay.at(W[v])
        i = np.flatnonzero(w > 0.004)
        if not len(i):
            continue
        f = seen_field(seen, v)
        if s.fine is not None:
            rgb = np.asarray(picture(s.fine))
        else:
            rgb = np.asarray(sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])))
        k = np.array([rgb.shape[1] / f["w"], rgb.shape[0] / f["h"]])  # a redrawn picture may be stretched a little: its sides are multiples of 128
        mm = s.mm / float(np.sqrt(k.prod()))
        r = 0.42 * np.sqrt(max((texel / mm) ** 2 - 1, 0))  # as much as fits into a texel, and no more: finer lines would flicker
        # The broad part of this very picture is taken off, so that only the finer part is left.
        on = _mask(seen.masks / f"{s.key}_mask.png")
        on = cv2.resize(on.astype(np.uint8), rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0 if on is not None else np.ones(rgb.shape[:2], bool)
        on &= rgb.min(2) < 244  # a redrawn outline may lie a little further in: never the white behind her
        q = (lay.B[i] @ seen.fine_at[v] + 0.5) * k - 0.5
        box = around(q, 2.0 * BROAD / mm, rgb.shape)
        hair = seen.hair.of(v, rgb, mm)[box]
        rgb, on, q = rgb[box], on[box], q - np.float32([box[1].start, box[0].start])
        L, skin = film_log(rgb), 1 - hair.astype(np.float32) / 255
        if r > 0.3:  # over the skin alone, or the dark of a hair would run out into it
            much = np.maximum(cv2.GaussianBlur(skin, (0, 0), r), 1e-2)[..., None]
            L = cv2.GaussianBlur(L * (skin[..., None] + 1e-4), (0, 0), r) / (much + 1e-4)
        got = _at(L, q, cv2.INTER_CUBIC)
        soft, step, _ = soft_log(L, on * skin, mm)
        base = _at(soft, (q + 0.5) / step - 0.5)
        near = skin * cv2.erode(on.astype(np.uint8), np.ones((2 * int(0.7 / mm) + 1,) * 2, np.uint8)).astype(np.float32)
        w = w[i] * np.clip(_at(near, q)[:, 0], 0, 1)
        out[i] += w[:, None] * (got - base)
        sure[i] += w
        log(f"[skin]   {s.key}: {len(i) / 1e6:.1f} million texels from {mm:.3f} mm a pixel")
    return out, sure


def film_log(rgb: np.ndarray) -> np.ndarray:
    """Bytes of a picture as natural log of the light that was there."""
    lut = np.log(np.maximum(film.scene(linear(np.arange(256, dtype=np.uint8))), 1e-4)).astype(np.float32)
    return lut[rgb]


def soft_log(L: np.ndarray, on: np.ndarray, mm: float) -> tuple[np.ndarray, int, np.ndarray]:
    """What is broader than `BROAD`, read from the skin alone: small, how many pixels one of its own stands for, and how much skin there was to read it from, 0 to 1."""
    q = max(1, int(BROAD / mm / 6))
    size = (L.shape[1] // q, L.shape[0] // q)
    L, on = L[: size[1] * q, : size[0] * q], on[: size[1] * q, : size[0] * q]
    w = cv2.resize(on.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    a = cv2.resize(L * on[..., None], size, interpolation=cv2.INTER_AREA)
    r = BROAD / 2.35 / mm / q
    much = cv2.GaussianBlur(w, (0, 0), r)
    return cv2.GaussianBlur(a, (0, 0), r) / np.maximum(much, 1e-3)[..., None], q, much


def beside_brows(x: np.ndarray, brow: np.ndarray, left: np.ndarray) -> np.ndarray:
    """How far the pictures are believed about the broad colour of the skin beside a brow, 1 everywhere else. `left`: how much of what they had to say about a point is left without the hair.

    The last millimetres before a brow are read from next to no skin, and single hairs lie in them. Taken as they are they end in an edge against the skin that is carried on under the brow: a pale
    arc along the brow, which one sees across a room."""
    if not brow.any():
        return np.ones(len(x))
    near = np.clip((9.0 - 1000 * cKDTree(x[brow]).query(x, distance_upper_bound=0.02)[0]) / 3.0, 0, 1)
    k = np.clip((left - 0.35) / 0.6, 0, 1)
    return 1 - near * (1 - k * k * (3 - 2 * k))


def seen_field(seen: Seen, v: int) -> dict:
    return next(f for f in seen.order["fields"] if f["id"] == seen.shots[v].key)


def carried_on(lay: Lay, detail: np.ndarray, sure: np.ndarray, texel: float) -> np.ndarray:
    """Under a lash or a brow the skin goes on as it is beside it. Without that every place where a picture was left out would have an edge."""
    img, w = lay.picture(detail * sure[:, None]), lay.picture(sure)
    out, have = np.zeros_like(img), np.zeros_like(w)
    for r in (0.4, 1.2, 3.5):  # mm: the nearest skin counts, as far as there is any
        if r < 0.5 * texel:
            continue
        near = cv2.GaussianBlur(w, (0, 0), r / texel)
        k = np.clip(near / 0.3, 0, 1) * (1 - have)
        out += (k / np.maximum(near, 1e-4))[..., None] * cv2.GaussianBlur(img, (0, 0), r / texel)
        have += k
    return out[lay.rc[:, 0], lay.rc[:, 1]]


def made_up(lay: Lay, detail: np.ndarray, sure: np.ndarray, texel: float, seed: int = 5) -> np.ndarray:
    """Mottling for places that no picture shows: as strong in every size, and of the same colours, as where one does."""
    rng, img, on = np.random.default_rng(seed), lay.picture(detail * (sure > 0.98)[:, None]), lay.picture((sure > 0.98).astype(np.float32))
    out = np.zeros_like(img)
    for wide in (0.45, 0.9, 1.8, 3.6):
        if wide < 0.8 * texel:
            continue
        r = wide / 2.35 / texel
        band = lambda a: cv2.GaussianBlur(a, (0, 0), r) - cv2.GaussianBlur(a, (0, 0), 2 * r)
        b, ok = band(img), cv2.erode(on, np.ones((2 * int(3 * r) + 3,) * 2, np.uint8)) > 0.5
        if ok.sum() < 1000:
            continue
        v = b[ok]
        lim = np.quantile(np.abs(v), 0.97, axis=0)  # freckles and moles are nobody's to make up
        v = v[(np.abs(v) < lim).all(1)]
        C = np.linalg.cholesky(np.cov(v.T) + 1e-10 * np.eye(3)).astype(np.float32)
        z = band(rng.standard_normal(img.shape, np.float32))
        out += (z / z.std()) @ C.T
    return out[lay.rc[:, 0], lay.rc[:, 1]]


def pigments(table, seen_: np.ndarray, trust: np.ndarray, start: np.ndarray, sd: tuple, tile: int = 2048) -> np.ndarray:
    """Melanin, blood and what is left of the light, for a map of any size, piece by piece."""
    from .skin import solve_texels

    out = np.zeros(seen_.shape[:2] + (3,), np.float32)
    for r in range(0, len(seen_), tile):
        for c in range(0, len(seen_), tile):
            box = np.s_[r : r + tile, c : c + tile]
            out[box] = solve_texels(table, seen_[box], trust[box], start[box], sd, 0.02, 5, 0.0)
    return out


def wander(a: np.ndarray, mm: float) -> np.ndarray:
    """What is left to see of a pattern in the pigment (natural log of light, colour by colour) once light has wandered under the skin.

    The page dims light by the root of the pigment on its way in, lets every colour spread by its own reach and dims it once more on the way out (web/lab/skin/shader.js, model.json). Red wanders
    furthest: of a small freckle or a vein a third of the red is lost, and hardly any of the blue."""
    from .skin import HOME

    model = json.loads((HOME / "model.json").read_text())
    w, reach = np.array(model["blur_weights_rgb"], np.float32), model["blur_mm"]
    w /= w.sum(0)
    out = np.empty_like(a)
    for c in range(3):
        far = sum(k * cv2.GaussianBlur(a[..., c], (0, 0), r / mm) for k, r in ((w[3, c], reach[3]), (w[4, c], reach[4]), (w[5, c] + w[6, c], 3.0)) if k > 1e-3)
        out[..., c] = (0.5 + 0.5 * w[:3, c].sum()) * a[..., c] + 0.5 * far
    return out


def before_wandering(a: np.ndarray, mm: float, rounds: int = 3) -> np.ndarray:
    """The pattern the pigment has to have for `a` to be what one sees."""
    t = a
    for _ in range(rounds):
        t = t + a - wander(t, mm)
    return t


def bake(ws: Path, tag: str, run: Path, name: str, *, grown: Path | None = None, size: int = 4096, pores: Path | None = None, strength: float = 1.0, log=print) -> dict:
    from . import basewear
    from .detail import Fine
    from .model import Skin
    from .skin import GLOSS, HOME, ROSY, TO_Y, Body, Camera, Person, Table, hollow_shade, lab_of_rgb, open_sky, palm_shift, save_picture, solve_points, thin_parts
    from .skin_origin import PARTS, joint_shares
    from .texture import beside_eyes, fine_uv

    t0 = time.monotonic()
    body, table, cam = Body(), Table(), Camera.load()
    skin = body.skin
    fine = Fine(skin)
    uv, mesh = fine_uv(skin, fine), Mesh(fine)
    x = np.load(ws / tag / "detail_rest.npy").astype(np.float64)
    n = len(body.x)  # the first points of the fine skin are those of the body model
    lash = beside_eyes(skin, x)
    seen = Seen(ws, tag, run, grown or run / "skin", skin, fine, x, lash, log)
    seen.masks, seen.hair = run / "maps/body", Hairy(seen, body, fine, x)
    sheet = picture(run / "body.png")
    part = joint_shares(skin)
    whose = list(PARTS)
    up = np.clip(body.spread(np.clip(part[:, whose.index("face")] + part[:, whose.index("neck")], 0, 1), np.ones(n), 12), 0, 1)
    rims = cKDTree(x[lash < 0.02])  # what lies within 1.5 mm of a lid's edge
    by_eye = np.clip((EYES[1] - 1000 * rims.query(x, distance_upper_bound=0.05)[0]) / (EYES[1] - EYES[0]), 0, 1)
    W, B = shares(seen, mesh, np.asarray(fine.P @ up), by_eye)
    for v, s in enumerate(seen.shots):
        on = _mask(seen.masks / f"{s.key}_mask.png")
        if on is not None:
            B[v] *= before_the_end(seen.at[v], on, s.mm)
    uncut = B.sum(0)

    # ---- broad colour, without the light
    lows, low = [], np.zeros((len(seen.shots), n, 3), np.float32)
    for v, s in enumerate(seen.shots):
        f = seen_field(seen, v)
        rgb = np.asarray(sheet.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])))
        on = _mask(seen.masks / f"{s.key}_mask.png")
        cloth = _mask(seen.masks / f"{s.key}_fabric.png")
        on = (on if on is not None else np.ones(rgb.shape[:2], bool)) & (~cv2.dilate(cloth.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) if cloth is not None else True)
        L = film_log(rgb)
        lows.append(soft_log(L, on * (1 - seen.hair.on_sheet(v, L, s.mm)), s.mm))
        low[v] = _at(lows[-1][0], (seen.at[v][:n] + 0.5) / lows[-1][1] - 0.5)
        B[v] *= np.clip((_at(lows[-1][2], (seen.at[v] + 0.5) / lows[-1][1] - 0.5)[:, 0] - 0.35) / 0.4, 0, 1)  # not from the rim of a brow
    free = beside_brows(x, seen.hair.brow, B.sum(0) / np.maximum(uncut, 1e-6))
    c = light_out(seen, low, seen.w[:, :n], log)
    log(f"[skin] the light is known ({time.monotonic() - t0:.0f}s)")
    known = np.clip(B[:, :n].sum(0) / 0.15, 0, 1) * free[:n]
    plain = sum(B[v][:n, None] * (low[v] - in_light(seen, v, c, slice(0, n))) for v in range(len(seen.shots))) / np.maximum(B[:, :n].sum(0), 1e-6)[:, None]

    # What stands still when she turns: hollows, and light from above. In one part of the body skin does not know which way it faces.
    sky = open_sky(body, seen.posed[:n] if seen.posed is not None else x[:n])
    up = body.n[:, 1] if seen.posed is None else _normals(seen.posed, fine.tris)[:n] @ np.array([0.0, 0.0, 1.0] if abs(np.ptp(seen.posed[:, 2])) > abs(np.ptp(seen.posed[:, 1])) else [0.0, 1.0, 0.0])
    hollow = hollow_shade(sky, 0.45)
    ordinary = known * (1 - np.clip(body.palms, 0, 1)) * ~body.lip * ~body.hidden * ~body.face["brow"] * (1 - np.clip(body.hand + body.foot, 0, 1)) * (1 - body.spread(body.ears * 1.0, np.ones(n), 2)) * (1 - part[:, 0] * 0.7)
    F = np.column_stack([hollow, up, up * up - 1 / 3])
    own = part.argmax(1)
    fit = np.zeros((3, 3))
    w = ordinary.copy()
    for _ in range(6):
        A, Y = F.copy(), plain.copy()
        for i in range(part.shape[1]):
            k = own == i
            if w[k].sum() > 1:
                A[k] -= (w[k, None] * F[k]).sum(0) / w[k].sum()
                Y[k] -= (w[k, None] * plain[k]).sum(0) / w[k].sum()
        fit = np.linalg.solve((A * w[:, None]).T @ A + np.diag([1e-2, 5e-3, 5e-3]) * w.sum(), (A * w[:, None]).T @ Y)
        w = ordinary / (1 + (np.linalg.norm(Y - A @ fit, axis=1) / 0.12) ** 2)
    fit[0] = np.clip(fit[0], 0, 1.1)
    log(f"[skin] hollows are {np.round(fit[0], 2).tolist()} as dark as under an even sky, light from above {np.round(100 * fit[1], 0).tolist()}% (red, green, blue)")
    plain = plain - F @ fit

    # Limbs: a picture's light falls off towards the floor, and she is one person.
    limb = [i for i, p in enumerate(PARTS) if p in ("chest", "upper arm", "forearm", "thigh", "shin")]
    middle = {i: np.median(plain[(part[:, i] > 0.8) & (ordinary > 0.5)], 0) for i in limb if ((part[:, i] > 0.8) & (ordinary > 0.5)).sum() > 50}
    goal = np.mean([v for i, v in middle.items() if list(PARTS)[i] in ("chest", "upper arm", "forearm")], 0)
    off = np.zeros((n, 3))
    for i, name_ in enumerate(PARTS):
        j = i if i in middle else {"foot": list(PARTS).index("shin"), "hand": list(PARTS).index("forearm")}.get(name_)
        if j in middle:
            off += part[:, i : i + 1] * (1 - EVEN) * (goal - middle[j])
    off = body.spread(off, np.ones(n), 12)
    log("[skin] limbs beside chest and arms, % of red, green, blue: " + ", ".join(f"{list(PARTS)[i]} {np.round(100 * (v - goal)).astype(int).tolist()}" for i, v in middle.items()))
    still = F @ fit - off  # what is taken off every picture alike

    # ---- what no picture shows
    near = body.near
    sure = known * (1 - np.clip(body.hidden * 1.0, 0, 1))
    plain = filled(near, plain + off, sure)
    lit = np.stack([in_light(seen, v, c) for v in range(len(seen.shots))])  # at every fine point
    still_fine = np.asarray(fine.P @ still, np.float32)
    rest = np.asarray(fine.P @ plain, np.float32)

    # ---- the person
    face = lambda v: np.mean([np.median(v[body.face[f] & (sure > 0.9)], 0) for f in ("forehead", "cheek", "chin")], 0)
    who = Person(table)
    misfit, m, b, tint, k = who.fit(np.exp(face(plain)), cam.exposure)
    own_, share = who.own(tint, m, b)
    shift = (tint - k).astype(np.float32)
    log(f"[skin] {name}: melanin {100 * np.exp(m):.2f}%, blood {100 * np.exp(b):.2f}%, tint {np.round(np.exp(tint), 3)}, of which {100 * share:.0f}% are the person's own colour, exposure {np.exp(k):.2f}, misfit {misfit:.1f}")
    blood0 = 0.5 * (np.median(body.blood[body.face["forehead"]]) + np.median(body.blood[body.face["cheek"]]))
    m0, b0 = m + body.melanin * (1 - body.palms) + body.palms * palm_shift(m), body.blood + (b - blood0)
    lip = np.asarray(body.lip)
    m0, b0 = np.where(lip, m + np.log(0.6), m0), np.where(lip, np.log(0.05), b0)
    p = solve_points(table, plain + shift, np.ones(n), m0, b0, 0.0, np.array([0.45, 0.6, 0.3]), 0.02, hollow=0.0)[:, :3]
    pits, inward = _nostrils(body, x[:n], sky)
    inner = body.hidden | body.socket  # no picture shows these
    rim = np.asarray(fine.P @ (body.spread(body.socket * 1.0, np.ones(n), 1) * ~body.hidden))

    def colour(window: tuple, texels: int):
        """The whole of the colour at every texel of a window, natural log, tint out."""
        lay = Lay(fine, uv, window, texels)
        mm = lay.texel_mm(x, fine, uv)
        total, weight = np.zeros((len(lay.rc), 3), np.float32), np.zeros(len(lay.rc), np.float32)
        for v in range(len(seen.shots)):
            w_ = lay.at(B[v])
            i = np.flatnonzero(w_ > 1e-3)
            q = lay.B[i] @ seen.at[v]
            total[i] += w_[i, None] * (_at(lows[v][0], (q + 0.5) / lows[v][1] - 0.5) - lay.B[i] @ lit[v].astype(np.float32))
            weight[i] += w_[i]
        broad = total / np.maximum(weight, 1e-6)[:, None] - lay.at(still_fine)
        keep = np.clip(weight / 0.12, 0, 1) * lay.at(free) * np.clip(lay.at(np.asarray(fine.P @ (~body.hidden * 1.0))) * 2 - 1, 0, 1)
        broad = broad * keep[:, None] + lay.at(rest) * (1 - keep[:, None])
        detail, sure_ = fine_colour(lay, seen, W, lows, sheet, mm, log)
        sure_ = np.clip(sure_ * 1.5 - 0.5, 0, 1) * lay.at(np.asarray(fine.P @ (~inner * 1.0)))
        detail = detail * sure_[:, None] + (carried_on(lay, detail, sure_, mm) + made_up(lay, detail, sure_, mm)) * (1 - sure_[:, None])
        return lay, mm, broad + detail + shift, sure_

    if pores is not None:  # first, before all the maps it does not need are there as well
        lay = Lay(fine, uv, WINDOW, size)
        h, seen_there = relief(lay, seen, W, x, pores, lay.texel_mm(x, fine, uv), strength, log)
        del lay
    layers, extra = {}, {}
    prior = np.asarray(fine.P @ p, np.float32)
    for what, window, texels in (("body", (0.0, 0.0, 1.0), size), ("face", WINDOW, size)):
        lay, mm, want, sure_ = colour(window, texels)
        start = lay.picture(lay.at(prior), True)
        want_ = lay.picture(want, True)
        if what == "body":
            want_ = before_wandering(want_, mm)
        got = pigments(table, want_, np.ones((texels, texels), np.float32), start, (1.2, 0.60, 0.10))
        layers[what] = lay, mm, want_, got, sure_
        log(f"[skin] {what}: {texels} texels a side of {mm:.3f} mm, {100 * (sure_ > 0.5).mean():.0f}% of them from a picture ({time.monotonic() - t0:.0f}s)")

    out = HOME / name
    out.mkdir(parents=True, exist_ok=True)
    noise = np.random.default_rng(0)
    enc = lambda v, a: (v - a[0]) / (a[-1] - a[0]) * 255 + noise.random(v.shape) - 0.5
    byte = lambda *c_: np.clip(np.rint(np.dstack(c_)), 0, 255).astype(np.uint8)
    # What pigments leave over goes into two more numbers: how light the skin is, and how blue.
    lay, mm, want_, got, sure_ = layers["body"]
    of = lambda m_, b_: np.log(table(m_.ravel(), b_.ravel()).reshape(m_.shape + (3,)) + GLOSS).astype(np.float32)
    left = np.concatenate([want_[i : i + 512] - of(got[i : i + 512, :, 0], got[i : i + 512, :, 1]) for i in range(0, size, 512)])
    dark = lay.picture(lay.at(np.asarray(fine.P @ inward)), True)
    into = np.clip(1.4 * dark - 0.25, 0, 1)
    got[..., 0] += into * (np.log(0.2) - got[..., 0])  # dark red-brown: light that got in there hardly comes out again. Brown before red would leave an orange rim
    got[..., 1] += into * (np.log(0.15) - got[..., 1])
    wet = lay.picture(lay.at(rim), True)  # the rim of the lids is rosier than the skin around it, but as dark or light as its owner
    got[..., 0] += wet * (m + np.log(0.7) - got[..., 0])
    got[..., 1] += wet * (b + np.log(1.4) - got[..., 1])
    hid = lay.picture(lay.at(np.asarray(fine.P @ ((body.hidden & ~pits) * 1.0))), True)
    got[..., 0] += np.clip(hid * 2 - 1, 0, 1) * (np.minimum(m, np.log(0.01)) - got[..., 0])
    got[..., 1] += np.clip(hid * 2 - 1, 0, 1) * (np.log(0.07) - got[..., 1])
    quiet = (1 - np.clip(dark * 2, 0, 1)) * (1 - np.clip(hid * 2 - 1, 0, 1)) * (1 - wet)
    fair = 0.5 * (left[..., 0] + left[..., 1]) * quiet
    rosy = (left[..., 2] - fair) * quiet
    deep = -0.78 * np.clip(dark * 1.4 - 0.4, 0, 1)  # deeper in, darker than any pigment
    (out / "toned.npy").unlink(missing_ok=True)  # what skin_meter.py had added to the last one
    save_picture(byte(enc(got[..., 0], table.m), enc(got[..., 1], table.b), 128 + 255 * (fair + deep) / FAIR, 128 + 127 * np.clip(rosy / ROSY, -1, 1)), out / "pigment.webp", exact=True)
    log(f"[skin] left over by melanin and blood: light {100 * np.median(np.abs(fair)):.1f}%, blue {100 * np.median(np.abs(rosy)):.1f}%, red against green {100 * np.median(np.abs(left[..., 0] - left[..., 1])):.1f}%")
    # The face has only melanin and blood of its own at that size; how light and how blue it is, it reads from the body's map.
    flay, fmm, fwant, fgot, fsure = layers["face"]
    a, t, s_ = WINDOW
    r = s_ * size / size
    there = np.float32([[r, 0, a * size - 0.5 + r / 2], [0, r, t * size - 0.5 + r / 2]])
    crop = lambda im: cv2.warpAffine(im.astype(np.float32), there, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    base = np.dstack([crop(fair), crop(fair), crop(fair) + crop(rosy)])
    first = np.dstack([crop(got[..., 0]), crop(got[..., 1]), np.zeros((size, size), np.float32)])
    # A pore is dark in all colours alike, which no pigment is: that part comes out as light. It goes with the relief, and the page dims what leaves the skin there.
    high = lambda a, r: a - cv2.GaussianBlur(a, (0, 0), r / fmm)
    ask = fwant - base
    for turn in range(3):
        fgot = pigments(table, ask, np.ones((size, size), np.float32), first, (1.2, 0.60, 0.045))
        shade = high(fgot[..., 2], 2.5)
        shown = wander(np.concatenate([of(fgot[i : i + 512, :, 0], fgot[i : i + 512, :, 1]) for i in range(0, size, 512)]) + base, fmm) + shade[..., None]
        ask += high(fwant - shown, 5.0)
    clean = (flay.picture(fsure) > 0.8) & (crop(np.maximum(dark, wet)) < 0.05)
    log(f"[skin] the finest pattern of the face, red, green and blue: the page will show {np.round(100 * high(shown, 1.0)[clean].std(0) / high(fwant, 1.0)[clean].std(0)).astype(int).tolist()}% of what the pictures do, under a millimetre, and {np.round(100 * high(shown, 4.0)[clean].std(0) / high(fwant, 4.0)[clean].std(0)).astype(int).tolist()}% under four")
    fd, fh = crop(dark), crop(hid)
    still_dark = np.maximum.reduce([np.clip(2 * fd, 0, 1), np.clip(fh * 2 - 1, 0, 1), crop(wet)])
    for i in range(2):
        fgot[..., i] += still_dark * (crop(got[..., i]) - fgot[..., i])
    has, shine = np.zeros((size, size), np.float32), np.full((size, size), 0.5, np.float32)
    if pores is not None:
        has, shine, more = relief_files(h, seen_there, flay, body, x[:n], still_dark, shade * (1 - still_dark), out, log)
        extra |= more
    save_picture(byte(enc(fgot[..., 0], table.m), enc(fgot[..., 1], table.b), 255 * has, 255 * shine), out / "face.webp", exact=True)
    (out / "baked").mkdir(exist_ok=True)  # what is measured on the page and painted onto it later holds for one shape of the face only: onto_cast.py begins with these again
    for name in ("pigment.webp", "face.webp"):
        shutil.copy2(out / name, out / "baked" / name)

    # ---- what else the page asks of a skin
    thin = thin_parts(body, x[:n])
    worn = basewear.pattern(basewear.style_of(ws))[2][:n].astype(np.float64)
    thin[body.paint(worn, len(thin))[..., 0] > 0, :3] = (0, 0, 16)
    shut = body.spread(np.maximum((body.hidden & ~body.socket & ~pits) * 1.0, body.lip * np.clip((0.26 - sky) / 0.14, 0, 1)), np.ones(n), 1)
    thin[..., 2] = np.where(thin[..., 2] >= 15.95, 16 + np.round(np.clip(body.paint(shut, len(thin))[..., 0], 0, 1) * 20) / 20, thin[..., 2])
    (out / "thin.bin.gz").write_bytes(gzip.compress(thin.astype(np.float16).tobytes(), 9, mtime=0))
    mid = body.lip & (np.abs(x[:n, 0] - x[:n][body.lip, 0].mean()) < 0.004) & (sky < 0.3)
    above, below = mid & (np.asarray(skin.groups["upper_lip"]) > 0.5), mid & (np.asarray(skin.groups["lower_lip"]) > 0.5)
    meet = [int(np.flatnonzero(above)[x[:n][above, 1].argmin()]), int(np.flatnonzero(below)[x[:n][below, 1].argmax()])] if above.any() and below.any() else None
    sites = {n_: dict(zip(("L", "a", "b"), np.round(lab_of_rgb((np.exp(np.median((plain + shift)[f], 0)) - GLOSS) * own_ + GLOSS), 1).tolist())) for n_, f in
             {"forehead": body.face["forehead"], "cheek": body.face["cheek"], "upper arm": part[:, 3] > 0.8, "thigh": part[:, 6] > 0.8, "shin": part[:, 7] > 0.8, "lips": lip}.items()}
    rep = {"name": name, "source": f"{ws.name}/{tag}", "from": "character sheet", "melanin_pct": round(100 * float(np.exp(m)), 2), "blood_pct": round(100 * float(np.exp(b)), 2),
           "lip_melanin_pct": round(100 * float(np.exp(np.median(p[lip, 0]))), 2), "lip_blood_pct": round(100 * float(np.exp(np.median(p[lip, 1]))), 2), "own_colour": np.round(own_, 4).tolist(), "own_share_of_tint": round(share, 2),
           "exposure": round(float(np.exp(k)), 3), "misfit": round(misfit, 2), "colour_with_shine_D65": sites, "melanin_log_range": [float(table.m[0]), float(table.m[-1])], "blood_log_range": [float(table.b[0]), float(table.b[-1])],
           "size": size, "pigment": "pigment.webp", "thin": "thin.bin.gz", "thin_size": len(thin), "lips_meet": meet, "hair_range": 1.5, "base_underwear": basewear.style_of(ws), "face": "face.webp", "face_window": list(WINDOW),
           "face_mm_per_texel": round(fmm, 3), "lip_tint": [0.0, 0.0, 0.0], "fair_range": FAIR, "rosy_range": ROSY, "fine_pigment": 0.0, "relief": 1.0, "from_pictures_pct": round(100 * float((sure_ > 0.5).mean()), 1), "seconds": round(time.monotonic() - t0)} | extra
    (out / "skin.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep))
    return rep


def _normals(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    from ..sparse_multires import compute_vertex_normals

    return compute_vertex_normals(x, tris)


def _nostrils(body, x: np.ndarray, sky: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The two pits of the nose, and how far their dark reaches: the sculpt closes them after some millimetres, the real ones go on."""
    from scipy.spatial import cKDTree

    pits, inward = np.zeros(len(x), bool), np.zeros(len(x))
    for v, deep in body.nostrils(x):
        pits[v], inward[v] = True, 0.4 + 0.6 * deep
    if pits.any():
        beside = np.clip((0.006 - cKDTree(x[pits]).query(x)[0]) / 0.003, 0, 1) * ~pits * ~np.asarray(body.lip)
        inward = body.spread(np.maximum(inward, beside * np.clip((0.5 - sky) / 0.35, 0, 1) * 0.45), np.ones(len(x)), 1)
    return pits, inward


RELIEF = 12.0  # mm from crest to crest: what is broader is the sculpt's


def level(d: np.ndarray, on: np.ndarray, far: float) -> np.ndarray:
    """Slopes without what they have in common over `far` pixels and more, asking only where `on` is. The two normals that are compared always differ by some tilt. Summed up, a tilt of three degrees made a groove of
    0.06 mm wherever the layout changes its scale: two down the forehead and one beside each temple, on everybody in the same places."""
    soft = lambda a: cv2.GaussianBlur(a, (0, 0), far).reshape(on.shape + (-1,))
    return ((d - soft(d * on[..., None]) / np.maximum(soft(on), 1e-3)) * on[..., None]).astype(np.float32)


def relief(lay: Lay, seen: Seen, W: np.ndarray, x: np.ndarray, weights: Path, texel: float, strength: float, log=print) -> tuple[np.ndarray, np.ndarray]:
    """Pores and fine lines as a height in mm, read by a network that has learned from a scanned face what relief looks like and what is only colour (skin_reader.py).

    Every place takes its relief from the same picture as its colour, so that a pore is dark where it is deep. Returns the height at every texel and how surely a picture shows it."""
    from .skin_reader import read

    size = lay.size
    X = lay.picture(lay.at(x * 1000), True)
    along = np.gradient(X, axis=1), np.gradient(X, axis=0)  # mm of skin from texel to texel, to the right and down
    G, sure = np.zeros((size, size, 2), np.float32), np.zeros((size, size), np.float32)
    for v, s in enumerate(seen.shots):
        w = lay.at(W[v])
        i = np.flatnonzero(w > 0.004)
        if s.fine is None or not s.head or len(i) < 2000:
            continue
        rgb = np.asarray(picture(s.fine))
        f = seen_field(seen, v)
        k = np.array([rgb.shape[1] / f["w"], rgb.shape[0] / f["h"]])
        mm = s.mm / float(np.sqrt(k.prod()))
        from ..normal_depth import decode_normal_map

        q = (lay.B[i] @ seen.fine_at[v] + 0.5) * k - 0.5
        box = around(q, 8.0 / mm, rgb.shape)
        plain = decode_normal_map(np.asarray(Image.open(seen.masks / f"{s.key}_normal.png").convert("RGB")), blur_sigma=0.0).astype(np.float32)
        plain *= _mask(seen.masks / f"{s.key}_mask.png")[..., None]
        d = read(weights, rgb[box], cv2.resize(plain, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)[box], mm)
        d = np.nan_to_num(d.astype(np.float32), copy=False)
        r = 0.42 * np.sqrt(max((texel / mm) ** 2 - 1, 0))
        on = cv2.resize(_mask(seen.masks / f"{s.key}_mask.png").astype(np.float32), rgb.shape[1::-1])[box] * (1 - seen.hair.of(v, rgb, mm)[box].astype(np.float32) / 255)
        d = level(d, on, RELIEF / 5.3 / mm)
        d = cv2.GaussianBlur(d, (0, 0), r) if r > 0.3 else d
        got = _at(d, q - np.float32([box[1].start, box[0].start]), cv2.INTER_CUBIC)
        R = lay.B[i] @ seen.turn[v].reshape(len(x), 9)
        rc = lay.rc[i]
        for a in range(2):
            T = np.einsum("nij,nj->ni", R.reshape(-1, 3, 3), along[a][rc[:, 0], rc[:, 1]])
            G[rc[:, 0], rc[:, 1], a] -= w[i] * (got * T).sum(1)
        sure[rc[:, 0], rc[:, 1]] += w[i]
        log(f"[skin]   {s.key}: relief read at {mm:.3f} mm a pixel")
    sure = np.clip(sure, 0, 1)
    # From slopes to heights, without anything broader than some millimetres: that is the sculpt's.
    G *= np.clip(cv2.GaussianBlur(cv2.erode(sure, np.ones((9, 9), np.uint8)), (0, 0), 3) * 1.5 - 0.5, 0, 1)[..., None]
    ku, kv = np.meshgrid(2 * np.pi * np.fft.rfftfreq(size), 2 * np.pi * np.fft.fftfreq(size))
    gu, gv = np.fft.rfft2(G[..., 0]), np.fft.rfft2(G[..., 1])
    H = -1j * (np.sin(ku) * gu + np.sin(kv) * gv) / (np.sin(ku) ** 2 + np.sin(kv) ** 2 + (2 * np.pi * texel / RELIEF) ** 2)
    H *= (np.abs(ku) < 3.0) & (np.abs(kv) < 3.0)
    h = np.fft.irfft2(H, s=(size, size)).astype(np.float32) * strength
    on = sure > 0.9
    log(f"[skin] relief of the head: {1000 * np.std(h[on]):.0f} thousandths of a mm on the whole, slopes {np.sqrt(np.mean(G[on] ** 2)) / texel * strength:.3f}, {100 * on.mean():.0f}% of its window")
    return h, sure


DEEP = (0.12, 0.48)  # mm that the whole scale of the relief stands for, to either side: at least, and at most. Skin needs the first, lips and the folds beside them two or three times as much
IN_LIGHT = 0.25  # how much of the shade that such a relief would throw on stone shows on skin: light wanders under it for half a millimetre (blue) to three (red) and fills what is narrower. The shine follows all of it


SHADE = 0.006  # of the light, natural log, that a hundredth of a mm in the second colour of relief.webp stands for (face_shade)


def relief_files(h: np.ndarray, sure: np.ndarray, lay: Lay, body, x: np.ndarray, still: np.ndarray, shade: np.ndarray, out: Path, log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    from .skin import GLOSS_RANGE, gloss_of, save_picture

    size = lay.size
    has = np.clip(cv2.GaussianBlur(cv2.erode(sure, np.ones((13, 13), np.uint8)), (0, 0), 4) * 1.6 - 0.6, 0, 1) * (1 - still)
    h = h * has
    reach = round(float(np.clip(1.02 * np.quantile(np.abs(h[has > 0.5]), 0.9995), *DEEP)), 4) if (has > 0.5).any() else DEEP[0]
    deep = np.clip(h, -reach, reach)
    log(f"[skin] the relief reaches {1000 * reach:.0f} thousandths of a mm, {100 * float((np.abs(h) > reach).mean()):.2f}% of it goes beyond")
    byte = lambda v, grain=0.0: np.clip(np.rint(128 + v * 127 + grain), 0, 255).astype(np.uint8)
    noise = np.random.default_rng(1).random(h.shape, np.float32) - 0.5
    # A height in two colours: whole steps in the first, what is left of a step in the third. Either alone may be averaged with its neighbours, so their sum may be too. Finer than a sixteenth of a step is only noise, which no file can pack.
    whole = np.clip(np.rint(128 + deep / reach * 127), 0, 255)
    save_picture(np.dstack([whole.astype(np.uint8), byte(shade / SHADE / (100 * DEEP[0]), noise), byte(np.rint((128 + deep / reach * 127 - whole) * 16) / 8)]), out / "relief.webp", exact=True)
    log(f"[skin] shade of pores on the face: {100 * np.std(shade[has > 0.9]):.2f}% of the light")
    gloss = gloss_of(body, x, {"colour": np.zeros((512, 512, 1), np.float32)}, deep, has, log)
    save_picture(gloss, out / "face_gloss.webp", exact=True)
    shine = cv2.resize(gloss[..., 1], (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return has, shine, {"face_gloss": "face_gloss.webp", "face_gloss_range": list(GLOSS_RANGE), "face_relief": "relief.webp", "face_relief_size": size, "face_light": True, "face_shade": SHADE, "relief_range_mm": reach, "relief_in_two": True, "shade_range_mm": DEEP[0], "relief_in_light": IN_LIGHT}


def notes_of(name: str, other: str) -> None:
    """Gives a fresh bake what the steps after it had found for another skin of the same person, so that both can be looked at side by side."""
    from .skin import HOME, save_picture

    new, old = (json.loads((HOME / k / "skin.json").read_text()) for k in (name, other))
    white = np.array(old.get("white", [1.0, 1.0, 1.0]))
    new["own_colour"], new["white"] = np.round(np.array(new["own_colour"]) * white, 4).tolist(), white.tolist()
    new |= {k: old[k] for k in ("shine", "shine_by_place", "face_shade") if k in old}
    mine, theirs = (np.asarray(Image.open(HOME / k / about["face"]).convert("RGBA")).copy() for k, about in ((name, new), (other, old)))
    if mine.shape == theirs.shape:
        mine[..., 3] = theirs[..., 3]
        save_picture(mine, HOME / name / new["face"], exact=True)
    (HOME / name / "skin.json").write_text(json.dumps(new, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", type=Path, required=True, help="the folder of sheet 1: order_body.json, body.png, maps/body")
    ap.add_argument("--grown", type=Path, help="the folder of sheet 6: <view>.png, each drawn once more and larger; without it <run>/skin")
    ap.add_argument("--as", dest="name", required=True, help="the name of the skin on the page")
    ap.add_argument("--like", help="for a trial beside a finished skin: white, shine and own colour as the later steps had found them for this one")
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--pores", type=Path, default=WEIGHTS, help="weights of the network that reads relief from the pictures, see skin_reader.py")
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()
    bake(a.workspace.resolve(), a.tag, a.run.resolve(), a.name, grown=a.grown and a.grown.resolve(), size=a.size, pores=a.pores, strength=a.strength, log=lambda t: print(t, flush=True))
    if a.like:
        notes_of(a.name, a.like)


if __name__ == "__main__":
    main()
