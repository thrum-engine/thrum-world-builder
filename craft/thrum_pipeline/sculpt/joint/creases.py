"""The skin of hands and feet as relief: the lines over the joints, the net on the back of the hand, the lines of the palm, the folds between them, all from the sharp close-ups.

    python -m thrum_pipeline.sculpt.joint.creases workspace/joint/ciara2 --tag v8 [--wear]

In `run.py` this comes after the nails and before the detail. Two things are read from each picture, freed of what the sculpt has already:

    lines   the photograph shows them dark. Only what runs on for some millimetres counts, so neither freckles nor pores nor shade
    folds   the soft hills between them, from the normal model once more, with only six centimetres of skin in its view. With twelve it hardly sees them

Every place takes both from one picture, the one that sees it best, with a narrow seam to the next: two pictures of one hand never show quite the same lines.

What the points of the fine skin can carry goes into them. The rest, down to about 0.15 mm, is kept as maps of heights in mm for whoever draws the skin; `actor.py` puts it into the
normal map with `finer`. Writes creases_rest.npy, free_after_creases.npy and creases.npz: `arms` and `legs`, the finer heights in the windows of wrap_arms.npz and wrap_legs.npz, and
`arms_owner` and `legs_owner`, which of the pictures `names` each place comes from (255: none); for the skin's colour `arms_lines` and `legs_lines`, how dark the lines are
(`lines_dark`), and (`between_toes`) `legs_hidden`, where no photograph can be believed, and `legs_dark`, the bottoms of the folds between the toes.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import fft, sparse
from scipy.spatial import cKDTree

from .clefts import apart, bottoms_of, far_from_ends, soft_folds, two_walls
from .ears import Cameras, _np_normals, _raster, _unit, ramp
from .model import Skin
from .texture import atlas, fine_uv, to_linear

MM = 1000.0
PARTS = ("left_hand", "right_hand", "left_foot", "right_foot")
SIZE = 2048  # a picture's creases are kept at this many pixels a side: about 0.12 mm each
VIEW = 60.0  # mm of skin in view of the normal model. With 120 it hardly sees a crease, with 30 it sees noise
BROAD = 4.0  # mm: what is broader than this blur the sculpt has from `refine`
FOLD = 2.4  # mm: folds much broader than this times 2 pi are left alone
STEEP = 1.0  # no wall of a fold is steeper than this
DEEP = 0.5  # mm of depth for a line that is darker than the skin beside it by one unit of natural log
LONG, REACH = 1.8, 1.1  # mm: a dark line is at least so long, a dot is not; and no line is wider than twice the second
NARROW = 0.6  # mm: a line has a bottom narrower than twice this, the shade beside a finger has none
DARK = 0.8  # mm from the bottom of a fold between two toes at which it is a third as dark as there: as wide as in the photographs
SEAM = 1.5  # mm, the blur with which one picture takes over from the next
WINDOWS = {"arms": (0.5, 0.0, 0.5), "legs": (0.5, 0.5, 0.5)}  # as in `wrap_limbs.py`: left, top and side in the body's layout
EDGE = {"hand": 0.45, "foot": 0.95}  # mm, the blur that leaves what the points of the fine skin can carry


def read_creases(ws: Path, wide: dict[str, float], log=print) -> dict[str, np.ndarray]:
    """The normals of close-ups once more, from small pieces in which the normal model sees creases large; and coverage. Kept beside the other maps.
    `wide`: by name, how many mm each of them shows from side to side."""
    from .estimate import Sapiens, add_crop
    from .maps import extract_part
    from .refine import listing

    listed, folder, net, out = listing(ws), ws / "maps" / "creases", None, {}
    folder.mkdir(exist_ok=True)
    for name, mm in wide.items():
        e, where = listed[name], folder / f"{name}.npz"
        whole = Path(e["from"].replace("_half.png", ".png"))
        file = whole if whole.is_file() else Path(e["from"])
        stamp = f"{file}:{file.stat().st_size}:{VIEW}:{mm:.0f}"
        if where.is_file():
            z = np.load(where)
            if str(z["stamp"]) == stamp:
                out[name] = z["map"].astype(np.float32)
                continue
        if net is None:
            net = Sapiens("normal", "1b")
        rgb = np.asarray(Image.open(file).convert("RGB"))
        h = len(rgb)
        mask = cv2.resize(extract_part(cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)).astype(np.uint8), (h, h), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(mask)
        c = VIEW / mm * h
        spots = lambda a, b, n: np.linspace(a, max(a, b - n), max(1, int(np.ceil((b - a - n) / (0.5 * n))) + 1))
        acc, wsum, count = np.zeros((h, h, 3), np.float32), np.zeros((h, h), np.float32), 0
        for y in spots(ys.min() - 0.3 * c, ys.max() + 0.3 * c, c):
            for x in spots(xs.min() - 0.25 * c, xs.max() + 0.25 * c, 0.75 * c):
                if mask[max(0, int(y)) : int(y + c), max(0, int(x)) : int(x + 0.75 * c)].mean() > 0.10:
                    add_crop(acc, wsum, *net.crop(rgb, float(x), float(y), float(c)))
                    count += 1
        n = cv2.resize(acc / np.maximum(wsum, 1e-3)[..., None], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        on = cv2.resize(mask.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        out[name] = np.dstack([n * (on > 0)[..., None], on]).astype(np.float32)
        np.savez_compressed(where, map=out[name].astype(np.float16), stamp=stamp)
        log(f"[creases] normals of {name} from {count} pieces")
    if net is not None:
        net.close()
    return out


class Picture:
    """One close-up: where the points of the skin lie in it (mm from its middle), how well each is seen, and the relief it shows and the sculpt lacks."""

    def __init__(self, key: str, entry: dict, bend: list | None, cams: Cameras, W, x: np.ndarray, T: np.ndarray, normals: np.ndarray, still: np.ndarray) -> None:
        self.key, view = key, entry["view"]
        whole = Path(entry["from"].replace("_half.png", ".png"))
        self.file = whole if whole.is_file() else Path(entry["from"])
        ppm, (x0, y0, side) = float(cams.of[view][3][3]), (float(v) for v in entry["box"])
        self.wide = side / ppm * MM
        self.half, self.px = self.wide / 2, len(normals)
        P, p, D, z, R = cams.maps(view, W, x)
        self.q = (np.einsum("nij,nj->ni", P, x) + p + 0.5 - [x0, y0]) / ppm * MM - self.half
        near, self.n = (np.einsum("ni,ni->n", D, x) + z) * MM, np.einsum("nij,nj->ni", R, _np_normals(x, T))
        k = int(round(np.sqrt(len(bend[0])))) if bend else 2
        coarse = torch.as_tensor(np.asarray(bend, np.float32).reshape(1, 2, k, k)) if bend else torch.zeros(1, 2, 2, 2)
        self.bend = torch.nn.functional.interpolate(coarse, (64, 64), mode="bicubic" if bend else "bilinear", align_corners=True)
        self.near = near
        self._draw(near, T, normals, still)

    def pixel(self, q: np.ndarray, px: int) -> np.ndarray:
        return (q + self.half) / self.wide * px - 0.5

    def shown(self, q: np.ndarray) -> np.ndarray:
        """Where in the photograph lies what the sculpt has at `q`."""
        g = torch.as_tensor((q / self.half).astype(np.float32))[None, None]
        return q + torch.nn.functional.grid_sample(self.bend, g, align_corners=True, padding_mode="border")[0, :, 0].T.numpy()

    def _draw(self, near: np.ndarray, T: np.ndarray, normals: np.ndarray, still: np.ndarray) -> None:
        px, coarse = self.px, self.px // 2
        q = self.pixel(self.q, coarse)
        inside = (np.abs(self.q) < self.half * 1.02).all(1)
        away = (lambda a, b, c: (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]) >= 0)(q[T[:, 0]], q[T[:, 1]], q[T[:, 2]])
        tid, bary, front = _raster(q, near, T, (coarse, coarse), inside[T].all(1) & ~away)
        hit, rho = tid >= 0, self.wide / coarse
        N, free = np.zeros((coarse * coarse, 3), np.float32), np.zeros(coarse * coarse, np.float32)
        N[hit] = np.einsum("nk,nkj->nj", bary[hit], self.n[T[tid[hit]]])
        free[hit] = np.einsum("nk,nk->n", bary[hit], 1 - still[T[tid[hit]]])
        N, free, front = N.reshape(coarse, coarse, 3), free.reshape(coarse, coarse), np.where(np.isfinite(front), front, -1e4).reshape(coarse, coarse).astype(np.float32)
        # What one finger hides of the next begins a little before the edge at which it does.
        jump = (cv2.dilate(front, np.ones((3, 3))) - cv2.erode(front, np.ones((3, 3)))) > 1.6
        clear = cv2.distanceTransform((~jump).astype(np.uint8), cv2.DIST_L2, 5) * rho
        up = lambda a: cv2.resize(a, (px, px), interpolation=cv2.INTER_LINEAR)
        S, know = up(N), up(free * ramp(0.6, 1.8, clear).astype(np.float32) * hit.reshape(coarse, coarse))
        S /= np.maximum(np.linalg.norm(S, axis=2, keepdims=True), 1e-6)
        g = (np.arange(px) + 0.5) * self.wide / px - self.half
        at = self.pixel(self.shown(np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)), px).astype(np.float32).reshape(px, px, 2)
        cover = cv2.erode((normals[..., 3] > 0.99).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
        inner = np.clip(cv2.distanceTransform(cover.astype(np.uint8), cv2.DIST_L2, 5) * self.wide / px / 1.2 - 0.3, 0, 1).astype(np.float32)
        M = cv2.remap(normals[..., :3], at[..., 0], at[..., 1], cv2.INTER_CUBIC)
        # Where the photograph's own skin turns away, a finger ends there, whatever the sculpt has: its rim is no crease.
        r = int(round(1.2 * px / self.wide))
        turned = cv2.erode(cv2.GaussianBlur(M[..., 2], (0, 0), 0.25 * px / self.wide), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        know = know * cv2.remap(inner, at[..., 0], at[..., 1], cv2.INTER_LINEAR) * ramp(0.30, 0.50, S[..., 2]).astype(np.float32) * ramp(0.35, 0.60, turned).astype(np.float32)
        # And where its skin faces elsewhere than the sculpt's, it shows another place, say the web beyond the edge of a toe: what is dark there is no crease of this one.
        broad = lambda n: cv2.GaussianBlur(n, (0, 0), 1.5 * px / self.wide)
        a, b = broad(M), broad(S)
        know = know * ramp(np.cos(np.radians(50)), np.cos(np.radians(28)), (a * b).sum(2) / np.maximum(np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2), 1e-6)).astype(np.float32)
        slopes = lambda n: n[..., :2] / np.maximum(n[..., 2:], 0.25) * np.float32([-1, 1])  # of nearness, along columns and rows
        self.front, self.know, self.at, self.slopes, self.square = front, know, at, slopes(M) - slopes(S), np.clip(S[..., 2], 0, 1)
        self.rim = np.clip((cv2.distanceTransform(cover.astype(np.uint8), cv2.DIST_L2, 5) * rho / 2 - 1.5) / 5, 0, 1).astype(np.float32)

    def relief(self) -> tuple[np.ndarray, np.ndarray]:
        """Two pictures of heights along the skin's normal in mm: the lines of the skin, which the photograph shows dark, and the folds between them, from the normal model."""
        rho = self.wide / self.px
        rgb = cv2.resize(np.asarray(Image.open(self.file).convert("RGB")), (self.px, self.px), interpolation=cv2.INTER_AREA)
        dark, gap = dark_lines(rgb, rho)
        look = lambda a: cv2.remap(a, self.at[..., 0], self.at[..., 1], cv2.INTER_LINEAR)
        know, dark = self.know * (1 - look(gap)), look(dark)
        dark = dark * _across_rim(dark, self.know, rho)
        soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / rho)
        d = self.slopes - soft(self.slopes * know[..., None], BROAD) / np.maximum(soft(know, BROAD), 0.02)[..., None]
        steep = np.maximum(np.linalg.norm(d, axis=2), 1e-6)
        d = d * (np.tanh(steep / STEEP) * STEEP / steep * know)[..., None]
        return -DEEP * dark * know, _heights(d, rho, FOLD) * self.square * know

    def seen(self) -> np.ndarray:
        """How well each point is seen, 0 to 1: square on, clear of edges and not hidden."""
        c = len(self.front)
        i = np.rint(self.pixel(self.q, c)).astype(int)
        ok = ((i >= 1) & (i < c - 1)).all(1) & (self.n[:, 2] > 0.2)
        out = np.zeros(len(self.q))
        k = np.flatnonzero(ok)
        k = k[self.near[k] > self.front[i[k, 1], i[k, 0]] - 1.2]
        at = self.pixel(self.q[k], self.px)
        out[k] = np.clip((self.n[k, 2] - 0.15) / 0.85, 0, 1) * at_points(self.know, at) * (0.1 + 0.9 * at_points(self.rim, self.pixel(self.shown(self.q[k]), self.px)))
        return out


def dark_lines(rgb: np.ndarray, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """How much darker than the skin beside them the lines of a photograph are, in natural log: only what runs on for `LONG` mm and is narrower than `REACH` mm twice, so neither
    freckles nor shade. And where a gap between two fingers is, 0 to 1."""
    soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / rho)
    y = soft((np.log(np.maximum(to_linear(rgb.astype(np.float64)), 1e-3)) @ [0.25, 0.60, 0.15]).astype(np.float32), 0.09)
    n = int(round(LONG / rho)) | 1
    lines, c = None, n // 2
    for a in np.radians(np.arange(0, 180, 15)):  # dark dots are filled by a short stroke of any direction, dark lines are not by one that lies along them
        k, d = np.zeros((n, n), np.uint8), np.array([np.cos(a), np.sin(a)]) * c
        cv2.line(k, tuple(int(round(v)) for v in c - d), tuple(int(round(v)) for v in c + d), 1)
        q = cv2.morphologyEx(y, cv2.MORPH_CLOSE, k)
        lines = q if lines is None else np.minimum(lines, q)
    r = int(round(REACH / rho))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    beside = soft(cv2.erode(cv2.dilate(soft(lines, 0.25), disk), disk), 0.5)
    of_lines, all_ = np.maximum(beside - lines, 0), np.maximum(beside - y, 0)
    dark = all_ * np.clip(soft(of_lines, 0.15) / np.maximum(soft(all_, 0.15), 1e-3), 0, 1)
    k = int(round(NARROW / rho))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
    bottom = dark - np.minimum(cv2.dilate(cv2.erode(dark, k), k), dark)
    dark = dark * ramp(0.25, 0.60, soft(bottom, 0.4) / np.maximum(soft(dark, 0.4), 1e-3)).astype(np.float32)
    gap = cv2.dilate((soft(dark, 0.15) > 0.95).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r + 1, r + 1))).astype(np.float32)
    return np.minimum(dark, 1.0), np.clip(soft(gap, 0.3) * 1.5, 0, 1)


def _across_rim(dark: np.ndarray, know: np.ndarray, rho: float) -> np.ndarray:
    """0 where a dark line runs along the rim of what a picture shows of a finger, a few mm from it: that is the shade of its turning away. Creases run across fingers."""
    soft = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / rho)
    slope = lambda a: (cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1))
    off = cv2.distanceTransform((know > 0.05).astype(np.uint8), cv2.DIST_L2, 5) * rho
    (gx, gy), (x, y) = slope(soft(off, 0.6)), slope(soft(dark, 0.15))
    xx, xy, yy = (soft(v, 0.6) for v in (x * x, x * y, y * y))
    along = (gx * gx * xx + 2 * gx * gy * xy + gy * gy * yy) / np.maximum((gx * gx + gy * gy) * (xx + yy), 1e-12)
    return 1 - ramp(0.60, 0.85, along).astype(np.float32) * (1 - ramp(3.0, 7.0, off)).astype(np.float32)


def _heights(d: np.ndarray, rho: float, broad: float) -> np.ndarray:
    """The heights (mm) whose slopes along columns and rows come closest to `d`, without anything much broader than `broad`."""
    n = fft.next_fast_len(len(d) + int(6 * broad / rho), real=True)
    kx, ky = 2 * np.pi * fft.rfftfreq(n, rho).astype(np.float32), 2 * np.pi * fft.fftfreq(n, rho).astype(np.float32)[:, None]
    a, b = (fft.rfft2(d[..., i], (n, n), workers=2) for i in (0, 1))
    return fft.irfft2(-1j * (kx * a + ky * b) / (kx**2 + ky**2 + 1 / broad**2), (n, n), workers=2)[: len(d), : len(d)].astype(np.float32)


def at_points(a: np.ndarray, p: np.ndarray) -> np.ndarray:
    n = 30000
    pad = -len(p) % n
    g = np.vstack([p, np.zeros((pad, 2))]).astype(np.float32).reshape(-1, n, 2)
    return cv2.remap(a, g, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, *a.shape[2:])[: len(p)]


def limb(skin: Skin, fine, part: str) -> tuple[np.ndarray, np.ndarray]:
    """The fine points of one hand with its wrist, or of one foot with its ankle, and how far each belongs to it: 0 where the arm or the leg begins, 1 a little farther on."""
    side, kind = part.split("_")
    bones = [i for n, i in skin.joint.items() if n.startswith(f"{side}_hand" if kind == "hand" else f"{side}_foot") or (kind == "foot" and n.startswith(f"{side}_toe"))]
    near = (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), bones)).sum(1)
    share = fine.P @ near.astype(float)
    ids = np.flatnonzero(share > 0.02)
    return ids, ramp(0.02, 0.15, share[ids])


class Sheet:
    """Which place of the skin each texel of a part shows, in one of `WINDOWS`."""

    def __init__(self, fine, uv: np.ndarray, ids: np.ndarray, window: tuple, size: int) -> None:
        mine = np.zeros(fine.P.shape[0], bool)
        mine[ids] = True
        mine = mine[fine.quads].all(1)
        left, top, side = window
        at = np.stack([(uv[mine][..., 0] - left) / side, 1 - ((1 - uv[mine][..., 1]) - top) / side], -1)
        self.size, quads = size, fine.quads[mine]
        self.rc, q, w = atlas(quads, at, size)
        self.corner, self.w = quads[q], w.astype(np.float32)

    def lerp(self, a: np.ndarray) -> np.ndarray:
        return sum(self.w[:, k].reshape(-1, *[1] * (a.ndim - 1)) * a[self.corner[:, k]] for k in range(4)).astype(np.float32)

    def half(self, v: np.ndarray) -> np.ndarray:
        """`v` as a map of half the size. At a border only what is there counts, and it goes on for some texels beyond, so that nothing runs in from outside."""
        lo, n = self.rc.min(0) // 2 * 2 - 16, self.size
        lo = np.maximum(lo, 0)
        hi = np.minimum(-(-(self.rc.max(0) + 1) // 2) * 2 + 16, n)
        a, w = np.zeros(hi - lo, np.float32), np.zeros(hi - lo, np.float32)
        a[self.rc[:, 0] - lo[0], self.rc[:, 1] - lo[1]], w[self.rc[:, 0] - lo[0], self.rc[:, 1] - lo[1]] = v, 1
        a, w = (cv2.resize(b, ((hi - lo)[1] // 2, (hi - lo)[0] // 2), interpolation=cv2.INTER_AREA) for b in (a, w))
        on = w > 0
        a[on] /= w[on]
        _, label = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        value = np.zeros(label.max() + 1, np.float32)
        value[label[on]] = a[on]
        out = np.zeros((n // 2, n // 2), np.float32)
        far = cv2.distanceTransform((~on).astype(np.uint8), cv2.DIST_L2, 5)
        out[lo[0] // 2 : hi[0] // 2, lo[1] // 2 : hi[1] // 2] = np.where(far < 7, value[label], 0)
        return out


def creases(ws: Path, tag: str, skin: Skin, fine, x: np.ndarray, *, nails: Path | None = None, parts=PARTS, size: int = 4096, log=print) -> tuple[np.ndarray, dict]:
    """The resting points (m) with the folds and lines of hands and feet, and what is finer than the points can carry, as maps in mm. Nothing else moves."""
    from .refine import listing

    t0, ws = time.monotonic(), Path(ws)
    cams, listed, uv = Cameras(ws, tag, skin), listing(ws), fine_uv(skin, fine)
    told = ws / tag / "refined_rest.json"
    bends = json.loads(told.read_text()) if told.is_file() else {}
    still, bottoms, stay = np.zeros(len(x)), None, [np.zeros(0, int)]
    if nails and Path(nails).is_file():
        z = np.load(nails)
        for i in range(len(z["name"])):
            still[z[f"{i}_under"]] = 1
            stay.append(z[f"{i}_round"])
        if "folds" in z.files and len(z["folds"]):  # between the toes no picture shows any skin
            stay.append(z["folds"])
            line = bottoms_of(x, z["folds"])[0]
            bottoms, inner = cKDTree(line), far_from_ends(line)
            still = np.maximum(still, 1 - ramp(1.5, 5.0, bottoms.query(x * MM, distance_upper_bound=6)[0].clip(max=6)))
    near = sparse.csr_matrix((np.ones(2 * len(fine.i)), (np.r_[fine.i, fine.j], np.r_[fine.j, fine.i])), (len(x), len(x)))
    near = sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    out, kept = x.copy(), {k + what: np.zeros((size, size), np.float32) for k in WINDOWS for what in ("", "_lines")} | {f"{k}_owner": np.full((size // 4, size // 4), 255, np.uint8) for k in WINDOWS} | {k: np.zeros((size // 2, size // 2), np.float32) for k in ("legs_dark", "legs_hidden")}
    names = []
    for part in parts:
        keys = [k for k, e in listed.items() if e["part"] == part]
        if not keys:
            continue
        kind, window = part.split("_")[1], "arms" if part.endswith("hand") else "legs"
        maps = read_creases(ws, {k: float(listed[k]["box"][2]) / float(cams.of[listed[k]["view"]][3][3]) * MM for k in keys}, log)
        ids, within = limb(skin, fine, part)
        local = np.full(len(x), -1)
        local[ids] = np.arange(len(ids))
        T = local[fine.tris]
        T, W, A = T[(T >= 0).all(1)], fine.P[ids], near[ids][:, ids]
        smooth = lambda a, n: a if n == 0 else smooth(0.5 * a + 0.5 * (A @ a), n - 1)
        edge = float(np.median(np.linalg.norm(x[ids[T[:, 0]]] - x[ids[T[:, 1]]], axis=1))) * MM
        rounds = lambda mm: int(np.ceil(2 * (mm / edge) ** 2))
        quiet = smooth(still[ids], 1)
        sheet, pictures = Sheet(fine, uv, ids, WINDOWS[window], 2 * size), []  # twice as fine, so that a line has no steps
        for k in keys:
            q = Picture(k, listed[k], bends.get(k, {}).get("bend"), cams, W, x[ids], T, maps.pop(k), quiet)
            pictures.append(q)
        score = np.stack([smooth(q.seen(), rounds(2.5)) for q in pictures])
        # One picture for each place, the one that sees it best, and a narrow seam between two.
        owner = score.argmax(0)
        shown = smooth(np.clip(score.max(0) / 0.08, 0, 1), rounds(2 * SEAM)) ** 2  # and where none sees it well, the lines fade out
        share = np.stack([smooth((owner == i).astype(float), rounds(SEAM)) for i in range(len(pictures))]) * within * shown
        coarse, lines, folds = np.zeros(len(ids)), np.zeros(len(sheet.rc), np.float32), np.zeros(len(sheet.rc), np.float32)
        whole = np.zeros((len(x), len(pictures)), np.float32)
        whole[ids] = share.T
        texel = sheet.lerp(whole)
        for i, q in enumerate(pictures):
            if share[i].max() < 0.02:
                continue
            line, fold = q.relief()
            rho = q.wide / q.px
            broad = cv2.GaussianBlur(line + fold, (0, 0), EDGE[kind] / rho)
            coarse += share[i] * at_points(broad, q.pixel(q.q, q.px))
            t = np.flatnonzero(texel[:, i] > 0.01)
            place = np.zeros((len(x), 2))
            place[ids] = q.q
            at = q.pixel(sum(sheet.w[t, c][:, None] * place[sheet.corner[t, c]] for c in range(4)), q.px)
            lines[t] += texel[t, i] * at_points(line, at)
            folds[t] += texel[t, i] * at_points(fold, at)
        n = _np_normals(out, fine.tris)[ids]
        # Lines lie below the skin, folds above it: together they may not make a finger thinner or thicker.
        level = smooth(coarse, rounds(9.0))
        coarse = (coarse - level) * (1 - quiet)
        out[ids] += n * (coarse / MM)[:, None]
        whole = np.zeros(len(x))
        whole[ids] = coarse + level * (1 - quiet)
        rest = lines + folds - sheet.lerp(whole)
        kept[window] += sheet.half(rest)
        kept[f"{window}_lines"] += sheet.half(-lines / DEEP)
        o = np.full(len(x), 255)
        o[ids] = np.where(share.max(0) > 0.05, owner + len(names), 255)
        kept[f"{window}_owner"][sheet.rc[:, 0] // 8, sheet.rc[:, 1] // 8] = o[sheet.corner[:, 0]]
        names += keys
        if bottoms is not None and part.endswith("foot"):  # for the skin's colour, see `between_toes`
            far, i = bottoms.query(sheet.lerp(x) * MM, distance_upper_bound=4)
            dark = np.where(np.isfinite(far), np.exp(-((np.minimum(far, 4) / DARK) ** 2)) * np.append(ramp(0, 6, inner), 0)[i], 0)
            open_ = np.zeros(len(x))
            open_[ids] = 1 - smooth(ramp(5, 8, bottoms.query(x[ids] * MM, distance_upper_bound=9)[0].clip(max=9)) * ramp(2.5, 5.5, _next_skin(x[ids] * MM, n)), rounds(1.0))
            for name, v in (("legs_dark", dark), ("legs_hidden", sheet.lerp(open_))):
                kept[name] += cv2.resize(sheet.half(v.astype(np.float32)), (size // 2, size // 2), interpolation=cv2.INTER_AREA)
        fine.free[ids] = np.where(share.sum(0) > 0.05, 0, fine.free[ids])
        log(f"[creases] {part}: {len(keys)} pictures, {100 * float((share.max(0) > 0.5).mean()):.0f}% of the skin shown; moved it {np.abs(coarse).max():.2f} mm at most, {coarse.std():.3f} mm on average; finer: {rest.std():.3f} mm on average, deepest {-rest.min():.2f} mm ({time.monotonic() - t0:.0f}s)")
    return apart(skin, fine, out, np.unique(np.concatenate(stay))), kept | {"names": np.array(names)}


def softened(folder: Path, fine, x: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The normals `n` of the lighter mesh that is animated, the first points of the fine skin `x` (m), without teeth along the folds between the toes, if this character has any."""
    z = np.load(folder / "nails.npz") if (folder / "nails.npz").is_file() else {}
    return soft_folds(fine, x, z["folds"], n) if "folds" in z and len(z["folds"]) else n


def finer(folder: Path, fine, x: np.ndarray, uv: np.ndarray, sheet: tuple, n: np.ndarray, size: int) -> np.ndarray:
    """The normals `n` of the texels of the whole body's layout (`sheet`: `atlas(fine.quads, uv, size)`) with what the points of the fine skin cannot say: the walls of the folds between
    the toes, which meet at an edge, and the finer lines of hands and feet. x: the skin (m). folder: where nails.npz and creases.npz are, if this character has them."""
    if (folder / "nails.npz").is_file():
        z = np.load(folder / "nails.npz")
        if "folds" in z.files and len(z["folds"]):
            n = two_walls(fine, x, z["folds"], sheet, n)
    if not (folder / "creases.npz").is_file():
        return n
    z, (rc, q, _) = np.load(folder / "creases.npz"), sheet
    h, know = np.zeros((size, size), np.float32), np.zeros((size, size), bool)
    for name, (left, top, side) in WINDOWS.items():
        k = int(round(side * size))
        at = np.s_[int(round(top * size)) : int(round(top * size)) + k, int(round(left * size)) : int(round(left * size)) + k]
        h[at] = cv2.resize(z[name].astype(np.float32), (k, k), interpolation=cv2.INTER_AREA)
        know[at] = True
    down, right = np.gradient(h)
    t = np.flatnonzero(know[rc[:, 0], rc[:, 1]] & ((np.abs(down) + np.abs(right))[rc[:, 0], rc[:, 1]] > 1e-6))
    # How far one texel leads over the skin, in mm to the right and in mm down.
    P, U = x[fine.quads[q[t]]] * MM, uv[q[t]] * size
    e = np.stack([U[:, 1] - U[:, 0] + U[:, 2] - U[:, 3], U[:, 3] - U[:, 0] + U[:, 2] - U[:, 1]], 2) * [[1], [-1]]
    det = e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0]
    back = np.stack([np.stack([e[:, 1, 1], -e[:, 0, 1]], 1), np.stack([-e[:, 1, 0], e[:, 0, 0]], 1)], 1) / np.where(np.abs(det) < 1e-9, 1e-9, det)[:, None, None]
    J = np.stack([P[:, 1] - P[:, 0] + P[:, 2] - P[:, 3], P[:, 3] - P[:, 0] + P[:, 2] - P[:, 1]], 2) @ back
    G = np.einsum("nki,nkj->nij", J, J) + 1e-9 * np.eye(2)
    g = np.einsum("nij,nj->ni", J, np.linalg.solve(G, np.stack([right, down], 2)[rc[t, 0], rc[t, 1]][..., None].astype(np.float64))[..., 0])
    out = _unit(n)
    g -= (g * out[t]).sum(1, keepdims=True) * out[t]
    out[t] = _unit(out[t] - g)
    return out


def between_toes(folder: Path, size: int) -> tuple[np.ndarray, np.ndarray] | None:
    """For the skin's colour, over the window "legs" of the layout with `size` texels a side: where the photographs cannot be believed (0 to 1), and how far inside a fold a place is (1 at
    its bottom).

    A toe lies some mm elsewhere in each picture, so between the toes they show the edges of toes, and what is behind them. The colour there had better go on from what is round it. In a
    fold light meets skin many times and little of it comes back: in the photographs 27, 8 and 6 percent of the red, green and blue that skin beside it gives. Light on the page is too
    coarse for that. Half again its melanin (0.52 more in log), six times its blood (1.75 more) and a freckle that takes 0.95 of the blue (all three times the second map) come to
    six tenths of it in log light, and in its colour."""
    file = folder / "creases.npz"
    if not file.is_file() or "legs_dark" not in (z := np.load(file)).files:
        return None
    return tuple(cv2.resize(z[k].astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR if size > len(z[k]) else cv2.INTER_AREA) for k in ("legs_hidden", "legs_dark"))


LINE_COLOUR = (0.66, 0.91, 1.0)  # of the light a shallow line loses, in log units: red and green against blue. The same on palm, back and foot, in six photographs. Deep ones come nearer to grey


def as_light(dark: np.ndarray) -> np.ndarray:
    """How much of the light is lost, in natural log, where a picture shows a line this much darker than the skin beside it: a camera's curve makes the difference larger (`film.py`)."""
    return 0.88 * dark / (1 + 0.6 * dark)


def lines_dark(folder: Path, window: str, size: int) -> np.ndarray | None:
    """For the skin's colour, over a window ("arms" or "legs") of the layout with `size` texels a side: how dark the lines of hands and feet are, as the photographs that the relief
    comes from show them, against the skin beside them. In natural log of the light, as the eye weighs colours; the blue is 1.16 times that, red and green go with it by `LINE_COLOUR`."""
    file = folder / "creases.npz"
    if not file.is_file() or f"{window}_lines" not in (z := np.load(file)).files:
        return None
    a = as_light(z[f"{window}_lines"].astype(np.float32) / 255)
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR if size > len(a) else cv2.INTER_AREA)


def folds_at(ws: Path, tag: str, skin: Skin, fine, lines: np.ndarray, x: np.ndarray, uv: np.ndarray) -> dict[str, float]:
    """Where a finger folds when it bends: for each joint, by the name its bone has in the finished character, how many mm beyond the joint its line runs across the inner side.
    It lies at the joint itself, at a finger's root nearly half a bone farther on; within a few mm of that, where this person's own lines are darkest."""
    from .nails import FINGERS, digits

    J = np.asarray(skin.rest(Cameras(ws, tag, skin).st.beta)[1])
    left, top, side = WINDOWS["arms"]
    at, mid, n = uv.mean(1), x[fine.quads].mean(1) * MM, _np_normals(x, fine.tris)[fine.quads].mean(1)
    dark = at_points(lines.astype(np.float32), np.stack([(at[:, 0] - left) / side, (1 - at[:, 1] - top) / side], 1) * len(lines) - 0.5)
    out, steps = {}, np.arange(-6, 6.1, 0.5)
    for d in digits(skin, fine, x, J):
        if d.name not in FINGERS:
            continue
        for k in (1, 2, 3):
            here, there = (J[skin.joint[f"{d.side}_hand_{d.name}_{i}"]] * MM for i in (k, k + 1))
            way, long = _unit(there - here), np.linalg.norm(there - here)
            inner = _unit(-d.up + (d.up @ way) * way)
            q, usual = mid - here, 0.45 * long if k == 1 and d.name != "thumb" else 0.0
            t, i, l = q @ way - usual, q @ inner, q @ np.cross(way, inner)
            on = (np.abs(t) < 8) & (i > 2) & (i < 22) & (np.abs(l) < 5) & (n @ inner > 0.3)
            w = np.exp(-(((steps[:, None] - t[on]) / 0.6) ** 2))
            seen = (w @ dark[on]) / np.maximum(w.sum(1), 0.3) * np.exp(-((steps / 3.5) ** 2))
            out[f"{d.side.title()}Hand{d.name.title()}{k}"] = round(float(usual + (steps[seen.argmax()] if on.any() else 0)), 1)
    return out


def page(ws: Path, tag: str, out: Path, size: int = 1024) -> None:
    """The lines of hands and feet for the page (`web/lab/skin/creases.js`): limbs.webp, a channel for each of `PARTS`, how dark they are; and limbs.json, where in the layout each lies
    and where the fingers fold."""
    from .detail import Fine

    folder = Path(ws) / tag
    skin = Skin()
    fine = Fine(skin)
    z, uv, windows, sheets = np.load(folder / "creases.npz"), fine_uv(skin, fine), [], []
    for part in PARTS:
        window = "arms" if part.endswith("hand") else "legs"
        mine = np.zeros(fine.P.shape[0], bool)
        mine[limb(skin, fine, part)[0]] = True
        at = uv[mine[fine.quads].all(1)].reshape(-1, 2) * [1, -1] + [0, 1]
        side = float(np.ceil((at.max(0) - at.min(0)).max() * 1.02 * 200) / 200)
        left, top = (float(v) for v in np.clip((at.max(0) + at.min(0)) / 2 - side / 2, 0, 1 - side))
        L, T, S = WINDOWS[window]
        a = 255 * np.minimum(as_light(z[f"{window}_lines"].astype(np.float32) / 255), 0.45)  # what is darker is the shade in a gap, which the page makes itself
        n = len(a) / S
        M = np.array([[side * n / size, 0, (left - L) * n + 0.5 * side * n / size - 0.5], [0, side * n / size, (top - T) * n + 0.5 * side * n / size - 0.5]])
        blur = cv2.GaussianBlur(a, (0, 0), max(0.35 * side * n / size, 0.3))
        sheets.append(np.rint(np.clip(cv2.warpAffine(blur, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP), 0, 255)).astype(np.uint8))
        windows.append([round(left, 6), round(top, 6), side])
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.dstack(sheets), "RGBA").save(out / "limbs.webp", lossless=True, exact=True, quality=60)
    tint = [round(v / np.dot(LINE_COLOUR, [0.25, 0.60, 0.15]), 3) for v in LINE_COLOUR]
    folds = folds_at(Path(ws), tag, skin, fine, z["arms_lines"], np.load(folder / "creases_rest.npy").astype(float), uv)
    (out / "limbs.json").write_text(json.dumps(dict(parts=PARTS, windows=windows, deep=DEEP / 0.8, tint=tint, folds=folds)))
    print(f"[creases] {out / 'limbs.webp'}: {(out / 'limbs.webp').stat().st_size / 1e6:.2f} MB")


def _next_skin(X: np.ndarray, n: np.ndarray) -> np.ndarray:
    """How far (mm) other skin is that faces each point, 9 where there is none near."""
    out, few = np.full(len(X), 9.0), np.arange(0, len(X), 3)
    tree = cKDTree(X[few])
    for ahead in (1.5, 3.0, 4.5):
        _, i = tree.query(X + ahead * n, k=6)
        way = X[few[i]] - X[:, None]
        up = np.einsum("nkc,nc->nk", way, n)
        there = (np.einsum("nkc,nc->nk", n[few[i]], n) < -0.3) & (up > 0) & (np.linalg.norm(way - up[..., None] * n[:, None], axis=2) < 2.5)
        out = np.minimum(out, np.where(there, up, 9.0).min(1))
    return out


def keep(folder: Path, x: np.ndarray, fine, told: dict) -> None:
    np.save(folder / "creases_rest.npy", x)
    np.save(folder / "free_after_creases.npy", fine.free.astype(np.float32))
    np.savez_compressed(folder / "creases.npz", **{k: _small(k, v) for k, v in told.items()})


def _small(name: str, v: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(v, 0, 1) * 255).astype(np.uint8) if name.endswith("_lines") else v.astype(np.float16) if v.dtype == np.float32 else v


def wear(folder: Path, skin: Skin, fine) -> None:
    """Put hands and feet as they are now, nails and all, on the finished skin `detail_rest.npy` without making its details again: they never touch what `free` holds."""
    done, x = np.load(folder / "detail_rest.npy"), np.load(folder / "creases_rest.npy")
    held = next((np.load(folder / f) for f in ("free_after_ears.npy", "free.npy") if (folder / f).is_file()), np.ones(len(x)))
    ids = np.unique(np.concatenate([limb(skin, fine, p)[0] for p in PARTS] + [np.load(folder / "nails.npz")["ends"]]))
    ids = ids[held[ids] == 0]
    far = np.linalg.norm(done[ids] - x[ids], axis=1) * MM
    done[ids] = x[ids]
    np.save(folder / "detail_rest.npy", done)
    print(f"[creases] {(far > 0.01).sum()} points of hands and feet of detail_rest.npy moved, at most {far.max():.2f} mm; nothing else changed")


def main() -> None:
    from .detail import Fine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--wear", action="store_true", help="only put the hands and feet that are there already on the finished skin, detail_rest.npy")
    ap.add_argument("--page", type=Path, help="only write the lines for the page into this folder, web/public/lab/skin/<id>")
    a = ap.parse_args()
    if a.page:
        return page(a.workspace, a.tag, a.page)
    out, skin = a.workspace / a.tag, Skin()
    fine = Fine(skin)
    if a.wear:
        return wear(out, skin, fine)
    for held in ("free_after_nails.npy", "free_after_ears.npy", "free.npy"):
        if (out / held).is_file():
            fine.free = np.load(out / held).astype(float)
            break
    start = next(out / f"{n}_rest.npy" for n in ("nails", "ears", "refined", "toes") if (out / f"{n}_rest.npy").is_file())
    x, told = creases(a.workspace, a.tag, skin, fine, np.load(start).astype(float), nails=out / "nails.npz")
    keep(out, x, fine, told)


if __name__ == "__main__":
    main()
