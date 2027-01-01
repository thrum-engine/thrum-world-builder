"""Give each ear the folds its photographs show.

The body model's ear is soft: hardly a tragus, no notch below it, no canal, every fold blurred. Normals pressed onto it
from outside only leave ripples, because its folds do not lie where this person's do. So the ear is fitted as a thing of
its own, to every close-up that shows it at once:

- normals of a window round the ear, predicted from crops 170 to 260 mm high. Tighter crops do worse: on a head of known
  shape they are 11 degrees off at 90 mm and 4 at these sizes, because the network needs to see that it is a head
- the ways the body model knows for ears to differ, with place, size and tilt, brought onto all the pictures
- then the surface itself, moved as one smooth sheet until its own picture is the photograph's, folds and edges both
- last the canal, where the photograph is dark behind the tragus

Photographs of one person do not agree to the millimetre, so each may sit a little off, and says by how much. Nothing is
set by hand and no number depends on the person.

    x = ears(ws, tag, skin, fine, x)        after toes and refine, before the detail step, which then leaves the ears alone
    python -m thrum_pipeline.sculpt.joint.run workspace/joint/ciara2 --tag v8 --from ears
"""

from __future__ import annotations

import argparse
import heapq
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage, sparse
from scipy.interpolate import LinearNDInterpolator
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ...gnm.body_adapter import DEFAULT_GNM_HEAD_NPZ
from .fit import State, _freeze, camera, view_rotvec
from .model import Skin, View, views_in

MM = 1000.0
HALF, PX = 45.0, 600  # the window round an ear: mm from its middle to its side, and pixels across
CROPS = (170, 200, 260)  # mm of the picture the network sees at a time
REACH = 30.0  # mm of skin round the ear that slide along the head when the ear moves, so that none of it is squeezed into a crease
BEND = 9  # points a side of the grid by which a photograph may be bent: 15 mm apart
TIGHT = 0.5  # mm: skin on an ear hardly ever bends round less than this
SHAPE = 10.0  # mm of it that may change their shape as well
TALL = 2496  # the height of a photograph that boxes are given in
SEES = {1: ("west", "front_west", "back_west", "front", "back"), -1: ("east", "front_east", "back_east", "front", "back")}  # her left ear, her right ear
TRUST = {"west": 1.0, "east": 1.0, "front_west": 1.0, "front_east": 1.0, "back_west": 0.8, "back_east": 0.8, "front": 0.5, "back": 0.6}
Z_UP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def ramp(a: float, b: float, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _unit(n: np.ndarray) -> np.ndarray:
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def _f(a) -> torch.Tensor:
    return torch.as_tensor(np.asarray(a)).float()


# ---------------------------------------------------------------- what the photographs show


class Cameras:
    """Where a resting point lands in each photograph, and how its normal is turned.

    `own`: a head picture that was taken with a camera of its own (`stand.py`) stands in the place of the whole photograph of that view, and `of` then counts in its pixels.
    """

    def __init__(self, ws: Path, tag: str, skin: Skin, own: bool = False) -> None:
        self.st = st = State.load(ws / tag / "surface.npz")
        specs = json.loads((ws / "cameras.json").read_text())
        joints = skin.rest(st.beta)[1]
        self.centre = np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], float)
        self.of, self.lens, self.own = {}, {}, set()
        for k, name in enumerate(views_in(ws)):
            c = specs[name]["camera"]
            w, h = Image.open(ws / "maps" / f"{name}_mask.png").size
            view = View(name, int(round(TALL * w / h)), TALL, None, None, None, None, None, None, float(c["azimuth_deg"]), float(c["elevation_deg"]), float(c["ortho_scale_m"]))
            M, t = skin.blend(joints, view_rotvec(skin, st, k))
            self.of[name] = view, M.numpy().astype(float).reshape(-1, 9), t.numpy().astype(float) - self.centre, _freeze(camera(st, view, k))
            self.lens[name] = float(st.lens)
        kept = ws / tag / "stands.npz"
        if own and kept.is_file():
            z = np.load(kept)
            for key in (k[:-2] for k in z.files if k.endswith(":M")):
                name, side, R, c = key.removeprefix("head_"), int(z[f"{key}:side"]), z[f"{key}:R"], z[f"{key}:c"]
                view = View(name, side, side, None, None, None, None, None, None, 0.0, 0.0, 1.0)
                self.of[name] = view, z[f"{key}:M"].astype(float).reshape(-1, 9), z[f"{key}:t"], (R[0], R[1], R[2], float(z[f"{key}:ppm"]), float(c[0]), float(c[1]))
                self.lens[name] = 0.0
                self.own.add(name)

    def maps(self, name: str, W, x: np.ndarray):
        """For resting points `x` with weights `W` on the coarse skin: the linear map to pixels, to nearness (m), and the turn of the normal."""
        view, M, t, (r, u, toward, ppm, cx, cy) = self.of[name]
        A = np.einsum("ij,njk->nik", Z_UP, np.asarray(W @ M).reshape(-1, 3, 3))
        b = np.asarray(W @ t) @ Z_UP.T
        U, _, V = np.linalg.svd(A)
        k = 1 / (1 - self.lens[name] * ((np.einsum("nij,nj->ni", A, x) + b) @ toward))
        a0, b0 = (view.middle[0] - cx) / ppm, -(view.middle[1] - cy) / ppm
        P = np.stack([k[:, None] * np.einsum("j,njk->nk", r, A), -k[:, None] * np.einsum("j,njk->nk", u, A)], 1) * ppm
        p = np.stack([k * (b @ r) - (k - 1) * a0, -(k * (b @ u) - (k - 1) * b0)], 1) * ppm + [cx, cy]
        return P, p, np.einsum("j,njk->nk", toward, A), b @ toward, np.einsum("ij,njk->nik", np.stack([r, u, toward]), U @ V)


def close_ups(ws: Path) -> dict[str, tuple[Path, list[float]]]:
    """View name to the head's close-up and the square of the photograph it shows."""
    where = next((p for p in (ws / "maps" / n for n in ("closeup.json", "sharp.json")) if p.is_file()), None)
    if where is None:
        return {}
    out = {}
    for key, e in json.loads(where.read_text()).items():
        if e["part"] == "head":
            whole = Path(e["from"].replace("_half.png", ".png"))
            out[e["view"]] = whole if whole.is_file() else Path(e["from"]), e["box"]
    return out


def _window(img: np.ndarray, at, mm: float) -> np.ndarray:
    """The square round the ear, whatever the picture's own fineness. `at` counts from the middle of the first pixel."""
    k = 2 * HALF / mm / PX
    M = np.array([[k, 0, at[0] + 0.5 * k - HALF / mm], [0, k, at[1] + 0.5 * k - HALF / mm]], np.float32)
    return cv2.warpAffine(img if k < 1.3 else cv2.GaussianBlur(img, (0, 0), 0.4 * k), M, (PX, PX), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def _normals(net, rgb: np.ndarray, at, mm: float) -> np.ndarray:
    """Normals of the window: the mean of plain and mirrored crops of three sizes, all centred on the ear."""
    acc = np.zeros((PX, PX, 3), np.float32)
    k, W, flip = 2 * HALF / mm / PX, rgb.shape[1], rgb[:, ::-1].copy()
    g = (np.arange(PX) + 0.5) * k - HALF / mm
    for size in CROPS:
        h = size / mm
        x0, y0 = at[0] - 0.375 * h, at[1] - 0.5 * h
        for mirror in (False, True):
            if mirror:
                p, M = net.crop(flip, W - x0 - 0.75 * h, y0, h)
                p, M = p[:, ::-1] * np.array([-1, 1, 1], np.float32), M.copy()
                M[0, 2] = x0 + 0.5 * M[0, 0] - 0.5
            else:
                p, M = net.crop(rgb, x0, y0, h)
            X, Y = np.meshgrid(((g + at[0] - M[0, 2]) / M[0, 0]).astype(np.float32), ((g + at[1] - M[1, 2]) / M[1, 1]).astype(np.float32))
            acc += _unit(cv2.remap(p.astype(np.float32), X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE))
    return _unit(acc)


def _marks(skin: Skin, rgb: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points of rim and inner ridge the landmark network finds: skin point, place and spread as fractions of the picture."""
    from scripts.build_mara_gnm_multires_stage0 import _build_glr_to_body_index_map
    from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

    slots, body = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    idx = remap[body]
    ear = (idx >= 0) & (skin.groups["ears"][idx] > 0.5) & (np.sign(skin.v0.numpy()[idx, 0]) == side)
    size = 768
    uv, spread, _ = detect_glr_landmarks(np.asarray(Image.fromarray(rgb).resize((size, size), Image.LANCZOS)), preset="vit_large")
    if uv is None:
        return np.zeros(0, int), np.zeros((0, 2)), np.zeros(0)
    return idx[ear], uv[slots][ear] / size, spread[slots][ear] / size


def look(ws: Path, cams: Cameras, skin: Skin, fine, x: np.ndarray, own: np.ndarray, side: int, log=print) -> dict[str, dict]:
    """What every close-up shows of one ear. Kept in `maps/ears/`, and made again only when the picture or the ear's place changes."""
    from ..normal_depth import decode_normal_map
    from .closeup import align
    from .maps import extract_mask

    out, net = {}, None
    (ws / "maps" / "ears").mkdir(exist_ok=True)
    pictures, m = close_ups(ws), np.flatnonzero(own)
    for name in SEES[side]:
        if name not in pictures:
            continue
        where, box = pictures[name]
        P, p, *_ = cams.maps(name, fine.P[m], x[m])
        uv = np.einsum("nij,nj->ni", P, x[m]) + p
        at, ppm = (uv.min(0) + uv.max(0)) / 2, cams.of[name][3][3]
        stamp = f"2 {where} {where.stat().st_mtime_ns} {list(box)} {CROPS}"
        kept = ws / "maps" / "ears" / f"{'left' if side > 0 else 'right'}_{name}.npz"
        if kept.is_file():
            d = dict(np.load(kept))
            if str(d["stamp"]) == stamp and np.linalg.norm(d["at"] - at) < 4 * ppm / MM:
                out[name] = d
                continue
        t0 = time.monotonic()
        if net is None:
            from .estimate import Sapiens

            net = Sapiens("normal", "1b")
        rgb = np.asarray(Image.open(where).convert("RGB"))
        k = rgb.shape[0] / box[2]
        spot, mm = ((at + 0.5) - np.asarray(box[:2])) * k - 0.5, MM / ppm / k
        n = _normals(net, rgb, spot, mm)
        half = np.asarray(Image.fromarray(rgb).resize((2048, 2048), Image.LANCZOS))
        on = _window(extract_mask(half).astype(np.float32), (spot + 0.5) * 2048 / rgb.shape[0] - 0.5, mm * rgb.shape[0] / 2048)
        # The close-up may have been drawn a little off the photograph the head was solved from. One with a camera of its own has been found on the skin itself.
        shift = np.zeros(2)
        if name not in cams.own:
            far = decode_normal_map(np.asarray(Image.open(ws / "maps" / f"{name}_normal.png").convert("RGB")), blur_sigma=0.0).astype(np.float32)
            seen = (np.asarray(Image.open(ws / "maps" / f"{name}_mask.png").convert("L")) > 127).astype(np.float32)
            flow, _ = align(_window(far * seen[..., None], at, MM / ppm), n * on[..., None])
            yy, xx = np.mgrid[0:PX, 0:PX]
            middle = np.hypot((xx - PX / 2) / (PX * 0.25), (yy - PX / 2) / (PX * 0.36)) < 1
            shift = np.median(cv2.resize(flow, (PX, PX))[middle], 0) * 2 * HALF
        idx, spots, spread = _marks(skin, rgb, side) if name not in ("front", "back", "back_west", "back_east") else (np.zeros(0, int), np.zeros((0, 2)), np.zeros(0))
        spots = (spots * box[2] + np.asarray(box[:2]) - 0.5 - at) / ppm * MM
        out[name] = dict(stamp=stamp, at=at, ppm=ppm, shift=shift, n=n.astype(np.float16), on=on.astype(np.float16), picture=_window(rgb, spot, mm), idx=idx, uv=spots, spread=spread * box[2] / ppm * MM)
        np.savez(kept, **out[name])
        log(f"[ears] {'left' if side > 0 else 'right'} ear in {where.name}: {len(idx)} points found, drawn {np.linalg.norm(shift):.1f} mm off its photograph, {time.monotonic() - t0:.0f}s")
    if net is not None:
        net.close()
    return out


# ---------------------------------------------------------------- drawing the ear so that its picture can pull on it


def _raster(uv: np.ndarray, z: np.ndarray, tris: np.ndarray, size: tuple[int, int], use: np.ndarray):
    """Exact depth buffer: which triangle each pixel shows, where in it, and how near it is. Nearer is larger."""
    p, (w, h) = uv[tris], size
    lo, hi = np.maximum(np.ceil(p.min(1) - 1e-9).astype(int), 0), np.minimum(np.floor(p.max(1) + 1e-9).astype(int), [w - 1, h - 1])
    d = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    t = np.flatnonzero((hi >= lo).all(1) & (np.abs(d) > 1e-12) & use)
    lo, hi, p, d = lo[t], hi[t], p[t], d[t]
    nx = hi[:, 0] - lo[:, 0] + 1
    n = nx * (hi[:, 1] - lo[:, 1] + 1)
    k = np.repeat(np.arange(len(t)), n)
    j = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    x, y = lo[k, 0] + j % nx[k], lo[k, 1] + j // nx[k]
    a, b, c = p[k, 0], p[k, 1], p[k, 2]
    w1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / d[k]
    w2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / d[k]
    ok = (w1 >= -1e-7) & (w2 >= -1e-7) & (w1 + w2 <= 1 + 1e-7)
    k, x, y, w1, w2 = k[ok], x[ok], y[ok], w1[ok], w2[ok]
    T = tris[t[k]]
    near = z[T[:, 0]] * (1 - w1 - w2) + z[T[:, 1]] * w1 + z[T[:, 2]] * w2
    order = np.argsort(near, kind="stable")
    last = np.full(w * h, -1)
    last[(y * w + x)[order]] = order
    hit = last >= 0
    s = last[hit]
    tid, bary, front = np.full(w * h, -1), np.zeros((w * h, 3)), np.full(w * h, -np.inf)
    tid[hit], front[hit] = t[k[s]], near[s]
    bary[hit] = np.stack([1 - w1[s] - w2[s], w1[s], w2[s]], 1)
    return tid, bary, front


def _facing(q: np.ndarray, T: np.ndarray) -> np.ndarray:
    a, b, c = q[T[:, 0]], q[T[:, 1]], q[T[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]) < 0


class Still:
    """The part of a picture that does not move, drawn once: normals, coverage and nearness."""

    def __init__(self, q: np.ndarray, z: np.ndarray, n: np.ndarray, T: np.ndarray, box: np.ndarray, rho: float) -> None:
        self.at, self.rho, self.w, self.h = box[:2], rho, *(int(round(e / rho)) for e in box[2:])
        tid, bary, self.z = _raster(self.pixels(q), z, T, (self.w, self.h), _facing(q, T))
        hit = tid >= 0
        N = _unit(np.einsum("nk,nkj->nj", bary, n[T[np.maximum(tid, 0)]]))
        self.I = _f(np.concatenate([N * hit[:, None], hit[:, None]], 1))

    def pixels(self, q: np.ndarray) -> np.ndarray:
        return (q - self.at) / self.rho - 0.5

    def grid(self) -> torch.Tensor:
        """The middle of every pixel, mm in the window. h w 2."""
        gy, gx = torch.meshgrid(torch.arange(self.h).float(), torch.arange(self.w).float(), indexing="ij")
        return (torch.stack([gx, gy], -1) + 0.5) * self.rho + _f(self.at)


def _visible(q: np.ndarray, z: np.ndarray, T: np.ndarray, L: Still):
    """Which moving triangle each pixel shows, and the pairs of pixels that lie either side of an edge."""
    tid, _, near = _raster(L.pixels(q), z, T, (L.w, L.h), _facing(q, T))
    over = (tid >= 0) & (near > L.z)
    front = np.where(over, near, L.z)
    at, idx, pairs = np.flatnonzero(over), np.arange(L.w * L.h).reshape(L.h, L.w), []
    for axis, (a, b) in enumerate(((idx[:, :-1], idx[:, 1:]), (idx[:-1], idx[1:]))):
        a, b = a.ravel(), b.ravel()
        za, zb = front[a], front[b]
        with np.errstate(invalid="ignore"):
            jump = np.nan_to_num(np.abs(za - zb), nan=0.0, posinf=1e3) > 1.2 * L.rho + 0.35
        for sign, p, r, zp, zr in ((1, a, b, za, zb), (-1, b, a, zb, za)):
            k = jump & (zp > zr) & over[p]
            pairs.append((axis, sign, p[k], r[k]))
    return at, tid[at], pairs, front


def _picture(q: torch.Tensor, n: torch.Tensor, T: torch.Tensor, L: Still, vis) -> torch.Tensor:
    """Normals and coverage of every pixel, answering to the points `q` (mm in the window) and their normals `n`."""
    at, tid, pairs, _ = vis
    at_t = torch.as_tensor(at)
    tr = T[torch.as_tensor(tid)]
    p = q[tr]
    gx = (at_t % L.w).float().add(0.5).mul(L.rho).add(float(L.at[0]))
    gy = torch.div(at_t, L.w, rounding_mode="floor").float().add(0.5).mul(L.rho).add(float(L.at[1]))
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    d = torch.where(d.abs() > 1e-7, d, torch.full_like(d, -1e-7))
    w1 = ((gx - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (gy - a[:, 1])) / d
    w2 = ((b[:, 0] - a[:, 0]) * (gy - a[:, 1]) - (gx - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    w = torch.stack([1 - w1 - w2, w1, w2], 1).clamp(-0.3, 1.3)
    m = (n[tr] * w[..., None]).sum(1)
    I = L.I.clone().index_put((at_t,), torch.cat([m / m.norm(dim=1, keepdim=True).clamp_min(1e-6), torch.ones(len(m), 1)], 1))
    # Where skin passes in front of something, moving its edge covers or uncovers what lies behind.
    where = torch.full((L.w * L.h,), -1, dtype=torch.long)
    where[at_t] = torch.arange(len(at_t))
    mid = (p * w.detach()[..., None]).sum(1)
    move, J = (mid - mid.detach()) / L.rho, I.detach()
    for axis, sign, f, r in pairs:
        if len(f):
            f, r = torch.as_tensor(f), torch.as_tensor(r)
            g = (move[where[f], axis] * sign * 0.5)[:, None] * (J[f] - J[r])
            I = I.index_add(0, f, g).index_add(0, r, g)
    return I.view(L.h, L.w, 4)


def _blur(I: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.3:
        return I
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1).float() / sigma) ** 2)
    k = k / k.sum()
    x = torch.nn.functional.pad(I.permute(2, 0, 1)[:, None], (r, r, r, r), mode="replicate")
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(x, k[None, None, None]), k[None, None, :, None])[:, 0].permute(1, 2, 0)


def _point_normals(x: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    a, b, c = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
    f, out = torch.linalg.cross(b - a, c - a), torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(0, T[:, k], f)
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _faces(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])


def _np_normals(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    f, n = _faces(x, T), np.zeros_like(x)
    for k in range(3):
        for a in range(3):
            n[:, a] += np.bincount(T[:, k], f[:, a], len(x))
    return _unit(n)


# ---------------------------------------------------------------- one ear


class Ear:
    """An ear's patch of the fine skin, in mm round its middle, and the window each photograph gives on it."""

    def __init__(self, cams: Cameras, skin: Skin, fine, x: np.ndarray, own: np.ndarray, seen: dict[str, dict]) -> None:
        self.skin, self.cams, self.fine = skin, cams, fine
        self.c = c = x[own].mean(0)
        near = np.flatnonzero(np.linalg.norm(x - c, axis=1) < 0.1)
        re = np.full(len(x), -1)
        re[near] = np.arange(len(near))
        E = np.stack([fine.i, fine.j], 1)
        E = E[(re[E] >= 0).all(1)]
        l = np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1) * MM
        G = sparse.coo_matrix((np.r_[l, l], (np.r_[re[E[:, 0]], re[E[:, 1]]], np.r_[re[E[:, 1]], re[E[:, 0]]])), (len(near),) * 2).tocsr()
        far = dijkstra(G, directed=False, indices=re[np.flatnonzero(own)], min_only=True, limit=REACH + 8)
        keep = far < REACH + 6  # the skin that moves, and a still collar round it
        self.id = near[keep]
        re[:] = -1
        re[self.id] = np.arange(len(self.id))
        self.T, self.E = (re[a][(re[a] >= 0).all(1)] for a in (fine.tris, E))
        self.n, self.own, self.free = len(self.id), own[self.id], 1 - ramp(1.0, SHAPE, far[keep])
        self.move = far[keep] < REACH
        self.far = far[keep]
        self.Tm = self.T[self.move[self.T].any(1)]
        self.Tt, self.Tmt = torch.as_tensor(self.T.astype(np.int64)), torch.as_tensor(self.Tm.astype(np.int64))
        self.W, self.x = fine.P[self.id], (x[self.id] - c) * MM
        self.up, self.sheets, self.skirt = _np_normals(self.x, self.T), {}, self._skirt()
        moving = np.zeros(len(x), bool)
        moving[self.id[self.move]] = True
        still = fine.tris[~moving[fine.tris].any(1)]
        still = still[(np.linalg.norm(x - c, axis=1) < 0.14)[still].all(1)]
        use, back = np.unique(still, return_inverse=True)
        n = np.zeros((len(x), 3))
        f = _faces(x, near_t := fine.tris[(np.linalg.norm(x - c, axis=1) < 0.15)[fine.tris].all(1)])
        for k in range(3):
            np.add.at(n, near_t[:, k], f)
        self.view = {name: self._window(name, d, x, use, back.reshape(-1, 3), _unit(n[use])) for name, d in seen.items()}

    def _skirt(self, wide: float = 4.0) -> np.ndarray:
        """The strip along the ear's edge that is skin of the head, going by the body model: it faces the way the skin beside it does."""
        v = np.asarray(self.W @ self.skin.v0.numpy().astype(float)) * MM
        n, l = _np_normals(v, self.T), np.linalg.norm(v[self.E[:, 0]] - v[self.E[:, 1]], axis=1)
        G = sparse.coo_matrix((np.r_[l, l], (np.r_[self.E[:, 0], self.E[:, 1]], np.r_[self.E[:, 1], self.E[:, 0]])), (self.n,) * 2).tocsr()
        beside = dijkstra(G, directed=False, indices=np.flatnonzero(~self.own), min_only=True, return_predecessors=True, limit=wide)[2]
        flat = self.own & (beside >= 0)
        flat[flat] = (n[flat] * n[beside[flat]]).sum(1) > np.cos(np.radians(25))
        i = np.flatnonzero(flat | ~self.own)
        part = connected_components(G[i][:, i], directed=False)[1]
        flat[i[part != np.bincount(part[~self.own[i]]).argmax()]] = False
        return flat

    def _window(self, name: str, d: dict, x: np.ndarray, use: np.ndarray, T: np.ndarray, n: np.ndarray) -> dict:
        at, ppm = d["at"], float(d["ppm"])

        def flat(W, y):
            P, p, z, z0, R = self.cams.maps(name, W, y)
            return P / ppm, (p - at) / ppm, z, z0, R

        P, p, z, z0, R = flat(self.W, self.x / MM + self.c)
        Ps, ps, zs, z0s, Rs = flat(self.fine.P[use], x[use])
        still = ((np.einsum("nij,nj->ni", Ps, x[use]) + ps) * MM, (np.einsum("nj,nj->n", zs, x[use]) + z0s) * MM, np.einsum("nij,nj->ni", Rs, n), T)
        pos = {int(g): i for i, g in enumerate(self.id)}
        ok = [i for i, j in enumerate(d["idx"]) if int(j) in pos]
        marks = (torch.as_tensor([pos[int(d["idx"][i])] for i in ok]), _f(d["uv"][ok]), _f(d["spread"][ok])) if ok else None
        v = dict(P=_f(P), p=_f((np.einsum("nij,j->ni", P, self.c) + p) * MM), z=_f(z), z0=_f((z @ self.c + z0) * MM), R=_f(R), shown=d, marks=marks, layers={}, wanted={})
        # Only the part of the window that is about this ear is drawn.
        q, whole = self.project(v, _f(self.x))[0].numpy()[self.own], 3.6  # every grid used divides this
        lo, hi = np.maximum(np.floor((q.min(0) - 9) / whole) * whole, -HALF), np.minimum(np.ceil((q.max(0) + 9) / whole) * whole, HALF)
        v["still"] = *still, np.r_[lo, hi - lo]
        return v

    def spot(self, i: int, side: int) -> int:
        """Which of the patch's points is point `i` of the left ear, or its like on the right."""
        v0 = self.skin.v0.numpy()
        return int(np.flatnonzero(self.id == (i if side > 0 else np.linalg.norm(v0 - v0[i] * [-1, 1, 1], axis=1).argmin()))[0])

    def layer(self, v: dict, rho: float) -> Still:
        if rho not in v["layers"]:
            v["layers"][rho] = Still(*v["still"], rho)
        return v["layers"][rho]

    def wanted(self, v: dict, sigma: float) -> torch.Tensor:
        """The photograph's normals and coverage, blurred by `sigma` mm."""
        if sigma not in v["wanted"]:
            on, n = v["shown"]["on"].astype(np.float32)[..., None], v["shown"]["n"].astype(np.float32)
            v["wanted"][sigma] = _blur(torch.as_tensor(np.concatenate([n * on, on], 2)), sigma * PX / (2 * HALF)).permute(2, 0, 1)[None]
        return v["wanted"][sigma]

    def project(self, v: dict, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.einsum("nij,nj->ni", v["P"], x) + v["p"], (v["z"] * x).sum(1) + v["z0"]

    def compare(self, v: dict, x: torch.Tensor, n: torch.Tensor, rho: float, sigma: float, warp: torch.Tensor, vis=None):
        """The sculpt's picture and the photograph's on one grid. `warp`: how far the photograph is off (mm, mm, log size, turn)."""
        q, z = self.project(v, x)
        L = self.layer(v, rho)
        if vis is None:
            vis = _visible(q.detach().numpy().astype(float), z.detach().numpy().astype(float), self.Tm, L)
        I = _blur(_picture(q, torch.einsum("nij,nj->ni", v["R"], n), self.Tmt, L, vis), sigma / rho)
        N = self.sample(self.wanted(v, sigma), warped(L.grid(), warp)[None])[0].permute(1, 2, 0)
        return I, N, vis

    def seen(self, v: dict, x: np.ndarray) -> np.ndarray:
        """The ear's own points that this photograph can see."""
        q, z = (a.numpy().astype(float) for a in self.project(v, _f(x)))
        L = self.layer(v, 0.3)
        front = _visible(q, z, self.Tm, L)[3].reshape(L.h, L.w)
        ij = np.clip(np.rint(L.pixels(q)).astype(int), 0, [L.w - 1, L.h - 1])
        return self.own & (z > front[ij[:, 1], ij[:, 0]] - 0.6)

    def shown(self, x: np.ndarray) -> np.ndarray:
        """How well each point of the skin is to be seen in the photograph that shows it best: 1 from straight in front, 0 hidden in all."""
        n, best = _np_normals(x, self.T), np.zeros(self.n)
        for v in self.view.values():
            q, z = (a.numpy().astype(float) for a in self.project(v, _f(x)))
            L = self.layer(v, 0.3)
            front = _visible(q, z, self.Tm, L)[3].reshape(L.h, L.w)
            at = L.pixels(q)
            ij = np.clip(np.rint(at).astype(int), 0, [L.w - 1, L.h - 1])
            see = (z > front[ij[:, 1], ij[:, 0]] - 0.6) & ((at > 0) & (at < [L.w - 1, L.h - 1])).all(1)
            best = np.maximum(best, see * np.einsum("ni,ni->n", v["R"].numpy()[:, 2].astype(float), n))
        return best

    @staticmethod
    def sample(I: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.grid_sample(I, at / HALF, mode="bilinear", padding_mode="border", align_corners=False)

    def region(self, v: dict, x: torch.Tensor, rho: float, more: float = 4.0) -> torch.Tensor:
        """The part of the picture that is about the ear, fading out over 4 mm."""
        q = self.project(v, x)[0].detach().numpy()[self.own]
        lo, hi = q.min(0), q.max(0)
        far = np.abs(self.layer(v, rho).grid().numpy() - (lo + hi) / 2) - (hi - lo) / 2 - more
        return _f(1 - ramp(0, 4, far.max(2)))


def warped(p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Where the photograph has what the sculpt shows at `p`: shifted, sized and turned by the first four of `w`, and bent by the rest."""
    a, c, s = torch.exp(w[2]), torch.cos(w[3]), torch.sin(w[3])
    q = torch.stack([a * (c * p[..., 0] - s * p[..., 1]) + w[0], a * (s * p[..., 0] + c * p[..., 1]) + w[1]], -1)
    if len(w) == 4:
        return q
    t = (p + HALF) / (2 * HALF) * (BEND - 3)
    i = t.detach().floor().clamp(0, BEND - 4)
    f = (t - i)[..., None]
    b = torch.cat([(1 - f) ** 3, 3 * f**3 - 6 * f**2 + 4, -3 * f**3 + 3 * f**2 + 3 * f + 1, f**3], -1) / 6
    at = (i[..., 1:2, None] + torch.arange(4)[:, None]) * BEND + i[..., 0:1, None] + torch.arange(4)
    g = w[4:].view(BEND * BEND, 2)[at.long()]
    return q + (g * (b[..., 1, :, None] * b[..., 0, None, :])[..., None]).sum((-3, -2))


def _fair(w: torch.Tensor) -> torch.Tensor:
    """No photograph knows the ear's true size better than the others, so what they are off by together is not theirs but the ear's."""
    return torch.cat([w[:, :2], w[:, 2:3] - w[:, 2].mean(), w[:, 3:]], 1)


def _apart(I: torch.Tensor, N: torch.Tensor) -> torch.Tensor:
    return ((I[..., :3] - N[..., :3]) ** 2).sum(2) + 0.5 * (I[..., 3] - N[..., 3]) ** 2


def _head_modes(skin: Skin) -> np.ndarray:
    """The body model's own ways for heads to differ, on the skin's points."""
    if not hasattr(skin, "head_modes"):
        head, body = skin.adapter.compute_head_correspondence()
        h = np.load(DEFAULT_GNM_HEAD_NPZ, allow_pickle=True)
        B = h["vertex_identity_basis"].astype(np.float32)[[str(n).startswith("head") for n in h["identity_names"]]]
        re = np.full(skin.adapter.num_vertices, -1)
        re[skin.index] = np.arange(len(skin.index))
        ok = re[body] >= 0
        skin.head_modes = np.zeros((len(B), len(skin.index), 3), np.float32)
        skin.head_modes[:, re[body][ok]] = B[:, head[ok]]
    return skin.head_modes


def _onto(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Size, turn and shift that take `a` onto `b`."""
    ma, mb = a.mean(0), b.mean(0)
    U, D, V = np.linalg.svd((a - ma).T @ (b - mb))
    s = np.array([1, 1, np.sign(np.linalg.det(U @ V))])
    R, k = (U * s @ V).T, (D * s).sum() / ((a - ma) ** 2).sum()
    return k, R, mb - k * R @ ma


def _turn(w: torch.Tensor) -> torch.Tensor:
    a = torch.sqrt((w * w).sum() + 1e-12)
    k, o = w / a, torch.zeros(())
    K = torch.stack([torch.stack([o, -k[2], k[1]]), torch.stack([k[2], o, -k[0]]), torch.stack([-k[1], k[0], o])])
    return torch.eye(3) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)


def find(ear: Ear, x: np.ndarray, far: float = 14.0, rho: float = 0.9, sigma: float = 2.4) -> tuple[np.ndarray, np.ndarray]:
    """Where the ear is, before any fitting: each photograph is slid over the sculpt's picture until the two agree best.

    Returns how far the ear itself has to move, and what is left for each photograph (all mm). Most photographs agree on
    the first; one that does not, because the head was turned a little in it, keeps the difference to itself.
    """
    n, reach, slid = _point_normals(_f(x), ear.Tt), int(np.ceil(far / rho)), []
    size = int(round(2 * HALF / rho))
    g = (torch.arange(size).float() + 0.5) * rho - HALF
    whole = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1)
    for v in ear.view.values():
        I, _, _ = ear.compare(v, _f(x), n, rho, sigma, torch.zeros(4))
        m = ear.region(v, _f(x), rho, 0.0)
        N = torch.nn.functional.pad(ear.sample(ear.wanted(v, sigma), whole[None]), (reach,) * 4, mode="replicate")
        j, i = (int(round((float(a) + HALF) / rho)) for a in ear.layer(v, rho).at)
        N = N[:, :, i : i + I.shape[0] + 2 * reach, j : j + I.shape[1] + 2 * reach]
        off = (torch.nn.functional.conv2d((N**2).sum(1, keepdim=True), m[None, None]) - 2 * torch.nn.functional.conv2d(N, (I * m[..., None]).permute(2, 0, 1)[None]))[0, 0]
        off = off / m.sum() + (I**2).sum(2).mul(m).sum() / m.sum()
        a = np.unravel_index(int(off.argmin()), off.shape)
        slid.append((np.array(a[::-1]) - reach) * rho - v["shown"]["shift"])
    P, trust, move = np.stack([v["P"].numpy()[ear.own].mean(0) for v in ear.view.values()]).astype(float), np.array([TRUST[n] for n in ear.view]), np.zeros(3)
    slid = np.stack(slid)
    for _ in range(30):  # the place most of them agree on, not the mean of all
        w = trust / np.maximum(np.linalg.norm(slid - P @ move, axis=1), 0.7)
        move = np.linalg.solve(np.einsum("v,vki,vkj->ij", w, P, P) + 1e-4 * np.eye(3), np.einsum("v,vki,vk->i", w, P, slid))
    return move, slid - P @ move


def fit_model(ear: Ear, modes: int = 48, plan=((0.9, 2.5, 60), (0.6, 1.2, 50), (0.45, 0.6, 40)), log=print) -> tuple[np.ndarray, torch.Tensor]:
    """The ear within what the body model knows of ears, with its place, size and tilt on the head. Plan: grid mm, blur mm, steps."""
    t0, use, own = time.monotonic(), np.unique(ear.W.indices), ear.own
    W = ear.W[:, use]
    X = np.asarray(W @ ear.skin.v0.numpy().astype(float)[use]) * MM
    B = np.stack([np.asarray(W @ b) for b in _head_modes(ear.skin)[:, use].astype(float)]) * MM
    # Take place, size and tilt out of the modes: those are found on their own.
    a = X - X[own].mean(0)
    A = np.concatenate([np.repeat(np.eye(3)[None], len(a), 0), np.stack([np.cross(e, a) for e in np.eye(3)], 2), a[:, :, None]], 2)
    B = B - np.einsum("nij,kj->kni", A, B[:, own].reshape(len(B), -1) @ np.linalg.pinv(A[own].reshape(-1, 7)).T)
    U, _, _ = np.linalg.svd(B[:, own].reshape(len(B), -1), full_matrices=False)
    k, R, t = _onto(X[own], ear.x[own])
    mid = X[own].mean(0)
    X0, M, at = _f(k * (X - mid) @ R.T), _f(k * np.einsum("kj,jni->kni", U[:, :modes].T, B) @ R.T), _f(k * R @ mid + t)
    c, w, size = (torch.zeros(s, requires_grad=True) for s in (modes, 3, 1))
    names = list(ear.view)
    warp = torch.zeros(len(names), 4)
    warp[:, :2] = _f(np.stack([ear.view[n]["shown"]["shift"] for n in names]))
    warp0, (move, apart) = warp.clone(), find(ear, ear.x)
    warp[:, :2] += _f(apart)
    shift, raw = _f(move).requires_grad_(True), warp.requires_grad_(True)
    log(f"[ears] found {np.linalg.norm(move):.1f} mm from where it was; the photographs off by " + ", ".join(f"{n} {np.linalg.norm(a):.1f}" for n, a in zip(names, apart)) + " mm")
    soft = _f([SOFT.get(n, 1.5) for n in names])
    base, free = _f(ear.x), _f(ear.free)[:, None]
    shape = lambda: base + free * ((X0 + torch.einsum("k,kni->ni", c, M)) * torch.exp(size) @ _turn(w).T + at + shift - base)
    rates = ((c, 0.06), (w, 0.006), (shift, 0.12), (size, 0.004), (raw, 0.03))
    opt = torch.optim.Adam([{"params": [p], "lr": lr} for p, lr in rates])
    for stage, (rho, sigma, steps) in enumerate(plan):
        region, vis = {n: ear.region(ear.view[n], shape(), rho) for n in names}, {}
        for it in range(steps):
            for g, (_, lr) in zip(opt.param_groups, rates):
                g["lr"] = lr * (1 - 0.8 * it / steps) * (1 if stage == 0 else 0.5)
            x, warp = shape(), _fair(raw)
            n, loss, off = _point_normals(x, ear.Tt), 0, {}
            for i, m in enumerate(names):
                v = ear.view[m]
                I, N, vis[m] = ear.compare(v, x, n, rho, sigma, warp[i], vis[m] if it % 3 and m in vis else None)
                r = _apart(I, N)
                e = (r / (1 + 2 * r) * region[m]).sum() / region[m].sum()
                off[m], loss = float(e), loss + TRUST[m] * e
                if v["marks"]:
                    idx, uv, spread = v["marks"]
                    d = ((warped(ear.project(v, x)[0][idx], warp[i]) - uv) ** 2).sum(1) / (1.2**2 + spread**2)
                    loss = loss + 0.02 * TRUST[m] * (d / (1 + d / 9)).mean() * (1.0 if stage == 0 else 0.3)
            tight = torch.log1p(((warp[:, :2] - warp0[:, :2]) ** 2).sum(1) / soft**2) + ((warp[:, 2] / 0.01) ** 2 + (warp[:, 3] / 0.012) ** 2) / soft**2
            loss = loss + 0.0002 * (c**2).sum() + 0.0004 * tight.sum() + 0.02 * (w**2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        log(f"[ears model {stage}] " + " ".join(f"{k} {v:.4f}" for k, v in off.items()) + f"  shape {float(c.norm()):.1f}, moved {float(shift.norm()):.1f} mm, turned {np.degrees(float(w.norm())):.1f} deg, size {float(torch.exp(size)):.3f}, {time.monotonic() - t0:.0f}s")
    return shape().detach().numpy().astype(float), warp.detach()


def _stiffness(x: np.ndarray, T: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Stiffness and area of the skin as a sheet, so that smooth means smooth for each millimetre and not for each point."""
    n = len(x)
    A = sum(np.bincount(T[:, k], np.linalg.norm(_faces(x, T), axis=1) / 6, n) for k in range(3))
    K = sparse.csr_matrix((n, n))
    for k in range(3):
        i, j, o = T[:, (k + 1) % 3], T[:, (k + 2) % 3], T[:, k]
        a, b = x[i] - x[o], x[j] - x[o]
        c = np.clip((a * b).sum(1) / np.maximum(1e-9, np.linalg.norm(np.cross(a, b), axis=1)), 0.02, 20) / 2
        K = K + sparse.coo_matrix((np.r_[c, c], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
    return sparse.diags(np.asarray(K.sum(1)).ravel()) - K, np.maximum(A, np.median(A) * 0.05)


def follow(ear: Ear, y: np.ndarray, r: np.ndarray | None = None) -> np.ndarray:
    """The skin round the ear (points `r`) goes with it as an elastic sheet would. Beyond `SHAPE` it only slides along the head."""
    r, out = np.flatnonzero(ear.move & ~ear.own) if r is None else r, y.copy()
    d = _sheet(ear, r, np.where(ear.move[:, None], y - ear.x, 0))
    out[r] = ear.x[r] + d - ((1 - ear.free[r]) * (d * ear.up[r]).sum(1))[:, None] * ear.up[r]
    return on_head(ear, out)


def on_head(ear: Ear, y: np.ndarray) -> np.ndarray:
    """Skin that may only slide lies on the head as it was, and by how much the skin nearer the ear stands off it dies away without a bend.

    Sliding straight on lifts skin off wherever the head is round: by a third of a millimetre behind the jaw, which showed as a ring round the ear.
    """
    r, out = np.flatnonzero(ear.move & ~ear.own & (ear.far > 0.0)), y.copy()
    off = np.zeros_like(y)
    on = _nearest(y[r], ear.x, ear.T[~ear.own[ear.T].any(1)], round_=ear.up)
    off[r] = y[r] - on
    fades = np.flatnonzero(ear.move & ~ear.own & (ear.far > 0.7 * SHAPE))
    off[fades] = _sheet(ear, fades, np.where((ear.far > 0.7 * SHAPE)[:, None], 0, off))
    out[r] = on + off[r]
    return out


def plain(ear: Ear, y: np.ndarray) -> np.ndarray:
    """Beside the ear the skin runs from the head to the ear's edge without a shape of its own. What was there belonged to the ear as it stood before."""
    r, out = np.flatnonzero((ear.free > 0) & ~ear.own), y.copy()
    out[r] = _sheet(ear, r, y)
    return out


def relax(ear: Ear, y: np.ndarray) -> np.ndarray:
    """Spread the skin round the ear evenly again, without changing the shape it has been given."""
    loose = ear.move & (~ear.own | ear.skirt)
    y = on_head(ear, y)
    r, out = np.flatnonzero(loose), y.copy()
    out[r] = _nearest(follow(ear, y, r)[r], y, ear.T[loose[ear.T].any(1)], round_=_np_normals(y, ear.T))
    return on_head(ear, out)


def _sheet(ear: Ear, r: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The values at points `r` that let the skin bend least, given those round them. At the ear's edge it may turn as it likes."""
    if len(r) not in ear.sheets:
        K, A = _stiffness(ear.x, ear.T)
        skin, h = ~ear.own, np.setdiff1d(np.arange(ear.n), r)
        skin[r] = True
        K = K[np.flatnonzero(skin)]
        B = (K.T @ sparse.diags(1 / A[skin]) @ K).tocsr()[r]
        ear.sheets[len(r)] = h, splu(B[:, r].tocsc()), B[:, h]
    h, lu, B = ear.sheets[len(r)]
    return lu.solve(-B @ d[h])


def spread(ear: Ear, y: np.ndarray, rounds: int = 25, step: float = 0.5, even: float = 0.0, slack: float = 1.2) -> np.ndarray:
    """Let the points slide over the ear, its shape kept, until they lie evenly.

    A lobe that hangs free takes its back from a narrow strip of the body model. Left there, those few points can only
    fold; the skin beside it has plenty. `even`: 0 keeps the model's own differences in fineness on the ear, 1 none.
    """
    v, r = np.asarray(ear.W @ ear.skin.v0.numpy().astype(float)) * MM, np.flatnonzero(ear.move)
    i, j = ear.E.T
    rest, on = np.maximum(np.linalg.norm(v[i] - v[j], axis=1), 0.1), ear.own[ear.E].all(1)
    rest *= np.median(np.linalg.norm(y[i] - y[j], axis=1)[on] / rest[on])  # an ear larger than the model's is not stretched
    rest[on] *= (np.median(rest[on]) / rest[on]) ** even
    T, tree, facing = ear.T, cKDTree(y[ear.T].mean(1)), _unit(_faces(y, ear.T))
    pull = lambda p: np.linalg.norm(p[i] - p[j], axis=1) / rest
    cost = lambda p: float((np.maximum(pull(p) - slack, 0) ** 4 * rest**2).sum())
    p, now = y.copy(), cost(y)
    for _ in range(rounds):
        n, l = _np_normals(p, T)[r], np.minimum(pull(p), 6)
        w = np.maximum(l - slack, 0) ** 3 / l + 1e-3  # what is stretched twice as far pulls eight times as hard
        K = sparse.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (ear.n, ear.n)).tocsr()
        K = (sparse.diags(np.asarray(K.sum(1)).ravel()) - K).tocsr()[r]
        g, K, size = -(K @ p), K[:, r], K[:, r].diagonal()[:, None]
        in_skin = lambda d: d - (d * n).sum(1, keepdims=True) * n
        # Conjugate gradients that never leave the skin's own plane at any point.
        d, g = np.zeros_like(g), in_skin(g)
        z = in_skin(g / size)
        q, gz = z, (g * z).sum()
        for _ in range(40):
            h = in_skin(K @ q + 0.02 * size * q)
            a = gz / (q * h).sum()
            d, g = d + a * q, g - a * h
            z = in_skin(g / size)
            gz, last = (g * z).sum(), gz
            q = z + gz / last * q
        while step > 0.03:
            new = p.copy()
            new[r] = _nearest(p[r] + d * np.minimum(1, step / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)), y, T, tree=tree, along=(n, facing))
            if (then := cost(new)) < now:
                break
            step /= 2
        else:
            break
        p, now = new, then
    return p


def _nearest(p: np.ndarray, x: np.ndarray, T: np.ndarray, tries: int = 16, tree: cKDTree | None = None, along: tuple | None = None, round_: np.ndarray | None = None) -> np.ndarray:
    """The nearest point to each `p` on the triangles; with `along`, the normals of both, only on those that face its way.

    With `round_`, the normals of the points `x`, the triangles are taken as the round skin they stand for. Points that slide over flat ones sink a hundredth of a millimetre
    between the corners, and in a low light that shows as a ring where the sliding ends.
    """
    a, b, c = x[T[:, 0]], x[T[:, 1]], x[T[:, 2]]
    k = (tree or cKDTree((a + b + c) / 3)).query(p, tries)[1]
    a, b, c, q = a[k], b[k], c[k], p[:, None]
    dot = lambda u, v: (u * v).sum(-1)
    away = 0 if along is None else np.where((along[1][k] * along[0][:, None]).sum(-1) > 0.2, 0, 1e3)
    n = np.cross(b - a, c - a)
    nn = np.maximum(dot(n, n), 1e-18)
    w2, w1 = dot(np.cross(b - a, q - a), n) / nn, dot(np.cross(q - a, c - a), n) / nn
    best = a + w1[..., None] * (b - a) + w2[..., None] * (c - a)
    inside = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1)
    dist = np.where(inside, ((best - q) ** 2).sum(-1), np.inf)
    for u, v in ((a, b), (b, c), (c, a)):
        t = np.clip(dot(q - u, v - u) / np.maximum(dot(v - u, v - u), 1e-18), 0, 1)
        e = u + t[..., None] * (v - u)
        d = ((e - q) ** 2).sum(-1)
        best, dist = np.where((d < dist)[..., None], e, best), np.minimum(d, dist)
    i = (dist + away).argmin(1)
    rows = np.arange(len(p))
    if round_ is None:
        return best[rows, i]
    q, t = best[rows, i], T[k[rows, i]]
    a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
    n = np.cross(b - a, c - a)
    nn = np.maximum(dot(n, n), 1e-18)
    w2, w1 = dot(np.cross(b - a, q - a), n) / nn, dot(np.cross(q - a, c - a), n) / nn
    w = np.stack([1 - w1 - w2, w1, w2], 1)
    lift = sum(w[:, j, None] * dot(x[t[:, j]] - q, round_[t[:, j]])[:, None] * round_[t[:, j]] for j in range(3))
    return q + 0.75 * lift


SOFT = {"west": 0.4, "east": 0.4}  # mm a photograph may be off before it costs; 1.5 for all but the side views


class _Smooth(torch.autograd.Function):
    """A field over the skin made smooth over a distance: (area + reach^2 stiffness)^-1 area."""

    @staticmethod
    def forward(ctx, u, lu, area, times):
        ctx.lu, ctx.area, ctx.times, u = lu, area, times, u.detach().numpy().astype(float)
        for _ in range(times):
            u = lu.solve(area[:, None] * u)
        return _f(u)

    @staticmethod
    def backward(ctx, g):
        g = g.numpy().astype(float)
        for _ in range(ctx.times):
            g = ctx.area[:, None] * ctx.lu.solve(g)
        return _f(g), None, None, None


def _facing_pairs(x: np.ndarray, n: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Skin close to other skin that is not its neighbour: +1 face to face across a fold, -1 back to back through the ear."""
    a, b = cKDTree(x).query_pairs(reach, output_type="ndarray").T
    k = (n[a] * n[b]).sum(1) < -0.3
    a, b = a[k], b[k]
    d = x[b] - x[a]
    s = 0.5 * ((d * n[a]).sum(1) - (d * n[b]).sum(1))
    k = np.abs(s) > 0.45 * np.linalg.norm(d, axis=1)
    return a[k], b[k], np.sign(s[k])


def _hinges(T: np.ndarray, move: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pairs of triangles that share an edge which can move, and that edge."""
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    o = np.lexsort((e[:, 1], e[:, 0]))
    same = np.flatnonzero((e[o][1:] == e[o][:-1]).all(1))
    same = same[move[e[o][same]].any(1)]
    face = np.tile(np.arange(len(T)), 3)[o]
    return torch.as_tensor(face[same]), torch.as_tensor(face[same + 1]), torch.as_tensor(e[o][same])


# For the surface: grid mm, blur mm, smooth over mm, steps, step mm, how soon a mismatch counts as something else, how stiff
# the skin is against bending.
PLAN = (
    (0.9, 2.4, 8.0, 80, 0.4, 8.0, 3e-4),
    (0.6, 1.2, 5.0, 100, 0.35, 4.0, 3e-4),
    (0.6, 0.7, 3.0, 120, 0.25, 2.0, 1e-4),
    (0.4, 0.4, 1.6, 140, 0.15, 0.8, 3e-5),
    (0.3, 0.2, 0.8, 100, 0.12, 0.6, 3e-5),
)


def refine(ear: Ear, x: np.ndarray, warp: torch.Tensor, plan=PLAN, hole: dict | None = None, wall: float = 1.3, gap: float = 0.35, stiff: float = 0.0006, push: float = 3e-4, tight: float = 1e-3, hidden: float = 6.0, floor=0.75, times: int = 1, slip=dict(), quick=None, log=print) -> tuple[np.ndarray, torch.Tensor]:
    """Move the surface itself until its picture is the photograph's. `hole`: for a view, how surely each place of its window is a hole that says nothing."""
    t0, names, x = time.monotonic(), list(ear.view), _f(x)
    mv = np.flatnonzero(ear.move)
    at, up, held = torch.as_tensor(mv), _f(ear.up[mv]), _f(1 - ear.free[mv])[:, None]
    E = torch.as_tensor(ear.E[ear.move[ear.E].any(1)].astype(np.int64))
    ha, hb, he = _hinges(ear.T, ear.move)
    warp = torch.cat([warp, torch.zeros(len(names), 4 + 2 * BEND**2 - warp.shape[1])], 1)
    first, soft = warp.clone(), _f([SOFT.get(n, 0.8) for n in names])[:, None]
    haste = _f([(quick or {}).get(n, 1.0) for n in names])[:, None]
    for stage, (rho, sigma, reach, steps, rate, doubt, supple) in enumerate(plan):
        K, A = _stiffness(x.numpy().astype(float), ear.T)
        reach = reach * (2 ** (1 / times) - 1) ** 0.5  # the same waves are let through by half, however steep the filter
        area, far = A[mv], np.full(ear.n, reach)
        if hidden > reach:  # what no photograph shows only follows what it hangs on to
            far = np.sqrt(reach**2 + (hidden**2 - reach**2) * (1 - ramp(0.1, 0.35, ear.shown(x.numpy().astype(float)))))
        K = (K - sparse.diags(K.diagonal())).tocoo()
        K = sparse.coo_matrix((K.data * (far[K.row] ** 2 + far[K.col] ** 2) / 2, (K.row, K.col)), K.shape).tocsr()
        K = K - sparse.diags(np.asarray(K.sum(1)).ravel())
        lu = splu((sparse.diags(A[mv]) + K[mv][:, mv]).tocsc())
        even = _f(area / area.mean())[:, None]
        u, m1, m2 = torch.zeros(len(mv), 3, requires_grad=True), 0.0, 0.0
        raw = torch.zeros_like(warp, requires_grad=True)
        opt = torch.optim.Adam([raw], lr=0.015)
        # How much a bend at an edge curves the skin there, and over how much of it.
        patch = torch.linalg.cross(x[ear.Tt[:, 1]] - x[ear.Tt[:, 0]], x[ear.Tt[:, 2]] - x[ear.Tt[:, 0]]).norm(dim=1)
        patch = (patch[ha] + patch[hb]) / 6
        patch = patch.clamp_min(0.3 * float(patch.median()))
        across = (x[he[:, 0]] - x[he[:, 1]]).norm(dim=1) / (2 * patch)
        long = (x[E[:, 0]] - x[E[:, 1]]).norm(dim=1).clamp_min(0.15)
        base, region, vis, off = x.clone(), {n: ear.region(ear.view[n], x, rho) for n in names}, {}, {}
        for m, dark in (hole or {}).items():
            region[m] = region[m] * (1 - ear.sample(dark, warped(ear.layer(ear.view[m], rho).grid(), warp[names.index(m)])[None])[0, 0])
        for it in range(steps):
            d = _Smooth.apply(u, lu, area, times)
            y = base.index_add(0, at, d - held * (d * up).sum(1, keepdim=True) * up)
            n, loss, w = _point_normals(y, ear.Tt), 0, _fair(warp + haste * raw)
            for i in {it % len(names), (it + len(names) // 2) % len(names)}:  # two photographs at a time, all in turn
                m = names[i]
                v = ear.view[m]
                I, N, vis[m] = ear.compare(v, y, n, rho, sigma, w[i])
                r = _apart(I, N)
                e = (r / (1 + r / doubt) * region[m]).sum() / region[m].sum()
                off[m] = float(e)
                loss = loss + TRUST[m] * len(names) / 2 * (e + 0.5 * _skin_apart(ear, v, y, n, A, rho, sigma, w[i], vis[m]))
            l = (y[E[:, 0]] - y[E[:, 1]]).norm(dim=1) / long
            loss = loss + 0.02 * ((l - 1) ** 2).mean() + 0.16 * (torch.relu(0.35 - l) ** 2).mean()
            f = torch.linalg.cross(y[ear.Tt[:, 1]] - y[ear.Tt[:, 0]], y[ear.Tt[:, 2]] - y[ear.Tt[:, 0]])
            f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-9)
            curve = (2 * (1 - (f[ha] * f[hb]).sum(1)).clamp_min(1e-9)).sqrt() * across  # 1 / mm
            loss = loss + supple * (curve**2 * patch).sum() + tight * (torch.relu(curve - 1 / TIGHT) ** 2 * patch).sum()
            if it % 10 == 0:
                a, b, s = _facing_pairs(y.detach().numpy(), n.detach().numpy(), 1.4 * max(wall, gap))
                k = ear.move[a] | ear.move[b]
                close = [torch.as_tensor(z[k]) for z in (a, b, s)]
            if len(close[0]):
                a, b, s = close
                d, na, nb = y[b] - y[a], n[a].detach(), n[b].detach()
                room = 0.5 * ((d * na).sum(1) - (d * nb).sum(1)) * s
                loss = loss + push * (torch.relu(torch.where(s > 0, gap, wall) - room) ** 2).sum()
            loss = loss + 0.0004 * (((w[:, :2] - first[:, :2]) ** 2).sum() + ((w[:, 2:4] - first[:, 2:4]) ** 2).sum() / 0.012**2) + stiff * ((w[:, 4:] / soft) ** 2).sum()
            u.grad = None
            opt.zero_grad()
            loss.backward()
            with torch.no_grad():
                g = u.grad / even
                m1, m2 = 0.9 * m1 + 0.1 * g, 0.97 * m2 + 0.03 * g * g
                # The step is as long where little pulls as where much does, but it is one length over a whole neighbourhood.
                size = _f(lu.solve(area * m2.sum(1).numpy().astype(float))).clamp_min(0)
                step = rate * min(1, (it + 1) / 10) * (1 - 0.85 * max(0, it / steps - 0.4) / 0.6)
                u -= step * (m1 / (1 - 0.9 ** (it + 1))) / ((size / (1 - 0.97 ** (it + 1))).sqrt()[:, None] + 0.1 * size.quantile(floor).sqrt() + 1e-12)
            if stage < len(plan) - 1:
                opt.step()
        x, warp = y.detach().numpy().astype(float), w.detach()
        x = _f(relax(ear, x) if slip is None else spread(ear, x, **slip))
        log(f"[ears surface {stage}] " + " ".join(f"{k} {v:.4f}" for k, v in off.items()) + f"  moved {float((x - base).norm(dim=1)[ear.own].quantile(0.95)):.2f} mm at most, {time.monotonic() - t0:.0f}s")
    return x.numpy().astype(float), warp


def _skin_apart(ear: Ear, v: dict, y, n, area: np.ndarray, rho: float, sigma: float, w, vis) -> torch.Tensor:
    """Skin round the ear answers for its own area and not for the pixels it covers, or a step seen edge-on would cost nothing."""
    q, z = ear.project(v, y)
    L = ear.layer(v, rho)
    at = L.pixels(q.detach().numpy())
    ij, inside = np.clip(np.rint(at).astype(int), 0, [L.w - 1, L.h - 1]), ((at > 0) & (at < [L.w - 1, L.h - 1])).all(1)
    front = vis[3].reshape(L.h, L.w)
    front = cv2.erode(np.where(np.isfinite(front), front, -1e3).astype(np.float32), np.ones((3, 3)))
    seen = np.flatnonzero(ear.move & ~ear.own & inside & (z.detach().numpy() > front[ij[:, 1], ij[:, 0]] - 0.8))
    if not len(seen):
        return torch.zeros(())
    s = torch.as_tensor(seen)
    want = ear.sample(ear.wanted(v, sigma), warped(q[s], w)[None, None])[0, :, 0].T
    d = ((torch.einsum("nij,nj->ni", v["R"][s], n[s]) - want[:, :3]) ** 2).sum(1)
    return ((want[:, 3] > 0.9) * _f(area[seen]) * d / (1 + d / 4)).sum() / 2000


# ---------------------------------------------------------------- the canal

HOLLOW, FLOOR = 23858, 23851  # skin points of the left ear: behind the tragus, where the model has a hollow and a person a canal, and on the bowl's floor beside it
MOUTH = np.array([3.0, 3.9])  # half the width and height of a canal's mouth, mm
DEEP = 7.5  # mm of it that light can reach into


def _laid_flat(ear: Ear, x: np.ndarray, start: int, reach: float) -> np.ndarray:
    """Where the skin round a point lies from it when laid flat: mm toward the face and mm up. nan beyond `reach`."""
    n, near = _np_normals(x, ear.T), [[] for _ in range(ear.n)]
    for a, b in ear.E:
        near[a].append(b)
        near[b].append(a)

    def carry(f, a, b):  # the frame of one point, turned as the skin turns on the way to the next
        v = np.cross(a, b)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return f @ (np.eye(3) + K + K @ K / (1 + max(float(a @ b), -0.99))).T

    u, frame = np.full((ear.n, 2), np.nan), np.zeros((ear.n, 2, 3))
    fore = _unit(np.array([0, 0, 1]) - n[start][2] * n[start])
    up = np.cross(n[start], fore)
    frame[start] = fore, up * np.sign(up[1])
    u[start], heap, best, done = 0, [(0.0, start)], {start: 0.0}, set()
    while heap:
        far, i = heapq.heappop(heap)
        if i in done:
            continue
        done.add(i)
        if i != start:
            known = [j for j in near[i] if j in done and j != i]
            w, q = [], []
            for j in known:
                e = x[i] - x[j]
                l = max(1e-9, np.linalg.norm(e))
                g = (frame[j] + carry(frame[j], n[j], n[i])) @ e
                q.append(u[j] + g / max(1e-9, np.linalg.norm(g)) * l)
                w.append(1 / l)
            u[i] = np.average(q, axis=0, weights=w)
            p = min(known, key=lambda j: np.linalg.norm(u[j]))
            frame[i] = carry(frame[p], n[p], n[i])
        if far > reach:
            continue
        for j in near[i]:
            d = far + np.linalg.norm(x[j] - x[i])
            if j not in done and d < best.get(j, np.inf):
                best[j] = d
                heapq.heappush(heap, (d, j))
    # Every step adds a little error, so only the border keeps its place and the skin inside spreads itself evenly.
    ok = np.isfinite(u).all(1)
    border = np.zeros(ear.n, bool)
    border[ear.E[ok[ear.E].sum(1) == 1].ravel()] = True
    r, h = np.flatnonzero(ok & ~border), np.flatnonzero(ok & border)
    K = _stiffness(x, ear.T)[0].tocsr()
    u[r] = splu(K[r][:, r].tocsc()).solve(-K[r][:, h] @ u[h])
    return u


def black(ear: Ear, x: np.ndarray, warp: torch.Tensor, side: int) -> dict[str, torch.Tensor]:
    """How surely each place in the photograph from the side is a hole: 1 where it is black, 0 on lit skin and far from where canals are."""
    i, name = next((k, n) for k, n in enumerate(ear.view) if n in ("west", "east"))
    v = ear.view[name]
    bright = cv2.GaussianBlur((v["shown"]["picture"].astype(np.float32) / 255) ** 2.2 @ np.array([0.2126, 0.7152, 0.0722], np.float32), (0, 0), 1.5)
    at = warped(ear.project(v, _f(x))[0], warp[i])
    usual = float(ear.sample(_f(bright)[None, None], at[torch.as_tensor(ear.seen(v, x))][None, None]).median())
    g = (np.arange(PX) + 0.5) * 2 * HALF / PX - HALF
    far = np.hypot(*np.meshgrid(g - float(at[ear.spot(HOLLOW, side), 0]), g - float(at[ear.spot(HOLLOW, side), 1])))
    return {name: _f((1 - ramp(0.16, 0.30, bright / usual)) * (1 - ramp(8, 10, far)))[None, None]}


def _brink(skin, middle: np.ndarray, turn: np.ndarray, side: int) -> np.ndarray:
    """How far from the middle, in each direction along the skin, the wall that rises there ends in a free edge. inf where none does."""
    go = np.arange(0, 12, 0.25)
    out = skin(middle + go[None, :, None] * np.stack([np.cos(turn), np.sin(turn)], 1)[:, None])[..., 0] * side
    out = np.where(np.isfinite(out), out, np.nanmax(out, axis=1, keepdims=True))
    rise = np.gradient(out, go, axis=1)
    wall = rise.argmax(1)
    over = (rise < 0.5) & (np.arange(len(go)) >= wall[:, None])
    return np.where((rise.max(1) > 0.6) & over.any(1), go[over.argmax(1)], np.inf)


def canal(ear: Ear, x: np.ndarray, warp: torch.Tensor, side: int, hole: dict, *, lip: float = 0.8, slide: float = 5.0, fair: float = 25.0, log=print) -> np.ndarray:
    """Open the ear canal, which no normal map shows: where the photograph from the side is black, behind the tragus.

    The points round it slide in along the skin, so that its walls are no coarser than need be.
    """
    hollow, floor = ear.spot(HOLLOW, side), ear.spot(FLOOR, side)
    u = _laid_flat(ear, x, floor, 15.0)
    ok = np.isfinite(u).all(1)
    skin = LinearNDInterpolator(u[ok], x[ok])
    # The mouth begins where the photograph turns black, and ends inside the tragus, whose free edge stays as it is.
    (name, dark), = hole.items()
    v = ear.view[name]
    dark = ear.sample(dark, warped(ear.project(v, _f(x))[0], warp[list(ear.view).index(name)])[None, None])[0, 0, 0].numpy()
    dark = ear.seen(v, x) * ok * dark * _stiffness(x, ear.T)[1]
    size, k = dark.sum(), np.flatnonzero(dark > 0)
    if size < 2.0:
        log("[ears canal] the photograph shows none")
        return x
    k = k[np.argsort(u[k, 0])]
    rear, level = np.interp(0.05 * size, np.cumsum(dark[k]), u[k, 0]), dark[k] @ u[k, 1] / size
    wide = np.clip(_brink(skin, np.array([[rear, level]]), np.zeros(1), side)[0] - 2.0, 3.0, 2 * MOUTH[0])
    middle, half = np.array([rear + wide / 2, level]), np.array([wide / 2, MOUTH[1]])
    u = u - middle

    # Each point keeps its direction from the middle. Outside the mouth it slides toward it, and from its lip down the canal.
    l = np.maximum(np.linalg.norm(u, axis=1), 1e-6)
    d = u / l[:, None]
    turn = np.linspace(-np.pi, np.pi, 129)[:-1]
    ring = np.stack([np.cos(turn), np.sin(turn)], 1)
    brink = _brink(skin, middle, turn, side)
    oval = np.minimum(1 / np.linalg.norm(ring / half, axis=1), np.maximum(brink - 2.4, 1.0))
    around = lambda a, blur: np.interp(np.arctan2(d[:, 1], d[:, 0]), np.r_[turn, np.pi], (lambda b: np.r_[b, b[0]])(ndimage.gaussian_filter1d(a, blur, mode="wrap")))
    lips = around(oval, 4)
    still = lips + np.clip(around(np.minimum(brink, 99) - oval, 4), 0.6, slide)
    move = np.flatnonzero(ok & (l < still))
    d, lips, still = d[move], lips[move], still[move]
    end = 0.45 * MOUTH.mean()
    along = still - lips
    way = (1 - l[move] / still) * (along + DEEP + end)
    a = way > along
    y = skin(middle + d * np.maximum(still - way, lips)[:, None])
    axis = _unit(np.array([-0.85 * side, 0.12, 0.42]))  # inward, a little up and forward, as the outer third of a canal runs
    fore = _unit(np.array([0.0, 0, 1]) - axis[2] * axis)  # across the canal, toward the face
    up = np.cross(axis, fore) * np.sign(np.cross(axis, fore)[1])
    inward, h = _unit(skin(middle + d[a] * lips[a, None] * 0.8) - y[a]), way[a] - along[a]
    bend = np.clip(h / lip, 0, np.pi / 2)[:, None]
    full = DEEP - lip * np.pi / 2
    down = np.clip(h - lip * np.pi / 2, 0, full)[:, None]
    close = np.clip((h - DEEP) / end, 0, 1)[:, None] * np.pi / 2
    # Behind the lip the canal is an oval. Its rear wall goes on from the bowl's floor, so its front wall lies under the tragus.
    ring = ring * ndimage.gaussian_filter1d(oval, 4, mode="wrap")[:, None]
    rim = skin(middle + ring)
    rim = rim + lip * (_unit(skin(middle + ring * 0.8) - rim) + axis)
    across = np.stack([rim @ fore, rim @ up], 1)
    seat = np.array([across[:, 0].min() + MOUTH[0], (across[:, 1].min() + across[:, 1].max()) / 2])
    s = ramp(0, 3.5, down)
    p = y[a] + lip * (inward + axis)
    flat = (1 - s) * np.stack([p @ fore, p @ up], 1) + s * (seat + d[a] / np.linalg.norm(d[a] / MOUTH, axis=1, keepdims=True))
    flat = seat + (flat - seat) * (1 - 0.25 * down / full) * np.cos(close)
    deep = (1 - s[:, 0]) * (p @ axis) + s[:, 0] * (rim @ axis).mean() + down[:, 0] + 0.6 * end * np.sin(close[:, 0])
    y[a] = np.where(down > 0, flat[:, :1] * fore + flat[:, 1:] * up + deep[:, None] * axis, y[a] + lip * (inward * np.sin(bend) + axis * (1 - np.cos(bend))))
    good, new = np.isfinite(y).all(1), x.copy()
    new[move[good]] = y[good]
    # The skin was flat triangles while it was read, and slid most at the tragus' edge: lay all that moved smooth again.
    near = np.zeros(ear.n)
    near[move] = 1
    i, j = np.r_[ear.E[:, 0], ear.E[:, 1]], np.r_[ear.E[:, 1], ear.E[:, 0]]
    mean = sparse.diags(1 / np.maximum(np.bincount(i, minlength=ear.n), 1)) @ sparse.coo_matrix((np.ones(len(i)), (i, j)), (ear.n, ear.n))
    for _ in range(4):
        near = np.maximum(near, mean @ near)
    r = np.flatnonzero(near > 0.02)
    B = sparse.eye(ear.n) - mean
    B = (B.T @ sparse.diags(near) @ B).tocsr()  # bending, counted only where the skin moved
    new[r] = splu((sparse.eye(len(r)) + fair * B[r][:, r]).tocsc()).solve(new[r] - fair * (B[r] @ new - B[r][:, r] @ new[r]))
    log(f"[ears canal] {size:.0f} mm2 of the photograph are black behind the tragus; its mouth {wide:.1f} mm wide, {np.linalg.norm(u[hollow]):.1f} mm from the model's hollow; {int(a.sum())} points line it")
    return new


# ---------------------------------------------------------------- the whole step


def off_by(ear: Ear, x: np.ndarray, warp: torch.Tensor | None = None, rho: float = 0.3) -> dict[str, tuple[float, float]]:
    """Median and 90th percentile angle between sculpt and predicted normals over the ear, in each photograph (degrees)."""
    y, out = _f(x), {}
    n = _point_normals(y, ear.Tt)
    for i, (name, v) in enumerate(ear.view.items()):
        w = _f([*v["shown"]["shift"], 0, 0]) if warp is None else warp[i]
        if warp is None:  # let a sculpt that was never fitted here choose how far the photograph is off, as the fitted one may
            w = w.requires_grad_(True)
            opt, region, vis = torch.optim.Adam([w], lr=0.06), ear.region(v, y, 0.6), None
            for _ in range(40):
                I, N, vis = ear.compare(v, y, n, 0.6, 1.0, w, vis)
                r = _apart(I, N)
                loss = (r / (1 + r) * region).sum() / region.sum() + 0.0004 * ((w[2] / 0.01) ** 2 + (w[3] / 0.012) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            w = w.detach()
        with torch.no_grad():
            I, N, vis = ear.compare(v, y, n, rho, 0.0, w)
        shown = np.zeros(len(vis[3]), bool)
        shown[vis[0][ear.own[ear.Tm[vis[1]]].all(1)]] = True
        shown &= (N[..., 3] > 0.9).numpy().ravel()
        a = np.degrees(np.arccos(np.clip((_unit(I[..., :3].numpy()) * _unit(N[..., :3].numpy())).sum(2), -1, 1))).ravel()[shown]
        out[name] = round(float(np.median(a)), 1), round(float(np.percentile(a, 90)), 1)
    return out


def mend(ear: Ear, x: np.ndarray, log=print) -> np.ndarray:
    """Where skin has been pushed through skin, in the deepest grooves, lay it smooth from the skin round it until none is."""
    x, i, j = x.copy(), np.r_[ear.E[:, 0], ear.E[:, 1]], np.r_[ear.E[:, 1], ear.E[:, 0]]
    L = sparse.diags(np.bincount(i, minlength=ear.n).astype(float)) - sparse.coo_matrix((np.ones(len(i)), (i, j)), (ear.n, ear.n))
    B = (L.T @ L).tocsr()
    for k in range(10):
        bad = tangled(x, ear.T)
        if not len(bad):
            break
        log(f"[ears] {len(bad)} triangles cut through others, near {np.round(x[ear.T[bad]].mean((0, 1)), 0).tolist()} mm from the ear's middle; smoothed there")
        loose = np.zeros(ear.n, bool)
        loose[ear.T[bad]] = True
        for _ in range(2 + k):
            loose[j[loose[i]]] = True
        r, h = np.flatnonzero(loose & ear.move), np.flatnonzero(~(loose & ear.move))
        x[r] = splu(B[r][:, r].tocsc()).solve(-B[r][:, h] @ x[h])
    return x


def tangled(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    """The triangles that are cut by an edge of another."""
    p = x[T]
    c = p.mean(1)
    r = np.linalg.norm(p - c[:, None], axis=2).max(1)
    a, b = cKDTree(c).query_pairs(2 * np.percentile(r, 99.5), output_type="ndarray").T
    k = (np.linalg.norm(c[a] - c[b], axis=1) < r[a] + r[b]) & ~(T[a][:, :, None] == T[b][:, None]).any((1, 2))
    a, b = np.r_[a[k], b[k]], np.r_[b[k], a[k]]
    o, u, v = p[b, 0], p[b, 1] - p[b, 0], p[b, 2] - p[b, 0]
    n = np.cross(u, v)
    nn, hit = np.maximum((n * n).sum(1), 1e-30), np.zeros(len(a), bool)
    for i in range(3):
        e = p[a, (i + 1) % 3] - p[a, i]
        slope = (n * e).sum(1)
        s = (n * (o - p[a, i])).sum(1) / np.where(np.abs(slope) < 1e-18, 1e-18, slope)
        q = p[a, i] + s[:, None] * e - o
        s1, s2 = (np.cross(q, v) * n).sum(1) / nn, (np.cross(u, q) * n).sum(1) / nn
        hit |= (s > 0) & (s < 1) & (s1 > 0) & (s2 > 0) & (s1 + s2 < 1)
    return np.unique(np.r_[a[hit], b[hit]])


def ears(ws: Path, tag: str, skin: Skin, fine, x: np.ndarray, *, log=print) -> np.ndarray:
    """Return the resting points with both ears fitted to their photographs. Only ears and the skin round them change: its shape within `SHAPE`, its place within `REACH`.

    The detail step then has nothing left to do there, and `fine.free` tells it so.
    """
    ws, t0, threads = Path(ws), time.monotonic(), torch.get_num_threads()
    torch.set_num_threads(1)  # many small sums: more threads only wait for each other, five times slower on a busy machine
    cams, out = Cameras(ws, tag, skin, own=True), x.copy()
    weight = np.asarray(fine.P @ skin.groups["ears"].astype(float))
    for side in (1, -1):
        label = "left" if side > 0 else "right"
        own = (weight > 0.5) & (np.sign(x[:, 0]) == side)
        seen = look(ws, cams, skin, fine, x, own, side, log)
        if not {"west", "east"} & set(seen):
            log(f"[ears] no close-up shows the {label} ear from its side, so it stays as it was")
            continue
        ear = Ear(cams, skin, fine, x, own, seen)
        before = off_by(ear, ear.x)
        y, warp = fit_model(ear, log=log)
        y, warp = refine(ear, plain(ear, follow(ear, y)), warp, log=log)
        y = mend(ear, canal(ear, y, warp, side, black(ear, y, warp, side), log=log), log)
        after = off_by(ear, y, warp)
        y = on_head(ear, y)
        out[ear.id] = y / MM + ear.c
        fine.free[ear.id] *= 1 - ear.free
        log(f"[ears] {label} ear off its photographs by (median/90th percentile, degrees) " + ", ".join(f"{k} {before[k][0]}/{before[k][1]} -> {after[k][0]}/{after[k][1]}" for k in after))
    torch.set_num_threads(threads)
    log(f"[ears] {time.monotonic() - t0:.0f}s")
    return out


def main() -> None:
    from .detail import Fine

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--start", help="the fine resting skin to begin from, in the tag's folder (refined_rest.npy if there is one, else toes_rest.npy)")
    a = ap.parse_args()
    out, skin = a.workspace / a.tag, Skin()
    fine = Fine(skin)
    if (out / "free.npy").is_file():
        fine.free = np.load(out / "free.npy").astype(float)
    start = out / a.start if a.start else next(out / f for f in ("refined_rest.npy", "toes_rest.npy") if (out / f).is_file())
    np.save(out / "ears_rest.npy", ears(a.workspace, a.tag, skin, fine, np.load(start).astype(float)))
    np.save(out / "free_after_ears.npy", fine.free.astype(np.float32))


if __name__ == "__main__":
    main()
