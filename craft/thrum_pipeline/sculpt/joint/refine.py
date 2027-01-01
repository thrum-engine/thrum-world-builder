"""Move the skin until its own picture is the photograph's, in every close-up at once.

The steps before this one see a head as 400 pixels of a full-length photograph. A close-up shows it ten times larger, from
the same camera. Here the fine skin is drawn as each close-up sees it, normals and outline, and moved until the drawings
match. Pressing the normals on afterwards, as relief, only leaves ripples wherever a fold lies a millimetre beside its
place, because relief cannot carry a fold sideways.

- Pictures of one person never agree to the millimetre. Each may be bent a little, smoothly, and says by how much.
- Normals are sure of folds and less sure of the broad shape, so each picture's may lean slowly. The outlines hold that.
- Where one part passes in front of another, moving its edge covers or uncovers what lies behind it. So the wing of a
  nose or a lip is placed by its edge as well as by its slopes.
- A picture of a limb shows folds and knuckles, but not how the limb is turned. It is stood on the skin first.
- Points found on the faces keep the corners of eyes and mouth from sliding along the skin.
- A close-up is cut off somewhere, at the neck or a wrist. Where the full-length photograph goes on, its end is no outline.

Nothing is set by hand and no number depends on the person.

    python -m thrum_pipeline.sculpt.joint.refine workspace/joint/ciara2 --tag v8 [--parts head,arms,legs]
    python -m thrum_pipeline.sculpt.joint.refine workspace/joint/ciara2 --points     finds the face points first, once for a set of pictures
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
from scipy import sparse
from scipy.spatial import cKDTree

from .closeup import SIZE, predict
from .ears import Cameras, ramp
from .maps import extract_mask, extract_part
from .model import Skin

MM = 1000.0
# One pass each: fineness of the drawing, blur, how far a push spreads over the skin, steps, longest step (all mm), how
# soon a mismatch counts as something else, and the wavelength, over 2 pi, below which the skin would rather stay smooth.
PLAN = ((1.0, 2.0, 12.0, 60, 0.40, 1.0, 3.0), (0.6, 1.0, 5.0, 60, 0.20, 0.5, 1.2), (0.4, 0.4, 2.0, 80, 0.08, 0.25, 0.5))
RIM = 10.0  # mm over which the pull of an outline is spread at least
# How strongly outlines pull in each pass. They place the broad shape. Where pictures disagree by a millimetre about an edge, as they do under a chin, a
# strong pull in the finer passes would press a flat into skin that every picture shows round.
OUTLINE = (1.0, 0.25, 0.25)
STIFF = 24.0  # how dear it is for a picture to bend differently from place to place
BEND, LEAN = 28.0, 5  # mm between the points of the grid by which a picture may be bent; points a side of the one by which its normals may lean
GROUPS = {"head": ("head", "neck"), "arms": tuple(f"{s}_{p}" for s in ("left", "right") for p in ("upper_arm", "elbow", "forearm", "hand")), "legs": tuple(f"{s}_{p}" for s in ("left", "right") for p in ("knee", "shin", "foot"))}
STEADY = 12.0  # mm over which a picture of a limb takes its slopes from the skin as it is
EDGE = 18.0  # mm inside a window's border over which the skin comes free, so that nothing steps where the pictures end


def listing(ws: Path) -> dict[str, dict]:
    """The close-ups to work from: the sharp pictures where there are any."""
    return json.loads(next(p for p in (ws / "maps" / "sharp.json", ws / "maps" / "closeup.json") if p.is_file()).read_text())


def find_points(ws: Path, skin: Skin, log=print) -> None:
    """Points of the face in every head picture where a face is found. Writes `maps/closeup_points.npz`; places are 0 to 1 across the picture."""
    from .portrait import face_points

    out = {}
    for name, e in listing(ws).items():
        if e["part"] != "head":
            continue
        rgb = np.asarray(Image.open(e["from"]).convert("RGB"))
        try:
            idx, at, sigma = face_points(rgb, skin)
        except RuntimeError as err:
            log(f"[refine] {name}: {err}")
            continue
        out |= {f"{name}_idx": idx, f"{name}_at": at / rgb.shape[1], f"{name}_sigma": sigma / rgb.shape[1]}
        log(f"[refine] {name}: {len(idx)} face points")
    np.savez(ws / "maps" / "closeup_points.npz", **out)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def read_normals(ws: Path, names: list[str], log=print) -> dict[str, np.ndarray]:
    """What the normal model says of each close-up, untouched: normals, then coverage. Kept beside the other maps."""
    listed, folder, net, out = listing(ws), ws / "maps" / "plain", None, {}
    folder.mkdir(exist_ok=True)
    for name in names:
        e, where = listed[name], folder / f"{name}.npz"
        stamp = f"{e['from']}:{Path(e['from']).stat().st_size}" + ("" if e["part"] == "head" else ":part")
        if where.is_file():
            z = np.load(where)
            if str(z["stamp"]) == stamp:
                out[name] = z["map"].astype(np.float32)
                continue
        if net is None:
            from .estimate import Sapiens

            net = Sapiens("normal", "1b")
        rgb = np.asarray(Image.open(e["from"]).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))
        mask = extract_mask(rgb) if e["part"] == "head" else extract_part(rgb)  # a limb or a neck runs out of the frame
        n = predict(net, rgb, mask, 0.68 if e["part"] == "head" else 0.5)
        out[name] = np.concatenate([n * mask[..., None], mask[..., None]], 2).astype(np.float32)
        np.savez(where, map=out[name].astype(np.float16), stamp=stamp)
        log(f"[refine] normals of {name}")
    if net is not None:
        net.close()
    return out


def with_say(ws: Path, e: dict, one: np.ndarray, ppm: float, own: bool = False) -> np.ndarray:
    """`one` with a last channel: 0 where the close-up is empty although the full-length photograph shows more of the person there, or where its mask says no.

    `own`: a picture with a camera of its own says nothing outside the part of it that was drawn, and there is no photograph to hold it against.
    """
    if own:
        x0, y0, x1, y1 = e.get("inside", (0, 0, 1, 1))
        g = (np.arange(one.shape[0]) + 0.5) / one.shape[0]
        say = ((g > y0 + 0.006) & (g < y1 - 0.006))[:, None] & ((g > x0 + 0.006) & (g < x1 - 0.006))[None]
        return np.concatenate([one, say[..., None].astype(np.float32)], 2)
    full = np.asarray(Image.open(ws / "maps" / f"{e['view']}_mask.png").convert("L")).astype(np.float32) / 255
    x, y, side = (float(v) for v in e["box"])
    size = one.shape[0]
    g = (np.arange(size, dtype=np.float32) + 0.5) * side / size - 0.5
    there = cv2.remap(full, *np.meshgrid(g + x, g + y), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    disk = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm / MM * ppm * size / side) + 1,) * 2)
    lost = cv2.morphologyEx(((there > 0.5) & (one[..., 3] < 0.5)).astype(np.uint8), cv2.MORPH_OPEN, disk(3.0))  # thinner than that is two outlines that differ
    say = 1 - cv2.dilate(lost, disk(4.0)).astype(np.float32)
    if "mask" in e:
        good = cv2.resize(np.asarray(Image.open(e["mask"]).convert("L")), (size, size), interpolation=cv2.INTER_NEAREST) > 127
        say *= 1 - cv2.dilate(((one[..., 3] > 0.5) & ~cv2.dilate(good.astype(np.uint8), disk(1.5)).astype(bool)).astype(np.uint8), disk(2.0)).astype(np.float32)
    return np.concatenate([one, say[..., None]], 2)


# ---------------------------------------------------------------- drawing
def raster(q: torch.Tensor, z: torch.Tensor, T: torch.Tensor, rho: float, px: int, half: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Which triangle each pixel shows (-1 for none) and how near it is. Nearer is larger; what faces away is not drawn."""
    p = ((q + half) / rho - 0.5)[T]
    lo, hi = torch.ceil(p.amin(1) - 1e-4).long().clamp_min(0), torch.floor(p.amax(1) + 1e-4).long().clamp_max(px - 1)
    d = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])
    t = torch.nonzero((hi >= lo).all(1) & (d < -1e-7))[:, 0]
    lo, hi, p, d = lo[t], hi[t], p[t], d[t]
    nx = hi[:, 0] - lo[:, 0] + 1
    n = nx * (hi[:, 1] - lo[:, 1] + 1)
    k = torch.repeat_interleave(torch.arange(len(t), device=q.device), n)
    j = torch.arange(len(k), device=q.device) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
    x, y = lo[k, 0] + j % nx[k], lo[k, 1] + torch.div(j, nx[k], rounding_mode="floor")
    a, b, c, dk = p[k, 0], p[k, 1], p[k, 2], d[k]
    w1 = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / dk
    w2 = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / dk
    ok = (w1 >= -1e-4) & (w2 >= -1e-4) & (w1 + w2 <= 1.0001)
    k, w1, w2, at = k[ok], w1[ok], w2[ok], (y * px + x)[ok]
    tr = T[t[k]]
    near = z[tr[:, 0]] * (1 - w1 - w2) + z[tr[:, 1]] * w1 + z[tr[:, 2]] * w2
    front = torch.full((px * px,), -torch.inf, device=q.device).scatter_reduce_(0, at, near, "amax")
    win = near >= front[at]
    tid = torch.full((px * px,), -1, dtype=torch.long, device=q.device)
    tid[at[win]] = t[k[win]]
    return tid, front


def edges(tid: torch.Tensor, front: torch.Tensor, rho: float, px: int) -> list[tuple]:
    """The pairs of pixels that lie either side of an edge: (axis, direction, the nearer, the farther)."""
    grid, out = torch.arange(px * px, device=tid.device).view(px, px), []
    for axis, (a, b) in enumerate(((grid[:, :-1], grid[:, 1:]), (grid[:-1], grid[1:]))):
        a, b = a.reshape(-1), b.reshape(-1)
        za, zb = front[a], front[b]
        jump = torch.nan_to_num((za - zb).abs(), nan=0.0, posinf=1e3) > 1.2 * rho + 0.35
        for sign, p, r, zp, zr in ((1.0, a, b, za, zb), (-1.0, b, a, zb, za)):
            k = jump & (zp > zr) & (tid[p] >= 0)
            out.append((axis, sign, p[k], r[k]))
    return out


def draw(q: torch.Tensor, n: torch.Tensor, T: torch.Tensor, tid: torch.Tensor, pairs: list, rho: float, px: int, half: float, rims: torch.Tensor | None = None, pull: float = 1.0) -> torch.Tensor:
    """Normals and coverage of every pixel, answering to the points `q` (mm in the window) and their normals. Edges answer to `rims`, the same points, as strongly as `pull` says."""
    at = torch.nonzero(tid >= 0)[:, 0]
    tr = T[tid[at]]
    p = q[tr]
    gx, gy = ((at % px).float() + 0.5) * rho - half, (torch.div(at, px, rounding_mode="floor").float() + 0.5) * rho - half
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    d = torch.where(d.abs() > 1e-6, d, torch.full_like(d, -1e-6))
    w1 = ((gx - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (gy - a[:, 1])) / d
    w2 = ((b[:, 0] - a[:, 0]) * (gy - a[:, 1]) - (gx - a[:, 0]) * (b[:, 1] - a[:, 1])) / d
    w = torch.stack([1 - w1 - w2, w1, w2], 1).clamp(-0.3, 1.3)
    m = (n[tr] * w[..., None]).sum(1)
    I = torch.zeros(px * px, 4, device=q.device).index_put((at,), torch.cat([m / m.norm(dim=1, keepdim=True).clamp_min(1e-6), torch.ones_like(m[:, :1])], 1))
    where = torch.full((px * px,), -1, dtype=torch.long, device=q.device)
    where[at] = torch.arange(len(at), device=q.device)
    mid = ((p if rims is None else rims[tr]) * w.detach()[..., None]).sum(1)
    move, J = pull * (mid - mid.detach()) / rho, I.detach()
    for axis, sign, f, r in pairs:
        g = (move[where[f], axis] * sign * 0.5)[:, None] * (J[f] - J[r])
        I = I.index_add(0, f, g).index_add(0, r, g)
    return I.view(px, px, 4)


def blur(I: torch.Tensor, sigma: float) -> torch.Tensor:
    """`I` is height, width, channels; `sigma` in pixels."""
    if sigma < 0.3:
        return I
    r = max(1, int(np.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=I.device).float() / sigma) ** 2)
    k = k / k.sum()
    x = torch.nn.functional.pad(I.permute(2, 0, 1)[:, None], (r, r, r, r), mode="replicate")
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(x, k[None, None, None]), k[None, None, :, None])[:, 0].permute(1, 2, 0)


def normals(x: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    f = torch.linalg.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    out = torch.zeros_like(x)
    for k in range(3):
        out = out.index_add(0, T[:, k], f)
    return out / out.norm(dim=1, keepdim=True).clamp_min(1e-12)


# ---------------------------------------------------------------- the skin as a sheet
class Smooth(torch.autograd.Function):
    """A push made smooth over the skin: (area + reach^2 stiffness)^-1 area."""

    @staticmethod
    def solve(sheet, b: torch.Tensor) -> torch.Tensor:
        M, inv = sheet
        x = inv * b
        r = b - M @ x
        z = inv * r
        p, rz = z, (r * z).sum(0)
        for _ in range(60):
            Mp = M @ p
            a = rz / (p * Mp).sum(0).clamp_min(1e-30)
            x, r = x + a * p, r - a * Mp
            z = inv * r
            new = (r * z).sum(0)
            p, rz = z + new / rz.clamp_min(1e-30) * p, new
        return x

    @staticmethod
    def forward(ctx, u, sheet, area):
        ctx.sheet, ctx.area = sheet, area
        return Smooth.solve(sheet, area * u)

    @staticmethod
    def backward(ctx, g):
        return ctx.area * Smooth.solve(ctx.sheet, g), None, None


class Rows:
    """A sparse matrix kept as rows of equal length, which every device can multiply."""

    def __init__(self, M: sparse.spmatrix, dev: torch.device) -> None:
        M = M.tocsr()
        n = np.diff(M.indptr)
        row, place = np.repeat(np.arange(M.shape[0]), n), np.arange(M.nnz) - np.repeat(M.indptr[:-1], n)
        at, by = np.zeros((M.shape[0], n.max()), np.int64), np.zeros((M.shape[0], n.max()), np.float32)
        at[row, place], by[row, place] = M.indices, M.data
        self.at, self.by = torch.as_tensor(at, device=dev), torch.as_tensor(by, device=dev)[..., None]

    def __matmul__(self, x: torch.Tensor) -> torch.Tensor:
        return (x[self.at] * self.by).sum(1)


def stiffness(x: np.ndarray, T: np.ndarray) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Stiffness and area at every point, so that smooth means smooth for each millimetre of skin."""
    n, f = len(x), np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])
    A = sum(np.bincount(T[:, k], np.linalg.norm(f, axis=1) / 6, n) for k in range(3))
    i, j, c = [], [], []
    for k in range(3):
        o, a, b = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = x[a] - x[o], x[b] - x[o]
        w = np.clip((u * v).sum(1) / np.maximum(1e-9, np.linalg.norm(np.cross(u, v), axis=1)), 0.02, 20) / 2
        i, j, c = [*i, a, b], [*j, b, a], [*c, w, w]
    W = sparse.coo_matrix((np.concatenate(c), (np.concatenate(i), np.concatenate(j))), (n, n)).tocsr()
    return (sparse.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr(), np.maximum(A, np.median(A) * 0.05)


# ---------------------------------------------------------------- one close-up
class Shot:
    """A close-up as the skin's window: where each point lands in it, in mm from its middle, and what the photograph shows."""

    def __init__(self, name: str, entry: dict, picture: np.ndarray, cams: Cameras, W: sparse.csr_matrix, x: np.ndarray, dev: torch.device) -> None:
        self.name, self.part, self.view = name, entry["part"], entry["view"]
        ppm = float(cams.of[self.view][3][3])
        x0, y0, side = (float(v) for v in entry["box"])
        self.wide = side / ppm * MM
        self.half = self.wide / 2
        P, p, z, z0, R = cams.maps(self.view, W, x)
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
        c = x.mean(0)
        self.c = c
        self.P, self.p = f(P / ppm), f(((np.einsum("nij,j->ni", P, c) + p + 0.5 - [x0, y0]) / ppm) * MM - self.half)
        self.z, self.z0, self.R = f(z), f((z @ c + z0) * MM), f(R)
        self.want = f(picture).permute(2, 0, 1)[None]
        self.blurred: dict = {}
        n = max(5, round(self.wide / BEND) + 1)
        self.apart = self.wide / (n - 1)
        self.bend = torch.zeros(1, 2, n, n, device=dev, requires_grad=True)  # mm
        self.lean = torch.zeros(1, 2, LEAN, LEAN, device=dev, requires_grad=True)  # radians, about x and y
        self.marks, self.trust, self.tilted = None, 1.0, 0.0

    def add_marks(self, idx: np.ndarray, at: np.ndarray, sigma: np.ndarray, dev: torch.device) -> None:
        """Points of the skin found in the picture: where (0 to 1 across it) and how unsure (the same)."""
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
        self.marks = torch.as_tensor(idx.astype(np.int64), device=dev), f(at * self.wide - self.half), f(np.maximum(sigma * self.wide, 0.4))

    def project(self, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Points in mm round the middle of the skin that is worked on -> place in the window and nearness, mm."""
        return torch.einsum("nij,nj->ni", self.P, y) + self.p, (self.z * y).sum(1) + self.z0

    def wanted(self, sigma: float, rho: float, px: int) -> torch.Tensor:
        """The photograph's normals, coverage and say on this drawing's grid, bent and leaning as far as it has been found to."""
        if sigma not in self.blurred:
            size = self.want.shape[-1]
            self.blurred[sigma] = blur(self.want[0].permute(1, 2, 0), sigma / self.wide * size).permute(2, 0, 1)[None]
        g = (torch.arange(px, device=self.want.device).float() + 0.5) * rho / self.half - 1
        gy, gx = torch.meshgrid(g, g, indexing="ij")
        spread = lambda a: torch.nn.functional.interpolate(a, (px, px), mode="bicubic", align_corners=True)
        at = torch.stack([gx, gy], -1)[None] + spread(self.bend).permute(0, 2, 3, 1) / self.half
        N = torch.nn.functional.grid_sample(self.blurred[sigma], at, mode="bilinear", padding_mode="border", align_corners=False)
        a = spread(self.lean)
        x, y, z = N[:, 0], N[:, 1], N[:, 2]
        return torch.stack([x + a[:, 1] * z, y - a[:, 0] * z, z - a[:, 1] * x + a[:, 0] * y, N[:, 3], N[:, 4]], -1)[0]

    @torch.no_grad()
    def stand_on(self, y: torch.Tensor, n: torch.Tensor, T: torch.Tensor, dull: torch.Tensor, rho: float = 1.0) -> None:
        """Turn the photograph's normals so that over some centimetres they say what the skin says already.

        In a picture of a piece of an arm nothing shows which way is down or how far it is turned, and the normal model guesses: from below or behind it can be
        out by 40 degrees, all in one direction. Folds, tendons and knuckles are right all the same. The full-length photographs, which see the whole
        person, have settled the broad shape before. A picture that has to be turned far counts for less.
        """
        px = int(round(self.wide / rho))
        step = self.wide / px
        q, z = self.project(y)
        tid, _ = raster(q, z, T, step, px, self.half)
        I = draw(q, torch.einsum("nij,nj->ni", self.R, n), T, tid, [], step, px, self.half)
        N = torch.nn.functional.interpolate(self.want, (px, px), mode="area")[0].permute(1, 2, 0)
        both = (I[..., 3] * (N[..., 3] > 0.98) * (N[..., 4] > 0.98) * (1 - dull[tid.clamp_min(0)].view(px, px)))[..., None]
        unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        wide = lambda v: blur(v * both, STEADY / step) / blur(both, STEADY / step).clamp_min(1e-3)
        a, b, sure = unit(wide(I[..., :3])), unit(wide(N[..., :3])), blur(both, STEADY / step)
        axis, c = torch.linalg.cross(b, a), (a * b).sum(-1, keepdim=True).clamp(-0.9, 1)
        turn = torch.cat([axis, c], -1) * (sure > 0.05)
        turn = turn + torch.tensor([0, 0, 0, 1.0], device=y.device) * (sure <= 0.05)
        here = both[..., 0] > 0.5
        self.tilted = float(torch.rad2deg(torch.arccos(c[..., 0][here].clamp(-1, 1))).median()) if here.any() else 0.0
        self.trust = float(np.exp(-((self.tilted / 25.0) ** 2)))
        size = self.want.shape[-1]
        turn = torch.nn.functional.interpolate(turn.permute(2, 0, 1)[None], (size, size), mode="bilinear", align_corners=False)
        w, c, v = turn[:, :3], turn[:, 3:], self.want[:, :3]
        across = torch.linalg.cross(w, v, dim=1)
        self.want[:, :3] = v * c + across + w * (w * v).sum(1, keepdim=True) / (1 + c)  # Rodrigues, with the sine and cosine at hand
        self.blurred.clear()

    def held(self) -> torch.Tensor:
        """The price of bending and leaning: small and smooth is cheap."""
        rough = lambda a: ((a[..., 1:, :] - a[..., :-1, :]) ** 2).mean() + ((a[..., 1:] - a[..., :-1]) ** 2).mean()
        return 0.0010 * (self.bend**2).mean() + STIFF * rough(self.bend / self.apart) + 1.5 * (self.lean**2).mean() + 8.0 * rough(self.lean)


# ---------------------------------------------------------------- the step
def may_move(cams: Cameras, skin: Skin, fine, x: np.ndarray, parts: tuple[str, ...], listed: dict) -> tuple[np.ndarray, ...]:
    """How far each point may move (all the way on the parts themselves, not at all in linings, eyes and ears), what shows in any window, linings and ears."""
    share = np.max([fine.P @ _belongs(skin, p) for p in parts], 0)
    lining = np.clip(fine.P @ (skin.cavity | (skin.groups["eyes"] > 0.5)).astype(float), 0, 1)
    ear = np.clip(fine.P @ skin.groups["ears"].astype(float), 0, 1) if "head" in parts else np.zeros(len(x))
    free = ramp(0.02, 0.5, share) * (1 - lining) ** 2 * (1 - ear) ** 2
    if (ear > 0.5).any():  # a lobe that hangs a little higher in the picture must not pull the cheek up with it; `ears.py` lays this skin
        free = free * ramp(1.0, 10.0, cKDTree(x[ear > 0.5]).query(x)[0] * MM)
    # Everything that shows in a window is drawn, moving or not.
    shows, within, lands = np.zeros(len(x), bool), np.zeros(len(x)), {}
    for e in listed.values():
        if e["view"] not in lands:
            P, p, *_ = cams.maps(e["view"], fine.P, x)
            lands[e["view"]] = np.einsum("nij,nj->ni", P, x) + p + 0.5
        at = (lands[e["view"]] - e["box"][:2]) / e["box"][2]
        shows |= ((at > -0.02) & (at < 1.02)).all(1)
        within = np.maximum(within, ramp(0, EDGE, np.minimum(at, 1 - at).min(1) * e["box"][2] / float(cams.of[e["view"]][3][3]) * MM))
    return free * within, shows, lining, ear


def refine(ws: Path, tag: str, skin: Skin, fine, x: np.ndarray, *, parts: tuple[str, ...] = ("head",), still: np.ndarray | None = None, plan=PLAN, without: tuple[str, ...] = (), log=print) -> tuple[np.ndarray, dict]:
    """The fine resting skin after its close-ups have had their say, and how far each picture was off.

    `still`: skin that is not to be touched. `without`: "points" or "outlines", to see what the result owes to them.
    """
    t0, dev = time.monotonic(), _device()
    listed = listing(ws)
    parts = tuple(p for g in parts for p in GROUPS.get(g, (g,)))
    names = [k for k, e in listed.items() if e["part"] in parts]
    if not names:
        return x, {}
    pictures = read_normals(ws, names, log)
    cams = Cameras(ws, tag, skin, own="head" in parts)
    f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)
    free, shows, lining, ear = may_move(cams, skin, fine, x, parts, {k: listed[k] for k in names})
    if still is not None:
        free = free * (1 - np.clip(still, 0, 1))
    ids = np.flatnonzero(shows)
    re = np.full(len(x), -1)
    re[ids] = np.arange(len(ids))
    T = re[fine.tris[shows[fine.tris].all(1)]]
    W, x0 = fine.P[ids], x[ids]
    c = x0.mean(0)
    shots = [Shot(k, listed[k], with_say(ws, listed[k], pictures[k], float(cams.of[listed[k]["view"]][3][3]), listed[k]["view"] in cams.own), cams, W, x0, dev) for k in names]
    found = ws / "maps" / "closeup_points.npz"
    if found.is_file() and "points" not in without:
        z, turned = np.load(found), normals(f(x0 - c), torch.as_tensor(T.astype(np.int64), device=dev))
        for s in shots:
            if f"{s.name}_idx" in z:
                idx = re[z[f"{s.name}_idx"]]
                # Where the skin turns away from the camera, a finder reports the edge it sees, not the place it was asked for.
                n = torch.einsum("nij,nj->ni", s.R, turned)[torch.as_tensor(np.maximum(idx, 0), device=dev), 2].cpu().numpy()
                sure = np.clip((n - 0.3) / 0.4, 0, 1)
                ok = (idx >= 0) & (sure > 0.01)
                s.add_marks(idx[ok], z[f"{s.name}_at"][ok], z[f"{s.name}_sigma"][ok] / np.sqrt(sure[ok]), dev)
    start = (x0 - c) * MM
    Tt, move = torch.as_tensor(T.astype(np.int64), device=dev), np.flatnonzero(free[ids] > 0)
    at, fr = torch.as_tensor(move, device=dev), f(free[ids][move])[:, None]
    dull = f((np.maximum(lining, ear)[ids][T] > 0.25).any(1))  # drawn, but not to be compared: linings, eyeballs, ears
    mine = f((free[ids][T] > 0.05).all(1))
    y0 = f(start)
    E = np.stack([fine.i, fine.j], 1)
    E = re[E[shows[E].all(1)]]
    inside = np.zeros(len(ids), bool)
    inside[move] = True
    Et = torch.as_tensor(E[inside[E].any(1)].astype(np.int64), device=dev)
    long = (y0[Et[:, 0]] - y0[Et[:, 1]]).norm(dim=1).clamp_min(0.1)
    log(f"[refine] {', '.join(parts)}: {len(shots)} close-ups, {len(ids)} points drawn, {len(move)} may move, on {dev} ({time.monotonic() - t0:.0f}s)")
    y, facts = y0.clone(), {}
    for stage, (rho, sigma, reach, steps, rate, doubt, keen) in enumerate(plan):
        K, A = stiffness(y.cpu().numpy().astype(float), T)
        Km, area = K[move][:, move], f(A[move])[:, None]
        M = (sparse.diags(A[move]) + reach**2 * Km).tocsr()
        sheet = Rows(M, dev), f(1 / M.diagonal())[:, None]
        # An outline pulls on a thin line of skin, a face point on one spot. Spread as narrowly as the rest, they would leave a ridge or a dent that no picture shows.
        M = (sparse.diags(A[move]) + max(reach, RIM) ** 2 * Km).tocsr()
        broad = Rows(M, dev), f(1 / M.diagonal())[:, None]
        Kt, Ai = Rows(K[move], dev), 1 / area
        even = area / area.mean()
        u, m1, m2 = torch.zeros(len(move), 3, device=dev, requires_grad=True), 0.0, 0.0
        opt = torch.optim.Adam([{"params": [s.bend for s in shots], "lr": 0.03}, {"params": [s.lean for s in shots], "lr": 0.0015}])
        base, seen, off = y.clone(), {}, {}
        size = {s.name: int(round(s.wide / rho)) for s in shots}
        if stage == 0:
            for s in shots:
                if s.part not in ("head", "neck"):
                    s.stand_on(y, normals(y, Tt), Tt, dull)
            if any(s.tilted for s in shots):
                log("[refine] turned to stand on the skin, in degrees: " + ", ".join(f"{s.name} {s.tilted:.0f}" for s in sorted(shots, key=lambda s: -s.tilted)))
        for it in range(steps):
            y = base.index_add(0, at, fr * Smooth.apply(u, sheet, area))
            n = normals(y, Tt)
            yl, nl, ye = (a.detach().clone().requires_grad_(True) for a in (y, n, y))
            for s in shots:
                px = size[s.name]
                step = s.wide / px
                q, z = s.project(yl)
                if it % 4 == 0:
                    tid, front = raster(q.detach(), z.detach(), Tt, step, px, s.half)
                    seen[s.name] = tid, [] if "outlines" in without else edges(tid, front, step, px), _region(tid, dull, mine, step, px)
                tid, pairs, region = seen[s.name]
                wide = s.project(ye)[0]
                I = blur(draw(q, torch.einsum("nij,nj->ni", s.R, nl), Tt, tid, pairs, step, px, s.half, wide, OUTLINE[stage]), sigma / step)
                N = s.wanted(sigma, step, px)
                r = ((I[..., :3] - N[..., :3]) ** 2).sum(2) + 0.5 * (I[..., 3] - N[..., 3]) ** 2
                region = region * (N[..., 4].detach() > 0.98)
                loss = s.trust * (r / (1 + r / doubt) * region).sum() * step**2 / 40000
                off[s.name] = float((r.detach() * region).sum() / region.sum().clamp_min(1))
                if s.marks is not None:
                    idx, where, unsure = s.marks
                    g = torch.nn.functional.grid_sample(torch.nn.functional.interpolate(s.bend, (64, 64), mode="bicubic", align_corners=True), (where / s.half)[None, None], align_corners=True)[0, :, 0].T
                    e = ((wide[idx] - (where - g)) ** 2).sum(1) / unsure**2
                    loss = loss + 0.01 / 40000 * (e / (1 + e / 9)).sum()
                (loss + s.held()).backward()
            d = yl[at] - y0[at]
            curl = Kt @ (yl - y0)
            l = (yl[Et[:, 0]] - yl[Et[:, 1]]).norm(dim=1) / long
            tidy = keen**2 * (curl**2 * Ai).sum() + (d**2 * area).sum() / 60**2 + 0.10 * (((l - 1) ** 2) * long**2).sum()
            (tidy / 40000 * len(shots) / 5).backward()
            u.grad = None
            rim = torch.zeros_like(yl).index_copy_(0, at, area * Smooth.solve(broad, ye.grad[at]))
            torch.autograd.backward([y, n], [yl.grad + rim, nl.grad if nl.grad is not None else torch.zeros_like(nl)])
            with torch.no_grad():
                g = u.grad / even
                m1, m2 = 0.9 * m1 + 0.1 * g, 0.99 * m2 + 0.01 * g * g
                pace = rate * min(1, (it + 1) / 8) * (1 - 0.85 * max(0, it / steps - 0.4) / 0.6)
                u -= pace * (m1 / (1 - 0.9 ** (it + 1))) / ((m2 / (1 - 0.99 ** (it + 1))).max().sqrt() + 1e-20)
            opt.step()
            opt.zero_grad()
        y = y.detach()
        far = (y - base).norm(dim=1)[at]
        log(f"[refine {stage}] apart {np.mean(list(off.values())):.4f} (worst {max(off, key=off.get)} {max(off.values()):.4f}), moved p50 {float(far.quantile(0.5)) if len(far) < 1.6e7 else 0:.2f} p99 {float(far.quantile(0.99)):.2f} mm, "
            f"bent {np.mean([float(s.bend.detach().norm(dim=1).mean()) for s in shots]):.2f} mm, leaning {np.degrees(np.mean([float(s.lean.detach().norm(dim=1).mean()) for s in shots])):.1f} deg, {time.monotonic() - t0:.0f}s")
        for s in shots:
            s.blurred.clear()
    for s in shots:
        facts[s.name] = {"bend": [[round(v, 3) for v in row] for row in s.bend.detach()[0].flatten(1).tolist()], "bent_mm": round(float(s.bend.detach().norm(dim=1).mean()), 2), "leaning_deg": round(float(np.degrees(s.lean.detach().norm(dim=1).mean().cpu())), 2), "tilted_deg": round(s.tilted, 1)} | off_by(s, y, Tt, dull, mine)
        log(f"[refine] {s.name}: { {k: v for k, v in facts[s.name].items() if k != 'bend'} }")
    out = x.copy()
    out[ids[move]] = y.cpu().numpy().astype(float)[move] / MM + c
    fine.free = fine.free * (1 - np.clip(free, 0, 1))  # the detail step has nothing left to do there
    return out, facts


def _belongs(skin: Skin, part: str) -> np.ndarray:
    """How far each point belongs to what a close-up speaks for: a head's for the neck as well, a limb's for the limb as far as the picture shows it."""
    side, _, kind = part.partition("_")
    if part in ("head", "neck"):  # a neck's shows the collarbones and the nape as well
        near = ("head", "neck") + (("left_shoulder", "right_shoulder", "spine_3") if part == "neck" else ())
    elif kind in ("knee", "shin", "foot"):
        near = tuple(f"{side}_{b}" for b in ("leg", "knee", "foot", "toe_base"))
    else:
        near = tuple(b for b in skin.names if b in (f"{side}_arm", f"{side}_elbow") or b.startswith(f"{side}_hand"))
    return np.clip((skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[b] for b in near])).sum(1), 0, 1)


def _region(tid: torch.Tensor, dull: torch.Tensor, mine: torch.Tensor, rho: float, px: int) -> torch.Tensor:
    """The pixels that count: the part itself and a little of what lies round it, but no eyes, linings or ears."""
    hit = tid >= 0
    flag = lambda v: (torch.where(hit, v[tid.clamp_min(0)], torch.zeros((), device=tid.device))).view(1, 1, px, px)
    wide = lambda a, mm: torch.nn.functional.max_pool2d(a, 2 * max(1, round(mm / rho)) + 1, 1, max(1, round(mm / rho)))
    return ((wide(flag(mine), 4.0) > 0.5) & (wide(flag(dull), 1.0) < 0.5))[0, 0].float()


@torch.no_grad()
def off_by(s: Shot, y: torch.Tensor, T: torch.Tensor, dull: torch.Tensor, mine: torch.Tensor, rho: float = 0.4) -> dict:
    """Angle between skin and photograph over the part, in degrees, and between the outlines, in mm."""
    px = int(round(s.wide / rho))
    step = s.wide / px
    q, z = s.project(y)
    tid, front = raster(q, z, T, step, px, s.half)
    I, N = draw(q, torch.einsum("nij,nj->ni", s.R, normals(y, T)), T, tid, [], step, px, s.half), s.wanted(0.0, step, px)
    hit = tid >= 0
    own = hit & (mine[tid.clamp_min(0)] > 0) & (dull[tid.clamp_min(0)] < 1) & (N[..., 3].reshape(-1) > 0.98)
    a, b = I[..., :3].reshape(-1, 3)[own], N[..., :3].reshape(-1, 3)[own]
    deg = torch.rad2deg(torch.arccos((a * b / b.norm(dim=1, keepdim=True).clamp_min(1e-6)).sum(1).clamp(-1, 1))).cpu().numpy()
    region = (_region(tid, dull, mine, step, px) * (N[..., 4] > 0.98)).cpu().numpy() > 0
    have, want = hit.view(px, px).cpu().numpy(), N[..., 3].cpu().numpy() > 0.5
    rim = have & ~(cv2.erode(np.pad(have, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0) & region
    rim[:2] = rim[-2:] = rim[:, :2] = rim[:, -2:] = False
    gap = np.where(want, cv2.distanceTransform(want.astype(np.uint8), cv2.DIST_L2, 5), cv2.distanceTransform((~want).astype(np.uint8), cv2.DIST_L2, 5))[rim] * step
    return {"deg_p50": round(float(np.median(deg)), 2), "deg_p90": round(float(np.percentile(deg, 90)), 2), "outline_mm_p50": round(float(np.median(gap)), 2) if len(gap) else None, "outline_mm_p90": round(float(np.percentile(gap, 90)), 2) if len(gap) else None}


def main() -> None:
    from .detail import Fine

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag")
    ap.add_argument("--parts", default="head", help="head, arms, legs, or single parts, with commas between")
    ap.add_argument("--points", action="store_true", help="only find the face points in the head pictures")
    ap.add_argument("--start", default="toes_rest.npy", help="the fine resting skin to begin from, in the tag's folder")
    ap.add_argument("--out", default="refined_rest.npy")
    ap.add_argument("--without", default="", help="points or outlines: leaves that evidence out, for finding faults")
    a = ap.parse_args()
    skin = Skin()
    if a.points:
        return find_points(a.workspace, skin)
    out, fine, facts = a.workspace / a.tag, Fine(skin), {}
    x = np.load(out / a.start).astype(np.float64)
    if a.start == a.out and (out / "free.npy").is_file():  # going on from parts that are done
        fine.free, facts = np.load(out / "free.npy").astype(np.float64), json.loads((out / f"{Path(a.out).stem}.json").read_text())
    for part in a.parts.split(","):
        x, told = refine(a.workspace, a.tag, skin, fine, x, parts=(part,), without=tuple(a.without.split(",")))
        facts |= told
        np.save(out / a.out, x)
        np.save(out / ("free.npy" if a.out == "refined_rest.npy" else f"{Path(a.out).stem}_free.npy"), fine.free.astype(np.float32))
        (out / f"{Path(a.out).stem}.json").write_text(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
