"""What every point of a face does in a film, not only what Google's numbers can say.

    python -m thrum_pipeline.sculpt.joint.dense read workspace/joint/ciara2 --tag v8 film.mp4 [...]     follow all skin through films (graphics card: away.py; 2 min a film)
    python -m thrum_pipeline.sculpt.joint.dense learn workspace/joint/ciara2 --tag v8 --id ciara-v8     what they have in common, as shapes and a rule (1 min, 3 GB)
    python -m thrum_pipeline.sculpt.joint.dense page --id ciara-v8                                      these into the page's face file
    python -m thrum_pipeline.sculpt.joint.dense judge --id ciara-v8 [ciara_say_back ...]                does the page's skin go as the film's does? 6 s a film

A film shows the same skin from its first picture to its last. A point tracker follows every pixel of the first, resting picture through all others; laid onto
the sculpt through the camera that face_reader.py found, that says how far each point of the head has moved. One camera sees nothing of depth, so depth comes
from the head model, refitted to all points, and from the rule that skin moves along itself unless something says otherwise. Films from the front and from the
side together say it for the shapes. film_reader.py has to have read a film first: `see`, then `read`.

Writes workspace/filmed/<film>_dense.npz: points (which of the 31,750 points of the base mesh), move (pictures, points, 3; int16 times `unit`, metres from rest in
the resting body's space), sure (pictures, points; 0 hidden, 255 sure), psi (the refitted 383 numbers), camera (right, down, ahead and place of each picture's camera).
And workspace/filmed/<id>_shapes.npz: at most 32 shapes and the rule that says how much of each goes with given face numbers, as face.js plays them.

The tracker is AllTracker (Harley and others, ICCV 2025), code and weights MIT. It is fetched from its maker's pages onto the machine that runs it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ...contract import ROOT

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
FILMS = ROOT / "workspace" / "filmed"
TRACKER = ROOT / "workspace" / "downloads" / "alltracker"
CODE = ("https://github.com/aharley/alltracker", "e7553135e7b361590dbccd10e2b274b024f41cd6")
WEIGHTS = ("https://huggingface.co/aharley/alltracker/resolve/c8ba31225828cab9ec512d0627f0f826e641a877/alltracker.pth", "ffd9ebcfb6d206d594b646999a150540f92c049cf9b2bf940facf7123f62aa1d")
KEPT = np.r_[0:24, 100:124, 200:264]  # the numbers the page keeps (expressions.py, REGIONS)
REST = 3  # the picture everything is followed from; a clip's first pictures show the person at rest
REGIONS = {
    "forehead": ("forehead_region",), "brows": ("left_brow_region", "right_brow_region", "middle_brow_region"), "round the eyes": ("left_orbital_region", "right_orbital_region"),
    "under the eyes": ("left_infraorbital_region", "right_infraorbital_region"), "nose": ("nose_region",), "cheekbones": ("left_zygomatic_region", "right_zygomatic_region"),
    "cheeks": ("left_cheek_region", "right_cheek_region"), "by the ear": ("left_parotid_region", "right_parotid_region"), "round upper lip": ("upper_lip_region",),
    "round lower lip": ("lower_lip_region",), "chin": ("chin_region",), "upper lip": ("upper_lip",), "lower lip": ("lower_lip",), "ears": ("ears",),
}


# ---- the tracker


def tracker():
    """The network, fetched once. Only on a rented machine: it is somebody else's code."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("the tracker runs on the rented machine: workspace/studies/tools/away.py")
    code, weights = TRACKER / "code", TRACKER / "alltracker.pth"
    if not code.is_dir():
        sp.run(["git", "clone", "-q", CODE[0], str(code)], check=True)
        sp.run(["git", "-C", str(code), "checkout", "-q", CODE[1]], check=True)
    if not weights.is_file():
        urllib.request.urlretrieve(WEIGHTS[0], weights)
    if hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS[1]:
        raise SystemExit(f"{weights} is not the file that was checked")
    for name in ("einops", "torchvision"):  # what the machine lacks, kept beside the tracker so that nobody else's work changes
        try:
            __import__(name)
        except ImportError:
            where = {"torchvision": ["torchvision==0.24.1", "--index-url", "https://download.pytorch.org/whl/cu128"]}.get(name, [name])
            sp.run([sys.executable, "-m", "pip", "install", "-q", "--root-user-action", "ignore", "--no-deps", "--target", str(TRACKER / "lib"), *where], check=True)
            sys.path.insert(0, str(TRACKER / "lib")) if str(TRACKER / "lib") not in sys.path else None
    sys.path.insert(0, str(code))
    from nets.alltracker import Net

    net = Net(16, init_weights=False)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"], strict=True)
    return net.cuda().eval().requires_grad_(False)


def track(net, pictures: list[np.ndarray], box: tuple[int, int, int, int], start: int = REST, scale: float = 1.0):
    """Where every pixel of `box` in picture `start` lies in every other picture: offsets in pixels (T, 2, h, w) and how sure (T, h, w), on the card."""
    import torch

    x0, y0, x1, y1 = box
    w, h = (round((b - a) * scale / 8) * 8 for a, b in ((x0, x1), (y0, y1)))
    v = torch.from_numpy(np.stack([cv2.resize(p[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_CUBIC) for p in pictures])).permute(0, 3, 1, 2)[None].float()
    with torch.inference_mode():
        (f1, c1), (f0, c0) = ((f[0], c[0]) for f, c, *_ in (net.forward_sliding(q, iters=4) for q in (v[:, start:], v[:, : start + 1].flip(1))))
    f, c = torch.cat([f0.flip(0)[:-1], f1]), torch.cat([c0.flip(0)[:-1], c1])
    size = (y1 - y0, x1 - x0)
    fit = lambda a: torch.cat([torch.nn.functional.interpolate(a[i : i + 16].cuda(), size=size, mode="bilinear", align_corners=False) for i in range(0, len(a), 16)])
    f = fit(f) * torch.tensor([(x1 - x0) / w, (y1 - y0) / h], device="cuda")[None, :, None, None]
    torch.cuda.empty_cache()
    return f, fit(c).prod(1)


# ---- the head


class Shape:
    """The head of the body mesh: its resting points, how Google's numbers move them, and how its skin hangs together.

    Points are numbered as in detail_rest.npy. fine: the mesh of the page's body, one step finer than the base mesh, wherever the face can move; the rest of
    the head stays coarse, it only says where the head is."""

    def __init__(self, ws: Path, tag: str, device: str = "cuda", fine: bool = True) -> None:
        import torch

        from .expressions import cut_down
        from .landmarks import _build_glr_to_body_index_map
        from .model import Skin

        skin = Skin()
        n = len(skin.index)
        g = skin.groups
        head = (g["head"] > 0.5) | (skin.part == skin.parts.index("head"))
        E = skin.adapter.expression_basis[:, skin.index]
        up, quads = None, skin.quads
        if fine:
            from ..sparse_multires import catmull_clark_operator

            up, quads = catmull_clark_operator(n, skin.quads)
            up = up.tocsr()
            live = np.zeros(up.shape[0], bool)
            live[:n] = head
            for a, k in ((0, 24), (100, 24), (200, 64)):  # what the page can move at all (expressions.py, REGIONS)
                live |= np.sqrt(sum(((up @ E[a + i]) ** 2).sum(1) for i in range(k))) > 4e-6
            live &= up @ head.astype(np.float64) > 0.5
        else:
            live = head
        x = np.load(ws / tag / "detail_rest.npy", mmap_mode="r")[: len(live)].astype(np.float64)
        self.points = np.flatnonzero(live)
        lift = (lambda v: (up[self.points] @ np.asarray(v, np.float64))) if fine else (lambda v: np.asarray(v, np.float64)[self.points])
        slot = np.full(len(live), -1)
        slot[self.points] = np.arange(len(self.points))
        q = slot[quads]
        self.quads = q[(q >= 0).all(1)]
        if fine:  # and the coarse sheet where the fine one is missing, so that nothing shows through
            q0 = slot[skin.quads]
            done = np.zeros(len(live), bool)
            done[self.points[np.unique(self.quads)]] = True
            q0 = q0[(q0 >= 0).all(1)]
            q0 = q0[~done[self.points[q0]].all(1)]
            self.behind = q0
        else:
            self.behind = np.zeros((0, 4), np.int64)
        self.tris = np.concatenate([self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]])
        both = np.concatenate([self.quads, self.behind])
        self.cover = torch.as_tensor(np.concatenate([both[:, [0, 1, 2]], both[:, [0, 2, 3]]]), device=device)
        self.coarse = torch.as_tensor(np.flatnonzero(self.points < n), device=device)  # the base mesh's own points among them
        self.inside = lift(skin.cavity)  # of mouth, nose and lids: 1, and less than that on the row between it and the skin
        self.lining = self.inside > 0.5
        self.device, self.x = device, torch.as_tensor(x[self.points], device=device, dtype=torch.float32)
        self.E = torch.stack([torch.as_tensor(lift(e), device=device, dtype=torch.float32) for e in E])
        self.pick = torch.as_tensor(cut_down(E), device=device, dtype=torch.float32)  # the page's 112 of Google's 383 numbers
        self.T = torch.as_tensor(self.tris, device=device)
        self.regions = {k: np.any([lift(g[p] > 0.5) > 0.5 for p in v], 0) for k, v in REGIONS.items()}
        self.upper, self.lower = lift(g["upper_lip"] > 0.5) > 0.5, lift(g["lower_lip"] > 0.5) > 0.5
        self.red = np.clip(lift(g["upper_lip"] + g["lower_lip"]), 0, 1)
        self.lids = lift(skin.cavity & (g["left_orbital_region"] + g["right_orbital_region"] + g["eye_sockets"] > 0.5)) > 0.5
        slots, at = _build_glr_to_body_index_map(skin.adapter, "vit_large")
        remap = np.full(skin.adapter.num_vertices, -1)
        remap[skin.index] = np.arange(n)
        ok = remap[at] >= 0
        self.slots, self.body = slots[ok], x[remap[at][ok]]  # which of the finder's points are which of ours
        self.marks = slot[remap[at][ok]]
        self._sheet(x[self.points])

    def _sheet(self, x: np.ndarray) -> None:
        """Area of each point and the skin's own Laplacian (cotangents), for how it stretches and bends."""
        import torch
        from scipy import sparse

        n, t = len(x), self.tris
        i, j, w = [], [], []
        area = np.zeros(n)
        two = np.linalg.norm(np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]]), axis=1)
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            u, v = x[t[:, a]] - x[t[:, c]], x[t[:, b]] - x[t[:, c]]
            cot = np.clip((u * v).sum(1) / np.maximum(two, 1e-12), 0.02, 8.0)  # never negative: a sliver must not push its neighbours apart
            i.append(t[:, a]), j.append(t[:, b]), w.append(cot / 2)
            np.add.at(area, t[:, a], two / 6)
        i, j, w = (np.concatenate(v) for v in (i, j, w))
        W = sparse.coo_matrix((np.r_[w, w], (np.r_[i, j], np.r_[j, i])), (n, n)).tocsr()
        self.area = np.maximum(area, 1e-8)
        self.L = (sparse.diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
        self.mass = torch.as_tensor(self.area, device=self.device, dtype=torch.float32)

    def normals(self, x):
        """Unit normals of (…, N, 3) points."""
        import torch

        T = self.cover
        a, b, c = (x[..., T[:, k], :] for k in range(3))
        n = torch.linalg.cross(b - a, c - a)
        out = torch.zeros_like(x)
        for k in range(3):
            out.index_add_(-2, T[:, k], n)
        return torch.nn.functional.normalize(out, dim=-1)


class Cameras:
    """One pinhole camera a picture: right, down and ahead as rows of A, and its place, in the resting body's space."""

    def __init__(self, A, at, focal: float, size: tuple[int, int]) -> None:
        self.A, self.at, self.f, self.size = A, at, float(focal), size

    @classmethod
    def of(cls, r: dict, shape: Shape) -> "Cameras":
        import torch

        from .filmed import cameras

        cams, _, _ = cameras(r, shape.body, shape.slots)
        t = lambda v: torch.as_tensor(np.array(v), device=shape.device, dtype=torch.float32)
        return cls(t([[c["right"], [-q for q in c["up"]], [-q for q in c["back"]]] for c in cams]), t([c["position"] for c in cams]), float(r["focal"]), tuple(int(v) for v in r["size"]))

    def see(self, x):
        """(T, N, 3) points in the picture, in pixels (the middle of the first is 0, 0), and how far away they are."""
        import torch

        y = (x - self.at[:, None]) @ self.A.transpose(1, 2)
        H, W = self.size
        return self.f * y[..., :2] / y[..., 2:] + torch.tensor([W / 2 - 0.5, H / 2 - 0.5], device=x.device), y[..., 2]

    def slopes(self, x):
        """How the picture place of each point follows the point: (T, N, 2, 3) pixels a metre."""
        import torch

        y = (x - self.at[:, None]) @ self.A.transpose(1, 2)
        z = y[..., 2]
        D = torch.zeros(*y.shape[:2], 2, 3, device=x.device)
        D[..., 0, 0] = D[..., 1, 1] = self.f / z
        D[..., :, 2] = -self.f * y[..., :2] / z[..., None] ** 2
        return D @ self.A[:, None], D, y

    def turned(self, d, pivot) -> "Cameras":
        """Each camera after a small turn about `pivot` (T, 3; as the camera sees it) and shift (T, 6) of what it looks at, in its own axes."""
        import torch

        w, s = d[:, :3], d[:, 3:]
        a = w.norm(dim=1).clamp_min(1e-12)
        k = w / a[:, None]
        K = torch.zeros(len(d), 3, 3, device=d.device)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
        R = torch.eye(3, device=d.device) + torch.sin(a)[:, None, None] * K + (1 - torch.cos(a))[:, None, None] * K @ K
        A = R @ self.A
        T = torch.einsum("tij,tj->ti", R, -torch.einsum("tij,tj->ti", self.A, self.at) - pivot) + pivot + s
        return Cameras(A, -torch.einsum("tji,tj->ti", A, T), self.f, self.size)


def visible(shape: Shape, cams: Cameras, x, slack: float = 0.0015):
    """How openly each point faces its camera (T, N): the cosine, and 0 where something else is in front of it."""
    import torch

    H, W = cams.size
    uv, z = cams.see(x)
    n = shape.normals(x)
    face = (n * torch.nn.functional.normalize(cams.at[:, None] - x, dim=-1)).sum(-1)
    k = 8
    b = torch.tensor([(i / (k - 1), j / (k - 1)) for i in range(k) for j in range(k - i)], device=x.device)
    b = torch.cat([b, 1 - b.sum(1, keepdim=True)], 1)
    out = torch.zeros_like(z)
    for t in range(len(x)):
        s = torch.einsum("sk,tkc->tsc", b, uv[t][shape.cover]).reshape(-1, 2).round().long()
        d = torch.einsum("sk,tk->ts", b, z[t][shape.cover]).reshape(-1)
        ok = (s[:, 0] >= 0) & (s[:, 0] < W) & (s[:, 1] >= 0) & (s[:, 1] < H)
        near = torch.full((H * W,), 1e3, device=x.device).scatter_reduce(0, s[ok, 1] * W + s[ok, 0], d[ok], "amin").reshape(1, 1, H, W)
        near = -torch.nn.functional.max_pool2d(-near, 3, 1, 1)[0, 0]
        p = uv[t].round().long()
        there = (p[:, 0] >= 0) & (p[:, 0] < W) & (p[:, 1] >= 0) & (p[:, 1] < H)
        p = p.clamp_min(0)
        out[t] = torch.where(there & (z[t] < near[p[:, 1].clamp_max(H - 1), p[:, 0].clamp_max(W - 1)] + slack), face[t].clamp_min(0), 0.0)
    return out


def pick(maps, uv, corner: tuple[int, int]):
    """Values of pictures (T, C, h, w) whose first pixel is `corner`, at places (T or 1, N, 2): (T, N, C)."""
    import torch

    h, w = maps.shape[2:]
    g = (uv - torch.tensor(corner, device=uv.device, dtype=torch.float32) + 0.5) * 2 / torch.tensor([w, h], device=uv.device) - 1
    return torch.nn.functional.grid_sample(maps, g.expand(len(maps), -1, 2)[:, None], mode="bilinear", align_corners=False, padding_mode="border")[:, :, 0].permute(0, 2, 1)


def conjugate(apply, b, inverse, steps: int = 400, good: float = 1e-3, x=None):
    """Solve apply(x) = b for a positive operator, from a first idea x. All pictures at once."""
    import torch

    r = b.clone() if x is None else b - apply(x)
    x = torch.zeros_like(b) if x is None else x.clone()
    z = inverse(r)
    p, rz, first = z.clone(), (r * z).sum(), float((b * inverse(b)).sum())
    for i in range(steps):
        q = apply(p)
        a = rz / (p * q).sum()
        x += a * p
        r -= a * q
        z = inverse(r)
        now = (r * z).sum()
        if float(now) < good**2 * first:
            break
        p, rz = z + now / rz * p, now
    return x, i + 1


# ---- from tracks to movement


def numbers(shape: Shape, cams: Cameras, goal, weight, psi, rest, rounds: int = 8, count: float = 300.0, blur: float = 0.5, loose: float = 1.5, calm: float = 0.3, near: float = 1.0, basis=None):
    """Google's numbers (or how much of each shape of another `basis`) and the head's pose, picture by picture, that bring the points nearest to `goal`
    (T, N, 2 pixels). weight: (T, N) 0..1.

    count: how many points' worth all of them together may say, because neighbours err together; blur: how far off one is, in pixels; loose: from where on
    a point is taken for a wrong one; calm, near: how strongly the numbers are held near rest, and near where they start."""
    import torch

    few = shape.coarse  # the base mesh's points are enough for this
    first, E, rested = psi, (shape.E if basis is None else basis)[:, few], shape.x[few]
    goal, weight = goal[:, few], weight[:, few]
    T, F = len(goal), len(E)
    fair = shape.mass[few].clamp_min(1e-7).sqrt()
    fair = fair / fair.mean()
    for turn in range(rounds):
        x = rested + torch.einsum("tk,knc->tnc", psi - rest, E)
        J, D, y = cams.slopes(x)
        e = goal - cams.see(x)[0]
        w = weight * fair / (1 + (e**2).sum(-1) / loose**2) ** 2
        w = w * (count / blur**2 / (weight * fair).sum(1, keepdim=True).clamp_min(1e-6))
        pivot = y.mean(1)
        step = torch.zeros(T, F + 6, device=x.device, dtype=torch.float64)
        for a in range(0, T, 16):
            s = slice(a, a + 16)
            own = torch.einsum("tnij,knj->tkni", J[s], E)
            q = y[s] - pivot[s, None]
            spin = torch.zeros(*q.shape[:2], 3, 3, device=x.device)
            spin[..., 0, 1], spin[..., 0, 2], spin[..., 1, 0], spin[..., 1, 2], spin[..., 2, 0], spin[..., 2, 1] = q[..., 2], -q[..., 1], -q[..., 2], q[..., 0], q[..., 1], -q[..., 0]
            pose = torch.cat([D[s] @ spin, D[s]], -1).permute(0, 3, 1, 2)
            K = torch.cat([own, pose], 1).flatten(2) * w[s].sqrt()[:, None, :, None].expand(-1, 1, -1, 2).flatten(2)
            b = (e[s] * w[s].sqrt()[..., None]).flatten(1)
            A = (K @ K.transpose(1, 2)).double()
            g = torch.einsum("tkm,tm->tk", K, b).double()
            i = torch.arange(F, device=x.device)
            A[:, i, i] += calm + near
            g[:, :F] -= (calm * (psi[s] - rest) + near * (psi[s] - first[s])).double()
            j = torch.arange(F + 6, device=x.device)
            A[:, j, j] += 1e-6 * A[:, j, j]
            step[s] = torch.linalg.solve(A, g)
        psi = psi + step[:, :F].float()
        cams = cams.turned(step[:, F:].float(), pivot)
        if float(step[:, :F].abs().max()) < 0.02:
            break
    return psi, cams, w


def posed(shape: Shape, cams: Cameras, x, goal, weight, rounds: int = 8, loose: float = 1.2) -> Cameras:
    """The cameras that bring a head moving as x (T, N, 3) nearest to the tracks. Where a face hardly moves counts most: there the skull shows."""
    import torch

    few = shape.coarse
    fair = shape.mass[few].clamp_min(1e-7).sqrt() / (1e-3 + (shape.E[:, few] ** 2).sum((0, 2)).sqrt())
    x, goal, weight = x[:, few], goal[:, few], weight[:, few] * fair / fair.mean()
    for _ in range(rounds):
        _, D, y = cams.slopes(x)
        e = goal - cams.see(x)[0]
        w = weight / (1 + (e**2).sum(-1) / loose**2) ** 2
        pivot = y.mean(1)
        q = y - pivot[:, None]
        spin = torch.zeros(*q.shape[:2], 3, 3, device=x.device)
        spin[..., 0, 1], spin[..., 0, 2], spin[..., 1, 0], spin[..., 1, 2], spin[..., 2, 0], spin[..., 2, 1] = q[..., 2], -q[..., 1], -q[..., 2], q[..., 0], q[..., 1], -q[..., 0]
        K = torch.cat([D @ spin, D], -1)
        A = torch.einsum("tnia,tn,tnib->tab", K, w, K).double()
        g = torch.einsum("tnia,tn,tni->ta", K, w, e).double()
        cams = cams.turned(torch.linalg.solve(A + 1e-9 * torch.diag_embed(A.diagonal(dim1=1, dim2=2)), g).float(), pivot)
    return cams


def facing(seen: dict, cams: Cameras, uv, device: str = "cuda", blur: float = 3.0):
    """Which way the filmed skin faces at the places uv (T, N, 2) of every picture, in the resting body's space, and how surely (T, N): film_reader.py, see."""
    import torch

    side = seen["normals"].shape[1]
    big, parts_box = seen["parts"].shape[1:], seen["parts_box"]
    out, sure = [], []
    k = torch.arange(-int(3 * blur), int(3 * blur) + 1, device=device).float()
    k = torch.exp(-(k**2) / 2 / blur**2)
    k = k / k.sum()
    soft = lambda a: torch.nn.functional.conv2d(torch.nn.functional.conv2d(a, k.view(1, 1, 1, -1).expand(a.shape[1], 1, 1, -1), padding=(0, len(k) // 2), groups=a.shape[1]), k.view(1, 1, -1, 1).expand(a.shape[1], 1, -1, 1), padding=(len(k) // 2, 0), groups=a.shape[1])
    for t in range(len(uv)):
        x, y, wide = seen["box"][t]
        a, b, w = parts_box[t]
        s = side / wide
        M = np.array([[w / big[1] * s, 0, (a - x) * s], [0, w / big[0] * s, (b - y) * s]], np.float32)
        other = cv2.warpAffine(np.isin(seen["parts"][t], range(24, 29)).astype(np.float32), M, (side, side)) > 0.3  # lips, teeth and tongue: no skin
        skin = torch.as_tensor(~cv2.dilate(other.astype(np.uint8), np.ones((3, 3))).astype(bool), device=device)[None, None].float()
        n = torch.as_tensor(seen["normals"][t], device=device).float().permute(2, 0, 1)[None] / 32767
        n = torch.cat([n, (1 - (n**2).sum(1, keepdim=True)).clamp(0, 1).sqrt()], 1)
        m = soft(skin)
        n = torch.cat([soft(n * skin) / m.clamp_min(1e-3), m], 1)
        p = (uv[t] - torch.tensor([x, y], device=device, dtype=torch.float32) + 0.5) * s - 0.5
        q = pick(n, p[None], (0, 0))[0]
        on = ((p > 2) & (p < side - 3)).all(1)
        out.append(torch.nn.functional.normalize(q[:, :3], dim=1) * torch.tensor([1.0, -1.0, -1.0], device=device) @ cams.A[t])
        sure.append((q[:, 3] * 1.5 - 0.5).clamp(0, 1) * on)
    return torch.stack(out), torch.stack(sure)


def swung(a, b, n):
    """Unit vectors n after the turn that takes unit vectors a to b."""
    import torch

    c, d = torch.linalg.cross(a, b), (a * b).sum(-1, keepdim=True)
    return n * d + torch.linalg.cross(c, n) + c * (c * n).sum(-1, keepdim=True) / (1 + d).clamp_min(0.1)


def leftover(shape: Shape, cams: Cameras, x, goal, weight, *, face=None, face_sure=None, lean: float = 7e-3, wide: float = 90e-3, stretch: float = 0.4e-3, bend: float = 0.8e-3, along: float = 0.1, still: float = 1e-3, steady: float = 0.03, loose: float = 0.8e-3, rounds: int = 4, log=print):
    """What the points do beyond x (T, N, 3), in metres, so that the pictures agree: smooth over the skin and in time, and along the skin where nothing is seen.

    stretch, bend: metres of skin below which a change of movement is smoothed away; along: how much moving out of the skin costs against being wrong in the picture;
    face (T, N, 3), face_sure: which way the skin should face; lean: over how many metres of skin a wrong slope counts as much as a wrong place; wide: shapes
    narrower than this take their depth from the slopes, wider ones keep that of x, because a slope a degree wrong all over a face bends the whole of it."""
    import torch

    if face is not None:
        along = (2 * np.pi * lean / wide) ** 2

    J, _, _ = cams.slopes(x)
    uv, z = cams.see(x)
    scale = (z / cams.f)[..., None]  # metres a pixel
    J, e = J * scale[..., None], (goal - uv) * scale
    n = shape.normals(x)
    csr = shape.L.tocsr()
    L = torch.sparse_csr_tensor(torch.as_tensor(csr.indptr), torch.as_tensor(csr.indices), torch.as_tensor(csr.data, dtype=torch.float32), csr.shape).to(x.device)
    T, N = x.shape[:2]
    m = shape.mass[None, :, None]
    lap = lambda r: (L @ r.permute(1, 0, 2).reshape(N, -1)).reshape(N, T, 3).permute(1, 0, 2)
    diagonal = torch.as_tensor(csr.diagonal(), device=x.device, dtype=torch.float32)
    square = torch.as_tensor(np.asarray(csr.multiply(csr) @ (1 / shape.area)).ravel(), device=x.device, dtype=torch.float32)
    base = stretch**2 * diagonal + bend**4 * square

    def smooth(r):
        l = lap(r)
        return stretch**2 * l + bend**4 * lap(l / m)

    def slow(r):  # the second difference in time and its mirror image
        d = torch.zeros_like(r)
        a = r[2:] - 2 * r[1:-1] + r[:-2]
        d[2:] += a
        d[1:-1] -= 2 * a
        d[:-2] += a
        return d

    tilt, r = None, torch.zeros_like(x)
    if face is not None:
        co = shape.L.tocoo()
        up = co.row < co.col
        i, j, k = (torch.as_tensor(v[up], device=x.device) for v in (co.row, co.col, -co.data))
        i, j = i.long(), j.long()
        want = torch.nn.functional.normalize(face[:, i] + face[:, j], dim=-1)
        trust = lean**2 * k.float() * torch.minimum(face_sure[:, i], face_sure[:, j])
        across = lambda v: v[:, j] - v[:, i]

        def pull(g):  # what a pull g along `want` between the two ends of every edge does to the points
            v = g[..., None] * want
            return torch.zeros_like(x).index_add_(1, j, v).index_add_(1, i, -v)

    w = weight.clone()
    for turn in range(rounds):
        B = torch.einsum("tnia,tn,tnib->tnab", J, w, J) + along * n[..., :, None] * n[..., None, :] + still * torch.eye(3, device=x.device)
        b = torch.einsum("tnia,tn,tni->tna", J, w, e) * m
        D = B * m[..., None] + (base[None, :, None, None] + 6 * steady * m[..., None]) * torch.eye(3, device=x.device)
        if face is not None:
            y = x + r
            now = shape.normals(y)
            have = torch.nn.functional.normalize(now[:, i] + now[:, j], dim=-1)
            force = trust / (1 + (1 - (have * want).sum(-1)) / 0.25) ** 2  # a slope far beyond 40 degrees off is something else, not skin
            tilt = lambda r: pull(force * (want * across(r)).sum(-1))
            b = b + pull(force * ((across(y) * (have - want)).sum(-1) + (want * across(r)).sum(-1)))
            own = torch.zeros_like(x[..., 0]).index_add_(1, i, force).index_add_(1, j, force)
            D = D + own[..., None, None] * now[..., :, None] * now[..., None, :]
        P = torch.linalg.inv(D)
        apply = lambda r: torch.einsum("tnab,tnb->tna", B, r) * m + smooth(r) + steady * slow(r) * m + (tilt(r) if tilt else 0)
        r, steps = conjugate(apply, b, lambda v: torch.einsum("tnab,tnb->tna", P, v), x=r)
        miss = (torch.einsum("tnia,tna->tni", J, r) - e).norm(dim=-1)
        w = weight / (1 + (miss / loose) ** 2) ** 2
    log(f"[dense] what is left over: {steps} steps; the picture is met to {1e3 * float(miss[weight > 0.5].median()):.2f} mm")
    return r, w, miss


# ---- one film


def tiles(shape: Shape, cams: Cameras, x, seen, size: tuple[int, int]) -> dict[str, tuple[tuple[int, int, int, int], float]]:
    """Boxes to look at more closely than the whole head: name -> (left, top, right, bottom), how much larger, as far as the card's memory goes."""
    import torch

    uv = cams.see(x)[0]
    free = 0.6 * torch.cuda.mem_get_info()[0] / 2**30  # others may be at work on the same card
    room = 5.8e5 * float(np.clip((free - 1.5) / 11.5, 0.1, 1)) ** 0.5  # the tracker compares every pixel with every other
    H, W = size
    out = {}
    for name, parts, most, edge in (("head", tuple(shape.regions), 1.5, 24), ("eyes", ("brows", "round the eyes", "under the eyes", "nose"), 2.5, 16), ("mouth", ("upper lip", "lower lip", "round upper lip", "round lower lip", "chin", "cheeks"), 2.5, 16)):
        m = torch.as_tensor(np.any([shape.regions[p] for p in parts], 0), device=uv.device) & (seen > 0.25).any(0)
        p = uv[:, m].reshape(-1, 2)
        lo, hi = p.amin(0) - edge, p.amax(0) + edge
        x0, y0, x1, y1 = max(0, int(lo[0])), max(0, int(lo[1])), min(W, int(hi[0]) + 1), min(H, int(hi[1]) + 1)
        out[name] = (x0, y0, x1, y1), min(most, (room / ((x1 - x0) * (y1 - y0))) ** 0.5)
    return out


def followed(net, pictures, boxes: dict, start: int, uv, log=print):
    """Where the places uv (N, 2) of picture `start` lie in every picture, (T, N, 2) in pixels, and how sure (T, N): every place from the box that sees it most closely."""
    import torch

    total, at, sure = 0, 0, 0
    for name, (box, scale) in boxes.items():
        t0 = time.monotonic()
        for turn in range(12):  # others work on the same card
            try:
                f, c = track(net, pictures, box, start, scale)
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if turn == 11:
                    raise
                scale *= 0.92
                time.sleep(5)
        x0, y0, x1, y1 = box
        got, s = pick(f, uv[None], (x0, y0)), pick(c[:, None], uv[None], (x0, y0))[..., 0]
        rim = torch.minimum(uv - torch.tensor([x0, y0], device=uv.device), torch.tensor([x1 - 1, y1 - 1], device=uv.device) - uv).amin(1)
        full = [box[0] <= 0, box[1] <= 0]
        w = (rim / 14).clamp(0, 1) * scale**4
        at, sure, total = at + got * w[None, :, None], sure + s * w, total + w
        del f, c
        log(f"[dense] {name}: {x1 - x0} x {y1 - y0} pixels, {scale:.1f} times as large, {time.monotonic() - t0:.0f}s", flush=True)
    return uv + at / total.clamp_min(1e-9)[None, :, None], torch.where(total > 0, sure / total.clamp_min(1e-9), 0.0)


def spread(shape: Shape, known, weight, reach: float = 6e-3):
    """A quantity (N, C) known at some points, carried smoothly over the skin; it fades `reach` metres from where nothing is known."""
    from scipy import sparse
    from scipy.sparse.linalg import splu

    import torch

    w = (weight * shape.mass).double().cpu().numpy()
    A = (sparse.diags(w + 1e-4 * shape.area) + (0.3 * reach) ** 2 * shape.L).tocsc()
    b = known.double().cpu().numpy() * w[:, None]
    return torch.as_tensor(splu(A).solve(b), device=known.device, dtype=torch.float32)


def settle(shape: Shape, cams: Cameras, r: dict, start: int, lean: np.ndarray | None = None):
    """Lay the sculpt on the resting picture: the cameras after one correction for all, and how far (pixels) the film's face lies from the sculpt's at each point.

    lean: how far (mm, right and down) the finder puts its points beside the true ones on our own face; it does the same on the film."""
    import torch

    t = lambda v: torch.as_tensor(np.asarray(v), device=shape.device, dtype=torch.float32)
    ok = shape.marks >= 0
    v = torch.as_tensor(shape.marks[ok], device=shape.device)
    at, unsure = t(r["points"][start][shape.slots][ok]), t(r["unsure"][start][shape.slots][ok])
    one = Cameras(cams.A[start : start + 1], cams.at[start : start + 1], cams.f, cams.size)
    x = shape.x[None]
    open_ = visible(shape, one, x)[0][v] > 0.2
    px = cams.f / one.see(x)[1].mean() / 1e3
    if lean is not None:
        at = at - t(lean[ok]) * px
    stiff = 1 / (2e-3 + (shape.E[:, v] ** 2).sum((0, 2)).sqrt())  # where a face hardly moves the sculpt says where the head is
    w = open_ * stiff / stiff.max() / (unsure.clamp_min(0.5 * px)) ** 2
    for _ in range(12):
        J, D, y = one.slopes(x[:, v])
        e = at - one.see(x[:, v])[0][0]
        k = w / (1 + (e**2).sum(1) / (3 * px) ** 2) ** 2
        pivot = y.mean(1)
        q = y[0] - pivot
        S = torch.zeros(len(v), 3, 3, device=shape.device)
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 0], S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = q[:, 2], -q[:, 1], -q[:, 2], q[:, 0], q[:, 1], -q[:, 0]
        K = (torch.cat([D[0] @ S, D[0]], -1) * k.sqrt()[:, None, None]).reshape(-1, 6).double()
        b = (e * k.sqrt()[:, None]).reshape(-1).double()
        step = torch.linalg.solve(K.T @ K + 1e-9 * torch.eye(6, device=shape.device).double() * (K.T @ K).diagonal().max(), K.T @ b)
        one = one.turned(step[None].float(), pivot)
    # The same correction for every picture, as a turn and shift of the resting head itself.
    A0, c0 = cams.A[start], cams.at[start]
    R = A0.T @ one.A[0]
    shift = c0 - R @ one.at[0]
    out = Cameras(cams.A @ R, (cams.at - shift) @ R, cams.f, cams.size)
    e = at - out.see(shape.x[None].expand(len(cams.A), -1, -1))[0][start][v]
    off = torch.zeros(len(shape.x), 3, device=shape.device)
    k = (open_ / (unsure.clamp_min(0.5 * px) / px) ** 2) / (1 + (e**2).sum(1) / (12 * px) ** 2)
    off.index_add_(0, v, torch.cat([e * k[:, None], k[:, None]], 1))
    have = off[:, 2] > 0
    off = spread(shape, off[:, :2] / off[:, 2:].clamp_min(1e-9), have.float() * 5, 8e-3)
    return out, off, dict(off_mm=[round(float(torch.quantile(e.norm(dim=1)[open_], q) / px), 2) for q in (0.5, 0.9)])


AT_REST = 4.0  # mm that nine in ten points of a resting face may lie beside the sculpt. Resting starts gave 1.6 to 1.9, one in the middle of a laugh 15


class NotAtRest(ValueError):
    """Everything is measured against a film's first pictures. In one that begins in the middle of a laugh the laugh would count as rest, and calm as its opposite."""


class Film:
    """One film as the tracker and the finder saw it, laid onto the sculpt."""

    def __init__(self, film: Path, shape: Shape, net=None, start: int = REST, lean: np.ndarray | None = None, log=print) -> None:
        import torch

        from .face_reader import frames

        f32 = lambda v: torch.as_tensor(np.asarray(v), device=shape.device, dtype=torch.float32)
        clean, kept, self.normals = (FILMS / f"{film.stem}_{k}.npz" for k in ("clean", "tracks", "seen"))
        self.film, self.shape, self.start = film, shape, start
        if clean.is_file() and not self.normals.is_file():
            raise FileNotFoundError(f"{self.normals.name} is missing, which says how the skin faces in each picture. It is deleted once this step has used it; `film_reader see {film}` makes it again")
        r = dict(np.load(clean if clean.is_file() else FILMS / f"{film.stem}.npz"))  # film_reader.py's numbers, where it has read this film, else those of the 729 points
        self.clean = clean.is_file()
        self.fps = float(r["fps"])
        self.psi = f32(r["psi"])
        self.rest = f32(r["rest"]) if self.clean else self.psi[1 : max(4, round(0.25 * self.fps))].median(0).values
        played = Cameras.of(r, shape)  # as the page plays this film
        self.cams, self.offset, self.laid = settle(shape, played, r, start, lean)
        if self.laid["off_mm"][1] > AT_REST:
            raise NotAtRest(f"{film.stem} does not begin at rest: in picture {start} nine in ten points of the face lie up to {self.laid['off_mm'][1]} mm beside the sculpt")
        x = self.at_numbers(self.psi)
        self.seen = visible(shape, self.cams, x)
        if not kept.is_file() or kept.stat().st_mtime < film.stat().st_mtime or np.load(kept)["offset"].shape[0] != len(shape.points):
            at, sure = followed(net or tracker(), frames([film])[0], tiles(shape, self.cams, x, self.seen, self.cams.size), start, self.cams.see(x)[0][start] + self.offset, log)
            np.savez_compressed(kept, at=at.cpu().numpy(), sure=np.rint(255 * sure.cpu().numpy()).astype(np.uint8), offset=self.offset.cpu().numpy())
        k = np.load(kept)
        self.offset = f32(k["offset"])  # where the tracker began
        self.at, self.sure = f32(k["at"]), f32(k["sure"]) / 255
        self.lost = torch.stack([v[ok].quantile(0.75) if (ok := o > 0.3).any() else v.new_zeros(()) for v, o in zip(self.sure, self.seen)]) < 0.5  # pictures in which the tracker does not find her: a jump, a blur
        self.goal = self.at - self.offset
        open_ = (self.seen * 1.5 - 0.3).clamp(0, 1)
        self.open = open_ * open_[start]
        self.weight = self.sure * self.open
        if self.clean:
            # The red of the lips is no place for a tracker: teeth and tongue come and go beside it. There the numbers count that film_reader.py fitted to the
            # outline of the lips, so that lips stay where they are and the skin around them moves to fit.
            lip = played.see(self.as_played())[0]
            red = torch.as_tensor(shape.red > 0.5, device=shape.device)
            self.goal[:, red] = (lip - lip[start] + self.cams.see(shape.x[None].expand(len(lip), -1, -1))[0][start])[:, red]
            self.weight = torch.where(red, self.open, self.weight)

    def at_numbers(self, psi):
        import torch

        return self.shape.x + torch.einsum("tk,knc->tnc", psi - self.rest, self.shape.E)

    def as_played(self):
        """Where the page puts the points in this film: with the 112 of Google's numbers that it keeps."""
        import torch

        return self.shape.x + torch.einsum("tk,knc->tnc", (self.psi - self.rest) @ self.shape.pick.T, self.shape.E[torch.as_tensor(KEPT, device=self.shape.device)])

    def refit(self) -> None:
        """Google's numbers and the head's pose once more, from all points."""
        self.psi, self.cams, _ = numbers(self.shape, self.cams, self.goal, self.weight, self.psi, self.rest)

    def finish(self, x, log=print, **how):
        """From a first idea of where the points are to where the pictures say they are."""
        shape, more = self.shape, {}
        if self.clean:
            s = np.load(self.normals)
            n, certain = facing({k: s[k] for k in ("normals", "box", "parts", "parts_box")}, self.cams, self.at, blur=1.2)
            i = self.start
            more = dict(face=swung(n[i][None].expand_as(n), n, shape.normals(x)[i][None].expand_as(n)), face_sure=certain * certain[i] * self.open)
        left, _, self.miss = leftover(shape, self.cams, x, self.goal, self.weight, **more, **how, log=log)
        self.move = x + left - shape.x
        self.certain = self.sure * (self.seen / 0.3).clamp(0, 1) * (self.seen[self.start] / 0.3).clamp(0, 1) / (1 + (self.miss / 0.8e-3) ** 2) ** 2
        self.certain[self.lost] = 0
        return self.move

    def write(self) -> Path:
        c = lambda v: v.cpu().numpy()
        out, unit = FILMS / f"{self.film.stem}_dense.npz", 1e-5
        np.savez_compressed(out, points=self.shape.points.astype(np.int32), move=np.rint(np.clip(c(self.move) / unit, -32767, 32767)).astype(np.int16), unit=unit, sure=np.rint(255 * c(self.certain.clamp(0, 1))).astype(np.uint8), psi=c(self.psi), rest=c(self.rest),
                            camera=np.concatenate([c(self.cams.A).reshape(-1, 9), c(self.cams.at)], 1), focal=self.cams.f, size=np.array(self.cams.size), fps=self.fps, start=self.start, laid=np.array(self.laid["off_mm"]), offset=c(self.offset), film=self.film.name, note="read from a film made with MiniMax H3: for private research only")
        self.normals.unlink(missing_ok=True)  # 140 MB a film, and this was the last step that reads it
        return out


def due(film: Path) -> bool:
    """Whether a film's numbers are there and its points have not been followed since."""
    clean, done = (FILMS / f"{film.stem}_{k}.npz" for k in ("clean", "dense"))
    if not clean.is_file():
        print(f"[dense] left out: film_reader.py has not read {film.stem}", flush=True)
    return clean.is_file() and not (done.is_file() and done.stat().st_mtime > clean.stat().st_mtime)


def read(film: Path, shape: Shape, net=None, log=print) -> Path:
    """Everything one film by itself says about how the skin moves."""
    t0 = time.monotonic()
    f = Film(film, shape, net, log=log)
    if f.clean:  # what the page plays already, and only what is missing on top of it
        x = f.as_played()
        found = posed(shape, f.cams, x, f.goal, f.weight)
        for new, old in ((found.A, f.cams.A), (found.at, f.cams.at)):  # where the tracker had lost her the page's pose stands
            new[f.lost] = old[f.lost]
        f.cams = found
    else:
        f.refit()
        x = f.at_numbers(f.psi)
    f.finish(x, log)
    out = f.write()
    log(f"[dense] {film.stem}: {len(f.at)} pictures in {time.monotonic() - t0:.0f}s; at rest the film's face lies {f.laid['off_mm'][0]} mm beside the sculpt's (nine in ten under {f.laid['off_mm'][1]}); {out.stat().st_size / 1e6:.0f} MB", flush=True)
    return out


# ---- all films of one person together


def ease(a: float, b: float, v):
    """0 at a, 1 at b, smoothly between."""
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


LOWER = ("cheeks", "cheekbones", "chin", "round upper lip", "round lower lip", "nose", "by the ear")  # the regions that the shapes speak for


def lower_face(shape: Shape) -> tuple[np.ndarray, np.ndarray]:
    """How much of the shapes each point takes, 0 to 1, out of the skin and along it: all of it on cheeks, chin, nose and the skin round the mouth; nothing at the
    lids' edges, in the ears, on the forehead or down the neck. The place of the lips is known better from their outline, so along the skin nothing moves on the
    red; but outwards the red goes along with the skin beside it, or its edge would stand as a crease, less and less towards the line where the lips touch at rest."""
    from scipy.spatial import cKDTree

    x = shape.x.cpu().numpy().astype(np.float64) * 1e3
    far = lambda k: cKDTree(x[k]).query(x)[0]
    inner = shape.inside > 0.1
    own = np.any([shape.regions[k] for k in LOWER], 0) & ~inner
    red, upper, lower = ((v > 0.5) & ~inner for v in (shape.red, shape.upper, shape.lower))
    i, j = np.concatenate([shape.quads[:, [k, (k + 1) % 4]] for k in range(4)] + [shape.quads[:, [(k + 1) % 4, k]] for k in range(4)]).T
    line = (upper & (far(lower) < 1)) | (lower & (far(upper) < 1))
    line[i[red[i] & inner[j]]] = True
    m = ease(14, 0, far(own | red))
    m *= ease(3, 10, far(shape.lids)) * ease(1, 8, far(shape.regions["ears"])) * ease(0, 6, far(line))
    m = np.where(inner | (m < 1e-6), 0, m)
    return m, m * ease(0, 5, far(red))


def behind(shape: Shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What lines mouth and nose goes along with the skin in front of it, or it would come through where that is pushed in: which points, with which of the skin,
    and how much (all of it up to 5 mm behind, nothing from 12 mm)."""
    from scipy.spatial import cKDTree

    x = shape.x.cpu().numpy().astype(np.float64) * 1e3
    skin, inner = np.flatnonzero(shape.inside <= 0.1), np.flatnonzero((shape.inside > 0.1) & ~shape.lids)
    d, j = cKDTree(x[skin]).query(x[inner])
    return inner, skin[j], ease(12, 5, d)


class Playable:
    """What her face does beyond Google's numbers, learned from her films: up to 32 shapes, and how much of each belongs to given face numbers."""

    def __init__(self, shape: Shape) -> None:
        import torch

        self.shape = shape
        self.where, along = lower_face(shape)
        self.on = np.flatnonzero(self.where > 1e-3)
        self.k = torch.as_tensor(self.on, device=shape.device)
        self.m, self.along = (torch.as_tensor(v[self.on], device=shape.device, dtype=torch.float32) for v in (self.where, along))
        self.facing = shape.normals(shape.x[None])[0][self.k]
        self.pick = shape.pick
        self.G = shape.E[torch.as_tensor(KEPT, device=shape.device)][:, self.k]
        self.films = {}

    def worn(self, d):
        """As much of a movement (..., N, 3) as each point takes."""
        out = (d * self.facing).sum(-1, keepdim=True) * self.facing
        return out * self.m[:, None] + (d - out) * self.along[:, None]

    def features(self, n):
        """The page's own 112 numbers (T, 112) as the rule takes them: the 64 of the lower face, their positive and their negative parts."""
        import torch

        low = n[:, 48:]
        return torch.cat([low, low.clamp_min(0), low.clamp_max(0)], 1)

    def take(self, film: str, every: int = 1, frames: slice | None = None, name: str | None = None) -> None:
        """What one film shows beyond the numbers that the page plays for it."""
        import torch

        f32 = lambda v: torch.as_tensor(np.asarray(v), device=self.shape.device, dtype=torch.float32)
        d, r = np.load(FILMS / f"{film}_dense.npz"), np.load(FILMS / f"{film}_clean.npz")
        assert np.array_equal(d["points"], self.shape.points)
        k = np.arange(len(r["psi"]))[frames or slice(None)][::every]
        k = k[np.percentile(d["sure"][k][:, self.on[self.where[self.on] > 0.5]], 75, axis=1) > 127]  # not those in which the tracker had lost her
        n = f32(r["psi"][k] - r["rest"]) @ self.pick.T
        move = f32(d["move"][k][:, self.on]) * float(d["unit"])
        self.films[name or film] = dict(n=n, f=self.features(n), left=move - torch.einsum("tk,knc->tnc", n, self.G), sure=0.03 + f32(d["sure"][k][:, self.on]) / 255, away=f32(d["camera"][k, 6:9]), frames=k)

    def fit(self, films: list[str], stiff: float = 60.0, count: int = 32, deep: float = 0.02, even: float = 0.5, by_size: float = 0.0, loose: float = 3e-3, rounds: int = 3):
        """The rule (192 numbers to `count` amounts) and the shapes, from these films. deep: how much what a film says along its own line of sight counts beside
        what it says across it; a film from another side says that better. even: how alike neighbouring points are treated whether seen or not (what is hidden was
        filled in smoothly). by_size: numbers that hardly move the skin are read with much noise, so they may say less, by this power of what they move. loose: a
        point this far (metres) from what the rule says about it counts a quarter in the next round: there the tracker slipped."""
        import torch

        full, away = (torch.cat([self.films[f][k] for f in films]) for k in ("f", "away"))
        size = self.G[48:].pow(2).sum(-1).mean(1).sqrt()
        size = (size / size.max()).pow(by_size).repeat(3)
        # What the numbers do together can be said with far fewer: the rest is noise that costs time.
        _, _, turn = torch.linalg.svd((full * size).double(), full_matrices=False)
        turn = turn[:72].float()
        F = full * size @ turn.T
        N, K = len(self.on), F.shape[1]
        P = torch.eye(3, device=F.device) - (1 - deep) * away[:, :, None] * away[:, None, :]
        C = torch.zeros(N, K, 3, device=F.device)
        one, two = torch.triu_indices(K, K, device=F.device)
        pairs = F[:, one] * F[:, two]
        step = 400
        for a in range(0, N, step):
            s = slice(a, a + step)
            w = torch.cat([self.films[f]["sure"][:, s] for f in films]).T  # n, T
            sure = even + (1 - even) * w
            y = torch.cat([self.films[f]["left"][:, s] for f in films])
            n, w, q = len(w), sure, torch.arange(3 * K, device=F.device)
            for lap in range(rounds):
                H = torch.zeros(n, 3 * K, 3 * K, device=F.device)
                for i in range(3):
                    for j in range(i, 3):
                        h = (w * P[:, i, j]) @ pairs
                        for a_, b_ in ((i, j), (j, i)):
                            H[:, a_ * K + one, b_ * K + two] = H[:, a_ * K + two, b_ * K + one] = h
                H[:, q, q] += stiff
                g = torch.einsum("tk,tni->nik", F, torch.einsum("tij,tnj->tni", P, y) * w.T[..., None]).reshape(n, 3 * K)
                C[s] = torch.cholesky_solve(g[..., None], torch.linalg.cholesky(H)).reshape(n, 3, K).transpose(1, 2)
                if lap + 1 < rounds:
                    e = y - torch.einsum("tk,nkc->tnc", F, C[s])
                    e = e - (1 - deep) * (e * away[:, None]).sum(-1, keepdim=True) * away[:, None]
                    w = sure / (1 + (e.pow(2).sum(-1).T / loose**2)) ** 2
        C, F = torch.einsum("nkc,kf->nfc", C, turn * size), full
        w = (self.shape.mass[self.k] / self.shape.mass[self.k].mean()).sqrt()[:, None] * (0.1 + self.m[:, None])
        # The shapes: the directions in which what the rule says varies most over the films.
        X = (torch.einsum("tk,nkc->tnc", F, C) * w).flatten(1)
        size, u = torch.linalg.eigh((X @ X.T).double())
        size, u = size.flip(0)[:count].clamp_min(1e-18), u.flip(1)[:, :count].float()
        V = (u.T @ X / size.sqrt().float()[:, None]).reshape(-1, N, 3)  # orthonormal once weighted
        A = torch.einsum("nkc,nc,snc->sk", C, w.expand(-1, 3), V)
        shapes = V / w  # one unit moves a point by this many metres
        size_ = (F @ A.T).abs().quantile(0.998, 0).clamp_min(1e-9)
        return shapes * size_[:, None, None], A / size_[:, None], float(size.sum() / X.pow(2).sum())

    def says(self, shapes, rule, f, most: float = 1.15):
        import torch

        return torch.einsum("ts,snc->tnc", (f @ rule.T).clamp(-most, most), shapes)


def on_page(points: np.ndarray) -> np.ndarray:
    """Which of these points of the body's mesh each vertex is that the page's face can move (space.json, `face`), -1 for the few that are none."""
    from .detail import Fine
    from .expressions import HOME, body_vertices
    from .model import Skin

    about = json.loads((HOME / "space.json").read_text())["arrays"]["face"]
    face = np.frombuffer((HOME / "space.bin").read_bytes(), about["type"], int(np.prod(about["shape"])), about["at"]).astype(np.int64)
    skin = Skin()
    up, _, src = body_vertices(skin, Fine(skin))
    slot = np.full(up.shape[0], -1)
    slot[points] = np.arange(len(points))
    return slot[src[face]]


def explained(n: np.ndarray, A: np.ndarray, turns: int = 60) -> np.ndarray:
    """How much of each of a person's own expressions (rows of A) is in these faces (rows of n, the same numbers): `explain` in face.js. Any expression goes along with any face a little, by chance; only
    what goes beyond that counts, or a smile is read as some anger too and gets its folds. What is left is scaled back, so that a pure expression stays whole."""
    G, chance = A @ A.T, 1 / np.sqrt(A.shape[1])
    g = G.diagonal()
    b, w = n @ A.T - chance * np.sqrt((n**2).sum(1)[:, None] * g), np.zeros((len(n), len(A)))
    for _ in range(turns):
        for m in range(len(A)):
            w[:, m] = np.clip((b[:, m] - w @ G[:, m] + w[:, m] * g[m]) / (g[m] + 0.015 * g.max() + 1e-9), 0, 1.25)
    return np.minimum(w / (1 - chance), 1.25)


def ready(who: str, films: list[str] | None = None) -> list[str]:
    """Films of `who` that film_reader.py has read and that have been followed point by point since. One with "unseen" in its name is for testing and never learned from."""
    out = []
    for f in sorted(FILMS.glob(f"{who}_*_clean.npz")):
        name, d = f.name[: -len("_clean.npz")], FILMS / f.name.replace("_clean", "_dense")
        if "unseen" not in name and (not films or name in films) and d.is_file() and d.stat().st_mtime > f.stat().st_mtime:
            with np.load(d) as z:
                if "laid" in z and z["laid"][1] < AT_REST:
                    out.append(name)
    return out


def learn(shape: Shape, name: str, films: list[str] | None = None, without: list[str] = (), test: bool = False, log=print) -> Path | None:
    """The shapes and the rule of one person from all films that are ready: workspace/filmed/<name>_shapes.npz, in the form that face.js reads."""
    import torch

    t0 = time.monotonic()
    play = Playable(shape)
    names = [f for f in ready(re.sub(r"-v\d+$", "", name), films) if f not in without]
    if not names:
        return log(f"[dense] {name}: no film of this person has been followed, so there is nothing to learn from", flush=True)
    for f in names:
        play.take(f, every=2)
    log(f"[dense] {name}: learning from {len(names)} films: {', '.join(names)}", flush=True)

    def off(f, says):  # across the line of sight, where it was seen: a film cannot say how far it is wrong along it
        d = play.films[f]
        e, a = d["left"] - says, d["away"][:, None]
        e = (e - (e * a).sum(-1, keepdim=True) * a).norm(dim=-1) * 1e3
        ok = d["sure"] > 0.5
        rows = {}
        for r in LOWER:
            m = torch.as_tensor(shape.regions[r][play.on] & (play.where[play.on] > 0.3), device=e.device)
            v = e[:, m][ok[:, m]]
            rows[r] = v[torch.randperm(len(v), device=e.device)[:100000]]
        return rows

    if test:
        before, after = [], []
        for f in names:
            shapes, rule, _ = play.fit([g for g in names if g != f])
            before.append(off(f, 0)), after.append(off(f, play.worn(play.says(shapes, rule, play.films[f]["f"]))))
        for r in LOWER:
            a, b = (torch.cat([q[r] for q in v]) for v in (before, after))
            log(f"[dense] {r:16} each film left out: the page's numbers {a.quantile(0.5):.2f} mm off (nine in ten under {a.quantile(0.9):.2f}), with the shapes {b.quantile(0.5):.2f} ({b.quantile(0.9):.2f})")
    shapes, rule, share = play.fit(names)
    film = np.zeros((len(shapes), len(shape.x) + 1, 3), np.float32)  # the last for the few vertices of the page that are none of our points
    film[:, play.on] = play.worn(shapes).cpu().numpy()
    inner, front, share_ = behind(shape)
    film[:, inner] = film[:, front] * share_[None, :, None]
    where = on_page(shape.points)
    film = film[:, where]
    out = FILMS / f"{name}_shapes.npz"
    np.savez_compressed(out, film=np.rint(1e6 * film).clip(-32767, 32767).astype(np.int16), film_rule=rule.cpu().numpy().astype(np.float32), film_most=1.15, covers=np.r_[play.where, 0.0][where].astype(np.float32), films=np.array(names))
    log(f"[dense] {name}: {len(film)} shapes hold {share:.1%} of the rule, the largest moves the skin {1e3 * np.abs(film).max():.1f} mm; {time.monotonic() - t0:.0f}s")
    return out


def page(name: str) -> None:
    """Put the learned shapes into the page's face file of this person."""
    from . import folds
    from .expressions import HOME

    if not (FILMS / f"{name}_shapes.npz").is_file():
        return print(f"[dense] {name}: nothing learned from films", flush=True)
    z, base = np.load(FILMS / f"{name}_shapes.npz"), HOME / name / "face"
    about = json.loads(base.with_suffix(".json").read_text())
    folds.add(base, {**about, "film_most": float(z["film_most"]), "film_from": z["films"].tolist()}, {k: z[k] for k in ("film", "film_rule")})


# ---- the page beside the film, on the skin itself

# Points of the body's mesh, the same for everybody, that talk moves up and down. The corners are skin just outside the lips: the red itself is not followed.
PLACES = {
    "nose tip": (23371, 79259, 79266, 123991), "nostrils": (29345, 91181, 23465, 79441, 29979, 92382, 78860, 23168), "cheeks": (85407, 121622, 85411, 26689, 20035, 72087, 115584, 72082),
    "corners": (79415, 117510, 79410, 23450, 124046, 30044, 92497, 124047), "chin": (23521, 79532, 79530, 79531),
}
ALIKE, SIZE, STILL = 0.85, (0.85, 1.15), 0.3  # the least course, the range of sizes, and the spread in mm under which a film says nothing about a place
CLOSE = 0.25  # mm: two courses that stay this near each other are the same, whatever their size: a nose that moves half a millimetre may be a tenth off


def played(name: str) -> list[str]:
    """The films whose faces this person shows on the page while speaking and listening."""
    book = ROOT / "web" / "public" / "lab" / "speech" / re.sub(r"-v\d+$", "", name) / "speech.json"
    book = json.loads(book.read_text()) if book.is_file() else {"takes": []}
    return sorted({f for t in book["takes"] + book.get("hears", []) if (f := t.get("film") or (t.get("face") or {}).get("film"))})


def judge(films: list[str], name: str, log=print) -> bool:
    """Does the page move the skin up and down as the film does? For each place the course (how alike the two curves are) and the size (their spread, the film's = 1),
    over all pictures that show it, straight from the page's own code: no camera, no nod and no finder come between. Says one line a film; false if any place misses."""
    from .folds import poses

    good, rest, where = True, None, {}
    for film in films:
        if not (FILMS / f"{film}_dense.npz").is_file():
            log(f"{film}: never followed point by point, so nothing can be said (dense read)", flush=True)
            continue
        z, r = np.load(FILMS / f"{film}_dense.npz"), np.load(FILMS / f"{film}_clean.npz")
        points = z["points"]
        if (key := points.tobytes()) not in where:
            seat = on_page(points)
            back = np.full(len(points), -1)
            back[seat[seat >= 0]] = np.flatnonzero(seat >= 0)
            where[key] = {k: np.searchsorted(points, v) for k, v in PLACES.items()}, back
        at, back = where[key]
        ids = np.concatenate(list(at.values()))
        rest = poses(name, [{}])[0] if rest is None else rest
        n = r["psi"] - r["rest"]
        ours = 1e3 * np.concatenate([poses(name, [{"raw": np.round(v, 4).tolist()} for v in n[a : a + 80]])[:, back[ids], 1] for a in range(0, len(n), 80)]) - 1e3 * rest[back[ids], 1]
        hers, sure, said, a = 1e3 * float(z["unit"]) * z["move"][:, ids, 1], z["sure"][:, ids] / 255.0, [], 0
        for k, v in at.items():
            w, h, o = (q[:, a : a + len(v)] for q in (sure, hers, ours))
            a, ok = a + len(v), w.mean(1) > 0.25
            h, o = ((q * w).sum(1)[ok] / w.sum(1)[ok] for q in (h, o))
            if ok.sum() < 24 or h.std() < STILL:
                said.append(f"{k} hardly {'moves' if ok.sum() >= 24 else 'seen'}")
                continue
            alike, size = float(np.corrcoef(h, o)[0, 1]), float(o.std() / h.std())
            fine = (alike >= ALIKE and SIZE[0] <= size <= SIZE[1]) or float((o - h).std()) < CLOSE
            good &= fine
            said.append(f"{k} {alike:.2f} x{size:.2f}{'' if fine else ' MISSES'}")
        log(f"{film}: {', '.join(said)}", flush=True)
    return good


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = a.add_subparsers(dest="what", required=True)
    p = what.add_parser("read")
    p.add_argument("ws", type=Path)
    p.add_argument("films", type=Path, nargs="+", help="those that film_reader.py has read; one that was followed since is not followed again")
    p.add_argument("--tag", required=True)
    p.add_argument("--again", action="store_true", help="all of them, whether they were followed before or not")
    p = what.add_parser("learn")
    p.add_argument("ws", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--id", required=True)
    p.add_argument("--films", nargs="*", help="only these; without it all that are ready")
    p.add_argument("--without", nargs="*", default=[], help="films kept for testing")
    p.add_argument("--test", action="store_true", help="say how well each film is foretold by the others")
    p = what.add_parser("page")
    p.add_argument("--id", required=True)
    p = what.add_parser("judge")
    p.add_argument("films", nargs="*", help="films that `read` has followed, as files or by name; without it all that the page plays")
    p.add_argument("--id", required=True)
    o = a.parse_args()
    if o.what == "page":
        return page(o.id)
    if o.what == "judge":
        sys.exit(0 if judge([Path(f).stem for f in o.films] or played(o.id), o.id) else 1)
    import torch

    torch.set_num_threads(8)  # with all of a rented machine's 256 it spends its time starting them
    torch.set_grad_enabled(False)
    if o.what == "read":
        new, missed = [f for f in o.films if o.again or due(f)], False
        shape, net = (Shape(o.ws, o.tag), tracker()) if new else (None, None)
        for film in new:
            try:
                read(film, shape, net)
            except (NotAtRest, FileNotFoundError) as e:
                missed |= isinstance(e, FileNotFoundError)
                print(f"[dense] left out: {e}", flush=True)
        sys.exit(1 if missed else 0)
    else:
        there = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 4e9  # small enough for any processor as well
        learn(Shape(o.ws, o.tag, device="cuda" if there else "cpu"), o.id, o.films, o.without, o.test)


if __name__ == "__main__":
    main()
