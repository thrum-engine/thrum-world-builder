"""Pores and fine lines read from one evenly lit photograph of skin, as slopes laid on its coarse normals.

    python -m thrum_pipeline.sculpt.joint.skin_reader train <folder of rendered views> <weights.pt> [--steps 7000] [--start weights.pt]

No public model does this. Those that read normals of people (Sapiens2 the best of them) stop at about two millimetres and take every freckle for a dent; "dark is deep" does the same. In even light
relief and colour can only be told apart by their pattern, so this small network has learned the pattern: from a scanned face, drawn in even light with its true normals beside it, and covered at random
with freckles, blotches, grain and the lattice of a drawing model, none of which has any relief. Where it cannot tell, it says less rather than more.

How it was made and measured: workspace/studies/normals/PLAN.md. The scan is Lee Perry-Smith's head by Infinite Realities, CC BY 3.0.
"""

from __future__ import annotations

import argparse
import glob
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FINE, COARSE = 6 / 5.3, 8 / 5.3  # mm: relief narrower than about 6 mm is read; the coarse normals that go in have nothing narrower than about 8
WAYS = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.25, 1.0, 0.95], [0.45, 0.85, 1.25], [0.7, 1.0, 1.1]])  # what makes skin darker without relief: grain, grain, blood, melanin, both


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def blur(a: torch.Tensor, s: float) -> torch.Tensor:
    """[channels, height, width], `s` in pixels."""
    if s < 0.3:
        return a
    r = max(1, int(3 * s + 0.5))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=a.device, dtype=a.dtype) / s) ** 2)
    k, c = k / k.sum(), a.shape[0]
    a = a[:, None]
    a = F.conv2d(F.pad(a, (r, r, 0, 0), "replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(a, (0, 0, r, r), "replicate"), k.view(1, 1, -1, 1))[:, 0]


def within(a: torch.Tensor, on: torch.Tensor, s: float) -> torch.Tensor:
    """Blurred over the skin alone."""
    return blur(a * on, s) / blur(on, s).clamp_min(1e-3)


def light(rgb: torch.Tensor) -> torch.Tensor:
    a = rgb / 255.0
    return torch.log(torch.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4) + 0.01)


def inputs(L: torch.Tensor, coarse: torch.Tensor, on: torch.Tensor, mm: float) -> torch.Tensor:
    broad = within(L, on, COARSE / mm)
    return torch.cat([(L - broad) * on * 6, (broad + 1.0) * on, coarse * on, torch.full_like(on, math.log(mm / 0.08)), on], 0)


class Block(nn.Module):
    def __init__(self, a: int, b: int):
        super().__init__()
        conv = lambda i: nn.Conv2d(i, b, 3, padding=1, padding_mode="replicate")
        self.n = nn.Sequential(conv(a), nn.GroupNorm(8, b), nn.GELU(), conv(b), nn.GroupNorm(8, b), nn.GELU())
        self.k = nn.Conv2d(a, b, 1)

    def forward(self, x):
        return self.n(x) + self.k(x)


class Near(nn.Module):
    """What GroupNorm does, for each place with the `wide` pixels round it instead of the whole tile: the size of the pieces it has learned from. Over a tile of 1024 a nostril or the ground behind her
    changes how strongly all pores of a cheek are read, by up to a quarter, and where the tiles happen to lie shows in the relief."""

    def __init__(self, of: nn.GroupNorm, wide: int):
        super().__init__()
        self.of, self.cell = of, max(1, wide // 16)

    def forward(self, x):
        n, c, h, w = x.shape
        y = x.float().view(n, self.of.num_groups, -1, h, w)
        k = self.cell
        mean, square = (F.avg_pool2d(a, k, ceil_mode=True, count_include_pad=False) for a in (y.mean(2), y.pow(2).mean(2)))
        for _ in range(2):  # twice over eleven cells is as broad as once over sixteen, and has no edge
            mean, square = (F.avg_pool2d(a, 11, 1, 5, count_include_pad=False) for a in (mean, square))
        much = (square - mean.pow(2)).clamp_min(0)
        up = lambda a: F.interpolate(a, scale_factor=k, mode="bilinear", align_corners=False)[:, :, None, :h, :w] if k > 1 else a[:, :, None]
        y = (y - up(mean)) / (up(much) + self.of.eps).sqrt()
        return (y.view(n, c, h, w) * self.of.weight[None, :, None, None] + self.of.bias[None, :, None, None]).to(x.dtype)


def evened(net: "Net", wide: int = 256) -> "Net":
    """The network with every place weighed against what is near it."""
    for blocks, sizes in ((net.a, (1, 2, 4, 8)), (net.b, (4, 2, 1))):
        for block, by in zip(blocks, sizes):
            for i, part in enumerate(block.n):
                if isinstance(part, nn.GroupNorm):
                    block.n[i] = Near(part, wide // by)
    return net


class Net(nn.Module):
    """Three times down, three times up again. Out come two slopes, to the right and up."""

    def __init__(self, i: int = 11, c: tuple = (48, 96, 192, 320)):
        super().__init__()
        self.a = nn.ModuleList([Block(i if j == 0 else c[j - 1], c[j]) for j in range(4)])
        self.b = nn.ModuleList([Block(c[j] + c[j + 1], c[j]) for j in (2, 1, 0)])
        self.o = nn.Conv2d(c[0], 2, 1)
        nn.init.zeros_(self.o.weight)

    def forward(self, x):
        k = []
        for j, m in enumerate(self.a):
            x = m(x if j == 0 else F.avg_pool2d(x, 2))
            k.append(x)
        for m, y in zip(self.b, k[-2::-1]):
            x = m(torch.cat([F.interpolate(x, size=y.shape[2:], mode="bilinear", align_corners=False), y], 1))
        return self.o(x) * 0.1


@torch.no_grad()
def read(weights: Path, rgb: np.ndarray, coarse: np.ndarray, mm: float, tile: int = 1024, edge: int = 160) -> np.ndarray:
    """What the fine relief adds to the coarse normals of a picture, [height, width, 3] in the camera's axes (right, up, towards it). `mm`: millimetres a pixel, .02 to .13.

    Band by band, so that only a few thousand rows are in memory at a time: a picture of 61 MP read as a whole takes 8 GB."""
    D = device()
    net = Net().to(D).eval()
    net.load_state_dict(torch.load(weights, map_location=D, weights_only=True))
    if D == "mps":  # a tile takes 2 GB instead of 4, and what is read differs by less than a thousandth
        net.half()
    net = evened(net)
    H, W = rgb.shape[:2]
    out, w, base = np.zeros((H, W, 2), np.float32), np.zeros((H, W), np.float32), np.zeros((H, W, 4), np.float16)
    v = torch.hann_window(tile, periodic=False, device=D).clamp_min(1e-3)
    win = (v[:, None] * v[None])[None]
    starts = lambda size: sorted({min(max(0, size - tile), k) for k in range(0, size, tile - 2 * edge)})
    far = int(3 * COARSE / mm) + 8  # as far as a blur looks
    for y in starts(H):
        a, b = max(0, y - far), min(H, y + tile + far)
        L = light(torch.tensor(rgb[a:b].astype(np.float32), device=D).permute(2, 0, 1))
        n = torch.tensor(coarse[a:b].astype(np.float32), device=D).permute(2, 0, 1)
        on = (n.pow(2).sum(0, keepdim=True) > 0.5).float()
        on = 1 - F.max_pool2d(1 - on, 9, 1, 4)
        way = within(n, on, FINE / mm)
        X = inputs(L, within(n, on, COARSE / mm), on, mm)[:, y - a : y - a + tile]
        base[y : y + tile] = torch.cat([way / way.norm(dim=0, keepdim=True).clamp_min(1e-6), on], 0)[:, y - a : y - a + tile].permute(1, 2, 0).cpu().numpy()
        got, much = torch.zeros(2, X.shape[1], W, device=D), torch.zeros(1, X.shape[1], W, device=D)
        for x in starts(W):
            i = X[:, :, x : x + tile]
            h, g = i.shape[1:]
            if float(i[-1].sum()) < 1:
                continue
            i = F.pad(i, (0, -g % 8, 0, -h % 8), "replicate")
            with torch.autocast(D, torch.bfloat16, enabled=D == "cuda"):
                p = net((i.half() if D == "mps" else i)[None])[0, :, :h, :g].float()
            got[:, :, x : x + tile] += p * win[:, :h, :g]
            much[:, :, x : x + tile] += win[:, :h, :g]
        out[y : y + tile] += got.permute(1, 2, 0).cpu().numpy()
        w[y : y + tile] += much[0].cpu().numpy()
        if D == "mps":
            torch.mps.empty_cache()  # or everything a band ever needed stays taken
    out *= (base[..., 3] / np.maximum(w, 1e-6))[..., None]
    # A slope seen from the side: along the skin, not along the picture.
    z = -(out * base[..., :2]).sum(2) / np.maximum(base[..., 2], 0.25)
    return np.dstack([out, z])


# ---------------------------------------------------------------- learning


def load(f: str) -> dict:
    """One rendered view: `rgb`, true `normal`, `uv` of the scan and `mm` a pixel. One half of the face (u < .49) is learned from, the other judges."""
    D, d = device(), np.load(f)
    n = torch.tensor(d["normal"].astype(np.float32), device=D).permute(2, 0, 1)
    on = (n.pow(2).sum(0, keepdim=True) > 0.5).float()
    L, mm = light(torch.tensor(d["rgb"].astype(np.float32), device=D).permute(2, 0, 1)), float(d["mm"])
    u = torch.tensor(d["uv"][..., 0].astype(np.float32), device=D)[None]
    smooth = within(n, on, FINE / mm)
    jump, r = (n - smooth).pow(2).sum(0, keepdim=True).sqrt(), max(2, round(1.2 / mm))
    good = on * (F.max_pool2d(1 - on, 2 * r + 1, 1, r) < 0.5) * (n[2:3] > 0.3) * (jump < 0.55)
    return dict(L=L, on=on, mm=mm, T=((n - smooth)[:2] * good).half(), good=good, train=(good * (u < 0.49)).half(), test=good * (u > 0.51), coarse=within(n, on, COARSE / mm))


def mottled(L: torch.Tensor, on: torch.Tensor, mm: float, r: np.random.Generator) -> torch.Tensor:
    """Skin is spotted in every size without being rough, and a drawing model adds grain and a faint lattice of 16 pixels. None of it is relief."""
    out, (H, W) = L, L.shape[1:]
    for wide in (0.15, 0.3, 0.6, 1.2, 2.4, 4.8):
        s, a = wide / 2.35 / mm, float(np.exp(r.uniform(np.log(0.002), np.log(0.028))))
        if s < 0.35 or r.random() < 0.25:
            continue
        z = torch.randn(1, H, W, device=L.device)
        b = blur(z, s) - blur(z, 2 * s)
        b = b / b.std().clamp_min(1e-6)
        if r.random() < 0.3:  # some of it in spots
            b = b.sign() * b.abs().pow(1.5) * 0.8
        if r.random() < 0.35:  # only dark ones
            b = -F.relu(b - 1.0) * 1.5
        out = out + a * b * WAYS[int(r.integers(len(WAYS)))].to(L.device)[:, None, None]
    if r.random() < 0.4:
        k = 16 if r.random() < 0.7 else 8
        y, x = torch.meshgrid(torch.arange(H, device=L.device), torch.arange(W, device=L.device), indexing="ij")
        f = torch.cos(2 * math.pi * (x + int(r.integers(k))) / k) + torch.cos(2 * math.pi * (y + int(r.integers(k))) / k)
        z = blur(torch.randn(1, H, W, device=L.device), 12.0)
        out = out + float(r.uniform(0.001, 0.008)) * f * (1 + z / z.std())
    return out * on


def bands(e: torch.Tensor, mm: float) -> list[torch.Tensor]:
    q = [blur(e, a / 5.3 / mm) for a in (0.3, 0.6, 1.2, 2.5, 5)]
    return [q[i] - q[i + 1] for i in range(4)]


@torch.no_grad()
def judge(net: Net, views: list[dict]) -> str:
    """On the half it has never seen, for relief of .3-.6, .6-1.2, 1.2-2.5 and 2.5-5 mm: how alike, and how strong."""
    A = np.zeros((4, 3))
    for d in views:
        if d["test"].sum() < 4000:
            continue
        p, m = net(inputs(d["L"], d["coarse"], d["on"], d["mm"])[None])[0].float(), d["test"][0] > 0.5
        for i, (a, b) in enumerate(zip(bands(p, d["mm"]), bands(d["T"].float(), d["mm"]))):
            a, b = a[:, m], b[:, m]
            A[i] += [(a * b).sum().item(), (a * a).sum().item(), (b * b).sum().item()]
    return " ".join(f"{x / np.sqrt(y * z):4.2f}/{x / z:4.2f}" for x, y, z in A)


def train(folder: Path, out: Path, steps: int = 7000, start: Path | None = None, rate: float = 2e-3) -> None:
    D, C = device(), 256
    views = [d for d in map(load, sorted(glob.glob(f"{folder}/*.npz"))) if d["train"].sum() > 8000]
    held, views = views[::9], [d for i, d in enumerate(views) if i % 9]
    torch.manual_seed(0)
    r, net = np.random.default_rng(0), Net().to(D)
    if start:
        net.load_state_dict(torch.load(start, map_location=D, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps, pct_start=0.05)
    t0, run = time.time(), 0.0
    turn = lambda *v: torch.tensor(v, device=D)[:, None, None]
    for it in range(steps):
        X, Y, M = [], [], []
        while len(X) < 20:
            d = views[r.integers(len(views))]
            H, W = d["on"].shape[1:]
            y, x = r.integers(0, H - C + 1), r.integers(0, W - C + 1)
            q = np.s_[:, y : y + C, x : x + C]
            m = d["train"][q].float()
            if m.mean() < 0.15:
                continue
            L, co, on, t, mm = d["L"][q], d["coarse"][q], d["on"][q], d["T"][q].float(), d["mm"]
            if r.random() < 0.6:  # a drawn picture is softer than a rendered one
                L = blur(L, float(r.uniform(0, 1.1)))
            if r.random() < 0.85:
                L = mottled(L, on, mm, r)
            L = L * float(r.uniform(0.85, 1.15)) + torch.randn_like(L) * float(r.uniform(0, 0.03))
            co = co + blur(torch.randn(3, C // 8, C // 8, device=D), 2.0).repeat_interleave(8, 1).repeat_interleave(8, 2) * float(r.uniform(0, 0.5))
            i = inputs(L, co, on, mm)
            if r.random() < 0.5:
                i, t, m = i.flip(2), t.flip(2) * turn(-1.0, 1.0), m.flip(2)
                i[6] = -i[6]
            if r.random() < 0.5:
                i, t, m = i.flip(1), t.flip(1) * turn(1.0, -1.0), m.flip(1)
                i[7] = -i[7]
            if r.random() < 0.5:  # a quarter turn: x takes the place of y
                i, t, m = i.transpose(1, 2).clone(), -t.transpose(1, 2)[[1, 0]], m.transpose(1, 2)
                a = -i[7].clone()
                i[7] = -i[6]
                i[6] = a
            X.append(i)
            Y.append(t)
            M.append(m)
        X, Y, M = torch.stack(X), torch.stack(Y), torch.stack(M)
        with torch.autocast(D, torch.bfloat16, enabled=D == "cuda"):
            P = net(X)
        e, want, m, loss = P.float() - Y, Y, M, 0
        for weight in (1.0, 1.0, 1.0, 0.7):  # fine and less fine relief count alike
            e2, w2, m2 = F.avg_pool2d(e, 2), F.avg_pool2d(want, 2), F.avg_pool2d(m, 2)
            up = lambda a: F.interpolate(a, scale_factor=2, mode="bilinear", align_corners=False)
            loss = loss + weight * ((e - up(e2)).pow(2) * m).sum() / (((want - up(w2)).pow(2) * m).sum() + 1e-6)
            e, want, m = e2, w2, m2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        run = 0.99 * run + 0.01 * loss.item() if it else loss.item()
        if it % 1000 == 999 or it == 199 or it == steps - 1:
            print(f"[pores] {it + 1} steps, {run:.3f}, {time.time() - t0:.0f}s, unseen half: {judge(net.eval(), held)}", flush=True)
            net.train()
            torch.save(net.state_dict(), out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["train"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--start", type=Path)
    ap.add_argument("--rate", type=float, default=2e-3)
    a = ap.parse_args()
    train(a.folder, a.weights, a.steps, a.start, a.rate)


if __name__ == "__main__":
    main()
