"""Where a close-up of the head with a camera of its own was taken from.

    python -m thrum_pipeline.sculpt.joint.stand workspace/joint/ciara3 --tag t1

A close-up that was cut out of a whole photograph shares its camera. The heads of a character sheet do not: each is a picture of its own, and the head may be held a little
differently in it. For each of them this step finds the camera (its turn, place and size) and how neck and head are bent, so that the skin as it is lands on the picture: its
outline, its slopes and the points of the face. The skin itself is left as it is. The result is kept in `<tag>/stands.npz`, and `ears.Cameras(..., own=True)` reads it.

Nothing is known here of who is in the picture. Only the maps of the pictures are read, and the pictures themselves by the finder of face points.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .fit import State, view_rotvec
from .model import Skin, camera_basis, views_in

MM = 1000.0
Z_UP = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # as `model.to_world`
AZIMUTH = {"front": 0.0, "front_west": 45.0, "front_east": -45.0, "west": 90.0, "east": -90.0, "back_west": 135.0, "back_east": -135.0, "back": 180.0, "above": 0.0, "below": 0.0}
# One pass each: fineness of the drawing and blur (mm), steps.
PLAN = ((3.0, 4.0, 90), (1.5, 1.5, 90))
RATE = {"turn": 0.004, "shift": 0.35, "size": 0.002, "neck": 0.003, "head": 0.003, "lean": 0.003}
SURE = {"turn": 0.12, "size": 0.03, "neck": 0.10, "head": 0.10, "lean": 0.07}  # how far each is expected to be from what the sheet was laid out with
LIMITS = {"overlap": 0.94, "normal_deg": 9.0, "points_mm": 4.0}


def listed_heads(ws: Path) -> dict[str, dict]:
    where = ws / "maps/sharp.json"
    return {k: e for k, e in (json.loads(where.read_text()) if where.is_file() else {}).items() if e["part"] == "head" and "camera" in e}


def spin(v: torch.Tensor) -> torch.Tensor:
    """The turn by a rotation vector."""
    a = v.norm().clamp_min(1e-9)
    x, y, z = v / a
    K = torch.stack([torch.stack([0 * x, -z, y]), torch.stack([z, 0 * x, -x]), torch.stack([-y, x, 0 * x])])
    return torch.eye(3) + torch.sin(a) * K + (1 - torch.cos(a)) * K @ K


class Head:
    """The skin of the body model in the pose of one whole photograph, and how neck and head may be bent further."""

    def __init__(self, skin: Skin, st: State, k: int) -> None:
        joints = skin.rest(st.beta)[1]
        pose = view_rotvec(skin, st, k)
        self.M, self.t = (a.numpy().astype(float) for a in skin.blend(joints, pose))
        self.t = self.t - np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], float)
        R, s = skin.transforms(joints, pose)
        at = lambda n: Z_UP @ ((R[skin.joint[n]] @ joints[skin.joint[n]] + s[skin.joint[n]]).numpy().astype(float) - np.array([joints[0, 0], joints[0, 1] - 0.12, joints[0, 2]], float))
        self.pivots = at("neck"), at("head")
        share = lambda *names: (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[n] for n in names])).sum(1).astype(float)
        self.shares = share("neck", "head", "left_eye", "right_eye"), share("head", "left_eye", "right_eye")

    def posed(self, x: np.ndarray) -> np.ndarray:
        return (np.einsum("nij,nj->ni", self.M, x) + self.t) @ Z_UP.T

    def bent(self, neck: np.ndarray, head: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`M` and `t` of every point with neck and head bent by these rotation vectors."""
        turn = lambda v: spin(torch.as_tensor(v, dtype=torch.float64)).numpy()
        A, b = np.einsum("ij,njk->nik", Z_UP, self.M), self.t @ Z_UP.T
        (cn, ch), Rn, Rh = self.pivots, turn(neck), turn(head)
        for w, c, R in ((self.shares[0], cn, Rn), (self.shares[1], cn + Rn @ (ch - cn), Rh)):
            C, d = np.eye(3) + w[:, None, None] * (R - np.eye(3)), w[:, None] * (c - R @ c)
            A, b = np.einsum("nij,njk->nik", C, A), np.einsum("nij,nj->ni", C, b) + d
        return np.einsum("ji,njk->nik", Z_UP, A), b @ Z_UP


def _bend(p: torch.Tensor, shares, pivots, neck: torch.Tensor, head: torch.Tensor) -> torch.Tensor:
    Rn, Rh = spin(neck), spin(head)
    p = p + shares[0] * (p @ (Rn - torch.eye(3)).T + pivots[0] - Rn @ pivots[0])
    c = pivots[0] + Rn @ (pivots[1] - pivots[0])
    return p + shares[1] * (p @ (Rh - torch.eye(3)).T + c - Rh @ c)


def fit(want: np.ndarray, entry: dict, p: np.ndarray, tris: np.ndarray, head: Head, dull: np.ndarray, marks=None) -> tuple[dict, dict]:
    """`want`: normals and coverage of the picture. `p`: posed points, metres. `marks`: points of the skin, places (0 to 1) and spreads found in the picture."""
    from .refine import blur, draw, edges, normals, raster

    cam, size = entry["camera"], want.shape[0]
    mm = cam["mm_per_px"] * (entry["box"][2] / size)
    half = mm * size / 2
    f = lambda a: torch.as_tensor(np.asarray(a, np.float32))
    r, u, t = (v.numpy().astype(float) for v in camera_basis(torch.tensor(np.deg2rad(AZIMUTH[entry["view"]])), torch.tensor(np.deg2rad(float(cam["pitch"]))), torch.zeros(())))
    B, P = f(np.stack([r, u, t])), f(p)
    shares, pivots, T = tuple(f(s)[:, None] for s in head.shares), tuple(f(c) for c in head.pivots), torch.as_tensor(tris.astype(np.int64))
    mine, dull_t = f(head.shares[0][tris].mean(1)), f(dull[tris].max(1))
    W = f(want).permute(2, 0, 1)[None]
    x0, y0, x1, y1 = entry.get("inside", [0, 0, 1, 1])
    g = (torch.arange(size) + 0.5) / size
    inside = ((g[None] > x0 + 0.01) & (g[None] < x1 - 0.01) & (g[:, None] > y0 + 0.01) & (g[:, None] < y1 - 0.01)).float()

    def place(v: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y = _bend(P, shares, pivots, v["neck"], v["head"])
        Q = y @ (spin(v["turn"]) @ B).T * MM
        return torch.stack([Q[:, 0], -Q[:, 1]], 1) * torch.exp(v["size"]) + v["shift"], Q[:, 2], y

    v = {k: torch.zeros(n, requires_grad=True) for k, n in (("turn", 3), ("shift", 2), ("size", 1), ("neck", 3), ("head", 3), ("lean", 2))}
    with torch.no_grad():  # where the head stands in the picture, found by laying one filled outline on the other
        rho = 4.0
        px = int(round(2 * half / rho))
        q, z, _ = place(v)
        q = q - (q.amin(0) + q.amax(0)) / 2 * torch.tensor([1.0, 0]) - torch.tensor([0.0, float(q[:, 1].min()) + half * 0.8])  # roughly in the window
        first = q[0] - place(v)[0][0]
        tid = raster(q, z, T, 2 * half / px, px, half)[0].view(px, px)
        a = ((tid >= 0) & (mine[tid.clamp_min(0)] > 0.5)).float().numpy()
        b = cv2.resize(want[..., 3], (px, px), interpolation=cv2.INTER_AREA)
        grown = np.zeros((2 * px, 2 * px), np.float32)
        grown[:px, :px] = 2 * b - 1  # what is outside her counts against
        there = np.fft.irfft2(np.fft.rfft2(grown) * np.conj(np.fft.rfft2(a, grown.shape)), grown.shape)
        dy, dx = np.unravel_index(int(there.argmax()), there.shape)
        dy, dx = (d - 2 * px if d > px else d for d in (dy, dx))
        v["shift"].copy_(first + torch.tensor([dx, dy], dtype=torch.float32) * (2 * half / px))
    opt, told = torch.optim.Adam([{"params": [v[k]], "lr": RATE[k]} for k in v]), {}
    for stage, (rho, sigma, steps) in enumerate(PLAN):
        px = int(round(2 * half / rho))
        step = 2 * half / px
        sm = blur(W[0].permute(1, 2, 0), sigma / mm).permute(2, 0, 1)[None]
        N0 = torch.nn.functional.interpolate(sm, (px, px), mode="area")[0].permute(1, 2, 0)
        room = torch.nn.functional.interpolate(inside[None, None], (px, px), mode="area")[0, 0] > 0.99
        for it in range(steps + 1):
            for gr in opt.param_groups:
                gr["lr"] = gr.get("base", gr.setdefault("base", gr["lr"])) * (1.0 if it < steps // 2 else 0.35) * (1.0 if stage == 0 else 0.5)
            q, z, y = place(v)
            n = normals(y, T) @ (spin(v["turn"]) @ B).T
            with torch.no_grad():
                if it % 3 == 0:
                    tid, front = raster(q, z, T, step, px, half)
                    pairs = edges(tid, front, step, px)
                    hit = tid >= 0
                    neck = torch.where(hit, mine[tid.clamp_min(0)], torch.zeros(())).view(px, px)
                    on = (neck > 0.35).float()[None, None]
                    k = 2 * int(round(14 / step)) + 1
                    near = torch.nn.functional.max_pool2d(on, k, 1, k // 2)[0, 0] > 0
                    region = (near & ~(hit.view(px, px) & (neck <= 0.35)) & ~(hit.view(px, px) & (dull_t[tid.clamp_min(0)].view(px, px) > 0.25)) & room).float()
            I = blur(draw(q, n, T, tid, pairs, step, px, half, q, 0.5), sigma / step)
            lean = v["lean"]
            a, b, c = N0[..., 0], N0[..., 1], N0[..., 2]
            N = torch.stack([a + lean[1] * c, b - lean[0] * c, c - lean[1] * a + lean[0] * b], -1)
            e = ((I[..., :3] - N) ** 2).sum(2) + 0.7 * (I[..., 3] - N0[..., 3]) ** 2
            loss = (e / (1 + e / 0.7) * region).sum() / region.sum().clamp_min(1)
            for name, w in SURE.items():
                loss = loss + 0.004 * ((v[name] / w) ** 2).sum()
            if marks is not None:
                idx, at, spread = marks
                d = (q[idx] - (at * 2 * half - half)) / torch.sqrt(spread**2 + 1.0)[:, None]
                d = (d**2).sum(1)
                loss = loss + 0.05 * (d / (1 + d / 12)).mean()
            if it == steps:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        have, there = I[..., 3] > 0.5, N0[..., 3] > 0.5
        r_ = region > 0
        both = have & there & r_
        unit = lambda a: a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        ang = torch.rad2deg(torch.arccos((unit(I[..., :3]) * unit(N)).sum(-1).clamp(-1, 1)))[both].numpy()
        told = {"overlap": round(float((have & there & r_).sum() / ((have | there) & r_).sum()), 4), "normal_deg": round(float(np.median(ang)), 2), "normal_deg_p90": round(float(np.percentile(ang, 90)), 2),
                "size": round(float(torch.exp(v["size"])), 4), **{f"{k}_deg": [round(float(np.degrees(a)), 1) for a in v[k].numpy()] for k in ("turn", "neck", "head", "lean")}}
        if marks is not None:
            d = (q[idx] - (at * 2 * half - half)).norm(dim=1).numpy()
            told["points_mm"], told["points"] = round(float(np.median(d)), 2), len(d)
    a = {k: x.detach().numpy().astype(float) for k, x in v.items()}
    M, s = head.bent(a["neck"], a["head"])
    R = (spin(v["turn"].detach().double()) @ B.double()).numpy()
    side, scale = entry["box"][2], float(np.exp(a["size"][0]))
    ppm = scale * MM / cam["mm_per_px"]
    told["ok"] = told["overlap"] >= LIMITS["overlap"] and told["normal_deg"] <= LIMITS["normal_deg"] and told.get("points_mm", 0) <= LIMITS["points_mm"]
    return {"M": M.astype(np.float32), "t": s, "R": R, "ppm": ppm, "c": a["shift"] / cam["mm_per_px"] + side / 2 - 0.5, "side": side}, told


def stand(ws: Path, tag: str, skin: Skin, x: np.ndarray, log=print) -> dict:
    """Finds every head's camera and keeps it. `x`: the resting skin, fine or coarse (its first points are the coarse ones)."""
    from .refine import find_points

    t0, st, names = time.monotonic(), State.load(ws / tag / "surface.npz"), views_in(ws)
    points = ws / "maps/closeup_points.npz"
    if not points.is_file():
        find_points(ws, skin, log)
    found, out, facts = dict(np.load(points)), {}, {}
    coarse = np.asarray(x[: len(skin.index)], float)
    dull = np.maximum(skin.cavity.astype(float), (skin.groups["eyes"] > 0.5).astype(float))
    for key, e in listed_heads(ws).items():
        k = names.index(e["view"]) if e["view"] in names else names.index("front")
        head = Head(skin, st, k)
        want = np.load(ws / "maps/plain" / f"{key}.npz")["map"].astype(np.float32)
        marks = None
        if f"{key}_idx" in found:
            idx, at, spread = (found[f"{key}_{a}"] for a in ("idx", "at", "sigma"))
            ok = idx < len(coarse)
            wide = e["camera"]["mm_per_px"] * e["box"][2]
            marks = torch.as_tensor(idx[ok].astype(np.int64)), torch.as_tensor(at[ok].astype(np.float32)), torch.as_tensor((spread[ok] * wide).astype(np.float32))
        got, told = fit(want, e, head.posed(coarse), skin.tris, head, dull, marks)
        out |= {f"{key}:{a}": b for a, b in got.items()}
        facts[key] = told
        log(f"[stand] {key}: overlap {told['overlap']:.3f}, slopes {told['normal_deg']:.1f}/{told['normal_deg_p90']:.1f} degrees, face points {told.get('points_mm', '-')} mm, size {told['size']:.3f}, "
            f"turned {told['turn_deg']}, neck {told['neck_deg']}, head {told['head_deg']}, lean {told['lean_deg']}{'' if told['ok'] else '  NOT GOOD'} ({time.monotonic() - t0:.0f}s)")
    np.savez(ws / tag / "stands.npz", **out)
    (ws / tag / "stands.json").write_text(json.dumps(facts, indent=1))
    return facts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    torch.set_num_threads(5)
    skin, ws = Skin(), a.workspace.resolve()
    st = State.load(ws / a.tag / "surface.npz")
    kept = ws / a.tag / "toes_rest.npy"
    x = np.load(kept) if kept.is_file() else (skin.rest(st.beta)[0] + st.offset).numpy()
    facts = stand(ws, a.tag, skin, x)
    raise SystemExit(0 if all(f["ok"] for f in facts.values()) else 1)


if __name__ == "__main__":
    main()
