"""One body, one still camera, all pictures of a film at once.

Unknown are the angles of every joint in every picture, where the hips are, and a few things that do not change through the film: the camera, how the
filmed person's limbs differ from the sculpt's, how thick the clothes are and where exactly a detector sets its marks. Every picture gives rows of a
least-squares problem; neighbours in time are tied together by smoothness and by feet that stay where they stand. Gauss-Newton solves all pictures
in one step, so nothing is filtered afterwards.

World: y up, floor at 0, the camera above the origin looking along -z, metres. Someone who faces the camera looks along +z, as a character does at rest.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from .bounds import system

from .rig import FINGERS, FREE, LIMBS, SIDES, Body, turn

D = torch.float64
ROOT_SIZE = 6
GROW = ("upper arm", "forearm", "thigh", "shin", "foot", "trunk", "neck", "shoulders", "hips", "hand")


def swing_axes(v: torch.Tensor) -> torch.Tensor:
    """Left Jacobian of a rotation vector: which way each of its three numbers turns the bone, seen from the parent."""
    s = (v * v).sum(-1) + 1e-12
    t = torch.sqrt(s)
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*v.shape[:-1], 3, 3)
    a = torch.where(t < 1e-3, 0.5 - s / 24, (1 - torch.cos(t)) / s)
    b = torch.where(t < 1e-3, 1 / 6 - s / 120, (t - torch.sin(t)) / (s * t))
    return torch.eye(3, dtype=v.dtype) + a[..., None, None] * K + b[..., None, None] * (K @ K)


class Moves:
    """The skeleton in double precision, with what every unknown does to every bone."""

    def __init__(self, body: Body) -> None:
        self.body = body
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=D)
        self.pivot, self.v, self.n, self.w, self.j = T(body.pivot), T(body.v), T(body.n), T(body.w), torch.as_tensor(body.j)
        J = len(body.names)
        self.size = ROOT_SIZE + body.size
        self.parent = np.asarray(body.parent)
        below = np.eye(J)  # below[a, i] = 1 where bone i hangs on bone a
        for i in body.order:
            if self.parent[i] >= 0:
                below[:, i] = np.maximum(below[:, i], below[:, self.parent[i]])
        hub = np.zeros(self.size, int)
        reach = np.zeros((self.size, J))
        reach[:ROOT_SIZE] = 1
        hub[:ROOT_SIZE] = body.at["Hips"]
        k = ROOT_SIZE
        self.names = ["x", "y", "z", "yaw", "pitch", "roll"]
        for b in FREE + LIMBS:
            i = body.at[b]
            hub[k : k + 3] = i
            reach[k : k + 3] = below[i]
            self.names += [f"{b} {c}" for c in ("bend side turn" if b in LIMBS else "x y z").split()]
            k += 3
        for s in SIDES:
            i = body.at[s + "ToeBase"]
            hub[k], reach[k] = i, below[i]
            self.names.append(s + "ToeBase")
            k += 1
        for s in SIDES:
            for f in FINGERS:
                for q, c in ((1, "bend 1"), (2, "bend 2"), (3, "bend 3"), (1, "spread")):
                    i = body.at[f"{s}Hand{f}{q}"]
                    hub[k], reach[k] = i, below[i]
                    self.names.append(f"{s}{f} {c}")
                    k += 1
        for i, (_, add) in body.twist.items():  # a helper bone takes only its share of the limb's turn
            reach[ROOT_SIZE + body.slots[body.names[self.parent[i]]].start + 2, i] = 1 + add
        self.hub, self.reach = torch.as_tensor(hub), T(reach.T)  # bones by unknowns
        self.slot = {n: i for i, n in enumerate(self.names)}
        self.offset = T(np.array([body.pivot[i] - (body.pivot[p] if p >= 0 else 0) for i, p in enumerate(self.parent)]))
        # Which part of the body each bone's length belongs to, and along which way its flesh stretches with it.
        group, along, own = np.full(J, -1), np.zeros((J, 3)), np.full(J, -1)
        starts = (("ForeArmTwist", 1), ("ArmTwist", 0), ("UpLegTwist", 2), ("LegTwist", 3), ("ForeArm", 0), ("Hand", 9), ("UpLeg", 8), ("Leg", 2), ("Foot", 3), ("ToeBase", 4), ("Spine", 5), ("Neck", 5), ("Head", 6), ("Shoulder", 7), ("Arm", 7))
        for i, n in enumerate(body.names):
            m = n.replace("Left", "").replace("Right", "")
            group[i] = 1 if m == "Hand" else next((g for s, g in starts if m.startswith(s)), -1)
            for b, g in (("ForeArm", 1), ("Arm", 0), ("UpLeg", 2), ("Leg", 3)):
                if m == b or m.startswith(b + "Twist"):
                    own[i], along[i] = g, body.axes[n[: len(n) - len(m)] + b][2]
            if m.startswith("Spine"):
                own[i], along[i] = 5, (0, 1, 0)
        self.group, self.own, self.along = group, torch.as_tensor(own), T(along)
        self.edge = torch.as_tensor(np.unique(np.sort(np.concatenate([body.f[:, [0, 1]], body.f[:, [1, 2]], body.f[:, [2, 0]]]), 1), axis=0))

    def pose(self, th: torch.Tensor, grow: torch.Tensor) -> dict[str, torch.Tensor]:
        """Bones in the world, and for each unknown the axis it turns about there."""
        b, F = self.body, len(th)
        a = th[:, ROOT_SIZE:]
        I = torch.eye(3, dtype=D)
        Ry, Rx, Rz = (turn(th[:, 3 + k, None] * I[q]) for k, q in enumerate((1, 0, 2)))
        root = Ry @ Rx @ Rz
        L = b.turns(a)
        loc = torch.zeros(F, self.size, 3, dtype=D)
        loc[:, 3], loc[:, 4], loc[:, 5] = I[1], Ry[:, :, 0], (Ry @ Rx)[:, :, 2]
        for n in FREE:
            s = b.slots[n]
            loc[:, ROOT_SIZE + s.start : ROOT_SIZE + s.stop] = swing_axes(a[:, s]).transpose(1, 2)
        for n in LIMBS:
            k, ax = b.slots[n].start, torch.as_tensor(b.axes[n], dtype=D)
            v = a[:, k, None] * ax[0] + a[:, k + 1, None] * ax[1]
            W, k = swing_axes(v), ROOT_SIZE + k
            loc[:, k], loc[:, k + 1], loc[:, k + 2] = W @ ax[0], W @ ax[1], turn(v) @ ax[2]
        for s in SIDES:
            loc[:, ROOT_SIZE + b.slots[s + "ToeBase"].start] = I[0]
            for f in FINGERS:
                n = f"{s}Hand{f}"
                ax, k, x = torch.as_tensor(b.axes[n], dtype=D), ROOT_SIZE + b.slots[n].start, a[:, b.slots[n]]
                W = swing_axes(x[:, :1] * ax[0] + x[:, 3:] * ax[1])
                loc[:, k], loc[:, k + 3], loc[:, k + 1], loc[:, k + 2] = W @ ax[0], W @ ax[1], ax[0], ax[0]
        G, P = [None] * len(b.names), [None] * len(b.names)
        for i in b.order:
            p, g = int(self.parent[i]), self.group[i]
            if p < 0:
                G[i], P[i] = root, th[:, :3]
            else:
                G[i], P[i] = G[p] @ L[:, i], P[p] + G[p] @ (self.offset[i] * (1 + grow[g] if g >= 0 else 1))
        G, P = torch.stack(G, 1), torch.stack(P, 1)
        up = torch.as_tensor(np.maximum(self.parent[self.hub.numpy()], 0))
        om = (G[:, up] @ loc[..., None])[..., 0]
        om[:, 3:6] = loc[:, 3:6]
        # What longer bones do: every bone further out moves along the bone that grew.
        dP = torch.zeros(F, len(b.names), len(GROW), 3, dtype=D)
        for i in b.order:
            p, g = int(self.parent[i]), self.group[i]
            if p >= 0:
                dP[:, i] = dP[:, p]
                if g >= 0:
                    dP[:, i, g] = dP[:, i, g] + G[:, p] @ self.offset[i]
        return {"G": G, "P": P, "om": om, "hub": P[:, self.hub], "L": L, "grow": grow, "dP": dP}

    def local(self, x: torch.Tensor, j: torch.Tensor, grow: torch.Tensor):
        """Skin points seen from their bones, stretched where the bone is longer."""
        r = x[..., None, :] - self.pivot[j]
        own, a = self.own[j], self.along[j]
        s = (r * a).sum(-1, keepdim=True) * a
        return r + torch.where(own >= 0, grow[own.clamp_min(0)], torch.zeros((), dtype=D))[..., None] * s, s, own

    def skin(self, m: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Every skin point and the way it faces, in every picture."""
        r, _, _ = self.local(self.v, self.j, m["grow"])
        x, n = 0, 0
        for k in range(4):
            g = m["G"][:, self.j[:, k]]
            x = x + self.w[None, :, k, None] * ((g @ r[None, :, k, :, None])[..., 0] + m["P"][:, self.j[:, k]])
            n = n + self.w[None, :, k, None] * (g @ self.n[None, ..., None])[..., 0]
        return x, n / n.norm(dim=-1, keepdim=True)

    def rows(self, m: dict, f: torch.Tensor, x: torch.Tensor, j: torch.Tensor, w: torch.Tensor):
        """Points (any shape …, on bones …×I): where they are, how they move with every unknown (…, size, 3) and with every length (…, GROW, 3).

        x may be one resting place for all bones (…, 3) or one for each (…, I, 3).
        """
        if x.dim() == j.dim():
            r, s, own = self.local(x, j, m["grow"])
        else:
            r, s, own = (a[..., 0, :] if a.dim() > j.dim() else a[..., 0] for a in self.local(x, j[..., None], m["grow"]))
        ff = f[..., None].expand(j.shape)
        g = m["G"][ff, j]
        y = (g @ r[..., None])[..., 0] + m["P"][ff, j]
        reach = self.reach[j] * w[..., None]  # … I K
        A, B = reach.sum(-2), torch.einsum("...ik,...ic->...kc", reach, y)
        J = torch.linalg.cross(m["om"][f], B - A[..., None] * m["hub"][f], dim=-1)
        J[..., :3, :] = torch.eye(3, dtype=D)
        hot = torch.nn.functional.one_hot(own.clamp_min(0), len(GROW)).to(D) * (own >= 0)[..., None]
        dg = (m["dP"][ff, j] * w[..., None, None]).sum(-3) + torch.einsum("...ig,...ic->...gc", hot, (g @ s[..., None])[..., 0] * w[..., None])
        return (y * w[..., None]).sum(-2), J, dg


class Camera:
    """Four numbers: log of the focal length in pixels, height, how far it looks down, roll."""

    def __init__(self, size, c) -> None:
        self.size, self.c = size, torch.as_tensor(c, dtype=D)
        t, q, o = self.c[2], self.c[3], torch.zeros((), dtype=D)
        r, u = torch.tensor([1.0, 0, 0], dtype=D), torch.stack([o, torch.cos(t), -torch.sin(t)])
        self.f = torch.stack([o, -torch.sin(t), -torch.cos(t)])
        self.r, self.u = torch.cos(q) * r + torch.sin(q) * u, torch.cos(q) * u - torch.sin(q) * r
        self.at, self.long = torch.stack([o, self.c[1], o]), torch.exp(self.c[0])
        self.mid = torch.tensor([size[0] / 2, size[1] / 2], dtype=D)

    def see(self, x: torch.Tensor, slopes: bool = False):
        d = x - self.at
        X, Y, Z = d @ self.r, d @ self.u, (d @ self.f).clamp_min(0.2)
        F = self.long
        p = torch.stack([F * X / Z, -F * Y / Z], -1)
        if not slopes:
            return p + self.mid
        k = (F / Z)[..., None]
        dx = torch.stack([k * (self.r - (X / Z)[..., None] * self.f), -k * (self.u - (Y / Z)[..., None] * self.f)], -2)  # … 2 3
        # The pitch turns about the camera's level axis, so its effect is written for a camera without roll; roll is a fraction of a degree.
        dc = torch.stack([p, -dx[..., :, 1], torch.stack([F * X * Y / Z**2, -F * (1 + Y * Y / Z**2)], -1), torch.stack([F * Y / Z, F * X / Z], -1)], -1)  # … 2 4
        return p + self.mid, dx, dc


class Rows:
    """Least-squares rows gathered into the few blocks that are not empty."""

    def __init__(self, F: int, K: int, S: int) -> None:
        self.H0, self.H1, self.H2 = (torch.zeros(F, K, K, dtype=D) for _ in range(3))
        self.g, self.Hs, self.HS, self.gS = torch.zeros(F, K, dtype=D), torch.zeros(F, K, S, dtype=D), torch.zeros(S, S, dtype=D), torch.zeros(S, dtype=D)
        self.odd = [torch.zeros(F, dtype=D), torch.zeros(F, dtype=D), torch.zeros(F, K, dtype=D), torch.zeros(F, S, dtype=D)]  # one more unknown a picture, see forget()
        self.cost: dict[str, float] = {}

    def _shared(self, r, w, Js) -> None:
        q = Js * w[..., None]
        self.HS += (q.transpose(1, 2) @ Js).sum(0)
        self.gS += (q * r[..., None]).sum((0, 1))

    def add(self, name: str, r: torch.Tensor, J: torch.Tensor, w: torch.Tensor, Js: torch.Tensor | None = None, at: slice = slice(None), odd: torch.Tensor | None = None) -> None:
        """r (F, R), J (F, R, K), w (F, R), Js (F, R, S), for the pictures `at`. `odd` (F, R) is what the picture's own unknown does to each row."""
        wJ = (J * w[..., None]).transpose(1, 2)
        self.H0[at] += wJ @ J
        self.g[at] += (wJ @ r[..., None])[..., 0]
        if Js is not None:
            self.Hs[at] += wJ @ Js
            self._shared(r, w, Js)
        if odd is not None:
            q = w * odd
            self.odd[0][at] += (q * odd).sum(1)
            self.odd[1][at] += (q * r).sum(1)
            self.odd[2][at] += (J * q[..., None]).sum(1)
            if Js is not None:
                self.odd[3][at] += (Js * q[..., None]).sum(1)
        self.cost[name] = self.cost.get(name, 0.0) + float((w * r * r).sum())

    def pair(self, name: str, r: torch.Tensor, Ja: torch.Tensor, Jb: torch.Tensor, w: torch.Tensor, Js: torch.Tensor | None = None) -> None:
        """Rows between a picture and the next: r (F-1, R) with slopes toward the first (Ja) and the second (Jb)."""
        a, b = (Ja * w[..., None]).transpose(1, 2), (Jb * w[..., None]).transpose(1, 2)
        self.H0[:-1] += a @ Ja
        self.H0[1:] += b @ Jb
        self.H1[:-1] += a @ Jb
        self.g[:-1] += (a @ r[..., None])[..., 0]
        self.g[1:] += (b @ r[..., None])[..., 0]
        if Js is not None:
            self.Hs[:-1] += a @ Js
            self.Hs[1:] += b @ Js
            self._shared(r, w, Js)
        self.cost[name] = self.cost.get(name, 0.0) + float((w * r * r).sum())

    def triple(self, name: str, r: torch.Tensor, Ja: torch.Tensor, Jb: torch.Tensor, Jc: torch.Tensor, w: torch.Tensor) -> None:
        """Rows over three pictures in a row, such as an acceleration: r (F-2, R)."""
        a, b, c = ((J * w[..., None]).transpose(1, 2) for J in (Ja, Jb, Jc))
        for o, (q, J) in enumerate(((a, Ja), (b, Jb), (c, Jc))):
            at = slice(o, len(self.g) - 2 + o)
            self.H0[at] += q @ J
            self.g[at] += (q @ r[..., None])[..., 0]
        self.H1[:-2] += a @ Jb
        self.H1[1:-1] += b @ Jc
        self.H2[:-2] += a @ Jc
        self.cost[name] = self.cost.get(name, 0.0) + float((w * r * r).sum())

    def plain(self, name: str, r: torch.Tensor, w: torch.Tensor) -> None:
        """Rows that say what an unknown itself should be: both (F, K)."""
        d = torch.arange(r.shape[1])
        self.H0[:, d, d] += w
        self.g += w * r
        self.cost[name] = self.cost.get(name, 0.0) + float((w * r * r).sum())

    def smooth(self, name: str, th: torch.Tensor, stiff: torch.Tensor, loose: torch.Tensor | None = None) -> None:
        """Second differences in time. `loose` (F-2) lets go of single moments, such as a heel striking."""
        F = len(th)
        if F < 3:
            return
        s = stiff[None] * (torch.ones(F - 2, 1, dtype=D) if loose is None else loose[:, None])
        r = th[:-2] - 2 * th[1:-1] + th[2:]
        d = torch.arange(th.shape[1])
        for o, c in ((0, 1.0), (1, -2.0), (2, 1.0)):
            self.H0[o : F - 2 + o, d, d] += c * c * s
            self.g[o : F - 2 + o] += c * s * r
        self.H1[0 : F - 2, d, d] += -2 * s
        self.H1[1 : F - 1, d, d] += -2 * s
        self.H2[0 : F - 2, d, d] += s
        self.cost[name] = self.cost.get(name, 0.0) + float((s * r * r).sum())

    def forget(self, value: torch.Tensor, spread: float) -> None:
        """Every picture may have one number of its own (`value` so far), about 0 and within `spread`. It is solved for here, and what only it explains goes with it."""
        d, g, h, s = self.odd
        d, g = d + spread**-2, g + value * spread**-2
        self.kept = d, g, h, s
        self.H0 -= h[:, :, None] * h[:, None, :] / d[:, None, None]
        self.g -= (g / d)[:, None] * h
        self.Hs -= h[:, :, None] * s[:, None, :] / d[:, None, None]
        self.HS -= (s / d[:, None]).T @ s
        self.gS -= (g / d) @ s

    def recall(self, dth: torch.Tensor, ds: torch.Tensor) -> torch.Tensor:
        """The step of that number, once the others are known."""
        d, g, h, s = self.kept
        return -(g + (h * dth).sum(1) + s @ ds) / d

    def across(self, name: str, residual: float, per_frame: torch.Tensor, shared: torch.Tensor, sigma: float) -> None:
        """One measurement that couples a sequence, such as its average heading.

        A normal equation for the sum directly would fill every off-diagonal
        block. Eliminate a scalar multiplier with the shared camera unknowns
        instead, preserving the banded solve for all the poses.
        """
        if per_frame.shape != self.g.shape or shared.shape != self.gS.shape or not sigma > 0:
            raise ValueError("Invalid sequence observation")
        if not hasattr(self, "_across"):
            self._across = []
        self._across.append((residual, per_frame, shared, sigma))
        self.cost[name] = self.cost.get(name, 0.) + (residual / sigma)**2

    def solve(self, hold: torch.Tensor, holdS: torch.Tensor, *, lower=None, minimum=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The step that all rows together ask for. `hold` keeps single unknowns from running."""
        F, K = self.g.shape
        n, S = F * K, self.Hs.shape[2]
        ab = np.zeros((3 * K, n))  # lower banded storage: ab[r - c, c]
        i, j = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")  # i in the earlier picture, j in the later one
        for o, H in enumerate((self.H0, self.H1, self.H2)):
            ok = (o * K + j - i) >= 0
            low, col = (o * K + j - i)[ok], i[ok]
            if F > o:
                ab[low[None], np.arange(F - o)[:, None] * K + col[None]] += H.numpy()[: F - o][:, i[ok], j[ok]]
        ab[0] += np.tile(hold.numpy(), F)
        B = self.Hs.numpy().reshape(n, S)
        A = self.HS.numpy() + np.diag(holdS.numpy())
        rhs = -self.gS.numpy()
        if rows := getattr(self, "_across", ()):
            r, local, shared, sigma = zip(*rows)
            J = torch.stack(shared).numpy()
            A = np.block([[A, J.T], [J, -np.diag(np.square(sigma))]])
            B = np.column_stack([B, torch.stack(local).numpy().reshape(len(rows), n).T])
            rhs = np.r_[rhs, -np.asarray(r)]
        args = (ab, B, A, -self.g.numpy().reshape(-1), rhs)
        x, s = system(*args) if lower is None else lower.solve(*args, (F, K), minimum)
        return torch.as_tensor(x.reshape(F, K)), torch.as_tensor(s[:S])
