"""A published character as the flesh builder sees it, with its joints seated where its own skin says they are.

Everything is read from `character.glb` plus the shared topology, so a rebuilt or a new character needs nothing else.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from ...sparse_multires import catmull_clark_operator
from ..actor import NAMES, split_corners
from ..model import Skin
from ..motion_check import Glb, Mover
from ..texture import fine_uv

SIDES = ("Left", "Right")
LEG, ARM = ("UpLeg", "Leg", "Foot"), ("Arm", "ForeArm", "Hand")
JOINT_FIT = "gnm-surface-2"


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(1e-12, np.linalg.norm(a, axis=-1, keepdims=True))


class Topology:
    """What every character shares: connections, joint weights, the average body and how the drawn mesh hangs on the coarse one."""

    def __init__(self) -> None:
        skin = Skin()
        self.skin, self.quads, self.count = skin, skin.quads, len(skin.index)
        q = self.quads
        self.tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        self.names = tuple(NAMES.get(n, n) for n in skin.names) + ("Jaw",)
        self.at = {n: i for i, n in enumerate(self.names)}
        self.parent = np.r_[np.asarray(skin.parents), self.at["Head"]].astype(int)
        self.v = skin.v0.numpy().astype(np.float64)
        rig = skin.adapter.build_89_joint_rig(np.zeros(len(skin.adapter.identity_names)))
        w = np.zeros((skin.adapter.num_vertices, 65))
        ctrl = np.r_[np.arange(64), np.asarray(skin.adapter.deform_control_indices)[64:88]]
        for j in range(88):  # helper joints that only spread twist fold back onto the joint they follow
            w[:, ctrl[j]] += rig.weights[:, j]
        w[:, 64] = rig.weights[:, 88]
        self.w = w[skin.index]
        self.pivot = np.vstack([rig.joint_positions[:64], rig.joint_positions[88]]).astype(np.float64)
        op, q1 = catmull_clark_operator(self.count, q)
        self.fine_quads, self.fine = q1, op.shape[0]
        self.source = split_corners(q1, fine_uv(skin, None, 1))[0]
        # Each fine vertex is a corner, the middle of an edge or the middle of a quad.
        k = q1.reshape(-1, 4, 4)
        idx, wt = np.zeros((self.fine, 4), np.int64), np.zeros((self.fine, 4))
        for j in range(4):
            a, b = q[:, j], q[:, (j + 1) % 4]
            idx[k[:, j, 0], 0], wt[k[:, j, 0], 0] = a, 1.0
            idx[k[:, j, 1], :2], wt[k[:, j, 1], :2] = np.stack([a, b], 1), 0.5
        idx[k[:, 0, 2]], wt[k[:, 0, 2]] = q, 0.25
        self.hang = idx, wt
        e = np.unique(np.sort(np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
        self.edges = e
        self.cavity = skin.cavity

    @cached_property
    def neighbours(self):
        from scipy import sparse

        i, j = self.edges.T
        return sparse.csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), (self.count, self.count))

    def carried(self, *joints: str) -> np.ndarray:
        """Share of each skin point carried by these joints."""
        return self.w[:, [self.at[j] for j in joints]].sum(1)


@lru_cache(maxsize=1)
def topology() -> Topology:
    return Topology()


def normals(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = (x[tris[:, k]] for k in range(3))
    f = np.cross(b - a, c - a)
    return unit(np.stack([sum(np.bincount(tris[:, k], f[:, d], len(x)) for k in range(3)) for d in range(3)], 1))


def areas(x: np.ndarray, tris: np.ndarray) -> np.ndarray:
    f = np.linalg.norm(np.cross(x[tris[:, 1]] - x[tris[:, 0]], x[tris[:, 2]] - x[tris[:, 0]]), axis=1) / 6
    return sum(np.bincount(tris[:, k], f, len(x)) for k in range(3))


def cut(x: np.ndarray, tris: np.ndarray, o: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Line segments, (n, 2, 3), where the plane through `o` across `u` meets these triangles."""
    h = (x[tris] - o) @ u
    t, h = tris[(h.min(1) < 0) & (h.max(1) >= 0)], h[(h.min(1) < 0) & (h.max(1) >= 0)]
    p, ok = np.zeros((len(t), 3, 3)), np.zeros((len(t), 3), bool)
    for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
        ok[:, k] = (h[:, a] < 0) != (h[:, b] < 0)
        f = np.where(ok[:, k], h[:, a] / np.where(ok[:, k], h[:, a] - h[:, b], 1), 0)[:, None]
        p[:, k] = x[t[:, a]] + f * (x[t[:, b]] - x[t[:, a]])
    keep = ok.sum(1) == 2
    return p[keep][ok[keep]].reshape(-1, 2, 3)


def girth(seg: np.ndarray) -> float:
    return float(np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1).sum())


def around(top: Topology, x: np.ndarray, j: int):
    """The turn, scale and centre that carry the average body's skin round joint `j` onto this body's, or None."""
    w = 4 * top.w[:, top.parent[j]] * top.w[:, j]
    s = w > 0.3
    if s.sum() < 8:
        return None
    return _similarity(top.v[s], x[s], w[s])


def _similarity(a: np.ndarray, b: np.ndarray, weight: np.ndarray):
    """Weighted least-squares similarity with positive orientation."""
    w = weight / weight.sum()
    ca, cb = w @ a, w @ b
    a, b = a - ca, b - cb
    U, S, Vt = np.linalg.svd((a * w[:, None]).T @ b)
    d = np.array([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ np.diag(d) @ U.T
    return R, float((S * d).sum() / (a**2 * w[:, None]).sum()), cb, ca


def narrowest(top: Topology, x: np.ndarray, side: str, hip: np.ndarray, ankle: np.ndarray) -> float:
    """How far from hip to ankle the leg narrows between thigh and calf, as a fraction. Always just below the knee."""
    m = (top.w[:, [top.at[side + k] for k in LEG]] > (0.3, 0.3, 0.5)).any(1)
    t, u = top.tris[m[top.tris].all(1)], unit(ankle - hip)
    f = np.linspace(0.45, 0.72, 70)
    g = np.array([girth(cut(x, t, hip + k * (ankle - hip), u)) for k in f])
    low = [i for i in range(2, len(f) - 2) if g[i] <= g[i - 2 : i + 3].min()]
    i = min(low, key=lambda i: g[i]) if low else int(np.clip(np.argmin(g), 1, len(f) - 2))
    bend = (g[i - 1] - g[i + 1]) / (2 * (g[i - 1] - 2 * g[i] + g[i + 1]) + 1e-12)
    return float(f[i] + np.clip(bend, -1, 1) * (f[1] - f[0]))


def crotch(top: Topology, x: np.ndarray) -> float:
    # Select homologous vertices once in template coordinates. The reference
    # and sculpt may be any stature, including outside these template bounds.
    v = top.skin.v0.numpy()
    return float(x[(abs(v[:, 0]) < 0.004) & (v[:, 1] > 0.6) & (v[:, 1] < 1.0) & (abs(v[:, 2]) < 0.06), 1].min())


def fingertip(top: Topology, x: np.ndarray, j: int) -> np.ndarray:
    """Locate a terminal landmark on its own distal phalanx.

    The fourth joint has no influences. The end of the last bone sits
    just under the fingertip. Transfer its local coordinates through
    the nearest patch supported by that bone, excluding adjacent fingers.
    """
    parent = top.parent[j]
    k = np.flatnonzero(top.w[:, parent] > 0.5)
    tip = top.pivot[j]
    d = np.linalg.norm(top.v[k] - tip, axis=1)
    if len(k) < 8:
        raise ValueError(f"No fingertip patch for {top.names[j]}")
    # Restrict the fit to the distal cap even on small hands.
    radius = np.linalg.norm(tip - top.pivot[parent]) / 2
    w = np.exp(-0.5 * (d / max(radius, 1e-8)) ** 2)
    if w.sum() < 1e-8:
        raise ValueError(f"No nearby fingertip for {top.names[j]}")
    R, scale, cb, ca = _similarity(top.v[k], x[k], w)
    return cb + scale * R @ (tip - ca)


def seat(top: Topology, x: np.ndarray, pivot: np.ndarray, *, digits: bool = False) -> tuple[np.ndarray, dict]:
    """Joint centres measured from the skin.

    A sculpt can move away from the shape its joints were predicted for; the photographs show an outline, not a knee.
    Each joint goes where it sits inside the same ring of skin on the average body. The hip also uses the height of the
    crotch and the knee the narrowing below it. Checked on random bodies whose joints are known: tests/test_joint_softbody.py.
    """
    out, at = pivot.copy(), top.at
    frame = {}
    for j in range(len(top.names)):
        if top.parent[j] < 0 or top.names[j] in ("EyeLeft", "EyeRight", "Jaw"):
            continue
        r = around(top, x, j)
        if r is None:
            continue
        R, s, cb, ca = frame[j] = r
        out[j] = cb + s * R @ (top.pivot[j] - ca)
    tall = np.ptp(x[:, 1])
    base, now = crotch(top, top.v), crotch(top, x)
    scale = tall / np.ptp(top.v[:, 1])
    for side in SIDES:
        h, k, a = (at[side + n] for n in LEG)
        # Preserve the body's own left/right differences even on a level floor.
        level = now + (top.pivot[h, 1] - base) * scale
        out[h, 1] = (out[h, 1] + level) / 2
        ref = narrowest(top, top.v, side, top.pivot[h], top.pivot[a])
        line = top.pivot[a] - top.pivot[h]
        gap = ref - (top.pivot[k] - top.pivot[h]) @ line / (line @ line)
        line = out[a] - out[h]
        f = narrowest(top, x, side, out[h], out[a]) - gap
        ring = (out[k] - out[h]) @ line / (line @ line)
        f = 0.65 * f + 0.35 * ring  # the narrowing is the sharper cue; the ring steadies it on legs that hardly narrow
        out[k] = out[k] + (f - ring) * line
        # An elbow has no such cue. Its ring runs over the forearm's swell, so half the say goes to the average arm's proportion.
        h, k, a = (at[side + n] for n in ARM)
        share = lambda p: np.linalg.norm(p[k] - p[h]) / (np.linalg.norm(p[k] - p[h]) + np.linalg.norm(p[a] - p[k]))
        out[k] = out[k] + 0.5 * (share(top.pivot) - share(out)) * (out[a] - out[h])
    # Joints with no ring of their own keep their place relative to their parent's.
    order = sorted(range(len(top.names)), key=lambda j: depth(top.parent, j))
    for j in order:
        p = top.parent[j]
        if p >= 0 and j not in frame:
            out[j] = pivot[j] + (out[p] - pivot[p] if top.names[p] != "Head" else 0)
    out[at["Head"]] = pivot[at["Head"]]  # the face, eyes and teeth were fitted round this one
    for e in ("EyeLeft", "EyeRight", "Jaw"):
        out[at[e]] = pivot[at[e]]
    hips = at["Hips"]
    out[hips] = pivot[hips] + [0, (out[at["LeftUpLeg"], 1] + out[at["RightUpLeg"], 1] - pivot[at["LeftUpLeg"], 1] - pivot[at["RightUpLeg"], 1]) / 2, 0]
    # Old exports have fixed nails. New exports bind them after calibration.
    for j, n in enumerate(top.names):
        if n.endswith("ToeBase") or "Hand" in n and not n.endswith("Hand"):
            if not digits:
                out[j] = pivot[j]
            elif n.endswith("4"):
                out[j] = fingertip(top, x, j)
    moved = np.linalg.norm(out - pivot, axis=1) * 1000
    return out, {n: round(float(moved[at[n]]), 1) for n in ("Hips", "Spine2", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandIndex1", "LeftUpLeg", "RightUpLeg", "LeftLeg", "RightLeg", "LeftFoot")}


def fit_joints(top: Topology, reference: np.ndarray, surface: np.ndarray, pivot: np.ndarray) -> tuple[np.ndarray, dict]:
    """Carry the predicted joint centres through just the sculpt's residual deformation.

    The body model already located joints for this identity. Using a population
    average here moves even those on a surface that has not been sculpted at all.
    Use the same rings of vertices on the identity and the final surface instead.
    The shared topology must stay unchanged as other actors use it.
    """
    if surface.shape != top.v.shape or reference.shape != top.v.shape or pivot.shape != top.pivot.shape:
        raise ValueError("Surface and joints must follow the body model topology")
    if any(not np.isfinite(a).all() for a in (surface, reference, pivot)):
        raise ValueError("Non-finite reference geometry")
    local = copy(top)
    local.v = np.asarray(reference, dtype=np.float64)
    local.pivot = np.asarray(pivot, dtype=np.float64)
    return seat(local, surface, local.pivot, digits=True)


def depth(parent: np.ndarray, j: int) -> int:
    return 0 if parent[j] < 0 else 1 + depth(parent, parent[j])


@dataclass
class Subject:
    name: str
    x: np.ndarray  # rest skin, one row per shared point
    pivot: np.ndarray  # joint centres in use
    given: np.ndarray  # joint centres as published
    w: np.ndarray  # joint weights
    sha256: str = ""
    seated: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Subject":
        import hashlib

        top, g = topology(), Glb(path)
        m = Mover(g)
        k = len(top.names)  # helper bones that only share out a limb's turn may follow; the flesh does that itself
        if tuple(m.names[:k]) != top.names or not all("Twist" in n for n in m.names[k:]):
            raise ValueError(f"{path} does not use the shared skeleton")
        p = g.read(g.mesh("Body")["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
        if len(p) != len(top.source):
            raise ValueError(f"{path} does not use the shared topology")
        x = np.zeros((top.fine, 3))
        x[top.source] = p
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        # The rig, solver and wardrobe must rotate about the same joint centres.
        # Older uncalibrated files still need their own estimate.
        fit = g.doc["skins"][0].get("extras", {}).get("thrumJointFit")
        if fit in ("gnm-surface-1", JOINT_FIT):
            rest, joints = x[: top.count], m.pivot[:k]
            return cls(path.parent.name, rest, joints.copy(), joints, reweigh(top, rest, joints), sha)
        return cls.of(path.parent.name, x[: top.count], m.pivot[:k], sha)

    @classmethod
    def of(cls, name: str, x: np.ndarray, pivot: np.ndarray, sha: str = "") -> "Subject":
        top = topology()
        seated, moved = seat(top, x, pivot)
        return cls(name, x, seated, pivot, reweigh(top, x, seated), sha, moved)


def along(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Place of each point along a two-bone limb: 0 at `a`, 1 at `b`, 2 at `c`, running on past both ends."""
    s, t = ((p - a) @ (b - a)) / ((b - a) @ (b - a)), ((p - b) @ (c - b)) / ((c - b) @ (c - b))
    first = np.linalg.norm(p - a - np.clip(s, None, 1)[:, None] * (b - a), axis=1)
    second = np.linalg.norm(p - b - np.clip(t, 0, None)[:, None] * (c - b), axis=1)
    k = np.clip((second - first) / 0.03 * 0.5 + 0.5, 0, 1)  # near the middle joint both readings agree; blend them
    return k * np.minimum(s, 1 + 0.5 * np.maximum(s - 1, 0)) + (1 - k) * (1 + np.maximum(t, -0.5))


def reweigh(top: Topology, x: np.ndarray, pivot: np.ndarray) -> np.ndarray:
    """Shared joint weights, slid along each leg and arm so they change where this body's joints are."""
    w = top.w.copy()
    for side in SIDES:
        for chain in (LEG, ARM):
            a, b, c = (top.at[side + k] for k in chain)
            m = np.flatnonzero((top.w[:, a] + top.w[:, b] > 0.5) & (top.w[:, a] > 0.02) | (top.w[:, b] > 0.5))
            was, now = along(top.v[m], *top.pivot[[a, b, c]]), along(x[m], *pivot[[a, b, c]])
            both = top.w[m][:, a] + top.w[m][:, b]
            # Share taken by the lower bone as a function of place along the limb, on the average body.
            grid = np.linspace(0, 2, 81)
            near = np.exp(-(((was[None] - grid[:, None]) / 0.03) ** 2)) + 1e-9
            curve = (near * top.w[m][:, b] / np.maximum(both, 1e-6)).sum(1) / near.sum(1)
            shift = np.interp(now, grid, curve) - np.interp(was, grid, curve)
            hold = np.clip((now - 0.35) / 0.2, 0, 1) * np.clip((1.75 - now) / 0.2, 0, 1)  # leave the limb's ends alone
            low = np.clip(top.w[m][:, b] / np.maximum(both, 1e-6) + shift * hold, 0, 1)
            w[m, a], w[m, b] = both * (1 - low), both * low
    w[w < 1e-4] = 0
    return w / w.sum(1, keepdims=True)
