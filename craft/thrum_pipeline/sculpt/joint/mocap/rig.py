"""A published character as the solver moves it: skeleton, a light skin, and joint angles that mean something.

Bones rest aligned with the world (x to the character's left, y up, z forward), so a turn of nothing is the resting pose.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ....contract import ROOT

HOME = ROOT / "workspace/studies/motion"
SIDES = ("Left", "Right")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
LIMBS = tuple(s + b for s in SIDES for b in ("Arm", "ForeArm", "UpLeg", "Leg"))
FREE = ("Spine", "Spine1", "Spine2", "Neck", "Head") + tuple(s + b for s in SIDES for b in ("Shoulder", "Hand", "Foot"))
unit = lambda a: a / np.maximum(1e-12, np.linalg.norm(a, axis=-1, keepdims=True))


def light(v, n, f, j, w, faces: int, log=print):
    """Fewer triangles with the same outline. Blender collapses edges; each new point takes its bones from the nearest old one."""
    import bpy
    from scipy.spatial import cKDTree

    bpy.ops.wm.read_factory_settings(use_empty=True)
    _, first, inv = np.unique(np.rint(v * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    q = inv.reshape(-1)[f]
    q = q[(q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 2] != q[:, 0])]
    me = bpy.data.meshes.new("b")
    me.from_pydata(v[first].tolist(), [], q.tolist())
    ob = bpy.data.objects.new("b", me)
    bpy.context.collection.objects.link(ob)
    mod = ob.modifiers.new("d", "DECIMATE")
    mod.ratio = faces / len(q)
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    ev.calc_loop_triangles()
    x = np.array([p.co for p in ev.vertices])
    t = np.array([p.vertices for p in ev.loop_triangles])
    i = cKDTree(v).query(x)[1]
    log(f"[body] {len(q)} triangles to {len(t)}, points within {np.linalg.norm(v[i] - x, axis=1).max() * 1e3:.1f} mm of the skin")
    return x, n[i], t, j[i], w[i]


class Body:
    def __init__(self, who: str, faces: int = 16000) -> None:
        cache = HOME / "body" / f"{who}.npz"
        actor = ROOT / "web/public/actors" / who
        sha = json.loads((actor / "actor.json").read_text()).get("sha256", "") if (actor / "actor.json").is_file() else None  # None: a machine that only holds the cache
        model = actor / "character.glb"
        if model.is_file() and sha:
            from .recording import digest
            if digest(model) != sha:
                raise ValueError(f"{who}: body changed during export. Check actor.json and character.glb.")
        if not cache.is_file() or (sha is not None and str(np.load(cache)["sha"]) != sha) or "names" not in np.load(cache):
            try:
                self._read(model, cache, sha or "", faces)
            except ModuleNotFoundError:
                # A render worker can carry only the lightweight body. Never
                # bind an old cache over a different published local model.
                if model.is_file() or not cache.is_file():
                    raise
        d = np.load(cache)
        self.who, self.sha, self.names, self.parent, self.pivot, self.order = who, str(d["sha"]), [str(n) for n in d["names"]], d["parent"], d["pivot"], [int(i) for i in d["order"]]
        self.at = {n: i for i, n in enumerate(self.names)}
        self.twist = {int(i): (a, float(k)) for i, a, k in zip(d["twist"], d["twist_axis"], d["twist_add"])}
        self.v, self.n, self.f, self.j, w = d["v"].astype(np.float64), d["n"].astype(np.float64), d["f"], d["j"], d["w"].astype(np.float64)
        self.w = w / w.sum(1, keepdims=True)
        self._anatomy()
        lead = self.j[np.arange(len(self.v)), self.w.argmax(1)]
        self.build = np.array([np.median(np.linalg.norm(self.v[lead == k] - self.pivot[k], axis=1)) if (lead == k).any() else 0.0 for k in range(len(self.names))])
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
        self.tp, self.tv, self.tn, self.tw, self.tj = T(self.pivot), T(self.v), T(self.n), T(self.w), torch.as_tensor(self.j)
        self.offset = T(np.array([self.pivot[i] - (self.pivot[p] if p >= 0 else 0) for i, p in enumerate(self.parent)]))

    @staticmethod
    def _read(path: Path, cache: Path, sha: str, faces: int) -> None:
        from ..motion_check import Glb, Mover

        g = Glb(path)
        m = Mover(g)
        twist = [(i, t[:3], t[3]) for i, k in enumerate(m.joints) if (t := g.doc["nodes"][k].get("extras", {}).get("twist"))]
        p = g.mesh("Body")["primitives"][0]
        a = p["attributes"]
        x, n, t, j, w = light(g.read(a["POSITION"]).astype(np.float64), g.read(a["NORMAL"]).astype(np.float64), g.read(p["indices"]).reshape(-1, 3).astype(np.int64), g.read(a["JOINTS_0"]).astype(np.int64), g.read(a["WEIGHTS_0"]).astype(np.float64), faces)
        from .tread import samples
        from .pads import capture
        raw = [g.read(a[k]) for k in ("POSITION","JOINTS_0","WEIGHTS_0")]
        contact = samples(np.asarray(m.pivot), {k:i for i,k in enumerate(m.names)}, *raw)
        contact.update(capture(m.names, *raw))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, sha=sha, **contact, v=x, n=n, f=t, j=j, w=w, names=np.array(m.names), parent=np.asarray(m.parent), pivot=np.asarray(m.pivot), order=np.asarray(list(m.order)),
                 twist=np.array([i for i, _, _ in twist], int), twist_axis=np.array([a for _, a, _ in twist], float).reshape(-1, 3), twist_add=np.array([k for _, _, k in twist], float))

    # ---- joint angles

    def contact_surface(self):
        """Use the exact body surface when available, even for an older tracking cache."""
        if hasattr(self, "_contact"):
            return self._contact
        from ..motion_check import Glb
        from .tread import samples

        with np.load(HOME / "body" / f"{self.who}.npz") as cache:
            raw = {k:cache[k] for k in ("treadLeft", "treadRight") if k in cache}
        if len(raw) != 2:
            file = ROOT / "web/public/actors" / self.who / "character.glb"
            if not file.is_file():
                return None
            g = Glb(file)
            attrs = g.mesh("Body")["primitives"][0]["attributes"]
            raw = samples(self.pivot,self.at,*[g.read(attrs[k]) for k in ("POSITION","JOINTS_0","WEIGHTS_0")])
        self._contact = raw
        return raw

    def hand_surface(self, *, indexed=False):
        """Use the full hand even on a machine carrying just the solver cache."""
        from .pads import capture

        keys = ("hand_v", "hand_j", "hand_w") + (("hand_index",) if indexed else ())
        with np.load(HOME / "body" / f"{self.who}.npz") as cache:
            if all(key in cache for key in keys):
                return tuple(cache[key] for key in keys)
        # Read older caches on the workstation, but do not silently substitute
        # a decimated hand for a full one on a render worker.
        from ..motion_check import Glb
        file = ROOT / "web/public/actors" / self.who / "character.glb"
        if not file.is_file():
            raise ValueError(f"{self.who}: refresh the body cache with the exported hands")
        g = Glb(file)
        attrs = g.mesh("Body")["primitives"][0]["attributes"]
        raw = capture(self.names, *[g.read(attrs[k]) for k in ("POSITION","JOINTS_0","WEIGHTS_0")])
        return tuple(raw[key] for key in keys)

    def _anatomy(self) -> None:
        """An axis for every angle. For limbs: bend, sideways, turn about the limb's own length. For fingers: bend and spread."""
        P = lambda n: self.pivot[self.at[n]]
        self.axes: dict[str, np.ndarray] = {}
        for s, sign in zip(SIDES, (1, -1)):
            up, low, hand = P(s + "ForeArm") - P(s + "Arm"), P(s + "Hand") - P(s + "ForeArm"), P(s + "HandMiddle1") - P(s + "Hand")
            across = unit(P(s + "HandIndex1") - P(s + "HandPinky1"))
            palm = unit(np.cross(hand, across)) * sign  # points out of the palm
            # The elbow bends about the axis its own slight bend at rest shows, turned square to the forearm.
            bend = np.cross(up, low)
            bend = unit(bend) if np.linalg.norm(bend) > 0.02 * np.linalg.norm(up) * np.linalg.norm(low) else unit(np.cross(low, [0, 0, 1.0]))
            for bone, along, about in ((s + "Arm", up, bend), (s + "ForeArm", low, bend)):
                a = unit(along)
                e = unit(about - a * (about @ a))
                self.axes[bone] = np.stack([e, np.cross(a, e), a])
            thigh, shin = P(s + "Leg") - P(s + "UpLeg"), P(s + "Foot") - P(s + "Leg")
            for bone, along, x in ((s + "UpLeg", thigh, [1.0, 0, 0]), (s + "Leg", shin, [1.0, 0, 0])):
                a = unit(along)
                e = unit(np.array(x) - a * (np.array(x) @ a))
                self.axes[bone] = np.stack([e, np.cross(a, e), a])
            self.axes[s + "palm"] = np.stack([palm, across, unit(hand)])
            for f in FINGERS:
                J = [P(f"{s}Hand{f}{k}") for k in (1, 2, 3, 4)]
                d = [J[k + 1] - J[k] for k in range(3)]
                toward = palm if f != "Thumb" else unit(0.6 * palm - 0.8 * across)
                ax = unit(np.cross(d[0], toward))
                self.axes[f"{s}Hand{f}"] = np.stack([ax, palm * sign, unit(d[0])])
        # Which numbers stand for what, bone by bone.
        self.slots: dict[str, slice] = {}
        k = 0
        for bone in FREE + LIMBS:
            self.slots[bone] = slice(k, k + 3)
            k += 3
        for s in SIDES:
            self.slots[s + "ToeBase"] = slice(k, k + 1)
            k += 1
        for s in SIDES:
            for f in FINGERS:
                self.slots[f"{s}Hand{f}"] = slice(k, k + 4)  # bend of three joints, spread of the first
                k += 4
        self.size = k

    def turns(self, a: torch.Tensor) -> torch.Tensor:
        """Local rotations (F, bones, 3, 3) from angles (F, size) in radians. The root is not in there."""
        F = len(a)
        out = [None] * len(self.names)
        vec, where = [], []
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=a.dtype)
        for bone in FREE:
            vec.append(a[:, self.slots[bone]])
            where.append(self.at[bone])
        for s in SIDES:
            vec.append(torch.stack([a[:, self.slots[s + "ToeBase"]][:, 0], torch.zeros(F), torch.zeros(F)], 1))
            where.append(self.at[s + "ToeBase"])
            for f in FINGERS:
                x, ax = a[:, self.slots[f"{s}Hand{f}"]], T(self.axes[f"{s}Hand{f}"])
                vec += [x[:, :1] * ax[0] + x[:, 3:] * ax[1], x[:, 1:2] * ax[0], x[:, 2:3] * ax[0]]
                where += [self.at[f"{s}Hand{f}{i}"] for i in (1, 2, 3)]
        R = turn(torch.stack(vec, 1))
        for k, i in enumerate(where):
            out[i] = R[:, k]
        ax = T(np.stack([self.axes[b] for b in LIMBS]))
        x = torch.stack([a[:, self.slots[b]] for b in LIMBS], 1)
        swing = turn(x[..., :1] * ax[None, :, 0] + x[..., 1:2] * ax[None, :, 1])
        roll = turn(x[..., 2:] * ax[None, :, 2])
        L = swing @ roll
        for k, b in enumerate(LIMBS):
            out[self.at[b]] = L[:, k]
        helper = {i: (LIMBS.index(self.names[self.parent[i]]), add) for i, (_, add) in self.twist.items()}
        H = turn(torch.stack([x[:, k, 2:] * add * ax[k, 2] for k, add in helper.values()], 1))
        for k, i in enumerate(helper):
            out[i] = H[:, k]
        eye = torch.eye(3, dtype=a.dtype).expand(F, 3, 3)
        return torch.stack([eye if r is None else r for r in out], 1)

    def carry(self, L: torch.Tensor, root: torch.Tensor, at: torch.Tensor, grow: torch.Tensor | None = None):
        """Every bone in the world: (F, bones, 3, 3) and (F, bones, 3). `grow` stretches the way from each parent to its child."""
        off = self.offset if grow is None else self.offset * grow
        G, P = [None] * len(self.names), [None] * len(self.names)
        for i in self.order:
            p = int(self.parent[i])
            if p < 0:
                G[i], P[i] = root, at
            else:
                G[i] = G[p] @ L[:, i]
                P[i] = P[p] + (G[p] @ off[i])
        return torch.stack(G, 1), torch.stack(P, 1)

    def points(self, G: torch.Tensor, P: torch.Tensor, frame: torch.Tensor, x: torch.Tensor, j: torch.Tensor, w: torch.Tensor):
        """Skin points, one row each: which frame, where at rest, on which four bones."""
        r = x[:, None] - self.tp[j]
        g = G[frame[:, None], j]
        return ((g @ r[..., None])[..., 0] + P[frame[:, None], j]).mul(w[..., None]).sum(1)

    def skin(self, G: torch.Tensor, P: torch.Tensor, pick=None):
        """All skin points (or those picked) in every frame: (F, N, 3)."""
        v, j, w = (self.tv, self.tj, self.tw) if pick is None else (self.tv[pick], self.tj[pick], self.tw[pick])
        out = 0
        for k in range(4):
            g = G[:, j[:, k]]
            out = out + w[None, :, k, None] * ((g @ (v - self.tp[j[:, k]])[None, ..., None])[..., 0] + P[:, j[:, k]])
        return out

    def quats(self, L: torch.Tensor) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        F, J = L.shape[:2]
        return Rotation.from_matrix(L.detach().double().numpy().reshape(-1, 3, 3)).as_quat().reshape(F, J, 4)

    def angles(self, q: np.ndarray) -> np.ndarray:
        """The other way round: angles (F, size) from a clip's local quaternions (F, bones, 4)."""
        from scipy.spatial.transform import Rotation

        out = np.zeros((len(q), self.size))
        for b in FREE:
            out[:, self.slots[b]] = Rotation.from_quat(q[:, self.at[b]]).as_rotvec()
        for b in LIMBS:
            e1, e2, a = self.axes[b]
            p = q[:, self.at[b]]
            t = 2 * np.arctan2(p[:, :3] @ a, p[:, 3])
            t = (t + np.pi) % (2 * np.pi) - np.pi
            s = (Rotation.from_quat(p) * Rotation.from_rotvec(-t[:, None] * a)).as_rotvec()
            out[:, self.slots[b]] = np.stack([s @ e1, s @ e2, t], 1)
        for s in SIDES:
            out[:, self.slots[s + "ToeBase"]] = Rotation.from_quat(q[:, self.at[s + "ToeBase"]]).as_rotvec()[:, :1]
            for f in FINGERS:
                ax = self.axes[f"{s}Hand{f}"]
                r = [Rotation.from_quat(q[:, self.at[f"{s}Hand{f}{k}"]]).as_rotvec() for k in (1, 2, 3)]
                out[:, self.slots[f"{s}Hand{f}"]] = np.stack([r[0] @ ax[0], r[1] @ ax[0], r[2] @ ax[0], r[0] @ ax[1]], 1)
        return out


def turn(v: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (…, 3, 3) from rotation vectors (…, 3)."""
    s = (v * v).sum(-1) + 1e-12
    t = torch.sqrt(s)
    a, b = torch.sin(t) / t, (1 - torch.cos(t)) / s
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    K = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(*v.shape[:-1], 3, 3)
    return torch.eye(3, dtype=v.dtype) + a[..., None, None] * K + b[..., None, None] * (K @ K)


def six(m: torch.Tensor) -> torch.Tensor:
    """Rotation matrices from two columns each (…, 6), without any place where they jump."""
    a, b = m[..., :3], m[..., 3:]
    x = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    y = b - (x * b).sum(-1, keepdim=True) * x
    y = y / y.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return torch.stack([x, y, torch.linalg.cross(x, y)], -1)
