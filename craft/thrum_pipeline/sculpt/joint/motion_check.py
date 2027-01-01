"""Does the moving body pass through itself?

    python -m thrum_pipeline.sculpt.joint.motion_check workspace/joint/ciara/v1/actor/character.glb
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
LIMITS = {"arm_in_trunk_mm": 12.0, "leg_in_leg_mm": 12.0}


class Glb:
    def __init__(self, path: Path) -> None:
        b = path.read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        self.doc, self.bin = json.loads(b[20 : 20 + n]), b[28 + n :]

    def read(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        v, t, w = self.doc["bufferViews"][a["bufferView"]], TYPES[a["componentType"]], WIDTH[a["type"]]
        return np.frombuffer(self.bin, t, a["count"] * w, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], w)

    def mesh(self, name: str) -> dict:
        return next(m for m in self.doc["meshes"] if m["name"] == name)


class Mover:
    @classmethod
    def of(cls, names, parent, pivot) -> "Mover":
        m = cls.__new__(cls)
        m.names, m.parent, m.pivot = list(names), np.asarray(parent), np.asarray(pivot, float)
        m.offset = np.array([m.pivot[i] - (m.pivot[p] if p >= 0 else 0) for i, p in enumerate(m.parent)])
        m.order = sorted(range(len(m.names)), key=m._depth)
        return m

    def __init__(self, g: Glb) -> None:
        self.g, d = g, g.doc
        self.joints = d["skins"][0]["joints"]
        self.names = [d["nodes"][j]["name"] for j in self.joints]
        self.offset = np.array([d["nodes"][j]["translation"] for j in self.joints], float)
        self.parent = np.full(len(self.joints), -1)
        for i, j in enumerate(self.joints):
            for c in d["nodes"][j].get("children", []):
                self.parent[self.joints.index(c)] = i
        self.order = sorted(range(len(self.joints)), key=self._depth)
        self.pivot = np.zeros_like(self.offset)
        for i in self.order:
            self.pivot[i] = self.offset[i] + (self.pivot[self.parent[i]] if self.parent[i] >= 0 else 0)

    def _depth(self, i: int) -> int:
        return 0 if self.parent[i] < 0 else 1 + self._depth(self.parent[i])

    def clip(self, name: str):
        a = next(a for a in self.g.doc["animations"] if a["name"] == name)
        n = self.g.doc["accessors"][a["samplers"][0]["input"]]["count"]
        q, t = np.tile([0, 0, 0, 1.0], (n, len(self.joints), 1)), np.tile(self.offset, (n, 1, 1))
        for c in a["channels"]:
            (q if c["target"]["path"] == "rotation" else t)[:, self.joints.index(c["target"]["node"])] = self.g.read(a["samplers"][c["sampler"]]["output"])
        return q, t

    def pose(self, q: np.ndarray, t: np.ndarray):
        R, T = np.zeros((len(q), 3, 3)), np.zeros((len(q), 3))
        L = Rotation.from_quat(q).as_matrix()
        for i in self.order:
            p = self.parent[i]
            R[i], T[i] = (L[i], t[i]) if p < 0 else (R[p] @ L[i], T[p] + R[p] @ t[i])
        return R, T - np.einsum("jkl,jl->jk", R, self.pivot)

    def skin(self, v, j, w, R, T):
        return np.einsum("nk,nkij,nj->ni", w, R[j], v) + np.einsum("nk,nki->ni", w, T[j])


def inside(a: np.ndarray, b: np.ndarray, nb: np.ndarray) -> float:
    """How deep, in millimetres, the deepest one percent of points `a` sit under surface `b`."""
    d, i = cKDTree(b).query(a, distance_upper_bound=0.08)
    ok = np.isfinite(d)
    if ok.sum() < 20:
        return 0.0
    depth = -((a[ok] - b[i[ok]]) * nb[i[ok]]).sum(1) * 1000
    return float(max(0.0, np.percentile(np.r_[depth, np.zeros((~ok).sum())], 99)))


def clearance(m: Mover, v, n, j, w, q, t, poses: int = 14) -> dict:
    """Deepest contact between limbs and trunk over one movement."""
    part = lambda *heads: np.where(np.isin(j, [i for i, k in enumerate(m.names) if k.startswith(heads)]), w, 0).sum(1) > 0.8
    trunk = part("Hips", "Spine")
    arms = [part(f"{S}ForeArm", f"{S}Hand") for S in ("Left", "Right")]
    low = v[:, 1] < m.pivot[m.names.index("LeftUpLeg"), 1] - 0.12
    legs = [part(f"{S}UpLeg", f"{S}Leg") & low for S in ("Left", "Right")]
    worst = {"arm_in_trunk_mm": 0.0, "leg_in_leg_mm": 0.0}
    for f in range(0, len(q) - 1, max(1, len(q) // poses)):
        R, T = m.pose(q[f], t[f])
        y, yn = m.skin(v, j, w, R, T), np.einsum("nk,nkij,nj->ni", w, R[j], n)
        for arm in arms:
            worst["arm_in_trunk_mm"] = max(worst["arm_in_trunk_mm"], inside(y[arm], y[trunk], yn[trunk]))
        worst["leg_in_leg_mm"] = max(worst["leg_in_leg_mm"], inside(y[legs[0]], y[legs[1]], yn[legs[1]]))
    return worst


def main(path: Path) -> dict:
    g = Glb(path)
    m = Mover(g)
    a = g.mesh("Body")["primitives"][0]["attributes"]
    v, n, j, w = (g.read(a[k]).astype(np.float64 if k != "JOINTS_0" else np.int64) for k in ("POSITION", "NORMAL", "JOINTS_0", "WEIGHTS_0"))
    pick = np.random.default_rng(0).choice(len(v), 30000, replace=False)
    out, why = {}, []
    for clip in (c["name"] for c in g.doc["animations"]):
        worst = clearance(m, v[pick], n[pick], j[pick], w[pick], *m.clip(clip))
        out[clip] = {k: round(x, 1) for k, x in worst.items()}
        why += [f"{clip}: {k} {x:.1f}" for k, x in worst.items() if x > LIMITS[k]]
    return {"passed": not why, "why": why, "clips": out}


if __name__ == "__main__":
    rep = main(Path(sys.argv[1]))
    (Path(sys.argv[1]).parent / "motion.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
