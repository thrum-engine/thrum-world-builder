"""The body as a tailor sees it: the skin the character is drawn with, what each garment may rest on, and tape measurements.

Everything here is found by rule on the shared topology, so nothing is set by hand for a character.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from ....contract import ROOT
from ..motion_check import Glb, Mover

CACHE = ROOT / "workspace/studies/clothing/cache/topology.npz"

TRUNK, ARM_L, ARM_R, LEG_L, LEG_R, SIDE, HIPS = 1, 2, 4, 8, 16, 32, 64
UNDER_L, UNDER_R, INNER_L, INNER_R = 128, 256, 512, 1024  # the side of a limb that faces the trunk, or the other leg
OWN_L, OWN_R = 2048, 4096  # an arm and the top of its shoulder, without the folds of the armpit that go with it
LIMB = re.compile(r"Hips|Spine\d?|Neck|Head|Jaw|Eye(Left|Right)|(Left|Right)(Eye|Shoulder|Arm|ForeArm|Hand((Thumb|Index|Middle|Ring|Pinky)\d)?|UpLeg|Leg|Foot|ToeBase)")  # any other joint, such as one that twists a forearm, counts as part of the limb it hangs on
SKIN_E = 4500.0  # pascals: fat and skin together under a slow, shallow press; Alkhouli and others 2013 give 1.6 to 5.5 kPa for fat alone


def normals(x: np.ndarray, quads: np.ndarray) -> np.ndarray:
    n = np.zeros_like(x)
    f = np.cross(x[quads[:, 2]] - x[quads[:, 0]], x[quads[:, 3]] - x[quads[:, 1]])
    for k in range(4):
        np.add.at(n, quads[:, k], f)
    return n / np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))


def topology(cache: Path) -> dict[str, np.ndarray]:
    """What every character shares: the first subdivision level, and which file vertices belong to each of its points."""
    if cache.is_file():
        with np.load(cache) as f:
            return {k: f[k] for k in f.files}
    from ..actor import split_corners
    from ..detail import Fine
    from ..model import Skin
    from ..texture import fine_uv

    skin = Skin()
    fine = Fine(skin, levels=1)
    src, _, _ = split_corners(fine.quads, fine_uv(skin, fine, 1))
    n = fine.P.shape[0]
    first = np.full(n, -1, np.int64)
    first[src[::-1]] = np.arange(len(src))[::-1]
    rest = skin.v0.numpy().astype(np.float64)
    middle = np.zeros(n, bool)
    middle[: len(rest)] = abs(rest[:, 0]) < 2e-4
    # The model's own points come first at every level. An edge point lies between two of them, a face point amid four.
    base, q = len(skin.v0), fine.quads.astype(np.int64)
    amid = np.full((n, 4), -1, np.int64)
    amid[:base, 0] = np.arange(base)
    ends = np.unique(np.concatenate([q[:, [1, 0]], q[:, [3, 0]]]), axis=0)
    amid[ends[::2, 0], 0], amid[ends[::2, 0], 1] = ends[::2, 1], ends[1::2, 1]
    corner = np.argsort(q[:, 2], kind="stable").reshape(-1, 4)
    amid[q[corner[:, 0], 2]] = q[corner, 0]
    out = {"base_quads": skin.quads.astype(np.int64), "amid": amid, "src": src, "first": first, "quads": fine.quads.astype(np.int64), "middle": middle, "cavity": np.asarray(fine.P @ skin.cavity.astype(float)).ravel() > 0.5}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def figure(cache: Path) -> dict[str, np.ndarray]:
    """The body model's standard figure, whose points every character shares: where each lies on it, how much of it is arm and how much head, and its
    hip and knee. A cut that is drawn on it comes out right on anybody."""
    file = cache.with_name("figure.npz")
    if file.is_file():
        with np.load(file) as f:
            return {k: f[k] for k in f.files}
    from ..detail import Fine
    from ..model import Skin

    skin = Skin()
    fat = lambda a: np.asarray(Fine(skin, levels=1).P @ a)
    part = np.array(skin.parts)[skin.part]
    joint = {n: skin.j0[i].numpy().astype(float) for i, n in enumerate(skin.names)}
    out = {"at": fat(skin.v0.numpy().astype(float)), "arm": fat(np.array([any(k in p for k in ("arm", "elbow", "hand")) for p in part]).astype(float)), "head": fat((part == "head").astype(float)),
           "hip": joint["left_leg"], "knee": joint["left_knee"]}
    np.savez_compressed(file, **out)
    return out


def rings(quads: np.ndarray, n: int, use: np.ndarray) -> np.ndarray:
    """Up to eight neighbours of every point across the quads around it; a point repeats itself where it has fewer."""
    q = quads[use[quads].all(1)]
    a = np.concatenate([q[:, [i, j]] for i in range(4) for j in range(4) if i != j])
    a = np.unique(a, axis=0)
    start = np.searchsorted(a[:, 0], np.arange(n + 1))
    out = np.tile(np.arange(n)[:, None], (1, 8))
    at = np.arange(len(a)) - start[a[:, 0]]
    ok = at < 8
    out[a[ok, 0], at[ok]] = a[ok, 1]
    return out


def bridge(x: np.ndarray, n: np.ndarray, ring: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Give points beside a fold neighbours on its other side, because cloth crosses a fold and does not follow it in."""
    shown = mask > 0
    edge = np.flatnonzero(shown & ~shown[ring].all(1))
    ids = np.flatnonzero(shown)
    tree = cKDTree(x[ids])
    out = np.where(shown[ring], ring, np.arange(len(x))[:, None])
    d, j = tree.query(x[edge], k=40, distance_upper_bound=0.06)
    for row, i in enumerate(edge):
        q = ids[j[row][np.isfinite(d[row])]]
        q = q[(q != i) & (n[q] @ n[i] > -0.3) & (mask[q] & mask[i] > 0) & ~np.isin(q, out[i])]
        free = np.flatnonzero(out[i] == i)
        if not len(q) or not len(free):
            continue
        # The nearest point in each direction, so the links lead away and not only along the fold.
        w = x[q] - x[i]
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        pick = []
        for k in range(len(q)):
            if all(w[k] @ w[m] < 0.7 for m in pick):
                pick.append(k)
            if len(pick) == len(free):
                break
        out[i, free[: len(pick)]] = q[pick]
    return out


def slice_at(x: np.ndarray, tris: np.ndarray, p: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = (x - p) @ n
    a = d[tris]
    up = (a > 0).sum(1)
    f, a = tris[(up == 1) | (up == 2)], a[(up == 1) | (up == 2)]
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        m = (a[:, i] > 0) != (a[:, j] > 0)
        t = (a[m, i] / (a[m, i] - a[m, j]))[:, None]
        out.append(x[f[m, i]] * (1 - t) + x[f[m, j]] * t)
    return np.concatenate(out)


def tape(points: np.ndarray, n: np.ndarray) -> tuple[float, float, np.ndarray]:
    """A tape pulled round a cross-section: its length, the share of it in front of the widest points, and its path."""
    e = np.cross(n, [0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0.0, 0.0])
    e /= np.linalg.norm(e)
    g = np.cross(e, n)
    q = np.column_stack([points @ e, points @ g])
    path = points[ConvexHull(q).vertices]
    step = np.linalg.norm(np.roll(path, -1, 0) - path, axis=1)
    mid = (np.roll(path, -1, 0) + path) / 2
    side = (path[path[:, 0].argmax(), 2] + path[path[:, 0].argmin(), 2]) / 2
    return float(step.sum()), float(step[mid[:, 2] > side].sum()), path


def tape_down(y: np.ndarray, r: np.ndarray) -> np.ndarray:
    """How far out a tape hangs at each height that is held at the first, with the body behind it standing out by `r`: over whatever comes forward, and straight down from there."""
    y_, r_, keep = np.r_[y, y[-1] - 100], np.r_[r, r.max()], [0]
    for i in range(1, len(y_)):
        while len(keep) > 1:
            a, b = keep[-2], keep[-1]
            if (r_[b] - r_[a]) * (y_[a] - y_[i]) < (r_[i] - r_[a]) * (y_[a] - y_[b]):
                keep.pop()
            else:
                break
        keep.append(i)
    return np.interp(-y, -y_[keep], r_[keep])


@dataclass
class Form:
    glb: Path
    cache: Path
    m: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        g = self.file = Glb(self.glb)
        self.rig = Mover(g)
        self.top = topology(self.cache)
        a = g.mesh("Body")["primitives"][0]["attributes"]
        if "JOINTS_1" in a:
            raise ValueError("this body hangs on more than four bones a point, and the cloth solver reads four")
        first = self.top["first"]
        self.x = g.read(a["POSITION"])[first].astype(np.float64)
        self.n = g.read(a["NORMAL"])[first].astype(np.float64)
        self.bone = g.read(a["JOINTS_0"])[first].astype(np.int64)
        self.weight = g.read(a["WEIGHTS_0"])[first].astype(np.float64)
        main = np.arange(len(self.rig.names))
        for i in range(len(main)):
            while not LIMB.fullmatch(self.rig.names[main[i]]) and self.rig.parent[main[i]] >= 0:
                main[i] = self.rig.parent[main[i]]
        self.limb = main[self.bone]  # the limb each of a point's bones belongs to
        q = self.quads = self.top["quads"]
        self.tris = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        assert abs(self.x[self.top["src"]] - g.read(a["POSITION"])).max() < 1e-6, "the file's vertices are not in the shared order"

    def joint(self, name: str) -> np.ndarray:
        return self.rig.pivot[self.rig.names.index(name)]

    def held(self, *parts: str, exact=False) -> np.ndarray:
        ids = [i for i, n in enumerate(self.rig.names) if (n in parts if exact else any(p in n for p in parts))]
        return np.where(np.isin(self.limb, ids), self.weight, 0).sum(1)

    @cached_property
    def arms(self) -> np.ndarray:
        return self.held("LeftArm", "RightArm", "ForeArm", "Hand")

    def along(self, a: str, b: str) -> tuple[np.ndarray, np.ndarray]:
        """How far along a bone each point sits, 0 to 1, and its offset from the bone."""
        p, d = self.joint(a), self.joint(b) - self.joint(a)
        t = (self.x - p) @ d / (d @ d)
        return t, self.x - p - t[:, None] * d

    @cached_property
    def mask(self) -> np.ndarray:
        """Which garment parts may walk over each point."""
        x, mid = self.x, self.m or self.measure()
        spine = self.held("Hips", "Spine", "Spine1", "Spine2", "Neck", "LeftShoulder", "RightShoulder", exact=True)
        out = np.zeros(len(x), np.uint32)
        body = (spine > 0.45) & (self.held("Head", "Jaw", "Eye") < 0.3)
        out[body] |= TRUNK
        out[(spine > 0.6) & (self.held("LeftShoulder", "RightShoulder", exact=True) < 0.5) & (x[:, 1] < mid["armpit_y"] + 0.03)] |= SIDE
        for S, arm, own, leg, under, inside, sign in (("Left", ARM_L, OWN_L, LEG_L, UNDER_L, INNER_L, 1), ("Right", ARM_R, OWN_R, LEG_R, UNDER_R, INNER_R, -1)):
            t, off = self.along(S + "Arm", S + "ForeArm")
            inner = self.joint(S + "ForeArm") - self.joint(S + "Arm")
            up = np.array([-inner[1], inner[0], 0.0]) * sign  # square to the arm, away from the trunk
            up /= np.linalg.norm(up)
            a = self.held(S + "Arm", S + "ForeArm", exact=True)
            cap = (a > 0.3) & (t < 0.5) & (self.n @ up > 0.1)
            out[cap] |= TRUNK
            out[a > 0.3] |= arm
            out[(a > 0.5) & (self.n @ up < -0.15)] |= under
            near = (np.linalg.norm(x - self.joint(S + "Arm"), axis=1) < 0.13) & body
            out[near & (self.n @ up > -0.2)] |= arm
            out[(a > 0.5) | near & (self.n @ up > 0.35)] |= own  # the top of the shoulder carries the sleeve of a raised arm
            t, off = self.along(S + "UpLeg", S + "Leg")
            thigh = self.held(S + "UpLeg", S + "Leg", exact=True)
            out[(thigh > 0.3) & (self.n[:, 0] * sign > -0.45) & (t < 0.6)] |= TRUNK
            out[thigh > 0.25] |= leg
            out[(thigh > 0.6) & (self.n[:, 0] * sign < -0.3)] |= inside
        out[body & (x[:, 1] < mid["chest_y"] - 0.02)] |= HIPS
        out[self.top["cavity"] | self.folded] = 0
        return out

    @cached_property
    def folded(self) -> np.ndarray:
        """Skin that lies against other skin of the same part: the inside of a crease, where cloth does not go."""
        x, n = self.x, self.n
        tree = cKDTree(x)
        leg = np.sign(self.held("LeftUpLeg", "LeftLeg", exact=True) - self.held("RightUpLeg", "RightLeg", exact=True)) * (self.held("UpLeg", "LeftLeg", "RightLeg") > 0.5)
        out = np.zeros(len(x), bool)
        for reach in (0.004, 0.008, 0.013, 0.018):
            d, j = tree.query(x + n * reach)
            out |= (d < 0.006) & ((n[j] * n).sum(1) < -0.1) & (leg * leg[j] >= 0)
        return out

    def girth(self, y: float, keep: np.ndarray | None = None, tilt: float = 0.0):
        """A tape round the trunk (arms left out) at one height; `tilt` drops its front, in radians."""
        keep = self.arms < 0.5 if keep is None else keep
        n = np.array([0.0, np.cos(tilt), np.sin(tilt)])
        return tape(slice_at(self.x, self.tris[keep[self.tris].all(1)], np.array([0.0, y, 0.0]), n), n)

    def parting(self) -> float:
        """The height at which a level cut stops running from the chest into the arms: the armpit."""
        x, T, reach = self.x, self.tris, self.joint("LeftArm")[0] + 0.03
        e = np.unique(np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_inverse=True)
        edges, of = e[0], e[1].reshape(-1, 3)
        for y in np.arange(self.joint("LeftArm")[1], self.joint("Spine")[1], -0.004):
            cut = (x[edges[:, 0], 1] > y) != (x[edges[:, 1], 1] > y)
            f = of[cut[of].sum(1) == 2]
            pair = f[cut[f]].reshape(-1, 2)
            _, part = connected_components(coo_matrix((np.ones(len(pair)), pair.T), (len(edges),) * 2), directed=False)
            mid = x[edges].mean(1)
            front = np.flatnonzero(cut & (abs(mid[:, 0]) < 0.01))
            if abs(mid[cut & (part == part[front[mid[front, 2].argmax()]]), 0]).max() < reach:
                return float(y)
        raise ValueError("The arms never part from the trunk; is the body in its rest pose?")

    def measure(self) -> dict[str, float]:
        """Tape measurements in metres. Names ending in `_y` are heights."""
        x, m = self.x, self.m
        w = self.held("LeftArm", "RightArm", exact=True)
        m["height"] = float(np.ptp(x[:, 1]))
        m["armpit_y"] = self.parting()
        crotch = self.top["middle"] & (x[:, 1] > self.joint("LeftLeg")[1]) & (x[:, 1] < self.joint("Hips")[1])
        m["crotch_y"] = float(x[crotch, 1].min())
        trunk = self.arms < 0.5
        ys = np.arange(m["armpit_y"] - 0.032, m["armpit_y"] + 0.02, 0.004)
        lane = trunk & (abs(x[:, 0]) > 0.03) & (abs(x[:, 0]) < 0.15)
        m["chest_y"] = float(ys[np.argmax([x[lane & (abs(x[:, 1] - y) < 0.008), 2].max() for y in ys])])
        ys = np.arange(self.joint("Hips")[1] + 0.02, m["chest_y"] - 0.02, 0.005)
        m["waist_y"] = float(ys[np.argmin([self.girth(y)[0] for y in ys])])
        ys = np.arange(m["crotch_y"] + 0.005, m["waist_y"] - 0.06, 0.008)
        hip = [self.girth(y)[0] for y in ys]
        m["hip_y"] = float(ys[int(np.argmax(hip))])
        for k in ("chest", "waist", "hip"):
            m[k], m[k + "_front"], _ = self.girth(m[k + "_y"])
        ys = np.arange(m["hip_y"], m["chest_y"], 0.015)
        m["widest"] = float(max(self.girth(y)[0] for y in ys))
        # Between the legs: a tape from the front of the waist to the back of it.
        lane = trunk & (abs(x[:, 0]) < 0.012) & (x[:, 1] < m["waist_y"]) & (x[:, 1] > m["crotch_y"] - 0.004)
        q = x[lane][:, [2, 1]]
        q = q[ConvexHull(q).vertices]  # anticlockwise, z to the right: up the front, down the back
        q = np.roll(q, -int(np.argmin(q[:, 1])), 0)
        top = q[:, 1] > m["waist_y"] - 0.012
        first, last = int(np.argmax(top)), len(q) - 1 - int(np.argmax(top[::-1]))
        m["seat"] = float(np.linalg.norm(np.diff(np.vstack([q[last:], q[: first + 1]]), axis=0), axis=1).sum())
        # The shoulder line: from where the neck turns into the shoulder, out to above the arm's joint.
        ridge = trunk | (w > 0.3)
        ridge &= self.held("Head", "Jaw") < 0.3
        xs = np.arange(0.03, self.joint("LeftArm")[0] + 0.001, 0.005)
        both = np.abs(x[:, 0])
        line = np.array([x[ridge & (abs(both - s) < 0.006), 1].max() for s in xs])
        slope = np.gradient(np.convolve(np.pad(line, 1, "edge"), [0.25, 0.5, 0.25], "valid"), xs)
        steep = np.flatnonzero(slope < -1.0)
        k = int(steep.max()) + 1 if len(steep) else 0
        m["neck_side_x"], m["neck_side_y"] = float(xs[k]), float(line[k])
        m["shoulder_x"], m["shoulder_y"] = float(xs[-1]), float(line[-1])
        neck = self.held("Neck", "Head", "Spine2", "Shoulder") > 0.6
        m["neck"] = float(self.girth(m["neck_side_y"] + 0.012, keep=neck & (both < 0.12), tilt=0.42)[0])
        for name, a, b, t in (("arm", "LeftArm", "LeftForeArm", 0.45), ("elbow", "LeftArm", "LeftForeArm", 0.9), ("thigh", "LeftUpLeg", "LeftLeg", 0.3)):
            p, d = self.joint(a), self.joint(b) - self.joint(a)
            u = d / np.linalg.norm(d)
            part = self.held(a, b, exact=True) > 0.5
            m[name] = float(tape(slice_at(x, self.tris[part[self.tris].all(1)], p + t * d, u), u)[0])
            if name == "arm":  # and where it is thickest below the shoulder
                m["arm_widest"] = max(float(tape(slice_at(x, self.tris[part[self.tris].all(1)], p + s * d, u), u)[0]) for s in (0.25, 0.35, 0.45, 0.55))
        # Side seams run down from the armpits, so the front of a chest is what lies before those, not before its widest points. The trunk of
        # somebody with a bust or a belly stands mostly before the arms.
        p, d = self.joint("LeftArm"), self.joint("LeftForeArm") - self.joint("LeftArm")
        part = self.held("LeftArm", "LeftForeArm", exact=True) > 0.5
        arm = slice_at(x, self.tris[part[self.tris].all(1)], p + 0.3 * d, d / np.linalg.norm(d))[:, 2]
        pit = m["pit"] = float(arm.min() + arm.max()) / 2
        path = self.girth(m["chest_y"])[2]
        step, mid = np.linalg.norm(np.diff(np.vstack([path, path[:1]]), axis=0), axis=1), (path + np.roll(path, -1, 0)) / 2
        m["chest_fore"] = float(step[mid[:, 2] > pit].sum())
        # Round the root of the arm: through the armpit and over the tip of the shoulder.
        side = x[trunk & (x[:, 0] > 0) & (abs(x[:, 1] - m["armpit_y"] + 0.004) < 0.006), 0].max()
        across, up = m["shoulder_x"] - side, m["shoulder_y"] - m["armpit_y"]
        n = np.array([up, -across, 0.0]) / np.hypot(across, up)
        root = slice_at(x, self.tris, np.array([side, m["armpit_y"], 0.0]), n)
        root = root[(root[:, 0] > 0) & (root[:, 1] > m["armpit_y"] - 0.012) & (root[:, 1] < m["shoulder_y"] + 0.03)]
        m["armhole"] = float(tape(root, n)[0])
        # For a close fit. A tape from the side of the neck over the fullest part of the chest, or over the shoulder blade, that hangs straight from there to the
        # height of the waist; the chest just under the bust; and the points of the hip bones, where a short top ends.
        k = np.flatnonzero((both > 0.03) & (both < 0.14) & (abs(x[:, 1] - m["chest_y"]) < 0.03) & trunk)
        k = k[np.argsort(-x[k, 2])[:24]]
        m["bust_x"], m["bust_y"] = float(both[k].mean()), float(x[k, 1].mean())
        ys = np.linspace(m["neck_side_y"], m["waist_y"], 45)
        start = float(x[np.argmin(np.hypot(both - m["neck_side_x"], x[:, 1] - m["neck_side_y"]) + 9 * ~ridge), 2])
        for name, way in (("front_down", 1), ("back_down", -1)):
            lane = trunk & (both > min(0.8 * m["bust_x"], 0.055)) & (both < 0.125) & (x[:, 2] * way > start * way)
            out = np.array([max((x[lane & (abs(x[:, 1] - y) < 0.006), 2] * way).max(initial=-9), start * way) for y in ys]) - start * way
            m[name] = float(np.hypot(np.diff(tape_down(ys, out)), np.diff(ys)).sum())
        m["under_bust"] = float(self.girth(m["chest_y"] - 0.045 * m["height"])[0])
        m["hipbone_y"] = float(self.joint("LeftUpLeg")[1] + 0.045 * m["height"])
        m["high_hip"] = float(max(self.girth(m["hipbone_y"] - d)[0] for d in (0.0, 0.02, 0.04)))
        m["arm_length"] = float(np.linalg.norm(self.joint("LeftForeArm") - self.joint("LeftArm")))
        m["thigh_length"] = float(np.linalg.norm(self.joint("LeftLeg") - self.joint("LeftUpLeg")))
        a, b, c = (x[self.tris[:, k]] for k in range(3))
        m["volume"] = float((np.cross(a, b) * c).sum() / 6)
        m["skin"] = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2)
        return m

    @cached_property
    def rounds(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """The trunk from the fullest part of the chest down to between hips and crotch, as pairs of heights and metres. `skin_`: along the body. `fall_`: along cloth
        held at the chest that hangs straight down past everything below. `_f` and `_b` are the ways round the front and the back between side seams that drop
        plumb from the armpits, `_z` and `_y` how far each reaches forwards and backwards. A cut lies between the two: nearer the skin, the closer its fit.
        `fore` is the way round the front of the body between its widest points, where the side seams of trousers run."""
        m = self.m if "pit" in self.m else self.measure()
        ys, ways = np.linspace(m["chest_y"], (m["hip_y"] + m["crotch_y"]) / 2, 49), np.arange(0, 2 * np.pi, np.pi / 72)
        way = np.stack([np.sin(ways), 0 * ways, np.cos(ways)])
        tapes = [self.girth(y) for y in ys]
        skin = np.array([(t[2] @ way).max(0) for t in tapes])
        out = {"fore": (ys, np.convolve(np.pad([t[1] for t in tapes], 3, "edge"), np.ones(7) / 7, "valid"))}
        for name, reach in (("skin", skin), ("fall", np.column_stack([tape_down(ys, r) for r in skin.T]))):
            slope = (np.roll(reach, -1, 1) - np.roll(reach, 1, 1)) / (2 * ways[1])
            x, z = reach * np.sin(ways) + slope * np.cos(ways), reach * np.cos(ways) - slope * np.sin(ways)  # the outline whose reach that is
            step = np.hypot(np.roll(x, -1, 1) - x, np.roll(z, -1, 1) - z)
            ahead = np.clip((z - m["pit"]) / np.where(abs(np.roll(z, -1, 1) - z) < 1e-9, 1e-9, z - np.roll(z, -1, 1)), 0, 1)  # the share of a step before the seam, on its way back
            front = np.where((z > m["pit"]) & (np.roll(z, -1, 1) > m["pit"]), 1.0, np.where(z > m["pit"], ahead, np.where(np.roll(z, -1, 1) > m["pit"], 1 - ahead, 0.0)))
            out |= {name + "_f": (ys, (step * front).sum(1)), name + "_b": (ys, (step * (1 - front)).sum(1)), name + "_z": (ys, reach[:, 0]), name + "_y": (ys, reach[:, len(ways) // 2])}
        return out

    def fat(self) -> float:
        """Mean thickness of the fat under the skin, in metres, from the waist, the height and the volume.

        Body fat after Woolcott and Bergman 2018 (relative fat mass), halfway between their figures for men and women,
        because the sculpt does not say which it is. Four fifths of it lies under the skin.
        """
        m = self.m or self.measure()
        share = np.clip(0.70 - 0.20 * m["height"] / self.girth((m["waist_y"] + m["hip_y"]) / 2 + 0.03)[0], 0.08, 0.5)
        return float(share * m["volume"] * 1010 * 0.8 / 900 / m["skin"])

    def softness(self, width: float) -> np.ndarray:
        """Metres each skin point gives for a pascal under a band this wide."""
        t = self.fat() * (1.45 + 0.45 * np.clip(self.n[:, 2], -1, 1))  # thicker on the belly than on the back
        # Between ribs and hip bone there is only muscle behind the fat, and that gives as well.
        m = self.m
        belly = np.clip((self.x[:, 1] - (m["hip_y"] + 0.05)) / 0.05, 0, 1) * np.clip((m["chest_y"] - 0.05 - self.x[:, 1]) / 0.05, 0, 1)
        t = t + 0.014 * belly * np.clip(0.4 + 0.6 * self.n[:, 2], 0, 1)
        return t * width / (t + width) / SKIN_E

    def slim(self, share: float = 0.42) -> np.ndarray:
        """From each skin point part of the way to its bone: a thinner figure of the same pose, to sew around."""
        rig, to = self.rig, np.zeros_like(self.x)
        ends = {}
        for i, p in enumerate(rig.parent):
            if p >= 0 and LIMB.fullmatch(rig.names[i]):
                ends.setdefault(int(p), i)
        for name, end in (("Hips", "Spine"), ("Spine", "Spine1"), ("Spine1", "Spine2"), ("Spine2", "Neck"), ("Neck", "Head"), ("LeftShoulder", "LeftArm"), ("RightShoulder", "RightArm")):
            ends[rig.names.index(name)] = rig.names.index(end)
        for k in range(4):
            for j in np.unique(self.limb[:, k]):
                m = (self.limb[:, k] == j) & (self.weight[:, k] > 0)
                a = rig.pivot[j]
                d = rig.pivot[ends[j]] - a if j in ends else np.array([0, 1e-3, 0])
                t = np.clip((self.x[m] - a) @ d / (d @ d), 0, 1)
                to[m] += self.weight[m, k][:, None] * (a + t[:, None] * d)
        return (to / self.weight.sum(1, keepdims=True) - self.x) * share

    def nearest(self, bits: int):
        ids = np.flatnonzero(self.mask & bits)
        tree = cKDTree(self.x[ids])
        return lambda p: ids[tree.query(p)[1]]
