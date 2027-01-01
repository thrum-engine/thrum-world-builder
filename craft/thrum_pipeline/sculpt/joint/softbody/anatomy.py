"""How much fat and muscle lie between each skin point and its bone, and which muscle runs there in which direction.

Written once in limb coordinates (how far along, how far round) and scaled by what each body itself measures, so no
character is set by hand. Marked where a number is published, measured on the body, or a guess:

    P  published. Fat by region: Storchle 2018 (216 sites, 10 men, CC BY). Fat by site, sex and BMI and muscle thickness:
       PMC11869708 (6,270 ultrasound images). Overall fatness from height and waist: Woolcott and Bergman 2018.
    M  measured on this body: volume, waist, hips, limb radii, joint centres.
    G  a guess from anatomy texts, to be replaced when better data turns up.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import splu

from .subject import ARM, LEG, SIDES, Subject, areas, around, cut, girth, normals, topology, unit

SKIN = 0.0018  # thickness of the skin itself, metres (P: 1.2 to 2.3 mm over most of the body)

# Fat under the skin in millimetres at BMI 22: men, women; and which group it grows with. The abdomen, thigh, triceps, chest and hip
# are P; the rest are P by region for men, with women's from the same ratio as the nearest measured site (G).
FAT = {
    ("torso", 0.22, 14): (12.3, 17.5, "trunk"), ("torso", 0.22, 70): (10.0, 13.0, "trunk"), ("torso", 0.10, 95): (9.0, 14.0, "trunk"),
    ("torso", 0.02, 25): (9.0, 14.0, "trunk"), ("torso", 0.50, 10): (6.5, 9.0, "trunk"), ("torso", 0.70, 30): (5.0, 9.0, "chest"),
    ("torso", 0.92, 30): (3.5, 6.0, "chest"), ("torso", 0.55, 90): (5.5, 8.5, "trunk"), ("torso", 0.72, 140): (6.0, 9.0, "chest"),
    ("torso", 0.50, 160): (5.5, 9.0, "chest"), ("torso", 0.22, 165): (7.5, 13.0, "trunk"), ("torso", 0.95, 170): (4.0, 5.5, "chest"),
    ("torso", 0.02, 140): (16.0, 27.0, "seat"), ("torso", 0.10, 165): (11.0, 18.0, "seat"), ("thigh", 0.02, 150): (16.0, 28.0, "seat"),
    ("thigh", 0.05, 90): (8.0, 20.0, "limb"), ("thigh", 0.30, 90): (7.0, 19.0, "limb"), ("thigh", 0.50, 0): (6.3, 15.5, "limb"),
    ("thigh", 0.50, 180): (7.0, 14.5, "limb"), ("thigh", 0.30, -90): (8.5, 18.0, "limb"), ("thigh", 0.75, -90): (6.0, 13.0, "limb"),
    ("thigh", 0.90, 0): (3.5, 7.0, "limb"), ("thigh", 1.00, 0): (2.0, 3.5, "end"), ("thigh", 0.98, 180): (5.0, 8.0, "limb"),
    ("thigh", 1.00, -90): (4.0, 8.0, "limb"), ("shank", 1.10, 0): (2.0, 3.0, "end"), ("shank", 1.30, 180): (4.0, 8.0, "limb"),
    ("shank", 1.35, -120): (4.5, 8.5, "limb"), ("shank", 1.40, -40): (2.0, 3.5, "end"), ("shank", 1.40, 60): (3.0, 5.5, "limb"),
    ("shank", 1.75, 180): (2.5, 4.5, "limb"), ("shank", 1.95, 90): (1.2, 1.8, "end"), ("shank", 1.95, -90): (1.2, 1.8, "end"),
    ("arm", 0.50, 180): (5.5, 14.5, "limb"), ("arm", 0.50, 0): (2.5, 6.5, "limb"), ("arm", 0.20, 90): (4.5, 9.5, "limb"),
    ("arm", 0.40, -90): (4.0, 9.0, "limb"), ("arm", 0.98, 180): (1.5, 2.5, "end"), ("arm", 0.98, 0): (2.5, 4.5, "limb"),
    ("fore", 1.30, 0): (2.0, 4.5, "limb"), ("fore", 1.30, 90): (2.2, 5.0, "limb"), ("fore", 1.30, 180): (1.8, 3.5, "limb"),
    ("fore", 1.90, 0): (1.2, 2.0, "end"), ("fore", 1.90, 180): (1.0, 1.6, "end"),
}
GROWTH = {  # factor at BMI 22, 27.5, 33: men, women (P for trunk, chest and limb; G for seat and end)
    "trunk": ((1, 1.80, 3.25), (1, 1.74, 2.57)), "chest": ((1, 2.03, 3.50), (1, 1.74, 2.40)), "limb": ((1, 1.43, 2.24), (1, 1.34, 1.53)),
    "seat": ((1, 1.45, 2.10), (1, 1.35, 1.70)), "end": ((1, 1.15, 1.40), (1, 1.15, 1.35)),
}

# Muscles of the left side: paths of (part, place along, degrees round from the front toward the outside), width in millimetres,
# the stretch of the path that is belly rather than tendon, and what it does. G, from anatomy texts.
MUSCLES = {
    "Quadriceps": ([[("thigh", 0.10, 12), ("thigh", 0.5, 5), ("thigh", 0.92, 0), ("shank", 1.08, 0)], [("thigh", 0.12, 70), ("thigh", 0.5, 55), ("thigh", 0.92, 32), ("shank", 1.08, 0)], [("thigh", 0.40, -40), ("thigh", 0.72, -48), ("thigh", 0.95, -32), ("shank", 1.08, 0)]], 34, (0.05, 0.76)),
    "Hamstrings": ([[("thigh", 0.25, 165), ("thigh", 0.5, 155), ("thigh", 0.97, 128), ("shank", 1.07, 112)], [("thigh", 0.25, 188), ("thigh", 0.5, 202), ("thigh", 0.97, 230), ("shank", 1.07, 250)]], 32, (0.06, 0.74)),
    "Adductors": ([[("thigh", 0.02, -75), ("thigh", 0.30, -88), ("thigh", 0.62, -80)]], 36, (0.02, 0.9)),
    "Calf": ([[("thigh", 0.97, 205), ("shank", 1.20, 218), ("shank", 1.45, 200), ("shank", 1.92, 180)], [("thigh", 0.97, 155), ("shank", 1.20, 142), ("shank", 1.42, 158), ("shank", 1.92, 180)]], 28, (0.04, 0.62)),
    "Shin": ([[("shank", 1.08, 38), ("shank", 1.4, 32), ("shank", 1.85, 8)]], 18, (0.02, 0.62)),
    "Gluteus": ([[("torso", 0.18, 150), ("thigh", 0.00, 132), ("thigh", 0.20, 102)], [("torso", 0.11, 166), ("thigh", 0.04, 160), ("thigh", 0.24, 128)], [("torso", 0.02, 174), ("thigh", 0.13, 182), ("thigh", 0.27, 155)]], 34, (0.04, 0.88)),
    "HipSide": ([[("torso", 0.17, 100), ("torso", 0.08, 95), ("thigh", 0.04, 90)]], 34, (0.05, 0.85)),
    "Biceps": ([[("arm", 0.10, 12), ("arm", 0.5, 0), ("arm", 0.88, 0), ("fore", 1.10, -5)]], 24, (0.14, 0.80)),
    "Triceps": ([[("arm", 0.08, 160), ("arm", 0.45, 172), ("arm", 0.95, 180)], [("arm", 0.10, -150), ("arm", 0.45, -155), ("arm", 0.95, 180)]], 25, (0.06, 0.72)),
    "Deltoid": ([[("arm", -0.12, 70), ("arm", 0.12, 88), ("arm", 0.44, 88)], [("arm", -0.02, 10), ("arm", 0.15, 45), ("arm", 0.44, 82)], [("arm", -0.02, 165), ("arm", 0.15, 135), ("arm", 0.44, 95)]], 26, (0.08, 0.86)),
    "Flexors": ([[("arm", 0.97, -78), ("fore", 1.25, -45), ("fore", 1.6, -15), ("fore", 1.95, 0)]], 20, (0.05, 0.62)),
    "Extensors": ([[("arm", 0.90, 62), ("fore", 1.15, 80), ("fore", 1.5, 130), ("fore", 1.95, 178)]], 20, (0.05, 0.62)),
    "Pectoral": ([[("torso", 0.92, 14), ("torso", 0.93, 42), ("arm", 0.16, 25)], [("torso", 0.80, 9), ("torso", 0.84, 38), ("arm", 0.18, 20)], [("torso", 0.68, 12), ("torso", 0.74, 40), ("arm", 0.20, 10)]], 30, (0.03, 0.80)),
    "Back": ([[("torso", 0.28, 152), ("torso", 0.52, 128), ("torso", 0.74, 108), ("arm", 0.14, -110)], [("torso", 0.55, 160), ("torso", 0.72, 135), ("arm", 0.14, -120)]], 40, (0.10, 0.90)),
    "Trapezius": ([[("torso", 0.72, 176), ("torso", 0.90, 158), ("arm", -0.16, 120)], [("neck", 0.55, 160), ("torso", 1.00, 135), ("arm", -0.16, 80)]], 32, (0.06, 0.90)),
    "Abdominals": ([[("torso", 0.00, 8), ("torso", 0.30, 11), ("torso", 0.60, 13)]], 34, (0.05, 0.95)),
    "Obliques": ([[("torso", 0.14, 62), ("torso", 0.33, 75), ("torso", 0.56, 88)]], 42, (0.08, 0.95)),
    "Spinal": ([[("torso", 0.04, 170), ("torso", 0.40, 167), ("torso", 0.85, 170)]], 28, (0.02, 0.98)),
    "NeckSide": ([[("neck", 0.95, 105), ("neck", 0.5, 62), ("neck", 0.0, 18)]], 14, (0.05, 0.90)),
}
KINDS = tuple(MUSCLES)


def ramp(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def band(x: np.ndarray, a: float, b: float, soft: float) -> np.ndarray:
    return ramp(a - soft, a + soft, x) * ramp(b + soft, b - soft, x)


def turn(a: np.ndarray, b: float) -> np.ndarray:
    """Difference of two angles in degrees, -180 to 180."""
    return (a - b + 180) % 360 - 180


@dataclass
class Place:
    """Where each skin point sits on one part of the body."""

    share: np.ndarray  # how much of the point belongs to this part
    s: np.ndarray  # along
    a: np.ndarray  # degrees round: 0 front, 90 outside, 180 back, -90 inside
    r: np.ndarray  # distance from the part's middle line
    out: np.ndarray  # unit direction away from that line


class Chart:
    """Limb and trunk coordinates of a body in its own rest pose."""

    def __init__(self, sub: Subject) -> None:
        self.sub, self.top = sub, topology()
        top, x, J = self.top, sub.x, sub.pivot
        self.n = normals(x, np.asarray(top.skin.tris_t[top.skin.tris_t[:, 3] > 0, :3]))
        self.J = {n: J[i] for n, i in top.at.items()}
        T = {n: top.pivot[i] for n, i in top.at.items()}
        turns = {n: (around(top, x, i) or (np.eye(3),))[0] for n, i in top.at.items() if top.parent[i] >= 0 and not n.startswith("Eye") and n != "Jaw"}
        self.front, self.hinge = {}, {}
        for side, sign in zip(SIDES, (1, -1)):
            # Which way is forward at each limb joint: known on the average body, carried over by the skin round the joint.
            z = np.array([0, 0, 1.0])
            toe = unit((T[side + "ToeBase"] - T[side + "Foot"]) * [1, 0, 1])
            knee = unit(0.5 * z + 0.5 * toe)
            r = unit(T[side + "HandIndex1"] - T[side + "HandPinky1"])
            d = unit(T[side + "HandMiddle1"] - T[side + "Hand"])
            palm = -sign * unit(np.cross(r, d))  # little finger to index, across the fingers' own way
            for n, f in ((side + "Arm", z), (side + "ForeArm", z), (side + "Hand", palm), (side + "UpLeg", z), (side + "Leg", knee), (side + "Foot", toe)):
                self.front[n] = turns[n] @ f
        self.parts = {}
        for side in SIDES:
            self.parts[side, "arm"] = self._limb(side, ARM)
            self.parts[side, "leg"] = self._limb(side, LEG)
        self.parts["torso"] = self._trunk()
        self.parts["neck"] = self._neck()
        for side in SIDES:
            self.parts[side, "hand"] = self._digits(side)

    def _limb(self, side: str, chain) -> Place:
        x, J, w = self.sub.x, self.J, self.sub.w
        a, b, c = (J[side + k] for k in chain)
        i = [self.top.at[side + k] for k in chain]
        share = w[:, i[0]] + w[:, i[1]]
        from .subject import along

        s = along(x, a, b, c)
        u = np.where((s < 1)[:, None], unit(b - a), unit(c - b))
        q = np.where((s < 1)[:, None], a + s[:, None] * (b - a), b + (s - 1)[:, None] * (c - b))
        # The forward direction turns smoothly from joint to joint, as the forearm's bones do.
        f0, f1, f2 = (self.front[side + k] for k in chain)
        t = s[:, None]
        f = np.where(t < 1, f0 * (1 - np.clip(t, 0, 1)) + f1 * np.clip(t, 0, 1), f1 * np.clip(2 - t, 0, 1) + f2 * np.clip(t - 1, 0, 1))
        f = unit(f - (f * u).sum(1, keepdims=True) * u)
        side_ = np.cross(f, u) * (1 if side == "Left" else -1)
        d = x - q
        d = d - (d * u).sum(1, keepdims=True) * u * ((s > 0.02) & (s < 1.98))[:, None]
        return Place(share, s, np.degrees(np.arctan2((d * side_).sum(1), (d * f).sum(1))), np.linalg.norm(d, axis=1), unit(d))

    def _trunk(self) -> Place:
        x, J, top = self.sub.x, self.J, self.top
        share = self.sub.w[:, [top.at[k] for k in ("Hips", "Spine", "Spine1", "Spine2", "LeftShoulder", "RightShoulder")]].sum(1)
        lo, hi = (J["LeftUpLeg"][1] + J["RightUpLeg"][1]) / 2, J["Neck"][1]
        h = (x[:, 1] - lo) / (hi - lo)
        # Middle line: halfway from front to back along the mid-plane, so a belly or a hollow back does not skew the angles.
        mid = (abs(x[:, 0]) < 0.03) & (share > 0.6)
        g = np.linspace(-0.1, 1.05, 24)
        zf = np.array([np.max(x[mid & (abs(h - k) < 0.05), 2], initial=-1) for k in g])
        zb = np.array([np.min(x[mid & (abs(h - k) < 0.05), 2], initial=1) for k in g])
        ok = zf > zb
        z = np.interp(h, g[ok], (0.42 * zf + 0.58 * zb)[ok])
        d = np.stack([x[:, 0], np.zeros(len(x)), x[:, 2] - z], 1)
        self.span = h
        return Place(share, h, np.degrees(np.arctan2(abs(d[:, 0]), d[:, 2])), np.linalg.norm(d, axis=1), unit(d))

    def _neck(self) -> Place:
        x, J, top = self.sub.x, self.J, self.top
        share = self.sub.w[:, top.at["Neck"]]
        a, b = J["Neck"], J["Head"]
        u = unit(b - a)
        s = (x - a) @ u / np.linalg.norm(b - a)
        d = x - a - np.clip(s, 0, 1)[:, None] * (b - a)
        d = d - (d @ u)[:, None] * u
        return Place(share, s, np.degrees(np.arctan2(abs(d[:, 0]), d[:, 2])), np.linalg.norm(d, axis=1), unit(d))

    def _digits(self, side: str) -> Place:
        """Fingers and palm: distance from the nearest finger bone; `a` is 0 on the palm side and 180 on the back."""
        x, J, top = self.sub.x, self.J, self.top
        names = [n for n in top.names if n.startswith(side + "Hand") and n != side + "Hand"]
        share = self.sub.w[:, [top.at[n] for n in names]].sum(1) + self.sub.w[:, top.at[side + "Hand"]]
        seg = [(J[side + "Hand"], J[f"{side}Hand{f}1"]) for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")]
        seg += [(J[n], J[n[:-1] + str(int(n[-1]) + 1)]) for n in names if n[-1] in "123" and n[:-1] + str(int(n[-1]) + 1) in J]
        best, q = np.full(len(x), 9.0), np.zeros_like(x)
        for a, b in seg:
            t = np.clip((x - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1.12)[:, None]
            p = a + t * (b - a)
            d = np.linalg.norm(x - p, axis=1)
            q = np.where((d < best)[:, None], p, q)
            best = np.minimum(best, d)
        f = self.front[side + "Hand"]
        d = x - q
        return Place(share, np.zeros(len(x)), np.degrees(np.arccos(np.clip(unit(d) @ f, -1, 1))), best, unit(d))

    def limb(self, part: str, side: str) -> Place:
        return self.parts[side, "arm" if part in ("arm", "fore") else "leg"] if part in ("arm", "fore", "thigh", "shank") else self.parts[part]

    def find(self, part: str, side: str, s: float, a: float) -> int:
        """The skin point nearest a place on a part."""
        p = self.limb(part, side)
        own = p.share > 0.35
        if part in ("torso", "neck"):
            own &= (self.sub.x[:, 0] > 0) == (side == "Left")
        size = np.median(p.r[own])
        long = {"arm": 0.26, "fore": 0.26, "thigh": 0.42, "shank": 0.40, "torso": 0.50, "neck": 0.10}[part]
        cost = ((p.s - s) * long) ** 2 + (np.radians(turn(p.a, a)) * size) ** 2 + 1e-4 * (1 - p.share)
        return int(np.argmin(np.where(own, cost, 9)))


def measure(ch: Chart) -> dict:
    """What the sculpt says about its own build."""
    top, x = ch.top, ch.sub.x
    a, b, c = (x[top.tris[:, k]] for k in range(3))
    litres = 1000 * float((a * np.cross(b, c)).sum() / 6)
    p = ch.parts["torso"]
    t = top.tris[(p.share[top.tris] > 0.5).all(1)]
    up = np.array([0, 1.0, 0])
    lo, hi = (ch.J["LeftUpLeg"][1] + ch.J["RightUpLeg"][1]) / 2, ch.J["Neck"][1]
    around_ = lambda h: girth(cut(x, t, up * (lo + h * (hi - lo)), up))
    waist = min(around_(h) for h in np.linspace(0.22, 0.45, 12))
    level = around_(0.26)  # top of the hip bone, where the published waist is taken
    legs = top.tris[(((p.share + ch.parts["Left", "leg"].share + ch.parts["Right", "leg"].share)[top.tris]) > 0.7).all(1)]
    hips = max(hull_girth(cut(x, legs, up * (lo + h * (hi - lo)), up)) for h in np.linspace(-0.14, 0.12, 9))
    tall = float(np.ptp(x[:, 1]))
    kg = litres * 0.985
    ratio = waist / hips
    woman = float(ramp(0.95, 0.80, np.array(ratio)))  # the pattern of fat follows waist over hip, whoever the person is
    fat = float(np.clip(64 - 20 * tall / level + 12 * woman, 6, 55)) / 100
    return dict(tall=tall, litres=litres, kg=kg, bmi=kg / tall**2, waist=waist, waist_at_hip_bone=level, hips=hips, waist_over_hips=ratio, womanly=woman, fat=fat)


def hull_girth(seg: np.ndarray) -> float:
    from scipy.spatial import ConvexHull

    q = seg.reshape(-1, 3)[:, [0, 2]]
    return float(ConvexHull(q).area)


def spread(top, x: np.ndarray, where: np.ndarray, value: np.ndarray, hold: float = 1e3) -> np.ndarray:
    """The smoothest field over the skin that takes these values at these points."""
    i, j = top.edges.T
    k = 1 / np.maximum(np.linalg.norm(x[i] - x[j], axis=1), 5e-4)
    n = len(x)
    A = sparse.csr_matrix((np.r_[-k, -k], (np.r_[i, j], np.r_[j, i])), (n, n))
    d = -np.asarray(A.sum(1)).ravel()
    m = np.zeros(n)
    m[where] = hold * d[where]
    rhs = np.zeros(n)
    rhs[where] = m[where] * value
    return splu((A + sparse.diags(d + m + 1e-6 * d)).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(rhs)


def fat_map(ch: Chart, size: dict) -> tuple[np.ndarray, dict]:
    """Millimetres of fat under each skin point, before mounds are measured."""
    top, x = ch.top, ch.sub.x
    where, value = [], []
    g = size["womanly"]
    for (part, s, a), (man, woman, kind) in FAT.items():
        grow = [np.interp(size["bmi"], (17, 22, 27.5, 33, 40), (0.6, *GROWTH[kind][k], GROWTH[kind][k][2] * 1.25)) for k in (0, 1)]
        for side in SIDES:
            where.append(ch.find(part, side, s, a))
            value.append((1 - g) * man * grow[0] + g * woman * grow[1])
    head = top.carried("Head", "Jaw", "EyeLeft", "EyeRight") > 0.9
    gr = top.skin.groups
    cheek = np.maximum(np.maximum(gr["left_cheek_region"], gr["right_cheek_region"]), np.maximum(gr["left_parotid_region"], gr["right_parotid_region"]))
    k = 1 + 0.25 * np.clip((size["bmi"] - 22) / 5, -1, 2.5)
    for i in np.flatnonzero(head)[::7]:
        where.append(i)
        value.append(k * (1.5 + 5.0 * float(cheek[i])))
    for side in SIDES:
        for i in np.flatnonzero(top.carried(side + "Hand") > 0.9)[::11]:
            where.append(i)
            value.append(1.0 + 2.5 * float(ramp(60, 20, ch.parts[side, "hand"].a[i])))
        for i in np.flatnonzero(top.carried(side + "Foot", side + "ToeBase") > 0.95)[::9]:
            where.append(i)
            value.append(1.0 + 8.0 * float(ramp(-0.5, -0.9, ch.n[i, 1])))
    where, first = np.unique(np.array(where), return_index=True)
    f = np.maximum(spread(top, x, where, np.array(value)[first]), 0.5) / 1000
    # Scale the pattern so it adds up to the fat this body carries under its skin.
    share = 0.84 - 0.06 * (1 - g)  # of all fat, the part under the skin rather than round the organs (P: 80 to 90 percent)
    want = share * size["fat"] * size["kg"] / 0.92 / 1000
    have = float((f * areas(x, top.tris)).sum())
    return f, dict(litres_wanted=1000 * want, litres_by_site=1000 * have, scale=want / have)


def smooth(top, f: np.ndarray, times: int, keep: float = 0.5) -> np.ndarray:
    k = np.asarray(top.neighbours.sum(1)).ravel()
    k = k if f.ndim == 1 else k[:, None]
    for _ in range(times):
        f = keep * f + (1 - keep) * (top.neighbours @ f) / k
    return f


def prisms(top, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Signed volume of the three tetrahedra between each skin triangle of `x` and its copy in `y` beneath, (t, 3)."""
    t = np.sort(top.tris, 1)
    flip = np.where(((top.tris[:, 0] < top.tris[:, 1]).astype(int) + (top.tris[:, 1] < top.tris[:, 2]) + (top.tris[:, 2] < top.tris[:, 0])) == 2, 1.0, -1.0)
    a, b, c = t.T
    det = lambda p, q, r, s: np.einsum("ij,ij->i", np.cross(q - p, r - p), s - p) / 6
    return -flip[:, None] * np.stack([det(x[a], x[b], x[c], y[c]), det(x[a], x[b], y[c], y[b]), det(x[a], y[b], y[c], y[a])], 1)


def untangle(top, x: np.ndarray, d: np.ndarray, deep: np.ndarray, fat: np.ndarray, rounds: int = 60):
    """Shorten and even out columns until no wedge of flesh between them is turned inside out."""
    for k in range(rounds):
        f, b = x + d * fat[:, None], x + d * deep[:, None]
        bad = ((prisms(top, x, f) <= 1e-13).any(1) | (prisms(top, f, b) <= 1e-13).any(1))
        if not bad.any():
            break
        spot = np.zeros(len(x))
        spot[top.tris[bad]] = 1
        spot = np.clip(1.6 * smooth(top, spot, 2), 0, 1)
        d = unit(d * (1 - 0.6 * spot[:, None]) + 0.6 * spot[:, None] * smooth(top, d, 2, 0.2))
        shrink = 1 - 0.12 * spot
        deep, fat = deep * shrink, fat * shrink
        deep = np.maximum(deep, 0.0028)
        fat = np.clip(fat, 0.0014, deep - 0.0012)
    return d, deep, fat


def _directions(ch: Chart) -> np.ndarray:
    """Inward direction at each point: toward the limb's or trunk's middle line, smoothed so neighbours never cross."""
    top, x = ch.top, ch.sub.x
    d = np.zeros_like(x)
    for key, p in ch.parts.items():
        k = p.share
        if key == "torso":
            k = k * ramp(1.0, 0.86, p.s)  # the top of the shoulders faces up, not out
        d -= (k * np.clip(p.r / 0.012, 0, 1))[:, None] * (0.75 * p.out + 0.25 * ch.n if key == "torso" else p.out)
    rest = np.clip(1 - np.linalg.norm(d, axis=1), 0, 1)
    d = unit(d - rest[:, None] * ch.n)
    A = top.neighbours
    k = np.asarray(A.sum(1)).ravel()[:, None]
    for _ in range(6):
        d = unit(0.5 * d + 0.5 * (A @ d) / k)
        d = unit(d - np.minimum(0, -(d * ch.n).sum(1) - 0.35)[:, None] * -ch.n)  # never less than 20 degrees into the body
    return d


def _bone(ch: Chart, size: dict, fat: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance to bone wanted at each point and how sure we are of it. Bone sizes scale with height (P: joint breadths)."""
    x, H = ch.sub.x, size["tall"]
    slim = 1 - 0.09 * size["womanly"]
    want, sure, bony_ = np.zeros(len(x)), np.zeros(len(x)), np.zeros(len(x))

    def rule(depth_, weight, bare: float = 0.0):
        """`bare`: how plainly the bone lies there with nothing but skin and a little fat over it."""
        nonlocal want, sure, bony_
        weight = np.maximum(weight, 0)
        want, sure = want + weight * depth_, sure + weight
        if bare:
            bony_ = np.maximum(bony_, np.clip(weight / bare, 0, 1))

    for side in SIDES:
        p = ch.parts[side, "leg"]
        s, a, r, k = p.s, p.a, p.r, np.clip(p.share, 0, 1)
        flare = ramp(0.80, 0.98, s) * ramp(1.18, 1.03, s)
        ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
        # The thigh bone bows forward of the line from hip to knee. Its place is set by the muscle in front of it (P: 32.5 mm women,
        # 38.9 mm men), in proportion to how deep this thigh is from front to back.
        bow = np.zeros(len(x))
        for c in np.linspace(0.15, 0.85, 15):
            near_ = (abs(s - c) < 0.05) & (k > 0.8)
            front, back = r[near_ & (abs(a) < 20)], r[near_ & (abs(turn(a, 180)) < 20)]
            if len(front) and len(back):
                full = np.median(front) + np.median(back)
                meat = (0.0325 + 0.0064 * (1 - size["womanly"])) * full / 0.160
                bow += np.exp(-(((s - c) / 0.05) ** 2)) * np.clip(np.median(front) - np.median(fat[near_ & (abs(a) < 20)]) - meat - 0.0085 * H, 0, 0.045)
        bow /= 1.7725  # the bumps overlap to a constant
        thigh = H * slim * (0.0085 + flare * (0.0135 * abs(sa) + 0.0085 * abs(ca)) + 0.012 * ramp(0.16, 0.0, s) * np.maximum(sa, 0)) + bow * ca * band(s, 0.08, 0.92, 0.08)
        # Shin bone lies forward and inside, just under the skin; the calf hangs behind it.
        shin = H * slim * (0.0080 + 0.0065 * np.maximum(ca, 0) + 0.004 * np.maximum(-sa, 0) + 0.010 * ramp(1.80, 1.96, s) * abs(sa))
        radius = np.where(s < 1, thigh, shin * (1 - flare) + thigh * flare)
        rule(np.maximum(r - radius, fat + SKIN + 0.002), k * band(s, -0.02, 2.0, 0.05))
        bony = 6 * k * np.maximum.reduce([
            band(s, 0.94, 1.06, 0.03) * band(a, -48, 48, 14), band(s, 1.05, 1.16, 0.03) * band(a, -30, 25, 12),  # kneecap and the bump below it
            0.8 * band(s, 0.93, 1.03, 0.03) * np.maximum(band(a, 70, 115, 15), band(a, -115, -70, 15)),  # sides of the knee
            band(s, 1.12, 1.93, 0.05) * band(a, -68, -8, 12),  # inner face of the shin
            band(s, 1.88, 2.02, 0.03) * np.maximum(band(a, 65, 125, 15), band(a, -125, -65, 15)),  # ankle bones
        ])
        rule(fat + SKIN + 0.0025, bony, 6)
        rule(fat + SKIN + 0.008, 5 * k * band(s, 1.72, 2.05, 0.06) * (abs(turn(a, 180)) < 28))  # heel cord
        rule(fat + SKIN + 0.014, 1.5 * k * band(s, -0.02, 0.09, 0.03) * band(a, 65, 115, 18))  # bump at the side of the hip
        p = ch.parts[side, "arm"]
        s, a, r, k = p.s, p.a, p.r, np.clip(p.share, 0, 1)
        ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
        head = ramp(0.16, 0.02, s)
        flare = ramp(0.82, 0.98, s) * ramp(1.12, 1.02, s)
        upper = H * slim * (0.0066 + 0.0075 * head + flare * (0.0115 * abs(sa) + 0.001))
        lower = H * slim * (0.0052 + 0.0068 * abs(sa) + 0.0045 * ramp(1.72, 1.97, s) * abs(sa) + 0.002 * ramp(1.8, 2, s))
        radius = np.where(s < 1, upper, lower * (1 - flare) + upper * flare)
        rule(np.maximum(r - radius, fat + SKIN + 0.002), k * band(s, 0.02, 2.0, 0.05))
        rule(fat + SKIN + 0.002, 6 * k * np.maximum.reduce([
            band(s, 0.95, 1.07, 0.03) * (abs(turn(a, 180)) < 32), 0.8 * band(s, 0.93, 1.02, 0.02) * band(a, -112, -72, 14),  # point and inner side of the elbow
            0.7 * band(s, 1.08, 1.9, 0.04) * (abs(turn(a, -160)) < 12), 0.8 * band(s, 1.88, 2.02, 0.03) * (abs(turn(a, -140)) < 35),  # edge of the forearm, wrist knob
        ]), 6)
        rule(fat + SKIN + 0.005, 4 * k * band(s, 1.86, 2.05, 0.04) * (abs(turn(a, 180)) < 60))
        p = ch.parts[side, "hand"]
        back = ramp(75, 125, p.a)
        finger = np.clip(topology().carried(*[f"{side}Hand{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for i in (2, 3, 4)]) * 1.2, 0, 1)
        soft = (1 - finger) * (0.011 - 0.0065 * back) + finger * p.r * (0.62 - 0.27 * back)
        rule(soft * H / 1.7, 5 * p.share)
    p = ch.parts["torso"]
    h, a, k = p.s, p.a, p.share
    bump = lambda c, u, e, v: np.exp(-(((h - c) / u) ** 2) - (((a - e) / v) ** 2))
    thick = 1 + 0.1 * (1 - size["womanly"])
    rule(fat + SKIN + 0.004, 3 * k * band(h, 0.62, 0.99, 0.03) * ramp(11, 5, a), 3)  # breastbone
    rule(fat + SKIN + 0.010 * thick, 1.5 * k * band(h, 0.38, 0.49, 0.04) * ramp(42, 25, a))  # front of the lower ribs, clear of the breast
    rule(fat + SKIN + 0.011 * thick, 2.5 * k * band(h, 0.48, 0.80, 0.05) * band(a, 72, 112, 14))  # ribs at the side
    rule(fat + SKIN + 0.013 * thick, 1.0 * k * band(h, 0.88, 0.97, 0.03) * band(a, 15, 50, 10))  # above the breast
    rule(fat + SKIN + 0.006, 3 * k * band(h, 0.02, 1.0, 0.04) * ramp(170, 176, a))  # spine and the bone below it
    rule(fat + SKIN + 0.032 * thick, 1.5 * k * band(h, 0.16, 0.48, 0.05) * band(a, 146, 166, 7))  # beside the lower spine
    rule(fat + SKIN + 0.018 * thick, 1.2 * k * band(h, 0.52, 0.95, 0.05) * band(a, 125, 166, 12))  # over the shoulder blade
    rule(fat + SKIN + 0.007, 3 * k * bump(0.20, 0.035, 92, 32))  # top of the hip bone
    rule(fat + SKIN + 0.006, 2 * k * bump(0.14, 0.03, 52, 12))  # its front corner
    rule(fat + SKIN + 0.010, 2 * k * bump(-0.03, 0.04, 6, 12))  # front of the pelvis
    # Collar bone and the point of the shoulder.
    for side, sign in zip(SIDES, (1, -1)):
        J = ch.J
        tip = J[side + "Arm"] + np.array([0.004 * sign, 0.030, -0.004]) * H / 1.7
        root = np.array([0.022 * sign, 0.0, 0.0]) + J["Neck"] * [0, 1, 0] + [0, -0.020 * H / 1.7, 0]
        i = np.flatnonzero((abs(x[:, 0] - root[0]) < 0.02) & (abs(x[:, 1] - root[1]) < 0.03) & (x[:, 2] > J["Neck"][2]) & (k > 0.4))
        root[2] = x[i, 2].max() if len(i) else J["Neck"][2] + 0.05
        t = np.clip((x - root) @ (tip - root) / ((tip - root) @ (tip - root)), 0, 1)[:, None]
        away = x - root - t * (tip - root)
        off = np.linalg.norm(away - np.minimum(0, 0) * away, axis=1)
        line = np.exp(-((np.maximum(0, off - 0.012) / 0.012) ** 2)) * (ch.n[:, 1] > 0.15)
        rule(fat + SKIN + 0.003, 3 * line * (k + ch.parts[side, "arm"].share), 3)
        knob = np.exp(-((np.linalg.norm(x - tip, axis=1) - 0.012).clip(0) / 0.016) ** 2) * ramp(0.2, 0.6, ch.n[:, 1])
        rule(fat + SKIN + 0.004, 4 * knob, 4)
    p = ch.parts["neck"]
    rule(np.maximum(p.r - H * 0.0165, fat + 0.006), 1.5 * p.share * band(p.s, 0.0, 0.9, 0.1))
    rule(fat + SKIN + 0.007, 2 * p.share * band(p.s, 0.1, 0.8, 0.1) * ramp(22, 10, p.a))  # windpipe
    top, gr = ch.top, ch.top.skin.groups
    head = top.carried("Head", "Jaw", "EyeLeft", "EyeRight")
    g = lambda *n: np.clip(sum(gr[k] for k in n), 0, 1)
    face = 0.0045 + 0.0135 * g("left_cheek_region", "right_cheek_region") + 0.009 * g("left_parotid_region", "right_parotid_region") + 0.006 * g("upper_lip_region", "lower_lip_region") + 0.005 * g("chin_region") + 0.004 * g("left_infraorbital_region", "right_infraorbital_region", "left_zygomatic_region", "right_zygomatic_region") + 0.002 * g("nose_region")
    rule(face * H / 1.7, 5 * ramp(0.6, 1.0, head))
    for side in SIDES:
        foot = top.carried(side + "Foot", side + "ToeBase")
        low = ramp(-0.35, -0.8, ch.n[:, 1])
        heel = ramp(0.0, -0.03, (x - ch.J[side + "Foot"]) @ self_dir(ch, side))
        toe = ramp(0.3, 0.8, top.carried(side + "ToeBase"))
        rule((0.0055 + low * (0.0075 + 0.0055 * heel) - 0.0015 * toe) * H / 1.7, 5 * ramp(0.35, 0.8, foot))
    return want / np.maximum(sure, 1e-9), sure, bony_


def self_dir(ch: Chart, side: str) -> np.ndarray:
    return unit((ch.J[side + "ToeBase"] - ch.J[side + "Foot"]) * [1, 0, 1])


@dataclass
class Layers:
    """Per skin point: inward direction, millimetres of each layer (held in metres), and the muscles beneath."""

    inward: np.ndarray
    fat: np.ndarray
    muscle: np.ndarray
    kind: np.ndarray  # (n, 2) muscle index, or -1
    pull: np.ndarray  # (n, 2) how much of that muscle's belly lies here, 0 to 1
    grain: np.ndarray  # (n, 3) direction the fibres run
    lines: list  # (kind, side, points (k, 3)) at mid-muscle depth
    gut: np.ndarray  # 0 to 1, soft organs rather than bone underneath
    size: dict
    bony: np.ndarray  # 0 to 1, bone just under the skin
    carry: np.ndarray | None = None  # which joints carry each point, worked out in bake.py

    @property
    def deep(self) -> np.ndarray:
        return self.fat + self.muscle


def layers(sub: Subject) -> tuple[Chart, Layers]:
    top, ch = topology(), Chart(sub)
    size = measure(ch)
    fat, tally = fat_map(ch, size)
    d = _directions(ch)
    want, sure, bony = _bone(ch, size, fat, d)
    # Under a breast, a belly or a seat nothing is known, so the wall beneath is the smoothest one that meets the bone around it.
    n = len(sub.x)
    i, j = top.edges.T
    e = np.maximum(np.linalg.norm(sub.x[i] - sub.x[j], axis=1), 1e-3)
    A = sparse.csr_matrix((np.r_[1 / e, 1 / e], (np.r_[i, j], np.r_[j, i])), (n, n))
    k = np.asarray(A.sum(1)).ravel()
    L = sparse.diags(1 / k) @ A - sparse.identity(n)
    size_ = np.asarray(sparse.csr_matrix((np.r_[e, e], (np.r_[i, j], np.r_[j, i])), (n, n)).sum(1)).ravel() / np.asarray(top.neighbours.sum(1)).ravel()
    L = sparse.diags((0.010 / size_) ** 2) @ L  # curvature per area, whatever the spacing
    LL = (L.T @ L).tocsr()
    D = [sparse.diags(d[:, c]) for c in range(3)]
    W = 0.02 * sure + 1e-5
    S = sum(D[c] @ LL @ D[c] for c in range(3)) + sparse.diags(W)
    rhs = W * want - sum(D[c] @ (LL @ sub.x[:, c]) for c in range(3))
    deep = splu(S.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(rhs)
    trunk = ch.parts["torso"]
    gut = trunk.share * band(trunk.s, 0.0, 0.50, 0.05) * ramp(125, 100, trunk.a)
    side_ = np.maximum(ch.parts["Left", "leg"].share * (ch.parts["Left", "leg"].s < 0.3), ch.parts["Right", "leg"].share * (ch.parts["Right", "leg"].s < 0.3))
    back_leg = np.where(sub.x[:, 0] > 0, abs(turn(ch.parts["Left", "leg"].a, 180)), abs(turn(ch.parts["Right", "leg"].a, 180)))
    seat_ = np.clip(trunk.share * band(trunk.s, -0.05, 0.16, 0.04) * band(trunk.a, 120, 172, 10) + side_ * ramp(75, 45, back_leg), 0, 1)
    cap = np.full(n, 0.2)  # thickest the muscle can be; what is left of a mound is fat or gland
    man = 1 - size["womanly"]
    front = trunk.share * ramp(70, 55, trunk.a) * band(trunk.s, 0.55, 0.90, 0.04)
    cap = cap * (1 - front) + front * (0.017 + 0.011 * man)  # P: chest muscle 27.5 mm in men
    belly = trunk.share * ramp(120, 100, trunk.a) * band(trunk.s, -0.05, 0.52, 0.04)
    cap = cap * (1 - belly) + belly * (0.0139 + 0.0032 * man)  # P: 13.9 mm women, 17.1 mm men
    cap = cap * (1 - seat_) + seat_ * (0.056 + 0.012 * man)  # G: the three seat muscles together at their thickest
    least = np.maximum.reduce([0.0015 + 0 * cap, belly * (0.0139 + 0.0032 * man), 0.75 * front * cap * band(trunk.a, 16, 52, 6), 0.45 * seat_ * cap])
    least, cap = smooth(top, least, 6), smooth(top, np.minimum(cap, 0.1), 6)
    # Mounds hold fat of their own, so the thickness elsewhere is whatever is left to make up this body's total.
    a_ = areas(sub.x, top.tris)
    lowest, k = SKIN + 0.0015, 1.0
    fat_map_ = fat
    for _ in range(12):
        f = np.maximum(fat * k, lowest)
        deep_ = np.clip(np.maximum(deep, f + least), 0, 0.13)
        f = np.maximum(f, deep_ - np.maximum(cap, 0.002))
        k = float(np.clip(k * (tally["litres_wanted"] / (1000 * float((f * a_).sum()))) ** 0.8, 0.6, 1.6))
    fat, deep = smooth(top, f, 5), smooth(top, deep_, 5)
    # Smoothing must not pad the places where bone lies bare.
    thin = np.minimum(fat, np.maximum(smooth(top, fat * 0 + fat_map_ * k, 1), lowest))
    fat = fat * (1 - bony) + thin * bony
    deep = deep * (1 - bony) + np.minimum(deep, thin + 0.0022) * bony
    fat = np.clip(fat, lowest, deep - 0.0015)
    d, deep, fat = untangle(top, sub.x, d, deep, fat)
    muscle = deep - fat
    tally |= dict(scale=k, litres_by_site=1000 * float((f * a_).sum()))
    lay = Layers(d, fat, muscle, np.full((n, 2), -1), np.zeros((n, 2)), np.zeros((n, 3)), [], gut, size | tally, bony)
    _muscles(ch, lay)
    return ch, lay


def _muscles(ch: Chart, lay: Layers) -> None:
    x, H = ch.sub.x, lay.size["tall"]
    middle = x + lay.inward * (lay.fat + 0.5 * lay.muscle)[:, None]
    n = len(x)
    best, grain = np.zeros((n, len(KINDS))), np.zeros((n, len(KINDS), 3))
    for k, (name, (paths, width, belly)) in enumerate(MUSCLES.items()):
        width = width / 1000 * H / 1.7
        if name in ("Pectoral", "Back", "Trapezius", "Abdominals", "Obliques", "Spinal"):  # a broader trunk has broader muscles
            t = ch.parts["torso"]
            width *= np.clip(np.median(t.r[(t.share > 0.9) & (t.s > 0.4)]) / 0.115, 0.85, 1.5)
        for side in SIDES:
            mine = (x[:, 0] > -0.004) if side == "Left" else (x[:, 0] < 0.004)
            total, way = np.zeros(n), np.zeros((n, 3))
            for path in paths:
                at = [ch.find(part, side, s, a) for part, s, a in path]
                p = curve(middle[at])
                lay.lines.append((k, side, p))
                c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
                dist, q = cKDTree(p).query(middle)
                t = np.gradient(p, axis=0)
                f = c[q] / c[-1]
                w = np.exp(-((dist / width) ** 2)) * ramp(belly[0] - 0.06, belly[0] + 0.12, f) * ramp(belly[1] + 0.12, belly[1] - 0.10, f)
                total = np.maximum(total, w)
                way += w[:, None] * unit(t)[q]
            limb = {"Quadriceps": "leg", "Hamstrings": "leg", "Adductors": "leg", "Calf": "leg", "Shin": "leg", "Biceps": "arm", "Triceps": "arm", "Flexors": "arm", "Extensors": "arm"}.get(name)
            own = np.clip(1.5 * ch.parts[side, limb].share, 0, 1) if limb else mine
            total = total * own * ramp(0.002, 0.008, lay.muscle)
            better = total > best[:, k]
            best[:, k] = np.where(better, total, best[:, k])
            grain[better, k] = way[better]
    order = np.argsort(-best, 1)[:, :2]
    lay.pull = np.take_along_axis(best, order, 1)
    lay.pull /= np.maximum(1, lay.pull.sum(1, keepdims=True))
    lay.kind = np.where(lay.pull > 0.03, order, -1)
    lay.pull[lay.kind < 0] = 0
    lay.grain = unit(grain[np.arange(n), order[:, 0]])
    lay.grain[lay.kind[:, 0] < 0] = 0


def curve(p: np.ndarray, m: int = 48) -> np.ndarray:
    """Smooth curve through these points, evenly spaced."""
    from scipy.interpolate import PchipInterpolator

    if len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("A muscle path needs two distinct finite attachments")
    # Adjacent charts overlap at a joint. Both landmarks may correctly
    # select the same vertex. This is one knot on the length axis. Keep
    # later returns to that vertex, which do have distinct arc lengths.
    c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if c[-1] == 0:
        raise ValueError("A muscle path has no measurable length")
    keep = np.r_[True, np.diff(c) > 0]
    return PchipInterpolator(c[keep], p[keep])(np.linspace(0, c[-1], m))
