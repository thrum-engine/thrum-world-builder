"""Crowns with the anatomy of human teeth: 28 of them, each out of a few numbers that a picture can tell.

A crown stands in axes of its own, in millimetres: x along the row (away from the midline), y towards the lip, t from the biting edge towards the root. Seen from the
front it is an outline: a biting edge or a cusp (`edge_line`), two corners, two sides that run from the contact point to the neck (`half_width`), and the line of the gum
(`gum_line`). Behind that outline the surface bulges out to the lip and to the tongue by the profiles of its kind (`FORMS`). Each number of `NAMES` changes one thing
that a dentist would name, has the value of the average adult at 0 (or 1) and says how far people differ from it, so that a fit (`mouth_teeth`) stays within what people have.

Where the numbers come from:
- Length, width and depth of each crown and its neck: Nelson and Ash, Wheeler's Dental Anatomy, Physiology and Occlusion, table 1-1.
- Width to height of the upper front teeth, and how far people differ: Magne, Gallucci and Belser, J Prosthet Dent 89 (2003), 453; Orozco-Varo and others, Med Oral
  Patol Oral Cir Bucal 20 (2015), e692. Both in the review https://pmc.ncbi.nlm.nih.gov/articles/PMC10814795/ (women: 8.6 by 10.1, 6.7 by 8.5 and 7.7 by 9.7 mm).
- Lower middle teeth 9.0 mm high in women, .45 either way: https://pmc.ncbi.nlm.nih.gov/articles/PMC7718042/.
- Gum between two teeth reaches over 42% (43% on the outer side) of the height of a crown: https://pubmed.ncbi.nlm.nih.gov/19639059/. Its highest point lies 1 mm
  outside the middle of a middle front tooth, .4 of a side one, on the middle of a canine: Chu and others, J Esthet Restor Dent 21 (2009), 113.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.interpolate import PchipInterpolator

ROWS = {"upper": (17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27), "lower": (47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37)}  # from the person's right to the left
ALL = ROWS["upper"] + ROWS["lower"]


@dataclass(frozen=True)
class Form:
    """What makes a kind of tooth. Lengths in millimetres; profiles are shares of `deep`, at the shares `AT` of the way from the edge to the neck."""

    tall: float  # edge or cusp to the neck on the lip side
    wide: float
    deep: float
    neck: tuple[float, float]  # half width at the gum against half width at the contact: towards the middle, away from it
    contact: tuple[float, float]  # how far down from the edge the two contacts lie, as a share of `tall`
    corner: tuple[float, float]  # how far the rounding of each corner reaches along the edge, as a share of half the width
    lip: tuple[float, ...]
    tongue: tuple[float, ...]
    flat: tuple[float, float]  # exponent of the lip side of a section, at the edge and at the neck; 2 is round
    peak: tuple[float, float] = (0.0, 0.0)  # slope of a cusp's two edges
    tip: float = 0.0  # where the cusp stands, as a share of half the width
    lobes: float = 0.0  # depth of the two shallow furrows down the face, or height of the ridge of a canine (negative)
    zenith: float = 0.0  # where the gum line is highest, as a share of half the width
    cusps: tuple[tuple[float, float], ...] = ()  # further cusps on the lip side: place along the row, drop
    back: tuple[tuple[float, float], ...] = ()  # cusps on the tongue side: place, drop
    pit: float = 0.0  # how deep the middle of the chewing face lies under the highest cusp
    rim: float = 0.0  # how deep its two rims to the neighbours lie
    flat_back: float = 2.0  # the exponent of the tongue side
    reach: float = 1.0  # how far the gum comes down beside it, against a front tooth


AT = (0.0, 0.03, 0.10, 0.25, 0.45, 0.65, 0.85, 1.0, 1.25)
FORMS: dict[tuple[str, int], Form] = {
    ("upper", 1): Form(10.3, 8.6, 7.0, (0.83, 0.80), (0.20, 0.30), (0.34, 0.52), (0.115, 0.145, 0.195, 0.290, 0.392, 0.462, 0.497, 0.490, 0.45), (-0.035, -0.055, -0.085, -0.125, -0.185, -0.300, -0.450, -0.495, -0.47), (3.1, 2.2), lobes=0.10, zenith=0.18),
    ("upper", 2): Form(9.0, 6.7, 6.1, (0.80, 0.76), (0.26, 0.40), (0.44, 0.72), (0.110, 0.142, 0.195, 0.295, 0.398, 0.468, 0.500, 0.490, 0.45), (-0.040, -0.060, -0.090, -0.135, -0.200, -0.320, -0.460, -0.500, -0.47), (2.7, 2.1), lobes=0.05, zenith=0.10),
    ("upper", 3): Form(10.0, 7.7, 8.0, (0.79, 0.74), (0.36, 0.46), (0.42, 0.50), (0.085, 0.125, 0.195, 0.315, 0.422, 0.483, 0.500, 0.480, 0.44), (-0.060, -0.085, -0.125, -0.190, -0.290, -0.410, -0.495, -0.500, -0.47), (2.2, 2.0), peak=(0.50, 0.62), tip=-0.08, lobes=-0.20, zenith=0.03),
    ("upper", 4): Form(8.5, 7.0, 9.0, (0.80, 0.77), (0.42, 0.46), (0.40, 0.42), (0.285, 0.325, 0.380, 0.440, 0.482, 0.500, 0.490, 0.465, 0.42), (-0.270, -0.310, -0.360, -0.420, -0.470, -0.498, -0.500, -0.480, -0.44), (2.3, 2.1), peak=(0.66, 0.60), tip=0.05, lobes=-0.13, back=((-0.05, 1.0),), pit=2.1, rim=1.35, flat_back=2.2, reach=0.92),
    ("upper", 5): Form(8.0, 6.7, 9.0, (0.81, 0.78), (0.42, 0.46), (0.42, 0.44), (0.285, 0.325, 0.380, 0.440, 0.482, 0.500, 0.490, 0.465, 0.42), (-0.275, -0.315, -0.365, -0.425, -0.475, -0.499, -0.500, -0.480, -0.44), (2.3, 2.1), peak=(0.56, 0.56), tip=-0.05, lobes=-0.10, back=((-0.05, 0.3),), pit=1.8, rim=1.15, flat_back=2.2, reach=0.90),
    ("upper", 6): Form(7.5, 10.2, 11.0, (0.80, 0.80), (0.38, 0.44), (0.30, 0.30), (0.300, 0.330, 0.375, 0.430, 0.475, 0.498, 0.500, 0.480, 0.45), (-0.310, -0.345, -0.390, -0.440, -0.480, -0.500, -0.490, -0.470, -0.44), (3.2, 2.7), peak=(0.70, 0.70), cusps=((-0.44, 0.15), (0.48, 0.45)), back=((-0.30, 0.0), (0.55, 1.1)), pit=2.0, rim=1.1, flat_back=3.0, reach=0.78),
    ("upper", 7): Form(7.0, 9.2, 11.0, (0.79, 0.77), (0.38, 0.44), (0.32, 0.34), (0.300, 0.330, 0.375, 0.430, 0.475, 0.498, 0.500, 0.480, 0.45), (-0.310, -0.345, -0.390, -0.440, -0.480, -0.500, -0.490, -0.470, -0.44), (3.0, 2.6), peak=(0.70, 0.70), cusps=((-0.42, 0.15), (0.48, 0.70)), back=((-0.25, 0.1), (0.55, 1.5)), pit=1.9, rim=1.0, flat_back=2.7, reach=0.78),
    ("lower", 1): Form(9.0, 5.3, 5.9, (0.70, 0.70), (0.14, 0.15), (0.26, 0.30), (0.085, 0.108, 0.150, 0.230, 0.333, 0.422, 0.487, 0.492, 0.46), (-0.055, -0.080, -0.115, -0.165, -0.240, -0.360, -0.475, -0.508, -0.48), (2.7, 2.1), lobes=0.03),
    ("lower", 2): Form(9.2, 5.8, 6.3, (0.71, 0.70), (0.14, 0.18), (0.27, 0.36), (0.085, 0.108, 0.150, 0.230, 0.333, 0.422, 0.487, 0.492, 0.46), (-0.055, -0.080, -0.115, -0.165, -0.240, -0.360, -0.475, -0.508, -0.48), (2.7, 2.1), lobes=0.03, tip=0.0),
    ("lower", 3): Form(10.6, 6.9, 7.6, (0.80, 0.74), (0.26, 0.40), (0.40, 0.52), (0.075, 0.108, 0.170, 0.280, 0.392, 0.466, 0.500, 0.490, 0.45), (-0.060, -0.085, -0.120, -0.180, -0.270, -0.390, -0.485, -0.500, -0.47), (2.3, 2.0), peak=(0.40, 0.58), tip=-0.12, lobes=-0.16),
    ("lower", 4): Form(8.5, 7.0, 7.7, (0.77, 0.74), (0.40, 0.43), (0.42, 0.46), (0.130, 0.190, 0.275, 0.385, 0.465, 0.500, 0.495, 0.465, 0.42), (-0.330, -0.365, -0.410, -0.455, -0.485, -0.500, -0.485, -0.460, -0.42), (2.2, 2.1), peak=(0.62, 0.64), tip=-0.05, lobes=-0.12, back=((-0.05, 2.2),), pit=2.3, rim=1.5, flat_back=2.1, reach=0.90),
    ("lower", 5): Form(8.0, 7.1, 8.2, (0.79, 0.77), (0.38, 0.42), (0.40, 0.42), (0.190, 0.240, 0.310, 0.400, 0.470, 0.500, 0.495, 0.465, 0.42), (-0.320, -0.355, -0.400, -0.450, -0.485, -0.500, -0.485, -0.460, -0.42), (2.3, 2.1), peak=(0.52, 0.55), tip=-0.05, lobes=-0.08, back=((-0.30, 0.7), (0.50, 1.2)), pit=1.8, rim=1.15, flat_back=2.4, reach=0.88),
    ("lower", 6): Form(7.5, 11.2, 10.4, (0.82, 0.80), (0.32, 0.38), (0.26, 0.28), (0.210, 0.255, 0.325, 0.415, 0.480, 0.500, 0.500, 0.480, 0.45), (-0.330, -0.365, -0.410, -0.460, -0.490, -0.500, -0.480, -0.455, -0.42), (3.4, 2.9), peak=(0.62, 0.62), cusps=((-0.55, 0.2), (0.08, 0.35), (0.68, 0.8)), back=((-0.45, 0.0), (0.42, 0.15)), pit=1.9, rim=1.0, flat_back=3.2, reach=0.76),
    ("lower", 7): Form(7.0, 10.6, 10.0, (0.80, 0.78), (0.32, 0.38), (0.28, 0.32), (0.210, 0.255, 0.325, 0.415, 0.480, 0.500, 0.500, 0.480, 0.45), (-0.330, -0.365, -0.410, -0.460, -0.490, -0.500, -0.480, -0.455, -0.42), (3.3, 2.8), peak=(0.64, 0.64), cusps=((-0.45, 0.2), (0.48, 0.35)), back=((-0.45, 0.0), (0.45, 0.15)), pit=1.8, rim=1.0, flat_back=3.2, reach=0.76),
}

# What may differ from person to person: name, how far people lie from the average (one standard deviation), what it is.
NUMBERS = (
    ("x", 1.0, "place, millimetres"), ("y", 1.0, ""), ("z", 1.0, ""),
    ("lean", 6.0, "degrees: the crown's top towards the lip"), ("turn", 6.0, "about its own long axis"), ("tilt", 5.0, "in the row"),
    ("wide", 0.07, "logarithm of the width against the average"), ("tall", 0.09, "of the height out of the gum"), ("deep", 0.06, "of the depth"),
    ("contact_in", 0.05, "share of the height: contact towards the middle"), ("contact_out", 0.06, "away from it"),
    ("corner_in", 0.10, "share of half the width: rounding of the corner"), ("corner_out", 0.12, ""),
    ("neck_in", 0.05, "half width at the gum line's height"), ("neck_out", 0.05, ""), ("side_in", 0.03, "bulge of the side between contact and neck"), ("side_out", 0.03, ""),
    ("slope", 0.03, "of the biting edge"), ("arc", 0.03, "how far it is bent"), ("peak", 0.20, "how pointed a cusp is, against the average"), ("tip", 0.08, "where it stands"),
    ("zenith", 0.10, "where the gum line is highest"), ("point_in", 0.06, "share of the height that the gum between the teeth covers, inside"), ("point_out", 0.06, "outside"), ("scallop", 0.30, "how round the gum line is"),
    ("bow", 0.15, "how strongly the face is bent from edge to neck, against the average"), ("round", 0.20, "and from side to side"),
)  # fmt: skip
NAMES = tuple(n for n, _, _ in NUMBERS)
SPREAD = np.array([s for _, s, _ in NUMBERS])
AXES = {n: i for i, n in enumerate(NAMES)}
POINT = {"upper": (0.42, 0.43), "lower": (0.40, 0.41)}  # share of a crown's height that the gum covers beside it


def kind(k: int) -> tuple[str, int]:
    return ("upper" if k < 30 else "lower", k % 10)


def side(k: int) -> int:
    """1 on the person's left, where x grows away from the midline."""
    return 1 if k // 10 in (2, 3) else -1


def superellipse(c: np.ndarray, n) -> np.ndarray:
    return np.maximum(1e-9, 1 - np.minimum(abs(c), 1.0) ** n) ** (1 / n)


def columns(form: Form, front: int, back: int) -> tuple[np.ndarray, np.ndarray]:
    """Places round a crown: share of the half width (-1 towards the middle of the mouth, 1 away from it) and which side, 1 the lip's. Evenly spaced along the
    outline of a section half way up. Begins at the inner end, runs along the lip side to the outer end and back along the tongue side."""
    out = []
    for count, deep, n in ((front, 0.30 * form.deep, 2.6), (back, 0.36 * form.deep, 2.0)):
        a = np.linspace(0, np.pi, 721)
        c = -np.sign(np.cos(a)) * abs(np.cos(a)) ** (2 / n)
        y = superellipse(c, n) * deep
        s = np.r_[0, np.cumsum(np.hypot(np.diff(c) * form.wide / 2, np.diff(y)))]
        out.append(np.interp(np.linspace(0, s[-1], count), s, c))
    return np.r_[out[0], out[1][::-1][1:-1]], np.r_[np.ones(front), -np.ones(back - 2)]


class Crown:
    """One tooth from its numbers. `v` follows NAMES; `front` and `back` are the points round its lip side and its tongue side."""

    WALL = np.array([0.0, 0.025, 0.065, 0.125, 0.21, 0.31, 0.42, 0.54, 0.66, 0.77, 0.87, 0.95, 1.0])  # rings from the edge to the gum line, as shares of the way
    UNDER = (0.35, 1.0)  # millimetres that the crown goes on under the gum
    ROUND = 0.32  # millimetres: how round the biting edge of a front tooth is

    def __init__(self, k: int, front: int = 17, back: int = 13, wall: np.ndarray | None = None) -> None:
        self.k, self.form, self.row = k, FORMS[kind(k)], kind(k)[0]
        self.c, self.lipward = columns(self.form, front, back)
        self.front, self.back, self.round_ = front, back, len(self.c)
        self.wall = self.WALL if wall is None else wall
        self.chews = bool(self.form.back)
        self.profile = tuple(PchipInterpolator(AT, v) for v in (self.form.lip, self.form.tongue))
        self.faces, self.ring_of = self._net()
        if side(k) * (1 if self.row == "upper" else -1) > 0:
            self.faces = self.faces[:, ::-1]

    # ---- the outline, as numbers along x and t
    def _own(self, v: np.ndarray) -> dict:
        f, g = self.form, dict(zip(NAMES, v))
        W, H = f.wide / 2 * np.exp(g["wide"]), f.tall * 0.95 * np.exp(g["tall"])
        contact = [np.clip(f.contact[i] + g[n], 0.08, 0.7) * H for i, n in enumerate(("contact_in", "contact_out"))]
        corner = [np.clip(f.corner[i] + g[n], 0.08, 1.0) * W for i, n in enumerate(("corner_in", "corner_out"))]
        return {"g": g, "W": W, "H": H, "D": f.deep * np.exp(g["deep"]), "contact": contact, "corner": corner, "neck": (f.neck[0] + g["neck_in"], f.neck[1] + g["neck_out"]), "bulge": (g["side_in"], g["side_out"]), "tip": (f.tip + g["tip"]) * W}

    def half_width(self, o: dict, t: np.ndarray, outer: np.ndarray) -> np.ndarray:
        """From the crown's middle to its side, at height t; `outer`: on the side away from the middle of the mouth."""
        out = np.zeros(np.broadcast(t, outer).shape)
        for i, m in enumerate((~outer, outer)):
            u = np.clip((t - o["contact"][i]) / (o["H"] - o["contact"][i]), 0, 1.6)
            low = (1 - o["neck"][i]) * np.where(u < 1, u**1.75, 1 + 1.1 * (u - 1) - 0.4 * (u - 1) ** 2)
            out = np.where(m, o["W"] * (1 - low + 4 * o["bulge"][i] * np.clip(u, 0, 1) * (1 - np.clip(u, 0, 1))), out)
        return out

    def edge_line(self, o: dict, x: np.ndarray) -> np.ndarray:
        """Height of the biting edge or of the cusps on the lip side, at x: 0 at the highest point, growing towards the root, down to the contact points at both ends."""
        g, f, W = o["g"], self.form, o["W"]
        soft = lambda d, r: np.sqrt(d * d + r * r) - r
        if f.cusps:
            peaks = [drop + (s := f.peak[0] * np.exp(g["peak"])) * soft(x - (at + g["tip"]) * W, 0.9) for at, drop in f.cusps]
            base = -0.35 * np.log(sum(np.exp(-p / 0.35) for p in peaks))
            base = base - min(d for _, d in f.cusps)
        elif f.peak[0]:
            d = x - o["tip"]
            base = np.where(d < 0, f.peak[0], f.peak[1]) * np.exp(g["peak"]) * soft(d, 0.75)
        else:
            base = (0.018 + g["arc"]) * W * (x / W) ** 2 * 2
        base = base + g["slope"] * x
        if self.chews:  # over the rim to the neighbour
            return -0.25 * np.log(np.exp(-base / 0.25) + np.exp(-f.rim / 0.25))
        for i, s in enumerate((-1, 1)):
            a, tc = o["corner"][i], o["contact"][i]
            u = np.clip((s * x - (W - a)) / a, 0, 1)
            at = base * (1 - u) + base * u  # the slope goes on into the corner and is overtaken by it
            base = np.where(u > 0, at + np.maximum(0.0, tc - at) * (1 - superellipse(u, 2.3)), base)
        return base

    def chewing(self, o: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """How deep under the highest cusp the chewing face lies, over its plan: round cusps, ridges running from each down to the middle, furrows where two slopes meet, a pit
        inside either rim. Slopes of 25 to 30 degrees, as unworn cusps of young adults have."""
        g, f, W, D = o["g"], self.form, o["W"], o["D"]
        round_ = lambda d, r: np.sqrt(d * d + r * r) - r
        least = lambda k, *a: -k * np.log(sum(np.exp(-np.minimum(v, 40 * k) / k) for v in a))
        s, across = np.exp(g["peak"]), 0.62
        yl, yb = (f.lip[0] - 0.045) * D, (f.tongue[0] + 0.045) * D
        lip = f.cusps or ((o["tip"] / W - g["tip"], 0.0),)
        far = lambda at, y0, drop: drop + np.sqrt((f.peak[1] * s * (x - at * W)) ** 2 + (across * (y - y0)) ** 2 + 0.30) - 0.55
        cusps = [far(a + g["tip"], yl, d) for a, d in lip] + [far(a, yb, d) for a, d in f.back]
        rim = f.rim + 0.55 * round_(np.maximum(0, 0.80 * W - abs(x)), 0.4)
        out = least(0.16, *cusps, rim)
        base = min(d for _, d in lip)
        out = out - base
        return out - 0.30 * np.logaddexp(0, (out - f.pit) / 0.30)  # no deeper than the pit

    def gum_line(self, o: dict, c: np.ndarray, lipward: np.ndarray) -> np.ndarray:
        """Height of the gum's edge round the crown."""
        g, H = o["g"], o["H"]
        z = np.clip((self.form.zenith + g["zenith"]), -0.6, 0.6)
        u = np.where(c < z, (c - z) / (1 + z), (c - z) / (1 - z))
        p = np.array(POINT[self.row]) * self.form.reach
        reach = np.where(c < z, p[0] + g["point_in"], p[1] + g["point_out"]) * H
        n = 1.9 * np.exp(g["scallop"])
        lip = H - reach * (1 - superellipse(u, n))
        # On the tongue side the gum stands a little lower on the tooth and is less scalloped.
        ends = np.where(c < 0, H - (p[0] + g["point_in"]) * H * (1 - superellipse(np.array((-1 - z) / (1 + z)), n)), H - (p[1] + g["point_out"]) * H)
        high = H * (0.93 if not self.chews else 0.90)
        tongue = high - (high - ends) * (1 - superellipse(c, 1.9))
        return np.where(lipward > 0, lip, tongue)

    # ---- the surface
    def points(self, v: np.ndarray, own: bool = False) -> np.ndarray:
        """All points in millimetres, ring after ring from under the gum up to the edge; then the chewing face. In the mouth's axes unless `own`."""
        f, o, c, lipward = self.form, self._own(v), self.c, self.lipward
        g, W, H, D, outer = o["g"], o["W"], o["H"], o["D"], c > 0
        x0 = c * W
        top = self.edge_line(o, x0)
        ridge = top.copy()
        if self.chews:  # the wall ends where the chewing face is at that place
            at0 = self._ring(o, np.zeros(len(c)), np.zeros(len(c)), x0)
            ridge = self.chewing(o, at0[:, 0], at0[:, 1])
        gum = self.gum_line(o, c, lipward)
        start = 0.0 if self.chews else self.ROUND
        first = ridge + start
        heights = [gum + d for d in self.UNDER[::-1]] + [first + (gum - first) * s for s in self.wall[::-1]]
        rings = [self._ring(o, t, top if self.chews is False else ridge, x0) for t in heights]
        if not self.chews:  # a biting edge: round, a third of a millimetre
            mid = lambda t: self._ring(o, t, top, x0)
            r0 = rings[-1]
            m0 = np.stack([r0[:, 0], np.where(lipward > 0, r0[self._over, 1], r0[:, 1]) * 0.5 + np.where(lipward > 0, r0[:, 1], r0[self._over, 1]) * 0.5, r0[:, 2]], 1)
            for up, thin in ((0.30, 0.82), (0.05, 0.42)):
                q = m0 + (r0 - m0) * [1, thin, 1]
                q[:, 2] = top + self.ROUND * up
                rings.append(q)
            line = m0[: self.front].copy()
            line[:, 2] = top[: self.front]
            rings.append(line)
        else:
            r0 = rings[-1]
            line = np.stack([np.interp(c, [-1, 1], [-0.60, 0.60]) * W, np.full(len(c), (r0[self.front // 2, 1] + r0[self.front + (self.back - 2) // 2, 1]) / 2)], 1)
            for u in (0.14, 0.32, 0.54, 0.78, 1.0):
                q = r0.copy()
                q[:, :2] += (line - r0[:, :2]) * u
                q[:, 2] = self.chewing(o, q[:, 0], q[:, 1])
                rings.append(q if u < 1 else q[: self.front])
        p = np.vstack(rings)
        return p if own else self.place(v, p)

    def _ring(self, o: dict, t: np.ndarray, top: np.ndarray, x0: np.ndarray) -> np.ndarray:
        g, f, c, lipward, H, D = o["g"], self.form, self.c, self.lipward, o["H"], o["D"]
        x = c * self.half_width(o, t, c > 0)
        base = np.minimum(top, 0.55 * H)
        if self.chews:  # rounded over towards the neighbours
            x = x * (1 - 0.13 * (1 - np.clip((t - top) / 2.0, 0, 1)) ** 2.2)
        h = np.clip((t - base) / (H - base), 0, 1.25)
        lip, tongue = (p(h) for p in self.profile)
        bow = np.exp(g["bow"])
        chord = f.lip[0] + (f.lip[6] - f.lip[0]) * np.clip(h / 0.85, 0, 1)  # the straight line from edge to neck; `bow` scales what bulges past it
        lip = chord + (lip - chord) * np.where(h < 0.85, bow, 1.0)
        mid = tongue + (lip - tongue) * (0.52 if not self.chews else 0.55)
        n = f.flat[0] + (f.flat[1] - f.flat[0]) * np.clip(h, 0, 1)
        n = np.where(lipward > 0, 2 + (n - 2) * np.exp(-g["round"]), f.flat_back)
        s = superellipse(c, n)
        y = mid + np.where(lipward > 0, (lip - mid) * s, (tongue - mid) * s)
        y = y * D
        if f.lobes:  # shallow furrows down the face, or one ridge
            u, fade = c, np.clip(h / 0.12, 0, 1) * np.clip((0.95 - h) / 0.35, 0, 1)
            if f.lobes > 0:
                dent = np.exp(-(((u + 0.30) / 0.15) ** 2)) + 0.9 * np.exp(-(((u - 0.24) / 0.15) ** 2))
                y = y - np.where(lipward > 0, f.lobes * dent * fade, 0)
            else:
                ridge = np.exp(-(((u - o["tip"] / o["W"]) / 0.30) ** 2)) - 0.35
                y = y - np.where(lipward > 0, f.lobes * ridge * fade * (1 - abs(c) ** 4), 0)
        if len(f.cusps) + len(f.back) > 2:  # furrows between the cusps of a molar run on down its sides
            fade = np.clip(1 - h / 0.55, 0, 1) ** 0.8
            for cusps, m, sign in ((f.cusps or ((0, 0),), lipward > 0, 1), (f.back, lipward < 0, -1)):
                for (a, _), (b, _) in zip(cusps, cusps[1:]):
                    y = y - np.where(m, sign * 0.55 * np.exp(-(((c - (a + b) / 2) / 0.11) ** 2)) * fade, 0)
        if not self.chews:  # the hollow behind a front tooth, with a rim to either side
            hollow = np.exp(-(((h - 0.42) / 0.20) ** 2)) * (1 - np.minimum(1, abs(c) / 0.72) ** 3)
            y = y + np.where(lipward > 0, 0, 0.030 * D * hollow)
        return np.stack([x, y, np.broadcast_to(t, x.shape)], 1)

    def place(self, v: np.ndarray, p: np.ndarray) -> np.ndarray:
        """From the crown's own axes to the mouth's: x to the person's left, y up, z forward."""
        g = dict(zip(NAMES, v))
        s, up = side(self.k), 1 if self.row == "upper" else -1
        q = np.stack([p[:, 0] * s, p[:, 2] * up, p[:, 1]], 1)  # t runs to the root: up in the upper row
        a, b, r = np.radians([g["lean"], g["turn"], g["tilt"]])
        X = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) if up > 0 else np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)], [0, -np.sin(a), np.cos(a)]])
        Y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
        Z = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
        return q @ (Y @ X @ Z).T + [g["x"], g["y"], g["z"]]

    # ---- the net
    @cached_property
    def _over(self) -> np.ndarray:
        """For each place round the crown the one across from it, lip side against tongue side."""
        n, f = self.round_, self.front
        back = np.r_[np.arange(f, n)[::-1]]
        out = np.arange(n)
        cb, cf = self.c[back], self.c[:f]
        out[:f] = np.r_[0, back, f - 1][np.abs(np.r_[-1, cb, 1][None] - cf[:, None]).argmin(1)]
        out[f:] = np.abs(cf[None] - self.c[f:, None]).argmin(1)
        return out

    def _net(self) -> tuple[np.ndarray, np.ndarray]:
        n, f = self.round_, self.front
        walls = len(self.UNDER) + len(self.wall) + (2 if not self.chews else 4)  # rings of the edge or of the chewing face; its last one is the line
        i, j = np.meshgrid(np.arange(walls - 1), np.arange(n), indexing="ij")
        a, b = i * n + j, i * n + (j + 1) % n
        quads = [np.stack([a, b, b + n, a + n], -1).reshape(-1, 4)]
        # The last ring closes on a line: the lip side's points go straight to it, the tongue side's to the nearest.
        last, line = (walls - 1) * n, walls * n
        to = np.r_[np.arange(f), np.abs(self.c[:f][None] - self.c[f:, None]).argmin(1)]
        for j in range(n):
            here, a, b = last + j, to[j], to[(j + 1) % n]
            for m in range(a, b - 1) if b > a else range(a, b + 1, -1):  # points of the line that nobody across took: without them it would have slits
                quads.append(np.array([[here, line + m + (1 if b > a else -1), line + m, line + m]]))
            quads.append(np.array([[here, last + (j + 1) % n, line + b, line + (b - 1 if b > a else b + 1 if b < a else a)]]))
        ring = np.r_[np.repeat(np.arange(walls), n), np.full(f, walls)]
        return np.vstack(quads), ring

    @property
    def gum_ring(self) -> np.ndarray:
        """The points that lie on the gum line."""
        return len(self.UNDER) * self.round_ + np.arange(self.round_)


def triangles(q: np.ndarray) -> np.ndarray:
    t = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
