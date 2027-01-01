"""What supports the outside of a fitted body.

A reduced mechanical model, not an internal scan. The rest shell, joints,
bulk, projection and region borders are the subject's. Millimetre priors
and constitutive assumptions are documented in docs/tissue-response.md.
All lengths below are in metres except where a variable ends in _mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .anatomy import Chart, Layers, ramp, smooth
from .cords import cords
from .subject import SIDES


@dataclass
class Material:
    epidermis: np.ndarray
    dermis: np.ndarray
    fat: np.ndarray
    muscle: np.ndarray
    fascia: np.ndarray
    visceral: np.ndarray
    bone: np.ndarray
    retinacula: np.ndarray
    tendon: np.ndarray
    route: np.ndarray
    nasal: np.ndarray
    support: Nose

    @property
    def skin(self):
        return self.epidermis + self.dermis

    @property
    def depth(self):
        return self.skin + self.fat + self.muscle + self.fascia


def coat(ch: Chart) -> tuple[np.ndarray, np.ndarray]:
    """Two layers of skin. Region averages follow the changing size and
    orientation of the subject's limbs. The flexor and extensor surfaces
    turn with each forearm. No body-specific material IDs."""
    top = ch.top
    epi_mm = np.full(top.count, 0.12)
    total_mm = np.full(top.count, 1.5)

    def put(weight, outer, total):
        epi_mm[:] += weight * (outer - epi_mm)
        total_mm[:] += weight * (total - total_mm)

    p = ch.parts["torso"]
    back = ramp(75, 135, p.a)
    front = 1.68 + (1.94 - 1.68) * ramp(0.35, 0.6, p.s)
    put(p.share, 0.12, front + (2.92 - front) * back)
    for side in SIDES:
        arm, leg, hand = (ch.parts[side, k] for k in ("arm", "leg", "hand"))
        fore = ramp(0.86, 1.14, arm.s)
        ext = ramp(35, 145, np.abs(arm.a))
        upper = 1.056 + ext * (1.479 - 1.056)
        lower = 1.133 + ext * (1.344 - 1.133)
        put(arm.share, 0.14 - fore * 0.006, upper + (lower - upper) * fore)
        outside = ramp(-0.7, 0.7, np.sin(np.deg2rad(leg.a)))
        shin = 1.322 + outside * (1.378 - 1.322)
        thigh = 1.206 + 0.22 * ramp(145, 35, np.abs(leg.a))
        put(leg.share, 0.145, thigh + (shin - thigh) * ramp(0.85, 1.15, leg.s))
        palm = ramp(120, 45, np.abs(hand.a))
        sole = ramp(-0.2, -0.85, ch.n[:, 1])
        put(hand.share, 0.13 + palm * 0.28, 1.13 + palm * 0.56)
        put(top.carried(side + "Foot", side + "ToeBase"), 0.13 + sole * 0.38, 1.12 + sole * 0.82)
    gr = top.skin.groups
    for area, thickness in (("forehead", 1.35), ("temple", 1.39), ("zygomatic", 1.49),
                            ("cheek", 1.64), ("parotid", 1.64), ("orbital", 0.88),
                            ("chin", 1.67), ("nose", 1.40)):
        where = gr.get(area + "_region")
        if where is None:
            where = np.maximum(gr["left_" + area + "_region"], gr["right_" + area + "_region"])
        put(where, 0.116, thickness)
    return smooth(top, epi_mm, 3) / 1000, smooth(top, total_mm - epi_mm, 3) / 1000


def retain(ch: Chart, lay: Layers) -> np.ndarray:
    """Where the superficial fascia has short ties to deeper structures.
    Estimate contact bands from neighbouring regions on the shell. Do
    not pin a whole cheek or immobilise a joint with a rigid point."""
    top, g = ch.top, ch.top.skin.groups

    def region(key):
        both = np.maximum(g["left_" + key + "_region"], g["right_" + key + "_region"])
        return smooth(top, both.astype(float), 5)

    orbit, rim, cheek, arch, jaw = map(region, ("orbital", "infraorbital", "cheek", "zygomatic", "parotid"))
    chin = smooth(top, g["chin_region"].astype(float), 5)
    upper = np.maximum(rim, arch)
    # The orbital rim, malar attachments, masseteric border, and the
    # lower attachment of the perioral muscles ahead of the jowl.
    hold = np.maximum.reduce([orbit * upper, arch * cheek, jaw * cheek, chin * np.maximum(jaw, cheek)])
    hold = np.clip(4 * hold, 0, 1)
    torso = ch.parts["torso"]
    midline = ramp(10, 2, torso.a) * ramp(0.45, 0.69, torso.s)
    spine = ramp(165, 178, torso.a)
    hold = np.maximum(hold, torso.share * np.maximum(midline, spine))
    for side in SIDES:
        h = ch.parts[side, "hand"]
        foot = top.carried(side + "Foot", side + "ToeBase")
        # Fibrous septa on pressure-bearing skin, including the heel.
        hold = np.maximum(hold, h.share * ramp(100, 45, np.abs(h.a)))
        hold = np.maximum(hold, foot * ramp(-0.25, -0.75, ch.n[:, 1]))
        for limb in ("leg", "arm"):
            p = ch.parts[side, limb]
            collar = ramp(0.16, 0.025, np.abs(p.s - 1)) + ramp(0.11, 0.02, np.abs(p.s - 2))
            # Near the collateral ligaments the thin sides of a joint
            # slide less than the neighbouring belly of the muscle.
            hold = np.maximum(hold, p.share * collar * np.sin(np.deg2rad(p.a)) ** 2 * lay.bony)
    return smooth(top, np.clip(hold, 0, 1), 2)


@dataclass
class Nose:
    center: np.ndarray
    radii: np.ndarray

    def shape(self, x: np.ndarray):
        # The lower cartilages move together. C1 falloff to fixed dorsal,
        # alar-base and septal attachments. Include the nostril lining.
        return ramp(1, 0.2, np.linalg.norm((x - self.center) / self.radii, axis=-1))


def nose(ch: Chart) -> tuple[Nose, np.ndarray, np.ndarray, np.ndarray]:
    """Fit the bridge and projecting nasal shell to the actual subject.

    GNM neutral is upright with +Z forward. Estimate the hidden bone to
    cartilage transition from the eye-to-tip span. This cannot identify
    a subject's actual rhinion or the thickness of an internal septum.
    """
    top, x = ch.top, ch.sub.x
    g = top.skin.groups
    outside = ~top.cavity
    n = x[(g["nose_region"] > 0.5) & outside]
    eye = (ch.J["EyeLeft"] + ch.J["EyeRight"]) / 2
    tip = np.mean(n[n[:, 2] >= n[:, 2].max() - 0.001], axis=0)
    width = np.ptp(n[:, 0])
    tall = eye[1] - tip[1]
    if min(width, tall) <= 0 or not np.isfinite(tip).all():
        raise ValueError("The subject has no measurable nose projection")
    lip = x[(g["upper_lip_region"] > 0.5) & outside & (abs(x[:, 0] - tip[0]) < width / 5)]
    # The upper lip meets the septum below the tip.
    foot = lip[lip[:, 1] > np.percentile(lip[:, 1], 85)]
    base = np.median(foot, axis=0)
    reach = np.linalg.norm(tip[1:] - base[1:])
    if not 0 < reach < 2 * tall:
        raise ValueError("The upper lip and tip do not define a nasal base")
    support = Nose(tip, np.array([width / 2, tall * 0.64, reach]))
    # CT envelope (skin to framework), sellion through columella.
    along = (eye[1] - x[:, 1]) / tall
    envelope = np.interp(along, [0, 0.42, 0.82, 1, 1.36], [6.7, 2.1, 4.8, 3.1, 2.6]) / 1000
    root = ramp(0.57, 0.28, along)
    nasal = smooth(top, g["nose_region"].astype(float), 6)
    return support, nasal, root, envelope


def material(ch: Chart, lay: Layers, routes: dict | None = None) -> Material:
    """Resolve the geometric shell into materials once, before computing
    either contact or inertia. The older inversion-safe cage includes
    skin in its outer layer and a minimum inner buffer even over bone."""
    top = ch.top
    epidermis, dermis = coat(ch)
    support, nasal, bridge, envelope = nose(ch)
    hold = retain(ch, lay)
    route = cords(ch, lay) if routes is None else routes
    # The first fine points are the original cage corners, before any
    # duplication down UV seams. Use geometry, not cord relief intensity.
    n = top.count
    cover = route["cover"][:n]
    tendon = smooth(top, cover, 1)
    g = top.skin.groups
    skull = smooth(top, np.maximum.reduce([g[k + "_region"] for k in (
        "forehead", "middle_brow", "left_brow", "right_brow", "left_zygomatic", "right_zygomatic")]).astype(float), 4)
    bone = np.maximum(lay.bony, np.maximum(skull, nasal * bridge))
    # Resolve the buffer over a bony prominence as connective tissue
    # instead of an active muscle belly. Leave the measured shell alone.
    skin = epidermis + dermis
    deep = np.maximum(lay.deep * (1 - nasal) + envelope * nasal, skin)
    below = np.maximum(deep - skin, 0)
    interior = np.minimum(lay.muscle, below)
    muscle = interior * (1 - nasal) * (1 - bone)
    # The upper septum has only its fibrous covering and skin. Allow
    # superficial fat in the thicker supratip pad, and under the dermis
    # where a layer of fat pads a bony prominence.
    fascia = (interior - muscle) + nasal * np.minimum(np.maximum(0, below - interior), dermis)
    fat = np.maximum(0, below - fascia - muscle)
    # The soft organs behind the abdominal wall are a separate backing.
    viscera = lay.gut * 0.07 * 0.4 * np.clip((lay.size["bmi"] - 18) / 15, 0.2, 1)
    return Material(epidermis, dermis, fat, muscle, fascia, viscera, bone, hold, tendon, route["route"][:n], nasal, support)
