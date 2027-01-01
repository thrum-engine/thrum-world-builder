"""Tables for the flesh solver: joints, twist, weights, and how stiff and heavy each piece of skin is."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial.transform import Rotation

from .anatomy import KINDS, SKIN, Chart, Layers, ramp, smooth
from .core import record
from .mound import mound
from .subject import ARM, LEG, SIDES, Subject, along, areas, topology, unit

STEPS = 5  # places along a limb that can roll by different amounts
FINGER_END, TOE_END = 0.015, 0.020  # m from the tip that belong to the last bone alone: as far back as a nail reaches
TOES = dict(Left=(6535, 6495, 6899, 6893, 6560), Right=(16482, 16090, 16504, 16498, 16165))  # points of skin at the tips, big toe first. All bodies share one mesh
# Pascals and kg/m³. P: published. Fat and muscle densities, muscle at rest 3.9 to 6.2 kPa and fat 3.0 kPa by magnetic resonance elastography at 60 Hz;
# slow tests on fat give a third of that, and wobble at 3 to 10 Hz lies between: 1.8 puts the calf at 8 Hz slack and 13 Hz working, against a
# measured 10.5 with a spread of 2.7 in runners.
FAT_MU, MUSCLE_MU, FAT_RHO, MUSCLE_RHO = 1800.0, 4800.0, 930.0, 1060.0
# How far flesh swings is a softer matter than how far it can be pressed in. Its own weight already pulls it down as it stands; without weight it
# would sit higher, and from there it gives easily and then tightens, as the threads in it come straight. So it rises lightly and is caught on the
# way down. Fat: 1.6 kPa in slow tests, a third of that in shear (P). Muscle: a resting calf 3.0 kPa under ultrasound, whose waves are quicker than any
# step (P, Lacourpaille 2012). A breast beats 3.7 times a second at 470 cm³, and slower the larger it is, by its depth. Dropped, one of 312 cm³ beat
# 5.0 times with 0.20 of critical damping (P, Zhou 2014), which is 4.4 at this size; a later paper of the same group has springs of 73.5 N/m on the way up
# and 658 on the way down, 3.0 a second (P, Cai 2018). What decides between them is how far breasts go up and down in running with nothing on, 42 mm on
# average with cup A to 99 with G (P, Wood 2012, 48 women), by their weight: 84 at this size, about cup E, where this one goes 80.
SOFT_FAT, SOFT_MUSCLE, BREAST_MU, BREAST_RHO = 530.0, 3000.0, 110.0, 950.0
TIGHT, BREAST_TIGHT = 0.5, 1.3  # the shear at which fat and muscle, and a breast, are twice as firm as without load. G for the first
FAT_DAMP, MUSCLE_DAMP, BREAST_DAMP = 0.20, 0.45, 0.25  # share of critical damping. Calf muscle in running decays at 57 to 61 per second (P), which is about 0.9 when working
# (the skin beside a breast lends it springs and no damping, so 0.25 here is the 0.20 that was measured (P, Zhou 2014) when the whole is let go: check.mjs)
LOOSE = 0.5  # how much less a breast is held to its volume on the spot: it can give way to the sides
GUT = 0.4 * 0.07 / 1500  # m/Pa that the organs add behind the belly wall. G
MOVED = 4 / np.pi**2  # share of a layer's mass that moves with its surface when it sways, fixed at the bone and free at the skin


def hinge(ch: Chart, side: str, low: str) -> tuple[np.ndarray, np.ndarray]:
    """Axis an elbow or a knee turns about, and the way the lower bone goes when it bends."""
    chain = ARM if low == "ForeArm" else LEG
    a, b, c = (ch.J[side + k] for k in chain)
    u = unit(unit(b - a) + unit(c - b))
    f = ch.front[side + low]
    f = unit(f - (f @ u) * u) * (1 if low == "ForeArm" else -1)
    return np.cross(u, f), f


def arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    q = np.r_[np.cross(a, b), 1 + a @ b]
    return q / np.linalg.norm(q)


def limbs(ch: Chart) -> tuple[np.ndarray, list[tuple[str, str]]]:
    at, J = ch.top.at, ch.J
    rows, names = [], []
    I = np.array([0, 0, 0, 1.0])
    first = len(at)
    for side, sign in zip(SIDES, (1, -1)):
        bend = {}
        for low in ("ForeArm", "Leg"):
            axis, _ = hinge(ch, side, low)
            bend[low] = Rotation.from_rotvec(axis * np.radians(70)).as_quat()
        for bone, child, parent, mid_in, mid_out, reach in (
            ("Arm", "ForeArm", "Spine2", unit(np.array([0.55 * sign, -0.35, 0.6])), bend["ForeArm"], (0.8, 1, 2)),
            ("ForeArm", "Hand", "Arm", bend["ForeArm"], I, (1.0, 0.05, 1.0)),
            ("UpLeg", "Leg", "Hips", unit(np.array([0.1 * sign, -0.8, 0.55])), bend["Leg"], (0.6, 1, 2)),
            ("Leg", "Foot", "UpLeg", bend["Leg"], I, (0.3, 0.5, 1.0)),
        ):
            a = unit(J[side + child] - J[side + bone])
            mid = arc(a, mid_in) if len(mid_in) == 3 else mid_in
            p = parent if parent in at else side + parent
            rows.append(record([("u", [at[side + bone], at[side + child], at[p], first]), ("f", [*a, 0]), ("f", mid), ("f", mid_out), ("f", [*reach, 0])]))
            names.append((side + bone, side + child))
            first += STEPS
    return np.array(rows), names


def bind(ch: Chart, w: np.ndarray, x: np.ndarray, names: list[tuple[str, str]], most: int = 8) -> dict[str, np.ndarray]:
    """Which joints carry each point. A limb bone's share goes to the two nearest of its rolling places."""
    top, J = ch.top, ch.J
    n, first = len(x), len(top.names)
    full = np.zeros((n, first + STEPS * len(names)))
    full[:, :first] = w
    for k, (b, c) in enumerate(names):
        a, e = J[b], J[c]
        t = np.clip((x - a) @ (e - a) / ((e - a) @ (e - a)), 0, 1) * (STEPS - 1)
        i = np.minimum(t.astype(int), STEPS - 2)
        share = full[:, top.at[b]].copy()
        full[:, top.at[b]] = 0
        full[np.arange(n), first + STEPS * k + i] += share * (1 - (t - i))
        full[np.arange(n), first + STEPS * k + i + 1] += share * (t - i)
    order = np.argsort(-full, 1)[:, :most]
    v = np.take_along_axis(full, order, 1)
    v[v < 2e-3] = 0
    v /= v.sum(1, keepdims=True)
    keep = v > 0
    return dict(bind_start=np.r_[0, np.cumsum(keep.sum(1))].astype(np.uint32), bind_joint=order[keep].astype(np.uint32), bind_weight=v[keep].astype(np.float32))


def ends(ch: Chart) -> tuple[np.ndarray, np.ndarray]:
    """1 at the ends of fingers and toes, 0 everywhere else, and the last bone there. Skin at an end sits on that bone whatever the other joints do,
    as the nails do."""
    top, x = ch.top, ch.sub.x
    share, bone = np.zeros(len(x)), np.zeros(len(x), int)

    def end(tip: int, own: np.ndarray, last: str, reach: float) -> None:
        s = ramp(1.5 * reach, reach, np.linalg.norm(x[own] - x[tip], axis=1))
        bone[own[s > share[own]]] = top.at[last]
        share[own] = np.maximum(share[own], s)

    for side in SIDES:
        for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
            own = np.flatnonzero(top.carried(*[f"{side}Hand{f}{k}" for k in (1, 2, 3, 4)]) > 0.5)
            last, tip = (ch.J[f"{side}Hand{f}{k}"] for k in (3, 4))
            end(own[np.argmax((x[own] - last) @ (tip - last))], own, f"{side}Hand{f}3", FINGER_END)
        own = np.flatnonzero(top.carried(side + "ToeBase") > 0.25)
        for tip in TOES[side]:
            end(tip, own, side + "ToeBase", TOE_END)
    return share, bone


def seated(ch: Chart, t: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """What `bind` made, with the ends of fingers and toes on their last bone alone."""
    (share, last), n = ends(ch), len(ch.sub.x)
    row = np.repeat(np.arange(n), np.diff(t["bind_start"].astype(int)))
    w = sparse.csr_matrix((np.r_[t["bind_weight"] * (1 - share[row]), share], (np.r_[row, np.arange(n)], np.r_[t["bind_joint"].astype(int), last])))
    w.data[w.data < 2e-3] = 0
    w.eliminate_zeros()
    w = sparse.diags(1 / np.asarray(w.sum(1)).ravel()) @ w
    return dict(bind_start=w.indptr.astype(np.uint32), bind_joint=w.indices.astype(np.uint32), bind_weight=w.data.astype(np.float32))


def four(a: np.ndarray, w: float | np.ndarray = 0.0) -> np.ndarray:
    return np.column_stack([a, np.broadcast_to(w, len(a))]).astype(np.float32)


def skeleton(ch: Chart) -> tuple[dict[str, np.ndarray], list[tuple[str, str]]]:
    rows, names = limbs(ch)
    return dict(pivot=four(ch.sub.pivot), parent=ch.top.parent.astype(np.int32), limb=rows), names


CHEEK = 2.2  # behind a cheek there is no bone but a gap between teeth and gums, which lets it move further than its thickness says. G
JOLT, STEEP = 4.0, 0.35  # in a landing that throws flesh with this many g, neighbours part by no more than this share of their distance. G
FREE = 9.0  # and where there is a breast by nothing set beforehand: its skin holds it while it swings (DRAWN in flesh.rs), so a larger one goes further


def jowl(ch: Chart) -> np.ndarray:
    """0 to 1: under the jaw and down the front of the throat, where a double chin hangs."""
    top, x, J = ch.top, ch.sub.x, ch.J
    chin = x[np.asarray(ch.top.skin.groups["chin_region"]) > 0.5]
    low, span = J["Neck"][1] + 0.02, 0.05 * np.ptp(x[:, 1])
    front = ramp(0.0, 0.02, x[:, 2] - J["Head"][2]) * ramp(1.5, 0.9, abs(x[:, 0] - J["Head"][0]) / (0.6 * span)) * ramp(-0.05, -0.35, ch.n[:, 1] - 0.6 * np.maximum(0, ch.n[:, 2]) * (x[:, 1] < chin[:, 1].min()))
    return smooth(top, front * (x[:, 1] < np.median(chin[:, 1])) * (x[:, 1] > low) * (top.carried("Head", "Jaw", "Neck") > 0.6), 2)


def cheeks(ch: Chart) -> np.ndarray:
    """0 to 1: the soft parts of the face, that lag by a millimetre or two when the head is jolted. Lips, lids and nose stay with the skull."""
    top, g = ch.top, ch.top.skin.groups
    soft = np.clip(sum(g[s + k] for s in ("left_", "right_") for k in ("cheek_region", "parotid_region")) + jowl(ch), 0, 1)
    keep = np.clip(sum(g[k] for k in ("upper_lip_region", "lower_lip_region", "nose_region")), 0, 1)
    return smooth(top, soft, 2) * ramp(0.25, 0.0, smooth(top, keep, 5)) * (top.carried("Head", "Jaw") > 0.3)


def moving(ch: Chart) -> np.ndarray:
    """1 where the skin may lag: the soft parts of the face, but not its thin ones, nor scalp and fingers."""
    top = ch.top
    head = top.carried("Head", "Jaw", "EyeLeft", "EyeRight")
    fingers = top.carried(*[n for n in top.names if "Hand" in n and not n.endswith("Hand")])
    toes = top.carried("LeftToeBase", "RightToeBase")
    hands = fingers + top.carried("LeftHand", "RightHand")
    return (((head < 0.6) | (cheeks(ch) > 0.35)) & (hands < 0.5) & (toes < 0.7)).astype(float)


def even(ch: Chart, sway: np.ndarray, live: np.ndarray, steep: np.ndarray | float = STEEP) -> np.ndarray:
    """0 to 1: the share of its softness each point keeps, so that no landing tears a step between soft flesh and its firmer or fixed neighbours.

    `sway` is how far each would swing alone. The most that nowhere rises more than `steep` is a shortest way over the skin, begun at every point with its own sway."""
    x, (i, j), n = ch.sub.x, ch.top.edges.T, len(sway)
    own = np.where(live > 0, sway, 0) + 1e-6
    row, col, s = np.r_[i, j, np.full(n, n)], np.r_[j, i, np.arange(n)], np.broadcast_to(steep, n)
    way = sparse.coo_matrix((np.r_[np.tile((s[i] + s[j]) / 2 * np.linalg.norm(x[i] - x[j], axis=1) + 1e-9, 2), own], (row, col)), shape=(n + 1, n + 1)).tocsr()
    return np.clip(csgraph.dijkstra(way, indices=n)[:n] / np.maximum(sway, 1e-6), 0.01, 1)


def hangs(load: np.ndarray, tight: np.ndarray) -> np.ndarray:
    """How far flesh gives under `load`, in metres it would give if it stayed as soft as at first, when it is twice as firm at `tight`: u + u³/tight² = load."""
    return 2 / np.sqrt(3) * tight * np.sinh(np.arcsinh(1.5 * np.sqrt(3) * load / tight) / 3)


def stuff(ch: Chart, lay: Layers) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What each piece of skin weighs and how it is held, one row a point as `Flesh` in flesh.rs; how it hangs, as `hang` there; and for whoever lays
    cloth on it, how far it moves aside for each pascal along the skin, m/Pa."""
    top = ch.top
    area = areas(ch.sub.x, top.tris)
    fat, muscle = lay.fat, lay.muscle
    pad = np.ones(len(fat))  # soles and palms are packed with fibres
    for side in SIDES:
        pad += 7 * top.carried(side + "Foot", side + "ToeBase") * ramp(-0.2, -0.7, ch.n[:, 1]) + 3 * top.carried(side + "Hand")
    # Faces fill out with the rest of the body, about 3 percent for each step of BMI (P, forensic tables of tissue depth, from memory).
    face = cheeks(ch)
    # What hangs under a chin is fat on a heavy body and little but muscle on a lean one. G
    hang = jowl(ch) * np.clip((lay.size["bmi"] - 20) / 25, 0, 0.8)
    fat, muscle = fat + hang * muscle, muscle * (1 - hang)
    fat = fat * (1 + face * np.clip(0.03 * (lay.size["bmi"] - 22), -0.2, 0.6))
    pad = pad / (1 + (CHEEK - 1) * face)
    live = moving(ch)
    c_fat, c_mus = fat / (FAT_MU * pad), muscle / MUSCLE_MU
    # Muscle is wrapped in fascia and tied down at its ends; where it is thin over bone it hardly moves at all.
    belly = lay.gut * GUT * np.clip((lay.size["bmi"] - 18) / 15, 0.2, 1)  # a lean belly is held in by its muscles. G
    organs = 1000 * 0.07 * 0.4 * lay.gut
    keep = even(ch, JOLT * 9.81 * (MOVED * (FAT_RHO * fat + MUSCLE_RHO * muscle + organs) + 1100 * SKIN) * (c_fat + c_mus + belly), live)
    c_fat, c_mus, belly = keep * c_fat, keep * c_mus, keep * belly
    deep, firm = fat + muscle, 1 / (c_fat + c_mus + belly)  # against a press, and against cloth. Pa/m
    # The same layers as they swing.
    breast, under = mound(ch, lay)
    fat = np.where(breast > 0, np.minimum(fat, under), fat)
    layer = np.array([breast, fat, muscle, organs / 1000])
    # A face swings no more softly than it is pressed: threads of skin and muscle run all through its fat.
    soft = np.array([breast / BREAST_MU, fat / ((SOFT_FAT + (FAT_MU - SOFT_FAT) * face) * pad), muscle / (SOFT_MUSCLE + (MUSCLE_MU - SOFT_MUSCLE) * face), belly / keep])
    tight = np.array([BREAST_TIGHT, TIGHT, TIGHT, TIGHT])[:, None]
    weight = MOVED * (BREAST_RHO * breast + FAT_RHO * fat + MUSCLE_RHO * muscle + organs) + 1100 * SKIN  # kg/m² that swings
    c = soft.sum(0)
    share = soft / c
    tight = 1 / np.sqrt((share**3 / np.maximum(tight * layer, 1e-4) ** 2).sum(0))  # soft layers take most of the way, so they tighten first
    load = 9.81 * weight * c
    low = hangs(load, tight)
    rest = (1 + 3 * (low / tight) ** 2) / c  # how firm it is as it stands, for a small move up or down. Pa/m
    slack = STEEP + (FREE - STEEP) * smooth(top, ramp(0.002, 0.010, breast), 4)
    keep = even(ch, np.maximum(hangs((1 + JOLT) * load, tight) - low, low), live, slack)
    # The solver holds everything as firmly as against a press, and lets what swings weigh as much more as it takes to swing as far and as slowly as it should.
    mass = area * keep * weight * firm / rest
    damp = np.array([BREAST_DAMP, FAT_DAMP, MUSCLE_DAMP, MUSCLE_DAMP]) @ share
    # Work makes the muscle firmer: as much of the whole as it has in the swing.
    rows = np.column_stack([mass, area, (1 - share[2]) / firm, share[2] / firm, deep, damp, 9000 * (1 - LOOSE * ramp(0.002, 0.010, breast)), live]).astype(np.float32)
    rows[live == 0, 0] = np.maximum(rows[live == 0, 0], 1e-6)
    hang = np.column_stack([keep * tight, keep * low, layer[:3].sum(0), ramp(0.002, 0.010, breast)])
    return rows, hang.astype(np.float32), (live * keep / rest).astype(np.float32)


def grain(ch: Chart) -> np.ndarray:
    """The long way of the body part under each point, for telling stretch along from stretch across."""
    J, out = ch.J, np.tile([0.0, 1, 0], (len(ch.sub.x), 1))
    w = ch.sub.w
    for side in SIDES:
        for a, b in ((ARM[0], ARM[1]), (ARM[1], ARM[2]), (LEG[0], LEG[1]), (LEG[1], LEG[2])):
            m = w[:, ch.top.at[side + a]] > 0.5
            out[m] = unit(J[side + b] - J[side + a])
    return out


def muscles(lay: Layers, x: np.ndarray) -> np.ndarray:
    """Two muscles a point: number, share, number, share. Left ones first, then right."""
    k, p = lay.kind, lay.pull
    n = len(KINDS)
    row = np.zeros((len(x), 4), np.float32)
    for j in (0, 1):
        ok = k[:, j] >= 0
        row[:, 2 * j] = np.where(ok, k[:, j] + n * (x[:, 0] < 0), 0)
        row[:, 2 * j + 1] = np.where(ok, p[:, j], 0)
    return row


def tables(ch: Chart, lay: Layers) -> dict[str, np.ndarray]:
    sub: Subject = ch.sub
    skel, names = skeleton(ch)
    flesh, hang, sway = stuff(ch, lay)
    return skel | seated(ch, bind(ch, sub.w if lay.carry is None else lay.carry, sub.x, names)) | dict(
        rest=four(sub.x), quad=ch.top.quads.astype(np.uint32), flesh=flesh, hang=hang, sway=sway, along=four(grain(ch)), muscle=muscles(lay, sub.x), work=np.zeros(2 * len(KINDS), np.float32),
    )
