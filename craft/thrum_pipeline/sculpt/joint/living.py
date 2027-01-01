"""What living skin needs before a page can run it: where it folds, which way, and which parts of a body answer to what.

    python -m thrum_pipeline.sculpt.joint.living shared            the file every character shares
    python -m thrum_pipeline.sculpt.joint.living poses ciara-v8    where the page puts this person's face in each expression (needs Node; seconds)
    python -m thrum_pipeline.sculpt.joint.living person ciara-v8 --pictures workspace/studies/pictures/ciara
                                                                   their own lines, and what their photographs say about folds and blood

Nobody paints a fold here. Every movement a body and a face can make is played, and wherever skin gets shorter in doing so it will fold, square to
the way it is pushed together. From those directions a pattern of lines is worked out that lies on the skin for good, as real folds do; how deep
each one is at a given moment is decided on the page, from how far the skin is squeezed right then (web/lab/living.js).

Set by hand, the same for everybody: how far apart the lines lie (SPACING), how much of the slack shows (SHOWN), how far the lines over a finger joint
curve (ARC) and how strongly each part answers to a mood (REGIONS).
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
import zlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ...contract import ROOT

HOME = ROOT / "web" / "public" / "lab" / "living"
FOLDS = ROOT / "workspace/studies/expressions/folds"
POSES = ROOT / "workspace" / "studies" / "living" / "poses"
FORM = 5  # of the files. The page refuses others

# Millimetres from one line to the next. Rows of fine skin lie close, thick skin on soft ground folds wide. From anatomy and from looking at the pictures.
SPACING = {"trunk": 34.0, "neck": 21.0, "arm": 13.0, "elbow": 11.0, "leg": 15.0, "forehead": 7.0, "between brows": 8.5, "nose": 3.4, "temple": 4.4, "lower lid": 2.9, "eyelid": 2.6, "cheek": 9.0, "mouth": 3.0, "lip": 1.7, "chin": 4.2,
           "hand": 3.4, "finger": 2.0, "palm": 5.0, "wrist": 4.5, "foot": 6.0, "toe": 3.0}

# How much of its slack shows as folds. Over finger joints, elbows and knees skin is thick and tied down along its lines; on the back of the hand and on the
# neck it is thin and slides, and shows little of it. Set by eye beside pictures of two people's hands and elbows.
SHOWN = {"body": 0.22, "arm": 0.2, "leg": 0.2, "trunk": 0.25, "neck": 0.18, "hand": 0.05, "wrist": 0.12, "palm": 0.22, "finger": 0.8, "elbow": 0.4, "knee": 0.4, "foot": 0.15, "toe": 0.4}

# How far blood follows the room it has: it goes with the area to the power -0.92, the mean over patches of skin in 22 expression photographs of two people
# (-0.80 and -1.03), and nearly the -1 of the same blood spread over more skin. Hands do no more than that. From an open hand to a fist, skin of the same
# lightness on the fingers' second bones and middle joints changes by +1 (Ciara) and -2 (Henrik) in CIELAB's a*, a few tenths of an e-fold either way.
FOLLOW = 0.92

# How strongly each part answers, 0 to 1. Blushing: cheeks, ears, neck and upper chest (PMC5392735). Effort: the whole face but not the lips
# (Int J Sports Med 2021;42:241). Cold: what sticks out. Fear: the face and hands, whose vessels close first. Sweat: forehead, nose, upper lip.
# Weeping and tiredness: the edges of the lids and the tip of the nose.
REGIONS = {
    "blush": {"cheek": 1.0, "ear": 1.0, "nose": 0.55, "forehead": 0.5, "chin": 0.45, "neck": 0.75, "chest": 0.55, "face": 0.45, "lip": 0.15},
    "effort": {"cheek": 1.0, "ear": 0.8, "nose": 0.75, "forehead": 0.85, "chin": 0.7, "neck": 0.8, "chest": 0.6, "face": 0.75, "body": 0.35, "hand": 0.45, "lip": 0.0, "around mouth": 0.15},
    "cold": {"nose": 0.5, "nose tip": 1.0, "ear": 1.0, "cheek": 0.75, "knuckle": 0.8, "hand": 0.45, "foot": 0.5, "chin": 0.45, "face": 0.1, "lip": 0.35},
    "fear": {"cheek": 1.0, "face": 0.85, "forehead": 0.85, "nose": 0.9, "chin": 0.85, "ear": 0.8, "neck": 0.6, "lip": 1.0, "hand": 0.8, "foot": 0.6, "body": 0.35},
    "hang": {"hand": 1.0, "finger": 1.0, "forearm": 0.6, "foot": 1.0, "shin": 0.8, "body": 0.25, "face": 0.3, "neck": 0.3},
    "sweat": {"forehead": 1.0, "nose": 0.9, "around mouth": 0.8, "chin": 0.5, "cheek": 0.35, "neck": 0.6, "chest": 0.7, "body": 0.35, "palm": 0.8},
    "weep": {"lower lid": 0.7, "eyelid": 0.75, "nose": 0.25, "nose tip": 1.0, "cheek": 0.15, "lip": 0.3},
}


# ---------------------------------------------------------------- how a surface is stretched
class Weave:
    """Each point of the skin with four neighbours around it, and how a pose stretches the small patch between them."""

    def __init__(self, skin, x: np.ndarray):
        from .expressions import cross_neighbours

        self.ring = cross_neighbours(skin.quads, len(x))
        self.x = x
        a, b, c, d = self.ring.T
        self.E = np.stack([x[a] - x[c], x[b] - x[d]], 1)  # (n, 2, 3)
        n = np.cross(self.E[:, 0], self.E[:, 1])
        size = np.linalg.norm(n, axis=1)
        self.ok = size > 1e-9
        self.n = n / np.maximum(size, 1e-12)[:, None]
        t = self.E[:, 0] / np.maximum(np.linalg.norm(self.E[:, 0], axis=1), 1e-12)[:, None]
        self.t = np.stack([t, np.cross(self.n, t)], 1)  # a resting frame, (n, 2, 3)
        D = np.einsum("nik,njk->nij", self.t, self.E)  # columns are the two edges in that frame
        D[~self.ok] = np.eye(2)
        self.back = np.linalg.inv(D)

    def squash(self, y: np.ndarray) -> np.ndarray:
        """Squared stretch in the resting frame, (n, 2, 2). One where nothing changed."""
        a, b, c, d = self.ring.T
        e = np.stack([y[a] - y[c], y[b] - y[d]], 1)
        C = np.einsum("nki,nkl,nlj->nij", self.back, np.einsum("nik,njk->nij", e, e), self.back)
        C[~self.ok] = np.eye(2)
        return C


# Skin over the back of a joint has to reach round it when it bends, and gets longer about evenly with the angle. Its natural length is that of the
# posture a joint takes by itself, some 40% of the way. Stretched out straight, as in the resting body here, it has length to spare: it lies in folds
# there, and redder. Bent all the way it is tight. (The body model itself reaches nearly its full stretch in the first third of the way, so the length
# cannot be read off a posture.)
BENT, NATURAL = ("fist", "elbow", "knee"), 0.4
ARC = 0.7  # how far the lines over a finger joint close in on each other at its sides: 0 straight across, 1 all into one point


def slackened(C: np.ndarray) -> np.ndarray:
    """How much of the resting body's skin is to spare over a joint that stretches it like this when it is bent, and which way, as a symmetric matrix."""
    w, v = np.linalg.eigh(C)
    short = 1 - 1 / (1 + NATURAL * np.maximum(np.sqrt(np.maximum(w, 1e-6)) - 1, 0))
    return np.einsum("nik,nk,njk->nij", v, short, v)


def shorter(C: np.ndarray) -> np.ndarray:
    """How much shorter the skin gets, and which way, as a symmetric matrix. Stretch counts as nothing."""
    w, v = np.linalg.eigh(C)
    short = np.maximum(1 - np.sqrt(np.maximum(w, 1e-6)), 0)
    return np.einsum("nik,nk,njk->nij", v, short, v)


# ---------------------------------------------------------------- everything a body does
def bends(skin) -> dict[str, dict[str, np.ndarray]]:
    """Movements of the joints as turns about anatomical axes, in radians: about as far as they go in daily life."""
    J = {n: skin.j0[i].numpy().astype(np.float64) for n, i in skin.joint.items()}
    unit = lambda v: v / np.linalg.norm(v)
    deg, out, X, Y, Z = np.pi / 180, {}, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])
    for name, joints, axis, angle in (("nod", (("neck", 0.45), ("head", 0.55)), X, 42), ("look up", (("neck", 0.45), ("head", 0.55)), X, -48), ("turn left", (("neck", 0.45), ("head", 0.55)), Y, 65), ("turn right", (("neck", 0.45), ("head", 0.55)), Y, -65),
                                      ("tilt left", (("neck", 0.5), ("head", 0.5)), Z, -32), ("tilt right", (("neck", 0.5), ("head", 0.5)), Z, 32),
                                      ("bow", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), X, 55), ("arch", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), X, -25), ("lean left", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), Z, -28),
                                      ("lean right", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), Z, 28), ("twist left", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), Y, 35), ("twist right", (("spine_1", 0.34), ("spine_2", 0.33), ("spine_3", 0.33)), Y, -35)):
        out[name] = {j: axis * angle * deg * w for j, w in joints}
    both = {k: {} for k in ("fist", "wrist in", "wrist back", "wrist thumbward", "wrist outward", "elbow", "arm up", "arm forward", "hip", "knee", "foot up", "foot down", "toes up")}
    for side, s in (("left", 1.0), ("right", -1.0)):
        j = lambda n: J[f"{side}_{n}"]
        along = unit(j("hand_middle_1") - j("hand"))
        palm = np.cross(j("hand_index_1") - j("hand"), j("hand_pinky_1") - j("hand"))
        palm = unit(palm * np.sign((j("hand_thumb_4") - j("hand")) @ palm))
        across = unit(j("hand_pinky_1") - j("hand_index_1"))
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            d = unit(j(f"hand_{f}_2") - j(f"hand_{f}_1"))
            axis = unit(np.cross(d, 0.75 * palm + 0.65 * across if f == "thumb" else palm))
            for k, a in zip((1, 2, 3), (22, 38, 55) if f == "thumb" else (78, 95, 60)):
                both["fist"][f"{side}_hand_{f}_{k}"] = axis * a * deg
        fold = np.cross(along, palm)
        both["wrist in"][f"{side}_hand"], both["wrist back"][f"{side}_hand"] = fold * 60 * deg, -fold * 60 * deg
        both["wrist thumbward"][f"{side}_hand"], both["wrist outward"][f"{side}_hand"] = palm * 20 * deg, -palm * 28 * deg
        u = unit(unit(j("elbow") - j("arm")) + unit(j("hand") - j("elbow")))
        ahead = unit(Z - Z @ u * u)
        both["elbow"][f"{side}_elbow"] = np.cross(u, ahead) * 130 * deg
        both["arm up"][f"{side}_arm"], both["arm forward"][f"{side}_arm"] = Z * s * 95 * deg, -X * 85 * deg
        both["hip"][f"{side}_leg"], both["knee"][f"{side}_knee"] = -X * 85 * deg, X * 115 * deg
        both["foot up"][f"{side}_foot"], both["foot down"][f"{side}_foot"], both["toes up"][f"{side}_toe_base"] = -X * 18 * deg, X * 42 * deg, -X * 45 * deg
    return out | both


def faces(skin) -> dict[str, np.ndarray]:
    """Every whole expression and single movement of the shared library at full strength, as shifts of the skin in metres."""
    from .expression_library import library

    basis = skin.adapter.expression_basis[:, skin.index].reshape(383, -1)
    return {k: (sum(e.values()) @ basis).reshape(-1, 3) for k, e in library(skin)[2].items()}


def everything(skin, x: np.ndarray) -> dict[str, np.ndarray]:
    """The body in every one of those movements."""
    import torch

    out = {}
    v, j = torch.as_tensor(x, dtype=skin.v0.dtype), skin.j0
    for name, turns in bends(skin).items():
        r = torch.zeros(len(skin.names), 3, dtype=skin.v0.dtype)
        for n, a in turns.items():
            r[skin.joint[n]] = torch.as_tensor(a, dtype=r.dtype)
        M, T = skin.blend(j, r)
        out[name] = (torch.einsum("nij,nj->ni", M, v) + T).numpy().astype(np.float64)
    for name, d in faces(skin).items():
        out[name] = x + d
    return out


# ---------------------------------------------------------------- lines
def frames(M: np.ndarray, weave: Weave, near: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two directions a point, square to each other, that run on smoothly from neighbour to neighbour: (U, strength along U, strength along V).

    Which of the two comes first and which way it points is free at every point. The choice is passed on from the places where it is clearest,
    so that where it cannot be kept up all the way round, the break falls where hardly anything folds.
    """
    w, v = np.linalg.eigh(M)
    clear = (w[:, 1] - w[:, 0]) * np.sqrt(np.maximum(w[:, 1], 0))
    U = np.einsum("nk,nkj->nj", v[:, :, 1], weave.t)  # in space
    V = np.cross(weave.n, U)
    G = near.tocoo()
    keep = G.row != G.col
    i, j = G.row[keep], G.col[keep]
    fit = np.maximum(np.abs((U[i] * U[j]).sum(1)), np.abs((U[i] * V[j]).sum(1)))
    say = np.minimum(clear[i], clear[j]) * fit + 1e-12
    tree = sp.csgraph.minimum_spanning_tree(sp.csr_matrix((1 / say, (i, j)), M.shape[:1] * 2))
    tree = (tree + tree.T).tocsr()
    done = np.zeros(len(M), bool)
    for start in np.argsort(-clear):
        if done[start]:
            continue
        order, before = sp.csgraph.breadth_first_order(tree, start, directed=False)
        done[order] = True
        for k in order[1:]:
            p = before[k]
            options = np.stack([U[k], V[k], -U[k], -V[k]])
            q = int(np.argmax(options @ U[p]))
            U[k], V[k] = options[q], options[(q + 1) % 4]
    t = np.stack([(U[:, None] * weave.t).sum(2), (V[:, None] * weave.t).sum(2)], 1)
    strength = np.maximum(np.einsum("nki,nij,nkj->nk", t, M, t), 0)
    return U, strength[:, 0], strength[:, 1]


def phase(x: np.ndarray, way: np.ndarray, strength: np.ndarray, near: sp.csr_matrix, known: np.ndarray, sure: np.ndarray, joint: np.ndarray) -> np.ndarray:
    """A number that grows by one from each line to the next. `way` is the step of it per metre; where nothing folds it may drift. known: the number itself,
    but for a constant, at the places where `sure` is 1; the constant is another one for each joint."""
    G = sp.triu(near, 1).tocoo()
    i, j = G.row, G.col
    want = 0.5 * ((way[i] + way[j]) * (x[j] - x[i])).sum(1)
    size = lambda q: np.linalg.norm(q, axis=1)
    agree = (way[i] * way[j]).sum(1) / np.maximum(size(way[i]) * size(way[j]), 1e-9)
    w = np.sqrt(strength[i] * strength[j]) / np.maximum(size(way[i]) * size(way[j]), 1e-9) * (agree > 0.5) + 1e-9 / np.maximum(size(way[i]) ** 2, 1e-9)
    w = w / np.median(w[w > 0])
    both = np.minimum(sure[i], sure[j]) * (joint[i] == joint[j])
    want, w = np.where(both > 0, known[j] - known[i], want), np.where(both > 0, 30 * both, w)
    D = sp.csr_matrix((np.r_[-np.ones(len(i)), np.ones(len(i))], (np.tile(np.arange(len(i)), 2), np.r_[i, j])), (len(i), len(x)))
    A = (D.T @ sp.diags(w) @ D + 1e-9 * sp.eye(len(x))).tocsc()
    from scipy.sparse.linalg import splu

    return splu(A).solve(D.T @ (w * want))


def arcs(body, U: np.ndarray, apart: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The lines over the back of finger joints, which are the same on every hand: arcs around the joint that close in on each other at the sides of the
    finger, with the skin's slack between them. The body model has only six points across a finger there, too few to find that by itself, so it is laid
    down. Returns the way across the lines, the number of the line in both families, how surely each point belongs to a joint, and to which."""
    k, x, n = body.skin, body.x, body.n
    J = {q: k.j0[i].numpy().astype(np.float64) for q, i in k.joint.items()}
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    way, known, sure, joint = U.copy(), np.zeros((len(x), 2)), np.zeros(len(x)), np.zeros(len(x), int)
    for side in ("left", "right"):
        at = lambda q: J[f"{side}_hand{q}"]
        palm = np.cross(at("_index_1") - at(""), at("_pinky_1") - at(""))
        palm = unit(palm * np.sign((at("_thumb_4") - at("")) @ palm))
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            found = []
            for i in (2, 3):
                here = at(f"_{f}_{i}")
                d = unit(at(f"_{f}_{i + 1}") - at(f"_{f}_{i - 1}"))
                bones = sum((k.lbs_idx == k.joint[f"{side}_hand_{f}_{m}"]) * k.lbs_w for m in (i - 1, i)).sum(1).numpy()  # the two bones that meet here
                r = (x - here) * 1e3
                along = r @ d
                own = (bones > 0.6) & (np.abs(along) < 11)
                # The back of a thumb looks another way than those of the fingers.
                up = -(0.75 * palm + 0.65 * unit(at("_pinky_1") - at("_index_1"))) if f == "thumb" else -palm
                up = unit(up - up @ d * d)
                across = np.cross(d, up)
                w = own * ease(-0.05, 0.35, n @ up) * ease(11, 7, np.abs(along))
                if (w > 0.5).sum() < 6:
                    continue
                l = r @ across
                wide = np.quantile(np.abs(l[w > 0.3]), 0.95)
                t = np.clip(l / wide, -1, 1)
                g = np.sqrt(1 - ARC * t**2)
                a = float(np.median(apart[w > 0.5]))
                number = np.column_stack([along / (a * g), wide * np.arcsin(0.95 * t) / 0.95 / a])
                step = d / (a * g)[:, None] + (along * ARC * t / (a * g**3 * wide))[:, None] * across  # how that number grows
                found.append((w, number, unit(step - (step * n).sum(1)[:, None] * n), across))
            # Lines are counted the same way along the whole finger, the way that most of its skin has already.
            sign = np.sign(sum((w * (step * U).sum(1)).sum() for w, _, step, _ in found) or 1.0)
            for w, number, step, across in found:
                other = np.sign((w * (np.cross(n, sign * step) @ across)).sum() or 1.0)
                mine = w > sure
                old = U[mine] * np.sign((U[mine] * sign * step[mine]).sum(1))[:, None]
                way[mine] = unit(w[mine, None] * sign * step[mine] + (1 - w[mine, None]) * old)
                known[mine], sure[mine], joint[mine] = number[mine] * (sign, other), w[mine], joint.max() + 1
    return way, known, sure, joint


# ---------------------------------------------------------------- parts of a body
def parts(body) -> dict[str, np.ndarray]:
    """0 to 1 for each named part, softly, from the body model's own groups and bone weights."""
    k = body.skin
    g = {n: np.asarray(v) > 0.5 for n, v in k.groups.items() if np.asarray(v).ndim == 1}
    weight = lambda *names: (k.lbs_w * sum((k.lbs_idx == k.joint[m]) for m in names)).sum(1).numpy()
    both = lambda *names: np.clip(weight(*[f"{s}_{n}" for s in ("left", "right") for n in names]), 0, 1)
    soft = lambda f, r=2: np.clip(body.spread(np.asarray(f, float), np.ones(len(body.x)), r), 0, 1)
    fingers = [f"hand_{f}_{i}" for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3, 4)]
    x, j = body.x, k.j0.numpy()
    out = {n: soft(f) for n, f in body.face.items()}
    head = soft(np.clip(weight("head", "neck") + 0.0, 0, 1) * g["head"], 3)
    out |= {
        "face": soft(g["hockey_mask"], 4), "ear": soft(body.ears), "head": head, "neck": np.clip(weight("neck"), 0, 1) * (1 - soft(g["hockey_mask"], 2)),
        "between brows": soft(g["middle_brow_region"]), "temple": soft(g["left_temple_region"] | g["right_temple_region"]), "lower lid": soft(g["left_infraorbital_region"] | g["right_infraorbital_region"]),
        "mouth": soft(g["upper_lip_region"] | g["lower_lip_region"]), "around mouth": soft((g["upper_lip_region"] | g["lower_lip_region"]) & ~body.lip), "palm": np.clip(body.palms, 0, 1),
        "hand": np.clip(body.hand, 0, 1), "finger": both(*fingers), "wrist": soft(both("hand") * both("elbow") * 4, 3), "forearm": both("elbow"), "arm": both("arm", "elbow", "shoulder"),
        "foot": np.clip(body.foot, 0, 1), "toe": both("toe_base"), "shin": both("knee"), "leg": both("leg", "knee"), "trunk": np.clip(weight("hips", "spine_1", "spine_2", "spine_3"), 0, 1),
    }
    near_joint = lambda names, reach: np.exp(-((np.min([np.linalg.norm(x - j[k.joint[n]], axis=1) for n in names], 0) / reach) ** 2))
    sides = [f"{s}_" for s in ("left", "right")]
    out["elbow"] = near_joint([s + "elbow" for s in sides], 0.05)
    out["knee"] = near_joint([s + "knee" for s in sides], 0.10)
    # Knuckles: the back of the hand and fingers close to a finger's own joints.
    out["knuckle"] = near_joint([f"{s}hand_{f}_{i}" for s in sides for f in ("thumb", "index", "middle", "ring", "pinky") for i in (1, 2, 3)], 0.012) * (1 - out["palm"]) * out["hand"]
    out["nose tip"] = out["nose"] * np.clip((x[:, 2] - x[body.face["nose"], 2].max() + 0.020) / 0.014, 0, 1)
    collar = j[k.joint["neck"]]
    out["chest"] = np.clip(1 - np.abs(x[:, 1] - collar[1] + 0.06) / 0.10, 0, 1) * np.clip((body.n[:, 2] + 0.1) / 0.5, 0, 1) * out["trunk"]
    out["body"] = 1 - np.clip(out["head"] + out["neck"], 0, 1)
    return out


def spacing(body, p: dict[str, np.ndarray]) -> np.ndarray:
    """Millimetres between two lines, everywhere, without steps from part to part."""
    log, sure = np.full(len(body.x), np.log(SPACING["trunk"])), np.zeros(len(body.x))
    for name in ("leg", "arm", "elbow", "neck", "foot", "toe", "hand", "wrist", "palm", "finger", "cheek", "chin", "forehead", "temple", "nose", "eyelid", "lower lid", "between brows", "mouth", "lip"):
        w = np.clip(p[name], 0, 1)
        log = log * (1 - w) + np.log(SPACING[name]) * w
        sure = np.maximum(sure, w)
    return np.exp(body.spread(log, np.ones(len(log)), 2))


def shown(p: dict[str, np.ndarray], spare: np.ndarray) -> np.ndarray:
    """The share of the slack that shows as folds, everywhere on the body. On faces it is measured for each person. In the crook of an elbow and the hollow
    of a knee the body model spreads over a hand's width what really happens in one crease, so what shows there is little. The back of the joint, where
    skin has length to spare, keeps its folds."""
    f = np.full(len(p["face"]), SHOWN["body"])
    for n, v in SHOWN.items():
        if n != "body":
            w = np.clip(p[n], 0, 1)
            f = f * (1 - w) + v * w
    crook = np.clip(p["elbow"] + p["knee"], 0, 1) * (1 - np.clip(spare.max(1) / 0.06, 0, 1))
    return f * (1 - 0.75 * crook)


def ends(p: dict[str, np.ndarray]) -> np.ndarray:
    return np.clip(p["hand"] + p["finger"] + p["foot"] + p["toe"], 0, 1)


def follows(body, p: dict[str, np.ndarray]) -> np.ndarray:
    """How far blood follows the room it has. Lids do not count: between brow and lashes lies two to three times the skin an open eye needs, and it
    unfolds rather than stretches. Lips unfold too."""
    f = FOLLOW * (1 - p["lip"]) + 0.75 * p["lip"]
    f = f * (1 - 0.4 * p["lower lid"])
    return f * (1 - np.clip(1.6 * body.spread(body.face["eyelid"] * 1.0, np.ones(len(f)), 2), 0, 1))


def joints(body) -> tuple[np.ndarray, np.ndarray]:
    """The skin over a finger's joints, from photographs of an open hand and of a fist.

    First: where it is redder than the bones beside it, 1 in the middle of a finger's own joints. Along the fingers of the open hand it holds 0.8 e-folds more
    blood over some 10 mm, and 0.5 over some 20 mm at the knuckles, on the wrist's side of the joint. In the fist the middle of the joint is as red as before
    (a* 17 against 11 on the bone).
    Second: where bone lies right under it and presses it pale once it is pulled tight: the two corners of the bent middle joint, about 5 mm to either side of
    its middle and 3 to 4 mm wide, 0.9 e-folds paler than between them; and the head of a knuckle. The end joints stay as they are."""
    k, x, n = body.skin, body.x, body.n
    J = {q: k.j0[i].numpy().astype(np.float64) for q, i in k.joint.items()}
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    red, bone = np.zeros(len(x)), np.zeros(len(x))
    for side in ("left", "right"):
        at = lambda q: J[f"{side}_hand{q}"]
        palm = np.cross(at("_index_1") - at(""), at("_pinky_1") - at(""))
        palm = unit(palm * np.sign((at("_thumb_4") - at("")) @ palm))
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            for i in (1, 2, 3):
                here = at(f"_{f}_{i}")
                d = unit(at(f"_{f}_{i + 1}") - (at(f"_{f}_{i - 1}") if i > 1 else at("")))
                up = -(0.75 * palm + 0.65 * unit(at("_pinky_1") - at("_index_1"))) if f == "thumb" else -palm
                up = unit(up - up @ d * d)
                bones = sum((k.lbs_idx == k.joint[f"{side}_hand{m}"]) * k.lbs_w for m in ([f"_{f}_{i - 1}", f"_{f}_{i}"] if i > 1 else ["", f"_{f}_1"])).sum(1).numpy()
                r = (x - here) * 1e3
                along, across = r @ d, r @ np.cross(d, up)
                # the other fingers are as far along, and the palm's side is another skin
                here_only = (np.linalg.norm(r, axis=1) < 25) * ease(0.4, 0.8, bones) * ease(-0.05, 0.4, n @ up)
                size = 0.75 * np.exp(-(((along + 6) / 9.0) ** 2) - (across / 7.0) ** 2) if i == 1 else np.exp(-((along / 5.5) ** 2))
                red = np.maximum(red, size * here_only)
                if i == (3 if f == "thumb" else 2):
                    ring = (np.abs(along) < 3) & (bones > 0.8)
                    wide = 0.55 * np.median(np.linalg.norm(r[ring] - along[ring, None] * d, axis=1))
                    bone = np.maximum(bone, np.exp(-(((along - 4) / 4.0) ** 2) - ((np.abs(across) - wide) / 2.6) ** 2) * here_only)
                elif i == 1 and f != "thumb":
                    bone = np.maximum(bone, np.exp(-(((along - 2) / 5.0) ** 2) - (across / 5.0) ** 2) * here_only)
    return red * (1 - 0.5 * bone), bone


def tight(p: dict[str, np.ndarray], bone: np.ndarray) -> np.ndarray:
    """How far skin that is pulled over something round presses its own blood out, 0 to 1. On hands that happens where bone lies right under it, and hardly
    anywhere else; an elbow does it less than a fist. (More than 1 at the corners of a finger's joint, because the body model's joint is rounder than a real one.) Faces do not: where their photographs show skin pulled 40% wider, it is only as much paler as the same
    blood in more room makes it."""
    return (0.25 + (0.2 + 1.1 * bone - 0.25) * ends(p)) * (1 - np.maximum(p["face"], p["head"]))


def loose(p: dict[str, np.ndarray], spare: np.ndarray) -> np.ndarray:
    """How much of being pushed together adds blood, as the logarithm of the area. Loose skin folds up at the least push and holds no more blood for it than
    before, except where it lies slack at rest already, up to a third, and on faces, where pictures show it, up to a quarter. Hands and feet do not redden so,
    neither on the bones nor in the web between two fingers: only their joints are redder, and they are so bent or straight."""
    slack = -np.log((1 - spare[:, 0]) * (1 - spare[:, 1]))
    return np.clip(np.maximum(0.1 + 0.14 * np.maximum(p["face"], p["head"]), slack), 0, 0.33) * (1 - ends(p))


def seam(body, p: dict[str, np.ndarray]) -> np.ndarray:
    """Which skin is lip: up to .35 on the upper one, more on the lower. passes.js lets only what lies above .35 pale when the lips press on each other, because in
    films of somebody talking the lower lip pales as the mouth shuts for an m, b or p, and the upper one does not. Less towards the corners."""
    from scipy.spatial import cKDTree

    lip, x = body.lip | (p["lip"] > 0.3), body.x * 1e3
    up, low = (lip & (np.asarray(body.skin.groups[f"{n}_lip_region"]) > 0.5) for n in ("upper", "lower"))
    far = np.full(len(x), 99.0)
    far[up], far[low] = cKDTree(x[low]).query(x[up])[0], cKDTree(x[up]).query(x[low])[0]
    side = np.abs(x[:, 0] - np.median(x[lip, 0]))
    much = np.where(up, 0.35 * np.clip(1 - (far - 0.5) / 7.5, 0, 1), np.where(low, np.clip(p["lip"], 0, 1) * (1 - 0.3 * np.clip((far - 0.5) / 9, 0, 1)), 0))
    return much * (1 - 0.5 * np.clip(side / side[lip].max(), 0, 1) ** 2)


def answers(p: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """How strongly each point answers to each state. A smaller, more particular part has the last word over a larger one."""
    order = ("body", "trunk", "leg", "shin", "foot", "forearm", "hand", "finger", "palm", "neck", "chest", "face", "forehead", "cheek", "chin", "nose", "nose tip", "eyelid", "lower lid", "ear", "around mouth", "knuckle", "lip")
    out = {}
    for state, says in REGIONS.items():
        f = np.zeros(len(p["face"]))
        for n in order:
            if n in says:
                f = f * (1 - p[n]) + says[n] * p[n]
        out[state] = f
    return out


# ---------------------------------------------------------------- files
class Pack:
    """Tables in one zipped file, each column on its own and as steps from one entry to the next, because that zips well."""

    def __init__(self):
        self.parts, self.about, self.at = [], {}, 0

    def add(self, name: str, a: np.ndarray, scale: float = 1.0) -> None:
        a = np.asarray(a)
        a = a.reshape(len(a), -1)
        q = np.rint(a / scale).astype(np.int64)
        step = np.diff(q, axis=0, prepend=0)
        kind = "i1" if np.abs(step).max() < 128 else "i2" if np.abs(step).max() < 32768 else "i4"
        raw = step.T.astype(kind)
        planes = np.frombuffer(raw.tobytes(), np.uint8).reshape(raw.shape[0], raw.shape[1], -1).transpose(0, 2, 1).tobytes()
        self.about[name] = {"at": self.at, "kind": kind, "count": len(a), "wide": a.shape[1], "scale": scale}
        self.parts.append(planes)
        self.at += len(planes)

    def write(self, base: Path, head: dict) -> int:
        base.parent.mkdir(parents=True, exist_ok=True)
        raw = gzip.compress(b"".join(self.parts), 9, mtime=0)
        for suffix, data in ((".bin", raw), (".json", json.dumps({"form": FORM, **head, "tables": self.about}, separators=(",", ":")).encode())):
            new = base.with_suffix(suffix + ".new")
            new.write_bytes(data)
            new.replace(base.with_suffix(suffix))  # a page that is loading sees the old file or the new one, never half of it
        return len(raw)


def oxygen_tint(log=print) -> dict:
    """What blood that carries less oxygen does to the colour of skin: the change of each colour (log) for one whole step of oxygen, and how it grows with blood."""
    from . import skin as optics

    groups = optics.group(optics.walk(photons=60_000))
    rows, amounts = [], np.array([0.006, 0.018, 0.05])
    for m in (0.015, 0.05):
        for b in amounts:
            hi, lo = (optics.TO_RGB @ (optics.XYZ @ optics.spectra(groups, m, b, s)[0]) for s in (0.75, 0.55))
            rows.append(np.log(np.maximum(hi, 1e-5) / np.maximum(lo, 1e-5)) / 0.2)
    rows = np.array(rows).reshape(2, 3, 3)
    middle = rows[:, 1].mean(0)
    grow = float(np.polyfit(np.log(amounts / amounts[1]), np.log(np.abs(rows).max(2).mean(0) / np.abs(rows[:, 1]).max(1).mean()), 1)[0])
    log(f"[living] a whole step of oxygen changes red, green and blue by {np.round(middle, 3)} (log), growing with blood to the power {grow:.2f}")
    return {"rgb": np.round(middle, 4).tolist(), "grows": round(grow, 3)}


def shared(log=print) -> dict:
    """Write the file every character shares."""
    import torch

    from .detail import Fine
    from .expressions import body_vertices
    from .skin import Body

    torch.set_num_threads(2)
    t0 = time.monotonic()
    body = Body()
    skin, x = body.skin, body.x
    n = len(x)
    weave = Weave(skin, x)
    # ---- which way the skin gets shorter, over everything the body does
    M, most, moves = np.zeros((n, 2, 2)), np.zeros(n), everything(skin, x)
    for name, y in moves.items():
        C = weave.squash(y)
        P = shorter(C)
        M += P @ P
        most = np.maximum(most, np.linalg.eigvalsh(P)[:, 1])
        if name in BENT:
            P = slackened(C)
            M += 4 * P @ P  # slack at rest is there nearly all the time, so its direction has more of a say
    log(f"[living] {np.mean(most > 0.08):.2f} of the skin gets at least 8% shorter in some movement ({time.monotonic() - t0:.0f}s)")
    # Neighbours are averaged in space, because each point has a frame of its own.
    S = np.einsum("nia,nij,njb->nab", weave.t, M, weave.t)
    S = body.spread(S.reshape(n, 9), np.ones(n), 2).reshape(n, 3, 3)
    M = np.einsum("nia,nab,njb->nij", weave.t, S, weave.t)
    U, su, sv = frames(M, weave, body.near)
    p = parts(body)
    apart = spacing(body, p)
    U, known, sure, joint = arcs(body, U, apart)
    V = np.cross(weave.n, U)
    # ---- slack that lies there at rest, across the lines and along them
    tu, tv = (np.einsum("nij,nj->ni", weave.t, W) for W in (U, V))
    far = np.ones((n, 2))
    for name in BENT:
        C = weave.squash(moves[name])
        far = np.maximum(far, np.sqrt(np.stack([np.einsum("ni,nij,nj->n", t, C, t) for t in (tu, tv)], 1)))
    spare = body.spread(1 - 1 / (1 + NATURAL * (far - 1)), np.ones(n), 1)
    turned = sure > 0
    su[turned], sv[turned] = (np.maximum(np.einsum("ni,nij,nj->n", t[turned], M[turned], t[turned]), 0) for t in (tu, tv))
    lines = np.column_stack([phase(x, W / apart[:, None] * 1000, s, body.near, known[:, k], sure, joint) for k, (W, s) in enumerate(((U, su), (V, sv)))])
    # How well the lines keep the wanted spacing where it matters.
    G = sp.triu(body.near, 1).tocoo()
    for k, (W, s) in enumerate(((U, su), (V, sv))):
        d = (W[G.row] * (x[G.col] - x[G.row])).sum(1) * 1000
        use = (np.minimum(s[G.row], s[G.col]) > np.quantile(s, 0.7)) & (np.abs(d) > 0.5 * apart[G.row] * 0.2)
        got = np.abs((lines[G.col, k] - lines[G.row, k])[use]) * apart[G.row][use] / np.abs(d[use])
        log(f"[living] family {k + 1}: lines lie {np.median(got):.2f} times as close as asked, middle half {np.quantile(got, 0.25):.2f} to {np.quantile(got, 0.75):.2f}")
    # ---- where the drawn body's own vertices lie between these points
    up, _, src = body_vertices(skin, Fine(skin))
    up = up.tocsr()
    big = up.copy()
    big.data[big.data < 0.2] = 0
    big.eliminate_zeros()
    many = np.diff(big.indptr)
    assert many.min() >= 1 and many.max() <= 4, "a refined point hangs on one, two or four others"
    from_ = np.stack([big.indices[big.indptr[:-1] + np.minimum(k * many // 4, many - 1)] for k in range(4)], 1)
    from_[: n] = np.arange(n)[:, None]  # the old points themselves
    under = from_[src].astype(np.int64)
    first = np.full(n, -1, np.int64)
    old = np.flatnonzero(src < n)
    first[src[old[::-1]]] = old[::-1]
    assert (first >= 0).all()
    # The way across the lines, as shares of the two edges it was measured with, so that it fits every body.
    way = np.einsum("nij,nj->ni", weave.back, np.einsum("nik,nk->ni", weave.t, U))
    states = answers(p)
    out = Pack()
    out.add("under", np.column_stack([under[:, 0], under[:, 1:] - under[:, :1]]))
    out.add("first", first)
    out.add("ring", weave.ring - np.arange(n)[:, None])
    out.add("way", np.clip(way, -400, 400), 0.02)
    out.add("lines", lines - np.round(np.median(lines, 0)), 1 / 256)
    out.add("apart", apart, 0.1)
    out.add("folds", np.clip(np.sqrt(np.column_stack([su, sv])), 0, 1), 1 / 255)  # how much shortening its lines were worked out from
    out.add("spare", spare, 1 / 512)
    # Slack skin is redder, and at these places the map of the resting colour, which is read from afar, does not show it yet (measured: +0.0 at the
    # knuckles of both people, against +0.8 e-folds of blood in close pictures of their hands).
    out.add("bare", np.clip(p["hand"] + p["finger"] + p["foot"] + p["toe"] + 0.6 * p["elbow"] + 0.4 * p["knee"], 0, 1), 1 / 255)
    out.add("shown", shown(p, spare), 1 / 255)
    red, bone = joints(body)
    out.add("tight", tight(p, bone), 1 / 255)
    out.add("loose", loose(p, spare), 1 / 512)
    out.add("redder", 0.6 * red, 1 / 512)  # e-folds of blood. The creases there account for part of the 0.8, and are drawn on their own
    out.add("face", np.clip(np.maximum(p["face"], p["head"]), 0, 1), 1 / 255)
    out.add("answers", np.column_stack([states[k] for k in REGIONS]), 1 / 255)
    out.add("lip", np.column_stack([p["lip"], seam(body, p), follows(body, p), np.where(body.hidden, 1.0, 0.0)]), 1 / 255)
    head = {"stamp": stamp({"way": np.clip(way, -400, 400), "apart": apart, "spare": spare}), "points": n, "vertices": len(src), "states": list(REGIONS), "oxygen": oxygen_tint(log)}
    size = out.write(HOME / "shared", head)
    log(f"[living] shared file {size / 1e3:.0f} kB in {time.monotonic() - t0:.0f}s")
    return head | {"bytes": size}


# ---------------------------------------------------------------- one person: their own lines, and what their pictures say about blood
WINDOW = 1024  # texels a side for the face, 0.24 mm each
SLACK, FULL, HEIGHT = 0.03, 0.14, 2.4  # The page holds the same numbers (living/passes.js)


DARK = 2.6  # how much darker (log) a line of a millimetre is, for lines whose darkness nobody measured
RIDGE = 0.35  # share of the raised skin beside a line that is drawn
HIGH = 2.5  # how much too low the folds read from predicted normals are, which smooth them (the expressions study, against the photographs themselves)
OWN = 6  # form of a person's own file; raised whenever the page has to read it in another way
MOST = 1.0  # a line never gets deeper than in its photograph
AXES = 40  # directions in which the face numbers of this person really vary
RULES = 24  # so many numbers a point say how far its lines are up, where films taught it
HEED, HOLD = 40.0, 10.0  # a photograph of a whole expression counts as much as so many pictures of films; and how dear large factors are
TINT = (0.66, 1.06, 1.25)  # colour of folds where a person's own pictures do not say (the expressions study, Ciara)
LOOK_AT = (("forehead", "Surprise", (100, 250, 300, 730)), ("brows", "Anger", (200, 390, 440, 590)), ("brows", "Sad", (200, 390, 440, 590)), ("nose", "Disgust", (380, 520, 430, 600)), ("crow's foot", "SmileTeeth", (300, 440, 170, 300)), ("crease", "SmileTeeth", (500, 760, 300, 450)), ("crease", "SmileTeeth", (500, 760, 570, 720)), ("crease", "Smile", (500, 760, 570, 720)), ("chin", "Sad", (730, 840, 400, 630)))
# What brings a line up, besides skin getting shorter across it: Poisson's ratio (skin pulled along a line gets narrower across it, which takes up slack),
# and the millimetres of skin and fat that a bend inwards presses together. The first pair is the best single one for both people measured so far; each
# patch of skin takes the pair that explains its photographs best, if that is better by a margin.
USUAL = (0.45, 3.0)
MIXES = [USUAL, *((n, t) for n in (0.0, 0.45, 0.9) for t in (1.0, 3.0, 6.0) if (n, t) != USUAL)]


def height_of(short: np.ndarray, apart: np.ndarray) -> np.ndarray:
    """Millimetres from valley to ridge if all slack went into waves this far apart. How it grows with the squeeze is read from the pictures of two people:
    nothing up to 3%, then evenly, and from about 15% on hardly any more, because by then the skin rolls up in broader shapes, which the face itself makes.
    Its size is that of a wave of height h and length l that is (pi h / l)^2 / 4 longer than its span, at 18%."""
    s = np.maximum(short - SLACK, 0)
    return HEIGHT * apart * s / np.sqrt(1 + (s / FULL) ** 2)


def stamp(t: dict[str, np.ndarray]) -> int:
    """A number for how the lines run and how much skin lies slack. A person's own lines only fit the shared file they were measured with."""
    return zlib.crc32(b"".join(np.rint(np.asarray(t[k]) / scale).astype("<i4").tobytes() for k, scale in (("way", 0.02), ("apart", 0.1), ("spare", 1 / 512))))


def tables(base: Path = HOME / "shared") -> dict[str, np.ndarray]:
    """The shared file read back, as the page reads it."""
    head, raw, out = json.loads(base.with_suffix(".json").read_text()), gzip.decompress(base.with_suffix(".bin").read_bytes()), {}
    for k, t in head["tables"].items():
        size, n, w = int(t["kind"][1]), t["count"], t["wide"]
        a = np.frombuffer(raw, np.uint8, size * n * w, t["at"]).reshape(w, size, n).transpose(0, 2, 1).tobytes()
        a = np.cumsum(np.frombuffer(a, t["kind"]).reshape(w, n).astype(np.int64), 1).T
        out[k] = a if t["scale"] == 1 else a * t["scale"]
    return out


def spoken_folds(name: str, sources: str) -> Path | None:
    """A stills build must not discover stale films from a previous run."""
    file = FOLDS / f"{name}_films.npz"
    if sources == "photos":
        return None
    if sources == "speech" and not file.is_file():
        raise FileNotFoundError(f"Missing measured speech folds for {name}")
    return file if file.is_file() else None


def poses(name: str, log=print, *, sources: str = "available") -> None:
    """The page's own code moves this person's face. A step of its own, because it needs Node, and what follows may run where there is none."""
    from . import folds

    moods = np.load(ROOT / "workspace/studies/expressions/folds" / f"{name}.npz", allow_pickle=True)["moods"]
    POSES.mkdir(parents=True, exist_ok=True)
    spoken = spoken_folds(name, sources)
    said = [{"raw": np.round(q, 4).tolist()} for q in np.load(spoken)["poses"]] if spoken is not None else []
    np.save(POSES / f"{name}.npy", folds.poses(name, [{}] + [{"moods": {str(m): 1}} for m in moods] + said).astype(np.float32))
    log(f"[living] {name}: rest, {len(moods)} expressions and {len(said)} pictures of films")


def ease(a: float, b: float, v: np.ndarray) -> np.ndarray:
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Face:
    """One person's moving face on the page, beside their expression photographs."""

    def __init__(self, name: str, log=print, *, sources: str = "available"):
        from . import folds
        from .detail import Fine
        from .model import Skin

        self.name, self.log = name, log
        z = np.load(ROOT / "workspace/studies/expressions/folds" / f"{name}.npz", allow_pickle=True)
        self.height, self.seen, self.moods, self.names = z["height"].astype(np.float32), z["seen"], [str(m) for m in z["moods"]], [str(m) for m in z["names"]]
        self.stronger = 1.0
        self.shade = z["shade"].astype(np.float32) if "shade" in z else None  # how much darker a line is than the skin around it (log, 0 or below)
        spoken = spoken_folds(name, sources)
        self.talk = None
        if sources == "speech" and self.shade is None:
            raise ValueError(f"Rebuild expression observations with shade for {name}")
        if spoken is not None and self.shade is not None:  # after the photographs, pictures of films: lines only, no colour
            q = self.talk = dict(np.load(spoken))
            poses_ = [{"moods": {m: 1}} for m in self.moods] + [{"raw": v} for v in q["poses"]]
            self.numbers, q["numbers"] = folds.numbers(name, poses_), folds.numbers(name, [{"raw": v} for v in q["small_poses"]])
            self.height, self.shade = (np.concatenate([a, q[k].astype(np.float32)]) for a, k in ((self.height, "height"), (self.shade, "shade")))
            self.seen, self.moods = np.concatenate([self.seen, q["seen"]]), self.moods + [str(n) for n in q["names"]]
        self.skin = Skin()
        self.fine = Fine(self.skin)
        self.sheet = sheet = folds.Sheet(self.skin, self.fine, tuple(z["window"]), self.height.shape[-1])
        self.x = np.load(POSES / f"{name}.npy").astype(np.float64)
        assert len(self.x) == len(self.moods) + 1, f"the poses of {name} are of an older kind: python -m thrum_pipeline.sculpt.joint.living poses {name}"
        self.shared, n = tables(), len(self.skin.index)
        self.of = stamp(self.shared)
        src = sheet.src[sheet.face]
        self.at = np.full(n, -1)
        old = src < n
        self.at[src[old]] = np.flatnonzero(old)
        self.ring = self.shared["ring"] + np.arange(n)[:, None]
        have = self.at >= 0
        self.ok = have & have[self.ring].all(1)
        # Shares of the points of the body model under each texel. New points of the refined mesh lie halfway between old ones.
        under = self.shared["under"].copy()
        under[:, 1:] += under[:, :1]
        rows = np.repeat(np.arange(len(src)), 4)
        self.mix = sp.csr_matrix((np.full(4 * len(src), 0.25), (rows, under[sheet.face].ravel())), (len(src), n))
        self.points, self.facing = np.zeros((2, len(self.x), n, 3))
        for k in range(len(self.x)):
            self.points[k, have], self.facing[k, have] = self.x[k][self.at[have]], sheet.normals(self.x[k])[self.at[have]]
        self.uv, count = np.zeros((n, 2)), np.zeros(n)
        for k in range(4):
            q = src[sheet.quads[:, k]]
            m = q < n
            np.add.at(self.uv, q[m], np.stack([sheet.uv[m, k, 0], 1 - sheet.uv[m, k, 1]], 1))
            np.add.at(count, q[m], 1)
        self.uv /= np.maximum(count, 1)[:, None]
        a, b, c, d = self.ring.T
        x = self.points[0]
        E = np.stack([x[a] - x[c], x[b] - x[d]], 1)
        N = np.cross(E[:, 0], E[:, 1])
        size = np.linalg.norm(N, axis=1)
        self.ok &= size > 1e-10
        self.edges, self.up = E, N / np.maximum(size, 1e-12)[:, None]

    def picture(self, f: np.ndarray) -> np.ndarray:
        """A field on the skin's points as the face's window of the layout."""
        return self.sheet.spread(self.mix @ f.reshape(len(f), -1)).squeeze()

    def eyes(self) -> list[np.ndarray]:
        """The skin around each eye, as pictures of the window."""
        return [self.picture((np.asarray(self.skin.groups[f"{s}_orbital_region"]) > 0.5) * 1.0) > 0.5 for s in ("left", "right")]

    def read(self, picture: np.ndarray) -> np.ndarray:
        """What a picture of the window shows at each point."""
        import cv2

        q = (self.uv * len(picture) - 0.5).astype(np.float32)
        return cv2.remap(picture, q[:, :1], q[:, 1:], cv2.INTER_LINEAR)[:, 0]

    def squeeze(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In each expression, for both directions across which lines may run: how much shorter the skin is and how much more it is bent inwards than at rest
        (1/mm), as (expression, point, direction). And how much larger its area is (log)."""
        a, b, c, d = self.ring.T
        U = np.einsum("ni,nij->nj", self.shared["way"], self.edges)
        U /= np.maximum(np.linalg.norm(U, axis=1), 1e-12)[:, None]
        T = np.stack([U, np.cross(self.up, U)], 1)
        D = np.einsum("nik,njk->nij", T, self.edges)
        D[~self.ok] = np.eye(2)
        back, short, hollow, area = np.linalg.inv(D), [], [], []
        for x, n in zip(self.points, self.facing):
            dx = np.einsum("nkj,nki->nji", back, np.stack([x[a] - x[c], x[b] - x[d]], 1))  # one resting step across the lines, where it leads now
            dn = np.einsum("nkj,nki->nji", back, np.stack([n[a] - n[c], n[b] - n[d]], 1))
            dx[~self.ok] = T[~self.ok]
            size = np.maximum((dx**2).sum(2), 1e-6)
            short.append(1 - np.sqrt(size))
            hollow.append(-(dn * dx).sum(2) / size * self.ok[:, None] / 1e3)
            area.append(0.5 * np.log(np.clip(size.prod(1) - (dx[:, 0] * dx[:, 1]).sum(1) ** 2, 1e-3, 1e3)))
        return np.stack(short[1:]), np.stack(hollow[1:]) - hollow[0], np.stack(area[1:])

    def along(self, lines: np.ndarray, blur) -> tuple[np.ndarray, np.ndarray]:
        """Turn the two directions in which the squeeze is measured, so that this person's photographed lines run across one or the other. The shared directions
        come from how bodies move in general, and a crease that runs between them, as from nose to mouth, would hardly feel any squeeze. Returns the angle
        for each point (radians, on the skin, from the first direction towards the second) and the first direction as a picture (double angle)."""
        import cv2

        a, b, c, d = self.ring.T
        J = np.stack([self.uv[a] - self.uv[c], self.uv[b] - self.uv[d]], 2)
        good = self.ok & (np.abs(np.linalg.det(J)) > 1e-12)
        way = self.shared["way"].copy()
        step = np.einsum("nij,nj->ni", J, way)
        step /= np.maximum(np.linalg.norm(step, axis=1), 1e-12)[:, None]
        # Lines have no sign, and either direction will do: so angles are averaged four times over, each line by how steep it is.
        c4 = s4 = total = 0
        for q in lines:
            gx, gy = (cv2.Sobel(blur(q, 0.3), cv2.CV_32F, *w) for w in ((1, 0), (0, 1)))
            e, c2, s2 = gx**2 + gy**2, gx**2 - gy**2, 2 * gx * gy
            total, c4, s4 = total + e, c4 + (c2**2 - s2**2) / np.maximum(e, 1e-12), s4 + 2 * c2 * s2 / np.maximum(e, 1e-12)
        total, c4, s4 = (blur(q.astype(np.float32), 2.5) for q in (total, c4, s4))
        floor = max(2.5 * float(np.median(total[self.sheet.on])), 2e-6)
        line = (self.read(c4) + 1j * self.read(s4)) / (self.read(total) + floor)
        z = line * np.conj((step[:, 0] + 1j * step[:, 1]) ** 4) + 0.12  # where no line is seen the shared direction stays
        phi = np.where(good, np.angle(z) / 4, 0)
        new = np.stack([np.cos(phi) * step[:, 0] - np.sin(phi) * step[:, 1], np.sin(phi) * step[:, 0] + np.cos(phi) * step[:, 1]], 1)
        way[good] = np.linalg.solve(J[good], new[good][..., None])[..., 0]
        # The same turn on the skin itself, which is what the page needs.
        old, now = (np.einsum("ni,nij->nj", w, self.edges) for w in (self.shared["way"], way))
        unit = lambda q: q / np.maximum(np.linalg.norm(q, axis=1), 1e-12)[:, None]
        angle = np.where(good, np.arctan2((unit(now) * unit(np.cross(self.up, old))).sum(1), (unit(now) * unit(old)).sum(1)), 0)
        self.shared["way"] = np.where(good[:, None], way, self.shared["way"])
        double = np.stack([new[:, 0] ** 2 - new[:, 1] ** 2, 2 * new[:, 0] * new[:, 1]], 1)
        double[~self.ok] = 0
        double = self.picture(double)
        return angle, double / np.maximum(np.linalg.norm(double, axis=2, keepdims=True), 1e-6)

    def gates(self, short: np.ndarray, hollow: np.ndarray, parts: np.ndarray, blur) -> tuple[np.ndarray, np.ndarray]:
        """What brings the lines of a place up, from which drive they show, and at which they show in full: what explains the photographs best, taken over
        about a centimetre of skin. parts: darkness of the lines (direction, expression, y, x). Returns the gate and the mix, both (point, direction, 2)."""
        from scipy.spatial import cKDTree

        gate, mix = np.zeros((*short.shape[1:], 2)) + (0.03, 0.18), np.zeros((*short.shape[1:], 2)) + USUAL
        face = np.flatnonzero(self.ok & (self.shared["face"].ravel() > 0.05) & (self.uv > 0).all(1) & (self.uv < 1).all(1))
        x = self.points[0, face] * 1e3
        d, near = cKDTree(x).query(x, k=24)
        w = np.exp(-((d / 4.5) ** 2))
        w /= w.sum(1, keepdims=True)
        pool = lambda q: (q[near] * w).sum(1)
        for j in (0, 1):
            p = np.stack([self.read(blur(v, 2.2))[face] for v in parts[j]])
            around = np.stack([pool(v) for v in p])
            most = np.maximum(around.max(0), 1e-4)
            count = 0.25 + 0.75 * around / most  # what is seen strongly has to be met more closely than what is not seen
            all_, best, found = np.maximum(pool((count * p * p).sum(0)), 1e-9), np.full(len(face), np.inf), np.zeros((4, len(face)))
            for nu, thick in MIXES:
                q = short[:, face, j] + nu * np.clip(short[:, face, 1 - j], -0.6, 0.6) + thick * hollow[:, face, j]
                dear = 0.02 * ((nu != USUAL[0]) + (thick != USUAL[1]))
                for a in (0.03, 0.05, 0.08, 0.12, 0.17, 0.23, 0.30):
                    for b in (0.05, 0.09, 0.14, 0.20, 0.28, 0.40):
                        g = np.clip((q - a) / b, 0, 1)
                        both, own = pool((count * g * p).sum(0)), pool((count * g * g).sum(0)) + 0.02
                        miss = 1 - both**2 / own / all_ + 0.03 * abs(np.log(b / 0.14)) + 0.25 * (a - 0.03) + dear
                        m = miss < best
                        best[m] = miss[m]
                        for kept, v in zip(found, (a, a + b, nu, thick)):
                            kept[m] = v
            much = most + 1e-3
            low, high, nu, thick = (pool(v * much) / pool(much) for v in found)
            gate[face, j], mix[face, j] = np.column_stack([low, high]), np.column_stack([nu, thick])
        return gate, mix

    def raised(self, parts: np.ndarray, double: np.ndarray, use: list[int]) -> dict:
        """How far the lines of each place are up, straight from the numbers that move the face, learned from the photographs `use` and all pictures of films.
        The squeeze of our own skin tells it only roughly: our skin is smoother than a real one and gives way elsewhere. parts: darkness of the lines
        (direction, picture, y, x). For every place, about 3 mm apart: a weighted sum of the numbers, nothing where that is below zero, and nothing at rest."""
        import cv2
        from scipy.spatial import cKDTree

        q, n, half = self.talk, len(self.ok), parts.shape[-1] // 2
        mm = 960 * 0.26 / half
        blur = lambda im, wide: cv2.GaussianBlur(im, (0, 0), wide / mm)
        less = lambda im: cv2.resize(im.astype(np.float32), (half, half), interpolation=cv2.INTER_AREA)
        face = np.flatnonzero(self.ok & (self.shared["face"].ravel() > 0.05) & (self.uv > 0).all(1) & (self.uv < 1).all(1))
        x = self.points[0, face] * 1e3
        left, spots, tree = np.ones(len(face), bool), [], cKDTree(x)
        for i in range(len(face)):
            if left[i]:
                spots.append(i)
                left[tree.query_ball_point(x[i], 3.2)] = False
        at = face[spots]
        # ---- how dark the lines are around each place in every picture
        dark, sure = [], []
        for k in range(len(use)):
            dark.append([self.read(blur(less(parts[j, k]), 2.6))[at] for j in (0, 1)])
            sure.append(self.read(less(self.seen[use[k]] / 255))[at])
        two, eyes = less(double[..., 0]), [less(e) > 0.5 for e in self.eyes()]
        two = np.dstack([two, less(double[..., 1])])
        for im, w in zip(q["small"], q["small_seen"]):
            w = cv2.resize(w.astype(np.float32) / 255, (half, half))
            d = im.astype(np.float32) / 250 * within(w, mm, eyes)
            d *= ease(0.010, 0.028, blur(d, 1.2)) * self.stronger
            gx, gy = (cv2.Sobel(blur(d, 0.5), cv2.CV_32F, *s) for s in ((1, 0), (0, 1)))
            lean = np.clip(0.5 + 0.75 * blur((gx**2 - gy**2) * two[..., 0] + 2 * gx * gy * two[..., 1], 1.6) / (blur(gx**2 + gy**2, 1.6) + 1e-9), 0, 1)
            dark.append([self.read(blur((d * s).astype(np.float32), 2.6))[at] for s in (lean, 1 - lean)])
            sure.append(self.read(w)[at])
        dark, sure = np.array(dark).transpose(1, 0, 2).astype(np.float64), np.array(sure)
        # ---- one sum of numbers for each place and direction
        F = np.concatenate([self.numbers[use], q["numbers"]])
        axes = np.linalg.svd(F, full_matrices=False)[2][:AXES]
        X = np.c_[F @ axes.T, np.ones(len(F))]
        weigh = np.maximum(sure, 0.05) * np.r_[[HEED if "@" not in self.moods[k] else 1.0 for k in use], np.ones(len(q["numbers"]))][:, None]
        rest = np.eye(len(X[0]))[-1:]
        A, W = np.concatenate([X, rest]), []
        for t in dark:
            t, s = np.concatenate([t, 0 * t[:1]]), np.concatenate([weigh, 0 * weigh[:1] + 300])
            up = np.ones_like(t, bool)
            up[-1] = False
            for _ in range(12):
                w = np.linalg.solve(np.einsum("nv,ni,nj->vij", s * up, A, A, optimize=True) + np.diag([HOLD] * (len(rest[0]) - 1) + [1e-3]), np.einsum("nv,ni->vi", s * up * t, A, optimize=True)[..., None])[..., 0]
                p = A @ w.T
                new = (p > 0) | (t > 0.02)  # what is below zero counts as nothing, and where nothing is seen that is right
                new[-1] = p[-1] > 0
                if (new == up).mean() > 0.9995:
                    break
                up = new
            W.append(w)
        W = np.stack(W, 1)  # place, direction, numbers
        most = np.maximum(np.einsum("vjd,nd->nvj", W, X).max(0), 0.02)  # where the lines are at their darkest they are up all the way
        W /= most[..., None]
        d, near = cKDTree(x[spots]).query(x, k=8)
        g = np.exp(-((d / 3.0) ** 2))
        W = np.einsum("vk,vkjd->vjd", g / g.sum(1, keepdims=True), W[near]).reshape(2 * len(face), -1)
        # ---- as few numbers a point as will do
        size = np.r_[np.sqrt((X[:, :-1] ** 2).mean(0)), 1]
        u, v, w = np.linalg.svd(W * size, full_matrices=False)
        u, w = (u * v)[:, :RULES], w[:RULES] / size
        step = np.abs(u).max(0) / 127
        up = np.zeros((n, 2, RULES))
        up[face] = np.rint(u / step).reshape(len(face), 2, RULES)
        rule = np.c_[w[:, :-1] @ axes, w[:, -1]] * step[:, None]
        say = lambda F: np.clip(np.einsum("vjk,kn->nvj", up, rule @ np.c_[F, np.ones(len(F))].T) - 0.01, 0, MOST)
        whole = np.clip(np.einsum("ud,nd->nu", W, X), 0, 1)
        self.log(f"[living] {self.name}: what raises the lines was learned from {len(X)} pictures at {len(at)} places; kept as {RULES} numbers a point it is off by {np.abs(say(F)[:, face].reshape(len(F), -1) - whole).max(1).mean():.3f} at worst; at rest {say(0 * F[:1]).max():.3f}", flush=True)
        return {"up": up, "rule": rule, "now": say(self.numbers)}

    def areas(self) -> np.ndarray:
        """The parts of a face that fold as one, as a number for each texel: forehead with the brows, nose, either eye, either cheek with its side of the mouth,
        and the middle of the mouth with the chin. A fold hardly ever runs from one into the next."""
        import cv2

        g, x = {k: np.asarray(v, float) for k, v in self.skin.groups.items() if np.asarray(v).ndim == 1}, self.points[0, :, 0]
        mouth = np.maximum(g["upper_lip_region"], g["lower_lip_region"])
        of = lambda side, names: sum(g[f"{side}_{k}_region"] for k in names)
        parts = [g["forehead_region"] + g["middle_brow_region"] + of("left", ["brow"]) + of("right", ["brow"]), g["nose_region"]]
        for side, to in (("left", 1), ("right", -1)):
            parts += [of(side, ["orbital", "temple"]), of(side, ["cheek", "infraorbital", "zygomatic", "parotid"]) + mouth * (to * x > 0.012)]
        parts.append(g["chin_region"] + mouth * (np.abs(x) <= 0.012))
        mm = 960 * 0.26 / self.sheet.size
        return np.stack([cv2.GaussianBlur(self.picture(np.clip(q, 0, 1)).astype(np.float32), (0, 0), 1.5 / mm) for q in parts]).argmax(0)

    def learn(self, dark: np.ndarray, high: np.ndarray, use: list[int]) -> dict:
        """One set of lines for each of two directions, and what brings each place of them up, from the photographs `use`. Then what every expression would
        show of them. dark, high: how dark and how deep the lines of each photograph are."""
        import cv2

        size, mm = dark.shape[-1], 960 * 0.26 / dark.shape[-1]
        blur = lambda im, wide: cv2.GaussianBlur(im, (0, 0), wide / mm)
        way = self.shared["way"]
        turn, double = self.along(dark[use], blur)
        short, hollow, area = self.squeeze()
        self.shared["way"] = way
        lean = []
        for q in dark[use]:  # 1 for lines that run across the first direction, 0 for those across the second
            gx, gy = (cv2.Sobel(blur(q, 0.3), cv2.CV_32F, *w) for w in ((1, 0), (0, 1)))
            same = blur((gx**2 - gy**2) * double[..., 0] + 2 * gx * gy * double[..., 1], 1.6)
            lean.append(np.clip(0.5 + 0.75 * same / (blur(gx**2 + gy**2, 1.6) + 1e-9), 0, 1))
        lean = np.stack(lean)
        parts, relief = np.stack([dark[use] * lean, dark[use] * (1 - lean)]), np.stack([high[use] * lean, high[use] * (1 - lean)])
        if self.talk is None:
            gate, mix = self.gates(short[use], hollow[use], parts, blur)
            drive = short + mix[..., 0] * np.clip(short[..., ::-1], -0.6, 0.6) + mix[..., 1] * hollow
            now, by = np.clip((drive - gate[..., 0]) / (gate[..., 1] - gate[..., 0]), 0, MOST), {}
        else:
            gate, mix, by = *(np.zeros((*short.shape[1:], 2)) + v for v in ((0.03, 0.18), USUAL)), self.raised(parts, double, use)
            now = by["now"]
        # At full strength the lines are those of one picture, the clearest: no two pictures have them in quite the same place, and a mean of several is a smear
        # or has twice as many. That is decided for each part of the face as a whole. A line that one expression makes, and others that
        # squeeze the same place as much do not, must not appear in full in all of them: its strength is what explains all pictures at once.
        maps, drawn = np.zeros((size, size, 4), np.float32), np.zeros_like(dark)  # height one way and the other (mm), darkness one way and the other (log)
        for j in (0, 1):
            every = np.stack([self.picture(q) for q in now[..., j]])
            g = every[use]
            say = np.stack([blur(q, 3.0) for q in parts[j]])
            patch, w, chosen = self.areas(), np.zeros_like(say), []
            # The one whose lines say most about all the others: raised by the rule, they lie nearest to what every picture shows.
            near = np.stack([blur(q, 1.6) for q in parts[j]])
            film = [self.moods[k].split("@")[0] for k in use]
            each = np.array([1 / film.count(f) for f in film], np.float32)[:, None, None]  # many pictures of one film are one witness
            both, own = (each * near * g).sum(0), (each * g * g).sum(0)
            total = lambda q: np.bincount(patch.ravel(), q.ravel(), patch.max() + 1)
            full = [q / np.maximum(v, 0.35) for q, v in zip(near, g)]
            told = np.array([total(both * q) ** 2 / np.maximum(total(own * q * q), 1e-9) for q in full])
            for r in range(patch.max() + 1):
                best = told[:, r].argmax()
                w[best] += blur((patch == r).astype(np.float32), 1.2)
                share = 100 * told[:, r] / max(total((each * near**2).sum(0))[r], 1e-9)
                chosen.append(("forehead", "nose", "left eye", "left cheek", "right eye", "right cheek", "chin")[r] + " " + " or ".join(f"{self.moods[use[k]]} ({share[k]:.0f}%)" for k in np.argsort(-share)[:3]))
            self.log(f"[living] {self.name}: lines {('one way', 'and the other')[j]} are taken from " + ", ".join(chosen), flush=True)
            w /= np.maximum(w.sum(0), 1e-6)
            there = np.maximum((w * g).sum(0), 0.35)
            fair = blur((g * say).sum(0), 2.0) / np.maximum(blur((g * g).sum(0), 2.0), 0.02)
            much = np.clip(fair * there / np.maximum((w * say).sum(0), 1e-3), 0.1, 1) * ease(0.008, 0.022, say.max(0)) / there
            maps[..., j], maps[..., 2 + j] = (w * relief[j]).sum(0) * much, (w * parts[j]).sum(0) * much
            drawn += every * maps[..., 2 + j]
        p, q = (np.stack([blur(v, 3.0) for v in w[use]]) for w in (dark, drawn))
        pp, pq, qq = (blur(v.sum(0), 7.0) + 1e-5 for v in (p * p, p * q, q * q))
        # And as strong as in all pictures together. The best fit alone is too faint, by as much as the lines of different pictures lie beside each other.
        even = np.clip(pq / qq / np.clip(pq / np.sqrt(pp * qq), 0.7, 1), 0.4, 1.6)
        # But nowhere darker than the darkest that any photograph shows within a millimetre of there.
        most, ours = blur(dark[use].max(0), 1.0), blur((drawn[use] * even).max(0), 1.0)
        even = even / np.maximum(blur(cv2.dilate(np.clip(ours / np.maximum(most, 0.02), 1, 3), np.ones((5, 5))), 0.7), 1)
        return {**by, "turn": turn, "gate": gate, "mix": mix, "maps": maps * even[..., None], "drawn": drawn * even, "short": short, "area": area}

    def colours(self, pictures: Path) -> np.ndarray:
        """Each photograph laid onto the skin, as log light: the resting one first, then the expressions."""
        import cv2

        from . import folds
        from .expression_library import READS
        from .skin import to_linear

        r = dict(np.load(READS / f"{pictures.name}.npz"))
        seen, out = folds.Seen(self.skin, self.fine, self.sheet, r, self.x[0]), []
        for k, name in enumerate([seen.names[seen.calm], *self.names]):
            i = seen.names.index(name)
            cam, left, px = seen.camera(i, self.x[k], self.x[0], lambda *a, **q: None)
            big = pictures / f"{name.removesuffix('_half')}.png"
            im = cv2.imread(str(big if big.exists() else pictures / f"{name}.png"))[..., ::-1]
            scale = im.shape[1] / float(r["size"][0])
            shift = seen.everywhere(left, self.x[k])
            spot = self.sheet.spread(folds.through(self.x[k], cam) + shift * px) * scale
            im = cv2.GaussianBlur(im, (0, 0), 0.24 * px * scale / 2.5)  # a texel is wider than a pixel
            got = cv2.remap(im.astype(np.float32), spot[..., 0].astype(np.float32), spot[..., 1].astype(np.float32), cv2.INTER_LINEAR)
            out.append(np.log(np.maximum(to_linear(got), 2e-3)).astype(np.float32))
        return np.stack(out)


def within(seen: np.ndarray, mm: float, eyes: list[np.ndarray]) -> np.ndarray:
    """Where a dark line in a photograph is a fold, 0 to 1. Rims of lids, lips and nostrils are edges of the face, not folds of its skin, so nothing within 4 mm
    of a hole counts, and on the outer side of an eye nothing within 8.5 mm, because lashes reach that far over the skin there. Where a cheek or a temple
    merely turns away from the camera there is no rim, and lines count nearly up to it: crow's feet lie there. eyes: the skin around each eye."""
    import cv2

    blind = seen <= 0.2
    _, part = cv2.connectedComponents(blind.astype(np.uint8))
    outside = np.isin(part, np.setdiff1d(np.unique(np.r_[part[0], part[-1], part[:, 0], part[:, -1]]), [0]))
    away = lambda q: cv2.distanceTransform((~q).astype(np.uint8), cv2.DIST_L2, 5) * mm
    x, at = np.arange(seen.shape[1]), [float(np.nonzero(e)[1].mean()) for e in eyes]
    need = np.full(seen.shape, 4.0)
    for e, c in zip(eyes, at):
        need = np.maximum(need, (4 + 4.5 * ease(2, 9, (x - c) * np.sign(c - np.mean(at)) * mm)) * (away(e) < 12))
    return (ease(-0.8, 0.8, away(blind & ~outside) - need) * ease(0.6, 1.8, away(outside))).astype(np.float32)


def person(name: str, pictures: Path, log=print, check: bool = False, *, sources: str = "available") -> dict:
    """One character's own file: the lines their face folds along, from which squeeze on each shows, how a fold is coloured, and how blood follows stretch."""
    import cv2

    from .skin import Table, save_picture

    cv2.setNumThreads(2)
    t0 = time.monotonic()
    f = Face(name, log, sources=sources)
    size, mm, moods = f.height.shape[-1], 960 * 0.26 / f.height.shape[-1], f.moods
    blur = lambda im, wide: cv2.GaussianBlur(im, (0, 0), wide / mm)
    on, apart = f.sheet.on, f.picture(f.shared["apart"][:, 0]).astype(np.float32)
    # ---- the lines of all photographs
    seen = f.seen.astype(np.float32) / 255
    inner = np.stack([within(q, mm, f.eyes()) for q in seen])
    seen *= inner
    high = np.clip(np.nan_to_num(f.height), -0.6, 0.6)
    dark = (np.clip(-np.nan_to_num(f.shade), 0, 1) if f.shade is not None else DARK * np.maximum(-high, 0)) * inner
    # The reading leaves out what the shape of the face shades by itself. On the page it shades less than was reckoned there, and the lines have to make up
    # for it: how much was measured on the page (lacks.py), if it has been.
    more_ = POSES / f"{name}_deeper.npz"
    if more_.exists():
        z = np.load(more_)
        at = {str(m): k for k, m in enumerate(z["moods"])}
        usual = z["deeper"].astype(np.float32).mean(0)  # for pictures nobody has looked at in that way, such as those of films
        f.stronger = cv2.resize(usual, (size // 2, size // 2), interpolation=cv2.INTER_LINEAR)
        dark = np.minimum(dark * np.stack([cv2.resize(z["deeper"][at[m]].astype(np.float32) if m in at else usual, dark.shape[2:0:-1], interpolation=cv2.INTER_LINEAR) for m in moods]), 1)
    log(f"[living] {name}: " + ("lines as dark as the page needs them" if more_.exists() else "nobody has looked yet how dark the page needs the lines"))
    dark *= ease(0.010, 0.028, np.stack([blur(q, 1.2) for q in dark]))  # what is fainter is the grain of the picture
    # The swelling beside a line is in the shape of the face already, and would shine a second time. Broad hollows and bulges far from any line are left out.
    high = HIGH * np.where(high < 0, high, RIDGE * high) * inner * ease(0.006, 0.025, np.stack([blur(q, 2.0) for q in dark]))
    dark, high = dark.astype(np.float32), high.astype(np.float32)
    # ---- what our own face does there in the same expression, and the lines that go with it
    every = list(range(len(moods)))
    got = f.learn(dark, high, every)
    maps, drawn, short, area = (got[k] for k in ("maps", "drawn", "short", "area"))
    told = lambda p, q, wide: 1 - sum(((blur(a, wide) - blur(b, wide)) ** 2).sum() for a, b in zip(p, q)) / sum((blur(a, wide) ** 2).sum() for a in p)
    met = told(dark, drawn, 1.5)
    if check:
        unseen = np.stack([f.learn(dark, high, [i for i in every if i != k])["drawn"][k] for k in every])
        log(f"[living] {name}: of a photograph that was left out, the others and our own squeeze explain {100 * told(dark, unseen, 2.5):.0f}%: " + ", ".join(f"{m} {100 * told(dark[k : k + 1], unseen[k : k + 1], 2.5):.0f}" for k, m in enumerate(moods)))
    pairs = np.stack([np.stack([blur(q, 2.2)[::6, ::6] for q in v]).reshape(len(moods), -1) for v in (dark, drawn)])
    pairs = pairs[:, :, pairs[0].max(0) > 0.03]
    each = [float(np.corrcoef(pairs[0, :, i], pairs[1, :, i])[0, 1]) for i in range(pairs.shape[2]) if pairs[1, :, i].std() > 1e-6]
    log(f"[living] {name}: our own squeeze explains {100 * met:.0f}% of the lines in {len(moods)} photographs; place by place the correlation over the expressions is {np.median(each):.2f} (median)")
    says = []
    for place, mood, (top, bottom, left, right) in LOOK_AT:
        k = moods.index(mood)
        p, q = (v[k, top:bottom, left:right] for v in (dark, drawn))
        line = p > 0.1
        if line.sum() > 120:
            says.append(f"{place} in {mood} {p[line].mean():.2f}/{q[line].mean():.2f}")
    log(f"[living] {name}: darkness of lines in the photographs and as drawn (log): " + ", ".join(says))
    # ---- for people without such pictures: what share of all slack shows as folds on the bony parts of a face
    g = {k: np.asarray(v) > 0.5 for k, v in f.skin.groups.items() if np.asarray(v).ndim == 1}
    bone = (f.picture(((g["forehead_region"] | g["middle_brow_region"]) & f.ok) * 1.0) > 0.6) & (inner.min(0) > 0.5)
    asked = np.stack([height_of(f.picture(q.max(1)).astype(np.float32), apart) for q in short])[:, bone]
    seen_ = np.stack([3.4 * np.sqrt(blur(q**2, 3.5)) for q in high])[:, bone]  # a rounded wave is about 3.4 times as high, from valley to ridge, as its rms
    gain = float((asked * seen_).sum() / (asked**2).sum())
    log(f"[living] {name}: on bone, folds have {gain:.2f} of the height that all slack would make")
    # ---- colour: how a fold is tinted, and how much blood goes with stretch
    col = f.colours(pictures)
    more = col[1:] - col[:1]
    fine, flat = np.stack([m - blur(m, 4.0) for m in more]), np.stack([blur(q, 4.0) - q for q in dark])
    # Two readings of the same picture may lie up to half a millimetre apart, which blurs one against the other. Patch by patch the best fit is taken.
    side, reach, tint, fits = 48, 3, np.zeros(3), []
    for k in range(len(more)):
        for y in range(reach, size - side - reach, side // 2):
            for x in range(reach, size - side - reach, side // 2):
                h = flat[k, y : y + side, x : x + side]
                if inner[k, y : y + side, x : x + side].min() < 0.95 or h.std() < 0.03:
                    continue
                tries = [fine[k, y + dy : y + dy + side, x + dx : x + dx + side] for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)]
                r = [np.corrcoef(h.ravel(), q.mean(-1).ravel())[0, 1] for q in tries]
                fits.append(max(r))
                tint += (h[..., None] * tries[int(np.argmax(r))]).sum((0, 1))
    tint = tint / tint.mean() if len(fits) > 5 and (tint > 0).all() else np.array(TINT)
    log(f"[living] {name}: a fold darkens red, green and blue as {np.round(tint, 2)}, from {len(fits)} patches, median correlation {np.median(fits) if fits else 0:.2f}")
    about = ROOT / "web/public/lab/skin" / name / "skin.json"
    about = json.loads(about.read_text()) if about.exists() else log(f"[living] {name}: the skin study has not been here yet, so blood is read as on usual light skin") or {"melanin_pct": 1.5, "blood_pct": 1.5}
    table, m, b = Table(), np.log(about["melanin_pct"] / 100), np.log(about["blood_pct"] / 100)
    look = lambda q: np.log(table(np.array([m]), np.array([q]))[0] + 0.0278)
    step = (look(b + 0.2) - look(b - 0.2)) / 0.4  # colour change for one e-fold of blood
    grey = np.ones(3) / np.sqrt(3)
    pure = step - (step @ grey) * grey  # light and shade change all colours alike; what is left is blood
    blood = np.stack([blur((q @ pure).astype(np.float32) * (s > 0.4), 3.0) / np.maximum(blur((s > 0.4).astype(np.float32), 3.0), 0.05) for q, s in zip(more, seen)]) / float(pure @ pure)
    # Patches of a centimetre, well away from the rims and off the lips. A whole picture may be a little redder than the resting one, so each is counted from its own middle.
    use = cv2.erode((on & (f.picture((f.shared["lip"][:, 1] > 0.05) * 1.0) < 0.1)).astype(np.uint8), np.ones((25, 25))) > 0
    use, A, B = use[24::48, 24::48], [], []
    for k in range(len(more)):
        a, b, s = (v[24::48, 24::48] for v in (blur(f.picture(area[k] * f.ok).astype(np.float32), 5.0), blur(blood[k], 4.0), seen[k]))
        keep = use & (s > 0.7) & (np.abs(b) < 1.2)
        A, B = [*A, a[keep] - np.median(a[keep])], [*B, b[keep] - np.median(b[keep])]
    A, B = np.concatenate(A), np.concatenate(B)
    slope = float((A - A.mean()) @ (B - B.mean()) / ((A - A.mean()) @ (A - A.mean())))
    log(f"[living] {name}: blood in the pictures against area, both as logs: slope {slope:.2f}, correlation {np.corrcoef(A, B)[0, 1]:.2f}, {len(A)} patches")
    flush = {q: {} for q in moods[: len(more)]}
    spots = {"cheeks": g["left_cheek_region"] | g["right_cheek_region"], "forehead": g["forehead_region"], "nose": g["nose_region"], "chin": g["chin_region"], "between brows": g["middle_brow_region"]}
    for part, where in spots.items():
        z = f.picture(where * 1.0) > 0.6
        for k, q in enumerate(moods[: len(more)]):
            v = blood[k][z & (seen[k] > 0.4)]
            flush[q][part] = round(float(np.median(v)), 2) if len(v) > 300 else None
    log(f"[living] {name}: change of blood in the pictures (log): " + "; ".join(f"{q} " + ", ".join(f"{p_} {v:+.2f}" for p_, v in r.items() if v is not None) for q, r in flush.items()))
    # ---- the files
    out = HOME / name
    out.mkdir(parents=True, exist_ok=True)
    rise = np.abs(maps[..., :2])
    span = float(np.clip(np.quantile(rise[rise > 0.02], 0.998), 0.1, 1.5)) if (rise > 0.02).any() else 1.0
    code = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8)
    save_picture(np.dstack([code(128 + 127 * maps[..., 0] / span), code(128 + 127 * maps[..., 1] / span), code(255 * maps[..., 2]), code(255 - 255 * maps[..., 3])]), out / "lines.webp", exact=True)
    # Where the photographs speak, the page's own pattern of lines is silent.
    mine = np.clip(2 * f.read(np.clip(blur(on.astype(np.float32) * inner.max(0), 1.0), 0, 1)) - 1, 0, 1) * f.ok * (f.uv > 0).all(1) * (f.uv < 1).all(1)
    pack, rest = Pack(), mine[:, None] <= 0
    pack.add("own", mine, 1 / 255)
    pack.add("turn", np.where(rest[:, 0], 0, got["turn"]), 1 / 64)
    pack.add("gate", np.where(rest, 0, got["gate"].reshape(-1, 4)), 1 / 500)
    pack.add("mix", np.where(rest, 0, got["mix"].reshape(-1, 4)), 1 / 100)
    if "rule" in got:  # what raises the lines: numbers of the face, not the squeeze of the skin
        pack.add("up", np.where(rest, 0, got["up"].reshape(-1, 2 * RULES)))
    head = {"form": OWN, **({"rule": np.round(got["rule"], 8).tolist()} if "rule" in got else {}), "of": f.of, "window": [0.12, 0.09, 0.26], "lines": "lines.webp", "span": round(span, 4), "gain": round(gain, 3), "tint": np.round(tint, 3).tolist(), "blood_for_area": round(slope, 3), "explained": round(float(met), 3), "blood_in_pictures": flush, "from": f.names}
    size_ = pack.write(out / "own", head)
    log(f"[living] {name}: lines and {size_ / 1e3:.0f} kB written in {time.monotonic() - t0:.0f}s")
    return head | {"maps": maps, "dark": dark, "drawn": drawn, "blood": blood}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("shared", help="the file every character shares")
    p = sub.add_parser("poses", help="where the page puts one character's face in each expression")
    p.add_argument("name", help="the character's id in the viewer")
    c = sub.add_parser("person", help="one character's own lines and what their photographs say, once `folds` of the expressions study has measured them, and after `poses`")
    c.add_argument("name", help="the character's id in the viewer")
    c.add_argument("--pictures", type=Path, required=True)
    c.add_argument("--check", action="store_true", help="also leave out each photograph in turn and see how well the others foretell it")
    for command in (p, c):
        command.add_argument("--sources", choices=("photos", "speech", "available"), default="available",
                             help="Use photographs alone, require the actor's speaking observations too, or discover them")
    a = ap.parse_args()
    if a.do == "shared":
        shared()
    elif a.do == "poses":
        poses(a.name, sources=a.sources)
    else:
        person(a.name, a.pictures, check=a.check, sources=a.sources)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
