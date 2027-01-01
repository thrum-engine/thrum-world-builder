"""The named expressions every character can make, as Google's face numbers.

Two shared sources, both free to ship. Whole expressions were read from the four sample clips that come with Google's GNM (generated people,
Apache 2.0). Single movements, such as one brow going up, are asked of the head model itself: of all faces in which these places move this
far and those stay put, take the most likely one. On top of that, `own` reads a character's own way of smiling from pictures of them, and
those replace the shared ones for that character.

Every expression is kept in five channels, because a face does not move as one piece: brows, lids, face (corners, cheeks, nose),
lips (how far they part and push out) and jaw. Speech takes over the last two and leaves the rest.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ...contract import ROOT
from ...gnm.body_adapter import GNMBodyAdapter
from .eyes import lid_edges, sphere
from .face_reader import HEAD
from .model import Skin

CHANNELS = ("brows", "lids", "face", "lips", "jaw")
EYES, LOW, ALL = (0, 200), (200, 350), 383
JAW_MM = 40.0  # how far the front teeth part at JawOpen = 1
READS = ROOT / "workspace" / "studies" / "expressions" / "read"  # read faces: the four sample clips, and one file per character

# Expression: the frames it was seen in, by sample clip. Several people where several show it, so no one person's habit becomes the rule.
SEEN = {
    "SmileTeeth": (("set_01", 56, 64), ("set_03", 88, 92), ("set_04", 69, 80)),
    "Laugh": (("set_02", 69, 75),),
    "Surprise": (("set_01", 17, 21), ("set_02", 56, 58), ("set_03", 28, 31)),
    "Frown": (("set_02", 18, 24),),
    "Kiss": (("set_04", 21, 26),),
    "Scrunch": (("set_03", 43, 47),),
    "Yawn": (("set_03", 17, 20),),
}
REST = {"set_01": (6, 12), "set_02": (3, 12), "set_03": (0, 6), "set_04": (0, 2)}
SMILING_AT_REST = {"set_01": 0.0, "set_04": 0.4}  # share of the resting mouth to subtract, where a clip never shows it relaxed
# The end of a picture's file name, and the expression it shows. Each picture needs a "neutral" one of the same person beside it.
PICTURED = {"smile_teeth": "SmileTeeth", "smile_soft": "Smile", "laugh": "Laugh", "surprise": "Surprise", "sad": "Sad", "worry": "Worry", "anger": "Anger",
            "disgust": "Disgust", "doubt": "Doubt", "smirk": "Smirk", "pucker": "Kiss"}
ALSO = ("neutral", "neutral_34", "neutral_34r", "jaw_open", "eyes_closed")  # these help to find the head's shape and the lens
# More pictures of the same expression may follow, from other sides (_34, _34r, _right45) or drawn again (_s1, _s2): they are averaged. One picture
# predicts a smile nobody has seen no better than the shared shape does; the average of a few does. Each is compared with the resting face from its side.
VIEWS = {None: "neutral", "_34": "neutral_34", "_34r": "neutral_34r", "_right45": "neutral_34r"}
ALIKE = 0.4  # but only pictures that go the same way as the first one count; a smirk to the other side would cancel it out
TOUCHING_MM = 1.5  # lips that part by less than this in a picture count as closed, and are closed exactly
WORST_MM = 0.9  # a picture is used if its points fit at least this well, and if it shows the movement its expression is known by:
MUST = {"Smile": {"corners out": 2}, "SmileTeeth": {"corners out": 3, "lips part": 3}, "Laugh": {"jaw drops": 6, "lips part": 8}, "Surprise": {"brows up": 2}, "Sad": {"corners up": -1.5},
        "Worry": {"brows tilt": 1}, "Anger": {"inner brows up": -1}, "Disgust": {"nose up": 1}, "Kiss": {"corners out": -2}}  # mm; below zero means at least that far the other way


@dataclass
class Places:
    """Named places on the head model, found on its average face. The same vertices on every character."""

    at: dict = field(default_factory=dict)
    mean: np.ndarray | None = None
    basis: np.ndarray | None = None  # mm per number, (383, V, 3)

    @classmethod
    def find(cls, skin: Skin) -> "Places":
        ad: GNMBodyAdapter = skin.adapter
        x, g = ad.template_vertices, {k: v > 0.5 for k, v in ad.vertex_groups.items()}
        outer = np.zeros(len(x), bool)
        outer[skin.index[~skin.cavity]] = True
        front = np.flatnonzero(outer & g["hockey_mask"])
        near = lambda p, k=front: int(k[np.argmin(np.linalg.norm(x[k] - p, axis=1))])
        P: dict = {}
        for side, S, sx in (("left", "Left", 1), ("right", "Right", -1)):
            eyeball = x[ad.vertex_groups[f"{side}_eye"] > 0.5]
            up, low = (skin.index[k] for k in lid_edges(skin, x[skin.index], sphere(eyeball)[0], side))
            for name, edge in (("lidUp", up), ("lidLow", low)):
                for part, t in (("In", 0.25), ("", 0.5), ("Out", 0.75)):
                    P[name + part + S] = int(edge[round(t * (len(edge) - 1))])
            a, b = x[up[0]], x[up[-1]]
            mid = (a + b) / 2
            P["cornerIn" + S], P["cornerOut" + S] = int(up[0]), int(up[-1])
            P["browIn" + S], P["browMid" + S], P["browOut" + S] = near(a + [-0.002 * sx, 0.021, 0.006]), near(mid + [0, 0.025, 0.004]), near(b + [0.002 * sx, 0.019, 0])
            P["cheek" + S], P["bag" + S] = near(mid + [0.004 * sx, -0.030, 0]), near(mid + [0, -0.017, 0.002])
        lips = np.flatnonzero(outer & (g["upper_lip"] | g["lower_lip"]))
        P["mouthLeft"], P["mouthRight"] = int(lips[np.argmax(x[lips, 0])]), int(lips[np.argmin(x[lips, 0])])
        for i, dx in enumerate((-0.016, -0.011, -0.0055, 0, 0.0055, 0.011, 0.016)):
            for name, lip, pick in (("rimUp", "upper_lip", np.argmin), ("rimLow", "lower_lip", np.argmax)):
                k = np.flatnonzero(outer & g[lip] & (abs(x[:, 0] - dx) < 0.0022))
                P[f"{name}{i}"] = int(k[pick(x[k, 1])])
        for name, lip, pick in (("lipTop", "upper_lip", np.argmax), ("lipBottom", "lower_lip", np.argmin)):
            k = np.flatnonzero(outer & g[lip] & (abs(x[:, 0]) < 0.0022))
            P[name] = int(k[pick(x[k, 1])])
        line = front[abs(x[front, 0]) < 0.002]
        under = line[x[line, 1] < x[P["lipBottom"], 1] - 0.006]
        P["chin"], P["nose"] = int(under[np.argmax(x[under, 2])]), int(front[np.argmax(x[front, 2])])
        for S, sx in (("Left", 1), ("Right", -1)):
            P["alar" + S] = near(np.array([0.0165 * sx, x[P["lipTop"], 1] + 0.020, x[front, 2].max() - 0.022]))
            P["puff" + S] = near(np.array([0.045 * sx, x[P["mouthLeft"], 1] + 0.004, x[P["mouthLeft"], 2] - 0.018]))
        teeth = np.flatnonzero(g["lower_teeth_and_gums"])
        P["tooth"] = int(teeth[np.argmax(x[teeth, 2] + 0.5 * x[teeth, 1])])
        return cls(P, x, ad.expression_basis * 1e3)

    def rows(self, wanted) -> np.ndarray:
        """How each of the 383 numbers moves each (place, axis), in mm."""
        return np.array([self.basis[:, self.at[p], "xyz".index(a)] for p, a in wanted])

    def ask(self, want: dict, hold=(), span=(0, ALL), sure: float = 0.25, loose: float = 1.5) -> np.ndarray:
        """The most likely face in which `want` {(place, axis): mm} happens and every place in `hold` stays about where it is."""
        keep = [(p, a) for p in hold for a in "xyz"]
        A = self.rows([*want, *keep])[:, span[0] : span[1]]
        spread = np.r_[np.full(len(want), sure), np.full(len(keep), loose)]
        out = np.zeros(ALL)
        out[span[0] : span[1]] = A.T @ np.linalg.solve(A @ A.T + np.diag(spread**2), np.r_[list(want.values()), np.zeros(len(keep))])
        return out

    def redo(self, psi: np.ndarray, wanted: list, hold: list, span) -> np.ndarray:
        """The part of a face that explains how `wanted` (place, axis) pairs move in it, with the places in `hold` still."""
        return self.ask(dict(zip(wanted, self.rows(wanted) @ psi)), hold, span, sure=0.3, loose=0.6)


SIDES = ("Left", "Right")
LIDS = tuple(f"{k}{s}" for k in ("lidUp", "lidLow", "lidUpIn", "lidUpOut", "lidLowIn", "lidLowOut") for s in SIDES)
BROWS = tuple(f"brow{k}{s}" for k in ("In", "Mid", "Out") for s in SIDES)
STILL = ("mouthLeft", "mouthRight", "cheekLeft", "cheekRight", "alarLeft", "alarRight")
RIMS = [(f"{k}{i}", "y") for k in ("rimUp", "rimLow") for i in range(1, 6)] + [(p, a) for p in ("lipTop", "lipBottom") for a in "yz"]


def split(p: Places, psi: np.ndarray, jaw: np.ndarray) -> dict[str, np.ndarray]:
    """A face in its five channels. They add up to it exactly."""
    upper, lower = psi.copy(), psi.copy()
    upper[EYES[1] :], lower[: LOW[0]], lower[LOW[1] :] = 0, 0, 0
    brows = p.redo(upper, [(b, a) for b in BROWS for a in "xyz"], [*LIDS, "bagLeft", "bagRight"], EYES)
    open_ = jaw * float(p.rows([("tooth", "y")])[0] @ lower) / -JAW_MM
    rest = lower - open_
    lips = p.redo(rest, RIMS, [*STILL, "tooth"], LOW)
    return {"brows": brows, "lids": upper - brows, "face": rest - lips, "lips": lips, "jaw": open_}


def shut(p: Places, psi: np.ndarray) -> np.ndarray:
    """The nearest likely face whose lips touch along their whole width, as they do at rest, with corners, cheeks and chin where they were."""
    pairs = p.rows([(f"rimUp{i}", a) for i in range(7) for a in "yz"]) - p.rows([(f"rimLow{i}", a) for i in range(7) for a in "yz"])
    hold = p.rows([(k, a) for k in (*STILL, "chin", "tooth") for a in "xyz"] + [("lipTop", "z"), ("lipBottom", "z")])
    A = np.vstack([pairs, hold])[:, LOW[0] : LOW[1]]
    spread = np.r_[np.full(len(pairs), 0.1), np.full(len(hold), 0.4)]
    out = psi.copy()
    out[LOW[0] : LOW[1]] -= A.T @ np.linalg.solve(A @ A.T + np.diag(spread**2), np.r_[pairs @ psi, np.zeros(len(hold))])
    return out


def close(p: Places, e: dict[str, np.ndarray]) -> None:
    """Turn an expression into one with closed lips: nothing is left for the lips and jaw channels to do."""
    e["face"] = shut(p, e["face"] + e["lips"] + e["jaw"])
    e["lips"], e["jaw"] = np.zeros(ALL), np.zeros(ALL)


def movements(p: Places) -> dict[str, np.ndarray]:
    """Single movements at full strength. Those named Left and Right move one side."""
    out = {}
    for s, k in (("Left", 1), ("Right", -1)):
        lids, brows = [n for n in LIDS if n.endswith(s)], [n for n in BROWS if n.endswith(s)]
        mouth = ["mouthLeft", "mouthRight", "chin", "lipBottom", "tooth", *(f"rim{u}{i}" for u in ("Up", "Low") for i in (1, 3, 5))]
        eye = lambda want, hold: p.ask({(n + s, a): v for (n, a), v in want.items()}, hold, EYES)
        out["BrowInnerUp" + s] = eye({("browIn", "y"): 7, ("browMid", "y"): 3, ("browOut", "y"): 0}, lids)
        out["BrowOuterUp" + s] = eye({("browIn", "y"): 1, ("browMid", "y"): 5.5, ("browOut", "y"): 6}, lids)
        out["BrowDown" + s] = eye({("browIn", "y"): -6, ("browIn", "x"): -1.5 * k, ("browMid", "y"): -4.5, ("browOut", "y"): -2}, lids)
        # Drawn together, the whole brow slides inwards over the bone and bulges, not only its inner end.
        out["BrowTogether" + s] = eye({(f"brow{b}", a): v * (k if a == "x" else 1) for b, xyz in {"In": (-4.5, -0.5, 1.5), "Mid": (-5, -1, 2), "Out": (-4, -0.5, 2.5)}.items() for a, v in zip("xyz", xyz)}, lids)
        out["LidWide" + s] = eye({("lidUp", "y"): 2.2, ("lidUpIn", "y"): 1.8, ("lidUpOut", "y"): 1.8, ("lidLow", "y"): -0.3}, brows)
        out["LidTight" + s] = eye({("lidLow", "y"): 2, ("lidLowIn", "y"): 1.6, ("lidLowOut", "y"): 1.6, ("lidUp", "y"): -1.4}, brows)
        out["CheekUp" + s] = p.ask({("cheek" + s, "y"): 6, ("cheek" + s, "z"): 1.5, ("lidLow" + s, "y"): 1.6, ("bag" + s, "y"): 3}, [*brows, *mouth, "nose"], loose=0.8)
        out["NoseWrinkle" + s] = p.ask({("alar" + s, "y"): 4.5, ("browIn" + s, "y"): -3, ("lipTop", "y"): 1}, ["mouthLeft", "mouthRight", "lipBottom", "chin", "tooth"])
        far = "Right" if s == "Left" else "Left"
        still = [f"mouth{far}", f"cheek{far}", "nose", "chin", "tooth"]
        out["CornerUp" + s] = shut(p, p.ask({(f"mouth{s}", "x"): 7 * k, (f"mouth{s}", "y"): 7}, still, LOW))
        out["CornerDown" + s] = shut(p, p.ask({(f"mouth{s}", "y"): -6, (f"mouth{s}", "x"): k}, still, LOW))
        out["Mouth" + s] = shut(p, p.ask({(q, "x"): 3 * k for q in ("lipTop", "lipBottom", "mouthLeft", "mouthRight")}, ["nose", "tooth", "cheekLeft", "cheekRight"], LOW))
        out["CornerIn" + s] = shut(p, p.ask({(f"mouth{s}", "x"): 2.5 * k, (f"mouth{s}", "z"): -3, (f"mouth{s}", "y"): 1}, still, LOW))
    low = lambda want, hold=("nose",), **k: p.ask(want, hold, LOW, **k)
    both = lambda axis, v, kind="mouth": {(kind + "Left", axis): v, (kind + "Right", axis): -v if axis == "x" else v}
    calm = {("tooth", "y"): 0}
    out["UpperLipUp"] = low({("lipTop", "y"): 5, **both("y", 2, "alar"), **calm}, ("chin", "lipBottom"))
    out["LowerLipDown"] = low({("lipBottom", "y"): -4, ("rimLow3", "y"): -4, **both("y", 0), ("lipTop", "y"): 0, **calm}, ("nose", "chin"))
    out["ChinUp"] = shut(p, low({("chin", "y"): 7, ("chin", "z"): 2.5, ("lipBottom", "y"): 4, ("lipBottom", "z"): 3, ("rimLow3", "y"): 3, ("rimUp3", "y"): 2.5, ("tooth", "y"): 1.5}, ("nose", "mouthLeft", "mouthRight")))
    out["LipsRound"] = low({**both("x", -10), ("lipTop", "z"): 5, ("lipBottom", "z"): 5, **calm}, ("nose", "chin"))
    out["LipsForward"] = low({**both("x", -6), ("lipTop", "z"): 6, ("lipBottom", "z"): 6, ("lipTop", "y"): 3.5, ("lipBottom", "y"): -3.5, **calm})
    out["LipsWide"] = shut(p, low({**both("x", 8), **both("y", 0), **calm}, ("nose", "chin")))
    out["LipsIn"] = shut(p, low({("lipTop", "y"): -4, ("lipBottom", "y"): 4, ("lipTop", "z"): -3, ("lipBottom", "z"): -3, **both("y", 0), **calm}, ("nose", "chin")))
    out["NostrilsWide"] = low({**both("x", 1.8, "alar"), **calm}, ("nose", "mouthLeft", "mouthRight", "lipTop", "lipBottom", "rimUp3", "rimLow3", "chin", "cheekLeft", "cheekRight"), sure=0.1, loose=0.5)
    out["CheeksPuff"] = shut(p, low({**both("x", 7, "puff"), **both("z", 5, "puff"), ("lipTop", "z"): 2, ("lipBottom", "z"): 2, **calm}))
    return out


class Fitted:
    """The heads that belong to a set of read faces, at the places above."""

    def __init__(self, skin: Skin, p: Places) -> None:
        head, body = skin.adapter.compute_head_correspondence()
        to = dict(zip(body.tolist(), head.tolist()))
        self.names = [n for n, v in p.at.items() if v in to]
        d, k = np.load(HEAD, allow_pickle=True), [to[p.at[n]] for n in self.names]
        self.mean, self.shape, self.face = (d[n].astype(np.float64)[..., k, :] * 1e3 for n in ("template_vertex_positions", "vertex_identity_basis", "expression_basis"))
        self.usual = self.opening(np.zeros(len(self.shape)), np.zeros(ALL))

    def places(self, beta: np.ndarray, psi: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip(self.names, self.mean + np.tensordot(beta, self.shape, 1) + np.tensordot(psi, self.face, 1)))

    def opening(self, beta: np.ndarray, psi: np.ndarray) -> float:
        """How far the lids are apart in the middle, in mm, both eyes averaged."""
        x = self.places(beta, psi)
        return float(np.mean([np.linalg.norm(x["lidUp" + s] - x["lidLow" + s]) for s in SIDES]))


def seen(p: Places, fitted: Fitted, jaw: np.ndarray, reads: Path) -> dict[str, dict[str, np.ndarray]]:
    """Whole expressions from the sample clips, each as the change from that person's resting face."""
    clip = {k: np.load(reads / f"{k}.npz") for k in REST}
    psi, rest, wide = {k: c["psi"] for k, c in clip.items()}, {}, {}
    for k, (a, b) in REST.items():
        rest[k] = psi[k][a : b + 1].mean(0)
        wide[k] = fitted.usual / fitted.opening(clip[k]["beta"], rest[k])  # lids move by a share of how far this person's eyes open
        rest[k][LOW[0] :] *= SMILING_AT_REST.get(k, 1.0)
    out = {}
    for name, frames in SEEN.items():
        each = []
        for k, a, b in frames:
            change = psi[k][a : b + 1].mean(0) - rest[k]
            change[LOW[1] :] = 0  # the tongue belongs to the mouth
            each.append(split(p, change, jaw))
            each[-1]["lids"] *= wide[k]
        out[name] = {c: np.mean([e[c] for e in each], 0) for c in CHANNELS}
    return out


def closed_smile(p: Places, teeth: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The open smile with the lips together: chin and jaw come back up, everything else stays."""
    face = shut(p, 0.85 * teeth["face"])
    now = p.rows([("chin", "y"), ("chin", "z"), ("tooth", "y")]) @ face
    face = face + p.ask(dict(zip([("chin", "y"), ("chin", "z"), ("tooth", "y")], np.array([0.5, 0, 2]) - now)), [*STILL, "lipTop", "lipBottom", "rimUp3", "rimLow3"], LOW, loose=0.5)
    return {"brows": teeth["brows"], "lids": 0.55 * teeth["lids"], "face": shut(p, face), "lips": np.zeros(ALL), "jaw": np.zeros(ALL)}


def moves(p: Places, psi: np.ndarray) -> dict[str, float]:
    """What a face does at the places people read, in mm."""
    both = lambda place, axis, k=1: (p.rows([(place + "Left", axis)])[0] + k * p.rows([(place + "Right", axis)])[0]) @ psi / 2
    y = lambda place: float(p.rows([(place, "y")])[0] @ psi)
    return {"corners out": float(both("mouth", "x", -1)), "corners up": float(both("mouth", "y")), "lips part": y("rimUp3") - y("rimLow3"), "jaw drops": -y("tooth"),
            "brows up": float(both("browMid", "y")), "inner brows up": float(both("browIn", "y")), "brows tilt": float(both("browIn", "y") - both("browMid", "y")), "nose up": float(both("alar", "y"))}


def picture_of(names, key: str) -> int | None:
    """Which of these pictures shows `key`, going by the end of the name."""
    return next((i for i, n in enumerate(map(str, names)) if n.removesuffix("_half").endswith("_" + key)), None)


def pictures_of(names, key: str) -> list[tuple[int, int]]:
    """Every picture that shows `key`, the plain one first, each with the resting face seen from the same side."""
    found = [(i, m[1]) for i, n in enumerate(map(str, names)) if (m := re.search(rf"_{key}(_34r?|_right45)?(?:_s\d+)?$", n.removesuffix("_half")))]
    front = picture_of(names, "neutral")
    return [(i, r if (r := picture_of(names, VIEWS[view])) is not None else front) for i, view in sorted(found, key=lambda f: (f[1] is not None, f[0]))]


def own(p: Places, fitted: Fitted, jaw: np.ndarray, read: dict, log=print) -> dict[str, dict[str, np.ndarray]]:
    """This person's own expressions, as the change between their pictures. One that is badly read or shows something else is left out."""
    names, rest = read["names"], picture_of(read["names"], "neutral")
    if rest is None:
        raise ValueError("There is no neutral picture of this person to start from")
    wide, out = fitted.usual / fitted.opening(read["beta"], read["psi"][rest]), {}

    def shape(change: np.ndarray) -> dict[str, np.ndarray]:
        e = split(p, change, jaw)
        e["lids"] = e["lids"] * wide
        if abs(moves(p, change)["lips part"]) < TOUCHING_MM:
            close(p, e)
        return e

    for key, name in PICTURED.items():
        good: list[np.ndarray] = []
        for i, calm in pictures_of(names, key):
            change = read["psi"][i] - read["psi"][calm]
            change[LOW[1] :] = 0
            off, does = float(read["miss_mm"][i]), moves(p, sum(shape(change).values()))
            lacks = [k for k, least in MUST.get(name, {}).items() if does[k] * np.sign(least) < abs(least)]
            alike = float(change @ good[0] / np.linalg.norm(change) / np.linalg.norm(good[0])) if good else 1.0
            why = "its points do not fit" if off > WORST_MM else f"it does not show {' or '.join(lacks)}" if lacks else "it goes another way than the first" if alike < ALIKE else ""
            log(f"[expressions] {names[i]} read to {off:.2f} mm as {name}: " + ", ".join(f"{k} {v:.1f}" for k, v in does.items() if abs(v) >= 1) + (f". NOT USED: {why}" if why else ""))
            if not why:
                good.append(change)
        if good:
            out[name] = shape(np.mean(good, 0))
    if "SmileTeeth" in out and "Smile" not in out:
        out["Smile"] = closed_smile(p, out["SmileTeeth"])
    return out


def natural_drop(p: Places) -> np.ndarray:
    """The jaw opening by JAW_MM in the way the head model opens it by itself."""
    drop = p.rows([("tooth", "y")])[0]
    drop[: LOW[0]] = drop[LOW[1] :] = 0
    return drop / (drop @ drop) * -JAW_MM


def library(skin: Skin, reads: Path = READS) -> tuple[Places, Fitted, dict[str, dict[str, np.ndarray]]]:
    """Every named expression in its five channels, plus the single movements and the jaw."""
    p = Places.find(skin)
    fitted, jaw = Fitted(skin, p), natural_drop(p)
    m = movements(p)
    if (kit := reads / "kit.npz").exists():  # the mouth of fear, pulled sideways and down by the skin of the neck: drawn with Google's own sampler (Apache 2.0)
        m["MouthStretch"] = np.where((np.arange(ALL) >= LOW[0]) & (np.arange(ALL) < LOW[1]), np.load(kit)["platysma"], 0.0).astype(np.float64)
    pair = lambda name: m[name + "Left"] + m[name + "Right"]
    out = seen(p, fitted, jaw, reads)
    for k in ("Frown", "Kiss"):
        close(p, out[k])
    out["Smile"] = closed_smile(p, out["SmileTeeth"])
    # Nobody in the clips is sad, angry, disgusted, worried or in doubt, and the one smirk there comes with raised brows. These are put
    # together by hand from the movements psychologists list for each, in the proportions seen in pictures.
    m["JawOpen"] = jaw
    mixes = {
        "Sad": {"BrowTogether": 1.0, "BrowInnerUp": 0.35, "BrowDown": 0.35, "LidTight": 0.3, "CornerDown": 0.5, "ChinUp": 1.0, "LipsWide": 0.2},
        "Worry": {"BrowTogether": 0.7, "BrowInnerUp": 0.35, "BrowDown": 0.25, "LidWide": 0.15, "CornerDown": 0.3, "LowerLipDown": 0.7, "JawOpen": 0.04},
        "Anger": {"BrowTogether": 0.6, "BrowDown": 0.45, "LidTight": 0.45, "NoseWrinkle": 0.4, "ChinUp": 0.3, "LipsIn": 0.2},
        "Disgust": {"NoseWrinkle": 1.2, "BrowTogether": 0.4, "BrowDown": 0.2, "LidTight": 0.5, "CheekUp": 0.5, "UpperLipUp": 0.7, "LowerLipDown": 0.8, "CornerUp": 0.2},
        "Doubt": {"BrowOuterUpLeft": 1.1, "BrowInnerUpLeft": 0.6, "LidWideLeft": 0.3, "BrowTogetherRight": 0.2, "LidTightRight": 0.15, "MouthLeft": 0.7, "ChinUp": 0.3},
        "Smirk": {"CornerUpLeft": 0.7, "CheekUpLeft": 0.25, "LidTightLeft": 0.25, "LidTightRight": 0.15},
    }
    for name, mix in mixes.items():
        out[name] = split(p, sum(w * (m[k] if k in m else pair(k)) for k, w in mix.items()), jaw)
        if abs(moves(p, sum(out[name].values()))["lips part"]) < TOUCHING_MM:
            close(p, out[name])
    out |= {k: split(p, v, jaw) for k, v in m.items() if k != "JawOpen"}
    zero = np.zeros(ALL)
    out["JawOpen"] = {c: jaw if c == "jaw" else zero for c in CHANNELS}
    return p, fitted, out
