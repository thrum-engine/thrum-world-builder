"""The clay person every sheet is laid out with: the body model in the scanning stance, with plain underwear painted on.

It tells the picture model where each view stands, how large it is, which way it faces and where the cloth lies; and it tells the checks the same.
The picture model keeps the proportions of the clay to the pixel. So the clay has to have hers: `figure` is the body model fitted to her picture (figure.py),
an .npz with `rest`, the points of the body model in its own stance, in metres, its `joints` there, and `beta`, its shape numbers. Without it the clay is the average person, who is nobody.
Metres, x to her left, y up, z to the front. Built in about five seconds and kept in .cache/sheets.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .parts import IS

CRAFT = Path(__file__).resolve().parents[3]
KEPT = CRAFT / ".cache/sheets"
# The stance of the studio's turnarounds, in degrees round x, y, z; the other side is mirrored.
STANCE = {"left_shoulder": (-4, -2, -1), "left_arm": (-33, 26, -12), "left_elbow": (-26, 23, -10), "left_hand": (-5, 6, 1), "left_leg": (0, 0, -3), "left_toe_base": (12, -8, -3)}
SKIN, EYE, CLOTH = 0.78, 0.95, 0.42  # how bright each is where the whole tent is seen. Grey: on clay in the colour of skin the lamp of the photograph comes back
LIGHTS = 96


def ease(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def underwear(v: np.ndarray, limb: np.ndarray, top: bool = True) -> np.ndarray:
    """Metres inside the nearest hem for each point of the standing figure before its arms are moved; below zero is skin.
    A small bra top with thin straps, and low-cut briefs with a full seat; for a man the briefs alone."""
    x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
    front = ease(-0.03, 0.05, z)
    rise = lambda low, k=0.012: 0.5 * (y - low + np.sqrt((y - low) ** 2 + k * k))
    edge = 0.036 + front * 1.25 * rise(0.780) + (1 - front) * 0.152 * (rise(0.763) / 0.15) ** 0.5
    round_off = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
    briefs = np.minimum(0.945 - 0.012 * front - y, round_off(0.74 * (edge - x), y - 0.748, 0.016))
    deep = 0.105 + 0.040 * ease(-0.04, 0.04, z)
    neck = ((x / 0.099) ** 2.6 + (np.maximum(1.44 - y, 0) / deep) ** 2.6) ** (1 / 2.6)
    arm = ((np.maximum(0.195 - x, 0) / 0.079) ** 2.2 + (np.maximum(1.37 - y, 0) / 0.118) ** 2.2) ** (1 / 2.2)
    arm = np.where(y > 1.37, np.maximum(0.195 - x, 0) / 0.079, arm)
    bra = np.minimum(np.minimum(y - 1.166, 0.085 * (neck - 1)), 0.062 * (arm - 1))
    return np.where(limb > 0.5, -0.05, np.clip(np.maximum(briefs, bra) if top else briefs, -0.05, 0.05))


@dataclass(frozen=True)
class Clay:
    v: np.ndarray  # points, posed
    tris: np.ndarray
    n: np.ndarray  # normals
    light: np.ndarray  # how much of an evenly glowing tent each point sees, 0 to 1
    cloth: np.ndarray  # metres inside the hem
    eyes: int  # points from here on are eyeballs
    part: np.ndarray  # what each point belongs to, in the classes of parts.py, without the cloth
    joint: dict  # posed joints by name
    ear: dict  # the middle of each ear


def build(figure: str | None, top: bool = True, clothed: bool = False) -> dict:
    import torch

    from ...sculpt.joint.model import Skin, vertex_normals
    skin = Skin()
    beta = torch.zeros(len(skin.identity))
    rest, joints = skin.rest(beta)
    usual = rest.numpy().astype(float)
    if figure:
        said = np.load(figure)
        beta, rest, joints = (torch.as_tensor(said[k], dtype=torch.float32) for k in ("beta", "rest", "joints"))
    pose = torch.zeros(len(skin.names), 3)
    for name, (a, b, c) in STANCE.items():
        pose[skin.joint[name]] = torch.tensor([a, b, c]) * np.pi / 180
        pose[skin.joint[name.replace("left", "right")]] = torch.tensor([a, -b, -c]) * np.pi / 180
    M, T = skin.blend(joints, pose)
    v = (torch.einsum("nij,nj->ni", M, rest) + T).numpy().astype(float)
    R, t = skin.transforms(joints, pose)
    j = (torch.einsum("nij,nj->ni", R, joints) + t).numpy().astype(float)
    ad = skin.adapter
    ball = np.flatnonzero((ad.vertex_groups["left_eye"] > .5) | (ad.vertex_groups["right_eye"] > .5))
    new = np.full(ad.num_vertices, -1)
    new[ball] = np.arange(len(ball))
    q = new[ad.quads[np.isin(ad.quads, ball).all(1)]] + len(v)
    if clothed:
        limb = np.array([any(k in p for k in ("arm", "elbow", "hand")) or p == "head" for p in skin.parts])[skin.part].astype(float)
        neck = usual[:, 1] < 1.44  # the head's own bone reaches down the neck; straps end below it
        limb = np.where(np.array([p == "head" for p in skin.parts])[skin.part] & neck, 0.0, limb)
        cloth = np.concatenate([underwear(usual, limb, top), np.full(len(ball), -0.05)])
    else:
        cloth = np.full(len(v) + len(ball), -0.05)
    points = np.vstack([v, eyeballs(skin, ball, beta, M, T, rest)])
    tris = np.vstack([skin.tris, q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int64)
    n = vertex_normals(torch.as_tensor(points), torch.as_tensor(tris)).numpy()
    ear = v[skin.groups["ears"] > .5]
    ears = [(p.min(0) + p.max(0)) / 2 for p in (ear[ear[:, 0] > 0], ear[ear[:, 0] < 0])]
    return {"part": np.concatenate([classes(skin), np.full(len(ball), IS["face_neck"])]), "v": points, "tris": tris, "n": n, "light": seen(points, tris, n), "cloth": cloth, "eyes": len(v), "names": np.array(skin.names), "joints": j, "ears": np.array(ears)}


def eyeballs(skin, ball: np.ndarray, beta, M, T, rest) -> np.ndarray:
    """Moved as the skin beside them is moved."""
    import torch
    e = skin.body.v_tmpl[ball] + (beta @ skin.body.v_basis[skin.identity][:, ball].reshape(len(skin.identity), -1)).view(-1, 3)
    lids = torch.as_tensor(np.flatnonzero((skin.groups["left_orbital_region"] > .5) | (skin.groups["right_orbital_region"] > .5)))
    near = lids[torch.cdist(e, rest[lids]).argmin(1)]
    return (torch.einsum("nij,nj->ni", M[near], e) + T[near]).numpy().astype(float)


def classes(skin) -> np.ndarray:
    """The part of the body each point belongs to, as parts.py names them."""
    name = {"head": "face_neck", "torso": "torso"}
    for side in ("left", "right"):
        name.update({f"{side}_arm": f"{side}_upper_arm", f"{side}_elbow": f"{side}_lower_arm", f"{side}_hand": f"{side}_hand",
                     f"{side}_leg": f"{side}_upper_leg", f"{side}_knee": f"{side}_lower_leg", f"{side}_foot": f"{side}_foot"})
    of = np.array([IS[name[p]] for p in skin.parts])[skin.part]
    for lip in ("upper_lip", "lower_lip"):
        of[(skin.groups[lip] > .5) & ~skin.cavity] = IS[lip]
    return of


def seen(v: np.ndarray, tris: np.ndarray, n: np.ndarray) -> np.ndarray:
    from ...sculpt.joint.model import raster
    k = np.arange(LIGHTS) + .5
    phi, th = np.arccos(1 - 2 * k / LIGHTS), np.pi * (1 + 5 ** .5) * k
    mid, S, ppm = (v.min(0) + v.max(0)) / 2, 1500, 700.0
    got, whole = np.zeros(len(v)), np.zeros(len(v))
    for a in np.stack([np.sin(phi) * np.cos(th), np.cos(phi), np.sin(phi) * np.sin(th)], 1):
        right = np.cross([0, 1.0, 0] if abs(a[1]) < .95 else [1.0, 0, 0], a)
        right /= np.linalg.norm(right)
        cam, (hit, z) = raster(v - mid, tris, right, np.cross(a, right), a, ppm, S / 2, S / 2, S, S)
        uv, depth = cam.project(v - mid)
        i = np.clip(np.rint(uv).astype(int), 0, S - 1)
        c = (n @ a).clip(0)
        free = (depth < z[i[:, 1], i[:, 0]] + .0035) | (hit[i[:, 1], i[:, 0]] < 0)
        got += c * free
        whole += c
    return got / np.maximum(whole, 1e-9)


def clay(figure: str | Path | None = None, frame: str | None = None, clothed: bool = False) -> Clay:
    """`clothed=False` (default for bare sculpt sheets): unpainted clay with no underwear. `clothed=True`: paints grey underwear (`frame="male"` briefs alone)."""
    top = frame != "male"
    tag = b"bare" if not clothed else (b"top" if top else b"briefs")
    made_by = hashlib.sha256(Path(__file__).read_bytes() + (Path(figure).read_bytes() if figure else b"") + tag).hexdigest()[:16]
    return _clay(str(figure) if figure else None, made_by, top, clothed)


@lru_cache(maxsize=6)
def _clay(figure: str | None, made_by: str, top: bool, clothed: bool) -> Clay:
    kept = KEPT / f"clay_{made_by}.npz"
    if not kept.is_file():
        KEPT.mkdir(parents=True, exist_ok=True)
        new = KEPT / f".{made_by}.npz"
        np.savez_compressed(new, **build(figure, top, clothed=clothed))
        new.replace(kept)
    d = np.load(kept)
    return Clay(d["v"], d["tris"], d["n"], d["light"], d["cloth"], int(d["eyes"]), d["part"], dict(zip(d["names"].tolist(), d["joints"])), dict(zip(("left", "right"), d["ears"])))


def axes(yaw: float, pitch: float, roll: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right, up and towards the camera. yaw 0 is the front, 90 the camera at her left; pitch above zero looks down on her; roll turns the camera to its left."""
    a, e = np.radians(yaw), np.radians(pitch)
    toward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    up, r = np.cross(toward, right), np.radians(roll)
    return np.cos(r) * right + np.sin(r) * up, np.cos(r) * up - np.sin(r) * right, toward


def looking(toward: np.ndarray, up: np.ndarray) -> tuple[float, float, float]:
    """yaw, pitch and roll of a camera that stands in the direction `toward` and sees `up` pointing up."""
    toward = toward / np.linalg.norm(toward)
    yaw, pitch = float(np.degrees(np.arctan2(toward[0], toward[2]))), float(np.degrees(np.arcsin(np.clip(toward[1], -1, 1))))
    right, high, _ = axes(yaw, pitch)
    return yaw, pitch, float(np.degrees(np.arctan2(-(up @ right), up @ high)))


FINGERS = ("thumb", "index", "middle", "ring", "pinky")
GAPS = ((-11, 29), (5, 24), (19, 20), (33, 18))  # between the toes: mm across the foot from the root of the toes to the outer side, and how long
TOES = ((-28, 15, 13), (-3, 8, 8), (12, 7.5, 7.5), (26, 7, 7), (41, 6.5, 6))  # their nails: the middle, how wide, how long


def hand_axes(c: Clay, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Along the fingers, across to the thumb, and out of the palm."""
    j = lambda n: c.joint[f"{side}_hand{n}"]
    along, across = j("_middle_1") - j(""), j("_index_1") - j("_pinky_1")
    along = along / np.linalg.norm(along)
    across = across - along * (across @ along)
    across /= np.linalg.norm(across)
    return along, across, np.cross(along, across) * (1 if side == "left" else -1)


def foot_axes(c: Clay, side: str) -> tuple[np.ndarray, np.ndarray]:
    """To the toes and to the outer side, both level."""
    ahead = (c.joint[f"{side}_toe_base"] - c.joint[f"{side}_foot"]) * [1, 0, 1]
    ahead /= np.linalg.norm(ahead)
    return ahead, np.cross([0, 1.0, 0], ahead) * (1 if side == "left" else -1)


def drawn(c: Clay, p: np.ndarray, part: np.ndarray, n: np.ndarray) -> np.ndarray:
    """How much darker or lighter each point is drawn, for what the body model leaves out: the gaps between the toes, and the nails. Without them nobody can
    tell the inner side of a foot from the outer one, or a palm from the back of a hand, and the picture model guesses."""
    out = np.ones(len(p))
    for side in ("left", "right"):
        on = np.flatnonzero(part == IS[f"{side}_foot"])
        if len(on):
            ahead, over = foot_axes(c, side)
            root = c.joint[f"{side}_toe_base"]
            all_ = (c.v[c.part == IS[f"{side}_foot"]] - root) * 1000
            a, o = (p[on] - root) @ ahead * 1000, (p[on] - root) @ over * 1000
            grid = np.arange(-60, 61, 4)
            fa, fo = all_ @ ahead, all_ @ over
            tip = np.array([fa[abs(fo - g) < 5].max() if (abs(fo - g) < 5).any() else 0 for g in grid])
            size = np.ptp(fo[fa > 0]) / 94  # the numbers above are for a foot 94 mm wide there
            for where, deep in GAPS:
                d, back = o - where * size, np.interp(where * size, grid, tip) - deep * size
                s = ease(back, back + 5, a)
                out[on] *= 1 - s * (.45 * np.exp(-(d / 1.3) ** 2) + .30 * np.exp(-(d / 4) ** 2))
            for where, wide, long in TOES:
                e = np.sqrt(((o - where * size) / (wide * size / 2)) ** 2 + ((a - np.interp(where * size, grid, tip) + (3.5 + long / 2) * size) / (long * size / 2)) ** 2)
                out[on] *= np.where(n[on, 1] > .25, 1 + .12 * (e < .85) - .22 * np.exp(-((e - 1) / .14) ** 2), 1)
        on = np.flatnonzero(part == IS[f"{side}_hand"])
        if len(on):
            along, across, palm = hand_axes(c, side)
            hand = c.v[c.part == IS[f"{side}_hand"]]
            for finger in FINGERS:
                a, b = (c.joint[f"{side}_hand_{finger}_{k}"] for k in (3, 4))
                d = (b - a) / np.linalg.norm(b - a)
                back = -palm if finger != "thumb" else -.55 * palm + .84 * across
                back = back - d * (back @ d)
                back /= np.linalg.norm(back)
                near = hand[np.linalg.norm(np.cross(hand - a, d), axis=1) < .011]
                end = float(((near - a) @ d).max())
                q = p[on] - a
                l = (end - q @ d) * 1000  # from the tip
                r = q - np.outer(q @ d, d)
                turn = np.degrees(np.arccos(np.clip(r @ back / np.maximum(np.linalg.norm(r, axis=1), 1e-9), -1, 1)))
                big = 1.25 if finger == "thumb" else .85 if finger == "pinky" else 1
                e = np.sqrt((turn / 58) ** 2 + ((l - 8 * big) / (6.2 * big)) ** 2)
                here = (np.linalg.norm(r, axis=1) < .013) & (l > 0) & (l < 20)
                out[on] *= np.where(here, 1 + .12 * (e < .85) - .22 * np.exp(-((e - 1) / .14) ** 2), 1)
    return out


def view(c: Clay, yaw: float, pitch: float, w: int, h: int, mm: float, at: np.ndarray, keep: np.ndarray | None = None, roll: float = 0.0,
         skin: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """One view, w x h pixels of `mm` millimetres, with the point `at` in the middle. rgb (uint8, white ground), normal (camera frame: x right, y up, z to the viewer),
    depth (mm, nearer is larger, NaN off the figure), fabric (bool), parts (the classes of parts.py; 0 is the ground). `skin`: the colour of the clay, 0 to 1; grey without it."""
    from ...sculpt.joint.model import barycentric, raster
    right, up, toward = axes(yaw, pitch, roll)
    ss = 2
    W, H, ppm = w * ss, h * ss, 1000 / mm * ss
    tris = c.tris if keep is None else c.tris[keep[c.tris].all(1)]
    p = c.v - at
    cam, (hit, _) = raster(p, tris, right, up, toward, ppm, W / 2, H / 2, W, H)
    y, x = np.nonzero(hit >= 0)
    skin = np.full(3, SKIN) if skin is None else np.asarray(skin, float)
    rgb, normal, depth, cloth, part = np.ones((H, W, 3)), np.zeros((H, W, 3)), np.full((H, W), np.nan), np.zeros((H, W)), np.zeros((H, W), np.uint8)
    if len(x):
        T = tris[hit[y, x]]
        b = barycentric(cam, p, tris, hit[y, x], np.stack([x, y], 1).astype(float))
        n = np.einsum("ik,ikj->ij", b, c.n[T])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        s = np.clip(np.einsum("ik,ik->i", b, c.light[T]), 0, 1) ** .7 * 1.02
        inside = np.clip(np.einsum("ik,ik->i", b, c.cloth[T]) / (mm / 1000) + .5, 0, 1)  # one pixel of soft hem
        eye = T.min(1) >= c.eyes
        of = c.part[T[np.arange(len(T)), b.argmax(1)]]
        s = s * drawn(c, np.einsum("ik,ikj->ij", b, c.v[T]), of, n)
        rgb[y, x] = np.clip(s[:, None] * np.where(eye[:, None], EYE, skin * (1 - inside[:, None]) + CLOTH * inside[:, None]), 0, 1)
        normal[y, x] = np.stack([n @ right, n @ up, n @ toward], 1)
        depth[y, x] = np.einsum("ik,ikj->ij", b, p[T]) @ toward * 1000
        cloth[y, x] = inside > .5
        high = np.einsum("ik,ik->i", b, c.v[T][..., 1])
        part[y, x] = np.where(inside > .5, np.where(high > c.joint["spine_1"][1], IS["upper_clothing"], IS["lower_clothing"]), of)
    on = np.isfinite(depth).astype(float)
    small = lambda a: cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    share = small(on)
    n = small(normal)
    d = small(np.nan_to_num(depth)) / np.maximum(share, 1e-6)
    solid = share > .5
    return {"rgb": (small(rgb) * 255 + .5).astype(np.uint8), "normal": np.where(solid[..., None], n / (np.linalg.norm(n, axis=2, keepdims=True) + 1e-9), 0).astype(np.float32),
            "depth": np.where(solid, d, np.nan).astype(np.float32), "fabric": (small(cloth) > .5 * np.maximum(share, 1e-6)) & solid, "on": solid,
            "parts": np.where(solid, cv2.resize(part, (w, h), interpolation=cv2.INTER_NEAREST), 0)}
