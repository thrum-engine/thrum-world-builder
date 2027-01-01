"""Freckles and moles: read from close photographs of a person's skin, laid on their body, and checked to have survived.

    python -m thrum_pipeline.sculpt.joint.marks lay workspace/joint/ciara2 --tag v7 --photographs workspace/studies/pictures/ciara/freckles
    python -m thrum_pipeline.sculpt.joint.marks check workspace/joint/ciara2 --tag v7 --id ciara-v7

A picture of a whole body cannot hold freckles: there a millimetre is half a pixel. So they come from close-ups made for the purpose, one place of the
body to a picture (`face_front`, `face_left45`, `face_right45`, `upper_arm`, `forearm_outside`, `forearm_inside`, `hand_back`, `collarbones`, `nape`,
`knee_shin`, `foot_top`). Colour says what is a freckle: melanin, blood and shade darken red, green and blue each in their own way.

The face takes its marks exactly where the photographs have them, moved onto this face by its face points. The body takes its own from each place's
picture, as many to a square centimetre as there, more where skin sees the sun. Writes `<ws>/<tag>/marks.npz`:

    face  4096 x 4096 over `face_window` (left, top, side of the texture layout), body  8192 x 8192 over the whole layout
          natural log of melanin with the marks over melanin without them; row 0 at the top; 0 where there is none, and under the base underwear
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .portrait import scene

FACE_SIZE, BODY_SIZE, GRAIN = 4096, 8192, 0.1  # texels, texels, millimetres to a pixel in the collection of marks
PATCH = 64
# How wide a picture is in millimetres where nobody has said so.
WIDE = {"upper_arm": 210, "forearm_outside": 430, "forearm_inside": 207, "hand_back": 215, "collarbones": 217, "nape": 150, "knee_shin": 268, "foot_top": 300}


def linear_log(rgb: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(scene(rgb), 1e-3)).astype(np.float32)


def skin_of(rgb: np.ndarray, mm: float) -> np.ndarray:
    """Where a close-up shows bare skin: not hair, cloth or backdrop. The most common skin-like colour in it says what to look for."""
    s = max(0.25 / mm, 1.0)
    small = cv2.resize(rgb, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 1.2).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L, hue, chroma = lab[..., 0], np.degrees(np.arctan2(lab[..., 2], lab[..., 1])), np.hypot(lab[..., 1], lab[..., 2])
    maybe = (hue > 5) & (hue < 80) & (chroma > 7) & (chroma < 45) & (L > 12) & (L < 97)
    if maybe.sum() < 500:
        return np.zeros(rgb.shape[:2], bool)
    # Skin lies in broad even patches; hair of much the same hue does not.
    rough = np.sqrt(np.maximum(cv2.blur(L * L, (9, 9)) - cv2.blur(L, (9, 9)) ** 2, 0))
    calm = maybe & (rough < np.percentile(rough[maybe], 45))
    c0, h0, l0 = (np.median(v[calm]) for v in (chroma, hue, L))
    like = maybe & (np.abs(hue - h0) < 24) & (chroma < 1.55 * c0 + 4) & (L > 0.62 * l0) & (rough < 9)
    k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    like = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_CLOSE, k(8))
    like = cv2.morphologyEx(like, cv2.MORPH_OPEN, k(14))
    n, lb, st, _ = cv2.connectedComponentsWithStats(like, connectivity=4)
    if n < 2:
        return np.zeros(rgb.shape[:2], bool)
    big = st[:, cv2.CC_STAT_AREA] > 0.15 * st[1:, cv2.CC_STAT_AREA].max()
    big[0] = False
    like = cv2.erode(big[lb].astype(np.uint8), k(6))
    return cv2.resize(like, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0


class Pigment:
    """How much more melanin makes this person's skin as dark as a mark is."""

    SEEN = np.float32([0.1, 0.45, 0.45])  # a mark shows in green and blue; red hardly changes

    def __init__(self, melanin: float, blood: float) -> None:
        from .skin import GLOSS, Table

        table = Table()
        self.steps = np.linspace(0, 4.0, 81)
        look = lambda m, b: np.log(table(np.asarray(m), np.asarray(b)) + GLOSS)
        self.curve = -(look(melanin + self.steps, np.full(81, blood)) - look([melanin], [blood])) @ self.SEEN

    def __call__(self, dark: np.ndarray) -> np.ndarray:
        """From how much darker a place is (log) to the change in log melanin that makes it so."""
        return np.interp(dark, self.curve, self.steps).astype(np.float32)


def read(rgb: np.ndarray, mm: float, on: np.ndarray, pigment: Pigment, least: float = 0.13) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Every mark in a picture of skin: (log melanin above the skin around it, which mark each pixel belongs to, and what is known of each mark)."""
    L = linear_log(rgb)
    fine = cv2.GaussianBlur(L, (0, 0), max(0.6, 0.09 / mm))
    w = on.astype(np.float32)
    s = max(1, int(round(0.25 / mm)))  # the skin around is smooth, so a coarse picture finds it
    Ls, ws = cv2.resize(L * w[..., None], None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA), cv2.resize(w, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    Ls = np.where(ws[..., None] > 0.01, Ls / np.maximum(ws, 1e-3)[..., None], 0)
    keep = (ws > 0.9).astype(np.float32)
    B = lambda a, r: cv2.GaussianBlur(a, (0, 0), r / (mm * s))
    for r in (3.0, 2.4, 2.0, 1.8, 1.8):
        around = B(Ls * keep[..., None], r) / np.maximum(B(keep, r), 1e-3)[..., None]
        off = -(Ls - around) @ pigment.SEEN
        keep = ((ws > 0.9) & (off < 0.05) & (off > -0.09)).astype(np.float32)
    around = cv2.resize(B(Ls * keep[..., None], 1.8) / np.maximum(B(keep, 1.8), 1e-3)[..., None], rgb.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    dark = np.where(on, (around - fine) @ pigment.SEEN, 0).astype(np.float32)
    r = max(1, round(0.30 / mm))
    ys, xs = np.nonzero((cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) == dark) & (dark > least))
    order = np.argsort(-dark[ys, xs])
    label, marks, half, ring = np.zeros(rgb.shape[:2], np.int32), [], int(3.6 / mm), max(2, round(0.5 / mm))
    H, W = label.shape
    k3, kr = np.ones((3, 3), np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    for y, x in zip(ys[order], xs[order]):
        if label[y, x]:
            continue
        box = np.s_[max(0, y - half) : y + half + 1, max(0, x - half) : x + half + 1]
        d, peak = dark[box], float(dark[y, x])
        # A mark reaches to where it is half as dark as in its middle, so that the texture of the skin beside it stays out.
        _, lb = cv2.connectedComponents((d > max(0.45 * peak, 0.055)).astype(np.uint8), connectivity=4)
        cy, cx = y - max(0, y - half), x - max(0, x - half)
        mine = lb == lb[cy, cx]
        if mine[0].any() or mine[-1].any() or mine[:, 0].any() or mine[:, -1].any() or label[box][mine].any() or not on[box][cv2.dilate(mine.astype(np.uint8), k3) > 0].all():
            continue
        yy, xx = np.nonzero(mine)
        cnt = len(yy)
        size = 2 * np.sqrt(cnt * mm * mm / np.pi)
        if not 0.35 < size < 6.0:
            continue
        a, b, c = xx.var() + 1 / 12, yy.var() + 1 / 12, ((xx - xx.mean()) * (yy - yy.mean())).mean()
        root = np.sqrt(((a - b) / 2) ** 2 + c * c)
        if np.sqrt(((a + b) / 2 + root) / max((a + b) / 2 - root, 1e-3)) > 3.0 or cnt < 0.6 * 4 * np.pi * np.sqrt(max(a * b - c * c, 1e-6)):
            continue
        if size > 0.7:  # a mark is a filled patch, a crease a ragged one
            edge = max(cv2.findContours(mine.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
            if cnt < 0.70 * cv2.contourArea(cv2.convexHull(edge)):
                continue
        beside = (cv2.dilate(mine.astype(np.uint8), kr) > 0) & ~(cv2.dilate(mine.astype(np.uint8), k3, iterations=max(1, ring // 3)) > 0) & (d < 0.45 * peak) & on[box]
        if beside.sum() < 0.3 * cnt:
            continue
        red, green, blue = fine[box][beside].mean(0) - fine[box][mine].mean(0)
        # Brown takes most from blue, less from green, least from red. Shade takes as much from each, blood hardly less from green than from blue.
        if blue < 0.08 or red > 0.66 * blue or green > 0.92 * blue:
            continue
        # How dark it stands against the skin right beside it, not against the wider surroundings, whose light may slope.
        base = float(np.median(d[beside]))
        marks.append({"id": len(marks) + 1, "x": float(xx.mean() + max(0, x - half)), "y": float(yy.mean() + max(0, y - half)), "mm": float(size), "peak": float(pigment(max(peak - base, 0.0))), "base": base, "rgb": [float(red), float(green), float(blue)]})
        label[box][mine] = len(marks)
    # Along the edge of a shadow the skin around is a guess, and in deep shade the camera drew little. Marks there count for less.
    lit = well_lit(rgb, mm, on, pigment)
    level = np.array([0.0] + [m["base"] for m in marks], np.float32)
    grown = cv2.dilate(label.astype(np.float32), k3, iterations=max(1, round(0.25 / mm))).astype(np.int32)  # the soft edge of a mark counts as well
    mel = pigment(np.maximum(dark - level[grown] - 0.02, 0)) * (grown > 0) * lit
    return mel, label, marks


def marks_of(path: Path, rgb: np.ndarray, mm: float, on: np.ndarray, pigment: Pigment) -> tuple[np.ndarray, np.ndarray, list]:
    """The marks of one photograph: from the map of them that came with it (`<name>_pigment.png`, 16 bit, 65535 = 1.2), or else read from the picture."""
    given = path.with_name(f"{path.stem}_pigment.png")
    if not given.is_file():
        return read(rgb, mm, on, pigment)
    density = np.asarray(Image.open(given)).astype(np.float32) / 65535 * 1.2
    if density.shape != rgb.shape[:2]:
        density = cv2.resize(density, rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
    count, label = cv2.connectedComponents((density > 0.05).astype(np.uint8), connectivity=8)
    # A unit of density takes this much of red, green and blue light, in log units.
    return pigment(density * float(np.array([1.0, 1.455, 2.56]) @ pigment.SEEN)), label.astype(np.int32), list(range(1, count))


def well_lit(rgb: np.ndarray, mm: float, on: np.ndarray, pigment: Pigment) -> np.ndarray:
    """0 to 1: how far the light on the skin here is even and bright enough to judge its colour by."""
    s = max(1, int(round(0.5 / mm)))
    w = cv2.resize(on.astype(np.float32), None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    light = cv2.resize((linear_log(rgb) @ pigment.SEEN).astype(np.float32) * on, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA)
    B = lambda a: cv2.GaussianBlur(a, (0, 0), 3.0 / (mm * s))
    light = B(light) / np.maximum(B(w), 1e-3)
    slope = np.hypot(cv2.Sobel(light, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(light, cv2.CV_32F, 0, 1, ksize=3)) / (8 * mm * s)
    below = float(np.median(light[w > 0.9])) - light if (w > 0.9).any() else light * 0
    fall = lambda a, lo, hi: 1 - np.clip((a - lo) / (hi - lo), 0, 1)
    return cv2.resize((fall(slope, 0.05, 0.10) * fall(below, 0.55, 0.95)).astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def picture(path: Path, mm: float | None = None) -> tuple[np.ndarray, float]:
    """A photograph no finer than the maps can hold, and how many of its pixels make one here."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    s = max(1.0, 0.09 / mm) if mm else 1.0
    return (cv2.resize(rgb, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1.05 else rgb), s


def sample(im: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The picture's values at these places (x, y in pixels), however many."""
    n, w = len(at), 16384
    q = np.zeros((-(-n // w) * w, 2), np.float32)
    q[:n] = at
    q = q.reshape(-1, w, 2)
    return cv2.remap(im, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1)[:n]


def patch(mel: np.ndarray, label: np.ndarray, m: dict, mm: float) -> np.ndarray:
    """One mark by itself, on a small square at a tenth of a millimetre, fading out at its edge."""
    half = PATCH * GRAIN / 2 / mm
    M = np.float32([[GRAIN / mm, 0, m["x"] - half + GRAIN / mm / 2], [0, GRAIN / mm, m["y"] - half + GRAIN / mm / 2]])
    x0, y0 = int(max(0, m["x"] - half - 3)), int(max(0, m["y"] - half - 3))
    box = np.s_[y0 : int(m["y"] + half + 4), x0 : int(m["x"] + half + 4)]
    mine = cv2.GaussianBlur(cv2.dilate((label[box] == m["id"]).astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(1, round(0.12 / mm))), (0, 0), max(0.7, 0.10 / mm))
    M[0, 2] -= x0
    M[1, 2] -= y0
    return cv2.warpAffine(np.maximum(mel[box], 0) * mine, M, (PATCH, PATCH), flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)


# ---------------------------------------------------------------- where on the body
def places(body, x: np.ndarray) -> dict[str, np.ndarray]:
    """For every place that has a picture: how much of the density seen there each point of the body gets. Sun has seen the outside of arms, shoulders and
    shins more than the inside of an arm, and hardly what clothes cover. x is the resting body, y up, face toward +z."""
    k, n = body.skin, body.n
    share = lambda *names: np.asarray((k.lbs_w * sum((k.lbs_idx == k.joint[j]) for j in names if j in k.joint)).sum(1))
    j = k.j0.numpy()
    out = {}
    up = lambda a, lo, hi: np.clip((a - lo) / (hi - lo), 0, 1)
    side = np.sign(x[:, 0])
    arm, fore = np.zeros(len(x)), np.zeros(len(x))
    outside = np.zeros(len(x))
    for s in ("left", "right"):
        far = abs(j[k.joint[f"{s}_arm"]][0])
        arm += share(f"{s}_arm") + share(f"{s}_shoulder") * up(np.abs(x[:, 0]), far - 0.05, far - 0.01)
        fore += share(f"{s}_elbow")
        a, b = j[k.joint[f"{s}_arm"]], j[k.joint[f"{s}_hand"]]
        mine = side == np.sign(a[0])
        way = (b - a) / np.linalg.norm(b - a)
        out_of = np.cross(np.cross(way, [np.sign(a[0]), 0.6, -0.15]), way)
        out_of /= np.linalg.norm(out_of)
        outside = np.where(mine, up(n @ out_of, -0.35, 0.35), outside)
    head, neck = share("head", "left_eye", "right_eye"), share("neck")
    hand, foot, pale = body.hand, body.foot, 1 - np.clip(body.palms * 1.4, 0, 1)
    limbs = np.clip(arm + fore + hand, 0, 1)
    legs = np.clip(share("left_leg", "right_leg"), 0, 1)
    shins = np.clip(share("left_knee", "right_knee"), 0, 1)
    trunk = np.clip(1 - limbs - legs - shins - foot - head, 0, 1)
    collar, waist = j[k.joint["left_shoulder"]][1], j[k.joint["left_leg"]][1] + 0.12
    high = up(x[:, 1], collar - 0.20, collar - 0.05)
    front = up(n[:, 2], -0.2, 0.3)
    out["upper_arm"] = np.clip(arm, 0, 1) * (0.12 + 0.88 * outside)
    out["forearm_outside"] = np.clip(fore, 0, 1) * outside
    out["forearm_inside"] = np.clip(fore, 0, 1) * (1 - outside)
    out["hand_back"] = hand * pale
    out["collarbones"] = trunk * front * (0.05 + 0.95 * high) * (1 - 0.5 * neck)
    out["nape"] = trunk * (1 - front) * (0.06 + 0.94 * up(x[:, 1], collar - 0.34, collar - 0.10)) * (1 - 0.6 * neck)
    out["knee_shin"] = shins * (0.45 + 0.55 * front) + legs * (0.05 + 0.3 * front * up(-x[:, 1], -j[k.joint["left_leg"]][1] + 0.10, -j[k.joint["left_leg"]][1] + 0.35))
    out["foot_top"] = foot * pale
    return {a: np.clip(v, 0, 1) for a, v in out.items()}


class Layer:
    """The two maps, and how to press a mark into them so that it has its true size and shape on the body."""

    def __init__(self, body, x: np.ndarray) -> None:
        from .skin import FACE

        self.window, self.x = FACE, x
        rc, _, _ = body.texels(2048)
        on = np.zeros((2048, 2048), np.uint8)
        on[rc[:, 0], rc[:, 1]] = 1
        self.room = cv2.distanceTransform(on, cv2.DIST_L2, 5) * BODY_SIZE / 2048  # texels to the nearest cut in the layout
        self.uv, self.quads = body.uv, body.skin.quads
        self.body, self.face = np.zeros((BODY_SIZE, BODY_SIZE), np.float32), np.zeros((FACE_SIZE, FACE_SIZE), np.float32)

    def press(self, quad: int, s: float, t: float, mark: np.ndarray, turn: float, scale: float = 1.0) -> bool:
        P, U = self.x[self.quads[quad]] * 1000, self.uv[quad]
        ds = lambda q: (1 - t) * (q[1] - q[0]) + t * (q[2] - q[3])
        dt = lambda q: (1 - s) * (q[3] - q[0]) + s * (q[2] - q[1])
        at = (1 - s) * (1 - t) * U[0] + s * (1 - t) * U[1] + s * t * U[2] + (1 - s) * t * U[3]
        a, b = ds(P), dt(P)
        e1 = a / max(np.linalg.norm(a), 1e-9)
        nn = np.cross(a, b)
        e2 = np.cross(nn / max(np.linalg.norm(nn), 1e-9), e1)
        J = np.array([[a @ e1, b @ e1], [a @ e2, b @ e2]])  # millimetres per step in the quad
        V = np.stack([ds(U), dt(U)], 1)
        if abs(np.linalg.det(V)) < 1e-14 or abs(np.linalg.det(J)) < 1e-9:
            return False
        A = J @ np.linalg.inv(V)  # millimetres per unit of the layout
        c, d = np.cos(turn), np.sin(turn)
        A = np.array([[c, -d], [d, c]]) @ A / (GRAIN * scale)
        far = np.flatnonzero(mark.max(0) > 0.02), np.flatnonzero(mark.max(1) > 0.02)
        if not len(far[0]) or not len(far[1]):
            return False
        reach = max(abs(far[0][[0, -1]] - PATCH / 2).max(), abs(far[1][[0, -1]] - PATCH / 2).max()) + 1.0
        wide = reach * np.abs(np.linalg.inv(A)).sum(1).max()  # in units of the layout
        r, q = int((1 - at[1]) * 2048), int(at[0] * 2048)
        if not (0 <= r < 2048 and 0 <= q < 2048) or self.room[r, q] < wide * BODY_SIZE + 1:
            return False
        left, top, side = self.window
        for im, size, ox, oy, k in ((self.body, BODY_SIZE, 0.0, 0.0, 1.0), (self.face, FACE_SIZE, left, top, 1 / side)):
            px, py = (at[0] - ox) * k * size - 0.5, ((1 - at[1]) - oy) * k * size - 0.5
            h = int(np.ceil(wide * k * size)) + 1
            x0, x1, y0, y1 = int(px) - h, int(px) + h + 1, int(py) - h, int(py) + h + 1
            if x0 < 0 or y0 < 0 or x1 > size or y1 > size:
                continue
            gx, gy = np.meshgrid((np.arange(x0, x1) - px) / (k * size), -(np.arange(y0, y1) - py) / (k * size))
            mx, my = A[0, 0] * gx + A[0, 1] * gy + PATCH / 2 - 0.5, A[1, 0] * gx + A[1, 1] * gy + PATCH / 2 - 0.5
            src = mark
            step = abs(np.linalg.det(A)) ** 0.5 / (k * size)  # pixels of the mark to one texel: blur what the map cannot hold
            if step > 1.2:
                src = cv2.GaussianBlur(mark, (0, 0), 0.42 * step)
            v = cv2.remap(src, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            np.maximum(im[y0:y1, x0:x1], v, out=im[y0:y1, x0:x1])
        return True


def scatter(body, layer: Layer, x: np.ndarray, density: np.ndarray, sprites: np.ndarray, sizes: np.ndarray, rng, strength: float) -> int:
    """Marks of one place, strewn as many to the square centimetre as `density` says for each point, unevenly, as freckles are."""
    quads = body.skin.quads
    P = x[quads] * 100
    area = 0.5 * np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1)
    rough = rng.normal(size=len(x))
    for _ in range(1):
        rough = body.spread(rough, np.ones(len(x)), 5)
    rough = np.exp(0.45 * (rough - rough.mean()) / max(rough.std(), 1e-9) - 0.10)
    want = area * (density * rough)[quads].mean(1)
    count = rng.poisson(want)
    q = np.repeat(np.arange(len(quads)), count)
    if not len(q):
        return 0
    st, pick = rng.random((len(q), 2)), rng.integers(0, len(sprites), len(q))
    s, t = st.T
    w = np.stack([(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t], 1)
    at = np.einsum("nk,nkc->nc", w, x[quads[q]]) * 1000
    from scipy.spatial import cKDTree

    order = np.argsort(-sizes[pick])
    at, q, s, t, pick = at[order], q[order], s[order], t[order], pick[order]
    pairs = cKDTree(at).query_pairs(4.0, output_type="ndarray")
    if len(pairs):
        d = np.linalg.norm(at[pairs[:, 0]] - at[pairs[:, 1]], axis=1)
        near = d < 0.55 * (sizes[pick[pairs[:, 0]]] + sizes[pick[pairs[:, 1]]])
        gone = np.zeros(len(at), bool)
        gone[pairs[near].max(1)] = True
    else:
        gone = np.zeros(len(at), bool)
    laid = 0
    for i in np.flatnonzero(~gone):
        laid += layer.press(q[i], s[i], t[i], sprites[pick[i]] * strength, rng.random() * 2 * np.pi, 0.92 + 0.16 * rng.random())
    return laid


# ---------------------------------------------------------------- the face
def onto_face(body, skin, x: np.ndarray, pictures: dict[str, Path], pigment: Pigment, log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """The marks of the face photographs, each where it lies on this face. Returns the map, how surely each texel was seen, and the numbers."""
    from scipy.interpolate import RBFInterpolator

    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth
    from .portrait import face_points, solve
    from .skin import FACE
    from .texture import atlas

    left, top, side = FACE
    uv = (body.uv - [left, 1 - top - side]) / side
    inside = ((uv > 0) & (uv < 1)).all((1, 2))
    rc, q, w = atlas(body.skin.quads[inside], uv[inside], FACE_SIZE)
    corner = body.skin.quads[inside][q]
    best, out, facts = np.full(len(rc), 0.0, np.float32), np.zeros((FACE_SIZE, FACE_SIZE), np.float32), {}
    seen = {}
    tris = body.skin.tris
    for name, path in pictures.items():
        rgb = np.asarray(Image.open(path).convert("RGB"))
        H, W = rgb.shape[:2]
        idx, at, sigma = face_points(rgb, skin)
        cam = solve(x[idx], at, sigma, (W, H))
        R = np.array([cam["right"], cam["up"], cam["back"]])
        f = H / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2))

        def project(p):
            c = (p - np.array(cam["position"])) @ R.T
            return np.stack([W / 2 + f * c[:, 0] / -c[:, 2], H / 2 - f * c[:, 1] / -c[:, 2]], 1), -c[:, 2]

        # Somebody with another face: what is left between the points is spread smoothly over the skin between them.
        flat, z = project(x)
        here, _ = project(x[idx])
        keep = np.unique(np.round(here / (0.004 * H)).astype(int), axis=0, return_index=True)[1]
        bend = RBFInterpolator(here[keep], (at - here)[keep], kernel="thin_plate_spline", smoothing=30.0 * len(keep) * (0.0008 * H) ** 2 / 10, neighbors=80)
        near = (np.abs(flat - here.mean(0)) < 1.2 * np.ptp(here, axis=0)).all(1) & (z > 0)
        moved = flat.copy()
        moved[near] += bend(flat[near])
        mm = float(np.median(z[idx]) / f * 1000)
        way = np.array(cam["position"]) - x
        facing = np.einsum("nk,nk->n", body.n, way / np.linalg.norm(way, axis=1, keepdims=True))
        # Points hidden behind the nose, a cheek or the ear are not seen.
        view = CameraModel(cam_pos=np.array(cam["position"]), right=R[0], up=R[1], fwd=-R[2], width=W // 4, height=H // 4, camera_mode="pinhole", fx=f / 4, cx=W / 8, cy=H / 8)
        _, depth = rasterize_triangle_id_and_depth(x, tris, view)
        px = np.clip(np.rint(flat / 4).astype(int), 0, [W // 4 - 1, H // 4 - 1])
        d = np.where(np.isfinite(depth) & (depth > 0), depth, 9)[px[:, 1], px[:, 0]]
        clear = (z < d + 0.006) * 1.0
        on = skin_of(rgb, mm)
        mel, label, marks = marks_of(path, rgb, mm, on, pigment)
        trust = np.einsum("nk,nk->n", w, (np.clip((facing - 0.30) / 0.5, 0, 1) * body.spread(clear, np.ones(len(x)), 1) * near)[corner])
        place = np.einsum("nk,nkc->nc", w, moved[corner]).astype(np.float32)
        # Where two photographs see the same skin, the better lit one is believed.
        at_px = np.clip(place, 0, [W - 1, H - 1]).astype(np.float32)
        trust = trust * (0.15 + 0.85 * sample(well_lit(rgb, mm, on, pigment), at_px))
        good = trust > 0.02
        good &= (place > 2).all(1) & (place < [W - 3, H - 3]).all(1)
        lab = np.zeros(len(rc), np.int32)
        ip = np.rint(place[good]).astype(int)
        lab[good] = label[ip[:, 1], ip[:, 0]]
        alone = cv2.GaussianBlur(cv2.dilate((label > 0).astype(np.float32), np.ones((3, 3), np.uint8)), (0, 0), max(0.7, 0.08 / mm))
        value = np.zeros(len(rc), np.float32)
        value[good] = sample(np.maximum(mel, 0) * alone, place[good])
        near_mark = cv2.dilate(label.astype(np.float32), np.ones((3, 3), np.uint8), iterations=max(1, round(0.2 / mm))).astype(np.int32)
        lab2 = np.zeros(len(rc), np.int32)
        lab2[good] = near_mark[ip[:, 1], ip[:, 0]]
        seen[name] = (trust * good, value, lab2, len(marks), mm, cam["face_mm"][0], np.abs((at - here)).max() * mm)
        area = float((on.sum() * mm * mm) / 100)
        facts[name] = {"file": path.name, "mm_per_pixel": round(mm, 4), "marks": len(marks), "per_cm2": round(len(marks) / max(area, 1e-6), 2), "same_face_mm": cam["face_mm"][0]}
        log(f"[marks] {path.name}: {len(marks)} marks, {len(marks) / max(area, 1e-6):.1f} to the square centimetre, {mm:.3f} mm a pixel, face points {cam['face_mm'][0]} mm apart before bending")
    names = list(seen)
    trust = np.stack([seen[k][0] for k in names], 1)
    if "face_front" in names:
        trust[:, names.index("face_front")] *= 1.35  # one photograph should make up most of the face
    win = trust.argmax(1)
    for i, k in enumerate(names):  # a mark belongs whole to the picture that sees its middle best
        _, value, lab2, n, *_ = seen[k]
        votes, size = np.bincount(lab2, (win == i) * 1.0, lab2.max() + 1), np.bincount(lab2, minlength=lab2.max() + 1)
        mine = votes > 0.5 * np.maximum(size, 1)
        mine[0] = False
        v = np.where(mine[lab2], value, 0)
        np.maximum.at(out, (rc[:, 0], rc[:, 1]), v)
    known = np.zeros((FACE_SIZE, FACE_SIZE), np.float32)
    known[rc[:, 0], rc[:, 1]] = np.clip(trust.max(1) / 0.25, 0, 1)
    return out, known, facts


def lay(ws: Path, tag: str, folder: Path, *, front: Path | None = None, amount: float = 1.0, strength: float = 1.0, melanin: float | None = None, blood: float | None = None, seed: int = 0, face_only: bool = False, log=print) -> dict:
    """Read the photographs, lay the marks, write `marks.npz` and the numbers beside it. `face_only` keeps the body's marks of the last time."""
    from . import basewear
    from .skin import HOME, Body

    t0 = time.monotonic()
    Image.MAX_IMAGE_PIXELS = None
    body = Body()
    x = np.load(ws / tag / "detail_rest.npy")[: len(body.x)].astype(np.float64)
    if melanin is None:
        known = [json.loads(p.read_text()) for p in HOME.glob("*/skin.json")]
        mine = [r for r in known if str(r.get("source", "")).startswith(ws.name + "/")]
        melanin, blood = (np.log(mine[-1]["melanin_pct"] / 100), np.log(mine[-1]["blood_pct"] / 100)) if mine else (np.log(0.02), np.log(0.02))
    pigment = Pigment(melanin, blood)
    index = json.loads((folder / "index.json").read_text()) if (folder / "index.json").is_file() else {}
    pictures: dict[str, list[Path]] = {}
    for p in sorted(folder.glob("*_s*.png")):
        if not p.stem.endswith("_half"):
            pictures.setdefault(p.stem.rsplit("_s", 1)[0], []).append(p)
    layer = Layer(body, x)
    rng = np.random.default_rng(seed)
    worn = basewear.pattern(basewear.style_of(ws))[2][: len(x)].astype(np.float64)
    bare = np.clip((-worn - 0.002) / 0.004, 0, 1)
    path = ws / tag / "marks.npz"
    report: dict = {"photographs": {}, "laid": {}}
    if face_only:
        z = np.load(path)
        layer.face, layer.body = z["face"].astype(np.float32), z["body"].astype(np.float32)
        report = json.loads(path.with_suffix(".json").read_text())
    # The body.
    for place, field in ({} if face_only else places(body, x)).items():
        sprites, sizes, skin_cm2, found = [], [], 0.0, 0
        for p in pictures.get(place, []):
            wide = next((float(r["mm"]) for r in (index if isinstance(index, list) else index.get("pictures", [])) if isinstance(r, dict) and r.get("file") == p.name and r.get("mm")), WIDE[place])
            mm = wide / Image.open(p).size[0]
            rgb, s = picture(p, mm)
            mm *= s
            on = skin_of(rgb, mm)
            mel, label, marks = read(rgb, mm, on, pigment)
            skin_cm2 += on.sum() * mm * mm / 100
            found += len(marks)
            for m in marks:
                sprites.append(patch(mel, label, m, mm))
                sizes.append(m["mm"])
        if not sprites:
            continue
        per = found / max(skin_cm2, 1e-6)
        n = scatter(body, layer, x, field * bare * per * amount, np.stack(sprites), np.array(sizes), rng, strength)
        report["photographs"][place] = {"pictures": len(pictures[place]), "marks": found, "per_cm2": round(per, 2), "median_mm": round(float(np.median(sizes)), 2)}
        report["laid"][place] = n
        log(f"[marks] {place}: {found} marks in {len(pictures[place])} pictures, {per:.1f} to the square centimetre, median {np.median(sizes):.2f} mm; {n} laid ({time.monotonic() - t0:.0f}s)")
    # The face, exactly as photographed.
    faces = {k: pictures[k][0] for k in ("face_front", "face_left45", "face_right45") if pictures.get(k)}
    if front is not None:
        faces["face_front"] = front
    if faces:
        face, known, facts = onto_face(body, body.skin, x, faces, pigment, log)
        report["photographs"] |= facts
        keep = 1 - known
        layer.face = np.maximum(layer.face * (keep > 0.5), face * strength)
        left, top, side = layer.window
        a, c, d = round(left * BODY_SIZE), round(top * BODY_SIZE), round(side * BODY_SIZE)
        small = cv2.resize(layer.face, (d, d), interpolation=cv2.INTER_AREA)
        fields = body.paint(np.column_stack([body.brow * 1.0, body.lip * 1.0]), 2048)
        rc, _, _ = body.texels(2048)
        layer.body[c : c + d, a : a + d] = small
        block = cv2.GaussianBlur(np.clip(fields[..., 1], 0, 1), (0, 0), 1.0)
        hide = lambda im, l, t_, s_: im * (1 - cv2.resize(block[round(t_ * 2048) : round((t_ + s_) * 2048), round(l * 2048) : round((l + s_) * 2048)], im.shape[1::-1], interpolation=cv2.INTER_LINEAR))
        layer.face = hide(layer.face, left, top, side)
        layer.body = hide(layer.body, 0, 0, 1)
    np.savez_compressed(path, face=layer.face.astype(np.float16), body=layer.body.astype(np.float16), face_window=np.array(layer.window))
    report |= {"melanin_pct": round(100 * float(np.exp(melanin)), 2), "seconds": round(time.monotonic() - t0), "amount": amount, "strength": strength, "covered_pct": round(100 * float((layer.body > 0.1).mean()), 2)}
    (ws / tag / "marks.json").write_text(json.dumps(report, indent=1))
    log(f"[marks] {path}: {path.stat().st_size / 1e6:.1f} MB, {sum(report['laid'].values())} on the body ({report['seconds']}s)")
    return report


def check(ws: Path, tag: str, who: str, log=print) -> bool:
    """Do the marks still stand in the finished skin of a character? Compares the baked melanin with `marks.npz`, place by place."""
    from .skin import Body, melanin_of

    z, body = np.load(ws / tag / "marks.npz"), Body()
    x = np.load(ws / tag / "detail_rest.npy")[: len(body.x)].astype(np.float64)
    ok = True
    baked = melanin_of(who)  # as the page shows it, all over; the face lies in it too
    n = baked.shape[0]
    whole = z["body"].astype(np.float32)
    left, top, side = z["face_window"]
    a, c, d = (round(v * whole.shape[0]) for v in (left, top, side))
    on_face = np.zeros(whole.shape, np.float32)
    on_face[c : c + d, a : a + d] = 1
    want, on_face = (cv2.resize(v, (n, n), interpolation=cv2.INTER_AREA) for v in (whole, on_face))
    layers = [("body", baked, want, 960 * 1.8 / n)]
    fields = body.paint(np.column_stack(list(places(body, x).values())), n)
    for name, got, wish, mm in layers:
        high = lambda a: a - cv2.GaussianBlur(a, (0, 0), 4 / mm)
        g, h = high(got), high(wish)
        spots = [("face", (wish > 0.25) & (on_face > 0.99))] + [(p, (wish > 0.25) & (fields[..., i] > 0.5) & (on_face < 0.01)) for i, p in enumerate(places(body, x))]
        for p, s in spots:
            if s.sum() < 50:
                continue
            kept = float(np.sum(g[s] * h[s]) / np.sum(h[s] ** 2))
            ok &= kept > 0.6
            log(f"[marks] {who} {p}: {100 * kept:.0f}% of the strength of its marks is in the finished skin{'' if kept > 0.6 else '  <- lost'}")
    return ok


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = a.add_subparsers(dest="do", required=True)
    b = sub.add_parser("lay")
    b.add_argument("workspace", type=Path)
    b.add_argument("--tag", required=True)
    b.add_argument("--photographs", type=Path, required=True)
    b.add_argument("--front", type=Path, help="another picture for the front of the face")
    b.add_argument("--amount", type=float, default=1.0)
    b.add_argument("--strength", type=float, default=1.0)
    b.add_argument("--face-only", action="store_true", help="keep the body's marks of the last time")
    c = sub.add_parser("check")
    c.add_argument("workspace", type=Path)
    c.add_argument("--tag", required=True)
    c.add_argument("--id", required=True)
    o = a.parse_args()
    if o.do == "lay":
        lay(o.workspace, o.tag, o.photographs, front=o.front, amount=o.amount, strength=o.strength, face_only=o.face_only)
        return 0
    return 0 if check(o.workspace, o.tag, o.id) else 1


if __name__ == "__main__":
    raise SystemExit(main())
