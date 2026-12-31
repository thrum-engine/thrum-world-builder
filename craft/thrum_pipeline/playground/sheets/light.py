"""Her picture with the same light on both sides, and from top to bottom.

A sheet takes its light from the photograph it is shown, whatever the layout and the words say: from a picture with a lamp at one side, all eighteen views come out with
that lamp. So the lamp is taken out of the picture first. A person seen from the front is nearly the same on both sides, and what differs over more than a finger's breadth is
light: skin is compared with skin on the other side, hair with hair, cloth with cloth, and both are moved to the middle between them. Freckles, folds and hairs are far finer
than that and stay as they are. Then the light from top to bottom: forearms, thighs and shins are brought to the lightness and tone of the upper arms. Nothing is drawn.
"""
from __future__ import annotations

import cv2
import numpy as np

from .parts import FABRIC, IS

TALL = 1056  # the height at which the light is measured
MIDDLE = (10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 2, 164, 0, 17, 18, 200, 199, 175, 152)  # points down the middle of a face


def even(rgb: np.ndarray, parts: np.ndarray, face: np.ndarray, alone: bool = False) -> np.ndarray:
    """`parts`: the class of every pixel (any size); `face`: the 478 points of her face, in pixels of `rgb`. `alone`: the wall gives way to plain white."""
    k = TALL / rgb.shape[0]
    w, h = round(rgb.shape[1] * k), TALL
    small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    log = np.log(np.maximum(small ** 2.2, 4e-3))
    parts = cv2.resize(parts, (w, h), interpolation=cv2.INTER_NEAREST)
    kind = np.where(parts == IS["hair"], 2, np.where(np.isin(parts, FABRIC), 3, np.where(parts > 0, 1, 0)))
    p = face * k
    y = np.arange(h, dtype=np.float32)
    lean, at = np.polyfit(p[list(MIDDLE), 1], p[list(MIDDLE), 0], 1)
    head = at + np.clip(lean, -.1, .1) * y
    body = np.full(h, axis_of(np.isin(parts, [IS[n] for n in ("torso", "upper_clothing", "lower_clothing", "left_upper_leg", "right_upper_leg", "left_lower_leg", "right_lower_leg")])), np.float32)
    chin, high = p[152, 1], np.ptp(p[:, 1])
    t = np.clip((y - chin) / (.9 * high), 0, 1)
    axis = head * (1 - t) + body * t
    X = (2 * axis[:, None] - np.arange(w, dtype=np.float32)[None]).astype(np.float32)
    Y = np.repeat(y[:, None], w, 1)
    other = cv2.remap(log, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kind2 = cv2.remap(kind.astype(np.uint8), X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ground = np.median(small[kind == 0].min(1)) if (kind == 0).any() else 1.0
    solid = np.clip((ground - .04 - small.min(2)) / .12, 0, 1)  # between single hairs the wall is seen, and the wall keeps its light
    inner = (cv2.erode((kind > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ((kind != 2) | (solid > .9))
    d = np.clip(log - other, -1.6, 1.6)
    d = np.where((kind == 1)[..., None], d, d.mean(2, keepdims=True))  # the colour of hair and cloth stays as it is
    seen = cv2.remap(inner.astype(np.uint8), X, Y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    out = np.zeros_like(log)
    face_mm = high / 185  # pixels a millimetre: a face is 185 mm high
    for what, fine in ((1, 9.0), (2, 22.0), (3, 14.0)):
        m = ((kind == what) & (kind2 == what) & inner & seen).astype(np.float32)
        fallen, weight = np.zeros_like(log), np.zeros((h, w), np.float32)
        for s, share in ((fine, 1.0), (4 * fine, 1e-3), (16 * fine, 1e-6)):  # where the other side has nothing to compare, the light nearby counts
            b = cv2.GaussianBlur(m, (0, 0), s * face_mm)
            fallen += share * np.stack([cv2.GaussianBlur(d[..., c] * m, (0, 0), s * face_mm) for c in range(3)], -1)
            weight += share * b
        out[kind == what] = (fallen / np.maximum(weight, 1e-12)[..., None])[kind == what]
    out = out / 2 + (kind == 1)[..., None] * downward(log - out / 2, parts, inner)
    move = np.zeros_like(out)
    weight = np.zeros((h, w), np.float32)
    for s, share in ((1.2, 1.0), (5.0, 1e-3)):  # carried on beyond the outline, which is never exact, and running out there
        b = cv2.GaussianBlur((kind > 0).astype(np.float32), (0, 0), s)
        move += share * np.stack([cv2.GaussianBlur(out[..., c] * (kind > 0), (0, 0), s) for c in range(3)], -1)
        weight += share * b
    move *= (np.clip(3 * b, 0, 1) / np.maximum(weight, 1e-9))[..., None]
    big = cv2.resize(move, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    if alone:
        return on_white(rgb, big, kind)
    hair = cv2.resize(cv2.GaussianBlur((kind == 2).astype(np.float32), (0, 0), 2), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    low = rgb.min(2).astype(np.float32) / 255
    share = 1 - hair * (1 - np.clip((ground - .02 - low) / .16, 0, 1))
    free = (cv2.dilate((kind > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) == 0).astype(np.float32)
    wall = cv2.GaussianBlur(small.min(2) * free, (0, 0), 30) / np.maximum(cv2.GaussianBlur(free, (0, 0), 30), 1e-3)
    wall = np.where(cv2.GaussianBlur(free, (0, 0), 30) > .02, wall, ground).astype(np.float32)
    share = np.minimum(share, np.clip((cv2.resize(wall, rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR) - .03 - low) / .12, 0, 1))  # what is as bright as the wall is wall: no rim round her
    core = cv2.resize(cv2.erode((kind > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    share *= np.maximum(core, np.clip((rgb.max(2).astype(np.float32) / 255 - low - .04) / .06, 0, 1))  # and at the outline, what has no colour is wall or its shadow
    linear = (rgb.astype(np.float32) / 255) ** 2.2 * np.exp(-big * share[..., None])
    return (np.clip(linear, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)


def on_white(rgb: np.ndarray, move: np.ndarray, kind: np.ndarray) -> np.ndarray:
    """The same light, with white in place of the wall. Between single hairs both are seen, so the light is moved on her share of a pixel alone: with the wall in it, the
    hair on the side that was dark gets a glowing rim, and the picture model takes that for a lamp behind her."""
    h, w = kind.shape
    linear = (rgb.astype(np.float32) / 255) ** 2.2
    small = cv2.resize(linear, (w, h), interpolation=cv2.INTER_AREA)
    up = lambda a: cv2.resize(np.asarray(a, np.float32), rgb.shape[1::-1], interpolation=cv2.INTER_LINEAR)

    def near(v: np.ndarray, m: np.ndarray) -> np.ndarray:
        """`v` where `m` is, carried on to everything around it."""
        got, weight = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        for s, share in ((4, 1.0), (16, 1e-3), (64, 1e-6), (256, 1e-9)):
            got += share * cv2.GaussianBlur(v * m, (0, 0), s)
            weight += share * cv2.GaussianBlur(m, (0, 0), s)
        return got / np.maximum(weight, 1e-20)
    on, r = (kind > 0).astype(np.uint8), 2 * round(h / 85) + 1
    free = (cv2.dilate(on, np.ones((r, r), np.uint8)) == 0).astype(np.float32)
    deep = cv2.erode(on, np.ones((7, 7), np.uint8)).astype(np.float32)
    wall = np.stack([up(near(small[..., c], free)) for c in range(3)], -1)
    hers = up(near(small.min(2), deep))
    seen = np.clip((linear.min(2) - hers) / np.maximum(.93 * wall.min(2) - hers, .05), 0, 1)  # how much of the wall, which is not alike everywhere
    seen = np.where(up(free) > .5, 1, seen * (1 - up(cv2.GaussianBlur(deep * (kind != 2), (0, 0), 1))))[..., None]
    return (np.clip(np.exp(-move) * np.maximum(linear - seen * wall, 0) + seen, 0, 1) ** (1 / 2.2) * 255 + .5).astype(np.uint8)


def downward(log: np.ndarray, parts: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """How much light and colour each limb has lost against the upper arms, for a figure whose skin is the same all over. Palms have a colour of
    their own, and feet stand in the light of the floor: hands get half the light of the forearms and none of their colour, feet stay."""
    both = lambda *names: np.isin(parts, [IS[f"{s}_{n}"] for s in ("left", "right") for n in names])
    skin = lambda m: cv2.erode((m & inner).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    zero = np.zeros(log.shape, np.float32)
    if (first := skin(both("upper_arm"))).sum() < 300:
        return zero
    tone = np.median(log[first], 0)
    lost, known = zero.copy(), (parts > 0) & ~both("lower_arm", "hand", "upper_leg", "lower_leg", "foot")
    for limb in ("lower_arm", "upper_leg", "lower_leg"):
        m = skin(both(limb))
        if m.sum() < 300:
            return zero
        lost[both(limb)] = np.median(log[m], 0) - tone
        if limb == "lower_arm":
            lost[both("hand")] = .5 * float(np.mean(np.median(log[m], 0) - tone))
    known |= lost.any(2) | both("foot")
    s = log.shape[0] / 60  # no step where one limb ends and the next begins
    w = cv2.GaussianBlur(known.astype(np.float32), (0, 0), s)
    return np.stack([cv2.GaussianBlur(lost[..., c], (0, 0), s) for c in range(3)], -1) / np.maximum(w, 1e-3)[..., None]


def axis_of(on: np.ndarray) -> float:
    """The line down the middle of a standing figure: where mirroring lays most of it on itself."""
    small = on.astype(np.float32)
    x = np.nonzero(on)[1]
    mid = np.median(x)
    n = np.arange(on.shape[1])
    best = [(float((small * small[:, np.clip(np.rint(2 * c - n).astype(int), 0, on.shape[1] - 1)]).sum()), c) for c in np.arange(mid - 25, mid + 25.5, .5)]
    return max(best)[1]


def halves(rgb: np.ndarray, face: np.ndarray) -> float:
    """How much brighter the picture's right half of a face is than its left, in lightness."""
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 2).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    pairs = ((50, 280), (101, 330), (118, 347), (117, 346), (123, 352), (187, 411), (205, 425), (109, 338), (108, 337), (69, 299), (104, 333))
    at = lambda i: lab[int(np.clip(face[i, 1], 0, lab.shape[0] - 1)), int(np.clip(face[i, 0], 0, lab.shape[1] - 1))]
    return float(np.median([at(b) - at(a) for a, b in pairs]))
