"""What one sharp portrait says about the skin: its fine light and shade without colour, how brown every place is, and where it may be believed.

A picture shows three things on top of each other that belong into different maps: the shape of lines and pores, the brown of freckles, and hair. They are told apart by what each does to light.
Shape shades red, green and blue alike. A freckle takes most from blue. Down hair is a bright thin stroke with nothing dark beside it, a lash a dark stroke that points away from the eye. Under
lashes and brows the lines beside them are carried on (lids.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .. import film
from ..pores import method as m
from ..relief import STEP, sized
from . import face, lids
from .face import BROWS, INNER, JAW, LIDS, LIPS, NOSTRILS, OVAL, away, disk, smooth
from .fast import bank, blur, even

VIEWS = {"front": "face", "west": "face_front_west", "east": "face_front_east"}  # which sharp picture shows which side of the head
SHOTS = {"front": "face", "west": "hair_front_west", "east": "hair_front_east"}  # the portrait of the same name that the page has a camera and lamps for
TAKES = np.float32([0.46, 0.76, 1.0])  # what a freckle takes from red, green and blue, developed: the same in every portrait looked at so far
BROADEST = 3.0  # mm: longer waves are the sculpt's
STROKE = 0.4  # mm: how far to both sides along a stroke is looked whether it is a hair


@dataclass
class Portrait:
    name: str
    light: np.ndarray  # fine light and shade as logarithms, brown and hair taken out; the box of the picture where skin is
    brown: np.ndarray  # how much a freckle takes from blue, logarithm
    use: np.ndarray  # 0 to 1: how far the shape of the skin may be read here
    wide: np.ndarray  # 0 to 1: 0 beside edges of the form, where broad waves are not relief
    skin: np.ndarray  # 0 to 1: where skin is
    box: tuple[int, int, int, int]  # top, bottom, left, right in the sharp picture
    size: tuple[int, int]  # height and width of the sharp picture
    mm: float
    marks: np.ndarray  # the 478 landmarks
    hairy: np.ndarray  # 0 to 1, a quarter as fine: where down hair lies over the skin
    hairs: np.ndarray  # what that hair adds to the light, logarithm; taken out of `light` already
    carried: np.ndarray  # 0 to 1: how far a place shows lines of its neighbours, because a lash or a brow hides its own

    def save(self, file: Path) -> None:
        byte = lambda v: np.clip(v * 255 + 0.5, 0, 255).astype(np.uint8)
        np.savez_compressed(file, light=self.light.astype(np.float16), brown=self.brown.astype(np.float16), use=byte(self.use), wide=byte(self.wide), skin=byte(self.skin), box=self.box, size=self.size, mm=self.mm, marks=self.marks, hairy=byte(self.hairy), hairs=self.hairs.astype(np.float16), carried=byte(self.carried))

    @classmethod
    def load(cls, name: str, file: Path) -> Portrait:
        z = np.load(file)
        real = lambda k: z[k].astype(np.float32) / (255 if z[k].dtype == np.uint8 else 1)
        return cls(name, real("light"), real("brown"), real("use"), real("wide"), real("skin"), tuple(int(v) for v in z["box"]), tuple(int(v) for v in z["size"]), float(z["mm"]), z["marks"], real("hairy"), real("hairs"), real("carried"))


def seen_in(at: np.ndarray, seen: np.ndarray, lay_mm: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """How squarely the picture sees the skin at every place, from where the merge step found each place of the layout in it (`wrap/places.npz`); and what a pixel is worth in mm.
    lay_mm: mm a texel of the layout, for every second one of them."""
    at, seen, lay_mm = at[::2, ::2].astype(np.float32) / 65535 * [size[1], size[0]], seen[::2, ::2].astype(np.float32) / 255, 2 * lay_mm
    h, w, on = size[0] // STEP, size[1] // STEP, seen > 0.004
    q = np.clip(np.floor(at[on] / STEP).astype(int), 0, [w - 1, h - 1])
    cell = q[:, 1] * w + q[:, 0]
    count = np.bincount(cell, minlength=h * w).reshape(h, w).astype(np.float32)
    s = blur(np.bincount(cell, seen[on], h * w).reshape(h, w).astype(np.float32), 2.5) / np.maximum(blur(count, 2.5), 1e-3) * (blur(count, 2.5) > 0.02)
    gy, gx = np.gradient(at, axis=(0, 1))
    big = np.sqrt(np.maximum((gx**2).sum(-1), (gy**2).sum(-1)))
    square = (seen > 0.97) & (big > 0)
    return s.astype(np.float32), float(np.median(lay_mm[square] / big[square]))


def hair_in(pic: np.ndarray, skin: np.ndarray, q: np.ndarray, mm: float) -> np.ndarray:
    """Hair of the head that lies over the skin: much more colour or much darker than skin, and it comes from beyond the face; lips and nostrils do not. Single dark dots are freckles."""
    lab = face.soft(cv2.cvtColor(cv2.resize(pic, skin.shape[::-1], interpolation=cv2.INTER_AREA).astype(np.float32) / 255, cv2.COLOR_RGB2LAB), 0.5 / mm)
    mid = np.median(lab[skin > 0.9], 0)
    hair = ((np.hypot(lab[..., 1], lab[..., 2]) > np.hypot(mid[1], mid[2]) + 13) | (lab[..., 0] < mid[0] - 34)).astype(np.uint8)
    n, which, box, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(hair, cv2.MORPH_OPEN, disk(0.8 / mm)))
    dot = (box[:, 4] * mm * mm < 14) & (np.maximum(box[:, 2], box[:, 3]) < 2.2 * np.minimum(box[:, 2], box[:, 3]))
    comes = np.zeros(n, bool)
    comes[np.unique(which[away(skin.shape, q, OVAL, mm) > 0])] = True
    comes[0] = False
    return (comes & ~dot)[which]


def strands(light: np.ndarray, hair: np.ndarray, mm: float) -> np.ndarray:
    """Single strands that lie over the skin beside the head's hair, 0 to 1: dark, thin, and straight for longer than any line of the skin there. light: logarithm; hair: from `hair_in`, STEP times
    as coarse. Lines round the eyes and beside the nose are as long, but further from the hair."""
    half = cv2.resize(light, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    dark = cv2.morphologyEx(half, cv2.MORPH_CLOSE, disk(0.22 / mm / 2)) - half
    near = cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5) * mm * STEP < 16
    found = (lids.lines(dark, 3.5, 2 * mm)[0] > 0.055) & cv2.resize(near.astype(np.uint8), half.shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)
    return cv2.resize(np.clip(blur(cv2.dilate(found.astype(np.float32), disk(0.2 / mm / 2)), 0.5) * 1.3, 0, 1), light.shape[::-1], interpolation=cv2.INTER_LINEAR)


def spots_by_colour(fine: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """What freckles take from blue, where only the colour of the picture tells them from shade: browner and darker than what lies around them, and larger than a pore."""
    lum = fine @ face.MIX
    brown = blur((fine[..., 0] - fine[..., 2]) / float(TAKES[2] - TAKES[0]), 0.10 / mm)
    noise = 1.48 * float(np.median(np.abs(brown[w > 0.9][::7])))
    amount = np.clip(brown - 1.2 * noise, 0, None) * (blur(lum, 0.1 / mm) < 0)
    n, which, box, _ = cv2.connectedComponentsWithStats((amount > 0.8 * noise).astype(np.uint8), connectivity=4)
    keep = box[:, 4] * mm * mm > 0.03
    keep[0] = False
    k = float(TAKES @ face.MIX)
    return np.minimum(blur(amount * keep[which], 0.05 / mm), np.maximum(-blur(lum, 0.06 / mm), 0) / k)


def strokes(mm: float) -> list[np.ndarray]:
    """What averages along a line of about a millimetre, in lids.WAYS directions."""
    half = int(2.6 * STROKE / mm)
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32) * mm
    out = []
    for i in range(lids.WAYS):
        t = i * np.pi / lids.WAYS
        k = np.exp(-0.5 * (((xx * np.cos(t) + yy * np.sin(t)) / STROKE) ** 2 + ((-xx * np.sin(t) + yy * np.cos(t)) / (0.5 * mm)) ** 2))
        out.append(k / k.sum())
    return out


def without_hair(t: np.ndarray, w: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """t: fine light and shade; w: where skin is. Returns what down hair adds to it, and where such hair lies (0 to 1, a quarter as fine). Somebody else draws the hairs.

    A hair is a thin bright stroke with nothing as dark beside it, and in a field of hair nearly all of them go one way. Lines of the skin have a dark side as strong as the bright one, or their
    light sits in single dots on the ridges and not along the whole line."""
    q = (t.shape[1] // 4, t.shape[0] // 4)
    less = lambda v: cv2.resize(v.astype(np.float32), q, interpolation=cv2.INTER_AREA)
    over = less(w) + 1e-3
    far = lambda v, reach=2.0: even(less(v), over, reach / mm / 4)
    e, thin = blur(t, 0.03 / mm), disk(0.065 / mm)
    up, down = e - cv2.morphologyEx(e, cv2.MORPH_OPEN, thin), cv2.morphologyEx(e, cv2.MORPH_CLOSE, thin) - e
    fine = (t - even(t, w + 1e-3, face.CUT * 0.9 / mm)).astype(np.float32)
    bright, dark, line, cos, sin = (np.zeros(t.shape, np.float32) for _ in range(5))
    for i, (b, d, v) in enumerate(bank((up, down, fine), strokes(mm))):  # the best direction at every place
        a = 2 * np.pi * i / lids.WAYS
        cos, sin = np.where(b > bright, np.cos(a) * b, cos), np.where(b > bright, np.sin(a) * b, sin)
        bright, dark, line = np.maximum(bright, b), np.maximum(dark, d), np.where(np.abs(v) > np.abs(line), v, line)
    power = far(bright * bright)
    ratio, one_way = np.sqrt(power / np.maximum(far(dark * dark), 1e-9)), np.hypot(far(cos * bright), far(sin * bright)) / np.maximum(power, 1e-9)
    skew = lambda v: far(v**3, 2.5) / np.maximum(far(v * v, 2.5), 1e-9) ** 1.5
    in_lines = skew(line)
    hairy = smooth((ratio - 1.14) / 0.14) * smooth((one_way - 0.12) / 0.2) * smooth((in_lines - 0.15) / 0.2) * smooth((in_lines / np.maximum(skew(fine), 0.15) - 0.55) / 0.25)
    adds = np.where(np.sign(line) == np.sign(fine), np.sign(line) * np.minimum(1.25 * np.abs(line), np.abs(fine)), 0)
    return (adds * cv2.resize(hairy.astype(np.float32), t.shape[::-1])).astype(np.float32), hairy.astype(np.float32)


def where(pic: np.ndarray, skin: np.ndarray, q: np.ndarray, mm: float, front: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """On the small picture: how far the skin may be read for its shape, where broad waves are not relief because the form itself turns, and where the hair of the head lies. Round the eyes the picture from the front is read by
    lids.py; from the side they are left out."""
    shape = skin.shape
    off = np.ones(shape, np.float32)
    for p, near, soft in () if front else [(b, 1.5, 2.5) for b in BROWS] + [(e, 6.0, 2.5) for e in LIDS]:
        off *= smooth((away(shape, q, p, mm) - near) / soft)
    hair = hair_in(pic, skin, q, mm)
    off *= smooth((cv2.distanceTransform((~hair).astype(np.uint8), cv2.DIST_L2, 5) * mm - 1.2) / 2.5)
    clean = face.light(cv2.resize(pic, shape[::-1], interpolation=cv2.INTER_AREA))[..., 1:].mean(2)

    def steep(r: float) -> np.ndarray:
        gy, gx = np.gradient(blur(clean, r / mm), mm)
        return np.hypot(gx, gy).astype(np.float32)

    if front:
        shut = np.zeros(shape, np.uint8)
        cv2.polylines(shut, [np.rint(q[list(INNER[:11])]).astype(np.int32)], False, 1)
        off *= smooth((cv2.distanceTransform(1 - shut, cv2.DIST_L2, 5) * mm - 0.5) / 0.9)  # the line of the mouth is an edge and no crease
        off *= 1 - smooth((blur(cv2.dilate(steep(0.45), disk(0.3 / mm)), 0.25 / mm) - 0.34) / 0.16)
        area = np.zeros(shape, np.uint8)
        cv2.fillPoly(area, [np.vstack([q[list(JAW)], [[shape[1] + 50, -50], [-50, -50]]]).astype(np.int32)], 1)
        off *= smooth((cv2.distanceTransform(cv2.copyMakeBorder(area, 0, 1, 0, 0, cv2.BORDER_CONSTANT, value=0), cv2.DIST_L2, 5)[:-1] * mm - 1) / 2)  # the jaw hides the neck
        turned = smooth((cv2.erode(skin, disk(1.0 / mm)) - 0.10) / 0.22)
    else:
        off *= smooth((away(shape, q, LIPS, mm) - 0.8) / 1.5) * smooth((away(shape, q, NOSTRILS, mm) - 1.5) / 2)
        turned = smooth((skin - 0.3) / 0.35)
    form = steep(0.9)
    n, which, box, _ = cv2.connectedComponentsWithStats((form > 0.10).astype(np.uint8))
    small = np.hypot(box[:, 2], box[:, 3]) * mm < 6.5  # a large freckle is no edge of the form
    small[0] = False
    wide = 1 - smooth((blur(cv2.dilate(np.where(small[which], 0, form), disk(0.5 / mm)), 0.4 / mm) - 0.13) / 0.09)
    if front:  # the crease along the tips of the lower lashes is as steep as an edge, but it is a line of the skin
        wide = np.maximum(wide, smooth((9 - np.minimum(*(away(shape, q, e, mm, False) for e in LIDS))) / 1.5))
    return (off * turned).astype(np.float32), wide.astype(np.float32), hair


def read(name: str, picture: Path, places: dict, say) -> Portrait:
    """places: `at` and `seen` of this picture from wrap/places.npz, `sight` from head.in_sight, and `mm` from head.texels."""
    pic = face.load(picture)
    size, front = pic.shape[:2], name == "front"
    seen, mm = seen_in(places["at"], places["seen"], places["mm"], size)
    q, small = face.points(pic), mm * STEP
    skin = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, disk(1.6 / small))  # single strokes in what the merge step takes for skin are down hair or lines
    # It also leaves out highlights, lips and all that is near an eye. Within the face the sculpt says what the camera sees.
    oval = np.zeros(skin.shape, np.uint8)
    cv2.fillPoly(oval, [np.rint(q[list(OVAL)] / STEP).astype(np.int32)], 1)
    skin = np.maximum(skin, seen_in(places["at"], places["sight"], places["mm"], size)[0] * smooth((cv2.distanceTransform(oval, cv2.DIST_L2, 5) * small - 4) / 4))
    eyes, bare = [], pic
    if front:
        bare = pic.copy()
        for i, (a0, a1, b0, b1) in enumerate(lids.boxes(q, size, mm)):
            shows, is_skin = lids.look(pic[a0:a1, b0:b1], q - [b0, a0], i, mm)
            eyes.append(((a0, a1, b0, b1), shows, is_skin))
            bare[a0:a1, b0:b1] = (pic[a0:a1, b0:b1] * shows[..., None] + lids.grown(pic[a0:a1, b0:b1].astype(np.float32), shows, mm, (0.5, 1.5, 4.0)) * (1 - shows[..., None])).clip(0, 255)
    use, wide, hair = where(bare, skin, q / STEP, small, front)
    del bare
    ys, xs = np.nonzero(np.maximum(use, 0) > 0.02)
    e = int(4 / small)
    y0, y1, x0, x1 = max(0, ys.min() - e), min(skin.shape[0], ys.max() + e), max(0, xs.min() - e), min(skin.shape[1], xs.max() + e)
    box = (y0 * STEP, y1 * STEP, x0 * STEP, x1 * STEP)
    cut, shape = np.s_[box[0] : box[1], box[2] : box[3]], (box[1] - box[0], box[3] - box[2])
    big = lambda v: sized(v[y0:y1, x0:x1].astype(np.float32), shape)
    use, wide, w = big(use), big(wide), big(np.clip(skin * 1.6, 0, 1))
    whole, round_eyes = w.copy(), []
    for (a0, a1, b0, b1), shows, is_skin in eyes:
        t0, t1, l0, l1 = max(a0, box[0]), min(a1, box[1]), max(b0, box[2]), min(b1, box[3])
        to, of = np.s_[t0 - box[0] : t1 - box[0], l0 - box[2] : l1 - box[2]], np.s_[t0 - a0 : t1 - a0, l0 - b0 : l1 - b0]
        use[to] *= shows[of]
        w[to] *= shows[of]
        whole[to] *= is_skin[of]
        round_eyes.append(to)
    fine = lambda v: np.dstack([v[..., c] - even(v[..., c], w + 1e-3, face.CUT * BROADEST / mm) for c in range(3)])
    lit = face.light(pic[cut])
    strand = strands(lit @ face.MIX, hair[y0:y1, x0:x1], mm)
    lit = fine(lit)
    del pic
    brown = spots_by_colour(lit, w, mm)
    lit = lit + brown[..., None] * TAKES
    which, soft_ = m.find_spots(-brown * float(TAKES @ face.MIX), w, mm)
    lit = np.dstack([m.under_spots(lit[..., c], -brown * TAKES[c], which, soft_, mm) for c in range(3)])
    t = (lit @ face.MIX).astype(np.float32)
    hairs, hairy = without_hair(t, w, mm)
    t = t - hairs
    brown, carried = brown * np.clip(w * 2, 0, 1) * (1 - strand), np.zeros(shape, np.float32)
    for to in round_eyes:
        carried[to] = np.maximum(carried[to], whole[to] * (1 - use[to]))
        t[to] = lids.carry_on(t[to], use[to], mm) * whole[to]
        use[to] = np.maximum(use[to], whole[to])
    if strand.max() > 0.1:  # under a single strand: the skin on both sides of it
        there = blur(1 - strand, 0.15 / mm)
        t = t * (1 - strand) + strand * blur(t * (1 - strand), 0.15 / mm) / np.maximum(there, 0.05) * np.clip(there * 3, 0, 1)
    w = whole
    # The red of the lips has its lines from the mouth part of the page, which moves them with the lips: nothing of them here, and nobody makes up for that.
    red = np.zeros(skin.shape, np.uint8)
    cv2.fillPoly(red, [np.rint(q[list(LIPS)] / STEP).astype(np.int32)], 1)
    red = big(smooth(cv2.distanceTransform(red, cv2.DIST_L2, 5) * small / 1.2))
    t, brown, hairs, carried = t * (1 - red), brown * (1 - red), hairs * (1 - red), np.maximum(carried, red)
    say(f"{name}: skin read on {float((use > 0.5).sum()) * mm * mm / 100:.0f} cm2 at {mm:.4f} mm a pixel; it varies by {100 * float(t[use > 0.9].std()):.1f}%, brown by {100 * float(brown[use > 0.9].std()):.1f}% of the blue light. Down hair lies on {100 * float(sized(hairy, shape)[use > 0.9].mean()):.0f}%, lines carried on over {float(carried.sum()) * mm * mm / 100:.1f} cm2")
    return Portrait(name, t.astype(np.float32), brown.astype(np.float32), use, wide, w, tuple(int(v) for v in box), tuple(int(v) for v in size), float(mm), q, hairy, hairs, carried)
