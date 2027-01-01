"""What a sharp portrait says the page still lacks, place by place on the flat head: how the skin leans there, and how light it is.

Two witnesses. The normal model (normals.py) draws a fold where the photograph has it and knows both its sides, also where the lamp says nothing; but it makes every fold shallow. The
photograph's own light and shade says how deep a fold is, wherever the lamp grazes it; but freckles, blood and pores are in it too. Shade takes nearly the same share of all three colours, a
freckle takes most of blue and little of red. That holds for the light in front of the camera and not for the numbers in a picture: the film curve squeezes red in bright skin until a fold
looks as brown as a freckle. So everything here is counted in light, with the curve taken off."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..close import face, lids
from ..close.face import BROWS, CUT, LIDS, LIPS, NOSTRILS, OVAL, away, disk, smooth
from . import look
from .flat import Skin, even, from_page, from_photo
from .solve import View, fine_part

TIP, DIM = 0.08, 0.1  # how far the page's skin is leaned, as a slope, and dimmed, as a natural logarithm, to see how it answers
TIPS = (("right", "left", TIP), ("up", "down", TIP), ("bright", "dim", DIM))
BLOOD = np.float32([0.12, 1.0, 0.65])  # what more blood takes of red, green and blue; what a freckle takes is read from the person (brown)
NEAR, FAR = 60, 120  # mm of skin in view of the normal model: from close by it draws every line but takes each piece for flat, from further off it knows better how the piece lies
MEET = 10.0  # mm: waves this long come from both by half
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6)


@dataclass
class Page:
    """A shot of the page, laid flat."""

    now: np.ndarray  # light in red, green and blue, natural log
    answer: np.ndarray  # what a slope of 1 to the right, one up, and light lost (natural logarithm) do to each colour
    normal: np.ndarray  # as the camera sees it: x right, y up, z to it
    right: np.ndarray  # the layout's directions on the skin, the same way
    up: np.ndarray
    seen: np.ndarray  # how squarely, 0 to 1
    layout: np.ndarray  # which place every pixel of the shot shows

    @classmethod
    def of(cls, shot: dict[str, np.ndarray], skin: Skin) -> Page:
        """shot: `now`, `left`, `right`, `up`, `down`, `bright`, `dim` as pictures, `layout`, `normal`, `across` and `upward`: see studio.py."""
        flat, count, _ = from_page(shot["layout"], {k: face.light(shot[k]) for k in ("now", *(n for t in TIPS for n in t[:2]))} | {k: shot[k].astype(np.float32) for k in ("normal", "across", "upward")})
        on = (count > 4).astype(np.float32)
        calm = lambda v: even(v, on, 1.2 / float(np.median(skin.mm[count > 4])))
        answer = np.stack([calm(flat[a] - flat[b]) / (2 * by) for a, b, by in TIPS], -1)
        dense = count / np.maximum(skin.mm**2, 1e-6)  # skin that faces the camera gets the most pixels for its square millimetre
        seen = np.clip(dense / np.quantile(dense[count > 8], 0.97), 0, 1).astype(np.float32)
        near = lambda v: unit(filled(unit(v), np.clip(seen * 4, 0, 1), 0.8 / float(np.median(skin.mm[count > 4]))))
        return cls(flat["now"], answer.astype(np.float32), near(flat["normal"]), near(flat["across"]), near(flat["upward"]), seen, shot["layout"])


def filled(v: np.ndarray, w: np.ndarray, reach: float) -> np.ndarray:
    """What is not known from what lies beside it, over a few texels."""
    return v * w[..., None] + even(v, w + 1e-4, reach) * (1 - w[..., None])


def leans(n: np.ndarray, p: Page) -> np.ndarray:
    """Slopes along the layout of a surface with these normals, over the page's own directions."""
    out = np.cross(p.right, p.up)
    z = np.maximum((n * out).sum(2), 0.25)
    return np.dstack([-(n * p.right).sum(2) / z, -(n * p.up).sum(2) / z]).astype(np.float32)


def turned(n: np.ndarray, to: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The normals seen from where the page's camera stands: the picture they were read from may have been taken from beside it."""
    m = np.einsum("ij,ijk,ijl->kl", w, to, n)
    u, _, v = np.linalg.svd(m)
    r = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    return n @ r.T.astype(np.float32)


def clear_skin(pic: np.ndarray, q: np.ndarray, mm: float) -> np.ndarray:
    """0 to 1 on a picture a quarter as fine: where it shows skin of head and neck and nothing that lies on it. Lids count as far as their edge."""
    k = 4
    shape = (pic.shape[0] // k, pic.shape[1] // k)
    small, p, m = cv2.resize(pic, shape[::-1], interpolation=cv2.INTER_AREA), q / k, mm * k
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (0, 0), 0.5 / m).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    oval = np.zeros(shape, np.uint8)
    cv2.fillPoly(oval, [np.rint(p[list(OVAL)]).astype(np.int32)], 1)
    skin = np.ones(shape, np.float32)
    mid = np.median(lab[cv2.erode(oval, disk(12 / m)) > 0], 0)
    hair = (np.hypot(lab[..., 1], lab[..., 2]) > np.hypot(mid[1], mid[2]) + 13) | (lab[..., 0] < mid[0] - 36)
    for ids, wide in ((LIPS, 1.5), (NOSTRILS, 1.0), (LIDS[0], 9.0), (LIDS[1], 9.0)):  # what is dark or red there is no hair of the head
        hair &= away(shape, p, ids, m) > wide
    _, which, box, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, disk(0.8 / m)))
    large = box[:, 4] * m * m > 14
    large[0] = False
    skin *= smooth((cv2.distanceTransform((~large[which]).astype(np.uint8), cv2.DIST_L2, 5) * m - 0.8) / 1.5)
    for b in BROWS:
        skin *= smooth((away(shape, p, b, m) - 0.3) / 1.2)
    for e in LIDS:
        skin *= smooth((away(shape, p, e, m, False) - 0.3) / 0.6)
    skin *= smooth((away(shape, p, LIPS, m, False) - 0.3) / 0.8) * smooth((away(shape, p, NOSTRILS, m) - 0.5) / 1.0)  # lips have a study of their own
    return cv2.resize(skin.astype(np.float32), pic.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def lashes(pic: np.ndarray, q: np.ndarray, mm: float) -> np.ndarray:
    """0 to 1, on the picture itself: where a lash, a hair of the brow or the shade between them hides the skin round the eyes."""
    dark = np.zeros(pic.shape[:2], np.float32)
    for i, (a0, a1, b0, b1) in enumerate(lids.boxes(q, pic.shape[:2], mm)):
        shows, skin = lids.look(pic[a0:a1, b0:b1], q - [b0, a0], i, mm)
        dark[a0:a1, b0:b1] = np.maximum(dark[a0:a1, b0:b1], skin - shows)
    return dark


def brown(light: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """What a freckle of this person takes of red, green and blue: whatever goes along with the difference of red and green in marks of 1 to 3 mm. Shade has no such difference."""
    d = (even(light, w + 1e-4, CUT * 1.0 / mm) - even(light, w + 1e-4, CUT * 3.0 / mm))[w > 0.8]
    c = d[:, 0] - d[:, 1]
    f = np.array([np.mean(d[:, i] * c) for i in range(3)])
    return (f / f[1]).astype(np.float32)


@dataclass
class Portrait:
    """One sharp portrait, laid flat. Nothing in it depends on the page."""

    name: str
    light: np.ndarray  # in red, green and blue, natural log
    clear: np.ndarray  # 0 to 1: shows skin, and no lash or hair over it
    sight: np.ndarray  # 0 to 1: how squarely, as far as the sculpt can say
    eyes: np.ndarray  # 1 round the eyes in the picture from the front, where lids have a shape that is not the sculpt's
    normals: tuple[np.ndarray, np.ndarray]  # read from NEAR and from FAR, as its own camera sees them
    part: np.ndarray  # which part of the face each place belongs to (look.py)


def lay(name: str, pic: np.ndarray, normals: dict[str, np.ndarray], at: np.ndarray, sight: np.ndarray, mm: float, size: int) -> Portrait:
    """at and sight: where the picture has every place of the layout, and how squarely it sees it (0 to 255), from wrap/places.npz and close/head.py. mm: of a pixel. normals: view_60 and view_120."""
    q = face.points(pic)
    small = lambda v: from_photo(v.astype(np.float32), at, size)
    strokes = lashes(pic, q, mm)
    free = 1 - small(strokes)
    eighth = (pic.shape[0] // 8, pic.shape[1] // 8)
    eyes = small(cv2.resize(sum(smooth((9 - away(eighth, q / 8, e, mm * 8)) / 3) for e in LIDS), pic.shape[1::-1])) if name == "front" else np.zeros((size, size), np.float32)
    less = 1 - cv2.resize(strokes, normals[f"view_{NEAR}"].shape[1::-1], interpolation=cv2.INTER_AREA)
    n = at.shape[0] // size
    xy = at[n // 2 :: n, n // 2 :: n].astype(np.float32) / 65535 * np.float32([eighth[1], eighth[0]])
    part = cv2.remap(look.parts(eighth, q / 8, mm * 8), xy[..., 0], xy[..., 1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    light = small(face.light(pic) * (1 - strokes)[..., None]) / np.maximum(free, 0.05)[..., None]
    # Under the chin these portraits show the edge of the jaw's shadow and no lines: a neck needs a picture and a view of its own.
    clear = small(clear_skin(pic, q, mm)) * smooth((free - 0.35) / 0.4) * (part != look.NECK)
    return Portrait(name, light, clear, cv2.resize(sight.astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_AREA), eyes,
                    tuple(unit(small(normals[f"view_{v}"].astype(np.float32) * less[..., None])) for v in (NEAR, FAR)), part)


def compare(p: Portrait, page: Page, skin: Skin, say) -> tuple[View, np.ndarray]:
    """What the page lacks beside a portrait, and the slopes the portrait's normals give the skin."""
    texel = float(np.median(skin.mm[page.seen > 0.5]))
    # The lids are no longer the sculpt's, so the sculpt cannot say whether the picture sees them.
    drawn = np.clip(even(page.seen, np.ones_like(page.seen), 1.0 / texel) * 2, 0, 1)  # single lashes of the page do not count
    w = p.clear * np.maximum(smooth((p.sight - 0.15) / 0.45) * smooth((page.seen - 0.12) / 0.3), p.eyes * smooth((drawn - 0.3) / 0.4)) * skin.known
    near, far = (turned(n, page.normal, w) for n in p.normals)
    both = (far * page.normal).sum(2)
    s = CUT * MEET / texel
    near, far, have = leans(near, page), leans(far, page), leans(page.normal, page)
    want = near - even(near, w + 1e-4, s) + even(far, w + 1e-4, s)
    # Where the two disagree by more than half a right angle they do not show the same place: an edge lies a little beside its own.
    away_ = float(np.degrees(np.arccos(np.clip(np.median(both[w > 0.9]), -1, 1))))
    w = w * smooth((both - 0.72) / 0.14)
    lit = w * np.clip(page.seen * 3, 0, 1)
    f = brown(p.light, w, texel)
    say(f"{p.name}: skin on {float((w * skin.mm**2).sum()) / 100:.0f} cm2, where the page leans {away_:.1f} degrees beside the portrait's normals; a freckle takes {f[0]:.2f} of red and {f[2]:.2f} of blue for each 1 of green")
    return View(p.name, fine_part(want - have, w, skin), w.astype(np.float32), fine_part(p.light - page.now, lit, skin), page.answer, lit.astype(np.float32), np.stack([f, BLOOD])), want


def again(page: Page, picture: np.ndarray) -> np.ndarray:
    """The light in a new picture of the same shot, laid flat."""
    return from_page(page.layout, {"now": face.light(picture)})[0]["now"]
