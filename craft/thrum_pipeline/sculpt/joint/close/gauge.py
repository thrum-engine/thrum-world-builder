"""What the page still lacks, or has too much of, beside the portrait: by place and size of the waves. The next round takes it from here.

Pictures are never compared pixel by pixel, because pores of two pictures never fall on each other exactly. What is compared is how strongly each varies in a band, averaged over some
millimetres round every place, and the two faces are laid on each other by their landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .. import film
from ..relief import STEP
from . import face
from .face import BANDS, CUT, even, smooth
from .portrait import SHOTS, Portrait
from .solve import FIRST

GOALS = (1.0, 1.0, 1.0)  # share of the portrait's contrast wanted in each band, everywhere
CEILING = 1.05  # and no place above this: a place that is told so has already been taken down again
MOST = (3.0, 3.0, 3.0)  # how strongly a band of the light may be laid on at most: what needs more is noise of the picture
SHALLOWEST = 0.4  # of the depth that the portrait's own shade was solved for
SETTINGS = {  # single parts of the skin's fine light, photographed one by one. Without fine hair: it is taken out of the portrait too
    "new": {},
    "relief": {"down": 0, "soft": 0, "grain": 0},
    "slopes": {"down": 0, "soft": 0, "grain": 0, "cave": 0, "dull": 0},
    "plain": {"down": 0, "soft": 0, "grain": 0, "cave": 0, "dull": 0, "slopes": 0},
}


@dataclass
class Lacks:
    light: np.ndarray  # how strongly the light is laid on, by band and place
    brown: np.ndarray  # how much more or less brown the freckles need, on the small picture
    depth: np.ndarray  # how much of its depth the relief keeps: below 1 where its slopes alone shade more than wanted, which no light takes back


def keep(lacks: dict[str, Lacks], shine: np.ndarray | None, file: Path) -> None:
    """Where a run stands, so that another one can go on from there."""
    np.savez_compressed(file, **{f"{n}_{k}": getattr(v, k).astype(np.float16) for n, v in lacks.items() for k in ("light", "brown", "depth")}, **({} if shine is None else {"shine": shine.astype(np.float16)}))


def kept(file: Path) -> tuple[dict[str, Lacks], np.ndarray | None]:
    with np.load(file) as z:
        get = lambda k: z[k].astype(np.float32)
        return {n: Lacks(*(get(f"{n}_{k}") for k in ("light", "brown", "depth"))) for n in {k.split("_")[0] for k in z.files if "_" in k}}, get("shine") if "shine" in z.files else None


SPREAD = lambda q: float(np.median(np.linalg.norm(q[:468] - q[:468].mean(0), axis=1)))  # how large a face is in a picture


def small_copy(picture: np.ndarray, p: Portrait, q1: np.ndarray) -> tuple[np.ndarray, float]:
    """The sharp portrait as large as the page draws this head, and how many mm a pixel is then. Of a head from the side the page shows more round about, so its pixels are larger there: waves they
    cannot show must not count as missing. q1: landmarks on the page's picture."""
    mm = p.mm * SPREAD(p.marks) / SPREAD(q1)
    k = p.mm / mm
    size = round(picture.shape[1] * k), round(picture.shape[0] * k)
    # As portrait.py makes the page's own yardstick. Any blur here takes contrast off the portrait, and the page then stays softer than it.
    return np.dstack([np.asarray(Image.fromarray(c.astype(np.float32)).resize(size, Image.LANCZOS)) for c in cv2.split(picture)]).clip(0, 255), mm


def shallower(slopes: list, theirs: list, was: np.ndarray, speed: float) -> np.ndarray:
    """slopes, theirs: what the slopes alone and the portrait vary by in each band, squared. The finest waves count by themselves: they are easily too strong where the others are not."""
    fits = lambda bands: np.sqrt(sum(GOALS[b] ** 2 * theirs[b] for b in bands) / np.maximum(sum(slopes[b] for b in bands), 1e-9))
    return np.clip(was * np.minimum(fits((1, 2)), fits((0,))) ** speed, SHALLOWEST, 1)


def strength(p: Portrait, picture: np.ndarray) -> list[np.ndarray]:
    """How strong a portrait's own fine shade is in each band, squared, on its small picture (STEP)."""
    y0, y1, x0, x1 = p.box
    half = lambda v: cv2.resize(v, (v.shape[1] // 2, v.shape[0] // 2), interpolation=cv2.INTER_AREA)
    light = face.light(half(picture[y0:y1, x0:x1])) - half(p.hairs)[..., None]
    return [cv2.resize(v, (p.use.shape[1] // STEP, p.use.shape[0] // STEP), interpolation=cv2.INTER_AREA) for v in face.by_size(light, 2 * p.mm, half(p.use * p.skin * (1 - p.carried)))[0]]


def lacks(p: Portrait, picture: np.ndarray, pages: dict[str, np.ndarray], last: Lacks | None, own: np.ndarray, say, speed: float = 0.9, milder: list[np.ndarray] | None = None) -> Lacks:
    """picture: the sharp portrait. pages: SETTINGS as photographed. own: head.owned. milder: how strong the same skin is in another portrait (strength, head.across). Where the two disagree by more than
    a third, the milder one is right: rather too little than too much."""
    front = p.name == "front"
    q1 = face.points(pages["slopes"])
    photo, m0 = small_copy(picture, p, q1)
    hairs = np.zeros(p.size, np.float32)
    hairs[p.box[0] : p.box[1], p.box[2] : p.box[3]] = p.hairs
    hairs = np.asarray(Image.fromarray(hairs).resize(photo.shape[1::-1], Image.LANCZOS))  # drawn by somebody else: skin must not make up for them
    y0, _, x0, _ = p.box
    h, w = p.use.shape[0] // STEP, p.use.shape[1] // STEP
    small = lambda v: cv2.resize(v, (w, h), interpolation=cv2.INTER_AREA)
    use, unit = small(p.use * p.skin * (1 - p.carried)) * own, p.mm * STEP
    q0, m1 = p.marks * p.mm / m0, m0
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    on_photo = np.dstack([(gx * STEP + x0 + STEP / 2) * p.mm / m0, (gy * STEP + y0 + STEP / 2) * p.mm / m0])
    on_page = face.lay_on((q0 * m0 / p.mm - [x0, y0]) / STEP, q1, (h, w))
    pull = lambda v, at: cv2.remap(v.astype(np.float32), at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def mask(shape: tuple, q: np.ndarray) -> np.ndarray:  # what may be read, in a picture's own frame
        at = face.lay_on(q, (q0 * m0 / p.mm - [x0, y0]) / STEP, shape)
        return cv2.remap(use, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0)

    w0, w1 = mask(photo.shape[:2], q0), mask(pages["slopes"].shape[:2], q1)
    theirs, bright = ([pull(v, on_photo) for v in vs] for vs in face.by_size(face.light(photo) - hairs[..., None], m0, w0))
    if milder is not None:
        less = [np.where(m * (4 / 3) ** 2 < t, m / np.maximum(t, 1e-12), 1) for m, t in zip(milder, theirs)]
        say(f"{p.name}: the front picture is milder by more than a third on {' '.join(f'{100 * float((v < 1)[use > 0.8].mean()):.0f}%' for v in less)} of this skin, and is followed there")
        theirs, bright = ([v * k for v, k in zip(vs, less)] for vs in (theirs, bright))
    plain = face.light(pages["plain"])
    ours = lambda a, which=0: [pull(v, on_page) for v in face.by_size(a, m1, w1)[which]]
    brighter = ours(face.light(pages["relief"]), 1)  # with its freckles, as hers
    slopes, both, rest = ours(face.light(pages["slopes"]) - plain), ours(face.light(pages["relief"]) - plain), ours(plain)
    was = last or Lacks(np.full((3, h, w), FIRST, np.float32), np.ones((h, w), np.float32), np.ones((h, w), np.float32))
    calm = lambda v, reach=2.0: even(v.astype(np.float32), use, reach / unit)
    light = []
    for b in range(3):
        # Slopes are strongest half way down and light in the depth, so the two add up like the sides of a right angle.
        have = np.maximum(both[b] - slopes[b], 0.02 * both[b] + 1e-9)
        wish = np.maximum(GOALS[b] ** 2 * theirs[b] - rest[b] - slopes[b], (0.2 * GOALS[b]) ** 2 * theirs[b])
        # What is too much already never becomes more; nor what is so because the colour of the skin has fine contrast as well. But half of her relief stays in any case.
        whole = GOALS[b] * np.sqrt(np.minimum(theirs[b] / np.maximum(both[b] + rest[b], 1e-9), np.where(both[b] > theirs[b] / 4, bright[b] / np.maximum(brighter[b], 1e-9), np.inf)))
        light.append(np.clip(np.minimum(np.sqrt(wish / have), np.where(whole < 1, whole, np.inf)), 0.25, 2.5))
    if 2.5 * m0 > BANDS[1]:  # pixels too large to say anything about the finest
        light[0] = light[1]
    depth = calm(shallower(slopes, theirs, was.depth, speed))
    strong = np.stack([calm(np.clip(was.light[b] * light[b] ** speed, 0.02, MOST[b])) for b in range(3)])

    def brown(im: np.ndarray, mm: float, mask_: np.ndarray) -> np.ndarray:
        v = face.light(im)
        v = v[..., 0] - v[..., 2]
        v = v * (mask_ > 0.02) + even(v, mask_, 1.2 / mm) * (mask_ <= 0.02)
        return even((face.soft(v, CUT * max(0.5, 2.2 * mm) / mm) - face.soft(v, CUT * 3 / mm)) ** 2, mask_, 4 / mm)

    good, spots, told = use > 0.8, was.brown, ""
    if "new" in pages:  # otherwise the freckles are settled
        more = np.sqrt(pull(brown(photo, m0, w0), on_photo) / np.maximum(pull(brown(pages["new"], m1, w1), on_page), 1e-7))
        spots, told = calm(np.clip(was.brown * (0.97 * more) ** speed, 0.3, 2.0 if front else 1.25), 3.0), f"; brown {1 / float(np.median(more[good])):.2f}"
    shares = [float(np.sqrt(np.mean((both[b] + rest[b])[good]) / np.mean(theirs[b][good]))) for b in range(3)]
    say(f"{p.name}: the page has {' '.join(f'{v:.2f}' for v in shares)} of the portrait's fine shading (waves of {', '.join(f'{a}-{b}' for a, b in zip(BANDS, BANDS[1:]))} mm); wanted {' '.join(str(g) for g in GOALS)}{told}")
    ratio = [np.sqrt((both[b] + rest[b]) / np.maximum(theirs[b], 1e-9))[good] for b in range(3)]
    light_ = [float(np.sqrt(np.mean(brighter[b][good]) / np.mean(bright[b][good]))) for b in range(3)]
    say(f"{p.name}: and {' '.join(f'{v:.2f}' for v in light_)} of all its fine contrast in lightness, freckles included")
    say(f"{p.name}: too smooth (below .8) on {' '.join(f'{100 * float((v < 0.8).mean()):.0f}%' for v in ratio)} of the skin, too rough (above {CEILING}) on {' '.join(f'{100 * float((v > CEILING + 0.05).mean()):.0f}%' for v in ratio)}")
    if (low := float(np.mean(depth[good] < 0.95))) > 0.002:
        say(f"{p.name}: the relief is made shallower on {100 * low:.0f}% of the skin, to {float(np.quantile(depth[good], 0.02)):.2f} of its depth at the least")
    return Lacks(strong, spots, depth)


def held(im: np.ndarray, q: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """How much light small highlights hold above the skin round them, in shares of that skin's own light: skin and lips each by themselves. Every .35 mm."""
    q, cell = face.points(im) if q is None else q, 0.35
    mm = face.mm_of(q)
    k = cell / mm
    s = cv2.resize(face.soft((film.scene(film.linear(im)) @ face.Y).astype(np.float32), 0.45 / mm), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    out = lambda ids, hull=True: face.away(s.shape, q / k, ids, cell, hull)
    within = lambda ids: cv2.distanceTransform((out(ids, False) == 0).astype(np.uint8), cv2.DIST_L2, 5) * cell
    lips = (out(face.LIPS, False) < 0.3) & ~((out(face.INNER, False) < 0.5) & (within(face.LIPS) > 0))
    off = (out(face.LIPS, False) < 1.5) | (out(face.NOSTRILS) < 3) | (within(face.OVAL) < 4)
    for e in face.LIDS:
        off |= out(e, False) < 5
    for b in face.BROWS:
        off |= out(b) < 2
    glow, known = np.zeros(s.shape, np.float32), np.zeros(s.shape, np.float32)
    g = lambda v, r: cv2.GaussianBlur(v.astype(np.float32), (0, 0), r / cell)
    for part, wide in ((lips, 9.0), (~off, 11.0)):
        if part.sum() < 50:
            continue
        base = float(np.median(s[part]))
        near = g(part, 2.0)
        v = np.where(part, s, np.where(near > 0.02, g(s * part, 2.0) / np.maximum(near, 1e-3), base))
        around = g(cv2.medianBlur(np.clip(v / base * 110, 0, 255).astype(np.uint8), int(wide / cell) | 1).astype(np.float32) / 110 * base, 1.0)
        glow += np.clip(v - 1.04 * around, 0, None) / base * part
        known += part
    return g(glow, 2.5), g(known, 2.5), q, k


def shine(first: np.ndarray, page: np.ndarray, last: np.ndarray | None, at: np.ndarray, seen: np.ndarray, lay_mm: float, say, speed: float = 0.85) -> np.ndarray:
    """first: the portrait, about as large as the page's picture. How strongly the skin has to shine, place by place on the flat head (half as fine as `at`), so that its highlights hold as much light as in the portrait. Nothing is believed where neither
    shows one."""
    (e0, k0, q0, c0), (e1, k1, q1, c1) = held(first), held(page)
    to = face.lay_on(q0 / c0, q1 / c1, e0.shape)
    pull = lambda v: cv2.remap(v, to[..., 0], to[..., 1], cv2.INTER_LINEAR)
    a, b = e0 / np.maximum(k0, 0.2), pull(e1) / np.maximum(pull(k1), 0.2)
    more = np.exp(np.log((a + 0.012) / (b + 0.012)) * np.clip(np.maximum(a, b) / 0.02 - 0.4, 0, 1) * np.clip(k0 * 2.5, 0, 1)).astype(np.float32)
    for name, ids in {"tip of the nose": (1, 4), "between the brows": (168, 9), "lower lip": (17, 14), "upper lip": (0, 13)}.items():
        x, y = (q0[list(ids)].mean(0) / c0).astype(int)
        c = np.s_[max(0, y - 9) : y + 10, max(0, x - 9) : x + 10]
        say(f"{name}: highlights hold {100 * a[c].max():.1f}% in the portrait, {100 * b[c].max():.1f} on the page")
    xy, on = at[::2, ::2].astype(np.float32) / 65535 * [first.shape[1] / c0, first.shape[0] / c0] - 0.5, seen[::2, ::2].astype(np.float32) / 255
    lay = lambda v, empty: cv2.remap(v, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=empty)
    on = np.maximum(cv2.morphologyEx(on, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8)), lay((k0 * 2).clip(0, 1), 0.0))
    g = np.exp(np.log(1 + (lay(more, 1.0) - 1) * np.clip(on * 3, 0, 1)) * speed)
    g = np.clip(g if last is None else g * last, 0.25, 1.5)
    return cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5 / (2 * lay_mm))
