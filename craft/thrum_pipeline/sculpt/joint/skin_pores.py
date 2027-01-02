"""Pores and fine lines of a face, where the picture she was cast with shows them.

The relief of a head is read from large heads that were drawn again from the sheet, and drawn again skin comes out nearly without pores. Made as strong as in her portrait by one number for all of it, that
relief gave light specks on even skin, as sandpaper has them: the amount of fine detail was right and the skin looked like plastic. In the picture she was cast with pores are small dark points in rows, and
fine lines run where she has them. Laid over the page's own, that detail alone makes the face look real; her light and colour laid over it do not.

So what is finer than some millimetres is taken from that picture, where its camera looks at the skin, and the heads only say how everything else lies. The page draws her as the camera saw her, and where the
two differ in light, pixel by pixel, the grey of the skin (the second colour of relief.webp) is changed until they agree. What is dark there is also deep: with the light of a studio from all sides a pore is
dark because little light finds its way in. So the same picture says how the surface rises and falls, and a lamp from the side and the shine on top find her pores too.

Where that camera does not see her, round the sides of face and neck, no picture of hers shows pores at all. There her own skin is carried on: the pores of the picture, without its freckles, in pieces from the
nearest places where skin faces the camera. Not what the page was given in front: that only makes up for what the page shows there besides, and carried round it was three times as strong as any pore of hers.
How strong they are the picture still says a good way round, for it sees the sides of a nose at a slant: too slanted to tell one pore from the next, and plain enough to tell smooth skin from rough. As strong as
on the cheek they came from they lay on the nose like the strokes of a brush.

The heads' own fine relief lies under that, and it is about twice as deep as what her picture shows. Beside the picture it is made as deep as hers is within it, or cheeks turn coarse where they turn away.

All of it starts from the relief as the heads gave it, which is kept beside the skin (heads/). Laid on what an earlier run had left, the sides became rougher with every run.

Freckles are no pores: their colour has been laid down before (skin_spots), and what is asked here is only what the page still lacks. Brows, lashes, eyes and hair before the forehead are left alone.

    .venv/bin/python -m thrum_pipeline.sculpt.joint.skin_pores <id> [pictures, joined by commas] [--check] [--sides] [--look file.jpg]
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from . import brow_skin
from . import close_ups as C
from . import skin_spots as S
from .skin_sheets import DEEP, SHADE

FINE, BROAD = 0.1, 1.3  # mm: between these blurs lies what a pore, a fine line and the grain of skin are made of. What is broader belongs to the shape and to the tone of the skin
BANDS = (0.25, 0.5), (0.5, 1.0), (1.0, 2.0)  # mm
MOST = 0.3  # natural log of light: a darker line is the edge of something else
EDGE = 0.16  # natural log of light over one to three millimetres: where a picture changes as much as that, a feature begins, and no pore is asked for
GREY = 0.055  # natural log of light for a hundredth of a mm in the second colour: the whole scale is a third of the light to either side
DEPTH = 0.12  # mm deep for a natural log of 1 in darkness
LASHES = 4.5  # mm round the opening of an eye
TURNED = 0.5, 0.78  # cosine of the angle between skin and camera. On skin turned further a pore is so narrow in the picture that it comes out drawn into a dash, and along the jaw the dashes look like stubble
FRONT = 0.8, 0.9  # the same, where skin may be carried from: pores that the picture shows at a slant are drawn together, and came out as worms
RED = 0.46  # of what a freckle takes from blue light, as much does it take from red (skin.py); a pore takes as much from both
SLANT = 0.12, 0.3  # the same, as far round as a picture can tell how strong the pores are, though no longer which
ROUND = 2.0  # mm over which that is asked
IN_LIGHT = 0.25  # of the relief, that a lamp sees as light and shade (relief_in_light). With more, pores are pits wherever light grazes the skin
HEADS = 1.7  # times as strong as the large heads show it: the grey of folds and lines where nothing better is known. Drawn again they have so much less of it than the picture they belong to
PIECE = 5.0  # mm from the middle of one carried piece of skin to the next
NEAREST = 300  # places a piece is taken from by chance: of 40 the same pores came back every few millimetres
CARRIED = 0.7  # of their strength, toward the sides, where pores are smaller than in the middle of a face
FINER = {"ears": 0.6, "eyes": 0.5, "lips": 0.0, "brows": 0.6, "neck": 0.7}  # of that, on skin that has finer ones still
FOLDS = "ears", "eyes", "lips"  # where the finest the heads show is the shape itself
LUMA = np.float32([0.2126, 0.7152, 0.0722])


def light(im: np.ndarray) -> np.ndarray:
    """How light every pixel is, natural log."""
    return np.log(C.undone(im).astype(np.float32) @ LUMA + 0.006)


def detail(v: np.ndarray, w: np.ndarray, mm: float, fine: float = FINE, broad: float = BROAD) -> np.ndarray:
    """What of v lies between two blurs, asking only where w is."""
    blur = lambda s: v if s < 0.35 else cv2.GaussianBlur(v * w, (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
    return (blur(fine / mm) - blur(broad / mm)) * (w > 0)


def pores(photo: np.ndarray, skin: np.ndarray, mm: float) -> np.ndarray:
    """What of a picture's fine detail is shade and no pigment, natural log of light."""
    red, blue = (np.clip(detail(np.log(C.undone(photo)[..., c].astype(np.float32) + 0.006), skin, mm), -MOST, MOST) for c in (0, 2))
    return (red - RED * blue) / (1 - RED)


def places(at: np.ndarray, sure: np.ndarray, window: tuple, size: int, small: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """For every texel of the face's window the pixel that shows it, and how surely one does. Places lie side by side as smoothly as the face does, so they are found on a small map and read between: what the
    picture holds is then taken from it once, as sharp as it is."""
    high, wide = at.shape[:2]
    yy, xx = np.mgrid[:high, :wide].astype(np.float32)
    v, w = S.laid(at, np.dstack([xx, yy]), sure, window, small)
    have = (w > 0.02).astype(np.float32)
    near = cv2.GaussianBlur(have, (0, 0), 1.0)
    v = np.where((have > 0)[..., None], v, cv2.GaussianBlur(v * have[..., None], (0, 0), 1.0) / np.maximum(near, 1e-4)[..., None])
    big = lambda a, how: cv2.resize(a.astype(np.float32), (size, size), interpolation=how)
    return np.dstack([big(v[..., 0], cv2.INTER_CUBIC), big(v[..., 1], cv2.INTER_CUBIC)]), np.clip(big(cv2.GaussianBlur(cv2.erode(w, np.ones((5, 5), np.uint8)), (0, 0), 1.5), cv2.INTER_LINEAR), 0, 1)


def asked(page: C.Close, who: str, name: str, about: dict, faces: np.ndarray, leave: np.ndarray, eyes: np.ndarray) -> dict:
    """How much darker or lighter than the page a picture is in its finest detail, pixel by pixel; how surely; and how alike the two are so far."""
    photo, ours, at, mm, _ = C.pair(page, who, name, about)
    ours = C.softer(ours, C.own_height(about))
    told = np.isfinite(at[..., 0])
    known = cv2.medianBlur(cv2.morphologyEx(told.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 9) > 0
    off = (np.nan_to_num(C.read(leave, np.nan_to_num(at), how=cv2.INTER_NEAREST), nan=0) > 0.5) & told
    off = ~known | (cv2.medianBlur(off.astype(np.uint8), 5) > 0)
    lashes = S.openings((np.nan_to_num(C.read(eyes, np.nan_to_num(at), how=cv2.INTER_NEAREST), nan=0) > 0.5) & told, known, mm)
    off |= cv2.distanceTransform((~lashes).astype(np.uint8), cv2.DIST_L2, 5) * mm < LASHES
    off |= cv2.distanceTransform((~S.breaks(at, mm)).astype(np.uint8), cv2.DIST_L2, 5) * mm < S.BEFORE
    skin = np.clip(cv2.distanceTransform((~off).astype(np.uint8), cv2.DIST_L2, 5) * mm / 1.5 - 0.3, 0, 1).astype(np.float32)
    skin *= S.no_hair(photo, skin, mm)
    facing = np.nan_to_num(C.read(faces, np.nan_to_num(at))) @ np.asarray(about["camera"]["back"], np.float32)
    both = [light(im) for im in (photo, ours)]
    edge = np.maximum(*(cv2.GaussianBlur(np.abs(detail(v, skin, mm, 0.5, 1.6)), (0, 0), 0.6 / mm) for v in both))
    sure = skin * np.clip((facing - TURNED[0]) / (TURNED[1] - TURNED[0]), 0, 1) * told * np.clip(2 - edge / (0.5 * EDGE), 0, 1)
    a, b = (np.clip(detail(v, skin, mm), -MOST, MOST) for v in both)
    there = skin * np.clip((facing - SLANT[0]) / (SLANT[1] - SLANT[0]), 0, 1) * told * np.clip(2 - edge / (0.5 * EDGE), 0, 1)
    front = sure * np.clip((facing - FRONT[0]) / (FRONT[1] - FRONT[0]), 0, 1)
    on, said = sure > 0.6, []
    for lo, hi in BANDS:
        p, q = (detail(v, skin, mm, lo / 2.35, hi / 2.35)[on] for v in both)
        said.append((float(q.std() / p.std()), float(np.corrcoef(p, q)[0, 1])))
    lean = [float((v[on] ** 3).mean() / v[on].std() ** 3) for v in (a, b)]
    return {"d": a - b, "fine": (a, b), "there": there.astype(np.float32), "at": at, "sure": sure, "pores": pores(photo, skin, mm), "front": front.astype(np.float32), "told": said, "lean": lean, "cm2": float(on.sum()) * mm * mm / 100, "photo": photo, "ours": ours, "mm": mm}


def carried(v: np.ndarray, cover: np.ndarray, need: np.ndarray, texel: float, seed: int = 5) -> np.ndarray:
    """Her skin where no picture shows it, out of pieces from the nearest places where one does. Side by side pieces run into each other, as strong in between as in their middle."""
    r, out = round(1.15 * PIECE / texel), np.zeros_like(v)
    whole = cv2.erode((cover > 0.9).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8), borderValue=0)
    step = max(1, r // 3)
    known = np.argwhere(whole[::step, ::step]) * step
    if not len(known):
        return out
    tree, dice, much = cKDTree(known), np.random.default_rng(seed), np.zeros_like(v)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    k = np.clip(1 - np.hypot(yy, xx) / (r + 1), 0, 1).astype(np.float32) ** 3
    near = cv2.dilate((need > 0).astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8))
    for j, y in enumerate(np.arange(r, v.shape[0] - r, PIECE * 0.866 / texel)):
        for x in np.arange(r + (j % 2) * PIECE / 2 / texel, v.shape[1] - r, PIECE / texel):
            y_, x_ = round(y), round(x)
            if not near[y_, x_]:
                continue
            at = np.atleast_1d(tree.query((y_, x_), k=min(NEAREST, len(known)))[1])
            a, b = known[dice.choice(at)]
            to, of = np.s_[y_ - r : y_ + r + 1, x_ - r : x_ + r + 1], np.s_[a - r : a + r + 1, b - r : b + r + 1]
            out[to] += k * v[of]
            much[to] += k * k
    return out / np.sqrt(np.maximum(much, 1e-6))


def as_deep(heads: np.ndarray, hers: np.ndarray, seen: np.ndarray, plain: np.ndarray) -> float:
    """How deep her picture's relief is beside that of the heads, where both are known and skin is plain. Told by the many shallow places, for a few creases would outweigh them. Never more than 1."""
    on = (seen > 0.9) & (plain > 0.9)
    usual = lambda v: float(np.percentile(np.abs(v[on]), 68))
    return min(1.0, usual(hers) / max(usual(heads), 1e-9)) if on.sum() > 1000 else 1.0


def strength(got: dict, window: tuple, size: int = 1024) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How strong fine detail is in the picture beside the page, round about every texel; how surely that is known; and how surely the picture says itself what lies there."""
    (a, b), m, s = got["fine"], got["there"], ROUND / got["mm"]
    near = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), s)
    much = near(m)
    k = np.sqrt(near(a * a * m) / np.maximum(near(b * b * m), 1e-9))
    take = lambda v, w: (lambda to, w_: (cv2.remap(v.astype(np.float32), to[..., 0], to[..., 1], cv2.INTER_LINEAR, borderValue=0), w_))(*places(got["at"], w.astype(np.float32), window, size))
    (k, sure), (_, own) = take(k, m * (much > 0.2)), take(k, got["sure"])
    return np.minimum(k, 1.5), sure, own


def quieter(k: np.ndarray, sure: np.ndarray, own: np.ndarray, texel: float) -> np.ndarray:
    """What to multiply fine detail with: 1 where the picture says itself what lies there; else no stronger than it is round about there, and where nothing is seen as at the nearest place that is."""
    out, have = np.zeros_like(k), np.zeros_like(k)
    w = sure * (1 - own)
    for mm in (1.5, 5.0, 15.0, 50.0):
        b = cv2.GaussianBlur(w, (0, 0), mm / texel)
        take = np.clip(b * 8, 0, 1) * (1 - have)
        out += take * cv2.GaussianBlur(k * w, (0, 0), mm / texel) / np.maximum(b, 1e-6)
        have += take
    usual = float((k * w).sum() / max(float(w.sum()), 1e-6)) if w.sum() > 50 else 1.0
    return 1 - (1 - np.clip(out + usual * (1 - have), 0, 1)) * (1 - own)


class Relief:
    """The relief of a head as the page reads it: height and grey, in millimetres and as natural log of light."""

    def __init__(self, who: str, names: list[str], afresh: bool = False) -> None:
        """`afresh`: as the heads gave it, whatever an earlier run has laid on it."""
        self.maps, self.names = C.Maps(who), names
        maps = self.maps
        self.home, self.window, a = maps.home, maps.window, maps.about
        kept, note = self.home / "heads/relief.webp", self.home / "heads/relief.json"
        if not a.get("pores_from"):
            kept.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.home / a["face_relief"], kept)
            note.write_text(json.dumps({k: a.get(k) for k in ("relief_range_mm", "relief_in_two", "shade_range_mm")}))
        elif afresh and kept.is_file():
            maps.relief = np.asarray(Image.open(kept))
            a |= json.loads(note.read_text())
            del a["pores_from"]
        elif afresh:
            print("[pores] the relief as the heads gave it is gone: this run lays her skin on what the last one left", flush=True)
        self.size = maps.relief.shape[0]
        self.texel = S.LAYOUT * self.window[2] / self.size
        self.height = maps.height()
        # As the large heads show it. Made as strong as hers by one number, 13 times as strong for the first person it was done to, it was grit.
        self.grey = (maps.relief[..., 1].astype(np.float32) - 128) / 127 * a["shade_range_mm"] * 100 * (a["face_shade"] if a.get("pores_from") else SHADE * HEADS)

    def calmed(self, k: np.ndarray) -> None:
        """Fine detail times k."""
        k = cv2.resize(k.astype(np.float32), (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        for name in ("grey", "height"):
            v = getattr(self, name)
            broad = cv2.GaussianBlur(v, (0, 0), BROAD / 2 / self.texel)
            setattr(self, name, broad + (v - broad) * k)

    def write(self) -> None:
        a = self.maps.about
        reach, full = a["relief_range_mm"], 100 * DEEP[0] * GREY
        at = 128 + np.clip(self.height, -reach, reach) / reach * 127
        whole = np.clip(np.rint(at), 0, 255)
        noise = np.random.default_rng(1).random(at.shape, np.float32) - 0.5
        byte = lambda v: np.clip(np.rint(v), 0, 255).astype(np.uint8)
        new = self.home / "relief.new.webp"
        Image.fromarray(np.dstack([whole.astype(np.uint8), byte(128 + self.grey / full * 127 + noise), byte(128 + np.rint((at - whole) * 16) / 8 * 127)])).save(new, "WEBP", lossless=True, quality=60, method=2, exact=True)
        new.replace(self.home / a["face_relief"])
        about = json.loads((self.home / "skin.json").read_text())
        about |= {"face_shade": GREY, "shade_range_mm": DEEP[0], "shade_soft_mm": 0, "relief_in_light": IN_LIGHT, "pores_from": self.names}
        (self.home / "skin.json").write_text(json.dumps(about, indent=1))


def settle(who: str, book: dict, names: list[str], skin: str | None = None, name: str = "targets", rounds: int = 5, take: float = 0.8, look: Path | None = None, log=print, sides: bool = True) -> list:
    """Round by round until the face has her pores. Returns what was told of every picture, before and after. `sides`: and last no stronger at a slant than her picture has them there; with no rounds only that."""
    b = C.body()
    faces = b.paint(b.n, 1024).astype(np.float32)
    faces /= np.maximum(np.linalg.norm(faces, axis=-1, keepdims=True), 1e-6)
    label, out = C.areas_on(1024), []
    head = b.paint((np.asarray(b.skin.groups["head"]) > 0.5).astype(np.float64), 1024)[..., 0] > 0.5
    # Loose hairs lie on the neck, and were read as grooves in it.
    leave = (brow_skin.on(who, 1024, brow_skin.UNDER) | (label == 0) & ~head | (label == C.AREAS.index("neck") + 1)).astype(np.float32)
    eyes = (label == C.AREAS.index("eyes") + 1).astype(np.float32)
    relief = Relief(skin or who, names, afresh=rounds > 0)
    n, texel = relief.size, relief.texel
    fade = cv2.resize(S.faded(relief.window), (n, n), interpolation=cv2.INTER_LINEAR)
    rest, old = relief.grey, relief.height
    finest = lambda v: v - cv2.GaussianBlur(v, (0, 0), BROAD / 2 / texel)
    heads = finest(old)
    hers, seen, theirs, shown = (np.zeros((n, n), np.float32) for _ in range(4))
    for turn in range(rounds + 1):
        said = []
        page, total, much = C.Close(who, skin, name, max(C.own_height(book[k]) or 2200 for k in names), names[0]), 0, 0
        try:
            for k in names:
                got = asked(page, who, k, book[k], faces, leave, eyes)
                to, w = places(got["at"], got["sure"], relief.window, n)
                w = w * fade
                v = cv2.remap(got["d"].astype(np.float32), to[..., 0], to[..., 1], cv2.INTER_CUBIC, borderValue=0)
                total, much = total + v * w, much + w
                if turn == rounds - 1:
                    to, w = places(got["at"], got["front"], relief.window, n)
                    theirs, shown = theirs + w * cv2.remap(got["pores"].astype(np.float32), to[..., 0], to[..., 1], cv2.INTER_CUBIC, borderValue=0), shown + w
                if turn == rounds and sides:
                    said.append(strength(got, relief.window))
                out.append((turn, k, got["told"], got["lean"]))
                log(f"[pores] {'round ' + str(turn) if turn else 'as it is'}, {k}, {got['cm2']:.0f} cm2 of the face: fine detail is " + ", ".join(f"{s:.2f} times hers and {r:.2f} alike at {lo:g} to {hi:g} mm" for (s, r), (lo, hi) in zip(got["told"], BANDS))
                    + f"; it leans to the dark by {-got['lean'][0]:.2f} in the picture and {-got['lean'][1]:.2f} here", flush=True)
                if look and turn in (0, rounds):
                    Image.fromarray(np.hstack([got["photo"], got["ours"]])).save(look.with_name(f"{look.stem}_{k}_{turn}.png"))
        finally:
            page.close()
        if turn == rounds:
            if said:
                w = sum(s for _, s, _ in said)
                strong, own = sum(k * s for k, s, _ in said) / np.maximum(w, 1e-4), np.clip(sum(o for *_, o in said), 0, 1)
                aside = np.clip(w, 0, 1) * (1 - own) > 0.5
                relief.calmed(quieter(strong, np.clip(w, 0, 1), own, texel * n / strong.shape[0]))
                relief.write()
                log(f"[pores] where she is seen at a slant her fine detail was {np.median(strong[aside]) if aside.any() else 1:.2f} times as strong as on the page (from {np.percentile(strong[aside], 10) if aside.any() else 1:.2f} to "
                    f"{np.percentile(strong[aside], 90) if aside.any() else 1:.2f}); it is no stronger there now", flush=True)
            break
        sure = np.clip(much, 0, 1)
        if turn == 0:
            # What the heads gave as fine detail goes where her own picture is going to say it, and stays everywhere else.
            old = old - sure * heads
            rest, beside = rest * (1 - sure), 1 - sure
        else:
            hers = np.clip(hers + take * total / np.maximum(much, 1e-4) * sure, -MOST, 0.6 * MOST)
            seen = 1 - (1 - seen) * (1 - take * sure)
        relief.grey, relief.height = rest + hers, old + DEPTH * hers
        if turn == rounds - 1:
            part = label_in(label, relief.window, n)
            need = CARRIED * np.sqrt(np.clip(1 - seen**2, 0, 1)) * fade * (label_in(head.astype(np.uint8), relief.window, n) > 0)
            for area, k in FINER.items():
                need = need * (1 - (1 - k) * cv2.GaussianBlur((part == C.AREAS.index(area) + 1).astype(np.float32), (0, 0), 1 / texel))
            more = carried(theirs / np.maximum(shown, 1e-4), np.clip(shown, 0, 1), need, texel) * need
            plain = 1 - cv2.GaussianBlur(np.isin(part, [C.AREAS.index(a) + 1 for a in FOLDS]).astype(np.float32), (0, 0), 1 / texel)
            k = as_deep(heads, finest(relief.height), seen, plain)
            old = old - (1 - k) * beside * plain * heads
            relief.grey, relief.height = relief.grey + more, old + DEPTH * (hers + more)
            log(f"[pores] {100 * float((seen[need > 0] > 0.5).mean()) if (need > 0).any() else 100:.0f}% of the head her picture shows; over the rest its skin is carried on, and the relief of the heads made {k:.2f} times as deep",
                flush=True)
        relief.write()
    return out


def label_in(label: np.ndarray, window: tuple, size: int) -> np.ndarray:
    """The number of the area at every texel of the face's window."""
    left, top, wide = window
    k = wide * label.shape[0] / size
    M = np.float32([[k, 0, left * label.shape[0] - 0.5 + k / 2], [0, k, top * label.shape[0] - 0.5 + k / 2]])
    return cv2.warpAffine(label, M, (size, size), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("names", nargs="?")
    a.add_argument("--book", default="targets")
    a.add_argument("--skin", help="another bake than the live one: it is changed instead")
    a.add_argument("--rounds", type=int, default=5)
    a.add_argument("--check", action="store_true")
    a.add_argument("--sides", action="store_true", help="only make them as weak as hers where her picture sees the skin at a slant")
    a.add_argument("--look", type=Path)
    o = a.parse_args()
    from .skin_meter import sharp

    book = json.loads((C.WEB / "actors" / o.id / f"{o.book}.json").read_text())
    names = o.names.split(",") if o.names else sharp(book, [n for n, v in book.items() if isinstance(v, dict) and v.get("lamp") and not v.get("bald")])
    if not names:
        raise SystemExit("[pores] no picture of her with hair shows an eighth of a millimetre: pores stay as the heads gave them")
    signal.alarm(300 * (o.rounds + 1))  # a browser that has lost the graphics card never answers
    settle(o.id, book, names, o.skin, o.book, 0 if o.check or o.sides else o.rounds, look=o.look, sides=not o.check)


if __name__ == "__main__":
    main()
