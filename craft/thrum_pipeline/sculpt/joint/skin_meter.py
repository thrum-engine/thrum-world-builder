"""What her skin still wants, place by place, measured on the page, and put into the skin.

    python -m thrum_pipeline.sculpt.joint.skin_meter <id> [--book close_ups] [--rounds 2] [--check] [--look folder]

`skin_sheets.py` takes the light out of the pictures with a simple idea of it: every place is lit by which way it faces. Light that is thrown from the cheek onto the nose, that gets lost under a lip
or that has wandered through an ear is beyond that idea, and stays in the skin or is taken out of it wrongly. The page knows all of it. So the page draws her in the camera and the light of every large
picture of her head, each picture is laid onto it, and what the picture has more of, colour by colour, goes down where the layout has that skin. Then the pictures are asked together:

    what one of them has beyond the others, evenly, by which way a place faces    is that picture's light, and stays out
    what all of them want in the same place, however she is turned                is the skin's, and goes into its melanin, blood, lightness and blue
    what only one of them wants in one place                                      is a glint or a line a hair's breadth away, and is not believed

Last comes how strongly pores and fine lines show. The pictures' own colour holds some of what they do to the light, and the page shades and shines their relief besides. How much grey goes with the
relief (face_shade in skin.json) is set so that all of it together is as strong as in the picture she was cast with. A head that is drawn again larger comes out with half the grain, and measured by it
the relief has to go out altogether: skin like wax, in the portrait as well as close up.

On plain skin the large heads say nothing beyond that. What all of them miss there alike is the shade the page lacks under a chin, or a blush that grows with every drawing: put into the skin it gave her a dark
band on the neck and red cheeks. Plain skin keeps the sheets' own colour and takes only its tint from the picture she was cast with, place by place where that shows it, and everywhere else, down to her feet, the
tint it asks for on the whole.

The middle of a face comes out a little different every time a head is drawn again: on the large shaved heads lips are lighter and more orange than on the person who was cast, the nose is redder and
the chin lighter. There the portraits with hair have the say. Cheeks, forehead and jaw stay with the heads, for beside hair a portrait shows the shade of the hair.
Lids and brows are left to settle_face.py, which tells skin from lashes. Nothing finer than a millimetre and a half is touched: that comes from the pictures as it is. And on plain skin nothing finer than
PLAIN: freckles are laid down by face_traced.py, pores by skin_pores.py, and what else changes that fast there is the edge of a shadow that falls a little beside where it does in the picture.
Needs the page (npm run dev), the book of the large heads and their lamps (portrait.py --sheet, skin_light_page.py --book close_ups). About a minute a round. The pictures are read by the program
alone; --look writes the layout, never a picture. --check changes nothing and ends with 1 if something is further off than LIMIT.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import brow_skin
from . import close_ups as C
from .settle_face import known
from .skin import Table
from .skin_tone import undone

N = 2048  # texels of the whole layout; the head has the first quarter of it
HEAD = N // 2
MM = 0.62  # of skin a texel there
FINEST = 1.5  # mm: what is narrower is left as the pictures gave it
TAKE = 0.85  # of what is missing, a round
MOST = 0.45  # natural log of light: more than that is not a skin that is a little off but something else
SHADE_ALL = 0.18  # natural log: this much lighter or darker, all rounds together, the skin of one place may become. The sides of a nose are not a quarter darker than its bridge: her pictures from the
# side want that, the one from the front does not, so it is light. Given in to, it is a dark stripe down each side of the nose from the front, and the nose looks pinched
SHADE_SOFT = 0.6  # mm over which the grey of a pore is spread. As fine as the relief itself it was twice too strong at a third of a millimetre where it was right at one: the skin looked gritty
MOST_SHADE, STRONGEST = 0.12, 0.14  # the most of that grey; and how much more than in her pictures, natural log, pores may show on one part of the face while the whole is alike
LIPS_ALL = 0.45  # the same for lips, whose colour the bake took from other pictures
MIDDLE = ("nose", "above the lip", "lips", "chin")
SHARP = 0.15  # mm: a picture with smaller pixels than this can say how strong pores are
IN_LIGHT = 0.5  # of the relief, beside the portrait somebody was cast with: with .7 the shaded cheek has pits
MADE_MORE = 0.3  # natural log: the ready-made pattern of neck and body follows the face by no more than this, or it looks like leather
LARGE_IS_SOFT = 0.55  # natural log: heads drawn again at 61 million pixels have so much less grain than the picture they belong to
LEAST = 0.0004  # of grey: with none at all the page takes the skin for an older one, whose relief makes its own shade
SHADE = 0.3  # of the usual light of the face: what is darker lies in a hole, and says nothing about the colour of skin
ENDS = 22.0  # mm above where the head ends on the layout: toward there what the heads ask for fades out, for below it none of them shows the skin, and a border would show
OPEN = ("forehead", "nose", "cheeks", "chin", "jaw")
FACE = ("forehead", "brows", "eyes", "nose", "cheeks", "above the lip", "lips", "chin", "jaw")  # what the picture somebody was cast with decides alone. Not the neck: the shadow of the chin lies on it
BORDER = 5.0  # mm over which that goes over into what the shaved heads say. It lies inside of what the picture sees
SEES = 0.1, 0.5  # cosine: it sees the outer cheeks at a slant, and is asked there all the same. Left to the heads they are redder than she is, right up to her outline
FADES = 18.0  # mm: beyond what it sees, half of what it wants for the last place it does see is still given at about this distance. A cheek that changes its colour at a line looks patched
BOUNCE = 9.0  # mm: so near to her hair, and half as surely up to twice as far, a photograph says nothing about the colour of skin. Hair throws its own light on the cheek beside it. Taken for skin it
# gave her a blush three times as red as her own pictures have, as soon as she turned her head
PLAIN = 6.0  # mm: on plain skin nothing narrower than this is the tone of it
FEATURES = ("eyes", "brows", "nose", "above the lip", "lips", "ears")  # where the colour of skin does change within a few millimetres
ALL_OVER = 0.12  # natural log of light: the most by which all skin may change its tint at once
NEAR = 8.0  # mm: beside the middle of the face red light that differs more broadly than this is light
LIMIT = {"light": 4.0, "tint": 3.0}  # percent of the light, over all of the head that two pictures or more show
TO_Y = np.float32([0.2126, 0.7152, 0.0722])
PRIOR = np.array([0.6, 0.6, 0.5, 0.25])  # how far melanin, blood, lightness and blue may move, natural log, before one would rather believe in noise


def onto(at: np.ndarray, v: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What pixels say, laid down on the head's quarter of the layout: the mean in every texel, and how much stands behind it."""
    ok = np.isfinite(at[..., 0]) & (w > 0) & (np.nan_to_num(at, nan=9) < HEAD / N).all(-1)
    i = np.clip((at[ok] * N).astype(int), 0, HEAD - 1)
    i = i[:, 1] * HEAD + i[:, 0]
    much = np.bincount(i, w[ok], HEAD * HEAD)
    v = np.stack([np.bincount(i, w[ok] * v[..., c][ok], HEAD * HEAD) for c in range(3)], -1) / np.maximum(much, 1e-9)[:, None]
    return v.reshape(HEAD, HEAD, 3).astype(np.float32), much.reshape(HEAD, HEAD).astype(np.float32)


def soft(v: np.ndarray, w: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    k = cv2.GaussianBlur(w, (0, 0), mm / MM)
    return cv2.GaussianBlur(v * w[..., None], (0, 0), mm / MM) / np.maximum(k, 1e-5)[..., None], k


def asked(page: C.Close, who: str, name: str, about: dict, faces: np.ndarray, leave: np.ndarray, turned: tuple[float, float] = (0.2, 0.8)) -> tuple[np.ndarray, np.ndarray]:
    """What one picture has more of than the page, natural log of red, green and blue light, on the layout; and how surely."""
    photo, ours, at, mm, _ = C.pair(page, who, name, about)
    lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    paper = cv2.dilate((lab[..., 0] > 96).astype(np.uint8), np.ones((round(1.5 / mm) | 1,) * 2, np.uint8)) > 0
    n = C.read(faces, np.nan_to_num(at))
    skin = (known(at) & ~paper).astype(np.uint8)
    skin = (cv2.medianBlur(skin, 5) * known(at)).astype(np.float32)
    if not about.get("bald"):  # a strand across the temple is no skin, in the photograph or on the page
        from .skin_spots import no_hair

        skin *= no_hair(photo, skin, mm, BOUNCE) * no_hair(ours, skin, mm)
    skin *= np.nan_to_num(C.read(leave, np.nan_to_num(at), how=cv2.INTER_NEAREST)) < 0.5
    blur = lambda a: cv2.GaussianBlur(a * skin[..., None], (0, 0), FINEST / 3 / mm) / np.maximum(cv2.GaussianBlur(skin, (0, 0), FINEST / 3 / mm), 1e-3)[..., None]
    both = [blur(undone(im).astype(np.float32)) for im in (photo, ours)]
    for im in both:
        y = im @ TO_Y
        hole = (skin > 0) & (y < SHADE * np.median(y[skin > 0]))
        skin = skin * (cv2.dilate(hole.astype(np.uint8), np.ones((round(2.4 / mm) | 1,) * 2, np.uint8)) == 0)
    d = np.subtract(*(np.log(np.maximum(im, 2e-3)) for im in both))
    facing = np.nan_to_num(n) @ np.asarray(about["camera"]["back"], np.float32)
    v, w = onto(at, d, skin * np.clip((facing - turned[0]) / (turned[1] - turned[0]), 0, 1) ** 2)
    v, w = soft(v, np.minimum(w * mm * mm, MM * MM) / (MM * MM), FINEST / 2.35)
    return v, np.clip(w / 0.3, 0, 1) * (w > 0.03)


def bases(n: np.ndarray) -> np.ndarray:
    """Every light that is broad: how much of it falls on a place goes by nine numbers (Ramamoorthi and Hanrahan 2001)."""
    x, y, z = n[..., 0], n[..., 1], n[..., 2]
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], -1).astype(np.float32)


def lips() -> np.ndarray:
    """How much of each place of the head's quarter is lip."""
    on = C.areas_on(1024)[:512, :512] == C.AREAS.index("lips") + 1
    return cv2.GaussianBlur(cv2.resize(on.astype(np.float32), (HEAD, HEAD), interpolation=cv2.INTER_LINEAR), (0, 0), 0.6 / MM)


def middle() -> np.ndarray:
    """How much each place of the head's quarter belongs to the middle of the face, where the portraits with hair show her as she was cast and no hair shades her. Its border is wide, or one would see it."""
    on = np.isin(C.areas_on(1024)[:512, :512], [C.AREAS.index(a) + 1 for a in MIDDLE])
    return np.maximum(lips(), cv2.GaussianBlur(cv2.resize(on.astype(np.float32), (HEAD, HEAD), interpolation=cv2.INTER_LINEAR), (0, 0), 3.0 / MM))


def plain() -> np.ndarray:
    """How plain the skin is at each place of the head's quarter: 0 on the features of a face, 1 some millimetres from them."""
    on = np.isin(C.areas_on(1024)[:512, :512], [C.AREAS.index(a) + 1 for a in FEATURES])
    far = cv2.distanceTransform(cv2.resize((~on).astype(np.uint8), (HEAD, HEAD), interpolation=cv2.INTER_NEAREST), cv2.DIST_L2, 5) * MM
    return np.clip(far / BORDER, 0, 1).astype(np.float32)


def even(v: np.ndarray, sure: np.ndarray, on: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """On plain skin (`on`) only what is broader than PLAIN, and ending softly where nothing more is known. A few dots that a picture shows at a slant say nothing."""
    far, much = soft(v, sure * on, PLAIN / 2.35)
    return v * (1 - on)[..., None] + far * on[..., None], sure * (1 - on) + np.clip(2 * much - 1, 0, 1) * on


def tint(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What the casting picture wants of plain skin on the whole (v, how surely w): green and blue beside red, which is next to no matter of the skin but of the light."""
    on = w > 0.5
    return np.clip(np.median(v[on] - v[on][:, :1], axis=0), -ALL_OVER, ALL_OVER).astype(np.float32) if on.sum() > 500 else np.zeros(3, np.float32)


def on_face() -> np.ndarray:
    """1 on the face, on the head's quarter of the layout."""
    on = np.isin(C.areas_on(1024)[:512, :512], [C.AREAS.index(a) + 1 for a in FACE])
    return cv2.resize(on.astype(np.float32), (HEAD, HEAD), interpolation=cv2.INTER_NEAREST)


def agreed(V: list, W: list, basis: np.ndarray, rounds: int = 12, say: list | None = None) -> tuple[np.ndarray, np.ndarray, list]:
    """What all pictures want alike, how surely, and what is each one's own light.

    `say`: for each picture how much it has to say at each place, or None for everywhere. Where it has nothing to say it still shows what light it was taken in."""
    lights, common, say = [np.zeros_like(v) for v in V], np.zeros_like(V[0]), say or [None] * len(V)
    heard = [w if s is None else w * s for w, s in zip(W, say)]
    for _ in range(rounds):
        total, much = 0, 0
        for v, w, l in zip(V, heard, lights):
            k = w / (1 + (np.abs(v - l - common).max(-1) / 0.12) ** 2)
            total, much = total + k[..., None] * (v - l), much + k
        common = total / np.maximum(much, 1e-3)[..., None] * np.clip(much / 0.3, 0, 1)[..., None]
        for i, (v, w) in enumerate(zip(V, W)):
            on = w > 0.2
            r, X = (v - common)[on], basis[on]
            k = w[on] / (1 + (np.abs(r).max(-1) / 0.1) ** 2)
            c = np.linalg.solve((X * k[:, None]).T @ X + np.eye(9) * k.sum() * 3e-3, (X * k[:, None]).T @ r)
            lights[i] = (basis @ c).astype(np.float32)
        shared = np.mean([l for l, s in zip(lights, say) if s is None], 0)  # what the lights have in common no picture can tell from the skin; it is the skin's, or it would show in every picture for ever
        lights = [l - shared for l in lights]
    apart = sum(w * (np.abs(v - l - common).max(-1)) ** 2 for v, w, l in zip(V, heard, lights)) / np.maximum(sum(heard), 1e-3)
    many = sum(heard)
    size = (common**2).max(-1)
    # One picture alone is half believed: it may be its own light.
    return common, np.clip(many / 0.5, 0, 1) * np.clip(0.5 + 0.5 * (many - 1), 0.5, 1) * size / (size + apart / np.maximum(many, 1) + 0.008**2), lights


def face_of(w: np.ndarray, face: np.ndarray) -> np.ndarray:
    """How much of each place of the head's quarter the casting picture decides alone. w: how surely it shows the place; face: 1 on the face, 0 elsewhere. Brows and eyes, where it says nothing about
    skin, belong to it: no other picture is asked there."""
    k = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm / MM) + 1,) * 2)
    on = cv2.morphologyEx(cv2.copyMakeBorder((w > 0.5).astype(np.uint8), 40, 40, 40, 40, cv2.BORDER_CONSTANT), cv2.MORPH_CLOSE, k(12))[40:-40, 40:-40]
    on = cv2.erode(on & (face > 0.5).astype(np.uint8), k(1.5 * BORDER))
    return cv2.GaussianBlur(on.astype(np.float32), (0, 0), BORDER / MM)


def as_cast(common: np.ndarray, sure: np.ndarray, v: np.ndarray, w: np.ndarray, basis: np.ndarray, mid: np.ndarray, face: np.ndarray, rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """What all pictures want alike, with the face as the one picture has it that somebody was cast with. Heads drawn again from it blush in other places.

    common, sure: what the shaved heads want. v, w: what the casting picture wants. mid: the middle of the face; face: what the casting picture decides.
    One picture cannot tell its light from the skin. But its light is of one colour, and blood takes green and blue and next to no red: by how much red light differs broadly, that is light."""
    red, on, c = (v - common)[..., 0], w > 0.3, np.zeros(9, np.float32)
    if not on.any():
        return common, sure
    X = basis[on]
    for _ in range(rounds):
        k = w[on] / (1 + ((red[on] - X @ c) / 0.1) ** 2)
        c = np.linalg.solve((X * k[:, None]).T @ X + np.eye(9) * k.sum() * 3e-3, (X * k[:, None]).T @ red[on])
    light = mid * (basis @ c) + (1 - mid) * soft(np.repeat(red[..., None], 3, -1), w, NEAR)[0][..., 0]
    own = v - light[..., None] - common
    # Around the face the same broad difference goes on, less and less.
    near, much = soft(own, w * face, FADES / 2)
    far = cv2.distanceTransform((face < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * MM
    k, on = face[..., None], (np.exp(-((far / FADES / 1.2) ** 2)) * (much > 1e-3))[..., None]
    return (common + own * k + near * on * (1 - k)).astype(np.float32), np.maximum(sure * (1 - face) + w * face, on[..., 0] * (1 - face))


def filled(v: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """Carried on a little to where no picture shows the skin, and out to nothing from there."""
    out, left = v * sure[..., None], 1 - sure
    for mm in (1.5, 4.0):
        far, k = soft(v, sure, mm)
        share = left * np.clip(k / 0.25, 0, 1)
        out, left = out + far * share[..., None], left - share
    return out


def repaint(who: str, want: np.ndarray, table: Table | None = None, prior: np.ndarray = PRIOR) -> float:
    """`want` (natural log of light on the layout, its whole or the head's first quarter) goes into the skin: as melanin and blood as far as they can say it, the rest as lightness and blue.

    Within the face the page reads melanin and blood from the face's own picture, and lightness and blue from the body's. Both are changed, each where the page looks."""
    folder = C.WEB / "lab/skin" / who
    about, table = json.loads((folder / "skin.json").read_text()), table or Table()
    (ml, mh), (bl, bh), fair, rosy = about["melanin_log_range"], about["blood_log_range"], about["fair_range"], about["rosy_range"]
    body = np.asarray(Image.open(folder / about["pigment"]).convert("RGBA"))
    size, n = body.shape[0], want.shape[0]
    whole = 2 if n * 2 <= size and n == HEAD else 1  # how much of the layout `want` covers: a half of each side, or all
    y, x = np.mgrid[:n, :n]
    place = np.dstack([(x + 0.5) / n / whole, (y + 0.5) / n / whole])
    maps = C.Maps(who)
    p, f = C.read(maps.pigment, place), C.read(maps.face, place, maps.window)
    near = np.isfinite(f[..., 0])
    m, b = (np.nan_to_num(np.where(near, f[..., i], p[..., i])) / 255 for i in (0, 1))
    m, b = (ml + m * (mh - ml)).ravel(), (bl + b * (bh - bl)).ravel()
    base = np.log(table(m, b))
    J = np.stack([(np.log(table(m + 0.05, b)) - base) / 0.05, (np.log(table(m, b + 0.05)) - base) / 0.05, np.ones((len(m), 3)), np.broadcast_to([0.0, 0.0, 1.0], (len(m), 3))], -1)
    hold = np.diag(1 / prior**2) * 0.03**2
    got = np.linalg.solve(np.einsum("nki,nkj->nij", J, J) + hold, np.einsum("nki,nk->ni", J, np.clip(want, -MOST, MOST).reshape(-1, 3))[..., None])[..., 0]
    got = got.reshape(n, n, 4).astype(np.float32)
    grain = np.random.default_rng(7)
    byte = lambda a: np.clip(np.floor(a + grain.random(a.shape, np.float32)), 0, 255).astype(np.uint8)
    scale = np.float32([255 / (mh - ml), 255 / (bh - bl), 255 / fair, 127 / rosy])

    def save(im: np.ndarray, name: str) -> None:
        new = folder / f"{name}.new.webp"
        Image.fromarray(im).save(new, "WEBP", lossless=True, quality=60, method=2, exact=True)
        os.replace(new, folder / name)

    # Only where something changes: what is whole numbers stays the whole number it is.
    side = size // whole
    add = cv2.resize(got, (side, side), interpolation=cv2.INTER_LINEAR) * scale
    out, moved = body.copy(), np.abs(add).max(-1) > 0.02
    part = out[:side, :side]
    part[moved] = byte(part[moved].astype(np.float32) + add[moved])
    save(out, about["pigment"])
    left, top, wide = maps.window
    s = maps.face.shape[0]
    k = wide / s * n * whole
    M = np.float32([[k, 0, left * n * whole - 0.5 + k / 2], [0, k, top * n * whole - 0.5 + k / 2]])
    add = cv2.warpAffine(got[..., :2], M, (s, s), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * scale[:2]
    face, moved = maps.face.copy(), np.abs(add).max(-1) > 0.02
    face[moved, :2] = byte(face[moved, :2].astype(np.float32) + add[moved])
    save(face, about["face"])
    return float(np.abs(want).max())


def like_skin(want: np.ndarray, so_far: np.ndarray, most: float | np.ndarray = SHADE_ALL) -> np.ndarray:
    """What a round adds, with no place ending up more than `most` lighter or darker than the pictures alone made it. How red or blue it becomes is left alone. so_far: how much lighter it is by now."""
    y = want @ TO_Y
    return want + (most * np.tanh((so_far + y) / most) - so_far - y)[..., None]


def ends() -> np.ndarray:
    """How much of what the heads ask for each place of the head's quarter takes: all of it on the head and most of the neck, and less and less toward the line where the quarter ends."""
    from scipy.spatial import cKDTree

    b = C.body()
    at, quad, _ = b.texels(1024)
    below = np.unique(b.skin.quads[np.unique(quad[(at >= 512).any(1)])])
    up = np.clip(1e3 * cKDTree(b.x[below]).query(b.x)[0] / ENDS, 0, 1)
    return cv2.resize(b.paint((up * up * (3 - 2 * up))[:, None], 1024)[:512, :512, 0].astype(np.float32), (HEAD, HEAD), interpolation=cv2.INTER_LINEAR)


def measured(who: str, book: dict, names: list[str], skin: str | None = None, name: str = "close_ups", high: int = 2200, turned: tuple[float, float] = (0.2, 0.8)) -> tuple[list, list, np.ndarray]:
    """What every picture asks for, how surely, and which way each place faces. turned: how squarely (cosine) a picture has to see a place to be asked at all, and to be believed."""
    b = C.body()
    n = b.paint(b.n, 1024).astype(np.float32)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    label = C.areas_on(1024)
    leave = np.maximum(cv2.dilate((label == C.AREAS.index("eyes") + 1).astype(np.uint8), np.ones((3, 3), np.uint8)), brow_skin.on(who, 1024, brow_skin.UNDER)).astype(np.float32)
    head = b.paint((np.asarray(b.skin.groups["head"]) > 0.5).astype(np.float64), 1024)[..., 0] > 0.5
    leave[(label == 0) & ~head] = 1  # below the neck there are shoulder straps
    fade = ends()
    page, V, W = C.Close(who, skin, name, high, names[0]), [], []
    try:
        for k in names:
            v, w = asked(page, who, k, book[k], n, leave, turned)
            V.append(v)
            W.append(w * fade)
    finally:
        said = page.close()
    if said:
        print("[meter] the page complains:", said)
    return V, W, bases(cv2.resize(n[:512, :512], (HEAD, HEAD), interpolation=cv2.INTER_LINEAR))


def sharp(book: dict, names: list[str]) -> list[str]:
    """The pictures that show an eighth of a millimetre."""
    fine = lambda v: 2e3 * v["camera"]["metres_away"] * np.tan(np.radians(v["camera"]["fov_y_deg"]) / 2) * v["camera"].get("window", [0, 0, 0, 1])[3] / (C.own_height(v) or 1)
    return [n for n in names if fine(book[n]) < SHARP]


def grain(im: np.ndarray, on: np.ndarray, mm: float) -> list[float | None]:
    """How far the light of a piece of skin goes up and down between an eighth and half a millimetre, in two bands: of the middle half of the places, so that neither a glint nor a mole counts."""
    log = np.log(C.undone(im).astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32) + 0.01)
    soft = [log if s < 0.35 * mm else cv2.GaussianBlur(log, (0, 0), s / mm) for s in (0.1, 0.2, 0.4)]
    return [None if lo < 0.85 * mm else float(np.median(np.abs(v - np.median(v)))) for lo, v in zip((0.1, 0.2), ((a - b)[on] for a, b in zip(soft, soft[1:])))]


def strength(who: str, book: dict, names: list[str], skin: str | None, name: str, high: int = 4400) -> float:
    """How strong the pattern between an eighth and half a millimetre is against her pictures, over the parts of the face: the natural log, 0 is alike. On no part may pores show much more than hers.

    Nothing is drawn larger than the pictures are: what an enlarged one lacks at the finest sizes is not for her skin to make up."""
    high = min([high, *(C.own_height(book[k]) or high for k in names)])
    label, page, got = C.areas_on(), C.Close(who, skin, name, high, names[0]), []
    try:
        for k in names:
            photo, ours, at, mm, _ = C.pair(page, who, k, book[k])
            here = cv2.medianBlur(np.nan_to_num(C.read(label, at, how=cv2.INTER_NEAREST), nan=0).astype(np.uint8), 9)
            for area in OPEN:
                on = cv2.erode((here == C.AREAS.index(area) + 1).astype(np.uint8), np.ones((round(1.5 / mm) | 1,) * 2, np.uint8)) > 0
                if on.sum() * mm * mm > 300:  # a sliver at the edge of a picture says nothing
                    got.append([np.log(b / a) for a, b in zip(grain(photo, on, mm), grain(ours, on, mm)) if a and b])
    finally:
        page.close()
    each = [float(np.mean(v)) for v in got if v]
    return max(float(np.mean(each)), max(each) - STRONGEST) if each else 0.0


def made(maps: C.Maps, at: np.ndarray, photo: np.ndarray, ours: np.ndarray, mm: float) -> list[np.ndarray]:
    """Where the page has to draw a ready-made pattern, because no picture gave this skin a relief: from the back of the neck down, and behind the ears. Not the shaved head, whose stubble is none of the skin's, and no cloth, which is grey."""
    from scipy.spatial import cKDTree

    b = C.body()
    ears = np.asarray(b.skin.groups["ears"]) > 0.5
    below = b.x[:, 1] < b.x[ears][:, 1].min() - 0.01
    beside = ~ears & ~below & (cKDTree(b.x[ears]).query(b.x)[0] < 0.02)
    where = C.read(b.paint(np.c_[below, beside, np.zeros(len(b.x))].astype(np.float32), 1024), at)
    has = np.nan_to_num(C.read(maps.face, at, maps.window)[..., 2], nan=0) / 255
    colour = [cv2.GaussianBlur(cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB), (0, 0), 0.5 / mm)[..., 1:] for im in (photo, ours)]
    skin = np.logical_and(*(np.hypot(c[..., 0], c[..., 1]) > 9 for c in colour)) & np.isfinite(at[..., 0]) & (cv2.GaussianBlur(has.astype(np.float32), (0, 0), 3) < 0.3)
    return [cv2.erode((skin & (np.nan_to_num(where[..., i]) > 0.9)).astype(np.uint8), np.ones((round(mm_ / mm) | 1,) * 2, np.uint8)) > 0 for i, mm_ in ((0, 1.5), (1, 0.3))]


def strength_of_made(who: str, book: dict, names: list[str], skin: str | None, name: str, high: int = 4400) -> float | None:
    """How strong the ready-made pattern is against the skin in her pictures, where it is strongest against it: the natural log. Nothing where no picture shows such skin."""
    maps, page, got = C.Maps(skin or who), C.Close(who, skin, name, high, names[0]), []
    try:
        for k in names:
            photo, ours, at, mm, _ = C.pair(page, who, k, book[k])
            for here in made(maps, at, photo, ours, mm):
                n = C.compare(photo, ours, here, mm)
                if n and n["cm2"] >= 0.8:
                    got.append(max(float(np.log(d)) for d in n["detail"][:3] if d))
    finally:
        page.close()
    return max(got) if got else None


def settle_made(who: str, book: dict, names: list[str], skin: str | None, name: str, aim: float = 0.0) -> tuple[float, float, float] | None:
    """Finds how strongly the ready-made pattern shows ("relief" in skin.json), which is also what the body wears: nowhere stronger than the pattern in her pictures. Returns what it was off by, the strength, and what is left.

    aim: how much more the face shows than these pictures, natural log, because they are softer than she is: neck and body go with the face."""
    file = C.WEB / "lab/skin" / (skin or who) / "skin.json"
    names = [n for n in names if n.endswith(("left", "right")) and "front" not in n] or names
    now, was = float(json.loads(file.read_text()).get("relief") or 1.0), None
    for turn in range(4):
        off = strength_of_made(who, book, names, skin, name)
        if off is None:
            return None
        off -= aim
        was = off if was is None else was
        if abs(off) < 0.07 or turn == 3 or (off < 0 and now >= 1):
            return was, now, off
        now = float(np.clip(now * np.exp(-1.1 * off), 0.1, 1.0))
        file.write_text(json.dumps(json.loads(file.read_text()) | {"relief": round(now, 3)}, indent=1))
    return None


def settle_grain(who: str, book: dict, names: list[str], skin: str | None, name: str, aim: float = 0.0) -> tuple[float, float, float]:
    """Finds the grey of the pores. Returns how strong the pattern was, the grey, and how strong it is with that.

    Light sees IN_LIGHT of the relief: with all of it pores become pits where the lamp grazes the cheek, and no portrait shows that. Where the pattern is too strong even without grey, because fuzz and
    shine bring some of it, light sees less still (relief_in_light). aim: how much stronger than in these pictures it shall be, natural log."""
    file = C.WEB / "lab/skin" / (skin or who) / "skin.json"
    first = max(0.005, float(json.loads(file.read_text()).get("face_shade") or 0.01))

    def with_(shade: float, **more: float) -> float:
        file.write_text(json.dumps(json.loads(file.read_text()) | {"face_shade": round(shade, 5), **more}, indent=1))
        return strength(who, book, names, skin, name) - aim

    was, other = with_(first, relief_in_light=IN_LIGHT, shade_soft_mm=SHADE_SOFT), first / 3 if first > 0.006 else 3 * first
    now = with_(other)
    slope = (now - was) / (other - first)
    best = float(np.clip(first - was / slope, LEAST, MOST_SHADE)) if slope > 1.0 else min(first, other)
    left = with_(best)
    seen = float(json.loads(file.read_text()).get("relief_in_light", 1.0))
    if left > 0.05 and best <= LEAST and seen > 0:
        without = with_(best, relief_in_light=0.0)
        part = float(np.clip(-without / (left - without), 0, 1)) if left > without + 0.01 else 0.0
        left = with_(best, relief_in_light=round(seen * part, 3))
    return was, best, left


def told(V: list, W: list, common: np.ndarray, lights: list, names: list[str]) -> dict:
    """In percent of the light: what all want alike, and what each wants for itself."""
    on = sum(np.asarray(w) > 0.3 for w in W) > 1
    rms = lambda v, m: 100 * float(np.sqrt(np.mean(v[m] ** 2))) if m.any() else 0.0
    y = common @ TO_Y
    tint = common - y[..., None]
    out = {"light": round(rms(y, on), 2), "tint": round(100 * float(np.sqrt((tint[on] ** 2).sum(-1).mean())), 2), "red green blue": [round(100 * float(np.median(common[..., c][on])), 1) for c in range(3)], "own": {}}
    for k, v, w, l in zip(names, V, W, lights):
        m = w > 0.3
        out["own"][k] = {"its light": round(rms(l @ TO_Y, m), 1), "alone": round(rms((v - l - common) @ TO_Y, m), 1)}
    return out


def from_the_sheets(who: str) -> None:
    """Pigments again as the sheets gave them. What a run before this one measured and painted is measured anew from there: begun with its own result, every run added to the last. How the skin shines was read
    by itself, and stays."""
    folder = C.WEB / "lab/skin" / who
    about = json.loads((folder / "skin.json").read_text())
    if not all((folder / "baked" / about[k]).is_file() for k in ("face", "pigment")):
        return
    for k, own in (("face", 2), ("pigment", 4)):  # of its channels so many are pigment
        old, new = folder / "baked" / about[k], folder / f"{about[k]}.new.webp"
        im, live = (np.asarray(Image.open(f)).copy() for f in (old, folder / about[k]))
        im[..., own:] = live[..., own:]
        Image.fromarray(im).save(new, "WEBP", lossless=True, quality=60, method=2, exact=True)
        os.replace(new, folder / about[k])
    (folder / "toned.npy").unlink(missing_ok=True)


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--book", default="close_ups")
    a.add_argument("--names", help="pictures in the book, joined by commas; without it all")
    a.add_argument("--cast", default="targets", help="the book whose pictures with hair show the middle of her face as she was cast; '' leaves it to the heads")
    a.add_argument("--rounds", type=int, default=2)
    a.add_argument("--skin", help="another bake than the live one: it is measured and changed instead")
    a.add_argument("--check", action="store_true")
    a.add_argument("--look", type=Path, help="a folder for pictures of the layout")
    o = a.parse_args()
    book = json.loads((C.WEB / "actors" / o.id / f"{o.book}.json").read_text())
    names = [n for n in (o.names.split(",") if o.names else book) if isinstance(book[n], dict) and book[n].get("lamp")]
    if len(names) < 3:
        raise SystemExit("[meter] three pictures at least: two alone cannot tell the skin from their light")
    file = C.WEB / "actors" / o.id / f"{o.cast}.json"
    hers = json.loads(file.read_text()) if o.cast and o.cast != o.book and file.is_file() else {}
    cast = [n for n, v in hers.items() if isinstance(v, dict) and v.get("lamp") and not v.get("bald")]
    near = sharp(hers, cast)
    cast = near[:1] or cast  # the picture somebody was cast with decides alone. The others with hair were drawn again from it, and every time a face comes out a little different
    mouth, theirs = (lips(), middle()) if cast else np.zeros((2, HEAD, HEAD), np.float32)
    smooth, whole = plain(), np.zeros(3, np.float32)
    signal.alarm(1500 + 360 * (o.rounds + 1))
    if not o.check:
        from_the_sheets(o.skin or o.id)
    for turn in range(o.rounds + 1):
        V, W, basis = measured(o.id, book, names, o.skin, o.book)
        say = [None] * len(V)
        if near:
            (v,), (w,), _ = measured(o.id, hers, cast, o.skin, o.cast, turned=SEES)
            face = face_of(w, on_face())
            common, sure, lights = agreed(V, W, basis)
            whole = tint(v, w * face * smooth)
            common, sure = common * (1 - smooth[..., None]) + whole * smooth[..., None], sure * (1 - smooth) + smooth
            common, sure = even(*as_cast(common, sure, v, w, basis, theirs, face), smooth)
            W = [a * (1 - face) * (1 - smooth) for a in W]
            n = told(V, W, common, lights, names)
            own = (w > 0.3) & (face > 0.9)
            y = common @ TO_Y
            n["cast"] = {"light": round(100 * float(np.sqrt(np.mean(y[own] ** 2))), 2), "tint": round(100 * float(np.sqrt(((common - y[..., None])[own] ** 2).sum(-1).mean())), 2)}
            W.append(w * face)
        else:
            if cast:
                V2, W2, _ = measured(o.id, hers, cast, o.skin, o.cast)
                V, W, say = V + V2, [w * (1 - theirs) for w in W] + W2, say + [theirs] * len(V2)
            common, sure, lights = agreed(V, W, basis, say=say)
            common, sure = even(common, sure, smooth)
            W = [w if s is None else w * s for w, s in zip(W, say)]
            n = told(V, W, common, lights, names + cast)
        parts = {"lips": mouth > 0.7, **{k: C.areas_on(2048)[:HEAD, :HEAD] == C.AREAS.index(k) + 1 for k in ("nose", "chin")}} if cast else {}
        asks = [f"{k} {[round(100 * float(np.median(common[..., c][on])), 1) for c in range(3)]}" for k, m in parts.items() if (on := (sum(W) > 0.3) & m).any()]
        print(f"[meter] {'round ' + str(turn) if turn else 'as it is'}: all pictures alike want {n['light']}% of light and {n['tint']}% of tint from place to place, in the middle {n['red green blue']} of red, green, blue; " + (f"{', '.join(asks)} by the portraits with hair; " if asks else "")
              + "each for itself, its light and what is left: " + ", ".join(f"{k} {v['its light']}/{v['alone']}" for k, v in n["own"].items()), flush=True)
        if o.look:
            o.look.mkdir(parents=True, exist_ok=True)
            show = lambda v, w: (np.clip(0.5 + 2 * v, 0, 1) * 255 * (w[..., None] > 0.15)).astype(np.uint8)
            rows = [show(common, sum(W)), show(filled(common, sure), np.ones_like(sure)), *(show(v - l - common, w) for v, w, l in zip(V, W, lights))]
            rows += [np.zeros_like(rows[0])] * (-len(rows) % 4)
            Image.fromarray(np.vstack([np.hstack(rows[i : i + 4]) for i in range(0, len(rows), 4)])).resize((2048, 512 * len(rows) // 4)).save(o.look / f"meter_{turn}.jpg", quality=92)
        if near:
            print(f"[meter]   the casting picture alone, on the face: {n['cast']['light']}% of light and {n['cast']['tint']}% of tint", flush=True)
        good = all(a[k] <= LIMIT[k] for a in (n, n.get("cast", n)) for k in LIMIT)
        if turn == o.rounds and not o.check:
            front = [n for n in names if "front" in n][:2] or names[:2]
            if near:
                from .face_traced import laid_on
                from .skin_pores import settle as settle_pores

                if not laid_on(o.id):  # else her freckles come with all else that her picture shows (face_traced.py)
                    from .skin_spots import settle as settle_spots

                    settle_spots(o.id, hers, near, o.skin, o.cast)
                settle_pores(o.id, hers, near, o.skin, o.cast)
                more = max(0.0, strength(o.id, book, front, o.skin, o.book))
                print(f"[meter] pores and fine lines are now {np.exp(more):.2f} times as strong as in the large heads", flush=True)
            else:  # nobody knows her grain: as much as others had more than their large heads
                was, shade, now = settle_grain(o.id, book, front, o.skin, o.book, more := LARGE_IS_SOFT)
                print(f"[meter] pores and fine lines were {np.exp(was):.2f} times as strong as they should be; with a grey of {shade:.4f} they are {np.exp(now):.2f} times", flush=True)
            if off := settle_made(o.id, book, names, o.skin, o.book, min(more, MADE_MORE)):
                print(f"[meter] the ready-made pattern, where no picture shows the skin, was {np.exp(off[0]):.2f} times as strong; at {off[1]:.2f} of its usual strength it is {np.exp(off[2]):.2f} times", flush=True)
        if o.check or turn == o.rounds:
            print("[meter] GOOD" if good else f"[meter] beyond the limits {LIMIT}")
            return int(not good)
        book_of = C.WEB / "lab/skin" / (o.skin or o.id) / "toned.npy"
        so_far = np.load(book_of).astype(np.float32) if book_of.is_file() else np.zeros((HEAD, HEAD), np.float32)
        if whole.any():
            print(f"[meter]   all her skin takes {(100 * whole).round(1).tolist()}% of red, green and blue light", flush=True)
            repaint(o.skin or o.id, np.broadcast_to(TAKE * whole, (N, N, 3)))
        step = like_skin(TAKE * filled(common - whole, sure) * ends()[..., None], so_far, SHADE_ALL + (LIPS_ALL - SHADE_ALL) * mouth)
        repaint(o.skin or o.id, step)
        np.save(book_of, (so_far + step @ TO_Y).astype(np.float16))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
