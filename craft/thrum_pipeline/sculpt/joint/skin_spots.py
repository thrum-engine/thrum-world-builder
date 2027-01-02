"""Freckles and small red places of a face, where the picture she was cast with shows them.

The skin of a face is baked from large heads that were drawn again from the sheet, and every time a head is drawn again its freckles come out fewer and in other places: beside the picture she was cast with
the skin then looks airbrushed. That picture is large enough to show a freckle, and its camera is known once the portraits stand in the actor's folder, so what it shows of the face is laid over what the
heads gave: here the page draws her as the camera saw her, and where the two differ in colour over less than some millimetres, the skin is changed until they agree.

Colour is asked everywhere, how light a place is only on a spot: light and shade change red, green and blue alike, so pores, folds and shadows stay out of the skin, but what is clearly browner or redder than the
skin around it is a spot, and is also as much darker as the picture shows it there. Worked out from all skin together, the darkness that goes with so much brown drowned in the grain of the picture: her freckles
then had the right colour, no darkness, and could not be seen. Taken as melanin and blood alone they came out twice as dark as in the picture, and the forehead blotchy.

Hair before the forehead, brows, eyes, lips and nostrils are left alone, and toward the sides of the face, where the camera looks along the skin, the heads keep their say.

    .venv/bin/python -m thrum_pipeline.sculpt.joint.skin_spots <id> [pictures, joined by commas] [--check] [--look file.jpg]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import close_ups as C
from .skin import Table
from .skin_meter import PRIOR, ends
from .skin_tone import undone

SIZE = 2048  # texels of the face's window here: a sixth of a millimetre each, a freckle is half a millimetre wide at least
FINE, BROAD = 0.2, 2.5  # mm: between these blurs lies what counts as a spot. What is broader the tone of the skin has settled already, in light that is the same for all pictures
BANDS = (0.25, 0.5), (0.5, 1.0), (1.0, 2.0)  # mm
MOST = 0.5  # natural log of blue or green against red: what differs more than that is a hair
BROWN, SURE = 0.035, 0.03  # natural log of blue against red: from so much on a place is a spot, and after so much more surely
TURNED = 0.30, 0.55  # cosine of the angle between skin and camera: below the first the picture says nothing, above the second all of it counts
SOFT = 0.45  # mm: over so much a spot's darkness is read, which leaves the pores in it out
LEAVE = ("brows", "lips")
LAYOUT = 916.0  # mm of a face to one width of the layout, which all people share
BESIDE = 4.5  # mm round where a face has its brows: a brow in a picture is never quite where ours is, and its edge was laid down as spots
BEFORE = 1.5  # mm beside an edge where one piece of skin stands before another
YELLOW = 1.5, 2.2  # times as yellow for its lightness as her skin usually is: perhaps hair, and surely
HEAD_OF_HAIR = 500.0  # mm2 of sure hair in one piece: more than a brow, far more than a freckle
BESIDE_HAIR = 7.0  # mm beside it within which what may be hair is hair
LASHES = 7.0  # mm round the opening of an eye in which lashes and their shade lie. The area called eyes reaches from the brow far down the cheek, where the freckles are


def colours(im: np.ndarray) -> np.ndarray:
    """Red, and green and blue against it, natural log: shade leaves the last two as they are."""
    log = np.log(undone(im).astype(np.float32) + 0.004)
    return np.stack([log[..., 0], log[..., 1] - log[..., 0], log[..., 2] - log[..., 0]], -1)


def band(v: np.ndarray, w: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """What of v lies between two blurs (in pixels), asking only where w is."""
    def blur(s: float) -> np.ndarray:
        if s < 0.35:
            return v
        return cv2.GaussianBlur(v * w[..., None], (0, 0), s) / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)[..., None]

    return (blur(lo) - blur(hi)) * (w > 0)[..., None]


def is_spot(v: np.ndarray, on: np.ndarray) -> np.ndarray:
    """0 to 1: how surely a place is a spot, by how much bluer light is missing there than around it. Above what the grain of this picture does by itself. `v`: a band that leaves the grain out."""
    brown = -v[..., 2]
    grain = 1.48 * np.median(np.abs(brown[on] - np.median(brown[on])))
    return np.clip((brown - max(BROWN, 1.3 * grain)) / SURE, 0, 1)


def spots(hers: np.ndarray, ours: np.ndarray, soft: tuple[np.ndarray, np.ndarray], on: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What the page's spots lack of hers, natural log of red, green and blue light, and where either has a spot. `soft`: the same two without what is finer than SOFT."""
    there = np.maximum(*(is_spot(v, on) for v in soft))
    red = there * np.clip(soft[0][..., 0] - soft[1][..., 0], -MOST, MOST)
    c = np.clip(hers[..., 1:], -MOST, MOST) - np.clip(ours[..., 1:], -MOST, MOST)
    return np.dstack([red, red + c[..., 0], red + c[..., 1]]), there


def no_hair(photo: np.ndarray, skin: np.ndarray, mm: float, keep: float = 3.0) -> np.ndarray:
    """1 on open skin of the photograph, 0 on hair and up to `keep` millimetres beside it, where single hairs lie. Hair swallows far more blue, for its red, than any freckle; and a head of it is yellower
    for how light it is than skin is anywhere, in the light and in the shade. Taken for skin, its colour is painted on the neck and the shoulder it lies on."""
    c = cv2.GaussianBlur(colours(photo), (0, 0), 0.5 / mm)
    usual = np.median(c[skin > 0], 0)
    lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 0.5 / mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    dark = lab[..., 0] < 0.55 * np.median(lab[..., 0][skin > 0])
    hair = ((c[..., 2] < usual[2] - 0.75) | dark).astype(np.uint8)
    hair = cv2.morphologyEx(hair, cv2.MORPH_OPEN, np.ones((round(0.8 / mm) | 1,) * 2, np.uint8))
    yellow = lab[..., 2] / np.maximum(lab[..., 0], 8)
    yellow = yellow / max(float(np.median(yellow[skin > 0])), 0.1)
    _, piece, size, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx((yellow > YELLOW[1]).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((round(1.0 / mm) | 1,) * 2, np.uint8)))
    big = size[:, 4] * mm * mm > HEAD_OF_HAIR
    big[0] = False
    beside = cv2.distanceTransform(1 - big[piece].astype(np.uint8), cv2.DIST_L2, 5) * mm  # the shade beneath her chin is yellow too, but far from any
    hair |= ((beside < BESIDE_HAIR) & (yellow > YELLOW[0])).astype(np.uint8)
    return np.clip(cv2.distanceTransform(1 - hair, cv2.DIST_L2, 5) * mm / keep - 1, 0, 1).astype(np.float32)


def solved(d: np.ndarray, melanin: np.ndarray, blood: np.ndarray, table: Table) -> np.ndarray:
    """How much more melanin, blood, lightness and blue (natural logs) change skin of so much of both by d: red, green and blue light."""
    base = np.log(table(melanin, blood))
    J = np.stack([(np.log(table(melanin + 0.05, blood)) - base) / 0.05, (np.log(table(melanin, blood + 0.05)) - base) / 0.05, np.ones((len(d), 3)), np.broadcast_to([0.0, 0.0, 1.0], (len(d), 3))], -1)
    return np.linalg.solve(np.einsum("nki,nkj->nij", J, J) + np.diag(1 / PRIOR**2) * 0.01**2, np.einsum("nki,nk->ni", J, d)[..., None])[..., 0]


def openings(eyes: np.ndarray, known: np.ndarray, mm: float) -> np.ndarray:
    """Where the eyes are open, or lashes lie before them: what shows no skin in the midst of the skin around an eye. `eyes`: where that skin is seen."""
    out = np.zeros(eyes.shape, np.uint8)
    for part in cv2.findContours(cv2.morphologyEx(eyes.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((round(2 / mm) | 1,) * 2, np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(part) * mm * mm > 100:
            hull = cv2.fillPoly(np.zeros_like(out), [cv2.convexHull(part)], 1)
            out |= (cv2.distanceTransform(hull, cv2.DIST_L2, 5) * mm > 4).astype(np.uint8) & ~known
    return out > 0


def breaks(at: np.ndarray, mm: float) -> np.ndarray:
    """Where one piece of skin stands before another, as the chin does before the neck: from one pixel to the next the place on the layout jumps. Ours and hers never lie quite alike there, and the light edge
    of the one would be painted on the other."""
    jump, most = np.zeros(at.shape[:2], np.uint8), 8 * mm / LAYOUT
    for axis in (0, 1):
        far = np.nan_to_num(np.abs(np.diff(at, axis=axis)).max(-1), nan=0) > most
        jump |= np.pad(far, [(0, 1), (0, 0)] if axis == 0 else [(0, 0), (0, 1)]).astype(np.uint8)
    lone = cv2.morphologyEx(cv2.dilate(jump, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, which, of, _ = cv2.connectedComponentsWithStats(lone, connectivity=8)
    long = np.r_[False, np.maximum(of[1:, cv2.CC_STAT_WIDTH], of[1:, cv2.CC_STAT_HEIGHT]) * mm > 4]  # a single pixel that was told a wrong place is no edge
    return long[which]


def laid(at: np.ndarray, v: np.ndarray, w: np.ndarray, window: tuple, size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """What pixels say, laid down on the face's own window of the layout: the mean in every texel, and how surely."""
    left, top, wide = window
    p = (np.nan_to_num(at, nan=-9) - [left, top]) / wide * size
    ok = (w > 0) & (p >= 0).all(-1) & (p < size).all(-1)
    i = p[ok].astype(int)
    i = i[:, 1] * size + i[:, 0]
    put = lambda q: cv2.GaussianBlur(np.bincount(i, q, size * size).reshape(size, size).astype(np.float32), (0, 0), 0.7)
    much, many = put(w[ok]), put(np.ones(len(i)))
    out = np.stack([put(w[ok] * v[..., c][ok]) for c in range(v.shape[-1])], -1) / np.maximum(much, 1e-4)[..., None]
    return out * (many > 0.05)[..., None], np.where(many > 0.05, much / np.maximum(many, 1e-4), 0)


def faded(window: tuple, size: int = SIZE) -> np.ndarray:
    """1 on the face and 0 where the head ends on the layout: a line of a tenth of a shade along that border, painted again round by round, is a scar across the chest."""
    f = ends()
    n, (left, top, wide) = f.shape[0], window
    k = wide * 2 * n / size  # the head has half of the layout's width
    M = np.float32([[k, 0, left * 2 * n - 0.5 + k / 2], [0, k, top * 2 * n - 0.5 + k / 2]])
    return cv2.warpAffine(f.astype(np.float32), M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def asked(page: C.Close, who: str, name: str, about: dict, faces: np.ndarray, leave: np.ndarray, eyes: np.ndarray) -> dict:
    """What a picture has more of than the page in green and blue against red, in spots, pixel by pixel; how surely; and how alike the two are so far."""
    photo, ours, at, mm, _ = C.pair(page, who, name, about)
    ours = C.softer(ours, C.own_height(about))
    told = np.isfinite(at[..., 0])
    known = cv2.medianBlur(cv2.morphologyEx(told.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)), 9) > 0  # not every pixel of skin is told where it lies
    off = (np.nan_to_num(C.read(leave, np.nan_to_num(at), how=cv2.INTER_NEAREST), nan=0) > 0.5) & told
    off = ~known | (cv2.medianBlur(off.astype(np.uint8), 5) > 0)
    lashes = openings((np.nan_to_num(C.read(eyes, np.nan_to_num(at), how=cv2.INTER_NEAREST), nan=0) > 0.5) & told, known, mm)
    off |= cv2.distanceTransform((~lashes).astype(np.uint8), cv2.DIST_L2, 5) * mm < LASHES
    off |= cv2.distanceTransform((~breaks(at, mm)).astype(np.uint8), cv2.DIST_L2, 5) * mm < BEFORE
    far = cv2.distanceTransform((~off).astype(np.uint8), cv2.DIST_L2, 5) * mm  # from the next lip, brow, eye, and from the edge of what the page shows of her skin
    skin = np.clip(far / 2.0 - 0.5, 0, 1).astype(np.float32)
    skin *= no_hair(photo, skin, mm)
    facing = np.nan_to_num(C.read(faces, np.nan_to_num(at))) @ np.asarray(about["camera"]["back"], np.float32)
    sure = skin * np.clip((facing - TURNED[0]) / (TURNED[1] - TURNED[0]), 0, 1) * told
    both, on, said = [colours(im) for im in (photo, ours)], sure > 0.6, []
    soft = tuple(band(c, skin, SOFT / mm, BROAD / mm) for c in both)
    d, there = spots(*(band(c, skin, FINE / mm, BROAD / mm) for c in both), soft, on)
    q = on & (is_spot(soft[0], on) > 0.5)
    take = [[float(1 - np.exp(v[..., 0][q] + (v[..., i][q] if i else 0)).mean()) for i in range(3)] for v in soft] if q.sum() > 200 else None
    for lo, hi in BANDS:
        a, b = (band(c, skin, lo / 2.35 / mm, hi / 2.35 / mm)[..., 2][on] for c in both)
        said.append((float(b.std() / a.std()), float(np.corrcoef(a, b)[0, 1])))
    return {"d": d, "at": at, "sure": sure, "told": said, "take": take, "cm2": float(on.sum()) * mm * mm / 100, "photo": photo, "ours": ours, "mm": mm}


def paint(who: str, d: np.ndarray, sure: np.ndarray, table: Table) -> None:
    """The skin changed by d (natural log of red, green and blue light, on the face's window). Melanin and blood the page reads from the face's own picture, lightness and blue from the body's under it."""
    folder = C.WEB / "lab/skin" / who
    about, maps = json.loads((folder / "skin.json").read_text()), C.Maps(who)
    (ml, mh), (bl, bh) = about["melanin_log_range"], about["blood_log_range"]
    scale = np.float32([255 / (mh - ml), 255 / (bh - bl), 255 / about["fair_range"], 127 / about["rosy_range"]])
    face, n = maps.face, d.shape[0]
    now = cv2.resize(face[..., :2], (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / scale[:2] + [ml, bl]
    on = (sure > 0.01) & (np.abs(d).max(-1) > 1e-4)
    got = np.zeros((n, n, 4), np.float32)
    got[on] = solved(d[on], now[on][:, 0], now[on][:, 1], table) * sure[on][:, None]
    grain = np.random.default_rng(11)
    byte = lambda a: np.clip(np.floor(a + grain.random(a.shape, np.float32)), 0, 255).astype(np.uint8)

    def save(im: np.ndarray, name: str) -> None:
        new = folder / f"{name}.new.webp"
        Image.fromarray(im).save(new, "WEBP", lossless=True, quality=60, method=2, exact=True)
        os.replace(new, folder / name)

    def changed(im: np.ndarray, add: np.ndarray) -> np.ndarray:
        out, moved, k = im.copy(), np.abs(add).max(-1) > 0.02, add.shape[-1]
        part = out[..., :k]
        part[moved] = byte(part[moved].astype(np.float32) + add[moved])
        return out

    save(changed(face, cv2.resize(got[..., :2], face.shape[1::-1], interpolation=cv2.INTER_LINEAR) * scale[:2]), about["face"])
    body = np.asarray(Image.open(folder / about["pigment"]).convert("RGBA"))
    left, top, wide = maps.window
    k, size = n / wide, body.shape[0]
    M = np.float32([[k / size, 0, 0.5 * k / size - left * k - 0.5], [0, k / size, 0.5 * k / size - top * k - 0.5]])
    small = cv2.GaussianBlur(got, (0, 0), 0.4 * k / size)
    save(changed(body, cv2.warpAffine(small, M, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * scale), about["pigment"])


def settle(who: str, book: dict, names: list[str], skin: str | None = None, name: str = "targets", rounds: int = 4, take: float = 0.9, look: Path | None = None, log=print) -> list:
    """Round by round until the face has her spots. Returns what was told of every picture, before and after."""
    table, b = Table(), C.body()
    faces = b.paint(b.n, 1024).astype(np.float32)
    faces /= np.maximum(np.linalg.norm(faces, axis=-1, keepdims=True), 1e-6)
    label, out = C.areas_on(1024), []
    head = b.paint((np.asarray(b.skin.groups["head"]) > 0.5).astype(np.float64), 1024)[..., 0] > 0.5
    brows = cv2.dilate((label == C.AREAS.index("brows") + 1).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(BESIDE * len(label) / LAYOUT) + 1,) * 2)) > 0
    leave = (np.isin(label, [C.AREAS.index(a) + 1 for a in LEAVE]) | brows | (label == 0) & ~head).astype(np.float32)
    eyes = (label == C.AREAS.index("eyes") + 1).astype(np.float32)
    window = C.Maps(skin or who).window
    fade = faded(window)
    for turn in range(rounds + 1):
        page, total, much = C.Close(who, skin, name, max(C.own_height(book[k]) or 2200 for k in names), names[0]), 0, 0
        try:
            for k in names:
                got = asked(page, who, k, book[k], faces, leave, eyes)
                v, w = laid(got["at"], got["d"], got["sure"], window)
                w = w * fade
                total, much = total + v * w[..., None], much + w
                out.append((turn, k, got["told"]))
                log(f"[spots] {'round ' + str(turn) if turn else 'as it is'}, {k}, {got['cm2']:.0f} cm2 of the face: small differences of colour are " + ", ".join(f"{s:.2f} times hers and {r:.2f} alike at {lo:g} to {hi:g} mm" for (s, r), (lo, hi) in zip(got["told"], BANDS))
                    + (f". Her spots take {', '.join(f'{100 * v:.1f}' for v in got['take'][0])}% of red, green and blue light, here {', '.join(f'{100 * v:.1f}' for v in got['take'][1])}%" if got["take"] else ". No spots to speak of"))
                if look and turn in (0, rounds):
                    Image.fromarray(np.hstack([got["photo"], got["ours"]])).save(look.with_name(f"{look.stem}_{k}_{turn}.png"))
        finally:
            page.close()
        if turn == rounds:
            break
        paint(skin or who, take * total / np.maximum(much, 1e-4)[..., None], np.clip(much, 0, 1), table)
    return out


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("names", nargs="?")
    a.add_argument("--book", default="targets")
    a.add_argument("--skin", help="another bake than the live one: it is changed instead")
    a.add_argument("--rounds", type=int, default=4)
    a.add_argument("--check", action="store_true")
    a.add_argument("--look", type=Path)
    o = a.parse_args()
    from .skin_meter import sharp

    book = json.loads((C.WEB / "actors" / o.id / f"{o.book}.json").read_text())
    names = o.names.split(",") if o.names else sharp(book, [n for n, v in book.items() if isinstance(v, dict) and v.get("lamp") and not v.get("bald")])
    if not names:
        raise SystemExit("[spots] no picture of her with hair shows an eighth of a millimetre: the freckles stay as the heads gave them")
    settle(o.id, book, names, o.skin, o.book, 0 if o.check else o.rounds, look=o.look)


if __name__ == "__main__":
    main()
