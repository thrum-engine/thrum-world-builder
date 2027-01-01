"""Single hairs that lie on the skin of an arm or a leg, taken out of the picture. The body grows its own hair; painted hairs would end up in the colour and, worse, as grooves in the relief.

    hairless <person> <part> [<part> ...]          <person>/master/second/<part>.png without them; the picture as it was stays as <part>_hairy.png (it shows which way the hair lies),
                                                   and <part>_filled.png shows where hairs were. About a minute and 3 GB for each picture, so through turn.py

A hair is a line: far longer than wide, thinner than 0.25 mm, and much darker or lighter than the skin beside it. Creases are wider or fainter, moles and freckles are round: they stay.
Under a hair the colour runs on from both sides, and the fine grain is borrowed from bare skin about a millimetre away. Afterwards pigment.py finds the marks again. The limits below were measured on Henrik's arms and Ciara's.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, copy, flat, graft, pigment
from . import queue_ as q

TURNS = 16
SURE = {1: (.105, 4.5), -1: (.15, 5.0)}  # a hair, in its best places, is this much darker (1) or lighter (-1) than the skin on both sides, in log units of light, and this many times the lines of the skin around it
FAINT = {1: (.036, 1.4), -1: (.070, 2.5)}  # and at least this much where it runs on
LONG = {1: 1.8, -1: 2.2}  # millimetres
GREY = .69, .50  # red light lost for blue light lost: a fine line has to be as grey as the first, a line of STRONG and more only as the second. Measured on Henrik's arms: hairs .56 to .88, creases .59 to .75 (but never over .09 dark), moles .3
STRONG = .13
ON = 2.5  # millimetres that a hair is followed from its last sure place


def lines(g: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel: how much darker it is than the skin on either side of a line through it (the fainter side counts, so that outlines and the rims of other hairs do not), and which way that line runs."""
    w, run = max(.8, .055 * px), .5 * px  # half the width of a hair, and how far along it the filter looks
    r = int(np.ceil(2.2 * run))
    y, x = np.mgrid[-r: r + 1, -r: r + 1].astype(np.float32)
    best, way = np.full(g.shape, -1, np.float32), np.zeros(g.shape, np.uint8)
    for i in range(TURNS):
        a = np.pi * i / TURNS
        u, v = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)
        along = np.exp(-u * u / (2 * run * run))
        blur = lambda k: cv2.filter2D(g, cv2.CV_32F, k / k.sum(), borderType=cv2.BORDER_REFLECT)
        side = lambda s: blur(np.exp(-(v - s * 3.2 * w) ** 2 / (2 * w * w)) * along)
        e = np.minimum(side(1), side(-1)) - blur(np.exp(-v * v / (2 * w * w)) * along)
        up = e > best
        best[up], way[up] = e[up], i
    return best, way


def ridges(best: np.ndarray, way: np.ndarray, least: float) -> np.ndarray:
    """Only the middle of each line."""
    out = np.zeros(best.shape, bool)
    for i in range(TURNS):
        a = np.pi * i / TURNS
        dx, dy = int(round(-np.sin(a))), int(round(np.cos(a)))
        at = (way == i) & (best > least)
        out |= at & (best >= np.roll(best, (dy, dx), (0, 1))) & (best >= np.roll(best, (-dy, -dx), (0, 1)))
    return out


def hairs(d: np.ndarray, where: np.ndarray, px: float, signs=(1, -1)) -> np.ndarray:
    """The pixels that a hair covers. Dark ones are looked for in red light: skin scatters it, so creases and freckles nearly vanish there and a hair does not."""
    out = np.zeros(d.shape[:2], np.uint8)
    for sign in signs:
        best, way = lines(d[..., 0] if sign == 1 else -d.mean(2), px)
        best *= where
        wide = lambda a: cv2.resize(cv2.GaussianBlur(cv2.resize(a, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA), (0, 0), 3 * px / 4), a.shape[::-1], interpolation=cv2.INTER_LINEAR)
        usual = (wide(np.sqrt(np.maximum(best, 0))) / np.maximum(wide(where), .05)) ** 2  # how strong the lines of the skin are round about; roots, so that a few hairs do not count for much
        sure = best > np.maximum(SURE[sign][0], np.minimum(SURE[sign][1] * usual, 1.5 * SURE[sign][0]))
        thin = ridges(best, way, 0) & (best > np.maximum(FAINT[sign][0], np.minimum(FAINT[sign][1] * usual, 1.5 * FAINT[sign][0])))
        if sign == 1:
            grey = best / np.maximum(lines(d[..., 2], px)[0], 1e-3)
            sure, thin = sure & (grey > np.where(best > STRONG, GREY[1], GREY[0])), thin & (grey > GREY[1])
        thin = thin.astype(np.uint8)
        near, three = (thin & sure).astype(np.uint8), np.ones((3, 3), np.uint8)
        path = cv2.dilate(thin, three)
        for _ in range(round(ON * px)):
            near = cv2.dilate(near, three) & path
        thin &= near
        n, lab, box, _ = cv2.connectedComponentsWithStats(cv2.dilate(thin, three), connectivity=8)
        strong = np.bincount(lab[(thin > 0) & sure], minlength=n)
        keep = (np.hypot(box[:, 2], box[:, 3]) > LONG[sign] * px) & (strong > .6 * px)
        keep[0] = False
        out |= thin & keep[lab].astype(np.uint8)
    return cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, round(.13 * px)) + 1,) * 2))


def body(im: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """1 on the person, without the hairs that stand out over the edge; and 1 on the white behind."""
    white = ((im.min(2) > 226) & (im.max(2) - im.min(2) < 14)).astype(np.uint8)
    n, lab = cv2.connectedComponents(white)
    rim = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    known = np.zeros(n, np.uint8)
    known[rim[rim > 0]] = 1
    behind = known[lab]
    r = round(.45 * px)
    return cv2.morphologyEx(1 - behind, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)), behind


def without(im: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """The picture without hairs, and where they were."""
    d = graft.light(im)
    h, w = im.shape[:2]
    small = cv2.resize(im, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    r = round(2.5 * px / 4) | 1
    square = lambda k: np.ones((k, k), np.uint8)
    skin = cv2.dilate(cv2.morphologyEx((pigment.skin(small, px / 4) > .3).astype(np.uint8), cv2.MORPH_CLOSE, square(r)), square(r))
    cloth = ((cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 1] < 30) & (small.max(2) < 215)).astype(np.uint8)
    cloth = cv2.dilate(cv2.morphologyEx(cloth, cv2.MORPH_OPEN, square(r)), square(round(1.2 * px / 4) | 1))
    skin = cv2.resize(skin & (1 - cloth), (w, h), interpolation=cv2.INTER_NEAREST)
    me, behind = body(im, px)
    k = round(.3 * px)
    where = (skin & cv2.erode(me, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))).astype(np.float32)  # not the dark rim along the outline: that is form, not hair
    soft = lambda m: cv2.GaussianBlur(cv2.dilate(m, square(3)).astype(np.float32), (0, 0), .7)[..., None]
    on = np.zeros((h, w), np.uint8)
    for _ in range(2):  # once more over what the first round has laid open
        on |= hairs(d, where, px) & me
        for _ in range(3):  # where hairs cross or lie side by side they are wider than a line: whatever is dark and grey right beside one belongs to it
            free = ((1 - on) & me).astype(np.float32)
            lost = flat.low(d, np.maximum(free, 1e-4), .45 * px) - d
            on |= ((lost[..., 0] > .07) & (lost[..., 0] > GREY[1] * lost[..., 2]) & (where > 0) & (cv2.dilate(on, square(2 * round(.14 * px) + 1)) > 0)).astype(np.uint8)
        del lost
        free = ((1 - on) & me).astype(np.float32)
        base = flat.low(d, np.maximum(free, 1e-4), .28 * px)
        fine = (d - base) * free[..., None]
        grain, have = np.zeros_like(fine), np.zeros((h, w), np.float32)
        for r_ in (.8, 1.2, 1.7, 2.4):  # bare skin beside it lends its grain: the nearest that no hair crosses
            for a in np.arange(8) * np.pi / 4 + r_:
                M = np.float32([[1, 0, -round(r_ * px * np.cos(a))], [0, 1, -round(r_ * px * np.sin(a))]])
                f = cv2.warpAffine(free * where, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
                new = (f > .5) & (have < .5) & (on > 0)
                if new.any():
                    moved = cv2.warpAffine(fine, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
                    grain[new] = moved[new]
                    have[new] = 1
        z = soft(on) * me[..., None]
        d = d * (1 - z) + (base + np.clip(grain, -.12, .12)) * z
        del base, fine, grain
    out = (1 - me) & (1 - behind) & cv2.dilate(cv2.resize(cv2.dilate(skin[::4, ::4], square(round(6 * px / 4) | 1)), (w, h), interpolation=cv2.INTER_NEAREST), square(3)) & cv2.resize(1 - cloth, (w, h), interpolation=cv2.INTER_NEAREST)
    z = soft(out) * (1 - me[..., None])
    d = d * (1 - z) + flat.low(d, np.maximum(cv2.erode(behind, square(3)).astype(np.float32), 1e-4), .6 * px) * z  # and hairs over the edge give way to the white behind them
    return graft.picture(d), on | out


def main() -> None:
    cv2.setNumThreads(2)
    person = sys.argv[1]
    out = PICTURES / person / "master/second"
    for part in sys.argv[2:]:
        e = json.loads((out / "index.json").read_text())["parts"][part]
        f, was = out / f"{part}.png", out / f"{part}_hairy.png"
        if not was.exists():
            copy(f, was)
        im = np.asarray(Image.open(was).convert("RGB"))
        new, on = without(im, e["px_per_mm"])
        name = e["made_as"].removesuffix("_bare") + "_bare"
        with q.opened(q.JOBS, {}) as J:
            j = J[e["made_as"]]
            folder = PICTURES / j["folder"]
            J[name] = {**{k: v for k, v in j.items() if k in ("person", "folder", "study", "answers", "size", "seed", "part", "crop_box", "prompt", "sources")}, "name": name, "state": "made", "how": {"composed": f"{e['made_as'].removesuffix('_bare')} without the single hairs"}}
        Image.fromarray(new).save(folder / f"{name}.png", compress_level=4)
        Image.fromarray(new).resize((im.shape[1] // 2, im.shape[0] // 2), Image.LANCZOS).save(folder / f"{name}_half.png", compress_level=4)
        pigment.save(person, part, name)
        with (out / "index.json").open() as h:
            ix = json.load(h)
        cv2.imwrite(str(out / f"{part}_filled.png"), cv2.resize(on * 255, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        ix["parts"][part]["hairs_taken_out"] = {"share_of_the_picture": round(float(on.mean()), 4), "as_it_was": f"{person}/master/second/{part}_hairy.png", "where": f"{person}/master/second/{part}_filled.png",
                                                "note": "half size, 255 where a hair was: the skin there is made up from the skin beside it. Colour is right, relief is not to be taken from it"}
        (out / "index.json").write_text(json.dumps(ix, indent=1))
        for tail in ("", "_half"):  # the finished picture is in its place
            (folder / f"{name}{tail}.png").unlink()
        print(part, "hairs covered", round(float(on.mean()) * 100, 2), "% of the picture", flush=True)


if __name__ == "__main__":
    main()
