"""The fine creases of a person's lips, read from their own sharpest picture with the mouth closed.

    python -m thrum_pipeline.sculpt.joint.mouth_lips <id> <picture or folder> ... [--out DIR]

Of several pictures, the one that shows the mouth largest is used. In a person's folder those of CLOSED are looked for.

Lips have no pores. They have creases that run from the line where the lips meet to the edge of the red, and small swellings between them, and no two
people have the same. The picture is flattened onto each lip: across from corner to corner, and from that line to the edge of the red. Shine is taken
out first, because a bright streak beside a crease would otherwise be read as a ridge: light that mirrors off wet skin has the lamp's colour, light
that has been inside has the lip's, so the two can be told apart in every pixel. What is left, compared with its surroundings, is dark where the lip
folds in, and all of it is kept. Only the clear lines were taken once, and lips looked as if somebody had drawn on them with a pen.

The shine itself tells how the surface lies. A lamp is mirrored by the round top of each swelling and not by the steep sides of the fold next to it, so
where a lip shines, bright and dark in its mirrored light are high and low. Where it does not shine, the light from inside has to do. Written to
DIR/<id>/lips.png, the upper lip above the lower one, 128 being level: red is how dark a crease is, green how high the surface lies.
lips_check.jpg shows both with the picture they came from.

Blue holds the two corners of the mouth, 10 by 8 mm each. There the line runs into a fold, and how it does, up or down, short or long, is as much this
person's own as the creases are. It is kept as darkness against the lip and skin beside it, 0 for none.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter as blur, gaussian_filter1d, grey_closing, map_coordinates, median_filter

from ...contract import ROOT

CLOSED = ("master/second/face.png", "closeup/head_front.png", "*_neutral.png")  # portraits with the mouth shut
MOUTH_MM = 48.0  # only a scale for the filters below; people's mouths are 44 to 55 mm wide
WIDE, TALL = 1024, 192  # texels along a lip, and from the line to a little past the edge of the red
PAST = 1.2  # how far the map goes on, 1 being the edge of the red
CORNER = (10.0, 8.0, 5.5, 4.0)  # millimetres across and high, and from the outer and the upper side to where the lips' edges meet
FINE = 24  # texels a millimetre there
DEEPEST = 2.4  # natural logarithm of the darkness that blue 255 stands for
LEVELS = 0.5  # the change of brightness, as a natural logarithm, that the largest number stands for

# The detector's points along the edge of the red, by its own numbers, upper and lower lip, from the right corner to the left one. Good to about 1.5 mm.
RED = ((510, 509, 508, 507, 506, 505, 504, 128, 129, 130, 131, 132, 133, 134, 135), (510, 511, 516, 515, 514, 513, 512, 137, 138, 139, 140, 141, 142, 136, 135))

linear = lambda a: np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def mouth_of(path: Path) -> tuple[np.ndarray, float, dict]:
    """The picture cut down to 1.6 by 1.2 mouth widths round the mouth, at full detail, in linear light; pixels a millimetre; where that was."""
    from .model import Skin
    from .mouth import landmarks
    from .mouth_moods import rim_slots
    from .teeth import Shot

    skin = Skin()
    slot, at = landmarks(skin.adapter)
    g = skin.adapter.vertex_groups
    lip = ((np.asarray(g["upper_lip"]) > 0.5) | (np.asarray(g["lower_lip"]) > 0.5))[at]
    whole = Image.open(path).convert("RGB")
    k = max(1.0, max(whole.size) / 2400)  # the detector needs no more than that
    small = np.asarray(whole.resize((round(whole.size[0] / k), round(whole.size[1] / k)), Image.LANCZOS) if k > 1 else whole)
    s = Shot(path.stem, small, small[:8, :8], 1.0, (0.0, 0.0), 3 * small.shape[1], True).read()
    p = s.uv[slot][lip] * k
    a, b = p.min(0), p.max(0)
    c, w = (a + b) / 2, b[0] - a[0]
    box = [int(round(v)) for v in (c[0] - 0.8 * w, c[1] - 0.6 * w, c[0] + 0.8 * w, c[1] + 0.6 * w)]
    ends = s.uv[rim_slots(skin)[0][[0, -1]]] * k - box[:2]  # the outermost of the detector's points on the edge where the lips meet
    red = [(s.uv[list(q)] * k - box[:2]).round(1).tolist() for q in RED]
    return linear(np.asarray(whole.crop(box)).astype(float) / 255), w / MOUTH_MM, {"box": box, "mouth_px": round(float(w), 1), "ends": ends.round(1).tolist(), "red": red}


def way(cost: np.ndarray, step: int = 2, stiff: float = 0.02) -> np.ndarray:
    """The cheapest way from the left side to the right one, moving at most `step` rows a column at `stiff` for each."""
    D, B = cost.copy(), np.zeros(cost.shape, int)
    rows = np.arange(len(D))
    for x in range(1, D.shape[1]):
        p = np.full((2 * step + 1, len(D)), 1e9)
        for i, s in enumerate(range(-step, step + 1)):
            j = rows - s
            ok = (j >= 0) & (j < len(D))
            p[i, ok] = D[j[ok], x - 1] + stiff * abs(s)
        b = p.argmin(0)
        D[:, x] += p[b, rows]
        B[:, x] = rows - (b - step)
    y = int(D[:, -1].argmin())
    out = [y]
    for x in range(D.shape[1] - 1, 0, -1):
        y = int(np.clip(B[y, x], 0, len(D) - 1))
        out.append(y)
    return np.array(out[::-1])


def parts(rgb: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Light that has been inside the lip, and light that only mirrors off it, for every pixel; and the picture without the second."""
    Y = rgb @ [0.2126, 0.7152, 0.0722]
    # The lip's own colour here: the mean around, counting only what is no brighter than usual.
    calm = (Y < blur(Y, 1.2 * mm)).astype(float) + 1e-3
    own = np.stack([blur(rgb[..., c] * calm, 1.6 * mm) for c in range(3)], -1) / blur(calm, 1.6 * mm)[..., None]
    own /= np.linalg.norm(own, axis=-1, keepdims=True)
    lamp = np.full(3, 3**-0.5)  # near enough white
    a, b, c = (own * own).sum(-1), own @ lamp, 1.0
    p, q = (rgb * own).sum(-1), rgb @ lamp
    det = np.maximum(a * c - b * b, 1e-4)
    mirror = np.clip((a * q - b * p) / det, 0, None)
    matt = np.clip(rgb - mirror[..., None] * lamp, 1e-4, None)
    return matt @ own.mean((0, 1)), mirror, matt


def form(light: np.ndarray, mirror: np.ndarray, lip: np.ndarray, along: float, up: float) -> tuple[np.ndarray, np.ndarray]:
    """The fine texture of a flattened lip as light from inside shows it, dark where the lip folds in, and how high each place of it lies: by the same light, and
    with the mirrored light where there is enough of it. In steps of e, as the light has them. light is a logarithm, mirror is not. lip: how much of a texel
    is lip; the dark between the lips and the pale skin past the red are no surroundings to compare a crease with."""
    blur = lambda a, w, h: gaussian_filter1d(gaussian_filter1d(a, w * along, axis=1), h * up, axis=0)
    smooth = lambda a, w, h: blur(a * lip, w, h) / np.maximum(blur(lip, w, h), 1e-3)
    level_ = lambda a: a - smooth(a, 4.0, 0.01)  # what runs along the whole lip is its edge or its roundness, not its texture
    fine, band = (level_(smooth(light, w, h) - smooth(light, 0.9, 0.7)) for w, h in ((0.04, 0.08), (0.07, 0.12)))
    wide, bright = smooth(mirror, 1.1, 0.9), np.exp(smooth(light, 1.1, 0.9))
    shiny = np.clip(wide / (0.22 * bright), 0, 1)
    high = (smooth(mirror, 0.10, 0.22) - wide) / (wide + 0.05 * bright)
    return fine, band + 0.10 * shiny * high / (1 + abs(high))


def corners(rgb: np.ndarray, mm: float, line, ends, known: dict | None = None) -> list[np.ndarray]:
    """How dark the fold at each corner of the mouth is, as a natural logarithm of red light: only what lies in a valley less than three millimetres
    high, against the lip or skin on both sides of it. A lip as a whole is darker than skin, and the light falls off towards one side. known: what seam()
    says about the line itself. The page draws that along the lips wherever they go, so only what is darker than that is kept here."""
    wide, high, outer, upper = CORNER
    red = np.log(np.maximum(blur(rgb[..., 0], 0.16 * mm), 1e-4))
    filled = grey_closing(blur(red, 0.2 * mm), size=(round(3.0 * mm) | 1, round(0.6 * mm) | 1), mode="nearest")
    dark = np.clip(np.maximum(blur(filled, 0.4 * mm), red) - red - 0.10, 0, None)
    out, at = [], np.arange(len(line[0])) + line[1]
    for i, (x, _) in enumerate(ends):
        y = float(np.interp(x, at, line[0]))
        xx, yy = np.meshgrid((np.arange(int(wide * FINE)) + 0.5) / FINE - (outer if i == 0 else wide - outer), (np.arange(int(high * FINE)) + 0.5) / FINE - upper)
        patch = map_coordinates(dark, [y + yy * mm, x + xx * mm], order=1, mode="nearest")
        out_ = -xx if i == 0 else xx  # millimetres outwards
        far = np.clip((out_ + wide - outer) / 3.0, 0, 1) * np.clip((outer - out_) / 1.6, 0, 1) * np.clip((upper - abs(yy)) / 1.4, 0, 1)
        near = np.exp(-(np.clip(abs(yy + 0.28 * np.clip(out_, 0, None)) - 1.1 - 0.25 * np.clip(out_, 0, None), 0, None) / 0.8) ** 2)  # along the fold, not the cheek
        if known:
            t = np.linspace(0, 1, 481)  # the line, every tenth of a millimetre
            side = np.array([[np.interp(t, np.linspace(0, 1, len(known["seam"])), c)] for c in np.transpose(known["seam"])])[:, 0]
            left, right = sorted(float(e[0]) for e in ends)
            px, py = left + t * (right - left), np.interp(left + t * (right - left), at, line[0])
            gap = ((x + xx * mm)[..., None] - px) ** 2 + ((y + yy * mm)[..., None] - py) ** 2
            j = gap.argmin(-1)
            gone, low = np.sqrt(gap.min(-1)) / mm, (y + yy * mm) > py[j]
            deep, wide_ = np.where(low, side[2][j], side[0][j]), np.where(low, side[3][j], side[1][j])
            patch = np.clip(patch - known["seam_rgb"][0] * deep * np.exp(-((gone / wide_) ** 1.5)), 0, None)
        out.append(blur(patch * far * near, 0.2 * FINE))  # both sides of the line lost a different share of their dark
    return out


def read(rgb: np.ndarray, mm: float, contour=(None, None)) -> dict:
    """Line, edges of the red and the flattened creases."""
    h, w = rgb.shape[:2]
    Y = blur(rgb @ [0.2126, 0.7152, 0.0722], 0.06 * mm)
    x0, x1 = round(w * (0.5 - 0.5 / 1.6)), round(w * (0.5 + 0.5 / 1.6))
    lo, hi = round(h * 0.32), round(h * 0.68)
    dark = np.log(np.maximum(Y, 1e-4)) - np.log(np.maximum(gaussian_filter1d(Y, 0.8 * mm, axis=0), 1e-4))
    line = way(dark[lo:hi, x0:x1]) + lo
    line = gaussian_filter1d(line.astype(float), 0.5 * mm, mode="nearest")
    # The edge of the red: where redness falls fastest on the way out, near the detector's own idea of it, on one smooth way from corner to corner.
    inside, mirror, matt = parts(rgb, mm)
    soft = blur(matt, (0.35 * mm, 0.35 * mm, 0))
    red = np.log(np.maximum(soft[..., 0], 1e-4) / np.maximum(soft[..., 1], 1e-4))
    u = np.linspace(-1, 1, x1 - x0)
    edges = []
    for s, near in zip((-1, 1), contour):
        usual = ((8.5 if s < 0 else 10.0) * (1 - abs(u) ** 2.4) + 0.8) * mm
        if near is not None:
            p = np.asarray(near, float)
            usual = gaussian_filter1d(np.maximum(s * (np.interp(np.arange(x0, x1), p[:, 0], p[:, 1]) - line), 0.8 * mm), 1.5 * mm, mode="nearest")
        off = np.arange(-round(2.6 * mm), round(2.6 * mm) + 1)[:, None]  # how far from there
        yy = np.clip(line[None] + s * (usual[None] + off), 0, h - 1)
        strip = map_coordinates(red, [yy, np.broadcast_to(np.arange(x0, x1), yy.shape)], order=1)
        fall = gaussian_filter1d(strip, 0.7 * mm, axis=0, order=1) * mm
        cost = fall / max(1e-6, abs(np.percentile(fall, 2))) + 0.25 * (off / mm / 1.5) ** 2 + 4.0 * (usual[None] + off < 0.4 * mm)
        edges.append(gaussian_filter1d(usual + off[way(cost, 1, 0.10), 0], 0.8 * mm, mode="nearest"))
    flat, shine, shares = [], [], []
    for s, e in zip((-1, 1), edges):
        v = (np.arange(TALL) + 0.5) / TALL * PAST
        xs = np.linspace(0, x1 - x0 - 1, WIDE)
        L, E = np.interp(xs, np.arange(x1 - x0), line), np.maximum(np.interp(xs, np.arange(x1 - x0), e), 0.6 * mm)
        yy, xx = L[None] + s * v[:, None] * E[None], np.broadcast_to(xs + x0, (TALL, WIDE))
        light = np.log(map_coordinates(blur(inside, 0.05 * mm), [yy, xx], order=1))
        flat.append(light)
        shine.append(map_coordinates(mirror, [yy, xx], order=1))
        # How much of a crease's darkness red, green and blue take. Red light wanders in a lip and fills it a little, so the dark is red.
        c = np.log(np.maximum(np.stack([map_coordinates(blur(k, 0.05 * mm), [yy, xx], order=1) for k in (*np.moveaxis(rgb, 2, 0), rgb @ [0.2126, 0.7152, 0.0722])]), 1e-4) + 0.002)
        c = (gaussian_filter1d(c, 2, axis=2) - gaussian_filter1d(c, 12, axis=2))[:, TALL // 4 : TALL * 2 // 3, WIDE // 5 : -WIDE // 5]
        shares.append(((c[:3] * c[3])[:, c[3] < 0].sum(1), (c[3][c[3] < 0] ** 2).sum()))
    # Against its surroundings, so that broad shading goes and the texture stays.
    along, up = WIDE / MOUTH_MM, TALL / PAST / 9.0  # texels a millimetre
    creases, lies = [], []
    for light, mirrored in zip(flat, shine):
        # The dark of the line itself is no crease, past the edge of the red there is skin, and at the corners a lip is too low to read anything.
        v, u2 = (np.arange(TALL)[:, None] + 0.5) / TALL * PAST, abs(np.linspace(-1, 1, WIDE))[None]
        there = np.clip((v - 0.06) / 0.14, 0, 1) * np.clip((1.0 - v) / 0.16, 0, 1) * np.clip((0.87 - u2) / 0.17, 0, 1)
        fine, shape = form(light, mirrored, (there > 0).astype(float), along, up)
        creases.append(LEVELS * np.tanh(fine / LEVELS) * there)
        lies.append(LEVELS * np.tanh(shape / LEVELS) * there)
    return {"line": line, "edges": edges, "creases": creases, "lies": lies, "shine": shine, "from": x0, "crease_rgb": sum(s for s, _ in shares) / sum(n for _, n in shares)}


def pigment_edge(distance: np.ndarray, pigment: np.ndarray, edge: float, mm: float,
                 contrast: float) -> tuple[float, float]:
    """Where the lip's colour changes to skin, and over what distance.

    A bright reflection inside the lip can be less red than the surrounding
    skin. The first dark-to-pale crossing is then inside the vermilion.
    Fit the whole transition in the neighbourhood of the traced boundary.
    Without distinct inside and outside plateaux the traced image edge is
    the observation we have, and the colour width is missing.
    """
    from scipy.optimize import isotonic_regression

    band = (distance > max(0., edge - 4.5 * mm)) & (distance < edge + 2 * mm)
    y = distance[band]
    if contrast <= .02 or len(y) < 3:
        return edge, np.nan
    v = isotonic_regression(pigment[band], increasing=False).x
    if v[0] < .8 or v[-1] > .2:
        return edge, np.nan
    inside, halfway, outside = np.interp([-.8, -.5, -.2], -v, y)
    return halfway, (outside - inside) / .6


def border(rgb: np.ndarray, mm: float, r: dict, ends, places: int = 33, fine: int = 161) -> dict:
    """Where the red one sees ends, half way between the redness of the lip and that of the skin: for each of `places` from corner to corner the height above
    (below) the line where the lips meet, and over how much skin the change goes, all in mouth widths. Upper lip first. The pale rim over a cupid's bow is
    not red, although it is no skin yet either, and without it the bow would be flat."""
    xs, (a, b) = np.arange(len(r["line"])) + r["from"], sorted(float(e[0]) for e in ends)
    at, out = np.linspace(a, b, fine), {"red": [], "soft": []}
    _, _, matt = parts(rgb, mm)
    red = blur(np.log(np.maximum(matt[..., 0], 1e-4) / np.maximum(matt[..., 1], 1e-4)), (0.12 * mm, 0.35 * mm))
    line, up = np.interp(at, xs, r["line"]), np.arange(0, 16 * mm, 0.5)  # pixels away from the line
    calm = lambda q, n, w: gaussian_filter1d(median_filter(np.asarray(q, float), n), w)
    for s, e in zip((-1, 1), r["edges"]):
        usual = np.interp(at, xs, e)
        q = map_coordinates(red, [line[None] + s * up[:, None], np.broadcast_to(at, (len(up), fine))], order=1, mode="nearest")
        high = usual > 1.5 * mm
        inner = np.array([np.median(q[(up > 0.3 * u) & (up < 0.75 * u), i]) if h else np.nan for i, (u, h) in enumerate(zip(usual, high))])
        inner = calm(np.interp(at, at[high], inner[high]), 9, 6)
        outer = calm([np.median(q[(up > u + 1.8 * mm) & (up < u + 4 * mm), i]) for i, u in enumerate(usual)], 9, 8)
        t = np.clip((q - outer) / np.maximum(inner - outer, 0.02), -0.2, 1.2)
        ends_, wide = np.array([pigment_edge(up, t[:, i], u, mm, inner[i] - outer[i])
                                for i, u in enumerate(usual)]).T
        seen = np.isfinite(wide)
        if seen.any():
            wide = np.interp(at, at[seen], wide[seen])
        else:
            wide = np.zeros_like(ends_)
        pick = np.linspace(0, fine - 1, places).round().astype(int)
        out["red"].append((calm(ends_, 5, 1.6)[pick] / (b - a)).round(5).tolist())
        out["soft"].append((calm(wide, 9, 4)[pick] / (b - a)).round(5).tolist())
    return out


def seam(rgb: np.ndarray, mm: float, r: dict, ends, box, whole, places: int = 33, fine: int = 330) -> dict:
    """The line between closed lips. It is no drawn line but light that does not find its way in, deep in the middle and at the corners and shallower in
    between, and it fades into both lips by exp(-(x / width) ** 1.5). For each of `places` from corner to corner
    line: its height over the straight between the corners, in mouth widths,
    seam: how much darker it is than the upper lip, as a natural logarithm, over how many millimetres that fades, and the same two for the lower lip,
    seam_rgb: how much of that red, green and blue take, 1 being what the eye sees as lightness. Red light wanders in lips, so the line is brown, not black.
    line_ends: where it begins and ends, in shares of the whole picture."""
    xs, (a, b) = np.arange(len(r["line"])) + r["from"], sorted(float(e[0]) for e in ends)
    at, off = np.linspace(a, b, fine), np.arange(-2.6, 2.61, 0.1)
    line = np.interp(at, xs, r["line"])
    logs = [blur(np.log(np.maximum(c, 1e-4) + 0.002), (0.06 * mm, 0.15 * mm)) for c in (*np.moveaxis(rgb, 2, 0), rgb @ [0.2126, 0.7152, 0.0722])]
    look = lambda c, y: map_coordinates(c, [y[None] + off[:, None] * mm, np.broadcast_to(at, (len(off), fine))], order=1, mode="nearest")
    near = abs(off) <= 0.6
    line = line + mm * gaussian_filter1d(off[near][look(logs[3], line)[near].argmin(0)], 0.9 / 48 * fine, mode="nearest")
    all_, pick, half = [look(c, line) for c in logs], np.linspace(0, fine - 1, places), 1.2 / 48 * fine
    table, shares = np.zeros((places, 4)), []
    for i, p in enumerate(pick):
        k = abs(np.arange(fine) - p) <= half
        for s, side in enumerate((off <= 0.01, off >= -0.01)):
            c, best = np.abs(off[side]), None
            for w in np.arange(0.35, 1.61, 0.05):
                form = np.c_[np.ones(len(c)), -np.exp(-((c / w) ** 1.5))]
                got = np.linalg.pinv(form) @ np.array([np.median(q[side][:, k], 1) for q in all_]).T
                miss = float(((form @ got[:, 3] - np.median(all_[3][side][:, k], 1)) ** 2).mean())
                if best is None or miss < best[0]:
                    best = (miss, w, got[1])
            table[i, 2 * s : 2 * s + 2] = np.clip(best[2][3], 0.05, 4), best[1]
            shares.append(best[2])
    shares = np.maximum(np.array(shares), 0).sum(0)
    table = np.array([gaussian_filter1d(median_filter(c, 3, mode="nearest"), 0.8, mode="nearest") for c in table.T]).T
    high = -(line - np.interp(at, [a, b], [line[0], line[-1]])) / (b - a)
    corner = [[round(float((x + box[0]) / whole[0]), 5), round(float((y + box[1]) / whole[1]), 5)] for x, y in ((a, line[0]), (b, line[-1]))]
    return {"line_ends": corner, "line": np.interp(pick, np.arange(fine), high).round(5).tolist(), "seam": table.round(3).tolist(), "seam_rgb": (shares[:3] / shares[3]).round(3).tolist()}


def level(c: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(c / LEVELS * 0.5 + 0.5, 0, 1) * 255).astype(np.uint8)


def texture(r: dict) -> Image.Image:
    dark, lies = (np.vstack([level(c) for c in r[k]]) for k in ("creases", "lies"))
    blue = np.zeros_like(dark)
    for i, c in enumerate(r["corners"]):
        blue[: c.shape[0], i * WIDE // 2 : i * WIDE // 2 + c.shape[1]] = np.rint(np.clip(c / DEEPEST, 0, 1) * 255)
    return Image.fromarray(np.stack([dark, lies, blue], -1))


def sheet(rgb: np.ndarray, r: dict, path: Path) -> None:
    """The picture with the line and the edges drawn in, above the two flattened lips."""
    show = lambda a: (np.clip(a, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    img = show(rgb).copy()
    xs = np.arange(len(r["line"])) + r["from"]
    for y, c in ((r["line"], (0, 90, 255)), (r["line"] - r["edges"][0], (0, 200, 60)), (r["line"] + r["edges"][1], (0, 200, 60))):
        yi = np.clip(np.rint(y).astype(int), 0, len(img) - 1)
        img[yi, xs] = img[np.clip(yi + 1, 0, len(img) - 1), xs] = c
    big = Image.fromarray(img).resize((WIDE, round(WIDE * img.shape[0] / img.shape[1])), Image.LANCZOS)
    rows = [np.repeat(level(c)[:: -1 if i % 2 == 0 else 1, :, None], 3, 2) for i, c in enumerate([*r["creases"], *r["lies"]])]
    if r["corners"]:
        two = np.hstack([np.pad(1 - np.clip(c / 1.6, 0, 1), ((0, 0), (0, 40)), constant_values=1) for c in r["corners"]])
        rows.append(np.asarray(Image.fromarray(np.uint8(255 * two)).resize((WIDE, round(WIDE * two.shape[0] / two.shape[1])), Image.LANCZOS).convert("RGB")))
    Image.fromarray(np.vstack([np.asarray(big), *rows])).save(path, quality=92)


def light(rgb: np.ndarray, r: dict) -> list:
    """How bright the picture shows each lip, upper first, on linear numbers. How much darker a crease is shown than it is depends on that (film.py)."""
    out, n = [], len(r["line"])
    for side, high in ((-1, r["edges"][0]), (1, r["edges"][1])):
        some = [rgb[int(r["line"][i] + side * t * high[i]), i + r["from"]] for i in range(int(0.25 * n), int(0.75 * n), 3) for t in np.linspace(0.25, 0.8, 24)]
        out.append(np.median(some, 0).round(4).tolist())
    return out


def portraits(inputs: list[Path]) -> list[Path]:
    """The casting crop takes precedence over any higher resolution redraw."""
    masters = {f for p in inputs for f in (p.glob("*_cast.png") if p.is_dir() else [p])
               if f.name.endswith("_cast.png")}
    if len(masters) > 1:
        raise ValueError("Choose one casting portrait to fit the lips")
    if masters:
        return list(masters)
    return [f for p in inputs for f in ([f for c in CLOSED for f in sorted(p.glob(c))] if p.is_dir() else [p])]


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("person")
    ask.add_argument("pictures", type=Path, nargs="+")
    ask.add_argument("--portrait", type=Path, help="read the line and the edge of the red from this picture instead of the sharpest one")
    ask.add_argument("--out", type=Path, default=ROOT / "workspace/studies/mouth/real")
    a = ask.parse_args()
    best = None
    for f in portraits(a.pictures):
        got = (*mouth_of(f), f)
        print(f.name, got[2]["mouth_px"], "pixels across the mouth")
        best = got if best is None or got[1] > best[1] else best
    if best is None:
        raise ValueError("Expected a casting or closed-mouth portrait")
    rgb, mm, where, picture = best
    ends = where.pop("ends")
    r = read(rgb, mm, where.pop("red"))
    known = seam(rgb, mm, r, ends, where["box"], Image.open(picture).size)
    r["corners"] = corners(rgb, mm, (r["line"], r["from"]), ends, known)
    portrait, edge = a.portrait or picture, {**border(rgb, mm, r, ends), **known}
    if portrait.resolve() != picture.resolve():
        rgb1, mm1, w1 = mouth_of(portrait)
        seen = (rgb1, mm1, read(rgb1, mm1, w1["red"]), w1["ends"])
        edge = {**border(*seen), **seam(*seen, w1["box"], Image.open(portrait).size)}
    out = a.out / a.person
    out.mkdir(parents=True, exist_ok=True)
    texture(r).save(out / "lips.png", optimize=True)
    middle = [c[round(0.2 / PAST * TALL) : round(0.85 / PAST * TALL), WIDE // 5 : -WIDE // 5] for c in r["creases"]]
    about = {"picture": str(picture), **where, "light": light(rgb, r), "past": PAST, "levels": LEVELS, "contrast": [round(float(c.std()), 4) for c in middle],
             "tall_mm": [round(float(np.max(e) / mm), 1) for e in r["edges"]], "portrait": str(portrait), "crease_rgb": r["crease_rgb"].round(3).tolist(), **edge}  # fmt: skip
    (out / "lips.json").write_text(json.dumps(about, indent=1))
    sheet(rgb, r, out / "lips_check.jpg")
    print(a.person, re.sub(r"\s+", " ", json.dumps(about)))


if __name__ == "__main__":
    main()
