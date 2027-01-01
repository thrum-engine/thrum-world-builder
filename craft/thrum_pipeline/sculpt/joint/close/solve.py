"""How high every point of the skin is, from the fine light and shade of a portrait; and what the page has to add as light because skin is no deeper than that.

What is dark lies deep. In a photograph pores and the lines between them are hardly stronger along the light than across it (1.04 to 1.2 times, on forehead, nose, cheeks and chin of three pictures),
where a lamp on even relief would make that 1.7: light that has gone into the skin comes out all round a pore, and what is left is that a hollow keeps some of it. So heights are read from how dark a
place is, the same in all directions, and not from which way the lamp stands: read as slopes towards it, dots become streaks across the light, and they look like leather as soon as she turns.
How steep: so that slopes make a fifth of the fine contrast, which is the share that has a direction in those pictures. And never more than has been measured on faces: no square centimetre is rougher
than method.RZ_MM from its highest to its lowest point. The rest goes into a second map, "how deep a place counts for light": darker in hollows, lighter on crests, the same for all colours. The heights
are made once; how strongly the light is laid on is then found by photographing the page (gauge.py), which takes seconds.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import fft

from ..pores import method as m
from ..relief import STEP, sized
from .face import CUT, smooth
from .fast import backward, blur, even, forward
from .portrait import BROADEST, Portrait

CAVE, DULL = 0.06, 0.1  # what a hundredth of a millimetre takes from the light and from the shine; web/lab/skin/shader.js has the same two numbers
ROOM = 1.1  # the height bends softly towards this many times the measured range
DEEP = (-0.055, 0.045)  # mm: how deep and how high a place may count for light
STEEP = 1.5  # the slope of skin that is lighter or darker by e than the skin around it: with the light of a portrait, slopes are then a fifth of all fine contrast
FIRST = 0.8  # how strongly the light is laid on before the page has been photographed


def in_bands(v: np.ndarray, g: np.ndarray, mm: float) -> np.ndarray:
    a, b = blur(v, CUT * 0.5 / mm), blur(v, CUT / mm)
    return sized(g[0], v.shape) * (v - a) + sized(g[1], v.shape) * (a - b) + sized(g[2], v.shape) * b


def solve(p: Portrait, answers: dict[str, np.ndarray], say, threads: int = 4) -> dict[str, np.ndarray]:
    """answers: on the small picture (STEP), from answers.py. Returns height (mm), shade (the light and shade it throws), rough (the skin's slopes there against usual), pattern (the portrait's own
    fine light and shade, for `light_of`) and deep (what a millimetre does to the light)."""
    mm, use, w, wide, shape = p.mm, p.use * p.skin, p.skin, p.wide, p.light.shape
    small = (shape[0] // STEP, shape[1] // STEP)
    y0, _, x0, _ = p.box
    broad, form = CUT * BROADEST / mm, CUT * 1.3 / mm
    hp = lambda v: v - wide * even(v, w + 1e-3, broad) - (1 - wide) * even(v, w + 1e-3, form)
    seen = hp(p.light) * use

    big = lambda k: sized(blur(cv2.medianBlur(answers[k].astype(np.float32), 5), 1.5)[y0 // STEP : y0 // STEP + small[0], x0 // STEP : x0 // STEP + small[1]], shape)
    jx, jy = (big("a" + c) + big("s" + c) for c in "xy")
    shine, nz = big("shine"), np.clip(big("nz"), 0.35, 1)
    deep = 100 * (shine * DULL + (1 - shine) * CAVE)  # what a millimetre of height does to the light

    n = [fft.next_fast_len(v + int(4 / mm), real=True) for v in shape]
    ky, kx = -2 * np.pi * fft.fftfreq(n[0], mm).astype(np.float32)[:, None], 2 * np.pi * fft.rfftfreq(n[1], mm).astype(np.float32)[None]
    k, on = np.maximum(np.hypot(kx, ky), 1e-3), use > 0.95
    fine, coarse = 1 + (k * 0.15 / 2 / np.pi) ** 6, 1 + (2 * np.pi / 3 / k) ** 6
    z = backward(forward(seen, n, threads) * STEEP / (k * fine * coarse), n, threads)[: shape[0], : shape[1]].astype(np.float32)  # every wave as high as makes it equally steep
    half = ROOM * m.RZ_MM
    h = half * np.tanh(z * nz * use / half)
    h, rough = steep_as_seen(h, seen, jx, jy, nz, use, mm, small)
    h = no_rougher(hp(h) * use, use, w, mm)
    r, known = m.ranges(h, use, mm)
    gy, gx = np.gradient(h / nz, mm)
    shade = hp(0.35 * np.tanh((jx * gx - jy * gy) / 0.35) * use)  # a slope cannot make a place darker than its shine lets it, nor much brighter
    # What the relief may not show is light all the same.
    pattern = blur(seen, 0.04 / mm) * use
    say(f"{p.name}: from the highest to the lowest point {1000 * float(r[known > 0].mean()):.0f} um on average; the relief alone shades by {100 * float(shade[on].std()):.1f}% where the portrait has {100 * float(seen[on].std()):.1f}")
    return {"height": h, "shade": shade, "rough": rough, "pattern": pattern.astype(np.float32), "deep": np.maximum(deep, 0.5).astype(np.float32)}


def light_of(p: Portrait, solved: dict[str, np.ndarray], strong: np.ndarray | None) -> np.ndarray:
    """How deep a place counts for light, in mm. strong: by band and place on the small picture, how strongly the portrait's own pattern is laid on; the first time the same everywhere."""
    strong = np.full((3, p.use.shape[0] // STEP, p.use.shape[1] // STEP), FIRST, np.float32) if strong is None else strong
    use = p.use * p.skin
    v = in_bands(solved["pattern"], strong, p.mm) * use
    return np.clip((v - use * even(v, use + 1e-3, CUT * BROADEST / p.mm)) / solved["deep"], *DEEP).astype(np.float32)


def steep_as_seen(h, t, jx, jy, nz, use, mm, small) -> tuple[np.ndarray, np.ndarray]:
    """How steep skin can be is seen best where the lamp's reflection lies on it: there every slope shows. A smooth highlight speaks for the skin around it too."""
    sm, wall, reach = (lambda v: cv2.resize(v, small[::-1], interpolation=cv2.INTER_AREA)), cv2.resize(use, small[::-1], interpolation=cv2.INTER_AREA) + 1e-3, 2.5 / mm / STEP
    band = lambda v: blur(v, 0.05 / mm) - blur(v, 0.2 / mm)
    j2 = sm(0.5 * (jx * jx + jy * jy))
    seen = even(sm(band(t) ** 2) * j2, wall, reach) / np.maximum(even(j2 * j2, wall, reach), 1e-6)  # slopes the picture shows, squared, in one direction
    gy, gx = np.gradient(band(h / nz), mm)
    now = even(sm(0.5 * (gx * gx + gy * gy)), wall, reach)
    held = np.clip(np.sqrt(1.25 * seen / np.maximum(now, 1e-8)), 0.15, 1)
    clear = wall > 0.9
    usual = np.median(seen[clear & (j2 > np.median(j2[clear]))])
    return h * sized(blur(held.astype(np.float32), 1.0), h.shape), np.clip(np.sqrt(seen / usual), 0.3, 1.5).astype(np.float32)


def no_rougher(h: np.ndarray, use: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """First single spots that stand out, then: never above what has been measured on faces, in any square centimetre. Broad waves give way before fine lines do."""
    small = (h.shape[0] // STEP, h.shape[1] // STEP)
    for wide, most in ((0.45, 1.35),) * 4 + ((1.13, 1.0),) * 7:
        r, known = m.ranges(h, use, mm)
        r = even(r.astype(np.float32), known + 1e-4, wide)
        c = sized(sized(blur(np.minimum(0.985 * most * m.RZ_MM / np.maximum(r, 1e-6), 1).astype(np.float32), 0.5), small), h.shape)
        low = even(h, w + 1e-3, CUT * 0.7 / mm)
        h = (h - low) * c**0.4 + low * c**1.6
    return h
