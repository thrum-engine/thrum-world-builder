"""How the page's light answers when skin tips a little: asked of the page itself, so that no second model of light, film or lens can disagree with it.

For every portrait the page is photographed with smooth skin, and with all skin tipped a little to the right, left, up and down; once for the skin's own light, once for the shine. What comes
back is the change of the light for a slope of 1, at every place of the portrait."""

from __future__ import annotations

import cv2
import numpy as np

from .. import film
from ..relief import STEP, even
from . import face
from .portrait import SHOTS, Portrait
from .studio import Studio

TIP = 0.08  # as a slope: more than the steps of a picture's 255 levels, less than a highlight is wide
PLAIN = {"down": 0, "slopes": 0, "dull": 0, "cave": 0, "soft": 0, "grain": 0, "marks": 0}
KINDS = {"a": {"shine": 0}, "s": {"bend": 0}}


def ask(studio: Studio, p: Portrait, say) -> dict[str, np.ndarray]:
    shot = SHOTS[p.name]
    light = lambda im: film.scene(film.linear(im)).astype(np.float32)
    n = studio.facing(shot)
    ok = cv2.erode((np.abs(np.linalg.norm(n, axis=2) - 1) < 0.12).astype(np.float32), np.ones((3, 3), np.uint8))
    k = 1.9 if p.name == "front" else 1.3
    calm = lambda im: even((light(im) @ face.Y), ok + 1e-4, k)
    first = studio.picture(shot, **PLAIN)
    rest = calm(first)
    out = {"shine": 1 - calm(studio.picture(shot, **PLAIN | {"shine": 0})) / rest, "nz": even(n[..., 2], ok + 1e-4, 1.3 * k), "scene": rest}
    for name, dials in KINDS.items():
        way = lambda **tip: calm(studio.picture(shot, **PLAIN | dials | tip))
        out[name + "x"] = (way(tipx=TIP) - way(tipx=-TIP)) / (2 * TIP) / rest
        out[name + "y"] = (way(tipy=TIP) - way(tipy=-TIP)) / (2 * TIP) / rest
    size = (p.size[0] // STEP, p.size[1] // STEP)
    at = face.lay_on(p.marks / STEP, face.points(first), size, soft=30.0)  # by the landmarks of both faces: hers in the portrait, hers on the page
    get = lambda v: cv2.remap(v.astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    known, reach = get(ok), 2.5 / p.mm / STEP
    for key, v in out.items():  # where hair lies on the page but not in the picture: what the skin around says
        v = get(v)
        out[key] = (v * known + even(v, known + 1e-4, reach) * (1 - known)).astype(np.float32)
    y0, y1, x0, x1 = (v // STEP for v in p.box)
    m = cv2.resize(p.use, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA) > 0.8
    mid = lambda a: float(np.median(a[y0:y1, x0:x1][m]))
    say(f"{p.name}: light answers a slope of 1 by {mid(np.hypot(out['ax'], out['ay'])):.2f} in the skin's own light, {mid(np.hypot(out['sx'], out['sy'])):.2f} in the shine, which is {100 * mid(out['shine']):.0f}% of it")
    return out

