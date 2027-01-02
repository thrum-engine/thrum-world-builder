"""Her hair in the pictures of her hair sheet: her head from either side and from behind, each laid onto the sculpt by its own camera (hair_round.py), read as the casting picture is (hair_traced.py), and the
page seen the same way beside it. Light comes from the camera in every one of them, so the lamp is turned along with it.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import hair_traced as h
from .onto_cast import project

VIEWS = ("back", "west", "east", "front")  # the last for what hangs down below the casting picture
WALL = 40.0  # mm of wall kept round her hair


class Side(h.View):
    """One picture of the sheet with the camera that took it, cut out so that the camera looks at its middle."""

    below = None  # the row from which on it is followed, if not from the top
    facing = 0.0  # no face in it: hair lies over ear and neck instead of coming from behind them

    @classmethod
    def of(cls, path: Path, seen, x: np.ndarray, quads: np.ndarray, middle: np.ndarray, locks: np.ndarray, marks: dict) -> "Side":
        q, rgb = seen.shot.q, cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        scale, away = float(np.exp(q[3])), 1 / q[6]
        mm = 1000 / scale
        # Where hair was found, in pixels of the picture
        box, f = np.array(seen.box[:2], float), seen.f
        i, j = np.nonzero(seen.hair)
        lo, hi = np.array([j.min(), i.min()]) / f + box, np.array([j.max(), i.max()]) / f + box
        reach = np.maximum(abs(lo - q[4:6]), abs(hi - q[4:6])) + WALL / mm
        w, high = (2 * int(np.ceil(r)) for r in reach)
        M = np.array([[1, 0, w / 2 - q[4]], [0, 1, high / 2 - q[5]]])
        white = tuple(int(c) for c in np.median(rgb[:8].reshape(-1, 3), axis=0))
        im = cv2.warpAffine(rgb, M, (w, high), flags=cv2.INTER_CUBIC, borderValue=white)
        R = Rotation.from_rotvec(q[:3]).as_matrix()
        cam = {"right": R[0], "up": R[1], "back": R[2], "position": seen.shot.centre + R[2] * away, "metres_away": away, "aspect": w / high, "fov_y_deg": float(np.degrees(2 * np.arctan(0.5 * high / (scale * away))))}
        v = cls(im, cam, x, quads, middle, locks)
        put = lambda m: cv2.warpAffine(m.astype(np.float32), np.array([[1 / f, 0, M[0, 2] + box[0] + (0.5 / f - 0.5)], [0, 1 / f, M[1, 2] + box[1] + (0.5 / f - 0.5)]]), (w, high), flags=cv2.INTER_LINEAR)
        v.found, v.bare = put(seen.hair), put(seen.skin) > 0.5
        v.points = np.zeros((478, 2))
        for k, p in marks.items():
            v.points[k] = project(np.asarray(p)[None], cam, high)[0][0]
        v.stain = v.rim = np.zeros(im.shape[:2], np.float32)
        v.deep = np.full(im.shape[:2], 99.0, np.float32)
        return v

    def hair(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Where there is hair, single hairs before the wall, and bare skin: as it was found at half a millimetre, with the edge that the picture itself has."""
        L, a, b = (self.lab[..., k] for k in range(3))
        much = np.hypot(a, b)
        wall, cloth = (L > 90) & (much < 7), much < 9  # she wears grey on the sheet
        near = cv2.dilate((self.found > 0.5).astype(np.uint8), np.ones((3, 3)), iterations=round(2.5 / self.mm)) > 0
        warm = h.blur(b, 0.15 / self.mm) / np.maximum(h.blur(L, 0.15 / self.mm), 1)
        mass = ((h.blur(self.found, 0.4 / self.mm) > 0.5) | (near & (warm > 0.55) & (L < 62))) & ~wall & ~(cloth & (L > 30))
        n, parts, size, _ = cv2.connectedComponentsWithStats(mass.astype(np.uint8))
        large = size[:, 4] > 40 / self.mm**2
        large[0] = False
        mass = large[parts]
        white = h.blur(np.where(wall, L, 0).astype(np.float32), 4 / self.mm) / np.maximum(h.blur(wall.astype(np.float32), 4 / self.mm), 0.05)
        air = h.blur(wall.astype(np.float32), 1.5 / self.mm) > 0.3
        single = air & ~self.body & ~mass & (much > 4) & ((L < 88) | (h.blur(L, 0.08 / self.mm) < white - 2.5))
        return mass, single, self.bare & self.body & ~mass


def turned(lamp: dict, degrees: float) -> dict:
    """The lamps of the casting picture turned round her: for every picture of a sheet they stand as they do for the camera in front."""
    out = json.loads(json.dumps(lamp))
    out.pop("glint", None)
    if out.get("key"):
        out["key"]["az"] += degrees
    if out.get("dome"):
        d = out["dome"]
        half = np.frombuffer(base64.b64decode(d["half"]), np.uint8).reshape(d["height"], d["width"], -1)
        d["half"] = base64.b64encode(np.roll(half, round(degrees / 360 * d["width"]), axis=1).tobytes()).decode()
    return out


LOOK = """async([n,o,camera,lamp,h])=>{beside.book[n]={...beside.book[o],camera,lamp,name:n};await beside.show(n,{light:'Photograph',wait:.8});return beside.pair(h).ours.toDataURL('image/png').split(',')[1]}"""


def shown(page, name: str, v: Side, like: str, lamp: dict, front: h.View, high: int = 1000) -> np.ndarray:
    """The page through the camera of one of these pictures, in the same kind of light."""
    from PIL import Image

    away = lambda cam: np.degrees(np.arctan2(cam["back"][0], cam["back"][2]))
    cam = {k: np.asarray(a, float).tolist() for k, a in v.cam.items()} | {"lens_mm": 12 / float(np.tan(np.radians(v.cam["fov_y_deg"]) / 2)), "face_mm": [0, 0]}  # which the page writes below the picture
    q = page.evaluate(LOOK, [name, like, cam, turned(lamp, float(away(v.cam) - away(front.cam))), high])
    return cv2.resize(np.asarray(Image.open(io.BytesIO(base64.b64decode(q))).convert("RGB")), (v.wide, v.high), interpolation=cv2.INTER_AREA)


def read(v: Side, locks: np.ndarray, live: np.ndarray) -> None:
    """Where hair is in this picture, its light, and which way it runs: kept with it."""
    ink, single, bare = v.hair()
    if v.below is not None:
        ink[: v.below] = single[: v.below] = False
    v.through, clear = h.shines(v, ink)
    thin = ink & (h.blur(v.through, 0.4 / v.mm) > 0.2)
    v.ink, v.single, v.bare_skin = ink & ~thin, single | (thin & (v.lab[..., 0] < 89)), bare
    v.seen = v.own = h.alone(v, v.ink, v.through, clear)
    v.runs = h.runs(v, v.ink, v.single, np.zeros(ink.shape, np.float32), locks / 1000 + v.middle, live)


def marks(front: h.View) -> dict:
    """Two places of the face that `seen` asks for, where they are in space."""
    return {k: (front.lifted(front.points[k][None], h.sampled(front.skin, front.points[k][None])) / 1000 + front.middle)[0] for k in (1, 152)}
