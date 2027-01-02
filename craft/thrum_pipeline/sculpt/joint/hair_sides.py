"""The sides and the back of her hair, strand by strand, followed in her hair sheet.

The picture she was cast with decides wherever it shows hair (hair_traced.py). What it cannot show was made up from the laid locks, as a groom is, and beside strands that were followed that looked like wire.
Her hair sheet shows it: her head from either side and from behind, each picture laid onto the sculpt by its own camera (hair_round.py). Strands are followed there in the same way, lifted to where the laid
locks have the outside of her hair, and kept only behind what the casting picture shows and inside of its outline, so that from the front nothing changes. Her colour comes from the casting picture alone: of
these pictures only how strands differ from those beside them is used.

Used by hair_traced.py.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from . import hair_traced as h
from .onto_cast import project

VIEWS = ("back", "west", "east", "front")  # the last for what hangs down below the casting picture
STRANDS = 6000  # set out in each picture
ROOM = 4  # copies of a strand at most, with itself
BEHIND = 5.0  # mm behind the strands of the casting picture from which on these begin
ASTRAY = 9.0  # mm: as far outside of the outline that picture shows strands are drawn in, beyond that they are cut
LEAST = 14.0  # mm of a strand that is worth drawing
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


def pictures(character: str, front: h.View, skin_x: np.ndarray, quads: np.ndarray, locks: np.ndarray) -> dict:
    """The views of her hair sheet that there are, each as a `Side`."""
    from . import hair, hair_round, hair_scalp
    from .hair_head import Head, Portrait

    found = hair.pictures_of(character)
    files = {n: p for n, p in found["round_"].items() if n in VIEWS}
    if not files:
        return {}
    head = Head(h.ROOT / "web/public/actors" / character / "character.glb")
    cache = h.ROOT / "workspace/studies/hair" / hair.person_of(character)
    seen = hair_scalp.find_hair(head, Portrait.of(head, found["portrait"], cache / f"landmarks_{found['portrait'].stem}.npz"))
    got = hair_round.look_round(head, files, cache, hair_scalp.find_hair, front=seen)
    got["front"], files["front"] = seen, found["portrait"]
    views = rounded({n: Side.of(files[n], got[n], skin_x, quads, front.middle, locks, marks(front)) for n in VIEWS if n in got})
    v = views["front"]
    edge = np.array([[0.2 * front.wide, front.high], [0.8 * front.wide, front.high]])
    v.below = max(0, int(project(front.lifted(edge, h.sampled(front.lock, edge - [0, 2])) / 1000 + front.middle, v.cam, v.high)[0][:, 1].min() - 30 / v.mm))
    return views


def begins(front: h.View, views: dict, mass: np.ndarray) -> np.ndarray | None:
    """How far away, in mm, her hair begins at every place where the casting picture has hair before her face, as the pictures from the side show it. From the front nobody can tell whether a lock hangs on
    the cheek or beside it; from the side one sees. Infinite where they show none there."""
    sides = [w for n, w in views.items() if n in ("west", "east")]
    if not sides:
        return None
    high, wide = front.lock_cells.shape
    x, y = np.meshgrid((np.arange(wide) + 0.5) * front.CELL, (np.arange(high) + 0.5) * front.CELL)
    some = cv2.resize((mass & front.body).astype(np.float32), (wide, high), interpolation=cv2.INTER_AREA) > 0.2
    at, skin = np.stack([x, y], 2)[some], cv2.resize(front.skin.astype(np.float32), (wide, high), interpolation=cv2.INTER_AREA)[some]
    steps = np.arange(-10.0, 60.0, 1.0)
    first = np.full(len(at), np.inf)
    for d in steps[::-1]:
        p = front.lifted(at, skin + d) / 1000
        for w in sides:
            mine = np.sign(p[:, 0]) == np.sign(np.asarray(w.cam["position"])[0] - front.middle[0])
            uv, _ = project(p + front.middle, w.cam, w.high)
            first = np.where(mine & (h.sampled(w.ink.astype(np.float32), uv) > 0.5), skin + d, first)
    out = np.full((high, wide), np.inf, np.float32)
    out[some] = first
    out = cv2.medianBlur(np.where(np.isfinite(out), out, 1e5).astype(np.float32), 5)
    return cv2.resize(out, (front.wide, front.high), interpolation=cv2.INTER_NEAREST)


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


def as_a_whole(page, views: dict, front: h.View, mass: np.ndarray, x: np.ndarray, theirs: np.ndarray, ours: np.ndarray, like: str, lamp: dict, linear) -> np.ndarray:
    """By how many doublings of red, green and blue the hair `theirs` has to be lighter to look from the sides and behind as it does in these pictures; one number for all of it. The sheet was drawn again from
    the casting picture and has its own tint, which the front of both tells: the same hair in the same light."""
    log = lambda a, m, mm: np.median(np.log2(np.maximum(np.dstack([h.blur(a[..., c] * m, 2.0 / mm) for c in range(3)])[m > 0.5] / np.maximum(h.blur(m, 2.0 / mm)[m > 0.5], 0.05)[:, None], 1e-5)), axis=0)
    inner = lambda m, mm: cv2.erode(m.astype(np.uint8), np.ones((3, 3)), iterations=round(2.5 / mm)).astype(np.float32)
    f = views.get("front")
    if f is None:
        return np.zeros(3)
    hers, again = mass.copy(), f.found > 0.5
    hers[int(front.points[152, 1]) :], again[int(f.points[152, 1]) :] = False, False
    tint = log(linear(front.im), inner(hers, front.mm), front.mm) - log(linear(f.im), inner(again, f.mm), f.mm)
    print(f"[strands] her hair is by {tint.round(2).tolist()} doublings lighter in the casting picture than on the sheet", flush=True)
    out = []
    for name, v in views.items():
        if name == "front":
            continue
        got = linear(shown(page, name, v, like, lamp, front))
        first = []
        for some in (theirs, ours):  # which of them one sees
            uv, z = project(x[some][:, ::2].reshape(-1, 3) / 1000 + front.middle, v.cam, v.high)
            cell = np.full((v.high // v.CELL + 1, v.wide // v.CELL + 1), np.inf)
            i = (uv / v.CELL).astype(int)
            ok = ((i >= 0) & (i < [cell.shape[1], cell.shape[0]])).all(1)
            np.minimum.at(cell, (i[ok, 1], i[ok, 0]), z[ok] * 1000)
            first.append(cv2.erode(cell, np.ones((3, 3))))
        told = []
        for a, b in (first, first[::-1]):
            m = inner(v.ink & (cv2.resize((a < b - 1).astype(np.uint8), (v.wide, v.high), interpolation=cv2.INTER_NEAREST) > 0), v.mm)
            told.append(log(linear(v.im), m, v.mm) + tint - log(got, m, v.mm) if (m > 0.5).sum() > 2000 else None)
        out.append(told[0])
        print(f"[strands] {name}: as a whole lighter by {told[0].round(2).tolist()} doublings than the page" + (f", and where one sees the hair of the casting picture by {told[1].round(2).tolist()}" if told[1] is not None else ""), flush=True)
    return np.clip(np.mean([o for o in out if o is not None], axis=0), -1.5, 1.0) if any(o is not None for o in out) else np.zeros(3)


def rounded(views: dict) -> dict:
    """The outside of her hair as each picture sees it, as far out as the others show it and no further. The laid locks have its shape, and here and there one of them stands out of it: seen from the side a
    corner stood at the back of her crown."""
    for v in views.values():
        v.solid = h.blur(cv2.morphologyEx((~((v.lab[..., 0] > 90) & (np.hypot(v.lab[..., 1], v.lab[..., 2]) < 7))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)), iterations=round(1.0 / v.mm)).astype(np.float32), 0.5 / v.mm)
    steps = np.arange(-60.0, 90.0, 2.0)
    for name, v in views.items():
        if name == "front":  # what hangs on her chest in this one hangs behind her in the others
            continue
        high, wide = v.lock_cells.shape
        x, y = np.meshgrid((np.arange(wide) + 0.5) * v.CELL, (np.arange(high) + 0.5) * v.CELL)
        at = np.stack([x, y], 2)
        inside = np.ones((len(steps), high, wide), bool)
        for other, w in views.items():
            if other == name:
                continue
            for k, d in enumerate(steps):
                uv, _ = project(v.lifted(at, v.lock_cells + d).reshape(-1, 3) / 1000 + v.middle, w.cam, w.high)
                there = (h.sampled(w.solid, uv) > 0.5) | (uv < 0).any(1) | (uv[:, 0] > w.wide - 1) | (uv[:, 1] > w.high - 1)
                inside[k] &= there.reshape(high, wide)
        nearest = np.where(inside.any(0), steps[np.argmax(inside, 0)], 0.0)
        # As a whole it reaches as far toward this camera as the outline in the others has it; toward its own outline it curves away.
        hairy = cv2.resize(v.found, (wide, high), interpolation=cv2.INTER_AREA) > 0.5
        round_ = h.ease(4, 45, cv2.distanceTransform(hairy.astype(np.uint8), cv2.DIST_L2, 5) * v.CELL * v.mm)
        depth = np.where(hairy, v.lock_cells, np.inf)
        rows = np.flatnonzero(hairy.any(1))
        out = np.zeros(high)
        for i in rows:
            full = hairy[i] & (round_[i] > 0.6)
            if full.sum() > 4:
                out[i] = np.clip(np.min((depth[i] + nearest[i])[full]) - np.min(depth[i][full]), -22, 0)
        out[rows] = gaussian_filter1d(out[rows], 8 / (v.CELL * v.mm), mode="nearest")
        moved = np.maximum(out[:, None] * round_, nearest)
        cells = v.lock_cells + v.filled(np.where(hairy, moved, np.inf), 1.5)
        print(f"[strands] {name}: the outside of her hair moved by {np.percentile((cells - v.lock_cells)[hairy], [5, 50, 95]).round(1).tolist()} mm to where the other pictures have it", flush=True)
        v.lock_cells, v.lock = cells.astype(np.float32), v.up(cells)
    return views


def behind(front: h.View, x: np.ndarray, mass: np.ndarray, face_of_hair: np.ndarray, least: float = BEHIND) -> tuple[np.ndarray, np.ndarray]:
    """These hairs as far as the casting picture leaves room for them: behind the strands it shows and inside of their outline. Those a little outside are drawn in. And at which of their points they may be."""
    n, K = x.shape[:2]
    # Beside neck and cheek they may go on behind them. Between the last of the hair that the picture shows and the first of our skin there are pixels of neither, and the wall shone through.
    near = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * front.mm < 2.5
    whole = mass | front.body | (near(mass) & near(front.body))
    ink = cv2.erode(whole.astype(np.uint8), np.ones((3, 3)), iterations=max(1, round(0.8 / front.mm))) & (mass | ~front.body)
    off = h.blur(cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5) * front.mm, 0.5 / front.mm)
    slope = [cv2.Sobel(off, cv2.CV_32F, *k, scale=0.125) for k in ((1, 0), (0, 1))]
    r, u, b = front.axes[:3]

    def placed(x):
        uv, z = project(x.reshape(-1, 3) / 1000 + front.middle, front.cam, front.high)
        uv, z = uv.reshape(n, K, 2), z.reshape(n, K) * 1000
        below = (uv[..., 1] > front.high - 2) | (uv[..., 1] < 1)  # of her
        beyond = (uv[..., 0] < 1) | (uv[..., 0] > front.wide - 2)
        hidden = h.sampled(np.where(front.body, front.skin, 1e6), uv, 1e6) < z - 2
        return uv, z, below, hidden & ~below, beyond

    uv, z, below, hidden, _ = placed(x)
    free = below | hidden
    out = np.where(free, 0, h.sampled(off, uv, 99))
    t = np.stack([-h.sampled(s, uv) for s in slope], 2)
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-4)
    much = np.where((out > 0) & (out < ASTRAY), out + 0.4, 0)
    need = np.where(free, 0, np.clip(h.sampled(face_of_hair, uv, 0) + least - z, 0, ASTRAY))
    move = (t[..., :1] * r - t[..., 1:] * u) * much[..., None] - b * need[..., None]
    x = x + 1.15 * gaussian_filter1d(move, 1.2, axis=1, mode="nearest")
    uv, z, below, hidden, beyond = placed(x)
    ok = below | hidden | ((h.sampled(off, uv, 99) < 0.3) & (z > h.sampled(face_of_hair, uv, 0) + 0.6 * least) & ~beyond)
    return x, ok


def kept(x: np.ndarray, ok: np.ndarray, *also: np.ndarray) -> tuple[np.ndarray, ...]:
    """The longest stretch of each hair where it may be, as long as it is worth it, in as many points as before; `also` goes with it. And whether it ends and begins where it did."""
    n, K = ok.shape
    best, run, end = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
    for k in range(K):
        run = np.where(ok[:, k], run + 1, 0)
        end, best = np.where(run > best, k, end), np.maximum(best, run)
    a = end - best + 1
    long = np.linalg.norm(np.diff(x, axis=1), axis=2)
    far = np.c_[np.zeros(n), np.cumsum(long, 1)]
    i = np.arange(n)
    worth = np.flatnonzero((best > 1) & (far[i, end] - far[i, np.minimum(a, K - 1)] > LEAST))
    a, e = a[worth], end[worth]
    u = a[:, None] + (e - a)[:, None] * np.linspace(0, 1, K)[None]
    k = np.minimum(u.astype(int), K - 2)
    f = u - k
    take = lambda w: w[worth[:, None], k] * (1 - f if w.ndim == 2 else (1 - f)[..., None]) + w[worth[:, None], k + 1] * (f if w.ndim == 2 else f[..., None])
    return worth, a == 0, e == K - 1, take(x), *(take(w) for w in also)


def cut(got: dict, ok: np.ndarray) -> None:
    """Of the strands of a picture (hair_traced.seen) only as much as may be there: each ends where it comes to a place where it may not."""
    some = np.flatnonzero(~ok.all(1))
    which, begins, ends, *left = kept(got["x"][some], ok[some], got["at"][some], got["down"][some])
    got["spare"][np.delete(some, which)] = True
    some = some[which]
    for k, w in zip(("x", "at", "down"), left):
        got[k][some] = w
    got["tip"][some] |= ~ends
    got["root"][some] &= begins


def lively(v: Side, mass: np.ndarray) -> np.ndarray:
    """How much lighter or darker than her hair round about each place of the picture is, colour by colour, in doublings: what is broader than a lock is light, and the page makes its own."""
    inside = mass.astype(np.float32)
    mean = lambda a, mm: h.blur(a * inside, mm / v.mm) / np.maximum(h.blur(inside, mm / v.mm), 0.05)
    return np.dstack([np.clip(1.0 * np.log2(np.maximum(mean(v.own[..., c], 0.4), 1e-4) / np.maximum(mean(v.own[..., c], 11.0), 1e-4)), -1.2, 0.9) for c in range(3)]).astype(np.float32)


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


def lines(views: dict) -> dict:
    """What hair_traced.seen asks of the pictures from either side: how her hair runs there, and where there is any."""
    return {n: (v, v.runs[0], v.runs[1], v.ink.astype(np.float32)) for n, v in views.items() if n in ("west", "east")}


def marks(front: h.View) -> dict:
    """Two places of the face that `seen` asks for, where they are in space."""
    return {k: (front.lifted(front.points[k][None], h.sampled(front.skin, front.points[k][None])) / 1000 + front.middle)[0] for k in (1, 152)}


def strands(front: h.View, views: dict, mass: np.ndarray, before: np.ndarray, rng: np.random.Generator, low: float = -np.inf) -> dict | None:
    """Hairs of the sides and the back: points in mm from the middle of the head, kind, how each differs from her colour at every point, and how light it is along itself."""
    parts = []
    for name, v in views.items():
        ink, none = v.ink, np.zeros(v.ink.shape, np.float32)
        lines = h.followed(v, ink, v.single, none, v.runs, rng, STRANDS)
        got = h.seen(v, lines, ink, none, np.full(ink.shape, 1e3, np.float32), v.bare_skin, rng, most=ROOM)
        h.net(v, v.through, got, rng)
        v.front_z = got["front"]
        some = np.flatnonzero(~got["spare"])
        x, ok = behind(front, got["x"][some], mass, before)
        which, begins, ends, x, at, down = kept(x, ok & ~front.within(x, low), got["at"][some], got["down"][some])
        some = some[which]
        kind = 1 * got["first"][some] + 2 * got["flying"][some] + 4 * (got["tip"][some] & ends) + 8 * (got["root"][some] & begins)
        differs = lively(v, ink)
        var = np.stack([h.sampled(differs[..., c], at) for c in range(3)], -1) * np.exp(-down / 8.0)[..., None]
        parts.append({"x": x, "view": np.full(len(x), list(views).index(name)), "at": at, "down": down, "kind": kind.astype(np.uint8), "var": var.astype(np.float32), "tone": h.strokes(v, ink, at, down, rng), "first": got["first"][some] | got["flying"][some]})
        print(f"[strands] {name}: {len(lines)} strands followed, {len(x)} of {len(got['x'])} hairs of them lie behind what the casting picture shows", flush=True)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]} if parts else None

