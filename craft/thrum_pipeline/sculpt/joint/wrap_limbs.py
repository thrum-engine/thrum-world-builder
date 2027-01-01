"""The skin of both arms and both legs as flat maps, taken from the photographs, all the way round.

    python -m thrum_pipeline.sculpt.joint.wrap_limbs workspace/joint/ciara2 --tag v8 --pictures workspace/studies/pictures/ciara [--part legs]

Three kinds of pictures are laid onto the body, each through its own camera and freed of its own light:

    the photograph a person starts from, and what was drawn sharp over parts of it     master/second/index.json     arms and legs from the front
    the inner side of the lower legs with the other leg out of the way                 master/inner/index.json
    sharp close-ups of the limbs from the ten cameras of the turnaround                sharp/index.json             all the way round

What was drawn over the photograph says which tone the skin has, with white taken from the wall behind the person, and how strong blotches, veins and creases are. The others are
brought to that, never above it. What is finer than about a centimetre belongs to one picture at each place and passes into the next over a few centimetres;
broader colour comes from all pictures that see the place.

Writes `<ws>/<tag>/wrap_arms.npz` (arms and hands) and `wrap_legs.npz` (legs and feet) with the arrays of `wrap.npz`:

    colour    natural log of the scene's light without freckles, white taken from the wall
    to_head   what to add to `colour` to have it in the tint of the picture `face`, on which the head's map `wrap.npz` rests
    lost      what freckles take from the picture, in log blue
    marks     1 where the picture that owns the place shows the person's freckles, 0 where it shows none though she may have some: the turnaround has skin without freckles
    fine      relief in log light: creases, pores. `colour` holds the other half of it
    trust     1 where a picture shows the place well, 0 where none does; `drawn`: 1 where the detail was borrowed from skin close by
    window    left, top and side in the body's layout; row 0 at the top

and `wrap/flat_arms.png`, `wrap/flat_legs.png`: the maps as pictures in even light.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .wrap import BY, SIZE, Flat, Places, Y, _fill, _in_sight, as_picture, as_seen, blur, even, half, pull, wide
from .wrap import keep as put_down

WINDOWS = {"arms": (0.5, 0.0, 0.5), "legs": (0.5, 0.5, 0.5)}
LIMBS = {"arms": ("upper arm", "forearm", "hand"), "legs": ("thigh", "shin", "foot")}
KINDS = {"arms": ("upper_arm", "elbow", "forearm", "hand"), "legs": ("thighs", "leg", "knee", "shin", "foot")}
SIZES = (0.35, 1.0, 3.0)  # mm, the blur between one size of blotches and the next
OWN = 12.0  # mm: what is finer than this blur comes from one picture
SEAM = 8.0  # how sharply one picture takes over from the next: about three centimetres on a calf
BRIGHT = np.float32([0.18, 0.36, 0.50]) / np.linalg.norm([0.18, 0.36, 0.50])


def kind_of(part: str) -> str:
    return "thighs" if part == "thighs" else "_".join(w for w in part.split("_") if w not in ("left", "right"))


# ---------------------------------------------------------------- where the skin lies in each picture
class Limbs(Places):
    """`Places` for a body that is posed anew before each camera."""

    def look(self, view: str, only: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Place of every fine point in the full-length photograph of one camera, in its pixels, and how well it is seen: 1 square on, 0 at the rim or
        behind something. `only`: the points that are there at all."""
        from ..sparse_multires import compute_vertex_normals
        from .detail import pose_fine
        from .fit import _freeze, camera, through_lens
        from .model import raster

        k, v = self.views[view]
        r, u, t, ppm, cx, cy = _freeze(camera(self.st, v, k))
        y = pose_fine(self.skin, self.fine, self.st, self.x, k)
        n = compute_vertex_normals(y, self.fine.tris)
        y = through_lens(y, (r, u, t, ppm, cx, cy), v, float(self.st.lens))
        tris = self.fine.tris if only is None else self.fine.tris[only[self.fine.tris].all(1)]
        f = 2  # twice as fine as the fit: a finger is only 12 pixels wide in it
        shot, (_, z) = raster(y, tris, r, u, t, ppm * f, (cx + 0.5) * f - 0.5, (cy + 0.5) * f - 0.5, v.width * f, v.height * f)
        px, zc = shot.project(y)
        facing = n @ t
        seen = _in_sight(px, zc, z, facing)
        free = np.clip(seen / np.clip((facing - 0.12) / 0.6, 1e-3, 1), 0, 1)
        if only is not None:
            free = free * only
        with Image.open(self.ws / "views" / f"{view}.png") as im:
            tall = im.size[1]
        return (px + 0.5) / f * tall / v.height, free * np.clip((facing - 0.15) / 0.85, 0, 1)

    def leg(self, side: str) -> np.ndarray:
        s = self.skin
        mine = [s.joint[f"{side}_{n}"] for n in ("leg", "knee", "foot", "toe_base")]
        return self.fine.P @ (s.lbs_w.numpy() * np.isin(s.lbs_idx.numpy(), mine)).sum(1).astype(np.float64) > 0.5


def smaller(file: Path) -> Path:
    """The picture at half its size where there is one: a texel is as large as five of the full picture's pixels."""
    h = file.with_name(file.stem + "_half.png")
    return h if h.is_file() else file


def white_of(rgb: np.ndarray, px: float) -> np.ndarray:
    """The tint of the wall behind a person, in log, without its brightness. px: pixels to a millimetre."""
    from .skin import Camera, to_linear

    k = max(1, round(px))
    im = cv2.resize(rgb, (rgb.shape[1] // k, rgb.shape[0] // k), interpolation=cv2.INTER_AREA).astype(int)
    plain = (im.min(2) > 150) & (im.max(2) - im.min(2) < 34)
    wall = cv2.erode(cv2.morphologyEx(plain.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)), np.ones((9, 9), np.uint8)) > 0
    if wall.sum() < 400:
        return np.zeros(3, np.float32)
    w = np.median(np.log(np.maximum(Camera.load().develop(to_linear(im[wall].astype(np.float64))), 1e-4)), 0)
    return (w - w @ Y).astype(np.float32)


# ---------------------------------------------------------------- one picture, laid flat
def lay(ws: Path, tag: str, pictures: Path, part: str, size: int, say) -> tuple[Flat, list[dict], dict]:
    from ..sparse_multires import compute_vertex_normals
    from . import basewear
    from .detail import Fine
    from .model import Skin
    from .skin import Camera, as_in, light_in, light_reaching, marks_in, spread_ways, to_linear, without_marks
    from .skin_origin import PARTS, joint_shares, stand

    folder, skin, cam, root = ws / tag, Skin(), Camera.load(), pictures.parent
    fine, x = Fine(skin), np.load(folder / "detail_rest.npy").astype(np.float64)
    flat = Flat(skin, fine, x, size, window=WINDOWS[part])
    m0, n, ways = len(skin.index), compute_vertex_normals(x, fine.tris), spread_ways(160)
    shares = joint_shares(skin)
    worn = basewear.pattern(basewear.style_of(ws))[2]
    bare = np.clip((-0.008 - worn) / 0.004, 0, 1)  # nothing is laid under the base underwear, nor close to its hem
    flat.normal, flat.bare, flat.names = flat.lerp(n), flat.lerp(bare), list(PARTS)
    flat.shares = flat.lerp(fine.P @ shares)
    say(f"{part}: {len(flat.rc) / 1e6:.1f} million texels of {flat.mm:.3f} mm")
    where, layers = Limbs(ws, tag, skin, fine, x), []
    log_of = lambda im: np.log(np.maximum(cam.develop(to_linear(np.clip(im, 0, 255).astype(np.float64))), 1e-4)).astype(np.float32)
    lerp_at = lambda a, i: sum(flat.w[i, k].reshape(-1, *[1] * (a.ndim - 1)) * a[flat.corner[i, k]] for k in range(4)).astype(np.float32)
    lit = lambda f: np.clip(1 + (f + 0.6) / 0.8, 0.1, 1)  # colour in deep shade is mostly a guess

    # What was drawn sharp over the photograph. Its exposure is not to be trusted (the wall behind the legs is little more than half as bright as behind the
    # shoulders), so each picture has a light of its own; its tint counts, with white taken from the wall in that very picture.
    book = json.loads((pictures / "master/second/index.json").read_text())["parts"]
    s = stand(skin, fine, x, ws / "match/master")
    with Image.open(s.picture) as im:
        W, H = im.size
    keep = s.trust * bare * (1 - np.clip(fine.P @ skin.cavity.astype(np.float64), 0, 1))
    reach = light_reaching(s.y[:m0], s.n[:m0], skin.tris, s.y[:m0].mean(0), 2.0, ways)
    facing = np.clip((s.normal[:, 2] - 0.2) / 0.8, 0, 1) * np.clip(keep / np.clip((s.normal[:, 2] - 0.2) / 0.5, 1e-3, 1), 0, 1)
    fits = json.loads((ws / "match/master/camera.json").read_text()).get("against_the_photograph", {}).get("outline_mm", {})
    good = lambda *joints: all(fits.get(j, [9, 9])[0] < 3 and fits.get(j, [9, 9])[1] < 9 for j in joints)
    mine = np.array([k in LIMBS[part] for k in PARTS])  # a clothed chest has no outline of skin to go by: its share of a shoulder goes with the arm
    fitting = np.array([np.mean([good(j) for j in joints]) for joints in PARTS.values()])
    holds = (flat.shares @ (fitting * mine) + 1e-3) / (flat.shares @ mine + 1e-3)  # where the sculpt stands as the person does, the photograph's own detail can be laid down
    # A raised forearm that the sculpt holds a little elsewhere also covers other skin than the sculpt believes, for a finger's breadth round it.
    astray = (fine.P @ (shares @ ((1 - fitting) * mine))) > 0.5
    if astray.any():
        k = 0.5 * s.mm / H  # two millimetres a pixel
        where_ = np.zeros((round(H * k) + 1, round(W * k) + 1), np.uint8)
        px = np.rint(s.spot[astray] * H * k).astype(int)
        px = px[((px >= 0) & (px < [where_.shape[1], where_.shape[0]])).all(1)]
        where_[px[:, 1], px[:, 0]] = 1
        clear = np.clip((cv2.distanceTransform((cv2.morphologyEx(where_, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) == 0).astype(np.uint8), cv2.DIST_L2, 5) * 2 - 14) / 8, 0, 1).astype(np.float32)
        q = np.clip(np.rint(s.spot * H * k).astype(int), 0, [where_.shape[1] - 1, where_.shape[0] - 1])
        off = clear[q[:, 1], q[:, 0]]
        facing, keep = np.where(astray, facing, facing * off), np.where(astray, keep, keep * off)
    spot, sight = flat.lerp(s.spot * H), flat.lerp(facing)
    left_out = [k for k, v, m in zip(PARTS, fitting, mine) if v < 1 and m]
    if left_out:
        say(f"the sculpt does not stand exactly as in the photograph at: {', '.join(left_out)}. There only the tone of the photograph's pictures counts")

    def first(name: str, e: dict) -> dict | None:
        rgb = np.asarray(Image.open(smaller(root / e["file"])).convert("RGB"))
        l, t, r, b = e["box"]
        px = rgb.shape[1] / (r - l) * H / s.mm
        white = white_of(rgb, px)
        spots, lost = root / e["file"].replace(".png", "_pigment.png"), None
        if spots.is_file():
            lost = as_seen(rgb, marks_in(rgb, spots, px)[0], px)
            rgb, lost = without_marks(rgb, lost), lost[..., 2].copy()
        at_v = (s.spot[:m0] * H - [l, t]) / [r - l, b - t]
        sure = keep[:m0] * ((at_v > 0.02) & (at_v < 0.98)).all(1)
        pic = cam.develop(to_linear(np.clip(pull(rgb.astype(np.float32), np.clip(at_v, 0, 1), 1.5 * px), 0, 255).astype(np.float64)))
        fall, told = light_in(pic, np.full((m0, 3), 0.3), sure, reach, ways)
        a = (spot - [l, t]) / [r - l, b - t]
        i = np.flatnonzero(((a > 0.01) & (a < 0.99)).all(1) & (sight > 0.02))
        if len(i) < 2000:
            return None
        a, dark = a[i].astype(np.float32), lerp_at((fine.P @ fall).astype(np.float32), i)
        sigma = max(0.4, 0.45 * flat.mm * px)
        c = log_of(pull(rgb.astype(np.float32), a, sigma)) - dark - white
        say(f"{name}: white wall {np.round(np.exp(white), 3).tolist()}; {told}")
        rim = np.clip(np.minimum(a, 1 - a).min(1) / 0.06, 0, 1)
        return {"name": name, "i": i, "colour": c, "score": sight[i] * rim * lit(dark @ Y) * np.clip((sight[i] - 0.10) / 0.15, 0, 1), "say": 2.2 * np.clip((holds[i] - 0.5) / 0.4, 0.05, 1).astype(np.float32), "lost": None if lost is None else np.maximum(pull(lost, a, sigma), 0), "first": True, "mm": 1 / px}

    for name, e in book.items():
        if kind_of(name) in KINDS[part] and s.picture.endswith(e["from"]) and (got := first(name, e)):
            layers.append(got)
    tint_of_face = white_of(np.asarray(Image.open(smaller(root / book["face"]["file"])).convert("RGB")), book["face"]["px_per_mm"] / 2) if "face" in book else np.zeros(3, np.float32)

    # The limbs from the ten cameras, and the inner legs. Each picture has a light of its own.
    v = np.unique(flat.corner[flat.corner < m0])
    near = np.zeros(m0, bool)
    near[v] = True
    shade = np.zeros((m0, len(ways)))
    for side in (-1, 1):  # each limb with all that stands round it
        mine = near & (np.sign(x[:m0, 0]) == side)
        lo, hi = x[:m0][mine].min(0), x[:m0][mine].max(0)
        shade[mine] = light_reaching(x[:m0], n[:m0], skin.tris, (lo + hi) / 2, float((hi - lo).max()) * 1.25, ways)[mine]
    entries = [e | {"name": f"{e['part']}_{e['view']}", "say": 1.0} for e in json.loads((pictures / "sharp/index.json").read_text())["pictures"] if kind_of(e["part"]) in KINDS[part]]
    inner = pictures / "master/inner/index.json"
    if part == "legs" and inner.is_file():
        entries += [e | {"name": k, "say": 1.1, "alone": k.split("_")[-1]} for k, e in json.loads(inner.read_text())["parts"].items()]

    def one(e: dict, at_v: np.ndarray, seen_v: np.ndarray, at_t: np.ndarray, seen_t: np.ndarray, tall: int) -> dict | None:
        box = e["box"]
        l, t, w_, h_ = (*box, box[2]) if len(box) == 3 else (box[0], box[1], box[2] - box[0], box[3] - box[1])
        a = (at_t - [l, t]) / [w_, h_]
        i = np.flatnonzero(((a > 0.004) & (a < 0.996)).all(1) & (seen_t > 0.02) & (flat.bare > 0.5))
        if len(i) < 2000:
            return None
        rgb = np.asarray(Image.open(smaller(root / e["file"])).convert("RGB"))
        h, w = rgb.shape[:2]
        mm = w_ / where.wide_of(e["view"]) / w
        bend = where.bends.get(f"{e.get('part')}_{e['view']}", {}).get("bend")

        def bent(q: np.ndarray) -> np.ndarray:
            if not bend:
                return q.astype(np.float32)
            g = np.array(bend, np.float32)
            g = g.reshape(2, -1, round(g.shape[1] ** 0.5))
            grid = np.dstack([cv2.resize(cv2.copyMakeBorder(c, 1, 1, 1, 1, cv2.BORDER_REPLICATE), None, fx=16, fy=16, interpolation=cv2.INTER_CUBIC) for c in g])
            p = (np.clip(q, 0, 1) * (g.shape[1] - 1) + 1.5) * 16 - 0.5
            return (q + remap(grid, p.astype(np.float32)) / (mm * w)).astype(np.float32)

        if e.get("mask"):
            m = np.asarray(Image.open(root / e["mask"]).convert("L"))
            k = mm * w / m.shape[1]
            m = cv2.copyMakeBorder((m > 127).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            rim = cv2.distanceTransform(m, cv2.DIST_L2, 5)[1:-1, 1:-1] * k
        else:
            small = cv2.resize(rgb, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            m = cv2.morphologyEx((small.min(2) < 226).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            rim = cv2.distanceTransform(m, cv2.DIST_L2, 5) * mm * 4
        rim = np.clip((rim - 1.5) / 5.0, 0, 1).astype(np.float32)
        qv = bent((at_v[v] - [l, t]) / [w_, h_])
        sure = seen_v[v] * ((qv > 0.01) & (qv < 0.99)).all(1) * np.clip(pull(rim, np.clip(qv, 0, 1), 0), 0, 1) * bare[v]
        if (sure > 0.3).sum() < 60:
            return None
        pic = cam.develop(to_linear(np.clip(pull(rgb.astype(np.float32), np.clip(qv, 0, 1), 1.5 / mm), 0, 255).astype(np.float64)))
        fall, told = light_in(pic, np.full((len(v), 3), 0.3), sure, shade[v], ways)
        whole = np.zeros((m0, 3))
        whole[v] = fall
        a = bent(a[i])
        dark = lerp_at((fine.P @ whole).astype(np.float32), i)
        c = log_of(pull(rgb.astype(np.float32), a, max(0.4, 0.45 * flat.mm / mm))) - dark
        score = seen_t[i] * np.clip(pull(rim, a, 0), 0, 1) * lit(dark @ Y)
        keep_ = score > 0.02
        return {"name": e["name"], "i": i[keep_], "colour": c[keep_], "score": score[keep_], "say": np.float32(e["say"]), "lost": None, "first": False, "mm": mm, "told": told}

    groups: dict = {}
    for e in entries:
        groups.setdefault((e["view"], e.get("alone")), []).append(e)
    with ThreadPoolExecutor(8) as pool:
        for (view, alone), es in groups.items():
            at_v, seen_v = where.look(view, where.leg(alone) if alone else None)
            at_t, seen_t = flat.lerp(at_v), flat.lerp(seen_v)
            got = [g for g in pool.map(lambda e: one(e, at_v, seen_v, at_t, seen_t, 0), es) if g]
            layers += got
            say(f"{view}{' alone' if alone else ''}: " + ", ".join(f"{g['name'].removesuffix('_' + view)} {g['told'].split(',')[1].split('%')[0].strip()}%" for g in got) + " (how much of the brightness no light explains)")
    return flat, layers, {"to_head": tint_of_face}


def remap(im: np.ndarray, at: np.ndarray) -> np.ndarray:
    n = 30000
    pad = -len(at) % n
    g = np.vstack([at, np.zeros((pad, 2), np.float32)]).reshape(-1, n, 2)
    return cv2.remap(im, g, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, *im.shape[2:])[: len(at)]


# ---------------------------------------------------------------- the map
class Strength:
    """How strong blotches of each size are round each place in the photograph's own pictures, in brightness and in colour each for itself."""

    MOST, LEAST = 1.7, 0.35

    def __init__(self, size: int, mm4: float) -> None:
        self.mm4 = mm4
        self.sum = np.zeros((len(SIZES) + 1, 2, size, size), np.float32)
        self.weight = np.zeros((size, size), np.float32)

    def add(self, k: int, cut, bands: list[np.ndarray], w: np.ndarray) -> None:
        self.weight[cut] += w
        for j, b in enumerate(bands):
            for c, v in enumerate(parts_of(b)):
                self.sum[j, c][cut] += half2(np.sqrt(np.abs(v))) * w  # the root: a few creases must not count as blotches

    def ready(self) -> None:
        near = [(r, wide(self.weight, r / self.mm4)) for r in (200.0, 70.0, 25.0)]
        self.asked = np.ones_like(self.sum)
        for j in range(len(self.sum)):
            for c in range(2):
                got = None
                for r, n in near:
                    here, k = wide(self.sum[j, c], r / self.mm4) / np.maximum(n, 1e-5), np.clip(n / 0.12, 0, 1)
                    got = here if got is None else k * here + (1 - k) * got
                self.asked[j, c] = got
        self.known = np.clip(near[0][1] / 0.01, 0, 1)

    def same(self, cut, bands: list[np.ndarray], w: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        out, told = [], []
        n = np.maximum(wide(w, 25.0 / self.mm4), 1e-4)
        for j, b in enumerate(bands):
            y, c = parts_of(b)
            made = []
            for q, v in enumerate((y, c)):
                has = wide(half2(np.sqrt(np.abs(v))) * w, 25.0 / self.mm4) / n
                k = np.clip((self.asked[j, q][cut] / np.maximum(has, 1e-6)) ** 2, self.LEAST, self.MOST)
                k = 1 + (k - 1) * self.known[cut]
                told.append(float(np.median(k[w > 0.5])) if (w > 0.5).any() else 1.0)
                made.append(cv2.resize(k.astype(np.float32), b.shape[1::-1], interpolation=cv2.INTER_LINEAR))
            Y_ = (b @ Y)[..., None]
            out.append(Y_ * made[0][..., None] + (b - Y_) * made[1][..., None])
        return out, told


def parts_of(b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brightness of a band, and how red it is against green."""
    return b @ Y, b[..., 0] - b[..., 1]


half2 = lambda a: cv2.resize(a, (a.shape[1] // 4, a.shape[0] // 4), interpolation=cv2.INTER_AREA)


def by_size(a: np.ndarray, mm: float) -> list[np.ndarray]:
    out = []
    for r in SIZES:
        b = blur(a, r / mm)
        out.append(a - b)
        a = b
    return [*out, a]


def one_tone(low: list[np.ndarray], weigh: np.ndarray, normal: np.ndarray, fixed: list[bool], names: list[str], say) -> list[np.ndarray]:
    """What to add to the broad colour of each picture so that all of them show one skin: that of the photograph.

    Every picture was exposed for itself, so its brightness is free, also as it changes with the way the skin faces. Its tint is not: that of the photograph's parts stays, and the close-ups come from one
    maker in one light, so what sets them apart from it is one tint for all, read where both see the skin squarely. From that each may
    differ a little, as far as its neighbours ask. What the photograph sees decides, and is handed on from picture to picture round the limb.
    """
    H = np.concatenate([np.ones((*normal.shape[:2], 1), np.float32), normal], 2).reshape(-1, 4).astype(float)
    n = len(low)
    W = np.stack([w * (4.0 if f else 1.0) for w, f in zip(weigh, fixed)]).reshape(n, -1)
    L = [l.reshape(-1, 3) for l in low]
    add, known, left = [np.zeros_like(l) for l in L], np.array(fixed), [0.0] * n
    some = [np.flatnonzero(w > 0.03) for w in W]
    some = [i[:: max(1, len(i) // 12000)] for i in some]
    tint = lambda d: d - (d @ Y)[:, None]
    A0, S0 = sum(W[i][:, None] * L[i] for i in range(n) if fixed[i]), sum(W[i] for i in range(n) if fixed[i])
    beside = []
    for i in range(n):
        j = some[i][(S0[some[i]] > 1.0) & (W[i][some[i]] > 0.4)] if not fixed[i] else []
        if len(j) > 150:
            beside.append((np.median(tint(A0[j] / S0[j][:, None] - L[i][j]), 0), len(j) ** 0.5))
    if beside:
        v, g = np.array([b[0] for b in beside]), np.array([b[1] for b in beside])
        o = np.argsort(v, 0)
        common = np.array([v[o[:, c], c][np.searchsorted(np.cumsum(g[o[:, c]]), g.sum() / 2)] for c in range(3)])
    else:
        common = np.zeros(3)
    common -= common @ Y
    hold = np.array([0.35, 0.6, 0.6, 0.6])
    for turn in range(24):
        A, S = np.zeros_like(L[0]), np.zeros(W.shape[1], np.float32)
        for i in range(n):
            if known[i]:
                A += W[i][:, None] * (L[i] + add[i])
                S += W[i]
        fresh = known.copy()
        for i in range(n):
            j = some[i]
            own = W[i][j] if known[i] else np.zeros(len(j), np.float32)
            rest = S[j] - own
            ok = rest > 0.03
            if ok.sum() < 80:
                continue
            j, rest, own = j[ok], rest[ok], own[ok]
            T = (A[j] - own[:, None] * (L[i][j] + add[i][j])) / rest[:, None]
            h, d, g0 = H[j], (T - L[i][j]).astype(float), (np.minimum(rest, 1.0) * W[i][j]).astype(float)
            dy, dc = (d @ Y)[:, None], tint(d)
            g = g0
            for _ in range(5):
                Q, m = (h * g[:, None]).T @ h, g.sum()
                Py = np.linalg.solve(Q + np.diag([0.05 * m if fixed[i] else 1e-6, *[0.10 * m] * 3]), (h * g[:, None]).T @ dy)
                Pc = np.zeros((4, 3)) if fixed[i] else np.linalg.solve(Q + np.diag(hold * m), (h * g[:, None]).T @ dc + np.vstack([hold[0] * m * common, np.zeros((3, 3))]))
                off = np.linalg.norm(d - h @ Py - h @ Pc, axis=1)
                g = g0 / (1 + (off / 0.12) ** 2)
            add[i], fresh[i], left[i] = (H @ Py + H @ Pc).astype(np.float32), True, float(np.median(off))
        known = fresh
    say(f"brought to the photograph's tone. One tint for all close-ups: red {np.exp(common[0] - common[1]):.3f} and blue {np.exp(common[2] - common[1]):.3f} times as strong against green. Each (brightness, red against green, left over): "
        + ", ".join(f"{k} {np.median((a @ Y)[w > 0.1]):+.2f} {np.median((a[:, 0] - a[:, 1])[w > 0.1]):+.2f} {o:.2f}" if ok else f"{k} meets no other picture" for k, a, w, o, ok in zip(names, add, W, left, known) if (w > 0.1).any()))
    return [a.reshape(normal.shape) if ok else None for a, ok in zip(add, known)]


def join(flat: Flat, layers: list[dict], say) -> dict:
    size, SMALL, mm4 = flat.size, flat.size // 4, flat.mm * 4
    big = lambda a, s=(size, size): cv2.resize(a, s, interpolation=cv2.INTER_LINEAR)
    on = flat.grid(np.ones(len(flat.rc), np.float32))
    there = half(on, SMALL)
    # Every picture in the part of the map that it covers.
    for e in layers:
        rc = flat.rc[e["i"]]
        lo, hi = rc.min(0) // 4 * 4, -(-(rc.max(0) + 1) // 4) * 4
        e["cut"], e["cut4"] = np.s_[lo[0] : hi[0], lo[1] : hi[1]], np.s_[lo[0] // 4 : hi[0] // 4, lo[1] // 4 : hi[1] // 4]
        e["at"], e["shape"] = rc - lo, tuple(hi - lo)
        score = np.zeros(e["shape"], np.float32)
        score[e["at"][:, 0], e["at"][:, 1]] = e["score"]
        w = np.clip(score / 0.12, 0, 1)
        grid = np.zeros((*e["shape"], 3), np.float32)
        grid[e["at"][:, 0], e["at"][:, 1]] = e.pop("colour")
        w4 = half2(w)
        e["low"] = even(half2(grid * w[..., None]) / np.maximum(w4, 1e-3)[..., None], w4, OWN / mm4)
        e["high"] = np.where(w[..., None] > 0, grid - cv2.resize(e["low"], w.shape[::-1], interpolation=cv2.INTER_LINEAR), 0)
        # Shine: brighter than the skin round it, and paler.
        y = half2((e["high"] @ Y) * w) / np.maximum(w4, 1e-3)
        shine = cv2.dilate(np.clip((blur(y, 0.8 / mm4) - 0.16) / 0.12, 0, 1) * (w4 > 0.5), np.ones((3, 3), np.uint8))
        e["plain"], own = score, np.zeros(e["shape"], np.float32)
        own[e["at"][:, 0], e["at"][:, 1]] = e["score"] * e["say"]
        e["w4"], e["s4"] = w4 * (1 - 0.8 * blur(shine, 1.0 / mm4)), blur(half2(own) * (1 - 0.8 * blur(shine, 1.0 / mm4)), 2.5 / mm4) * np.clip(w4 / 0.3, 0, 1)
        e["w"] = w
    # Who owns a place, and how it is shared where two pictures meet.
    best, total = np.zeros((SMALL, SMALL), np.float32), np.zeros((SMALL, SMALL), np.float32)
    owner = np.full((SMALL, SMALL), 255, np.uint8)
    for k, e in enumerate(layers):
        b = best[e["cut4"]]
        more = e["s4"] > b
        owner[e["cut4"]][more] = k
        b[more] = e["s4"][more]
    for e in layers:
        e["share"] = np.exp(np.clip((e["s4"] - best[e["cut4"]]) * SEAM * 2.0, -60, 0)) * np.clip(e["s4"] / 0.05, 0, 1)
        total[e["cut4"]] += e["share"]
    for e in layers:
        e["share"] = blur(e["share"] / np.maximum(total[e["cut4"]], 1e-4), 1.0 / mm4) * np.clip(total[e["cut4"]] / 0.05, 0, 1)
    # How strong blotches are, the photograph says.
    strong = Strength(SMALL, mm4)
    for k, e in enumerate(layers):
        if e["first"]:
            strong.add(k, e["cut4"], by_size(e["high"], flat.mm), np.clip(e["w4"] * 2 - 1, 0, 1) * e["share"])
    strong.ready()
    fine_part, relief, squares, told = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32), np.zeros((SMALL, SMALL), np.float32), []
    for e in layers:
        bands = by_size(e.pop("high"), flat.mm)
        if not e["first"]:
            bands, by = strong.same(e["cut4"], bands, np.clip(e["w4"] * 2 - 1, 0, 1))
            told.append(f"{e['name']} " + " ".join(f"{a:.1f}/{b:.1f}" for a, b in zip(by[::2], by[1::2])))
        s = (cv2.resize(e["share"], e["shape"][::-1], interpolation=cv2.INTER_LINEAR) * (e["w"] > 0))[..., None]
        # Lines, pores and hairs are as much relief as pigment: half of them goes into each. Broader light and dark is partly the body's own form.
        thin = sum(bands[:3])
        up = (thin @ BRIGHT)[..., None] * BRIGHT
        square = cv2.resize(np.clip((half2(e["plain"]) - 0.12) / 0.25, 0, 1), e["shape"][::-1], interpolation=cv2.INTER_LINEAR)  # at the rim of a limb light changes within a centimetre
        slow = (bands[3] - 0.5 * (bands[3] @ Y)[..., None]) * square[..., None]
        relief[e["cut"]] += s * 0.5 * up
        fine_part[e["cut"]] += s * (thin - 0.5 * up + slow)
        squares[e["cut4"]] += e["share"] ** 2
    say("blotches brought to the photograph's strength, brightness/red, from fine to broad: " + "; ".join(told))
    louder = big(np.clip(1 / np.sqrt(np.maximum(squares, 1e-3)), 1, 1.42) * (squares > 0.05) + (squares <= 0.05))[..., None]
    # Broad colour.
    n4 = half(flat.grid(flat.normal), SMALL)
    n4 /= np.maximum(np.linalg.norm(n4, axis=2, keepdims=True), 1e-6)
    low, weigh = [], []
    for e in layers:
        a, w = np.zeros((SMALL, SMALL, 3), np.float32), np.zeros((SMALL, SMALL), np.float32)
        a[e["cut4"]], w[e["cut4"]] = e["low"], blur(np.clip((half2(e["plain"]) - (0.35 if e["first"] else 0.12)) / 0.4, 0, 1) * np.clip(e["w4"] * 1.4 - 0.4, 0, 1), 4 / mm4)
        low.append(a), weigh.append(w)
    names, fixed = [e["name"] for e in layers], [e["first"] for e in layers]
    add = one_tone(low, weigh, n4, fixed, names, say)
    use = [i for i, a in enumerate(add) if a is not None]
    light = np.stack([(low[i] + add[i]) @ Y for i in use])
    W = np.stack([weigh[i] * (10.0 if fixed[i] else 1.0) for i in use]) + 1e-9
    rank = np.argsort(light, 0)
    middle = np.take_along_axis(light, np.take_along_axis(rank, ((np.cumsum(np.take_along_axis(W, rank, 0), 0) / W.sum(0)) >= 0.5).argmax(0)[None], 0), 0)[0]
    middle = even(middle.astype(np.float32), np.clip(W.sum(0) / 0.02, 0, 1).astype(np.float32) + 1e-4, 4 / mm4)
    broad, count = np.zeros((SMALL, SMALL, 3), np.float32), np.zeros((SMALL, SMALL), np.float32)
    for k, i in enumerate(use):  # shine and cast shadow belong to one camera, colour to all
        w = (W[k] * (0.03 + np.exp(-(((light[k] - middle) / 0.15) ** 2)))).astype(np.float32)
        broad += w[..., None] * (low[i] + add[i])
        count += w
    known = np.clip(count / 0.01, 0, 1)
    broad = _fill(broad / np.maximum(count, 1e-6)[..., None], known)
    broad = even(broad, np.clip(there, 1e-3, 1), 4 / mm4)
    broad = calmer(broad, half(flat.grid(flat.shares), SMALL), np.clip(best / 0.12, 0, 1) * (there > 0.5))
    out = big(broad) + fine_part * louder
    lost, told_ = np.zeros((size, size), np.float32), np.zeros((SMALL, SMALL), np.float32)
    for k, e in enumerate(layers):  # every freckle whole, from the picture that owns its middle
        if e["lost"] is None:
            continue
        told_[e["cut4"]] += e["share"] * (e["s4"] > 0.03)
        d = np.zeros(e["shape"], np.float32)
        d[e["at"][:, 0], e["at"][:, 1]] = e["lost"] * np.clip(e["score"] / 0.05, 0, 1)
        count_, label, _, centre = cv2.connectedComponentsWithStats((d > 0.06).astype(np.uint8), connectivity=8)
        c = np.clip(np.rint(centre).astype(int), 0, [d.shape[1] - 1, d.shape[0] - 1])
        mine = (owner[e["cut4"]][c[:, 1] // 4, c[:, 0] // 4] == k) & (e["w"][c[:, 1], c[:, 0]] > 0.9)
        mine[0] = False
        lost[e["cut"]] = np.maximum(lost[e["cut"]], np.where(mine[label], d, 0))
        say(f"{e['name']}: {int(mine.sum())} of its {count_ - 1} freckles")
    trust = big(blur(np.clip(best / 0.15, 0, 1), 1.0 / mm4)) * on
    share = {e["name"]: round(100 * float((owner[there > 0.5] == k).mean()), 1) for k, e in enumerate(layers)}
    return {"colour": out, "lost": lost, "marks": big(np.clip(told_, 0, 1)) * on, "trust": trust, "fine": relief * louder, "owner": owner, "names": names, "owned": share, "on": on > 0, "best": best, "broad": broad}


def calmer(broad: np.ndarray, shares: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """What is left of light and shade in the broad colour, held down. Over some centimetres skin changes more in hue than in brightness, so each part of a
    limb keeps its own middle tone, and round it brightness may differ less than colour."""
    middle, total, tones_ = np.zeros_like(broad), np.zeros(broad.shape[:2], np.float32), []
    for k in range(shares.shape[2]):
        w = shares[..., k]
        at = (w > 0.7) & (sure > 0.8)
        if at.sum() < 300:
            continue
        tone = np.median(broad[at], 0)
        tones_.append((w, tone, float(at.sum()) ** 0.5))
        total += w
    if not tones_:
        return broad
    level = float(np.average([t @ Y for _, t, _ in tones_], weights=[g for *_, g in tones_]))
    for w, t, _ in tones_:  # how light hand, arm and shin are beside each other, pictures that were exposed one by one cannot say: most of it is exposure
        middle += w[..., None] * (t - 0.65 * (t @ Y - level)).astype(np.float32)
    middle = _fill(middle / np.maximum(total, 1e-3)[..., None], total > 0.5)
    d = broad - middle
    y = (d @ Y)[..., None]
    # Blood makes knees, heels and knuckles redder, and that stays. Skin that lies against skin looks more yellow, and that is light thrown back and forth.
    red, yellow = 0.20 * np.tanh((d[..., 0] - d[..., 1]) / 0.20), 0.06 * np.tanh((d[..., 1] - d[..., 2]) / 0.06)
    green = Y[2] * yellow - Y[0] * red
    return (middle + 0.07 * np.tanh(0.45 * y / 0.07) + np.dstack([green + red, green, green - yellow])).astype(np.float32)


def borrow(flat: Flat, m: dict, say) -> None:
    """Skin that no picture shows takes its blotches from skin close by: the detail beside it, turned over at the border like a page. Only below the hem."""
    size, SMALL = flat.size, flat.size // 4
    gone = (m["best"] < 0.05) & (half(flat.grid(flat.bare), SMALL) > 0.6) & (half(m["on"].astype(np.float32), SMALL) > 0.5)
    m["drawn"] = np.zeros((size, size), np.float32)
    if gone.sum() < 50:
        return
    have = ((m["best"] > 0.25) & (half(m["on"].astype(np.float32), SMALL) > 0.99)).astype(np.uint8)
    dist, label = cv2.distanceTransformWithLabels(1 - have, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    at = np.zeros((label.max() + 1, 2), np.float32)
    yy, xx = np.nonzero(have)
    at[label[yy, xx]] = np.stack([xx, yy], 1)
    gx, gy = np.meshgrid(np.arange(SMALL, dtype=np.float32), np.arange(SMALL, dtype=np.float32))
    edge = at[label]
    turned = np.dstack([2 * edge[..., 0] - gx, 2 * edge[..., 1] - gy])  # as far behind the border as the place is before it
    turned = blur(turned, 3.0)
    there = cv2.remap(have.astype(np.float32), turned[..., 0], turned[..., 1], cv2.INTER_LINEAR)
    k = blur(np.clip(1 - m["best"] / 0.12, 0, 1), 1.5) * (half(flat.grid(flat.bare), SMALL)) * there
    big = lambda a: cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR)
    M = big(turned) * 4 + 1.5
    K = big(k)[..., None] * m["on"][..., None]
    slow = big(m["broad"])
    detail = cv2.remap(m["colour"] - slow, M[..., 0], M[..., 1], cv2.INTER_LINEAR)
    m["colour"] = m["colour"] * (1 - K) + K * (slow + detail)
    m["fine"] = m["fine"] * (1 - K) + K * cv2.remap(m["fine"], M[..., 0], M[..., 1], cv2.INTER_LINEAR)
    m["drawn"] = K[..., 0]
    say(f"{100 * float(gone.sum() / (half(m['on'].astype(np.float32), SMALL) > 0.5).sum()):.0f}% of the skin is in no picture; {100 * float((k > 0.5).sum() / max(gone.sum(), 1)):.0f}% of that took its detail from beside")


def tones(flat: Flat, m: dict) -> dict:
    """Lab colour of each part as the map shows it, seen from the front and from behind."""
    pic = as_picture(m["colour"][::4, ::4], m["lost"][::4, ::4] * 0)
    lab = cv2.cvtColor((pic / 255).astype(np.float32), cv2.COLOR_RGB2LAB)
    shares, front, ok = flat.grid(flat.shares)[::4, ::4], flat.grid(flat.normal[:, 2])[::4, ::4], m["trust"][::4, ::4] > 0.6
    out = {}
    for k, name in enumerate(flat.names):
        for side, at in (("front", front > 0.4), ("back", front < -0.4)):
            at = at & ok & (shares[..., k] > 0.8)
            if at.sum() > 300:
                L, a, b = np.median(lab[at], 0)
                out[f"{name}, {side}"] = {"L": round(float(L), 1), "C": round(float(np.hypot(a, b)), 1), "hue": round(float(np.degrees(np.arctan2(b, a))), 1)}
    return out


def wrap(ws: Path, tag: str, pictures: Path, part: str, *, size: int = SIZE, out: Path | None = None, log=print) -> dict:
    cv2.setNumThreads(4)
    Image.MAX_IMAGE_PIXELS = None
    t0 = time.monotonic()
    say = lambda s: log(f"[{part}] {s} ({time.monotonic() - t0:.0f}s)")
    flat, layers, facts = lay(ws, tag, pictures, part, size, say)
    m = join(flat, layers, say)
    borrow(flat, m, say)
    folder = out or ws / tag
    (folder / "wrap").mkdir(parents=True, exist_ok=True)
    put_down(folder / f"wrap_{part}.npz", **{k: m[k].astype(np.float16) for k in ("colour", "lost", "marks", "trust", "drawn", "fine")}, owner=m["owner"], window=np.array(WINDOWS[part]), light=0.0, to_head=facts["to_head"], **BY)
    pic = as_picture(m["colour"], m["lost"])
    pic[m["trust"] < 0.3] = (118, 118, 118)  # only what pictures show
    Image.fromarray(pic).save(folder / f"wrap/flat_{part}.png")
    told = {"window": WINDOWS[part], "mm": round(flat.mm, 4), "pictures": m["names"], "owned_pct": m["owned"], "trusted_pct": round(100 * float((m["trust"][m["on"]] > 0.5).mean()), 1), "tone": tones(flat, m), "seconds": round(time.monotonic() - t0)}
    (folder / f"wrap_{part}.json").write_text(json.dumps(told, indent=1))
    say(f"{told['trusted_pct']}% of the skin is as photographed; Lab hue: " + ", ".join(f"{k} {v['hue']:.0f}" for k, v in told["tone"].items()))
    return told


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pictures", type=Path, required=True)
    ap.add_argument("--part", choices=[*WINDOWS, "both"], default="both")
    ap.add_argument("--size", type=int, default=SIZE, help="a smaller one is for trying things out")
    ap.add_argument("--out", type=Path, help="another folder than <workspace>/<tag>")
    a = ap.parse_args()
    for part in WINDOWS if a.part == "both" else [a.part]:
        wrap(a.workspace, a.tag, a.pictures, part, size=a.size, out=a.out)


if __name__ == "__main__":
    main()
