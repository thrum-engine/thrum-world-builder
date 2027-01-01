"""The skin of a whole head as one flat map, taken from its photographs pixel by pixel: colour, freckles and pores as they are there.

    python -m thrum_pipeline.sculpt.joint.wrap workspace/joint/ciara2 --tag v8 --pictures workspace/studies/pictures/ciara [--cameras]

--cameras: only find where the close pictures of the face were taken from and keep it in `<ws>/match/<picture>.json`. That needs the face finders, which a
rented machine does not have; after it the rest can run there.

Sources are the sharp face and neck of the photograph a character starts from, the same face from its sides, and the bald head from all ten cameras.
Each is laid onto the sculpt through its own camera, pulled straight where it was drawn a little beside its place, and freed of its own light. Then
one picture owns each place: what is finer than a few millimetres comes from the owner alone, so that nothing is averaged away, and broader colour from
all that see the place. A freckle belongs whole to one picture, as strong as it is seen there.

A close picture of the face lies where the points of the face put it, on the face as it rests in the portrait (`rest_pose.py`), so that lips, lids and brows
meet those of the sculpt as they do in the portrait's own camera. Whatever is laid beside it is pulled to it. No skin gets rougher than its own photograph; pictures that
are rougher than the portrait are brought down to it. Beside an ear a bald picture counts before one with hair.

Writes `<ws>/<tag>/wrap.npz` over `window` (left, top, side of the body's layout; row 0 at the top), 4096 square:

    colour   natural log of the scene's light, freckles and all (`with_marks`; skin.Camera, the light of the first picture)
    lost     what the freckles take from the picture, in log blue; red and green lose 0.267 and 0.632 of that. skin_marks.py reads them anew, and only once
    trust    0 where no picture shows skin: brows, lashes, eyes, hair, nostrils, behind the ears

and `wrap/flat.png` beside it, the map as a picture.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from . import film

WINDOW, SIZE = (0.0, 0.0, 0.5), 4096
BY = {} if film.OLD else {"film": "camera"}  # goes into every map: with which curve its pictures were read. One without it was read with the old one, and skin.py reads it once more
TAKES = np.float32([0.267, 0.632, 1.0])  # light a freckle takes in log red, green and blue, beside what it takes in blue
LIKE = 0.45  # a close picture whose forms (lips, creases, the rim of the ear) agree less than this with the bald head from the same camera was drawn of another head, and is left out
BROAD_MM = 3.0
Y = np.float32([0.2126, 0.7152, 0.0722])


WITH_RELIEF = ("face", "face_front_west", "face_front_east", "neck")  # pictures whose places on the layout are kept, for whoever reads marks, pores or shine from them (skin_marks.py, close)


class Flat:
    """The head in its own flat layout: which texel shows which place of the skin."""

    def __init__(self, skin, fine, x: np.ndarray, size: int = SIZE, window: tuple = WINDOW) -> None:
        from .texture import atlas, beside_eyes, fine_uv

        uv = fine_uv(skin, fine)
        left, top, side = window
        at = np.stack([(uv[..., 0] - left) / side, 1 - ((1 - uv[..., 1]) - top) / side], -1)
        mine = ((at > -1e-4) & (at < 1 + 1e-4)).all((1, 2))
        self.size, quads = size, fine.quads[mine]
        rc, q, w = atlas(quads, at[mine], size)
        self.rc, self.corner, self.w = rc.astype(np.int32), quads[q].astype(np.int32), w.astype(np.float32)
        self.points = np.unique(quads)
        g = {k: np.asarray(v, float) for k, v in skin.groups.items() if np.ndim(v) == 1}
        up = lambda a: np.clip(fine.P @ np.asarray(a, float), 0, 1)
        self.clean_openings = 1 - up(skin.cavity)
        self.clean = beside_eyes(skin, x) * self.clean_openings * (1 - up(g["left_brow_region"] + g["right_brow_region"]))
        a, b = x[quads[:, 0]], x[quads[:, 2]]
        self.mm = float(np.median(np.linalg.norm(a - b, axis=1)) * 1000 / np.median(np.linalg.norm(at[mine][:, 0] - at[mine][:, 2], axis=1)) / size)

    def lerp(self, a: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32)
        return sum(self.w[:, k].reshape(-1, *[1] * (a.ndim - 1)) * a[self.corner[:, k]] for k in range(4))

    def ways(self, size: int) -> tuple[np.ndarray, np.ndarray]:
        """The directions on the skin, as unit steps in space, that lead to the right and to the top of the map."""
        p, w = half(self.grid(self.place), size), half(self.grid(np.ones(len(self.rc), np.float32)), size)
        p = p / np.maximum(w, 1e-3)[..., None]
        p = np.where(w[..., None] > 0.99, p, np.nan)
        n = half(self.grid(self.normal), size).reshape(-1, 3)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
        out = []
        for axis, sign in ((1, 1.0), (0, -1.0)):
            t = np.nan_to_num(np.gradient(p, axis=axis) * sign).reshape(-1, 3)
            t = blur(t.reshape(size, size, 3).astype(np.float32), 1.5).reshape(-1, 3)
            t = t - (t * n).sum(1, keepdims=True) * n
            out.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9))
        return out[0], out[1]

    def grid(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros((self.size, self.size, *v.shape[1:]), np.float32)
        out[self.rc[:, 0], self.rc[:, 1]] = v
        return out


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.25 else a


def wide(a: np.ndarray, sigma: float) -> np.ndarray:
    """`blur` for large distances, worked out on a smaller copy."""
    k = int(sigma / 4)
    if k < 2:
        return blur(a, sigma)
    small = cv2.resize(a, (max(8, a.shape[1] // k), max(8, a.shape[0] // k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(blur(small, sigma / k), a.shape[1::-1], interpolation=cv2.INTER_LINEAR)


def even(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """`a` blurred where `w` says it is known."""
    d = np.maximum(blur(w, sigma), 1e-4)
    return blur(a * (w[..., None] if a.ndim == 3 else w), sigma) / (d[..., None] if a.ndim == 3 else d)


def half(a: np.ndarray, size: int) -> np.ndarray:
    return cv2.resize(a, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- where the skin lies in each picture
def visible(y: np.ndarray, n: np.ndarray, tris: np.ndarray, cam: tuple, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Place in the picture, and how well each point is seen: 0 behind something, at a rim or beside a step in depth."""
    from .model import raster

    r, u, t, ppm, cx, cy = cam
    shot, (_, z) = raster(y, tris, r, u, t, ppm, cx, cy, width, height)
    px, zc = shot.project(y)
    return px, _in_sight(px, zc, z, n @ t)


def _in_sight(px: np.ndarray, zc: np.ndarray, z: np.ndarray, facing: np.ndarray) -> np.ndarray:
    from .detail import _sample

    five = np.ones((5, 5), np.uint8)
    near = _sample(cv2.erode(z, np.ones((3, 3), np.uint8)), px)[:, 0]
    ok = (facing > 0.12) & (zc < near + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2))
    step = _sample(blur((cv2.dilate(z, five) - cv2.erode(z, five) > 0.014).astype(np.float32), 1.5), px)[:, 0]
    return np.where(ok, np.clip((facing - 0.12) / 0.6, 0, 1) * np.clip(1 - 2 * step, 0, 1), 0)


def sources(folder: Path) -> list[dict]:
    """What there is of this person, best first. `say` is how much a picture counts against others that see a place as well."""
    root, out = folder.parent, []
    parts = json.loads((folder / "master/second/index.json").read_text())["parts"] if (folder / "master/second/index.json").is_file() else {}
    for part, e in parts.items():
        if not part.startswith(("face", "neck")):
            continue
        view = Path(e["from"]).stem if "/views/" in e["from"] else None
        say = 1.5 if part == "face" else 1.2 if part == "neck" else 1.0 if view in ("west", "east") else 0.7
        out.append({"name": part, "file": root / e["file"], "box": e["box"], "view": view, "from": e["from"], "say": say, "marks": part in ("face", "neck", "face_west", "face_east"), "laid": bool(e.get("laid_on")), "hair": True, "points": view is None and part.startswith("face")})
    bald = json.loads((folder / "head/index.json").read_text())["bald"] if (folder / "head/index.json").is_file() else {}
    for view, e in bald.items():
        l, t, s = e["box"][:3]
        out.append({"name": f"bald_{view}", "file": root / e["file"], "box": [l, t, l + s, t + s], "view": view, "say": 0.35, "marks": False, "hair": False})
    return out


def resting(ws: Path, tag: str, skin, fine) -> np.ndarray:
    """How the face in the portrait differs from the sculpt, in metres at every fine point: the little mix of movements that `rest_pose.py` found. Zero if it has not run."""
    from .expressions import HOME, KEEP

    about = next((f for f in sorted(HOME.glob("*/face.json")) if json.loads(f.read_text()).get("source") == f"{ws.name}/{tag}" and f.with_name("rest.json").is_file()), None)
    if about is None or not (HOME / "space.json").is_file():
        return np.zeros((fine.P.shape[0], 3))
    mix, all_ = json.loads(about.with_name("rest.json").read_text())["shapes"], json.loads((HOME / "space.json").read_text())
    e = all_["arrays"]["shapes"]
    table = np.frombuffer((HOME / "space.bin").read_bytes(), e["type"], int(np.prod(e["shape"])), e["at"]).reshape(e["shape"])
    amount = sum(w * table[all_["shapes"].index(k)].sum(0) for k, w in mix.items() if k in all_["shapes"])
    return fine.P @ np.tensordot(amount, skin.adapter.expression_basis[KEEP][:, skin.index], 1).astype(np.float64)


class Places:
    """Where every point of the fine skin lies in a picture (0 to 1 across its box), and how well it is seen there."""

    def __init__(self, ws: Path, tag: str, skin, fine, x: np.ndarray) -> None:
        from .fit import State
        from .model import load_views

        self.ws, self.skin, self.fine, self.x, self.st = ws, skin, fine, x, State.load(ws / tag / "surface.npz")
        self.views = {v.name: (k, v) for k, v in enumerate(load_views(ws, 1248))}
        bends = ws / tag / "refined_rest.json"
        self.bends = json.loads(bends.read_text()) if bends.is_file() else {}
        self.kept: dict = {}
        self.rest = resting(ws, tag, skin, fine)
        from ..sparse_multires import compute_vertex_normals

        self.still, self.head = compute_vertex_normals(x, fine.tris), np.clip(fine.P @ np.asarray(skin.groups["head"], float), 0, 1) > 0.5
        self.turn = np.eye(3)  # how the head is turned in the last picture asked for: from the resting body to right, up and towards the camera

    def _turned(self, n: np.ndarray, right, up, toward) -> None:
        a, b = self.still[self.head], n[self.head] @ np.stack([right, up, toward], 1)
        u, _, v = np.linalg.svd(b.T @ a)
        self.turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v

    def view(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """In pixels of the full-length photograph."""
        from ..sparse_multires import compute_vertex_normals
        from .detail import pose_fine
        from .fit import _freeze, camera, through_lens

        if name not in self.kept:
            k, v = self.views[name]
            cam = _freeze(camera(self.st, v, k))
            y = pose_fine(self.skin, self.fine, self.st, self.x, k)
            n = compute_vertex_normals(y, self.fine.tris)
            px, seen = visible(through_lens(y, cam, v, float(self.st.lens)), n, self.fine.tris, cam, v.width, v.height)
            tall = Image.open(self.ws / "views" / f"{name}.png").size[1]
            self._turned(n, *cam[:3])
            self.kept = {name: ((px + 0.5) * tall / v.height, seen, self.turn)}
        self.turn = self.kept[name][2]
        return self.kept[name][:2]

    def of(self, e: dict) -> tuple[np.ndarray, np.ndarray]:
        l, t, r, b = e["box"]
        if e["view"]:
            px, seen = self.view(e["view"])
            at = (px - [l, t]) / [r - l, b - t]
            bend = self.bends.get(f"head_{e['view']}", {}).get("bend")
            if bend and not e["hair"]:  # the refine step has found out how this very picture is bent
                g = np.array(bend, np.float32)
                g = g.reshape(2, -1, round(g.shape[1] ** 0.5))
                wide = (r - l) / (self.wide_of(e["view"]))
                grid = [cv2.resize(c, (512, 512), interpolation=cv2.INTER_CUBIC) for c in g]
                q = np.clip(at * 511, 0, 511).astype(np.float32)
                at = at + np.stack([_remap(c, q) for c in grid], 1) / wide
            return at, seen
        from .skin_origin import stand

        whole = self.ws / "match" / Path(e["from"]).parent.name
        if not (whole / "camera.json").is_file():  # a head and shoulders picture: nothing but the face says where the camera stood
            px, seen = self.by_face(e["file"].parents[3] / e["from"])
            return (px + 0.5 - [l, t]) / [r - l, b - t], seen
        s = stand(self.skin, self.fine, self.x, whole)
        self._turned(s.normal, *np.eye(3))
        size = Image.open(e["file"].parents[3] / e["from"]).size
        facing = np.clip((s.normal[:, 2] - 0.12) / 0.6, 0, 1)
        at, seen = (s.spot * size[1] - [l, t]) / [r - l, b - t], np.where(s.trust > 0, facing, 0)
        if e.get("points"):  # the pose of the whole body puts a mouth one or two millimetres off; the face's own points are ten times as many. Away from the face the pose holds
            px, own = self.by_face(e["file"], shape=self.rest)
            k = self.near_face()
            wide = Image.open(e["file"]).size
            at, seen = at + k[:, None] * ((px + 0.5) / wide - at), np.where(k > 0.5, own, seen)
        return at, seen

    def near_face(self, far: float = 0.025) -> np.ndarray:
        """1 on the face with its ears, 0 from `far` metres beyond it."""
        from scipy.spatial import cKDTree

        g = self.skin.groups
        face = self.fine.P @ np.clip(sum(np.asarray(g[k], float) for k in ("hockey_mask", "ears", "chin_region")), 0, 1) > 0.5
        d, _ = cKDTree(self.x[face][::3]).query(self.x[self.head | (self.x[:, 1] > self.x[face, 1].min() - 0.1)])
        out = np.zeros(len(self.x))
        t = np.clip(1 - d / far, 0, 1)
        out[self.head | (self.x[:, 1] > self.x[face, 1].min() - 0.1)] = t * t * (3 - 2 * t)
        return out

    def by_face(self, picture: Path, high: int = 1600, shape: np.ndarray | float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """The resting head and neck in a portrait, through the camera that puts its face points where the picture has them. In pixels of the picture.
        shape: what to add to the sculpt to have the face as it rests in this picture."""
        from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth
        from .portrait import face_points, solve

        rgb = np.asarray(Image.open(picture).convert("RGB"))
        kept, of = self.ws / f"match/{picture.stem}.json", [picture.name, *rgb.shape[:2], round(float(np.abs(self.x).sum()), 4)]
        if kept.is_file() and (c := json.loads(kept.read_text()))["of"] == of:  # finding the points needs detectors that a rented machine may not have
            pass
        else:
            at, uv, sigma = face_points(rgb, self.skin)
            c = solve(self.x[at], uv, sigma, (rgb.shape[1], rgb.shape[0])) | {"of": of}
            kept.parent.mkdir(exist_ok=True)
            kept.write_text(json.dumps(c, indent=1))
        right, up, back, spot = (np.array(c[k]) for k in ("right", "up", "back", "position"))
        k, tall = high / rgb.shape[0], high
        cam = CameraModel(cam_pos=spot, right=right, up=up, fwd=-back, width=round(rgb.shape[1] * k), height=tall, camera_mode="pinhole", fx=tall / 2 / np.tan(np.radians(c["fov_y_deg"] / 2)), cx=rgb.shape[1] * k / 2, cy=tall / 2)
        x = self.x + shape
        _, z = rasterize_triangle_id_and_depth(x, self.fine.tris, cam)
        px, zc = cam.project(x)
        to = spot - x
        self._turned(self.still, right, up, back)
        self.by_face_mm = c["face_mm"]
        return px / k, _in_sight(px, zc, z, (self.still * to).sum(1) / np.linalg.norm(to, axis=1))

    def wide_of(self, view: str) -> float:
        """Pixels of the full-length photograph to a millimetre."""
        from .fit import _freeze, camera

        k, v = self.views[view]
        return _freeze(camera(self.st, v, k))[3] * Image.open(self.ws / "views" / f"{view}.png").size[1] / v.height / 1000


# ---------------------------------------------------------------- one picture, laid flat
def read_picture(e: dict) -> tuple[np.ndarray, Path | None]:
    p = e["file"].with_name(e["file"].stem + "_pigment.png")
    return np.asarray(Image.open(e["file"]).convert("RGB")), p if e["hair"] and p.is_file() else None


def as_seen(rgb: np.ndarray, lost: np.ndarray, px: float) -> np.ndarray:
    """What each freckle takes from this picture, read off the freckle itself.

    `lost` says it by density, with one table for all of them. That makes the large ones too dark and the small ones too faint. Here the dip of every freckle
    against the clear skin round it is compared with what `lost` says, colour by colour. Pores are dips as well, so a small faint one moves less far from the table.
    px: pixels to a millimetre.
    """
    from .skin import to_linear

    h, w = rgb.shape[:2]
    k = max(1.0, px / 9)
    size, at = (round(w / k), round(h / k)), px / k
    small = cv2.resize(lost.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    lit = np.log(np.maximum(to_linear(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32)), 2e-3)).astype(np.float32)
    clear = (small[..., 2] < 0.01).astype(np.float32)
    beside = blur(clear, 1.5 * at)
    dip = blur(lit * clear[..., None], 1.5 * at) / np.maximum(beside, 0.05)[..., None] - lit
    n, lab = cv2.connectedComponents((small[..., 2] > 0.03).astype(np.uint8), connectivity=8)
    if n < 2:
        return lost
    lab, on, scale = lab.ravel(), lab.ravel() > 0, np.ones((n, 3), np.float32)
    for c in range(3):
        d, l = dip[..., c].ravel(), small[..., c].ravel()
        noise = float(np.median(np.abs(dip[..., c][clear > 0]))) * 1.5
        doubt = (noise / 0.3) ** 2 * (0.2 * at) ** 2  # as much as a pore of 0.2 mm may add to a dip, against how far freckles stray from the table
        both, own = np.bincount(lab[on], d[on] * l[on], n), np.bincount(lab[on], l[on] ** 2, n)
        scale[:, c] = np.clip((both + doubt) / (own + doubt), 0.4, 1.7)
    scale = np.clip(scale, 0.75 * scale[:, 2:], 1.33 * scale[:, 2:])  # one freckle has one colour
    scale[0] = 1
    _, near = cv2.distanceTransformWithLabels((lab.reshape(size[::-1]) == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of = np.zeros(near.max() + 1, np.int32)
    of[near.ravel()[on]] = lab[on]
    return lost * cv2.resize(scale[of[near]], (w, h), interpolation=cv2.INTER_NEAREST)


def pull(im: np.ndarray, at: np.ndarray, sigma: float) -> np.ndarray:
    """Values of a picture at places given as 0 to 1 across it, averaged over what one texel covers."""
    h, w = im.shape[:2]
    im = blur(im, sigma)
    n = 30000
    pad = -len(at) % n
    g = np.vstack([at * [w, h] - 0.5, np.zeros((pad, 2))]).astype(np.float32).reshape(-1, n, 2)
    out = cv2.remap(im, g, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, *im.shape[2:])[: len(at)]


def straight(ref: np.ndarray, known: np.ndarray, one: np.ndarray, sure: np.ndarray, mm: float) -> tuple[np.ndarray, str]:
    """How far, in texels, a flat picture lies beside the reference at each place.

    Small squares of the picture are looked for in the reference. Only squares with a clear form in them (the edge of a lip, a crease, the rim of an ear)
    that are found without doubt decide; those that disagree with their neighbours are dropped, and between them the shift is smooth.
    """
    forms = lambda a, w: np.clip(blur(a, 0.4 / mm) - even(a, w, 3 / mm), -0.35, 0.35) * np.clip(w * 2, 0, 1)
    a, b0 = forms(ref, known).astype(np.float32), forms(one, sure).astype(np.float32)
    both, (tall, wide_) = np.minimum(known, sure), ref.shape
    flow = np.zeros((tall, wide_, 2), np.float32)
    yy, xx = np.mgrid[:tall, :wide_].astype(np.float32)
    # Unlike forms count nothing: where they lie apart they say so by their likeness alone.
    agree = lambda b: float((a * b * both).sum() / np.sqrt((a * a * both).sum() * (b * b * both).sum() + 1e-9))
    first, used = agree(b0), 0
    for patch, far, wide in ((9.0, 6.0, 16.0), (6.0, 2.5, 10.0), (5.0, 1.5, 7.0)):
        b = cv2.remap(b0, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
        h, f, step = round(patch / mm / 2), round(far / mm), max(2, round(3.0 / mm))
        at, move, trust = [], [], []
        for y in range(h + f, tall - h - f, step):
            for x in range(h + f, wide_ - h - f, step):
                if both[y, x] < 0.5 or both[y - h : y + h + 1 : h, x - h : x + h + 1 : h].min() < 0.2:
                    continue
                t = a[y - h : y + h + 1, x - h : x + h + 1]
                if t.std() < 0.035:
                    continue
                m = cv2.matchTemplate(b[y - h - f : y + h + f + 1, x - h - f : x + h + f + 1], t, cv2.TM_CCOEFF_NORMED)
                _, top, _, (u, v) = cv2.minMaxLoc(m)
                m2 = m.copy()
                q = max(1, round(1.2 / mm))
                m2[max(0, v - q) : v + q + 1, max(0, u - q) : u + q + 1] = -1
                if top > 0.55 and top - m2.max() > 0.04 and 0 < u < 2 * f and 0 < v < 2 * f:
                    at.append((x, y)), move.append((u - f, v - f)), trust.append((top - 0.5) * t.std())
        if len(at) < 6:
            break
        at, move, trust = np.array(at, float), np.array(move, float), np.array(trust, float)
        d2 = ((at[:, None] - at[None]) ** 2).sum(2) * mm**2
        if not used:  # Pores of two pictures look alike here and there by chance. Then each square says something else than those round it.
            near_ = np.argsort(d2, 1)[:, 1:9]
            one_mind = float((np.linalg.norm(move - np.median(move[near_], 1), axis=1) * mm < 1.2).mean())
            if one_mind < 0.25:
                return np.zeros((tall, wide_, 2), np.float32), f"left where it was: only {100 * one_mind:.0f}% of its squares agree with their neighbours"
        for _ in range(3):  # a square that says something else than those round it is dropped
            w = np.exp(-d2 / (2 * 12.0**2)) * trust
            np.fill_diagonal(w, 0)
            mean = (w[..., None] * move).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None]
            off = np.linalg.norm(move - mean, axis=1) * mm
            trust = trust * (off < max(0.6, 2.0 * np.median(off)))
        dots = np.zeros((tall, wide_, 3), np.float32)
        np.add.at(dots, (at[:, 1].astype(int), at[:, 0].astype(int)), np.column_stack([move * trust[:, None], trust]))
        s = wide / mm / 8
        small = cv2.resize(dots, (wide_ // 8, tall // 8), interpolation=cv2.INTER_AREA) * 64
        near, wider = cv2.GaussianBlur(small, (0, 0), s), cv2.GaussianBlur(small, (0, 0), 4 * s)
        base = wider[..., :2] / np.maximum(wider[..., 2:], 1e-9)
        hold = 0.15 * np.percentile(near[..., 2], 99)
        got = (near[..., :2] + hold * base) / (near[..., 2:] + hold)
        flow, used = flow + cv2.resize(got.astype(np.float32), (wide_, tall), interpolation=cv2.INTER_CUBIC), int((trust > 0).sum())
    b = cv2.remap(b0, xx + flow[..., 0], yy + flow[..., 1], cv2.INTER_LINEAR)
    if agree(b) < max(0.15, first):  # two pictures with nothing in common still find a few squares alike, and end near 0.1
        return np.zeros_like(flow), f"left where it was: likeness of the forms {first:.2f}, {agree(b):.2f} when pulled"
    go = np.linalg.norm(flow, axis=2)[both > 0.5] * mm
    return flow, f"moved {np.median(go):.2f} mm (nine in ten under {np.percentile(go, 90):.2f}) by {used} squares, likeness of the forms {first:.2f} -> {agree(b):.2f}"


def over(e: dict, rgb: np.ndarray, on: np.ndarray, bald: dict, mm: float) -> tuple[np.ndarray, str]:
    """Where in this picture the head of the bald one from the same camera lies: its places (0 to 1), moved to this picture's frame and by what differs."""
    from .skin import to_linear

    l, t, r, b = e["box"]
    bl, bt, br, bb = bald["box"]
    s = mm / 0.25
    w, h = round(rgb.shape[1] * s), round(rgb.shape[0] * s)
    light = lambda im: np.log(np.maximum(to_linear(im.astype(np.float32)) @ Y, 0.02)).astype(np.float32)
    gx, gy = np.meshgrid((np.arange(w, dtype=np.float32) + 0.5) / w, (np.arange(h, dtype=np.float32) + 0.5) / h)
    B = bald["rgb"]
    mx, my = (((l + gx * (r - l)) - bl) / (br - bl) * B.shape[1] - 0.5).astype(np.float32), (((t + gy * (b - t)) - bt) / (bb - bt) * B.shape[0] - 0.5).astype(np.float32)
    k = 0.4 * 0.25 / bald["mm"]
    there = cv2.remap(blur(B.astype(np.float32), k), mx, my, cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    body = cv2.erode((there.min(2) < 245).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    flow, told = straight(light(there), body, light(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)), cv2.resize(on.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA), 0.25)
    at = (bald["place"] * [br - bl, bb - bt] + [bl - l, bt - t]) / [r - l, b - t]
    q = np.clip(at * [w, h] - 0.5, 0, [w - 1, h - 1])
    return at + _remap(flow, q) / [w, h], told


def unlit(rgb: np.ndarray, at: np.ndarray, seen: np.ndarray, plain: np.ndarray, known: np.ndarray, reach: np.ndarray, ways: np.ndarray, mm: float) -> tuple[np.ndarray, str]:
    """The light a picture has at every coarse point of the head, in log, per colour."""
    from .skin import Camera, light_in, to_linear

    pic = Camera.load().develop(to_linear(np.clip(pull(rgb.astype(np.float32), at, 1.2 / mm), 0, 255).astype(np.float64)))
    return light_in(pic, known, seen * plain, reach, ways)


# ---------------------------------------------------------------- the map
def lay(ws: Path, tag: str, pictures: Path, size: int, say) -> tuple[Flat, list[dict], str]:
    """Every picture of this person on the flat head: where each texel lies in it, how well it is seen there, and the light it has there."""
    from ..sparse_multires import compute_vertex_normals
    from .detail import Fine
    from .marks import skin_of
    from .model import Skin
    from .skin import Camera, light_reaching, marks_in, spread_ways, to_linear, without_marks
    from .texture import fine_uv

    folder, skin, cam = ws / tag, Skin(), Camera.load()
    file = next(f for f in ("detail_rest.npy", "ears_rest.npy", "refined_rest.npy") if (folder / f).is_file())
    fine, x = Fine(skin), np.load(folder / file).astype(np.float64)
    flat = Flat(skin, fine, x, size)
    say(f"{file}: {len(flat.rc) / size**2:.2f} of the window is skin, {flat.mm:.3f} mm a texel")
    # Shape and shade of the head, the same for every picture.
    m0, n = len(skin.index), compute_vertex_normals(x, fine.tris)
    middle = x[:m0][np.asarray(skin.groups["head"]) > 0.5].mean(0)
    near = np.linalg.norm(x[:m0] - middle, axis=1) < 0.30
    tri = skin.tris[near[skin.tris].all(1)]
    v = np.unique(tri)
    again = np.zeros(m0, int)
    again[v] = np.arange(len(v))
    ways = spread_ways(160)
    reach = light_reaching(x[v], n[v], again[tri], middle, 0.62, ways)
    g = lambda *names: np.clip(sum(np.asarray(skin.groups[k], float) for k in names), 0, 1)[v]
    plain = (1 - g("upper_lip", "lower_lip")) * (1 - g("left_orbital_region", "right_orbital_region")) * (1 - g("left_brow_region", "right_brow_region"))
    old = next(p for p in [folder / "actor/albedo.png", *sorted(ws.glob("v*/actor/albedo.png"), reverse=True)] if p.is_file())
    uv = np.zeros((len(x), 2))
    uv[fine.quads] = fine_uv(skin, fine)
    known = np.asarray(Image.open(old).convert("RGB")).astype(np.float32)
    known = cam.develop(to_linear(np.clip(pull(known, np.stack([uv[v, 0], 1 - uv[v, 1]], 1), 6.0), 0, 255).astype(np.float64)))
    say(f"shade on the head worked out, colours to begin with from {old.parent.parent.name}")
    true = np.load(ws / "maps/delight.npz") if (ws / "maps/delight.npz").is_file() else {}
    where, layers = Places(ws, tag, skin, fine, x), []
    for e in sorted(sources(pictures), key=lambda e: e["hair"]):  # the bald head first: the others are pulled straight by it
        at, seen = where.of(e)
        first = at  # where the camera has each place, before the picture is pulled straight
        rgb, spots = read_picture(e)
        whole_ = rgb if spots else None
        partner = next((o for o in layers if not o["hair"] and o["view"] == e["view"]), None) if e["hair"] and e["view"] else None
        h, w = rgb.shape[:2]
        some = flat.points[seen[flat.points] > 0.4][:2000]
        apart, far = np.linalg.norm(np.diff(x[some], axis=0), axis=1) * 1000, np.linalg.norm(np.diff(at[some], axis=0) * [w, h], axis=1)
        mm = float(np.median(apart / np.maximum(far, 1e-6)))
        on, told = skin_of(rgb, mm) if e["hair"] else (rgb.min(2) < 250), ""
        if partner:
            at, told = over(e, rgb, on, partner, mm)
            like = re.findall(r"likeness of the forms (?:-?[\d.]+ -> )?(-?[\d.]+)", told)
            if like and float(like[0]) < LIKE:
                say(f"{e['name']}: LEFT OUT, it does not lie on the sculpt: {told}")
                continue
            told = f"over the bald head {told}; "
        inside = ((at > 0.004) & (at < 0.996)).all(1)
        rim = cv2.distanceTransform(on.astype(np.uint8), cv2.DIST_L2, 5) * mm
        rim = pull(np.clip((rim - (2.0 if e["hair"] else 0.5)) / (6.0 if e["hair"] else 1.5), 0, 1).astype(np.float32), at, 0)
        seen, lost = np.where(inside, seen * np.clip(rim, 0, 1), 0), None
        if spots:
            lost = as_seen(rgb, marks_in(rgb, spots, 1 / mm)[0], 1 / mm)
            rgb, lost = without_marks(rgb, lost), lost[..., 2].copy()
        light, lit = unlit(rgb, at[v], seen[v], plain, known, reach, ways, mm)
        whole = np.zeros((m0, 3))
        whole[v] = light
        own = without_light(true, e["name"], lost, mm, (h, w)) if f"{e['name']}_albedo" in true else None
        # A close picture is sharp where it was meant to be, on the face. The neck behind it is soft, and another picture may show that better.
        layers.append(e | {"whole": whole_, "sharp": flat.lerp(0.2 + 0.8 * where.near_face()) if e.get("points") else 1.0, "at": flat.lerp(at), "seen": flat.lerp(seen), "spots_at": flat.lerp(first), "rgb": rgb, "lost": lost, "mm": mm, "light": (fine.P @ whole).astype(np.float32), "own": own, "turn": where.turn, "place": at if not e["hair"] else None})
        say(f"{e['name']}: {mm:.3f} mm a pixel, sees {100 * (layers[-1]['seen'] > 0.3).mean():.0f}% of the head; {told}{lit}")
    for e in layers:
        e.pop("place")
    flat.normal, flat.place = flat.lerp(n), flat.lerp((x - x.mean(0)) * 1000)
    flat.face = np.clip(fine.P @ np.clip(sum(np.asarray(skin.groups[k], float) for k in ("hockey_mask", "ears", "chin_region", "left_parotid_region", "right_parotid_region")), 0, 1), 0, 1)
    flat.ear = flat.lerp(np.clip(fine.P @ np.asarray(skin.groups["ears"], float), 0, 1))
    flat.brow = flat.lerp(np.clip(fine.P @ sum(np.asarray(skin.groups[k], float) for k in ("left_brow_region", "right_brow_region")), 0, 1))
    from .skin_marks import grooves

    flat.groove = grooves(folder, size)[flat.rc[:, 0], flat.rc[:, 1]]
    forms = np.clip(sum(np.asarray(skin.groups[k], float) for k in ("upper_lip", "lower_lip", "left_orbital_region", "right_orbital_region", "left_brow_region", "right_brow_region", "ears")), 0, 1)
    flat.plain = flat.lerp(1 - np.clip(fine.P @ forms, 0, 1))
    return flat, layers, file


def without_light(true, name: str, lost: np.ndarray | None, mm: float, size: tuple[int, int]) -> dict:
    """The skin's own colour in one picture, from `delight.py`: log light of the scene with the freckles out, and how far to believe it at each place."""
    from .skin import Camera, to_linear

    a, mask, H = true[f"{name}_albedo"].astype(np.float32) / 257, true[f"{name}_mask"], true[f"{name}_H"]
    n = len(a)
    k = mm / np.sqrt(abs(np.linalg.det(H[:2, :2]))) * len(mask) / n  # mm to a pixel of it
    a = np.log(np.maximum(Camera.load().develop(to_linear(np.clip(a, 0, 255))), 1e-4)).astype(np.float32)
    on = half(mask.astype(np.float32), n)
    ground = even(a, (on > 0.99).astype(np.float32), 3 / k)  # black outside the face must not bleed in
    a = np.where((on > 0.99)[..., None], a, ground)
    if lost is not None:  # it kept the freckles, a little softer than the picture has them
        at = np.diag([n / len(mask), n / len(mask), 1.0]) @ H
        spots = cv2.warpPerspective(blur(lost.astype(np.float32), 0.5 * k / mm), at, (n, n), flags=cv2.INTER_LINEAR) * (on > 0.5)
        above = lambda v: v - even(v, on, 1.5 / k)
        d, near = above(spots), (cv2.dilate((spots > 0.05).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (on > 0.9)
        if near.sum() > 500:
            share = [-float((above(a[..., c])[near] * d[near]).sum() / (d[near] ** 2).sum()) for c in range(3)]
            a = a + spots[..., None] * np.clip(share, 0, 2.5)
    inside = cv2.distanceTransform((on > 0.5).astype(np.uint8), cv2.DIST_L2, 5) * k
    return {"log": a, "sure": np.clip((inside - 3.0) / 8.0, 0, 1), "H": H, "size": len(mask), "mm": k}


def own_colour(flat: Flat, e: dict) -> tuple[np.ndarray, np.ndarray]:
    """What `without_light` found, at every texel, and how far to believe it."""
    o, (h, w) = e["own"], e["rgb"].shape[:2]
    q = (cv2.perspectiveTransform((e["at"] * [w, h] - 0.5)[None].astype(np.float32), o["H"].astype(np.float32))[0] + 0.5) / o["size"]
    inside = ((q > 0.002) & (q < 0.998)).all(1)
    return pull(o["log"], q, max(0.35, 0.45 * flat.mm / o["mm"])), pull(o["sure"], q, 0) * inside


def broad_shape(flat: Flat, e: dict, step: int = 4) -> dict:
    """The sculpt as one picture sees it, for whoever wants to read shading in that picture: which way the skin faces (right, up, towards the camera) at
    every `step`-th pixel, and how well it is seen there."""
    h, w = (n // step for n in e["rgb"].shape[:2])
    on = e["seen"] > 0.01
    q, n, s = np.floor(e["at"][on] * [w, h]).astype(int), flat.normal[on] @ e["turn"].T.astype(np.float32), e["seen"][on]
    inside = ((q >= 0) & (q < [w, h])).all(1)
    at = q[inside, 1] * w + q[inside, 0]
    put = lambda v: np.bincount(at, v, h * w).reshape(h, w).astype(np.float32)
    many = put(np.ones(inside.sum()))
    n = np.dstack([put(s[inside] * n[inside, k]) for k in range(3)])
    n, seen = blur(n, 1.5), blur(put(s[inside]), 1.5) / np.maximum(blur(many, 1.5), 1e-3) * (cv2.morphologyEx((many > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)) > 0)
    return {"normal": (n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)).astype(np.float16), "seen": seen.astype(np.float16), "mm": e["mm"]}


def colour_of(flat: Flat, e: dict) -> np.ndarray:
    """Log light of the scene at every texel, as this picture shows it without its freckles, its own light taken out."""
    return seen_in(flat, e, e["rgb"], np.arange(len(e["at"]))) - flat.lerp(e["light"]).astype(np.float32)


def seen_in(flat: Flat, e: dict, rgb: np.ndarray, some: np.ndarray) -> np.ndarray:
    """Log light of the scene in one picture at some of the texels."""
    from .skin import Camera, to_linear

    c = pull(rgb.astype(np.float32), e["at"][some], max(0.4, 0.45 * flat.mm / e["mm"]))
    return np.log(np.maximum(Camera.load().develop(to_linear(np.clip(c, 0, 255))), 1e-4)).astype(np.float32)


def freckles_of(flat: Flat, e: dict) -> np.ndarray:
    """What the freckles take from this picture, log red, green and blue at every texel: the picture as it is against the picture without them. The shade of a groove is none (skin_marks.py)."""
    out = np.zeros((len(e["at"]), 3), np.float32)
    if e.get("whole") is not None:
        some = np.flatnonzero((e["seen"] > 0.02) & (pull(e["lost"], e["at"], 0.6) > 0.004))
        out[some] = (seen_in(flat, e, e["whole"], some) - seen_in(flat, e, e["rgb"], some)) * (1 - flat.groove[some])[:, None]
    return out


def settle(flat: Flat, layers: list[dict], say) -> None:
    """Pull the pictures with hair straight by the bald ones, and leave out what in them is hair or shine rather than skin."""
    size, k = flat.size, max(1, round(0.4 / flat.mm))
    MID = size // k
    fine_mm, mid = flat.mm * k, lambda a: half(flat.grid(a), MID)
    tone = lambda c: np.dstack([c[..., 0] - c[..., 1], c[..., 1] - c[..., 2]])
    disk = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(mm / fine_mm)) + 1,) * 2)
    back = lambda im: cv2.resize(im, (size, size), interpolation=cv2.INTER_LINEAR)[flat.rc[:, 0], flat.rc[:, 1]]
    total, weight = np.zeros((MID, MID, 3), np.float32), np.zeros((MID, MID), np.float32)
    for e in layers:
        if e["hair"]:
            continue
        w, c = mid(e["seen"] ** 2), mid(colour_of(flat, e))
        both = (w > 0.1) & (weight > 0.1)
        shift = np.median((c - total / np.maximum(weight, 1e-6)[..., None])[both], 0) if both.sum() > 100 else 0.0
        total, weight = total + w[..., None] * (c - shift), weight + w
    for e in layers:  # a close picture of the face lies where its own face points put it: what is pulled straight later is pulled to it as well
        if e.get("points"):
            w, c = mid(e["seen"] ** 2), mid(colour_of(flat, e))
            both = (w > 0.1) & (weight > 0.1)
            shift = np.median((c - total / np.maximum(weight, 1e-6)[..., None])[both], 0) if both.sum() > 100 else 0.0
            total, weight = total + 4 * w[..., None] * (c - shift), weight + 4 * w
    ref, sure = total / np.maximum(weight, 1e-6)[..., None], np.clip(weight / 0.2, 0, 1)
    skin_tone, on = tone(even(ref, sure, 1.5 / fine_mm)), flat.grid(np.ones(len(flat.rc), np.float32))
    for e in layers:
        told = ""
        if e["hair"] and not e["view"] and not e.get("points"):
            flow, told = straight(ref @ Y, sure, mid(colour_of(flat, e) @ Y), mid(np.clip(e["seen"] / 0.3, 0, 1)), fine_mm)
            there = flat.rc[:, ::-1] + k * back(flow)
            im = flat.grid(e["at"])
            e["at"] = _remap(np.where(on[..., None] > 0, im, even(im, on, 2.0)), there)  # no jump at the border of the layout
            e["seen"] = _remap(flat.grid(e["seen"]), there)
        w, c = mid(np.clip(e["seen"] / 0.2, 0, 1)), mid(colour_of(flat, e))
        bad = np.zeros((MID, MID), np.float32)
        if e["hair"]:
            d = tone(even(c, w, 0.7 / fine_mm)) - skin_tone
            d = np.linalg.norm(d - np.median(d[(w > 0.5) & (sure > 0.5)], 0), axis=2) * (sure > 0.3)
            bad = cv2.dilate((d > 0.24).astype(np.uint8), disk(2.0)).astype(np.float32)
            bad = np.maximum(bad, cv2.dilate((threads((c @ Y).astype(np.float32), w, fine_mm) > 0.055).astype(np.uint8), disk(0.6)).astype(np.float32))
        # Shine: brighter than the skin round it, and paler.
        y = (c @ Y).astype(np.float32)
        up = blur(y, 0.4 / fine_mm) - even(y, w, 7 / fine_mm)
        shine = np.clip((up - 0.16) / 0.12, 0, 1) * (w > 0.1)
        bad = np.maximum(blur(bad, 0.5 / fine_mm), blur(cv2.dilate(shine, disk(0.5)), 0.5 / fine_mm))
        e["seen"] = e["seen"] * (1 - np.clip(back(bad), 0, 1))
        say(f"{e['name']}: {told + '; ' if told else ''}{100 * float((bad * w).sum() / max(w.sum(), 1)):.0f}% left out as hair or shine")


def pressed(broad: np.ndarray, clear: np.ndarray) -> np.ndarray:
    """The broad colour with what is left of shade pressed down, wherever no light-free colour was to be had. `clear`: how far a place had one.

    Under the jaw and in the folds of an ear a photograph is dark and red because little light gets there. Skin itself differs far less over a few
    centimetres, and more in hue than in brightness, so beside the face only that much is let through.
    """
    if (clear > 0.9).sum() < 500:
        return broad
    face = np.median(broad[clear > 0.9], 0)
    d = broad - face
    y = (d @ Y)[..., None]
    c = d - y
    size = np.linalg.norm(c, axis=2, keepdims=True) + 1e-6
    rest = face + 0.08 * np.tanh(0.5 * y / 0.08) + c / size * 0.16 * np.tanh(0.8 * size / 0.16)
    k = np.clip(clear, 0, 1)[..., None]
    return (k * broad + (1 - k) * rest).astype(np.float32)


def calm(flat: Flat, m: dict, say) -> None:
    """Skin that no picture shows well is quieter than what surrounds it, never louder.

    On neck, nape and scalp pictures of different light meet, and the light-free colour ends somewhere: steps of tint a few centimetres wide are left, which
    real skin does not have there. So its broad colour changes slowly and by little.
    """
    size, mm4 = flat.size, flat.mm * 4
    small, big = lambda a: half(a.astype(np.float32), size // 4), lambda a: cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR)
    on = m["on"].astype(np.float32)
    w = small(on)
    c4 = small(m["colour"] * on[..., None]) / np.maximum(w, 1e-3)[..., None]
    away = blur(np.clip(1 - small(flat.grid(flat.lerp(flat.face))), 0, 1), 6 / mm4)[..., None]
    low = [even(c4, w, r / mm4) for r in (BROAD_MM, 14.0, 45.0)]
    m["colour"] = m["colour"] + big(away * (low[2] + 0.45 * (low[1] - low[2]) - low[0])) * on[..., None]


def leaning(flat: Flat, light: np.ndarray, on: np.ndarray, size: int) -> np.ndarray:
    """How much the log light grows when the skin tips one unit towards the right of the map, and towards its top.

    `light` is the log light on the skin in one picture. How it changes with the way the skin faces is written with the nine slowest waves on a sphere.
    """
    waves = lambda n: np.stack([np.ones(len(n)), n[:, 0], n[:, 1], n[:, 2], n[:, 0] * n[:, 1], n[:, 1] * n[:, 2], n[:, 0] * n[:, 2], n[:, 0] ** 2 - n[:, 1] ** 2, 3 * n[:, 2] ** 2 - 1], 1)
    some = np.flatnonzero(on)
    if len(some) < 2000:
        return np.zeros((size, size, 2), np.float32)
    some = some[:: max(1, len(some) // 60000)]
    A, d = waves(flat.normal[some].astype(float)), light[some].astype(float)
    g = np.ones(len(some))
    for _ in range(6):
        c = np.linalg.solve((A * g[:, None]).T @ A + np.diag([1e-6, *[0.002 * g.sum()] * 3, *[0.02 * g.sum()] * 5]), (A * g[:, None]).T @ d)
        g = 1 / (1 + ((d - A @ c) / 0.15) ** 2)
    n, (right, top) = half(flat.grid(flat.normal), size).reshape(-1, 3), flat.ways(size)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    x, y, z = n.T
    grad = np.stack([c[1] + c[4] * y + c[6] * z + 2 * c[7] * x, c[2] + c[4] * x + c[5] * z - 2 * c[7] * y, c[3] + c[5] * y + c[6] * x + 6 * c[8] * z], 1)
    return np.stack([(grad * right).sum(1), (grad * top).sum(1)], 1).reshape(size, size, 2).astype(np.float32)


def agree(low: list[np.ndarray], weigh: list[np.ndarray], normal: np.ndarray, first: int, mm: float, say, names: list[str]) -> list[np.ndarray]:
    """What to add to the broad colour of each picture so that all of them show one skin.

    Every picture was exposed for itself, and its light has a tint that changes a little with the way the skin faces. Those few numbers are found for
    all pictures together. Over some centimetres skin has much the same colour on the left as on the right, which holds the two sides together.
    """
    H = np.concatenate([np.ones((*normal.shape[:2], 1), np.float32), normal], 2)
    W = np.stack(weigh)
    add = [np.zeros_like(low[0]) for _ in low]
    for turn in range(14):
        A, w = sum(w_[..., None] * (l + a) for l, a, w_ in zip(low, add, W)), W.sum(0)
        A, sure = A / np.maximum(w, 1e-6)[..., None], np.clip(w / 0.05, 0, 1)
        T = even(A, sure, 6 / mm)
        far, k = even(np.concatenate([A * sure[..., None], sure[..., None]], 2), np.ones_like(sure), 25 / mm), np.s_[:, ::-1]
        both = (far + far[k])[..., :3] / np.maximum((far + far[k])[..., 3:], 1e-3)
        T = T + 0.5 * (both - far[..., :3] / np.maximum(far[..., 3:], 1e-3)) * (sure[..., None] > 0.3)
        for i, l in enumerate(low):
            on = np.flatnonzero((W[i] > 0.05) & (sure > 0.5))[::7]
            if len(on) < 50:
                continue
            h, d, g = H.reshape(-1, 4)[on].astype(float), (T - l).reshape(-1, 3)[on].astype(float), W[i].ravel()[on].astype(float)
            g0 = g
            for _ in range(5):
                P = np.linalg.solve((h * g[:, None]).T @ h + np.diag([1e-6, *[0.06 * g.sum()] * 3]), (h * g[:, None]).T @ d)
                g = g0 / (1 + (np.linalg.norm(d - h @ P, axis=1) / 0.12) ** 2)
            add[i] = (H @ P).astype(np.float32)
        shift = np.median((add[first])[W[first] > 0.3], 0)
        add = [a - shift for a in add]
    A = sum(w_[..., None] * (l + a) for l, a, w_ in zip(low, add, W)) / np.maximum(W.sum(0), 1e-6)[..., None]
    off = [float(np.median(np.linalg.norm(A - l - a, axis=2)[w_ > 0.1])) if (w_ > 0.1).any() else 0.0 for l, a, w_ in zip(low, add, W)]
    say("pictures brought to one light: " + ", ".join(f"{n} {float(np.median((a @ Y)[w_ > 0.1])) if (w_ > 0.1).any() else 0:+.2f} (left {o:.3f})" for n, a, w_, o in zip(names, add, W, off)))
    return add


def threads(y: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """How much darker than the skin on both sides a thin line through each place is, over 6 mm of its length."""
    y, n, best = y - even(y, w, 2 / mm), round(6 / mm) | 1, np.zeros(y.shape, np.float32)
    side = max(2.0, 0.9 / mm)
    for a in np.arange(12) * np.pi / 12:
        k = np.zeros((n, n), np.float32)
        c, d = n // 2, np.array([np.cos(a), np.sin(a)])
        cv2.line(k, *(tuple(int(round(v)) for v in c + s * d * c) for s in (-1, 1)), 1.0, 1)
        k /= k.sum()
        along = cv2.filter2D(y, -1, k)
        off = np.float32([[1, 0, -side * d[1]], [0, 1, side * d[0]]]), np.float32([[1, 0, side * d[1]], [0, 1, -side * d[0]]])
        beside = np.minimum(*(cv2.warpAffine(along, m, y.shape[::-1], borderMode=cv2.BORDER_REPLICATE) for m in off))
        best = np.maximum(best, beside - along)
    return best * (cv2.erode(w, np.ones((3, 3), np.uint8)) > 0.3)


class Grain:
    """How strong pores and fine lines are, picture by picture and size by size, and one skin made of them.

    Every picture was drawn for itself and has pores of its own. In one they are half as strong again as in the portrait a person starts from, in another half
    as strong, and where one picture takes over from another that shows as a line. So a picture that is rougher than the portrait is brought down to
    it. One that is softer stays as soft as it is: skin may never be rougher than its photograph. Only within a finger's breadth of a seam do both sides move
    towards each other. Each picture keeps its own pores where they are.
    """

    SIZES = (0.07, 0.18, 0.45)  # mm, the blur between one size of detail and the next
    NEAR = 8.0  # mm: over this distance strength counts as one
    MEET = 5.0  # mm: how far from a seam two pictures move towards each other
    MOST, LEAST = 1.6, 0.25
    COLOUR = (0.0, 0.0, 0.6, 1.0)  # how far a picture's colours are believed in each size of detail

    def __init__(self, mm: float, plain: np.ndarray) -> None:
        self.mm, self.mm4, self.plain = mm, mm * 4, plain  # plain: at a quarter of the size, skin without lips, lids, brows and ears. Their forms are no grain
        self.loud, self.first, self.peak, self.goal = {}, None, {}, {}

    def by_size(self, a: np.ndarray) -> list[np.ndarray]:
        out = []
        for r in self.SIZES:
            b = blur(a, r / self.mm)
            out.append(a - b)
            a = b
        return [*out, a]

    def strength(self, bands: list[np.ndarray], w: np.ndarray) -> list[np.ndarray]:
        """How strong each size of detail is round each place, at a quarter of the size. Where little is known near by, that of a wider surrounding."""
        reach = [(r / self.mm4, wide(w, r / self.mm4)) for r in (120.0, 50.0, 20.0, self.NEAR)]
        out = []
        for band in bands:
            a, got = half(np.abs(band @ Y), len(w)) * w, None
            for sigma, near in reach:
                here, k = wide(a, sigma) / np.maximum(near, 1e-4), np.clip(near / 0.2, 0, 1)
                got = here if got is None else k * here + (1 - k) * got
            out.append(got)
        return out

    def two(self, pic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Relief and pigment of a picture; both together are the picture. Light and shade are the same in all colours, brown and blood are not. The network that takes the light out knows the broad
        colour, but of a vessel or a freckle less than the picture. Finer than half a millimetre a picture keeps hardly any colour, and what light loses in a pore turns orange: that is relief."""
        from .skin import KINDS

        up = sum((1 - k) * b + k * np.repeat((b @ KINDS[0])[..., None] / np.float32(3**0.5), 3, 2) for k, b in zip(self.COLOUR, self.by_size(pic)))
        return up, pic - up

    def hear(self, name: str, parts: dict[str, np.ndarray], w: np.ndarray) -> None:
        """Take in how strong the relief and the colour of a picture are, where `w` says that it sees skin well. The first one is the portrait, the measure for all."""
        w, big = (w * self.plain).astype(np.float32), lambda v, a: cv2.resize(v, a.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        self.loud[name] = {}
        for kind, a in parts.items():
            bands = self.by_size(a)
            self.loud[name][kind] = told = self.strength(bands, w)
            if self.first is None:
                some = np.s_[::3, ::3]
                inside = big(w, a)[some] > 0.95
                over = [np.abs(b[some] @ Y) / np.maximum(big(t, a)[some], 1e-6) for b, t in zip(bands, told)]
                self.peak[kind] = [float(np.percentile(o[inside], 99.8)) if inside.any() else 8.0 for o in over]
        self.first = name if self.first is None else self.first

    def meet(self, share: dict[str, np.ndarray], there: np.ndarray) -> None:
        """What each place should have: the strength of the picture that owns it, at most that of the portrait, and in between where two pictures meet."""
        near, top = np.maximum(wide(there, self.MEET / self.mm4), 1e-3), self.loud[self.first]
        for kind in top:
            self.goal[kind] = []
            for b, most in enumerate(top[kind]):
                own = sum(share[n] * np.minimum(l[kind][b], most) for n, l in self.loud.items())
                self.goal[kind].append(wide((own * there).astype(np.float32), self.MEET / self.mm4) / near)

    def same(self, name: str, kind: str, a: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, list[float]]:
        """`a` as strong as it should be, and by how much each size was changed (the middle over the skin this picture shows)."""
        w, out, told = (w * self.plain).astype(np.float32), np.zeros_like(a), []
        big = lambda v: cv2.resize(v, a.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        for b, l, t, first, top in zip(self.by_size(a), self.loud[name][kind], self.goal[kind], self.loud[self.first][kind], self.peak[kind]):
            k = np.clip(t / np.maximum(l, 1e-6), self.LEAST, self.MOST).astype(np.float32)
            told.append(float(np.median(k[w > 0.5])) if (w > 0.5).any() else 1.0)
            b = b * big(k)[..., None]
            # Single glints and stray hairs may not stand out more than the portrait's strongest pores do.
            out += b * ((1 + (np.abs(b @ Y) / np.maximum(big(first) * top, 1e-6)) ** 4) ** -0.25)[..., None]
        return out, told


def join(flat: Flat, layers: list[dict], say) -> dict:
    """One map of all pictures: broad colour from all that see a place well, what is finer from one."""
    size, SMALL = flat.size, flat.size // 4
    mm4, small, big = flat.mm * 4, lambda a: half(flat.grid(a), SMALL), lambda a: cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR)
    clean, on = flat.lerp(flat.clean), flat.grid(np.ones(len(flat.rc), np.float32)) > 0
    there, ear = small(np.ones(len(flat.rc))), small(flat.ear)
    # Who owns a place. An ear has one owner: its folds must not be pieced together. And that is a bald head: the sculpt's ears were formed after it. With hair
    # the ear was drawn up to a centimetre further back, so round it the picture with hair shows ear where there is none.
    score, disk4 = [], lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r / mm4)) + 1,) * 2)
    bare = np.max([small(e["seen"] * clean) for e in layers if not e["hair"]] or [np.zeros((SMALL, SMALL), np.float32)], 0)
    not_there = blur(cv2.dilate((ear > 0.5).astype(np.uint8), disk4(10.0)).astype(np.float32), 2.0 / mm4) * np.clip(bare / 0.2, 0, 1)
    for e in layers:
        s = small(e["seen"] * clean * e.get("sharp", 1.0)) * e["say"]
        if e["hair"]:
            s = s * (1 - not_there)
        s = blur(s, 2.5 / mm4) * np.clip(s / 0.04, 0, 1)
        for part in (np.s_[:, : SMALL // 2], np.s_[:, SMALL // 2 :]):
            m = ear[part] > 0.5
            s[part] = np.where(m, s[part] * 0.1 + 0.9 * (s[part][m].mean() if m.any() else 0) * np.clip(s[part] / 0.06, 0, 1), s[part])
        score.append(s)
    score = np.stack(score)
    share = np.exp(np.clip((score - score.max(0)) * 40, -60, 0))
    share /= share.sum(0)
    share = np.stack([blur(s.astype(np.float32), 0.4 / mm4) for s in share])
    owner = np.where(score.max(0) > 0, score.argmax(0), 255).astype(np.uint8)
    fine_part, relief, first = np.zeros((size, size, 3), np.float32), np.zeros((size, size, 3), np.float32), next((i for i, e in enumerate(layers) if e["name"] == "face"), 0)
    slopes, given, shown = np.zeros((SMALL, SMALL, 2), np.float32), np.zeros((SMALL, SMALL), np.float32), np.zeros((size, size), np.float32)
    grain, kept, told = Grain(flat.mm, small(flat.plain) / np.maximum(there, 1e-3) * (there > 0.99)), [None] * len(layers), []

    def read(i: int) -> SimpleNamespace:
        """One picture: its broad colour, its light, and what is finer than the broad colour as relief and pigment."""
        e = layers[i]
        w = flat.grid(np.clip(e["seen"] / 0.15, 0, 1) * (clean > 0.5))
        cw = half(w, SMALL)
        photo, some = colour_of(flat, e), np.zeros((SMALL, SMALL, 1), np.float32)
        light, on_skin = flat.lerp(e["light"] @ Y), (e["seen"] > 0.3) & (clean > 0.5)
        pic = flat.grid(photo)
        low = even(half(pic * w[..., None], SMALL) / np.maximum(cw, 1e-3)[..., None], cw, BROAD_MM / mm4)
        pic -= big(low)  # what is finer than the broad colour: pigment, relief and shine together
        deep, tint = grain.two(pic)
        if e["own"] is not None:
            c, sure = own_colour(flat, e)
            at = (sure > 0.9) & (e["seen"] > 0.3)
            c += np.median((photo - c)[at], 0)
            on_skin &= at
            light = light + (photo - c) @ Y
            c, sure = flat.grid(c), flat.grid(sure)[..., None]
            # Outside the face it holds nothing, so only its own ground counts, and it fades out before its edge.
            ws, some = half(w * sure[..., 0], SMALL), half(sure[..., 0], SMALL)[..., None]
            low2 = even(half(np.where(sure > 0, c, 0) * (w[..., None] * sure), SMALL) / np.maximum(ws, 1e-3)[..., None], ws, BROAD_MM / mm4)
            low = low * (1 - some) + low2 * some
        well = small(np.clip((e["seen"] - (0.35 if i == first else 0.15)) / 0.3, 0, 1) * (clean > 0.5)) / np.maximum(there, 1e-3)
        return SimpleNamespace(w=w, cw=cw, low=low, some=some[..., 0], light=light, on_skin=on_skin, well=well, parts={"relief": deep, "colour": tint})

    order = [first, *(j for j in range(len(layers)) if j != first)]  # the portrait first: it is the measure for the others
    many = 8 if (os.cpu_count() or 1) > 32 else 1  # a rented machine reads the pictures side by side and keeps them all: four minutes in place of twelve

    def heard(i: int) -> SimpleNamespace | None:
        r = read(i)
        grain.hear(i, r.parts, r.well * (r.some > 0.95) if i == first and layers[i]["own"] is not None else r.well)
        return r if many > 1 else None

    def ready(i: int) -> tuple:
        r = known.pop(i) or read(i)
        r.whole, r.even = [np.abs(b @ Y) for b in grain.by_size(sum(r.parts.values()))], {k: grain.same(i, k, a, r.well)[0] for k, a in r.parts.items()}
        r.tips, r.freckles = leaning(flat, r.light, r.on_skin, SMALL), flat.grid(freckles_of(flat, layers[i]))
        return i, r

    pool, freckles = ThreadPoolExecutor(many), np.zeros((size, size, 3), np.float32)
    run = pool.map if many > 1 else map
    known = {first: heard(first)}  # the first one is the measure for the others
    known |= zip(order[1:], run(heard, order[1:]))
    grain.meet(dict(enumerate(share)), (there > 0.5).astype(np.float32))
    for i, r in run(ready, order):
        e, s = layers[i], share[i]
        mine = (big(s) * r.w)[..., None]
        shown += mine[..., 0]
        freckles += mine * r.freckles
        whole, after = r.whole, 0.0
        for kind, to in (("relief", relief), ("colour", fine_part)):
            part = r.even[kind]
            to += mine * part
            after = after + part
        own_skin = big((owner == i) * np.clip(r.well * grain.plain, 0, 1).astype(np.float32))
        if own_skin.sum() * flat.mm**2 > 50:
            told.append(f"{e['name']} " + "/".join(f"{float((np.abs(b @ Y) * own_skin).sum() / max((v * own_skin).sum(), 1e-9)):.2f}" for b, v in zip(grain.by_size(after), whole)))
        slopes += (s * r.cw)[..., None] * r.tips
        given += s * r.cw
        lit = np.clip(np.exp(1.5 * small(flat.lerp(e["light"] @ Y))), 0.02, 1.5)  # colour in deep shade is mostly a guess
        if e["own"] is not None:
            lit = np.maximum(lit, r.some) * (1 + 2 * r.some)
        inner = np.clip(cv2.distanceTransform(((r.cw > 0.3) | (there < 0.3)).astype(np.uint8), cv2.DIST_L2, 5) * mm4 / 12, 0, 1)  # comes in slowly from its edges
        kept[i] = (r.low, blur(small(e["seen"] ** 2) * lit, 4 / mm4) * inner**2 * (0.5 + 0.5 * e["say"]), r.some)
    say("as rough as in its own photograph, from fine to coarse, on the skin it owns: " + "; ".join(told))
    # Where two pictures share a place their pores do not lie on each other, so the mean of both would be quieter than either.
    louder = big(np.clip(1 / np.sqrt(np.maximum((share**2).sum(0), 1e-3)), 1, 1.42).astype(np.float32))[..., None]
    relief, fine_part = relief * louder, fine_part * louder
    fixed = agree([k[0] for k in kept], [k[1] for k in kept], small(flat.normal), first, mm4, say, [e["name"] for e in layers])
    light, weigh = np.stack([(kept[i][0] + fixed[i]) @ Y for i in range(len(layers))]), np.stack([k[1] for k in kept]) + 1e-9
    # Lips and lids have edges, and no two pictures have them at quite the same place. There the picture that owns the place says the colour alone.
    form = blur(cv2.dilate(np.clip(1 - small(flat.plain) / np.maximum(there, 1e-3) - ear, 0, 1) * (there > 0.3), disk4(BROAD_MM)), 1.5 / mm4)
    weigh = weigh * (1 - form) + share * weigh.sum(0) * form
    rank = np.argsort(light, 0)
    middle = np.take_along_axis(light, np.take_along_axis(rank, ((np.cumsum(np.take_along_axis(weigh, rank, 0), 0) / weigh.sum(0)) >= 0.5).argmax(0)[None], 0), 0)[0]
    middle = even(middle.astype(np.float32), np.clip(weigh.sum(0) / 0.02, 0, 1).astype(np.float32) + 1e-4, 3 / mm4)
    broad, count = np.zeros((SMALL, SMALL, 3), np.float32), np.zeros((SMALL, SMALL), np.float32)
    for i in range(len(layers)):  # shine and cast shadow belong to one camera, colour to all
        w = (weigh[i] * (0.03 + np.exp(-(((light[i] - middle) / 0.15) ** 2)))).astype(np.float32)
        broad += w[..., None] * (kept[i][0] + fixed[i])
        count += w
    broad = _fill(broad / np.maximum(count, 1e-6)[..., None], np.clip(count / 0.004, 0, 1))
    broad = pressed(broad, blur((np.stack([k[2] for k in kept]) * weigh).sum(0).astype(np.float32) / np.maximum(weigh.sum(0), 1e-6).astype(np.float32), 3 / mm4))
    # Lashes lie over the skin as thin dark lines; what they hide is not known.
    y = blur((fine_part @ Y).astype(np.float32), 0.05 / flat.mm)
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r / flat.mm)) + 1,) * 2)
    count_, label, stats, _ = cv2.connectedComponentsWithStats((cv2.morphologyEx(y, cv2.MORPH_CLOSE, disk(0.6)) - y > 0.17).astype(np.uint8), connectivity=8)
    long = np.hypot(stats[:, 2], stats[:, 3]) * flat.mm
    line = (long > 2.0) & (stats[:, 4] * flat.mm**2 < 0.45 * long)
    line[0] = False
    pale = (fine_part @ Y)[..., None]  # in deep folds almost no light was left to divide by, and the colour runs wild
    fine_part = np.clip(pale, -0.6, 0.4) + np.clip(fine_part - pale, -0.12, 0.12)
    strands = blur(cv2.dilate(line[label].astype(np.uint8), disk(0.25)).astype(np.float32), 0.1 / flat.mm)
    out = cv2.resize(broad, (size, size), interpolation=cv2.INTER_CUBIC) + (fine_part + freckles) * (1 - strands[..., None])
    # Freckles, once more as a map of their own: each whole, from the picture that owns its middle.
    lost, taken = np.zeros((size, size), np.float32), np.zeros((size, size), np.uint8)
    own = cv2.resize(_owner(score, [e["marks"] for e in layers]).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    for i, e in enumerate(layers):
        if not e["marks"] or e["lost"] is None:
            continue
        d = flat.grid(np.maximum(pull(e["lost"], e["spots_at"] if e.get("laid") else e["at"], max(0.4, 0.45 * flat.mm / e["mm"])), 0) * np.clip(e["seen"] / 0.05, 0, 1) * (clean > 0.3))
        count_, label, stats, centre = cv2.connectedComponentsWithStats((d > 0.08).astype(np.uint8), connectivity=8)
        c = np.clip(np.rint(centre).astype(int), 0, size - 1)
        mine = (own[c[:, 1], c[:, 0]] == i) & (taken[c[:, 1], c[:, 0]] == 0)
        mine &= flat.grid(e["seen"])[c[:, 1], c[:, 0]] > 0.3  # where skin turns away, a fleck a pixel wide becomes a blotch
        mine[0] = False
        lost = np.maximum(lost, np.where(mine[label], d, 0))
        taken |= cv2.dilate(mine[label].astype(np.uint8), disk(0.6))
        say(f"{e['name']}: {int(mine.sum())} of its {count_ - 1} freckles")
    trust = big(blur(np.clip(score.max(0) / 0.12, 0, 1).astype(np.float32), 0.5 / mm4)) * on * (1 - np.clip(strands * 1.5, 0, 1))
    # Under a brow no picture shows skin. What was left out as hair there is not known, though skin is known all round it.
    trust *= 1 - np.clip(20 * flat.grid(flat.brow), 0, 1) * (1 - np.clip(1.6 * shown - 0.3, 0, 1))
    # Whoever draws over it should also be in doubt along the seams between pictures.
    seam = (cv2.morphologyEx(owner, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)
    seam = cv2.dilate(seam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.0 / mm4) + 1,) * 2)).astype(np.float32)
    base = float(np.median(flat.lerp(layers[first]["light"] @ Y)[layers[first]["seen"] > 0.5]))
    owned = {e["name"]: round(100 * float((owner[there > 0.5] == i).mean()), 1) for i, e in enumerate(layers)}
    return {"colour": out, "broad": broad, "lost": lost, "trust": trust, "keep": trust * (big(seam) < 0.5), "sheet": on & (flat.grid(flat.lerp(flat.clean_openings)) > 0.5), "light": base, "owned": owned, "on": on,
            "fine": relief * (1 - strands[..., None]), "pull": slopes / np.maximum(given, 1e-3)[..., None], "owner": owner}


def wrap(ws: Path, tag: str, pictures: Path, *, size: int = SIZE, log=print) -> dict:
    """The map of one person. A smaller `size` is for trying things out."""
    cv2.setNumThreads(4)
    Image.MAX_IMAGE_PIXELS = None
    t0 = time.monotonic()
    say = lambda s: log(f"[wrap] {s} ({time.monotonic() - t0:.0f}s)")
    flat, layers, file = lay(ws, tag, pictures, size, say)
    settle(flat, layers, say)
    m = join(flat, layers, say)
    where = {e["name"]: e for e in layers if e["name"] in WITH_RELIEF}
    m["places"] = {k: (flat.grid(e["at"]), flat.grid(e["seen"])) for k, e in where.items()}
    calm(flat, m, say)
    save(ws / tag, m, flat)
    facts = {"from": file, "mm": round(flat.mm, 4), "window": WINDOW, "owned_pct": m["owned"], "trusted_pct": round(100 * float((m["trust"][m["on"]] > 0.5).mean()), 1), "seconds": round(time.monotonic() - t0)}
    (ws / tag / "wrap.json").write_text(json.dumps(facts, indent=1))
    say(f"{facts['trusted_pct']}% of the head's skin is as photographed; owners {facts['owned_pct']}")
    return facts


def _remap(im: np.ndarray, at: np.ndarray) -> np.ndarray:
    n = 30000
    pad = -len(at) % n
    g = np.vstack([at, np.zeros((pad, 2))]).astype(np.float32).reshape(-1, n, 2)
    return cv2.remap(im, g, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, *im.shape[2:])[: len(at)]


def _owner(score: np.ndarray, may: list[bool]) -> np.ndarray:
    s = np.where(np.array(may)[:, None, None], score, -1)
    return np.where(s.max(0) > 0, s.argmax(0), 255)


def _fill(a: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Unknown places take the colour of the known ones round them, coarse to fine."""
    from .texture import fill

    return fill(a.astype(np.float32), known.astype(np.float32) > 0.5, a.shape[0])


def as_picture(colour: np.ndarray, lost: np.ndarray, light: float = 0.0) -> np.ndarray:
    """The map as a photograph would show it, in even light: through the picture maker's own curve, freckles and all. `light`: how bright, in log."""
    from .skin import to_srgb

    pic = film.shown(np.exp(colour + light)) * np.exp(-lost[..., None] * TAKES)
    return np.clip(np.rint(to_srgb(np.clip(pic, 0, 1)) * 255), 0, 255).astype(np.uint8)


def keep(file: Path, **arrays) -> None:
    """Written beside the old one first and then put in its place, so that nobody ever reads half a map."""
    part = file.with_suffix(".part.npz")
    np.savez(part, **arrays)
    part.replace(file)


def save(folder: Path, m: dict, flat: Flat) -> None:
    """The map, and beside it in `wrap/` what a picture model needs to draw over it: the flat picture, what to keep of it, and where skin is."""
    keep(folder / "wrap.npz", **{k: m[k].astype(np.float16) for k in ("colour", "lost", "trust", "fine", "pull")}, owner=m["owner"], window=np.array(WINDOW), light=m["light"], with_marks=np.float32(1), **BY)
    out = folder / "wrap"
    out.mkdir(exist_ok=True)
    pic = as_picture(m["colour"], 0 * m["lost"], m["light"])
    pic[~m["sheet"]] = (118, 118, 118)
    Image.fromarray(pic).save(out / "flat.png")
    for name, v in (("trust", m["keep"]), ("sheet", m["sheet"].astype(np.float32))):
        Image.fromarray(np.uint8(np.clip(v, 0, 1) * 255)).save(out / f"{name}.png")
    np.save(out / "mm.npy", flat.mm)
    if m.get("places"):
        put = {f"{k}_at": np.rint(np.clip(a, 0, 1) * 65535).astype(np.uint16) for k, (a, _) in m["places"].items()}
        put |= {f"{k}_seen": np.rint(np.clip(v, 0, 1) * 255).astype(np.uint8) for k, (_, v) in m["places"].items()}
        keep(out / "places.npz", mm=flat.mm, **put)


def cameras(ws: Path, tag: str, pictures: Path, log=print) -> None:
    """Solve and keep the cameras of the close pictures of the face, where the face finders are at hand."""
    from .detail import Fine
    from .model import Skin

    skin = Skin()
    fine, file = Fine(skin), next(f for f in ("detail_rest.npy", "ears_rest.npy", "refined_rest.npy") if (ws / tag / f).is_file())
    where = Places(ws, tag, skin, fine, np.load(ws / tag / file).astype(np.float64))
    for e in sources(pictures):
        if e.get("points"):
            where.of(e)
            log(f"[wrap] {e['name']}: its face points lie {where.by_face_mm[0]} mm off the sculpt, nine in ten under {where.by_face_mm[1]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pictures", type=Path, required=True)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--cameras", action="store_true")
    a = ap.parse_args()
    if a.cameras:
        return cameras(a.workspace, a.tag, a.pictures)
    wrap(a.workspace, a.tag, a.pictures, size=a.size)


if __name__ == "__main__":
    main()
