"""Down: the fine pale hair of bare skin on face, ears, neck and arms, combed as this person's own pictures show it.

    python -m thrum_pipeline.sculpt.joint.down workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures workspace/studies/pictures/ciara
    python -m thrum_pipeline.sculpt.joint.down workspace/joint/ciara-new --tag v1 --id ciara-new-v1 --book close_ups --rounds 2      a person from the studio's sheets: her large heads

Reads the sharp pictures of master/second (face, its sides, neck, arms) and the close-ups of the arms from all round (sharp/), and writes web/public/lab/hair/<id>/down.json
and down.bin, which web/lab/hair/down.js draws. Nothing in it is set for one person.

What the pictures give: which way the hairs lie, and how strongly they show against the skin beside them. A hair is a light, thin, long line there: thinner than a tenth of a
millimetre, longer than half of one. Freckles, pores and the lines of the skin are not light, or not long, or not all combed one way.
What no picture gives comes from anatomy:

    how many     Blume et al. 1991, Br J Dermatol 124:21, vellus hairs a cm2: forehead 439, back 85, about half of them growing at a time. Otberg et al. 2004,
                 J Invest Dermatol 122:14, follicles a cm2: forehead 292, upper arm 32, forearm 18.
    how thick    vellus hair is thinner than 30 thousandths of a millimetre by definition; on a face mostly 10 to 25.
    which way    the streams of the hair: Kidd 1903, The Direction of Hair in Animals and Man; for the arm Darwin 1871, The Descent of Man, chapter 6: from shoulder and
                 wrist the hair runs toward the elbow. They also say which end of a line is the root, which a picture hardly does.
    Of these only the abstracts of Blume and Otberg were looked up again; Otberg's figures, Kidd and Darwin are from memory.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.spatial import cKDTree

from ...contract import ROOT
from . import film
from .hair_head import Head, ramp, unit

Y = np.float32([0.2126, 0.7152, 0.0722])
CELL, WAYS = 0.5, 24  # millimetres a cell of what is read; directions tried
ENOUGH = 12.0  # pixels a millimetre at which the way of the hair is read
WIDE, LONG = 0.045, 0.45  # millimetres: the line that is looked for, as the spread of a bell across and along
FORM = 2  # count up when the arrays change, here and in web/lab/hair/down.js
OUT = ROOT / "web/public/lab/hair"
Image.MAX_IMAGE_PIXELS = None


# ---------------------------------------------------------------- lines in a picture
def light_of(rgb: np.ndarray) -> np.ndarray:
    """Log light of a photograph, the film undone."""
    table = film.scene(film.linear(np.arange(256)[:, None])).ravel().astype(np.float32)
    return np.log(np.maximum(table[rgb] @ Y, 1e-4))


def line_kernels(px: float, long: float = LONG) -> list[np.ndarray]:
    """One for each way, for lines that are light. An even slope or an even patch gives 0; a line gives how much it adds, in log light, times how wide it is, in mm."""
    across, along = max(WIDE * px, 0.8), long * px
    n = int(np.ceil(2.6 * along))
    g = np.arange(-n, n + 1, dtype=np.float32)
    X, D = np.meshgrid(g, g)
    out = []
    for k in range(WAYS):
        a = np.pi * k / WAYS  # counted from the right, upward
        s, c = X * np.cos(a) - D * np.sin(a), X * np.sin(a) + D * np.cos(a)
        w = (1 - c**2 / across**2) * np.exp(-0.5 * c**2 / across**2 - 0.5 * s**2 / along**2)
        w -= w.mean()
        line = np.exp(-0.5 * (c / (0.03 * px)) ** 2) / (np.sqrt(2 * np.pi) * 0.03)  # a hair in focus, one unit of log light times mm
        out.append(np.float32(w / (w * line).sum()))
    return out


def read_lines(rgb: np.ndarray, px: float, long: float = LONG) -> dict:
    """px: pixels a millimetre. For each way and cell how strong light lines are, and dark ones, as mean squares; and how light the skin is there."""
    L = light_of(rgb)
    r = np.clip(L - cv2.GaussianBlur(L, (0, 0), LONG * px), -0.4, 0.4)
    H, W = L.shape
    h, w = int(H / px / CELL), int(W / px / CELL)
    small = lambda v: cv2.resize(cv2.GaussianBlur(v, (0, 0), 0.25 * px), (w, h), interpolation=cv2.INTER_AREA)
    light, dark = np.zeros((WAYS, h, w), np.float32), np.zeros((WAYS, h, w), np.float32)
    for k, w_ in enumerate(line_kernels(px, long)):
        R = cv2.filter2D(r, cv2.CV_32F, w_, borderType=cv2.BORDER_REFLECT)
        light[k], dark[k] = small(np.maximum(R, 0) ** 2), small(np.maximum(-R, 0) ** 2)
    return {"light": light, "dark": dark, "level": small(L), "px": px}


def colour_of(rgb: np.ndarray, px: float, on: np.ndarray | None = None) -> np.ndarray:
    """The colour of the hairs beside that of the skin they stand on: what share the clearest of them add to its red, green and blue, with a mean of 1. Hairs that only pass on
    the light of the skin add the same share to each; a grey one adds more blue than red."""
    s = strokes(rgb, px)
    k = s["strong"] > np.quantile(s["strong"], 0.7)
    if on is not None:
        q = np.clip(np.rint(s["at"]).astype(int), 0, [rgb.shape[1] - 1, rgb.shape[0] - 1])
        k &= on[q[:, 1], q[:, 0]] > 0.5
    c = np.median(s["adds"][k], 0)
    return c / c.mean()


def ways_of(read: dict, mm: float = 1.2) -> dict:
    """Over a few millimetres: the way the light lines run (cosine and sine of twice the angle), how much they agree, how strong they are, and how much stronger than dark ones."""
    soft = lambda a: np.stack([cv2.GaussianBlur(v, (0, 0), mm / CELL) for v in a])
    E, D = soft(read["light"]), soft(read["dark"])
    two = np.exp(2j * np.pi * np.arange(WAYS) / WAYS)[:, None, None]
    all_, dark = E.sum(0), D.sum(0)
    c = (E * two).sum(0) / np.maximum(all_, 1e-12)
    # Hairs show as light lines without dark ones to match. Grooves and pores give both.
    sure = np.clip((np.abs(c) - 0.12) / 0.45, 0, 1) * np.clip((all_ / np.maximum(dark, 1e-12) - 0.8) / 0.5, 0, 1)
    best = E.max(0) - np.median(E, 0)
    return {"two": c / np.maximum(np.abs(c), 1e-9), "sure": sure.astype(np.float32), "strong": np.sqrt(np.maximum(best, 0)).astype(np.float32), "agree": np.abs(c).astype(np.float32), "level": cv2.GaussianBlur(read["level"], (0, 0), mm / CELL)}


def strokes(rgb: np.ndarray, px: float, least: float = 0.004) -> dict:
    """Every light line that stands out by itself: where its middle is (pixels), its way (upward from the right), its length in mm (about one more than the hair's), how much light it adds times how wide it is
    (log units times mm), and what it adds to red, green and blue as shares of the light of the skin beside it, at the size of a hair in this picture.
    least: the faintest that counts, log units times mm."""
    table = film.scene(film.linear(np.arange(256)[:, None])).ravel().astype(np.float32)
    lin = np.maximum(table[rgb], 1e-4)
    L = np.log(lin @ Y)
    r = np.clip(L - cv2.GaussianBlur(L, (0, 0), LONG * px), -0.4, 0.4)
    best, way = np.full(L.shape, -1e9, np.float32), np.zeros(L.shape, np.uint8)
    for k, w in enumerate(line_kernels(px)):
        R = cv2.filter2D(r, cv2.CV_32F, w, borderType=cv2.BORDER_REFLECT)
        better = R > best
        best[better], way[better] = R[better], k
    # Only the crest of each line.
    a = np.pi * np.arange(WAYS) / WAYS
    ox, oy = np.rint(np.sin(a) * 1.2).astype(int), np.rint(np.cos(a) * 1.2).astype(int)
    H, W = L.shape
    yy, xx = np.nonzero(best > 0.5 * least)
    ok = (yy > 2) & (yy < H - 3) & (xx > 2) & (xx < W - 3)
    yy, xx = yy[ok], xx[ok]
    k = way[yy, xx]
    crest = (best[yy, xx] >= best[yy + oy[k], xx + ox[k]]) & (best[yy, xx] >= best[yy - oy[k], xx - ox[k]])
    yy, xx, k = yy[crest], xx[crest], k[crest]
    # Crest points of one line are neighbours that run the same way. Lines that cross are told apart by their way.
    lines = []
    seen = np.zeros(L.shape, np.uint8)
    for part in range(4):
        m = np.zeros(L.shape, np.uint8)
        mine = ((k + WAYS // 8) % WAYS) * 4 // WAYS == part
        m[yy[mine], xx[mine]] = 1
        m = cv2.dilate(m, np.ones((2, 2), np.uint8))
        n, which = cv2.connectedComponents(m, connectivity=8)
        lines.append((which[yy[mine], xx[mine]] - 1, yy[mine], xx[mine], n - 1))
    del seen
    blur = cv2.GaussianBlur(lin, (0, 0), 0.25 * px)
    beside = np.log(cv2.GaussianBlur(lin, (0, 0), 0.04 * px)) - np.log(blur)
    out = []
    for which, y, x, n in lines:
        if not n:
            continue
        c = np.maximum(np.bincount(which, minlength=n), 1)
        mean = lambda v: np.bincount(which, v, n) / c
        mx, my = mean(x), mean(y)
        cxx, cyy, cxy = mean((x - mx[which]) ** 2), mean((y - my[which]) ** 2), mean((x - mx[which]) * (y - my[which]))
        long = np.sqrt(12 * (0.5 * (cxx + cyy) + np.sqrt(0.25 * (cxx - cyy) ** 2 + cxy**2))) / px
        angle = 0.5 * np.arctan2(-2 * cxy, cxx - cyy)
        out.append(np.c_[mx, my, angle % np.pi, long, mean(best[y, x]), *[mean(beside[y, x, i]) for i in range(3)]])
    o = np.concatenate(out)
    o = o[(o[:, 3] > 0.5) & (o[:, 4] > least)]
    return {"at": o[:, :2], "way": o[:, 2], "long": o[:, 3], "strong": o[:, 4], "adds": np.expm1(o[:, 5:8])}


# ---------------------------------------------------------------- from the pictures onto the skin
class Sheet:
    """The published skin with what is needed to work on its surface: neighbours, and two directions at every point."""

    def __init__(self, glb: Path, shaved: bool = False) -> None:
        self.head = h = Head(glb, shaved)
        q = h.quads
        e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)] + [q[:, [0, 2]], q[:, [1, 3]]])
        self.edges = np.unique(np.sort(e, 1), axis=0)
        a, b = self.edges.T
        n = len(h.x)
        self.n = n
        long = np.linalg.norm(h.x[a] - h.x[b], axis=1)
        w = 1 / np.maximum(long, 1e-5)
        self.next = sparse.csr_matrix((np.r_[w, w], (np.r_[a, b], np.r_[b, a])), (n, n))
        self.right = unit(np.cross([0.0, 1.0, 0.0], h.n) + 1e-9 * np.array([1.0, 0, 0]))
        self.up = np.cross(h.n, self.right)
        p = h.x[q]
        area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
        self.area = np.bincount(q.ravel(), np.repeat(area / 4, 4), n)

    def turned_into(self, at: np.ndarray) -> np.ndarray:
        """For every point the 2 x 2 matrix that takes a step on the skin (right, up; metres) to the step it makes in a picture where the points lie `at` (pixels, y down)."""
        h, (a, b) = self.head, self.edges.T
        i, j = np.r_[a, b], np.r_[b, a]
        d = h.x[j] - h.x[i]
        s = np.stack([(d * self.right[i]).sum(1), (d * self.up[i]).sum(1)], 1)
        p = at[j] - at[i]
        add = lambda v: np.bincount(i, v, self.n)
        A = np.stack([add(s[:, 0] ** 2), add(s[:, 0] * s[:, 1]), add(s[:, 1] ** 2)], 1)
        det = np.maximum(A[:, 0] * A[:, 2] - A[:, 1] ** 2, 1e-30)
        inv = np.stack([A[:, 2], -A[:, 1], -A[:, 1], A[:, 0]], 1).reshape(-1, 2, 2) / det[:, None, None]
        B = np.stack([add(p[:, r] * s[:, c]) for r in (0, 1) for c in (0, 1)], 1).reshape(-1, 2, 2)
        return B @ inv

    def outward(self, at: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """The step in the picture (pixels a metre, y down) that a step straight out of the skin makes, for every point."""
        k = np.flatnonzero(seen > 0.4)
        A = np.c_[self.head.x[k], np.ones(len(k))]
        P = np.linalg.lstsq(A, at[k], rcond=None)[0][:3]
        return self.head.n @ P

    def lying(self, line: np.ndarray, at: np.ndarray, seen: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The way a hair lies on the skin that shows in a picture as this line (pixels, y down), and 1 where that can be told. It rises a little from the skin, so toward the rim of a
        face its line leans outward; `flow` says roughly where its tip is."""
        M = self.turned_into(at)
        det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
        ok = np.abs(det) > 0.02 * (M**2).sum((1, 2))
        inv = np.stack([M[:, 1, 1], -M[:, 0, 1], -M[:, 1, 0], M[:, 0, 0]], 1).reshape(-1, 2, 2) / np.where(ok, det, 1)[:, None, None]
        a = np.einsum("nij,nj->ni", inv, line)
        b = np.einsum("nij,nj->ni", inv, self.outward(at, seen)) * np.tan(RISE)
        aa, ab, bb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
        root = ab**2 - aa * (bb - 1)
        ok &= (root > 0) & (aa > 0)
        toward = np.stack([(flow * self.right).sum(1), (flow * self.up).sum(1)], 1)
        way, best = np.zeros((self.n, 2)), np.full(self.n, -9.0)
        for sign in (-1, 1):
            d = ((ab + sign * np.sqrt(np.maximum(root, 0))) / np.where(ok, aa, 1))[:, None] * a - b
            fits = (d * toward).sum(1)
            better = fits > best
            way[better], best[better] = d[better], fits[better]
        way *= ok[:, None]
        return way[:, :1] * self.right + way[:, 1:] * self.up, ok

    def shown(self, way: np.ndarray, at: np.ndarray, seen: np.ndarray) -> np.ndarray:
        """The other way round: the step in the picture that a hair lying this way makes."""
        s = np.stack([(way * self.right).sum(1), (way * self.up).sum(1)], 1)
        return np.einsum("nij,nj->ni", self.turned_into(at), s) + np.tan(RISE) * self.outward(at, seen)

    def spread(self, v: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
        """The smoothest field that follows `v` where `w` (0 to 1) says it is known, and carries on from there. mm: how far it is blurred where all of it is known."""
        a, b = self.edges.T
        long = np.linalg.norm(self.head.x[a] - self.head.x[b], axis=1)
        k = (np.sqrt(self.area[a] * self.area[b]) / np.maximum(long, 1e-5) ** 2) * (mm / 1e3) ** 2 / 2.5
        L = sparse.csr_matrix((np.r_[-k, -k], (np.r_[a, b], np.r_[b, a])), (self.n, self.n))
        L = L - sparse.diags(np.asarray(L.sum(1)).ravel())
        d = self.area * np.maximum(w, 1e-5)
        A = (sparse.diags(d) + L).tocsr()
        v = np.asarray(v, float)
        b, x = d[:, None] * v.reshape(self.n, -1), v.reshape(self.n, -1).copy()
        one = 1 / A.diagonal()[:, None]
        r = b - A @ x
        z = one * r
        p, rz, end = z.copy(), (r * z).sum(0), 1e-6 * np.maximum((b * one * b).sum(0), 1e-30)
        for _ in range(600):
            q = A @ p
            step = rz / np.maximum((p * q).sum(0), 1e-300)
            x += step * p
            r -= step * q
            z = one * r
            new = (r * z).sum(0)
            if (new <= end).all():
                break
            p = z + new / np.maximum(rz, 1e-300) * p
            rz = new
        return x.reshape(v.shape)


def camera_of(entry: dict) -> tuple:
    c = entry["camera"]
    return tuple(np.array(c[k], float) for k in ("position", "right", "up", "back")) + (c["fov_y_deg"], c["aspect"], c.get("window"))


def through(cam: tuple, x: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (x right, y down) and distance of points of the resting body in a picture of this size, taken by a camera of targets.json."""
    spot, right, up, back, fov, aspect, window = cam
    d = x - spot
    z = -(d @ back)
    t = np.tan(np.radians(fov / 2))
    u, v = 0.5 + 0.5 * (d @ right) / z / t / aspect, 0.5 - 0.5 * (d @ up) / z / t
    if window:
        u, v = (u * aspect - window[0]) / window[2], (v - window[1]) / window[3]
    return np.stack([u * size[0], v * size[1]], 1), z


def in_sight(x: np.ndarray, n: np.ndarray, tris: np.ndarray, at: np.ndarray, z: np.ndarray, toward: np.ndarray, size: tuple[int, int], cells: int = 900) -> np.ndarray:
    """How squarely each point is seen, 0 where something stands before it: a coarse picture of distances, drawn with dots."""
    k = cells / size[1]
    w, h = int(size[0] * k) + 1, cells + 1
    p = at * k
    near = np.full((h, w), 1e9, np.float32)
    for bary in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1 / 3, 1 / 3, 1 / 3), (0.5, 0.5, 0), (0, 0.5, 0.5), (0.5, 0, 0.5)):
        c = sum(b * p[tris[:, i]] for i, b in enumerate(bary))
        d = sum(b * z[tris[:, i]] for i, b in enumerate(bary))
        ok = (c > 0).all(1) & (c[:, 0] < w) & (c[:, 1] < h)
        q = c[ok].astype(int)
        np.minimum.at(near, (q[:, 1], q[:, 0]), d[ok].astype(np.float32))
    near = cv2.erode(near, np.ones((3, 3), np.uint8))
    q = np.clip(p.astype(int), 0, [w - 1, h - 1])
    facing = (n * toward).sum(1)
    inside = ((at > 0) & (at < np.array(size) - 1)).all(1)
    return np.where(inside & (z < near[q[:, 1], q[:, 0]] + 0.004 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2)), np.clip(facing, 0, 1), 0)


def from_book(character: str, book: str, sheet: Sheet, only: list[str] | None = None) -> list[dict]:
    """The pictures of web/public/actors/<id>/<book>.json, each through the camera it was found to have there; the one from the front first, which the page is compared with."""
    h = sheet.head
    tris, out = np.vstack([h.quads[:, [0, 1, 2]], h.quads[:, [0, 2, 3]]]), []
    entries = json.loads((ROOT / "web/public/actors" / character / f"{book}.json").read_text())
    for name in sorted(entries, key=lambda k: (k not in ("face", "head_front"), k)):
        file = ROOT / entries[name]["from"]
        if only and name not in only:
            continue
        with Image.open(file) as im:
            size = im.size
        cam = camera_of(entries[name])
        at, z = through(cam, h.x, size)
        out.append({"name": name, "file": file, "at": at, "seen": in_sight(h.x, h.n, tris, at, z, unit(cam[0] - h.x), size), "say": 0.8 if out else 1.0, "cam": cam})
    return out


def pictures(ws: Path, tag: str, character: str, folder: Path, sheet: Sheet, say=print, only: list[str] | None = None) -> list[dict]:
    """Every picture that may show down: its file, where the points of the skin lie in it (pixels), and how squarely they are seen. `say`: how much it counts beside others."""
    from .detail import Fine
    from .wrap import sources
    from .wrap_limbs import KINDS, Limbs, kind_of

    h, out = sheet.head, []
    tris = np.vstack([h.quads[:, [0, 1, 2]], h.quads[:, [0, 2, 3]]])
    book = json.loads((ROOT / "web/public/actors" / character / "targets.json").read_text())
    second = folder / "master/second"
    if (second / "face.png").is_file() and "face" in book:  # its own camera, the one it is compared through
        size = Image.open(second / "face.png").size
        cam = camera_of(book["face"])
        at, z = through(cam, h.x, size)
        out.append({"name": "face", "file": second / "face.png", "at": at, "seen": in_sight(h.x, h.n, tris, at, z, unit(cam[0] - h.x), size), "say": 1.0})
    if only == ["face"]:
        return out
    wanted = lambda: [p for p in out if not only or p["name"] in only]
    # The rest lies where the skin's own maps have found it. The published skin has the same points as the finer sculpt it was made from, first of all.
    rest = next((ws / tag / f for f in ("detail_rest.npy", "ears_rest.npy", "refined_rest.npy") if (ws / tag / f).is_file()), None)
    if rest is None or not (ws / tag / "surface.npz").is_file():
        say("[down] no fitted sculpt beside this person: only the portrait of the face is read")
        return wanted()
    fine = Fine(h.skin)
    where = Limbs(ws, tag, h.skin, fine, np.load(rest).astype(np.float64))
    n = sheet.n

    def put(name: str, file: Path, at: np.ndarray, seen: np.ndarray, much: float) -> None:
        size = Image.open(file).size
        inside = ((at > 0.004) & (at < 0.996)).all(1)
        out.append({"name": name, "file": file, "at": at[:n] * size, "seen": np.where(inside, seen, 0)[:n], "say": much})

    for e in sources(folder):
        if e["hair"] and not e.get("points"):  # the face from its sides, and the neck
            try:
                put(e["name"], e["file"], *where.of(e), 0.6)
            except (FileNotFoundError, KeyError) as err:
                say(f"[down] {e['name']}: left out, {err}")
    book = json.loads((folder / "master/second/index.json").read_text())["parts"] if (folder / "master/second/index.json").is_file() else {}
    for name, e in book.items():
        if kind_of(name) in ("upper_arm", "hand") and (ws / "match" / Path(e["from"]).parent.name / "camera.json").is_file():
            put(name, folder.parent / e["file"], *where.of({**e, "file": folder.parent / e["file"], "view": None}), 0.7)
    sharp = folder / "sharp/index.json"
    for e in json.loads(sharp.read_text())["pictures"] if sharp.is_file() else []:
        if kind_of(e["part"]) not in KINDS["arms"] or kind_of(e["part"]) == "hand" or e.get("not_good"):
            continue
        at, seen = kept_look(where, e["view"])
        l, t, side = e["box"][:3]
        file = folder.parent / e["file"]
        if file.is_file():
            put(f"{e['part']}_{e['view']}", file, (at - [l, t]) / side, seen, 0.5)
    return wanted()


def kept_look(where, view: str) -> tuple[np.ndarray, np.ndarray]:
    kept = where.__dict__.setdefault("looks", {})
    if view not in kept:
        kept[view] = where.look(view)
    return kept[view]


def scale_of(sheet: Sheet, at: np.ndarray, seen: np.ndarray) -> float:
    """Pixels a millimetre of skin seen squarely; 0 where none is."""
    a, b = sheet.edges.T
    k = (seen[a] > 0.85) & (seen[b] > 0.85)
    if k.sum() < 20:
        return 0.0
    return float(np.median(np.linalg.norm(at[a[k]] - at[b[k]], axis=1) / np.linalg.norm(sheet.head.x[a[k]] - sheet.head.x[b[k]], axis=1)) / 1e3)


def sampler(at: np.ndarray):
    """Reads maps at these places (x, y in their cells)."""
    g = np.asarray(at, np.float32).reshape(-1, 1, 2)
    return lambda a: np.concatenate([cv2.remap(np.asarray(a, np.float32), g[i : i + 30000], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel() for i in range(0, len(g), 30000)])


# ---------------------------------------------------------------- what anatomy knows
SITES = {  # hairs a cm2, length in mm (middle, and the spread of its log), thickness in thousandths of a mm
    "forehead": (430, 0.9, 0.35, 14), "cheek": (430, 1.4, 0.40, 17), "lip": (430, 1.0, 0.30, 16), "chin": (430, 1.1, 0.35, 17), "nose": (90, 0.5, 0.30, 7), "lid": (150, 0.8, 0.30, 11),
    "ear": (250, 1.1, 0.40, 14), "neck": (85, 1.3, 0.40, 4), "upper arm": (24, 2.5, 0.45, 9), "forearm": (28, 4.0, 0.45, 17)}
TUFT, NEAR_BY = 1.3, 0.33  # hairs that stand beside another one and lie as it does, on average; and how far off, mm
UNEVEN = 0.9  # how far hairs differ in what they show, as the spread of its log: most are hardly seen, a few stand out
ENOUGH_FAR = 90  # hairs a cm2 that make an even sheen from further away
RISE = np.radians(10)  # how far they rise from the skin, from root to tip taken together


def sites(sheet: Sheet) -> dict[str, np.ndarray]:
    """How much every point belongs to each site; what is on none of them is bare."""
    h = sheet.head
    g, x = {k: np.clip(v, 0, 1) for k, v in h.groups.items()}, h.x
    both = lambda k: g["left_" + k] + g["right_" + k]
    soft = lambda a, mm=5.0: np.clip(sheet.spread(a, np.ones(sheet.n), mm), 0, 1)
    ears = g["ears"]
    neck = h.bone_weight("Neck")
    brow, chin = x[both("brow_region") > 0.5], x[g["chin_region"] > 0.5]
    front = x[ears > 0.5][:, 2].mean()
    face = np.clip(h.bone_weight("Head") + h.bone_weight("Jaw"), 0, 1) * (1 - ears)
    out = {"ear": ears, "nose": soft(g["nose_region"], 2.5) * (1 - ears), "lid": soft(both("orbital_region"), 2.5) * (x[:, 1] < brow[:, 1].max())}
    out["lip"] = soft(g["upper_lip_region"] * (x[:, 1] > np.median(x[(g["upper_lip"] + g["lower_lip"]) > 0.5][:, 1])), 2.0)
    out["chin"] = soft(np.clip(g["chin_region"] + g["lower_lip_region"], 0, 1), 4.0)
    out["forehead"] = soft(np.clip(g["forehead_region"] + g["middle_brow_region"] + both("temple_region") + (x[:, 1] > np.median(brow[:, 1])) * face, 0, 1), 3.0) * face
    out["neck"] = np.clip(neck + 0.0, 0, 1) * (1 - ears)
    for k, names in {"upper arm": ("Arm", "ArmTwist1", "ArmTwist2", "ArmTwist3"), "forearm": ("ForeArm", "ForeArmTwist1", "ForeArmTwist2", "ForeArmTwist3")}.items():
        out[k] = np.clip(sum(h.bone_weight(s + n) for s in ("Left", "Right") for n in names), 0, 1)
    # The inner side of a forearm, toward the palm, is as good as bare on everybody.
    for side in ("Left", "Right"):
        wrist, index, small, thumb = (h.pivot(side + n) for n in ("Hand", "HandIndex1", "HandPinky1", "HandThumb3"))
        palm = unit(np.cross(index - wrist, small - wrist))
        palm = palm * np.sign((thumb - index) @ palm)
        mine = x[:, 0] * h.pivot(side + "Hand")[0] > 0
        out["forearm"] = np.where(mine, out["forearm"] * (0.1 + 0.9 * ramp(-0.55, 0.15, -(h.n @ palm))), out["forearm"])
    rest = np.clip(face - sum(out[k] for k in ("nose", "lid", "lip", "chin", "forehead")), 0, 1)
    out["cheek"] = rest * ramp(front - 0.045, front - 0.01, x[:, 2])
    out["neck"] = np.clip(out["neck"] + rest * (x[:, 1] < chin[:, 1].min() + 0.002) * (1 - ramp(front - 0.045, front - 0.01, x[:, 2])), 0, 1)
    return out


def streams(sheet: Sheet, on: dict[str, np.ndarray]) -> np.ndarray:
    """Which way the hair lies on anybody, from root to tip: a direction on the skin at every point."""
    h = sheet.head
    x, g = h.x, h.groups
    side = np.sign(x[:, 0])
    out = np.zeros_like(x)
    flow = lambda a, b, c: np.stack([a * side, np.broadcast_to(b, side.shape), np.broadcast_to(c, side.shape)], 1).astype(float)
    away = ramp(0.0, 0.025, np.abs(x[:, 0]))  # from the middle line
    brow = np.median(x[(g["left_brow_region"] + g["right_brow_region"]) > 0.5][:, 1])
    high = ramp(brow, brow + 0.05, x[:, 1])
    out += on["forehead"][:, None] * flow(0.15 + 0.85 * away, 0.7 * (1 - away) - 0.25 * away + 0.2 * high * away, -0.2 * away)
    out += on["cheek"][:, None] * flow(0.75, -0.8, -0.5)
    out += on["nose"][:, None] * flow(0.35 * away, -1.0, 0.2)
    out += on["lid"][:, None] * flow(0.9, -0.35, -0.2)
    out += on["lip"][:, None] * flow(0.15 + 0.7 * away, -0.8, -0.1)
    out += on["chin"][:, None] * flow(0.35 * away, -1.0, 0.0)
    out += on["neck"][:, None] * flow(0.15, -1.0, -0.15)
    for s in (-1, 1):  # on the shell of an ear toward its rim, above all back and up
        k = on["ear"] * (side == s)
        if k.max() > 0.5:
            m = np.average(x[k > 0.5], axis=0, weights=k[k > 0.5])
            out += k[:, None] * (unit((x - m) * [0.3, 1, 1]) + [0, 0.15, -0.5])
        for part, a, b in (("upper arm", "Arm", "ForeArm"), ("forearm", "ForeArm", "Hand")):
            name = "Left" if s > 0 else "Right"
            p, q = h.pivot(name + a), h.pivot(name + b)
            axis, k = unit(q - p), on[part] * (side == s)
            round_ = np.cross(axis, h.n)
            if part == "upper arm":
                out += k[:, None] * (axis - 0.25 * s * round_)
            else:  # slantwise round the arm to its little finger's side, and along that side back up to the elbow
                little = unit(h.pivot(name + "HandPinky1") - h.pivot(name + "HandIndex1"))
                little = unit(little - (little @ axis) * axis)
                there = h.n @ little
                out += k[:, None] * (little * (1 - there[:, None] ** 2) + axis * (0.55 - 1.1 * ramp(0.2, 0.9, there))[:, None])
    out -= (out * h.n).sum(1, keepdims=True) * h.n
    out = sheet.spread(out, np.clip(sum(on.values()), 0, 1), 6.0)
    return unit(out - (out * h.n).sum(1, keepdims=True) * h.n)


def heed(sheet: Sheet, seen: list[dict], flow: np.ndarray, say=print) -> None:
    """Skin has lines of its own, and where a picture shows no hair those are what is read. They run another way in every picture. So a picture only counts where the others show the
    same as it does, or where at least anatomy does; `sure` of each is lowered to that."""
    near = sheet.next.multiply(1 / np.maximum(np.asarray(sheet.next.sum(1)), 1e-9)).tocsr()

    def soft(v: np.ndarray, w: np.ndarray) -> np.ndarray:
        a, b = v * w, w.copy()
        for _ in range(12):
            a, b = near @ a, near @ b
        return np.where(b > 1e-3, a / np.maximum(b, 1e-9), 0)

    lines = [p["sure"][:, None, None] * p["way"][:, :, None] * p["way"][:, None, :] for p in seen]
    all_ = sum(lines) + 0.1 * flow[:, :, None] * flow[:, None, :]
    trust = []
    for p, mine in zip(seen, lines):
        rest = all_ - mine
        same = np.einsum("ni,nij,nj->n", p["way"], rest, p["way"]) / np.maximum(np.einsum("nii->n", rest), 1e-9)  # .5 by chance, 1 when all agree
        trust.append(np.clip((soft(same, p["sure"]) - 0.6) / 0.25, 0, 1))
    for p, t in zip(seen, trust):
        k = p["sure"] > 0.3
        if k.any():
            say(f"[down] {p['name']}: agrees with the others on {100 * np.average(t[k], weights=sheet.area[k]):.0f}% of what it shows")
        p["sure"] = p["sure"] * t


def comb(sheet: Sheet, seen: list[dict], flow: np.ndarray, say=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """The way of the hair at every point, from root to tip; how sure the pictures are of it; and how far theirs is from what anatomy would have said, in degrees."""
    h = sheet.head
    pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    lines, sure = np.zeros((sheet.n, 6)), np.zeros(sheet.n)
    for p in seen:
        d, w = p["way"], p["sure"]
        lines += w[:, None] * np.stack([d[:, i] * d[:, j] for i, j in pairs], 1)
        sure += w
    know = np.clip(sure, 0, 1)
    here = lines / np.maximum(sure, 1e-9)[:, None]
    prior = np.stack([flow[:, i] * flow[:, j] for i, j in pairs], 1)
    # Anatomy counts for little: where a centimetre round a place pictures say something, theirs is what counts.
    w = know + 0.004
    t = sheet.spread((know[:, None] * here + 0.004 * prior) / w[:, None], w, 2.5)
    T = np.zeros((sheet.n, 3, 3))
    for k, (i, j) in enumerate(pairs):
        T[:, i, j] = T[:, j, i] = t[:, k]
    # The strongest direction in the plane of the skin.
    R, U = sheet.right, sheet.up
    a, b, c = np.einsum("ni,nij,nj->n", R, T, R), np.einsum("ni,nij,nj->n", R, T, U), np.einsum("ni,nij,nj->n", U, T, U)
    turn = 0.5 * np.arctan2(2 * b, a - c)
    way = np.cos(turn)[:, None] * R + np.sin(turn)[:, None] * U
    # Which end is the root: anatomy says, and neighbours agree with one another.
    s = np.sign((way * flow).sum(1))
    s[s == 0] = 1
    A = sheet.next.multiply(1 / np.maximum(np.asarray(sheet.next.sum(1)), 1e-9)).tocsr()
    v = way * s[:, None]
    for _ in range(60):
        m = A @ v + 0.15 * flow
        v = way * np.where((m * way).sum(1) >= 0, 1.0, -1.0)[:, None]
    off = np.degrees(np.arccos(np.clip(np.abs((v * flow).sum(1)), 0, 1)))
    k = know > 0.3
    about = {"seen_cm2": round(float(sheet.area[k].sum() * 1e4), 1), "off_anatomy_deg": [round(float(q), 1) for q in np.percentile(off[k], [50, 90])] if k.any() else None}
    return v, know, about


def scatter(patch, density: np.ndarray, rng: np.random.Generator, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Random roots, `density` a square metre at every corner, evenly spread: one that stands much closer to an earlier one than the mean distance is left out. Triangles and weights."""
    most = density[patch.tris].max(1)
    t = np.repeat(np.arange(len(patch.tris)), rng.poisson(patch.area * most * 1.45))
    s, v = np.sqrt(rng.random(len(t))), rng.random(len(t))
    b = np.stack([1 - s, s * (1 - v), s * v], 1)
    want = (b * density[patch.tris[t]]).sum(1)
    k = rng.random(len(t)) < want / np.maximum(most[t], 1e-9)
    t, b, want = t[k], b[k], want[k]
    k = rng.permutation(len(t))
    t, b, want = t[k], b[k], want[k]
    p = np.einsum("nk,nkc->nc", b, patch.head.x[patch.tris[t]])
    near, i = cKDTree(p).query(p, k=5, distance_upper_bound=0.002)
    reach = np.minimum(spacing / np.sqrt(np.maximum(want, 1.0)), 0.002)
    keep = ~((near[:, 1:] < reach[:, None]) & (i[:, 1:] < np.arange(len(p))[:, None])).any(1)
    left, total = np.flatnonzero(keep), int(round((density[patch.tris].mean(1) * patch.area).sum()))
    left = left[:total]
    return t[left], b[left]


def grow(sheet: Sheet, way: np.ndarray, on: dict[str, np.ndarray], bare: np.ndarray, strength: np.ndarray, longer: np.ndarray, rng: np.random.Generator) -> dict:
    """Roots and shapes. All hairs in a mixed order, so that the first so many of them are always an even sample."""
    h = sheet.head
    all_ = np.maximum(sum(on.values()), 1e-6)
    mix = lambda i: sum(np.log(SITES[k][i]) * v if i in (1, 3) else SITES[k][i] * v for k, v in on.items()) / all_
    many, long, wild, thick = mix(0) * 1e4 * np.clip(all_, 0, 1) * bare, np.exp(mix(1)), mix(2), np.exp(mix(3))
    # Where they show more than usual there are more of them, and they are thicker; together that makes `strength`.
    more = np.clip(np.sqrt(strength), 0.5, 2.0)
    many, thick = many * more, thick * strength / np.sqrt(more)
    keep = many > 100
    patch = h.patch(keep)
    t, b = scatter(patch, many / (1 + TUFT), rng, 0.45)
    c = patch.tris[t]
    root, n = patch.at(t, b)
    # The way they are combed wavers a little from place to place, over two or three millimetres.
    waver = sheet.spread(rng.normal(size=sheet.n) / np.sqrt(np.maximum(sheet.area, 1e-12)), np.ones(sheet.n), 1.6)
    waver *= np.radians(5) / waver[many > 100].std()
    at = lambda a: np.einsum("nk,nk...->n...", b, a[c])
    d = at(way)
    d = unit(d - (d * n).sum(1, keepdims=True) * n)
    turned = at(waver) + np.where(rng.random(len(t)) < 0.05, 0.4, 0.08) * rng.normal(size=len(t))
    d = unit(np.cos(turned)[:, None] * d + np.sin(turned)[:, None] * np.cross(n, d))
    # So does the way they bend: like grass, a patch of them to one side.
    sway = sheet.spread(rng.normal(size=sheet.n) / np.sqrt(np.maximum(sheet.area, 1e-12)), np.ones(sheet.n), 2.5)
    sway /= sway[many > 100].std()
    own, bow = np.exp(at(wild) * rng.normal(size=len(t))), 0.5 * at(sway) + 0.65 * rng.normal(size=len(t))
    # Hairs stand in little groups of two or three that lie alike.
    more = np.repeat(np.arange(len(t)), rng.poisson(TUFT, len(t)))
    aside, along = NEAR_BY * 1e-3 * rng.normal(size=len(more)), 0.6 * NEAR_BY * 1e-3 * rng.normal(size=len(more))
    p = root[more] + aside[:, None] * np.cross(n[more], d[more]) + along[:, None] * d[more]
    t2, b2, _ = patch.nearest(p)
    mild = lambda deg, k: np.radians(deg) * rng.normal(size=k)
    turned = mild(4, len(more))
    d2 = np.cos(turned)[:, None] * d[more] + np.sin(turned)[:, None] * np.cross(n[more], d[more])
    t, b, d = np.r_[t, t2], np.r_[b, b2], np.r_[d, d2]
    own, bow = np.r_[own, own[more] * np.exp(0.18 * rng.normal(size=len(more)))], np.r_[bow, 0.8 * bow[more] + 0.6 * rng.normal(size=len(more))]
    mixed = rng.permutation(len(t))
    t, b, d, own, bow = t[mixed], b[mixed], d[mixed], own[mixed], bow[mixed]
    c = patch.tris[t]
    root, n = patch.at(t, b)
    d = unit(d - (d * n).sum(1, keepdims=True) * n)
    N = len(t)
    stout = rng.normal(size=N)  # the stouter ones are the longer ones
    length = at(long * longer) * own * np.exp(0.3 * UNEVEN * stout)
    X = unit(h.x[c[:, 1]] - h.x[c[:, 0]])
    Z = unit(np.cross(X, h.x[c[:, 2]] - h.x[c[:, 0]]))
    V = np.cross(Z, X)
    turn = np.arctan2((d * V).sum(1), (d * X).sum(1))
    radius = 0.5 * at(thick) * np.exp(UNEVEN * stout - 0.5 * UNEVEN**2)
    lift = np.radians(np.clip(rng.gamma(8.0, 1.75, N), 3, 40))
    bend = np.clip(bow * 0.28, -1.0, 1.0)
    # Its colour is that of the skin round its root, without the freckles.
    skin = np.log(np.maximum(h.colour(np.arange(sheet.n)), 1e-3))
    hue = at(sheet.spread(np.stack([skin[:, 0] - skin[:, 1], skin[:, 1] - skin[:, 2]], 1), 0.02 + bare, 3.0))
    return {"many": at(many), "hue": hue, "corner": c, "bary": b, "turn": turn, "length": np.clip(length, 0.4, 14), "radius": np.clip(radius, 1.0, 24.0), "lift": lift, "bend": bend, "root": root, "normal": n, "way": d}


def write(folder: Path, sheet: Sheet, hair: dict, on: dict, about: dict) -> int:
    """Twenty bytes a hair, as the graphics card reads them: the three corners of the skin it stands between, 17 bits each, and beside them its place there, length and rise,
    and turn; then thickness, bend, a number of its own, and how much redder than green and greener than blue the skin there is; last its place in the skin's layout."""
    h = sheet.head
    c = h.glb_of[hair["corner"]].astype(np.uint32)
    q = lambda a, lo, hi, bits: np.clip(np.rint((np.asarray(a) - lo) / (hi - lo) * (2**bits - 1)), 0, 2**bits - 1).astype(np.uint32)
    b = hair["bary"]
    # Parts of the body that a camera may leave out, each with its own run of hairs in mixed order.
    names = list(PLACES)
    x = hair["root"]
    here = lambda k: np.einsum("nk,nk->n", b, on[k][hair["corner"]])
    most = np.argmax([sum(here(k) for k in on if k not in BODY), here("neck"), here("upper arm"), here("forearm")], axis=0)
    right = (x[:, 0] <= 0).astype(int)
    part = np.where(most == 0, right, np.where(most == 1, 2, 3 + 2 * (most == 3) + right))
    order = np.argsort(part, kind="stable")
    A = np.zeros((len(c), 5), np.uint32)
    A[:, 0] = c[:, 0] | q(b[:, 1], 0, 1, 7) << 17 | q(b[:, 2], 0, 1, 7) << 24
    A[:, 1] = c[:, 1] | q(np.log(hair["length"]), np.log(0.4), np.log(14), 8) << 17 | q(hair["lift"], 0, 1.0, 7) << 25
    A[:, 2] = c[:, 2] | q((hair["turn"] % (2 * np.pi)), 0, 2 * np.pi, 10) << 17
    A[:, 3] = q(hair["radius"], 0, 25.6, 8) | q(hair["bend"], -1, 1, 8) << 8 | np.random.default_rng(3).integers(0, 64, len(c), dtype=np.uint32) << 16
    A[:, 3] |= q(hair["hue"][:, 0], 0, 1.5, 5) << 22 | q(hair["hue"][:, 1], 0, 1.5, 5) << 27
    uv = np.einsum("nk,nkc->nc", b, h.uv[hair["corner"]])
    A[:, 4] = q(uv[:, 0], 0, 1, 16) | q(uv[:, 1], 0, 1, 16) << 16
    A = A[order]
    count = np.bincount(part, minlength=len(names))
    first = np.r_[0, np.cumsum(count)[:-1]]
    area = np.bincount(part, np.repeat(1.0, len(part)) / np.maximum(hair["many"], 1.0), len(names)) * 1e4  # cm2
    runs = [{"name": n, "first": int(f), "count": int(k), "middle": x[part == i].mean(0).round(4).tolist(), "reach": round(float(np.linalg.norm(x[part == i] - x[part == i].mean(0), axis=1).max()), 4), "bone": PLACES[n][0], "least": round(min(1.0, ENOUGH_FAR * area[i] / k), 3)} for i, (n, f, k) in enumerate(zip(names, first, count)) if k]
    folder.mkdir(parents=True, exist_ok=True)
    data = A.astype("<u4").tobytes()
    for name, content in (("down.bin", data), ("down.json", json.dumps({**about, "version": FORM, "hairs": len(A), "bytes": len(data), "runs": runs}, indent=1).encode())):
        (folder / (name + ".new")).write_bytes(content)
    for name in ("down.bin", "down.json"):
        (folder / (name + ".new")).replace(folder / name)
    return len(data)


BODY = ("neck", "upper arm", "forearm")  # what the portrait of the face says nothing about
PLACES = {"face left": ("Head", 1), "face right": ("Head", -1), "neck": ("Neck", 0), "upper arm left": ("LeftArm", 1), "upper arm right": ("RightArm", -1), "forearm left": ("LeftForeArm", 1), "forearm right": ("RightForeArm", -1)}


def bare_skin(sheet: Sheet, character: str) -> np.ndarray:
    """1 where skin is bare of other hair, lips, eyes and the insides of mouth, nose and ears; 0 there and under the scalp."""
    h = sheet.head
    g = h.groups
    out = np.clip((g["skin_exterior"] - 0.9) / 0.1, 0, 1) * (1 - np.clip(20 * (g["eye_sockets"] + g["mouth_sock"]), 0, 1)) * (1 - ramp(0.3, 0.7, g["upper_lip"] + g["lower_lip"]))
    out *= 1 - np.clip(g["left_brow_region"] + g["right_brow_region"], 0, 1)
    return out * (1 - h.lining)


def unpacked(folder: Path, name: str, stem: str = "hair") -> np.ndarray | None:
    """One array out of what hair.py packed."""
    if not (folder / f"{stem}.json").is_file():
        return None
    v = json.loads((folder / f"{stem}.json").read_text())["arrays"].get(name)
    if v is None:
        return None
    raw = np.frombuffer(gzip.decompress((folder / f"{stem}.bin").read_bytes()), np.uint8)
    N = int(np.prod(v["shape"]))
    z = sum(raw[v["at"] + k * N : v["at"] + (k + 1) * N].astype(np.int64) << (8 * k) for k in range(v["planes"]))
    z = np.where(z & 1, -((z + 1) >> 1), z >> 1) if v.get("signed") else z
    z = z.reshape(v["shape"][-1] if len(v["shape"]) > 1 else 1, -1)
    z = np.cumsum(z, axis=1) if v.get("delta") else z
    return (z.T * v.get("step", 1)).reshape(v["shape"])


def clear_of_hair(sheet: Sheet, character: str, near: float = 2.0, far: float = 6.0) -> np.ndarray:
    """0 on the hairy part of the head, where the roots of this person's own hair are, 1 from `far` millimetres beyond them."""
    at = unpacked(OUT / character, "clump.uv")
    if at is None:
        return np.ones(sheet.n)
    h = sheet.head
    head = np.flatnonzero((h.groups["head"] > 0.5) & (h.groups["skin_exterior"] > 0.99))
    away = np.full((len(at), 2), 0)
    d, i = cKDTree(h.uv[head]).query(np.minimum(at, 1), k=1)
    d2, i2 = cKDTree(h.uv[head]).query(np.c_[at[:, 0], 1 - at[:, 1]], k=1)
    root = h.x[head[i if np.median(d) < np.median(d2) else i2]]
    del away
    gap = cKDTree(root).query(h.x)[0] * 1e3
    return ramp(near, far, gap)


def read(ws: Path, tag: str, character: str, folder: Path | None, sheet: Sheet, on: dict, bare: np.ndarray, only: list[str] | None, say, book: str = "") -> dict:
    """Everything the pictures say: the way of the hair from root to tip at every point (`way`), how sure that is, and in `told` the colour and what is worth knowing about it."""
    t0 = time.monotonic()
    seen, colour = from_book(character, book, sheet, only) if book else pictures(ws, tag, character, folder, sheet, say, only), np.ones(3)
    first = seen[0]["name"] if book else "face"
    flow = streams(sheet, on)
    say(f"[down] {len(seen)} pictures ({time.monotonic() - t0:.0f}s)")
    for p in seen:
        px = scale_of(sheet, p["at"], p["seen"])
        if px < 6:  # too coarse to show a hair
            p["sure"], p["line"], p["way"] = np.zeros(sheet.n), np.zeros(sheet.n), np.zeros((sheet.n, 3))
            say(f"[down] {p['name']}: left out, {px:.1f} pixels a mm")
            continue
        im = Image.open(p["file"]).convert("RGB")
        if p["name"] != first and px > ENOUGH:  # what is finer than that only costs time
            k = ENOUGH / px
            size = tuple(round(v * k) for v in im.size)
            p["at"], px, im = p["at"] * np.array(size) / im.size, ENOUGH, im.resize(size, Image.BOX if k < 0.5 else Image.LANCZOS)
        rgb = np.asarray(im)
        r = ways_of(read_lines(rgb, px))
        take = sampler(p["at"] / px / CELL - 0.5)
        angle = 0.5 * np.arctan2(take(r["two"].imag), take(r["two"].real))
        p["way"], ok = sheet.lying(np.stack([np.cos(angle), -np.sin(angle)], 1), p["at"], p["seen"], flow)
        p["sure"] = take(r["sure"]) * np.clip((p["seen"] - 0.25) / 0.4, 0, 1) * p["say"] * ok * bare
        p["line"] = take(r["strong"]) * 1e3
        if p["name"] == first:  # the sharpest one tells the colour
            there = np.zeros(rgb.shape[:2], np.uint8)
            q = np.rint(p["at"][p["sure"] > 0.5]).astype(int)
            there[q[:, 1], q[:, 0]] = 1
            colour = colour_of(rgb, px, cv2.dilate(there, np.ones((2 * round(1.2 * px) + 1,) * 2, np.uint8)))
        say(f"[down] {p['name']}: {px:.1f} pixels a mm, {1e4 * sheet.area[p['sure'] > 0.3].sum():.0f} cm2 with hair to be seen ({time.monotonic() - t0:.0f}s)")
    heed(sheet, seen, flow, say)
    way, sure, told = comb(sheet, seen, flow, say)
    line = np.sqrt(sum(p["sure"] * p["line"] ** 2 for p in seen) / np.maximum(sum(p["sure"] for p in seen), 1e-6))
    return {"way": way, "sure": sure, "line": line, "told": told | {"pictures": [str(p["file"].relative_to(ROOT)) for p in seen], "adds": np.round(colour, 3).tolist(), "colour": np.round(colour, 3).tolist()}}


def build(ws: Path, tag: str, character: str, folder: Path | None, seed: int = 5, out: Path | None = None, drawn: Path | None = None, rounds: int = 0, again: bool = False, only: list[str] | None = None, check: bool = False, say=print, book: str = "") -> dict:
    """rounds: how often the page is drawn beside the portrait to bring the hairs to the strength they have there. drawn: face_skin.png and face_ours.png that were made elsewhere.
    again: read the pictures once more, though they have been read for this very sculpt. check: write nothing, only compare the page with the portrait."""
    t0 = time.monotonic()
    glb = ROOT / "web/public/actors" / character / "character.glb"
    home = out or OUT / character
    sheet = Sheet(glb, shaved=bool(book))  # a book holds the shaved heads of sheet 6
    sha, kept = hashlib.sha256(glb.read_bytes()).hexdigest(), ws / tag / "down_field.npz"
    on = sites(sheet)
    bare = bare_skin(sheet, character) * clear_of_hair(sheet, character)
    old = dict(np.load(kept)) if kept.is_file() else {}
    if again or str(old.get("sha")) != sha or "told" not in old:
        got = read(ws, tag, character, folder, sheet, on, bare, only, say, book)
        old = {"sha": sha, "told": json.dumps(got["told"]), **{k: got[k].astype(np.float32) for k in ("way", "sure", "line")}}
        np.savez(kept, **old)
    way, told = old["way"].astype(float), json.loads(str(old["told"]))
    strength, length = (old[k].astype(float) if k in old else np.ones(sheet.n) for k in ("strength", "length"))

    def put() -> dict:
        hair = grow(sheet, way, on, bare, strength, length, np.random.default_rng(seed))
        about = {"character": character, "glb_sha256": sha, **told}
        covered = sheet.area * (bare > 0.5) * (np.maximum.reduce(list(on.values())) > 0.5)
        about["stack"] = round(float((hair["length"] * hair["radius"] * 2e-9).sum() / covered.sum()), 4)
        size = write(home, sheet, hair, on, about)
        np.savez(kept, **{**old, "told": json.dumps(told), "strength": strength.astype(np.float32), "length": length.astype(np.float32)})
        say(f"[down] {len(hair['root'])} hairs on {1e4 * covered.sum():.0f} cm2, {size / 1e6:.1f} MB ({time.monotonic() - t0:.0f}s)")
        return about

    if book:
        one = from_book(character, book, sheet, only)[0]
        face, name, cam = one["file"], one["name"], one["cam"]
    else:
        face, name, cam = folder / "master/second/face.png", "face", None
    if face.is_file() and (drawn or rounds or check):
        size = Image.open(face).size
        cam = cam or camera_of(json.loads((ROOT / "web/public/actors" / character / "targets.json").read_text())["face"])
        at, z = through(cam, sheet.head.x, size)
        h = sheet.head
        there = {"size": np.array(size), "at": at, "seen": in_sight(h.x, h.n, np.vstack([h.quads[:, [0, 1, 2]], h.quads[:, [0, 2, 3]]]), at, z, unit(cam[0] - h.x), size)}

        def beside() -> tuple[dict, dict]:
            page = {n: np.asarray(Image.open(drawn / f"face_{n}.png").convert("RGB")) for n in ("skin", "ours")} if drawn else shoot(character, home, name, book)
            three = {"photo": np.asarray(Image.open(face).convert("RGB").resize(page["ours"].shape[1::-1], Image.LANCZOS)), **page}
            return three, lines_in(sheet, there, three, way, bare)

        if check:
            three, m = beside()
            got = compare(sheet, m, three, on)
            for k, v in got.items():
                say(f"[down] {k:36s} {v:6.2f}   {LIMITS[k][0]} to {LIMITS[k][1]}{'   OUTSIDE' if k in outside(got) else ''}")
            return got
        for _ in range(max(rounds, 1)):
            if not drawn:
                put()
            three, m = beside()
            strength, length = settle(sheet, m, 1 - sum(on[k] for k in BODY), strength, length, say)
            c = np.array(told["colour"]) * np.clip(np.array(told["adds"]) / hue(three["skin"], three["ours"], m["at"][m["clear"] > 0.5]), 0.8, 1.25)
            told["colour"] = np.round(c / c.mean(), 3).tolist()
    return put()


# ---------------------------------------------------------------- as strong as in the photograph
MILD, EVEN = 0.9, 0.8  # of the light lines along the hair, and of all that is finer than a quarter of a millimetre, that the photograph shows: never more than hers


def shoot(character: str, home: Path, name: str = "face", book: str = "", high: int = 2400) -> dict[str, np.ndarray]:
    """The page beside the portrait, without the down that lies in `home` and with it."""
    import base64
    import io

    from .page import HOST, opened

    def ours(route) -> None:
        f = home / route.request.url.split("?")[0].rsplit("/", 1)[1]
        route.fulfill(status=200, content_type="application/json" if f.suffix == ".json" else "application/octet-stream", body=f.read_bytes())

    out = {}
    with opened("/lab/light/places.json", "true", (1500, 1000), 560) as page:
        page.route(re.compile(r"/lab/hair/[^/]+/down\.(json|bin)"), ours)
        page.goto(f"{HOST}/lab/beside.html?c={character}&photo={name}&light=Photograph&high={high}&keep=1{f'&book={book}&bald=1' if book else ''}", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')&&!!window.beside", timeout=540_000)
        if said := page.evaluate("beside.features.said"):
            raise RuntimeError(f"the page has faults: {said}")
        for name, on in (("skin", "false"), ("ours", "true")):
            url = page.evaluate(f"""async()=>{{beside.hold(true);const d=beside.stage.others.hair?.short?.down;if(!d)throw new Error('the page draws no down');
                d.show({on});beside.settle(.6);return beside.pair({high}).ours.toDataURL('image/png')}}""")
            out[name] = np.asarray(Image.open(io.BytesIO(base64.b64decode(url.split(",")[1]))).convert("RGB"))
    return out


def lines_in(sheet: Sheet, seen: dict, three: dict[str, np.ndarray], way: np.ndarray, bare: np.ndarray) -> dict:
    """What three pictures of one size show at every point of the skin (hers, the page without down, the page with it), as mean squares:
    line: light lines along the hair that lies there; far: long ones among them; fine: all that is finer than a quarter of a millimetre, of whatever shape.
    And `there`: how well the point is seen, `clear`: where hers shows hairs and ours do, too."""
    rows, columns = three["photo"].shape[:2]
    at = seen["at"] * np.array([columns, rows]) / seen["size"]
    px = scale_of(sheet, at, seen["seen"])
    d2 = sheet.shown(way, at, seen["seen"])
    angle = np.arctan2(-d2[:, 1], d2[:, 0]) % np.pi * WAYS / np.pi
    i = np.floor(angle).astype(int)
    f = angle - i
    w = np.stack([np.maximum(0, 1 - np.abs(o - f) / 1.5) for o in range(-1, 3)])
    take = sampler(at / px / CELL - 0.5)

    def along(rgb: np.ndarray, long: float) -> np.ndarray:
        there = np.stack([take(cv2.GaussianBlur(v, (0, 0), 3.0 / CELL)) for v in read_lines(rgb, px, long)["light"]])
        line = sum(w[o + 1] * there[(i + o) % WAYS, np.arange(sheet.n)] for o in range(-1, 3)) / w.sum(0)
        return np.maximum(line - np.median(there, 0), 0)

    def fine(rgb: np.ndarray) -> np.ndarray:  # the size that skin_even.py begins with
        v = light_of(rgb)
        v = np.abs(cv2.GaussianBlur(v, (0, 0), 0.06 * px) - cv2.GaussianBlur(v, (0, 0), 0.125 * px))
        v = cv2.GaussianBlur(np.minimum(v, 4 * np.median(v[v > 0])), (0, 0), 2.5 * px)
        return sampler(at)(v) ** 2

    out = {"at": at, "px": px} | {n: {k: g(v) for k, v in three.items()} for n, g in (("line", lambda v: along(v, LONG)), ("far", lambda v: along(v, 2.5 * LONG)), ("fine", fine))}
    n = out["line"]
    adds = n["ours"] - n["skin"]
    there = np.clip((seen["seen"] - 0.3) / 0.3, 0, 1) * (bare > 0.5)
    out["there"] = there * np.clip(adds / max(np.quantile(adds[there > 0.5], 0.3), 1e-12), 0, 1)
    out["clear"] = out["there"] * np.clip(n["photo"] / np.maximum(n["skin"], 1e-12) - 1.5, 0, 1) * np.clip(n["ours"] / np.maximum(n["skin"], 1e-12) - 1.2, 0, 1)
    return out


def long_ones(rgb: np.ndarray, m: dict) -> dict:
    """The lines that stand out by themselves where the hairs are clear to see."""
    on, s = near(rgb.shape, m["at"][m["clear"] > 0.5], 10), strokes(rgb, m["px"])
    q = np.clip(np.rint(s["at"]).astype(int), 0, [on.shape[1] - 1, on.shape[0] - 1])
    k = on[q[:, 1], q[:, 0]]
    return {n: v[k] for n, v in s.items()} | {"cm2": on.sum() / m["px"] ** 2 / 100}


def share_of_long(m: dict, which: str) -> np.ndarray:
    small = 1e-12
    return np.clip((m["far"][which] - m["far"]["skin"]) / np.maximum(m["line"][which] - m["line"]["skin"], small), 0.02, 1)


def settle(sheet: Sheet, m: dict, face: np.ndarray, strength: np.ndarray, length: np.ndarray, say=print) -> tuple[np.ndarray, np.ndarray]:
    """How strong and how long the hairs of each place of the face have to be, beside what is usual there, so that light lines along their way show as they do in the photograph."""

    def both(v: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
        """Spread over the face. What the lamp hides on one side of it is as it is on the other side."""
        x = sheet.head.x
        twin = cKDTree(x).query(x * [-1, 1, 1])[1]
        other = 0.3 * w[twin] * (1 - np.clip(w / 0.6, 0, 1))
        return sheet.spread((w * v + other * v[twin]) / np.maximum(w + other, 1e-9), w + other, mm)

    small = 1e-12
    hers, bald, mine = (m["line"][k] for k in ("photo", "skin", "ours"))
    more = np.maximum(MILD**2 * hers - bald, 0.05 * hers) / np.maximum(mine - bald, small)
    # In full light the lines of the skin hide those of the hair, and nothing can be told, but for places where there are more of them than in hers.
    sure = m["there"] * np.maximum(np.clip(MILD**2 * hers / np.maximum(bald, small) - 1, 0, 1), np.clip(mine / np.maximum(hers, small) - 1, 0, 1))
    # And all together may not make the skin rougher than EVEN of hers: the rest belongs to its pores and lines.
    f = [m["fine"][k] for k in ("photo", "skin", "ours")]
    most = np.maximum(EVEN**2 * f[0] - f[1], 0.05 * f[0]) / np.maximum(f[2] - f[1], small)
    sure = np.maximum(sure, m["there"] * (most < 1) * np.clip((f[2] - f[1]) / (0.1 * f[0]), 0, 1))
    more = np.log(strength) + 0.5 * np.log(np.clip(np.minimum(more, most), 0.06, 6.0))
    strong = np.where(face > 0.5, np.exp(np.clip(both(more, sure * 0.6, 3.0), np.log(0.15), np.log(5.0))), strength)
    # Long hairs show as long lines too, short ones hardly do.
    longer = np.clip(np.log(share_of_long(m, "photo") / share_of_long(m, "ours")), -0.7, 0.7)
    long = np.where(face > 0.5, np.exp(np.clip(both(np.log(length) + longer, m["clear"] * 0.6, 8.0), np.log(0.5), np.log(2.5))), length)
    mean = lambda v: np.average(v, weights=m["clear"] + 1e-9)
    say(f"[down] beside the portrait, where hers shows: lines along the hair {1e3 * np.sqrt(mean(hers)):.2f} hers, {1e3 * np.sqrt(mean(bald)):.2f} our skin alone, {1e3 * np.sqrt(mean(mine)):.2f} with down; "
        f"long ones among them {mean(share_of_long(m, 'photo')):.2f} hers, {mean(share_of_long(m, 'ours')):.2f} ours; now {mean(strong):.2f} times as strong and {mean(long):.2f} times as long as usual")
    return strong, long


# ---------------------------------------------------------------- does it still look like hers
LIMITS = {  # least and most; shares of what her photograph shows
    "lines along the hair": (0.55, 1.05), "where there are most, against hers": (0.0, 1.3), "single lines a cm2": (0.4, 1.1), "length of a line": (0.7, 1.5), "what a line adds in light": (0.7, 1.25),
    "finer than .25 mm, skin and down": (0.6, 1.0), "where that is most, against hers": (0.0, 1.15), "light of the skin round them": (0.98, 1.04), "off her way, degrees": (0.0, 25.0), "off her colour": (0.0, 0.12)}


def compare(sheet: Sheet, m: dict, three: dict, on: dict[str, np.ndarray]) -> dict[str, float]:
    """The page beside the portrait, in numbers. Places are the sites of anatomy, left and right, wherever hers shows hairs on half a square centimetre or more."""
    w, area, small = m["clear"], sheet.area, 1e-12
    mean = lambda v, k=1.0: float((v * w * area * k).sum() / max((w * area * k).sum(), small))
    ratio = lambda what, k=1.0: float(np.sqrt(mean(m[what]["ours"], k) / max(mean(m[what]["photo"], k), small)))
    parts = [on[s] * (sheet.head.x[:, 0] * side > 0) for s in on if s not in BODY for side in (-1, 1)]
    parts = [k for k in parts if (w * area * k).sum() > 0.5e-4]
    s = {k: long_ones(three[k], m) for k in ("photo", "ours")}
    clearest = lambda v: v["strong"] > np.quantile(v["strong"], 0.7)
    count = {k: (v["strong"] > 0.004).sum() / v["cm2"] for k, v in s.items()}
    adds = {k: np.median(v["adds"][clearest(v)], 0) for k, v in s.items()}
    take = sampler(m["at"] / m["px"] / CELL - 0.5)
    two = [(lambda r: take(r["two"].real) + 1j * take(r["two"].imag))(ways_of(read_lines(three[k], m["px"]))) for k in ("photo", "ours")]
    k = w > 0.5
    off = 0.5 * np.degrees(np.abs(np.angle(two[0][k] * np.conj(two[1][k]))))
    light = {n: np.exp(sampler(m["at"])(cv2.GaussianBlur(light_of(three[n]), (0, 0), 0.5 * m["px"]))) for n in ("skin", "ours")}
    return {"lines along the hair": ratio("line"), "where there are most, against hers": max((ratio("line", p) for p in parts), default=0.0), "single lines a cm2": count["ours"] / max(count["photo"], small),
            "length of a line": float(np.median(s["ours"]["long"][clearest(s["ours"])]) / np.median(s["photo"]["long"][clearest(s["photo"])])),
            "what a line adds in light": float(adds["ours"].mean() / adds["photo"].mean()), "finer than .25 mm, skin and down": ratio("fine"), "where that is most, against hers": max((ratio("fine", p) for p in parts), default=0.0),
            "light of the skin round them": mean(light["ours"]) / mean(light["skin"]), "off her way, degrees": float(np.average(off, weights=(w * area)[k])),
            "off her colour": float(np.abs(adds["ours"] / adds["ours"].mean() - adds["photo"] / adds["photo"].mean()).max())}


def outside(told: dict[str, float]) -> list[str]:
    return [k for k, v in told.items() if not LIMITS[k][0] <= v <= LIMITS[k][1]]


def near(shape: tuple, at: np.ndarray, reach: int) -> np.ndarray:
    """Where in a picture of this shape one of these places is no further off than `reach` pixels."""
    there = np.zeros(shape[:2], np.uint8)
    q = np.rint(at).astype(int)
    q = q[((q >= 0) & (q < [shape[1], shape[0]])).all(1)]
    there[q[:, 1], q[:, 0]] = 1
    return cv2.dilate(there, np.ones((2 * reach + 1,) * 2, np.uint8)) > 0


def hue(skin: np.ndarray, ours: np.ndarray, at: np.ndarray) -> np.ndarray:
    """What the clearest hairs of the page round these places (pixels) add to red, green and blue, as shares of the skin behind them, with a mean of 1."""
    table = film.scene(film.linear(np.arange(256)[:, None])).ravel().astype(np.float32)
    k = near(skin.shape, at, 10)
    b = np.maximum(table[skin[k]], 1e-4)
    more = (table[ours[k]] - b) / b
    c = np.median(more[more @ Y > np.quantile(more @ Y, 0.95)], 0)
    return c / c.mean()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--pictures", type=Path, help="the folder of the person's single pictures")
    ap.add_argument("--book", default="", help="in place of --pictures: the pictures and cameras of this file beside targets.json, such as close_ups")
    ap.add_argument("--rounds", type=int, default=0, help="how often the page is drawn beside the portrait to bring the hairs to the strength they have there; needs the page")
    ap.add_argument("--drawn", type=Path, help="a folder with face_skin.png and face_ours.png that were drawn elsewhere, in place of --rounds")
    ap.add_argument("--again", action="store_true", help="read the pictures once more, though they have been read for this very sculpt")
    ap.add_argument("--only", nargs="*", help="read only these pictures, for a trial: face")
    ap.add_argument("--check", action="store_true", help="write nothing; compare the page with the portrait and end with 1 where it leaves the limits")
    ap.add_argument("--out", type=Path, help="another folder than web/public/lab/hair/<id>, for a trial")
    a = ap.parse_args()
    if not a.pictures and not a.book:
        ap.error("either --pictures or --book")
    got = build(a.workspace.resolve(), a.tag, a.id, a.pictures and a.pictures.resolve(), book=a.book, out=a.out, drawn=a.drawn, rounds=a.rounds, again=a.again, only=a.only, check=a.check)
    if a.check and (bad := outside(got)):
        raise SystemExit(f"[down] outside its limits: {', '.join(bad)}")


if __name__ == "__main__":
    main()
