"""The folds a face makes, measured from the pictures of that person making faces.

    python -m thrum_pipeline.sculpt.joint.folds read workspace/studies/pictures/ciara --name ciara      normals of every picture, once
    python -m thrum_pipeline.sculpt.joint.folds build workspace/joint/ciara2 --tag v7 --name ciara-v7 --pictures workspace/studies/pictures/ciara
    python -m thrum_pipeline.sculpt.joint.folds films workspace/joint/ciara2 --tag v7 --name ciara-v7 --clips workspace/studies/pictures/ciara/*.mp4
        the same from films that `film_reader` has read, so that folds come and go with speech
    python -m thrum_pipeline.sculpt.joint.folds folded workspace/joint/ciara2 --tag v7 --name ciara-v7 --pictures workspace/studies/pictures/ciara
        which skin lies folded at rest, so that its shadow is not taken for colour

A photograph's normals (Sapiens2, the same that the body was sculpted from) are laid beside those of our own face making the same expression, seen
through the same lens. What the photograph has more, and did not have at rest already, are the folds. Nothing here is set by hand for one character.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import sparse
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from .form import shown
from . import eyes as eye_parts
from .expression_library import PICTURED, READS, picture_of
from .expressions import HOME, Pack

SIZE = 2048  # a face is read at this many pixels a side: about 0.09 mm each
KEPT = 1536  # and kept at this many
NORMALS = READS.parent / "normals"


def face_box(points: np.ndarray, unsure: np.ndarray) -> tuple[float, float, float]:
    """Middle and half side of a square around the face, from hairline to chin, in the pixels of the reading."""
    lo, hi = points.min(0), points.max(0)
    half = 0.62 * (hi - lo).max()
    return float((lo[0] + hi[0]) / 2), float(0.52 * lo[1] + 0.48 * hi[1] - 0.1 * half), float(0.52 * half)


def wanted(names, moods) -> list[str]:
    """The pictures whose folds are used: the resting face and the plain front view of each expression."""
    key = {e: k for k, e in PICTURED.items()}
    return [str(names[picture_of(names, k)]) for k in ("neutral", *(key[m] for m in moods))]


def stills(file: Path) -> dict:
    """The reader stores array shape (height, width). Cameras here use (x, y)."""
    with np.load(file) as data:
        r = dict(data)
    r["size"] = r["size"][::-1]
    return r


def read(folder: Path, name: str, only: list[str] | None = None, log=print) -> None:
    """Normals of every expression picture that has none yet, one file each: x and y of the normal in the camera's frame, and the square they cover."""
    from .closeup import predict
    from .estimate import Sapiens

    r = stills(READS / f"{name}.npz")
    NORMALS.mkdir(parents=True, exist_ok=True)
    mouths(folder, [str(n) for n in r["names"] if not only or str(n) in only], log)
    todo = [(i, str(n)) for i, n in enumerate(r["names"]) if not (NORMALS / f"{n}.npz").exists() and (not only or str(n) in only)]
    if only:
        todo.sort(key=lambda q: only.index(q[1]))
    if not todo:
        return
    net = Sapiens("normal", "1b")
    for i, n in todo:
        t = time.monotonic()
        file = folder / f"{n.removesuffix('_half')}.png"
        picture = Image.open(file if file.exists() else folder / f"{n}.png").convert("RGB")
        k = picture.width / float(r["size"][0])
        x, y, half = (v * k for v in face_box(r["points"][i], r["unsure"][i]))
        rgb = np.asarray(picture.crop([round(x - half), round(y - half), round(x + half), round(y + half)]).resize((SIZE, SIZE), Image.LANCZOS))
        p = (r["points"][i] * k - [x - half, y - half]) * SIZE / (2 * half)
        mask = np.zeros((SIZE, SIZE), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(p.astype(np.float32)).astype(np.int32), 1)
        got = predict(net, rgb, mask > 0)
        got = cv2.resize(got, (KEPT, KEPT), interpolation=cv2.INTER_AREA)
        got /= np.linalg.norm(got, axis=2, keepdims=True)
        np.savez_compressed(NORMALS / f"{n}.npz", n=np.rint(got[..., :2] * 32767).astype(np.int16), box=np.array([x, y, half]) / k)
        log(f"[folds] read {n} in {time.monotonic() - t:.0f}s", flush=True)
    net.close()


def from_sides(folder: Path, log=print) -> str | None:
    """The same expressions from three quarters, read together with their front pictures as a set of its own, because one head has to fit them all. Returns the name of the
    set (<folder>_sides), for `read` and `build`, or nothing for somebody of whom there are no such pictures. Read again only when a picture is new."""
    from . import face_reader
    from .expressions import PICTURED

    at = lambda k: next(iter(sorted(folder.glob(f"*_{k}_half.png")) or sorted(folder.glob(f"*_{k}.png"))), None)
    found = [f for k in ("neutral", *PICTURED) for v in ("", *(f"_{v}" for v in SIDES)) if (f := at(k + v))]
    if not any(f.stem.removesuffix("_half").endswith(tuple(f"_neutral_{v}" for v in SIDES)) for f in found):
        return None
    name = f"{folder.name}_sides"
    out = READS / f"{name}.npz"
    if not (out.exists() and {str(n) for n in np.load(out)["names"]} == {f.stem for f in found} and out.stat().st_mtime > max(f.stat().st_mtime for f in found)):
        np.savez_compressed(out, **face_reader.read(found, log))
    return name


def mouths(folder: Path, names: list[str], log=print) -> None:
    """Where each picture shows a mouth (lips, teeth, what is between them), one mask each beside its normals, for pictures that have none yet."""
    from .filmed import LOWER_LIP, TONGUE, parts

    file = lambda n: next(f for f in (folder / f"{n.removesuffix('_half')}.png", folder / f"{n}.png") if f.exists())
    todo = [n for n in names if not (NORMALS / f"{n}_mouth.png").exists()]
    if not todo:
        return
    with tempfile.TemporaryDirectory() as box:
        for n in todo:
            Image.open(file(n)).convert("RGB").resize((1024, 1024), Image.LANCZOS).save(Path(box) / f"{n}_film.jpg", quality=96)
        parts(Path(box), log)
        for n in todo:
            m = np.asarray(Image.open(Path(box) / f"{n}_film_parts.png"))
            Image.fromarray(np.where((m >= LOWER_LIP) & (m <= TONGUE), 255, 0).astype(np.uint8)).save(NORMALS / f"{n}_mouth.png")


def skin_there(name: str, spot: np.ndarray, lip: np.ndarray, px: float) -> np.ndarray:
    """0 to 1 for each texel: how surely the picture shows skin where our own face has skin. Where the lips of the two do not lie on each other, the picture's
    lips, or the dark of its open mouth, would come out as folds and shadows on our skin beside the mouth. spot: where each texel lies in the picture, in shares
    of its size; lip: 1 on our own lips; px: how much of that size a millimetre is."""
    if not (file := NORMALS / f"{name}_mouth.png").exists():
        return np.ones_like(lip)
    m = np.asarray(Image.open(file), np.float32) / 255
    mm = px * m.shape[1]
    m = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(BESIDE * mm) + 1,) * 2)), (0, 0), 0.4 * mm)
    at = (spot * m.shape[1] - 0.5).astype(np.float32)
    return 1 - cv2.remap(m, at[..., 0], at[..., 1], cv2.INTER_LINEAR) * (1 - np.clip(2 * lip, 0, 1))


class Sheet:
    """The window of the texture layout that holds the face, and what lies under each texel of it."""

    def __init__(self, skin, fine, window: tuple[float, float, float], size: int) -> None:
        from .expressions import body_vertices
        from .texture import atlas, fine_uv

        space = json.loads((HOME / "space.json").read_text())
        raw = (HOME / "space.bin").read_bytes()
        q = space["arrays"]["face"]
        self.face = np.frombuffer(raw, np.uint32, q["shape"][0], q["at"]).astype(np.int64)  # the body vertices that move
        _, quads1, src = body_vertices(skin, fine)
        self.src, self.size = src, size
        place = np.full(src.max() + 1, -1, np.int64)
        place[src[self.face]] = np.arange(len(self.face))
        q = place[quads1]
        uv = fine_uv(skin, fine, 1)
        uv = np.stack([(uv[..., 0] - window[0]) / window[2], 1 - ((1 - uv[..., 1]) - window[1]) / window[2]], -1)
        inside = (q >= 0).all(1) & (uv > -0.02).all((1, 2)) & (uv < 1.02).all((1, 2))
        self.quads, self.uv = q[inside], uv[inside]
        self.all = q[(q >= 0).all(1)]  # also what lies outside the window
        self.edge = np.unique(q[(q < 0).any(1)])[1:]  # the last vertices that move, before skin that does not
        self.rc, self.under, self.w = atlas(self.quads, self.uv, size)
        self.on = np.zeros((size, size), bool)
        self.on[self.rc[:, 0], self.rc[:, 1]] = True

    def spread(self, a: np.ndarray) -> np.ndarray:
        """Values at the moving vertices as a picture, zero where there is no face."""
        a = a.reshape(len(a), -1)
        out = np.zeros((self.size, self.size, a.shape[1]), np.float32)
        out[self.rc[:, 0], self.rc[:, 1]] = np.einsum("nk,nkc->nc", self.w, a[self.quads[self.under]])
        return out

    def normals(self, x: np.ndarray) -> np.ndarray:
        """Smooth normals at the moving vertices of one pose."""
        a, b, c, d = (x[self.quads[:, k]] for k in range(4))
        n = np.cross(c - a, d - b)
        out = np.zeros_like(x)
        for k in range(4):
            np.add.at(out, self.quads[:, k], n)
        return out / np.maximum(1e-12, np.linalg.norm(out, axis=1, keepdims=True))


def lens(r: dict, i: int, frame: tuple) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """The camera of picture i in the character's own resting body: turn, place, focal length, middle."""
    k, Q, t = frame
    R = r["turn"][i] @ Q.T
    return R, k * r["place"][i] - R @ t, float(r["focal"]), np.asarray(r["size"], float) / 2


def through(x: np.ndarray, cam: tuple) -> np.ndarray:
    R, T, f, c = cam
    y = x @ R.T + T
    return f * y[:, :2] / y[:, 2:] + c


def carry(at: np.ndarray, move: np.ndarray, to: np.ndarray, reach: float | np.ndarray, sure: np.ndarray | None = None) -> np.ndarray:
    """A shift known at scattered places, spread smoothly to others: a weighted mean of what lies within about `reach`, in metres. Where places are further apart
    than that, as on the cheeks and along the jaw, it reaches as far as they do, or the skin would jump from one to the next. sure: how much each place counts."""
    d, j = cKDTree(at).query(to, k=16)
    far = np.maximum(reach if np.isscalar(reach) else reach[:, None], 0.75 * d[:, 3:4])
    w = np.exp(-((d / far) ** 2)) * (1 if sure is None else sure[j]) + 1e-9
    return (w[..., None] * move[j]).sum(1) / w.sum(1)[:, None]


def unforced(move: np.ndarray, x: np.ndarray, quads: np.ndarray, still: np.ndarray, most: float = 0.3, rounds: int = 400) -> np.ndarray:
    """The same shift (mm) without places where it would pull or squeeze the skin of pose x (metres) by more than `most` of its length: what is too much there goes to the
    skin around, as skin does it. Found points at the edge of the face are wrong by a millimetre or two, each its own way, and that crumples the outline."""
    e = np.unique(np.sort(np.concatenate([quads[:, [k, (k + 1) % 4]] for k in range(4)] + [quads[:, [0, 2]], quads[:, [1, 3]]]), 1), axis=0)
    long, out = 1e3 * np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1), move.copy()
    out[still] = 0
    for _ in range(rounds):
        d = out[e[:, 1]] - out[e[:, 0]]
        far = np.linalg.norm(d, axis=1)
        bad = np.flatnonzero(far > most * np.maximum(long, 0.05))
        if not len(bad):
            break
        step = (0.5 * (1 - most * long[bad] / far[bad]))[:, None] * d[bad]
        many = np.bincount(e[bad].ravel(), minlength=len(out))
        for c in range(3):
            out[:, c] += (np.bincount(e[bad, 0], step[:, c], len(out)) - np.bincount(e[bad, 1], step[:, c], len(out))) / np.maximum(many, 1) * 1.5
        out[still] = 0
    return out


def level(gx: np.ndarray, gy: np.ndarray, w: np.ndarray, wide: float) -> np.ndarray:
    """The height whose slopes come nearest to the given ones, each as far as it is trusted. Nothing wider than about `wide` texels survives."""
    n = len(w)
    if n > 300 and wide > 16:  # the broad part on a coarser grid first, then only what that leaves
        half = lambda a: cv2.resize(a.astype(np.float32), (n // 2, n // 2), interpolation=cv2.INTER_AREA)
        sure = half(w)
        mean = lambda g: half(g * w) / np.maximum(sure, 1e-3)
        broad = cv2.resize(level(2 * mean(gx), 2 * mean(gy), sure, wide / 2).astype(np.float32), (n, n), interpolation=cv2.INTER_CUBIC)
        by, bx = np.gradient(broad)
        return broad + level(gx - bx, gy - by, w, 6)
    ix = np.arange(n * n).reshape(n, n)
    wx, wy = np.minimum(w[:, 1:], w[:, :-1]), np.minimum(w[1:], w[:-1])
    a, b = np.r_[ix[:, :-1].ravel(), ix[:-1].ravel()], np.r_[ix[:, 1:].ravel(), ix[1:].ravel()]
    k, g = np.r_[wx.ravel(), wy.ravel()], np.r_[(gx[:, 1:] + gx[:, :-1]).ravel(), (gy[1:] + gy[:-1]).ravel()] / 2
    use = k > 1e-4
    a, b, k, g = a[use], b[use], k[use], g[use]
    D = sparse.csr_matrix((np.r_[-np.ones(len(a)), np.ones(len(a))], (np.tile(np.arange(len(a)), 2), np.r_[a, b])), (len(a), n * n))
    A = D.T @ sparse.diags(k) @ D + sparse.diags(np.where(w.ravel() > 1e-4, w.ravel(), 1.0) * (1 / wide) ** 2 + 1e-6)
    h, _ = cg(A, D.T @ (k * g), rtol=5e-4, maxiter=600, M=sparse.diags(1 / A.diagonal()))
    return h.reshape(n, n)


def similar(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Size, turn and shift that bring points a nearest to points b."""
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    U, s, Vt = np.linalg.svd(((b - mb) * w[:, None]).T @ (a - ma))
    e = np.array([1, 1, np.sign(np.linalg.det(U @ Vt))])
    Q = U @ np.diag(e) @ Vt
    k = float((s * e).sum() / (w * ((a - ma) ** 2).sum(1)).sum())
    return k, Q, mb - k * Q @ ma


def mouth(skin, fine, sheet: Sheet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each moving vertex: how far to the upper lip's side (+) or the lower one's (-) it counts, in metres; 0 to 1 how near the lips it is; and where
    along the seam it lies (sideways, metres) with how much it belongs to the rim there. Found on the head model's average face, so the same for everybody."""
    from .expression_library import Places

    p = Places.find(skin)
    base, at, g = p.mean[skin.index], lambda n: p.mean[p.at[n]], skin.groups
    ends = [at("mouthRight"), at("mouthLeft")]
    line = np.array(sorted([*ends, *((at(f"rimUp{i}") + at(f"rimLow{i}")) / 2 for i in range(7))], key=lambda q: q[0]))
    side = np.where(g["upper_lip"] > 0.5, 1.0, np.where(g["lower_lip"] > 0.5, -1.0, np.tanh((base[:, 1] - np.interp(base[:, 0], line[:, 0], line[:, 1])) / 0.0004)))
    fine_line = np.stack([np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, len(line)), line[:, c]) for c in range(3)], 1)
    near = np.exp(-((np.maximum(0, cKDTree(fine_line).query(base)[0] - 0.005) / 0.008) ** 2))
    corner = np.clip(np.linalg.norm(base[:, None] - np.array(ends)[None], axis=2).min(1) / 0.005, 0, 1)
    onto = fine.P[sheet.src[sheet.face]]
    rim = np.exp(-((cKDTree(fine_line).query(base)[0] / 0.0035) ** 2))
    return onto @ (0.014 * side * near * corner), np.clip(onto @ near, 0, 1), np.stack([onto @ base[:, 0], np.clip(onto @ rim, 0, 1)], 1)


KNOTS = 5  # places along a brow, from its inner end to its outer one


class Brows:
    """The two brows of one person, found in the resting picture. The head model only says roughly where brows are; whose they are says the picture."""

    def __init__(self, skin, fine, sheet: Sheet, calm: np.ndarray, step: float, log=print) -> None:
        from .expression_library import Places

        p = Places.find(skin)
        onto = fine.P[sheet.src[sheet.face]]
        x, y = (onto @ p.mean[skin.index][:, :2]).T * 1e3
        places = [[p.mean[p.at[f"brow{n}{side}"]][:2] * 1e3 for n in ("In", "Mid", "Out")] for side in ("Left", "Right")]
        f = sheet.on.astype(np.float32)
        soft = lambda a, mm: cv2.GaussianBlur(a * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-3)
        dark = soft(calm, 6) - soft(calm, 1)
        rough = np.sqrt(soft((calm - soft(calm, 0.6)) ** 2, 1.2))  # a shaded eye socket is dark too, but smooth
        ease = lambda v: np.clip(v, 0, 1) ** 2 * (3 - 2 * np.clip(v, 0, 1))
        self.carry, self.near = np.zeros((len(x), 2 * KNOTS)), np.zeros(len(x))  # how much each place takes a vertex along; how much a vertex is brow
        self.off = np.zeros((len(x), 2))  # how far below the middle of its brow each vertex lies, mm, for the left brow and the right one
        for k, (a, b, c) in enumerate(places):
            out = np.sign(a[0]) * x
            ends = sorted((abs(a[0]), abs(c[0])))
            line = np.polyfit([abs(a[0]), abs(b[0]), abs(c[0])], [a[1], b[1], c[1]], 2)
            along, below = (out - ends[0]) / (ends[1] - ends[0]), np.polyval(line, np.clip(out, ends[0] - 4, ends[1] + 4)) - y
            # The darkest band from end to end, 3 mm above that line to 13 below, that never climbs or falls steeply.
            am, bm = sheet.spread(np.stack([along, below], 1)).transpose(2, 0, 1)
            ts, ss = np.linspace(0, 1, 25), np.arange(-3, 13.1, 0.5)
            v, u = np.nonzero(sheet.on & (am > -0.05) & (am < 1.05) & (bm > -5) & (bm < 15))
            i, j = np.rint(am[v, u] * 24).clip(0, 24).astype(int), np.rint((bm[v, u] + 3) * 2)
            ok = (j >= 0) & (j < len(ss))
            score = np.zeros((25, len(ss)), np.float32)
            for what in (dark, rough):
                many, total = np.zeros(score.shape), np.zeros(score.shape)
                np.add.at(many, (i[ok], j[ok].astype(int)), 1)
                np.add.at(total, (i[ok], j[ok].astype(int)), what[v[ok], u[ok]])
                mean = cv2.GaussianBlur((total / np.maximum(many, 1)).astype(np.float32), (0, 0), 1.2)
                score += (mean - mean.mean(1, keepdims=True)) / (mean.std() + 1e-6)
            best, came = score[0].copy(), []
            for t in range(1, 25):
                way = best[None] - 0.25 * (ss[:, None] - ss[None]) ** 2
                came.append(way.argmax(1))
                best = way.max(1) + score[t]
            path = [int(best.argmax())]
            for back in reversed(came):
                path.append(int(back[path[-1]]))
            own = np.interp(np.clip(along, 0, 1), ts, np.convolve(np.pad(ss[path[::-1]], 2, "edge"), np.ones(5) / 5, "valid"))
            log(f"[folds] {('left', 'right')[k]} brow lies {own[np.abs(along) < .05].mean():.1f}, {own[np.abs(along - .5) < .05].mean():.1f} and {own[np.abs(along - 1) < .05].mean():.1f} mm below the head model's (inner end, middle, outer end)", flush=True)
            past = np.maximum(0, np.maximum(-along, along - 1)) * (ends[1] - ends[0])
            far = np.hypot(below - own, past)
            self.off[:, k] = below - own
            mine = ease((out + 6) / 12)  # between the brows one gives way to the other
            hat = np.maximum(0, 1 - np.abs(np.clip(along, 0, 1)[:, None] * (KNOTS - 1) - np.arange(KNOTS)))
            self.carry[:, k * KNOTS : (k + 1) * KNOTS] = hat * (ease((17 - far) / 9) * mine)[:, None]
            self.near = np.maximum(self.near, ease((7.5 - far) / 3) * (out > 0))


def unwrap(picture: np.ndarray, spot: np.ndarray, sheet: Sheet) -> np.ndarray:
    """A picture laid out as skin, grey: `spot` says where in it each moving vertex lies, in shares of its width."""
    at = (sheet.spread(spot) * picture.shape[1] - 0.5).astype(np.float32)
    return cv2.remap(picture, at[..., 0], at[..., 1], cv2.INTER_LINEAR) * sheet.on


def square_to(off: np.ndarray, sheet: Sheet, step: float) -> np.ndarray:
    """For each texel the way that leads straight down from each brow, as a direction on the sheet: rows, columns, brow, (right, down)."""
    f = sheet.on.astype(np.float32)
    out = []
    for m in sheet.spread(off).transpose(2, 0, 1):
        m = cv2.GaussianBlur(m * f, (0, 0), 1.5 / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), 1.5 / step), 1e-3)
        g = np.stack(np.gradient(m)[::-1], -1)
        out.append(g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6))
    return np.stack(out, 2).astype(np.float32)


def follow(calm: np.ndarray, now: np.ndarray, carry_: np.ndarray, down: np.ndarray, near: np.ndarray, on: np.ndarray, step: float) -> tuple[np.ndarray, float, float]:
    """The same skin in two pictures, laid out alike. How many texels each place along the brows has slipped down in the second one, square to its brow, and how
    alike the brows (`near`) look before and after. Along a brow one hair looks like the next, so that part is left to the found points."""
    f = on.astype(np.float32)
    soft = lambda a, mm: cv2.GaussianBlur(a * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-3)

    def band(g, fine_mm, broad_mm):
        d = soft(g, fine_mm) - soft(g, broad_mm)
        return (d / (np.sqrt(soft(d * d, 1.3 * broad_mm)) + 1.5) * f).astype(np.float32)

    v, u = np.nonzero((near > 0.2) & on)
    n = carry_.shape[2] // 2
    way = carry_[v, u][:, None] * down[v, u][:, np.repeat([0, 1], n)].transpose(0, 2, 1)  # texel, (right, down), place
    K = np.zeros(2 * n)
    D = np.zeros((0, 2 * n))
    for k in (0, n):  # neighbours along one brow go about the same way
        D = np.vstack([D, np.eye(2 * n)[k + 1 : k + n] - np.eye(2 * n)[k : k + n - 1]])
    stiff = (step / 2.0) ** 2 * np.eye(2 * n) + (step / 1.2) ** 2 * D.T @ D  # expected: 2 mm for a place, 1.2 mm between two
    likeness = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    for fine_mm, broad_mm in ((2.0, 9.0), (1.2, 7.0), (0.7, 7.0)):
        A, B = band(calm, fine_mm, broad_mm), band(now, fine_mm, broad_mm)
        gy, gx = np.gradient(B)
        a = A[v, u]
        each = step**2 / (3.0 * fine_mm) ** 2  # texels nearer than that say the same thing twice
        for _ in range(14):
            go = way @ K
            at = lambda q: map_coordinates(q, [v + go[:, 1], u + go[:, 0]], order=1, mode="nearest")
            miss = at(B) - a
            w = each * near[v, u] / (1 + (miss / 1.0) ** 2) ** 2 / 0.4**2
            J = way[:, 0] * at(gx)[:, None] + way[:, 1] * at(gy)[:, None]
            move = np.linalg.solve((J * w[:, None]).T @ J + stiff, -(J * w[:, None]).T @ miss - stiff @ K)
            K += move * min(1, 1.5 / step / max(1e-9, np.abs(move).max()))
            if np.abs(move).max() * step < 0.01:
                break
    before, after = likeness(a, B[v, u]), likeness(a, at(B))
    return (K if after > before + 0.01 else 0 * K), before, after


def keep_shut(move: np.ndarray, before: np.ndarray, apart: np.ndarray, seam: np.ndarray) -> np.ndarray:
    """A correction that leaves closed lips closed. Where they touch at rest, upper and lower have to go the same way from there, all in all: `before` is how far
    the expression itself has moved them, and what it has parted is brought together again, half by each."""
    knots = np.linspace(-0.03, 0.03, 61)
    x, rim = seam.T
    mean = []
    for s in (1, -1):
        w = np.exp(-(((x[None] - knots[:, None]) / 0.0015) ** 2)) * np.where(s * apart > 0.002, rim**6, 0)
        mean.append((w @ (before + move)) / np.maximum(w.sum(1), 1e-9)[:, None])
        mean[-1][w.sum(1) < 1e-3] = np.nan
    up, low = mean
    seen = ~np.isnan(up[:, 0]) & ~np.isnan(low[:, 0])
    at = lambda v: np.stack([np.interp(x, knots[seen], v[seen, c]) for c in range(3)], 1)
    both, own = at((up + low) / 2), np.where(apart[:, None] >= 0, at(up), at(low))
    sure = np.clip(np.abs(apart) / 0.004, 0, 1)  # near the corners the two are one already
    return move + (both - own) * (rim * sure)[:, None]


class Seen:
    """The pictures of one person, seen from the resting body of their character."""

    def __init__(self, skin, fine, sheet: Sheet, r: dict, rest: np.ndarray) -> None:
        from .expression_library import HEAD

        d = np.load(HEAD, allow_pickle=True)
        mean, shape, face, W = (d[k].astype(np.float64) for k in ("template_vertex_positions", "vertex_identity_basis", "expression_basis", "skinning_weights"))
        head, body = skin.adapter.compute_head_correspondence()
        to = np.full(skin.adapter.num_vertices, -1)
        to[skin.index] = np.arange(len(skin.index))
        first = np.full(sheet.src.max() + 1, -1)
        first[sheet.src[sheet.face]] = np.arange(len(sheet.face))
        self.names = [str(n) for n in r["names"]]
        self.calm = next(i for i, n in enumerate(self.names) if n.endswith(("_neutral_half", "_neutral")))
        # Lay the head that the reading found over the sculpted one, by the skin of the front that hardly moves.
        at = to[body]
        ok = (at >= 0) & ((W[1] + W[2] + W[3])[head] > 0.97)
        ok[ok] &= first[at[ok]] >= 0
        h = (mean + np.tensordot(r["beta"], shape, 1) + np.tensordot(r["psi"][self.calm], face, 1))[head[ok]]
        x = rest[first[at[ok]]]
        front = x[:, 2] > np.quantile(x[:, 2], 0.35)
        w = front.astype(float) + 1e-9
        for _ in range(12):
            self.frame = similar(h, x, w)
            k, Q, t = self.frame
            w = front / (1 + (np.linalg.norm(k * h @ Q.T + t - x, axis=1) / 0.0025) ** 2) ** 2 + 1e-9
        # The found points that sit on skin, as places among the moving vertices.
        seat = dict(zip(head.tolist(), at.tolist()))
        self.mark = np.array([first[seat[int(v)]] if seat.get(int(v), -1) >= 0 else -1 for v in r["index"]])
        self.r = r
        self.apart, self.lips, self.seam = mouth(skin, fine, sheet)

    def camera(self, i: int, x: np.ndarray, calm: np.ndarray, log=print) -> tuple[tuple, np.ndarray, np.ndarray, float]:
        """The lens of picture i for the pose x of our face, settled by the points that the expression hardly moves. Also what is then left, in mm across
        the picture (right, down), at each found point (nan where there is none), and how many pixels a millimetre has."""
        R, T, f, c = lens(self.r, i, self.frame)
        ok = np.flatnonzero(self.mark >= 0)
        v, p = self.mark[ok], self.r["points"][i][ok]
        mid = x[v].mean(0)
        px = f / ((x[v] @ R.T + T)[:, 2].mean() * 1e3)
        sure = np.minimum(1, 0.7 / np.maximum(self.r["unsure"][i][ok] / px, 0.05)) / (1 + (np.linalg.norm(x[v] - calm[v], axis=1) / 0.0015) ** 2)

        def cam(a):
            G = Rotation.from_rotvec(a[:3]).as_matrix()
            return R @ G, T + R @ (mid - G @ mid) + a[3:] * 1e-3, f, c

        miss = lambda a: ((through(x[v], cam(a)) - p) / px * np.sqrt(sure)[:, None]).ravel()
        found = cam(least_squares(miss, np.zeros(6), loss="soft_l1", f_scale=0.5, x_scale=[0.01, 0.01, 0.01, 1, 1, 10]).x)
        left = np.full((len(self.mark), 2), np.nan)
        left[ok] = (p - through(x[v], found)) / px
        far = np.linalg.norm(left[ok], axis=1)
        log(f"[folds] {self.names[i]}: our face lies {np.sqrt((far**2).mean()):.2f} mm from the picture's points, median {np.median(far):.2f}", flush=True)
        return found, left, px

    def everywhere(self, left: np.ndarray, x: np.ndarray, reach: float = 0.005, sure: np.ndarray | None = None) -> np.ndarray:
        """What is left at the found points, spread to every moving vertex. Points that disagree with all their neighbours are left out. sure: how much each counts."""
        ok = np.flatnonzero(~np.isnan(left[:, 0]))
        x = np.c_[x, self.apart]  # what happens to the upper lip says nothing about the lower one, however close they are
        at, move = x[self.mark[ok]], left[ok]
        near = cKDTree(at).query(at, k=7)[1][:, 1:]
        odd = np.linalg.norm(move - np.median(move[near], axis=1), axis=1)
        keep = odd < max(0.9, 4 * np.median(odd))
        return carry(at[keep], move[keep], x, reach * (1 - 0.45 * self.lips), None if sure is None else sure[ok][keep])


BESIDE = 1.0  # millimetres beside the red of a photograph's lips that still belong to them: their rim, and the dark line that goes on from their corners
DARK = 2.6  # how much darker (natural logarithm, before the page's film curve) a valley of the skin is for each millimetre: read from the pictures of two people


def lit(file: Path | np.ndarray, spot: np.ndarray, blur: float) -> np.ndarray:
    """The light a photograph shows at each texel, as a logarithm; `blur` in shares of its width."""
    from .portrait import scene

    rgb = file if isinstance(file, np.ndarray) else np.asarray(Image.open(file).convert("RGB"))
    at = (spot * rgb.shape[1] - 0.5).astype(np.float32)
    rgb = cv2.GaussianBlur(rgb, (0, 0), max(0.3, blur * rgb.shape[1]))
    return np.log(np.maximum(scene(cv2.remap(rgb, at[..., 0], at[..., 1], cv2.INTER_LINEAR)) @ [0.2126, 0.7152, 0.0722], 0.01)).astype(np.float32)


def lamp(light: np.ndarray, n: np.ndarray, w: np.ndarray):
    """The light a picture was taken in, read from the face itself: how much (as a logarithm) falls on skin that faces any way. Nine numbers are enough,
    because light on matt skin changes that gently. Brows, lips and freckles do not fit the rest and count for little."""
    nine = lambda n: np.stack([np.ones(n.shape[:-1]), n[..., 0], n[..., 1], n[..., 2], n[..., 0] * n[..., 1], n[..., 1] * n[..., 2], n[..., 0] * n[..., 2], n[..., 0] ** 2 - n[..., 1] ** 2, 3 * n[..., 2] ** 2 - 1], -1)
    use = w > 0.5
    A, b = nine(n[use])[::7], np.exp(light[use])[::7]
    k, few = np.ones(len(b)), 1e-3 * len(b) * np.diag([0, 0, 0, 0, 1, 1, 1, 1, 1.0])
    for _ in range(12):
        c = np.linalg.solve((A * k[:, None]).T @ A + few, (A * k[:, None]).T @ b)
        k = 1 / (1 + ((A @ c / b - 1) / 0.08) ** 2) ** 2
    low = 0.05 * float(np.median(b))
    return lambda n: np.log(np.maximum(nine(n) @ c, low))


def lashes(sheet: Sheet, x0: np.ndarray, skin, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where lashes lie over the skin above and below the eyes, and which way they run there on the sheet, as an angle."""
    g = skin.groups
    edge = x0[skin.cavity & (g["left_orbital_region"] + g["right_orbital_region"] + g["eye_sockets"] > 0.5)]
    away = sheet.spread(rest - edge[cKDTree(edge).query(rest)[1]])
    P = sheet.spread(rest)
    du, dv = np.zeros_like(P), np.zeros_like(P)
    du[:, 1:-1], dv[1:-1] = (P[:, 2:] - P[:, :-2]) / 2, (P[2:] - P[:-2]) / 2
    along = lambda d: (away * d).sum(2) / np.maximum((d**2).sum(2), 1e-12)
    return (np.linalg.norm(away, axis=2) < 0.009) & (np.abs(away[..., 1]) > 0.45 * np.abs(away[..., 0])) & sheet.on, np.arctan2(along(dv), along(du))


def runs(line: np.ndarray, step: float) -> np.ndarray:
    """0 to 1: how much of a line there is around here, so that a crease fades out instead of ending in rags."""
    much = np.sqrt(cv2.GaussianBlur(line.astype(np.float32) ** 2, (0, 0), 1.5 / step))
    return cv2.GaussianBlur(np.clip((much - 0.025) / 0.05, 0, 1), (0, 0), 0.5 / step)


def creases(more: np.ndarray, w: np.ndarray, lash: tuple[np.ndarray, np.ndarray], step: float, known: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Out of what a photograph has darker than our own face in the same light: what forms a line of at least 3 mm. Freckles, pores and lashes go, creases stay.
    First only what every bit of such a line shares, which is smooth, then the whole darkness wherever a line runs. known (`runs`): where lines run in the photograph
    itself. Once our own face has most of a crease, what is left of it is too faint to be told for a line, and would be lost."""
    f = w.astype(np.float32) + 1e-4
    soft = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32) * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-4)
    dark = np.minimum(soft(more, 0.15) - soft(np.clip(more, -1, 1), 5.0), 0)
    size, out = int(round(3.0 / step)) | 1, np.zeros_like(dark)
    for k in range(16):
        t, c = np.pi * k / 16, size // 2
        way = (float(np.cos(t)) * c, float(np.sin(t)) * c)
        line = cv2.line(np.zeros((size, size), np.uint8), (round(c - way[0]), round(c - way[1])), (round(c + way[0]), round(c + way[1])), 1)
        got = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, line)
        out = np.minimum(out, np.where(lash[0] & (np.abs(np.cos(t - lash[1])) > 0.77), 0, got))
    here = runs(out, step) if known is None else np.maximum(runs(out, step), known)
    return out * w, np.minimum(soft(more, 0.15) - soft(np.clip(more, -1, 1), 7.0), 0) * here * w


def hidden(more: np.ndarray, dark: np.ndarray, w: np.ndarray, step: float) -> np.ndarray:
    """Out of the same darkness, less the creases (`dark`), what is broad: the sockets under lowered brows, the corner between cheek and nose. No slope
    explains it, because it is light that does not get in. It changes gently enough for the body's points to carry it. As a logarithm, 0 or less."""
    f = w.astype(np.float32) + 1e-4
    soft = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32) * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-4)
    a = np.clip(more, -1, 1)
    left = soft(a, 1.5) - soft(a, 25.0) - cv2.GaussianBlur(dark.astype(np.float32), (0, 0), 1.5 / step)
    return np.minimum(0, left + 0.03) * np.clip(2 * cv2.GaussianBlur(f, (0, 0), 3.0 / step), 0, 1)  # two pictures of the same skin differ by about 0.03


def agreed(said: np.ndarray, each: list[np.ndarray], trust: list[np.ndarray], step: float, upper: np.ndarray | float = 0.0) -> np.ndarray:
    """`said` (0 or less: how dark), but nowhere darker than what every side that sees a place well has of it, or has within 1.5 mm of it, because no two pictures lie
    on the skin more exactly than that. The lamps stay with the camera, so a shadow that a lip throws is in one picture only; a fold is dark from every side,
    because little light gets into it. upper: 0 to 1, where no lip throws a shadow. There 4 mm: two pictures of one expression are two faces that frown, and
    their creases on the forehead lie half a crease apart; compared place by place each would strike out the other's."""
    round_ = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm / step) + 1,) * 2)
    know = [np.clip((cv2.erode(t.astype(np.float32), round_(1.5)) - 0.3) / 0.4, 0, 1) for t in trust]
    least = lambda mm: np.minimum(np.max([cv2.GaussianBlur(cv2.erode(q.astype(np.float32), round_(mm)), (0, 0), 0.5 / step) - 9 * (1 - k) for q, k in zip(each, know)], 0), 0)
    return np.maximum(said, least(1.5) if np.ndim(upper) == 0 and upper == 0 else (1 - upper) * least(1.5) + upper * least(4.0))


def slopes(sheet: Sheet, x: np.ndarray, cam: tuple, shift: np.ndarray, px: float, file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How much the photograph rises over our own face for each texel to the right and down, in mm, and how squarely it saw the place."""
    q = np.load(file)
    xy = q["n"].astype(np.float32) / 32767
    photo = np.dstack([xy, np.sqrt(np.clip(1 - (xy**2).sum(2), 0, 1))])
    bx, by, half = q["box"]
    R = cam[0]
    P = sheet.spread(x)
    N = sheet.spread(sheet.normals(x))
    N /= np.maximum(1e-6, np.linalg.norm(N, axis=2, keepdims=True))
    spot = sheet.spread(through(x, cam) + shift * px)
    at = (spot - [bx - half, by - half]) * photo.shape[0] / (2 * half) - 0.5
    got = cv2.remap(photo, at[..., 0].astype(np.float32), at[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    # The reading has x right, y up, z towards the camera; the lens has y down and z away.
    n = (got * [1, -1, -1]) @ R
    away = sheet.spread(x) - (-R.T @ cam[1])
    away /= np.maximum(1e-9, np.linalg.norm(away, axis=2, keepdims=True))
    facing, straight = -(N * away).sum(2), -(n * away).sum(2)
    ease = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    trust = ease(0.22, 0.55, facing) * ease(0.12, 0.40, straight) * sheet.on
    # Along the surface of our own face, texel by texel.
    du, dv = np.zeros_like(P), np.zeros_like(P)
    du[:, 1:-1], dv[1:-1] = (P[:, 2:] - P[:, :-2]) / 2, (P[2:] - P[:-2]) / 2
    solid = cv2.erode(sheet.on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    du, dv = du - (du * N).sum(2, keepdims=True) * N, dv - (dv * N).sum(2, keepdims=True) * N
    dot = np.maximum(0.15, (n * N).sum(2))
    return -(n * du).sum(2) / dot * 1e3 * solid, -(n * dv).sum(2) / dot * 1e3 * solid, trust * solid


INSIDE = 0.25  # how much darker (log) it is for each millimetre that skin lies deeper than what is around it: light that does not get in
AROUND = 4.0  # millimetres that count as around


def leans(P: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What a height that rises by one from texel to texel, to the right and down, takes away from the way the skin faces. P: where the skin lies, mm."""
    u, v = np.zeros_like(P), np.zeros_like(P)
    u[:, 1:-1], v[1:-1] = (P[:, 2:] - P[:, :-2]) / 2, (P[2:] - P[:-2]) / 2
    E, F, G = (u * u).sum(2), (u * v).sum(2), (v * v).sum(2)
    good = (E * G - F * F > 1e-5) & (w > 0)
    det = np.where(good, E * G - F * F, 1)
    return (G[..., None] * u - F[..., None] * v) / det[..., None] * good[..., None], (E[..., None] * v - F[..., None] * u) / det[..., None] * good[..., None]


def tilted(N: np.ndarray, P: np.ndarray, h: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The way skin faces once it has a relief of so many mm that the points of the body know nothing of. The page's light sees it the same way."""
    U, V = leans(P, w)
    dx, dy = np.zeros_like(h), np.zeros_like(h)
    dx[:, 1:-1], dy[1:-1] = (h[:, 2:] - h[:, :-2]) / 2, (h[2:] - h[:-2]) / 2
    n = N - dx[..., None] * U - dy[..., None] * V
    return n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))


def combed(sign: np.ndarray, step: float, *of: np.ndarray, far: float = 2.5) -> list[np.ndarray]:
    """Each of `of`, averaged a few millimetres along the lines in `sign` and not across them, where there is a line. A fold runs smoothly along itself; what makes it ragged is
    freckles, pores and the picture's own mistakes."""
    s = cv2.GaussianBlur(sign.astype(np.float32), (0, 0), 0.6 / step)
    gx, gy = cv2.Sobel(s, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(s, cv2.CV_32F, 0, 1) / 8
    a, b, c = (cv2.GaussianBlur(q, (0, 0), 1.5 / step) for q in (gx * gx, gx * gy, gy * gy))
    clear = np.sqrt((a - c) ** 2 + 4 * b * b) / (a + c + 1e-6 * step**2)  # 0: no direction, 1: a line
    t = 0.5 * np.arctan2(2 * b, a - c) + np.pi / 2  # along the line
    way = np.dstack([np.cos(t), np.sin(t)]).astype(np.float32)
    y, x = np.mgrid[: s.shape[0], : s.shape[1]].astype(np.float32)
    many, stride = 10, 2.2 * far / 10 / step
    total, weight = [q.astype(np.float32).copy() for q in of], 1.0
    for sense in (1, -1):
        px, py, last = x.copy(), y.copy(), sense * way
        for k in range(1, many + 1):
            d = np.dstack([cv2.remap(way[..., i], px, py, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE) for i in (0, 1)])
            d *= np.where((d * last).sum(2) < 0, -1, 1)[..., None]
            px, py, last = (px + stride * d[..., 0]).astype(np.float32), (py + stride * d[..., 1]).astype(np.float32), d
            g = float(np.exp(-0.5 * (k * stride * step / far) ** 2))
            total, weight = [t_ + g * cv2.remap(q.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for t_, q in zip(total, of)], weight + g
    much = np.clip((clear - 0.45) / 0.35, 0, 1)
    return [much * t_ / weight + (1 - much) * q for t_, q in zip(total, of)]


def shaded(more: np.ndarray, falls, N: np.ndarray, P: np.ndarray, R: np.ndarray, w: np.ndarray, lines: np.ndarray, step: float, *, wide: float = 6.0, laps: int = 4, rounds: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Shape from light: how much higher or lower (mm) the skin has to lie around the creases for our own face, lit as the picture is, to have the lights and darks
    that the picture shows and ours lacks. Predicted normals round a fold off; the light in the picture itself does not. more: that difference (log); falls: light
    on skin that faces some way, in the camera's frame; N, P: how our skin faces and where it lies (mm); R: the camera's turn; lines: 0 to 1 where there are
    creases nearby. Only what is narrower than about `wide` millimetres. Returns the height, and the difference it explains."""
    from scipy.sparse.linalg import LinearOperator

    f = w.astype(np.float32) + 1e-4
    soft = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32) * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-4)
    a = np.clip(more, -1.2, 1.2)
    want = (soft(a, 0.45) - soft(a, wide)) * lines
    sure = np.clip(w * 2, 0, 1) * (0.25 + 0.75 * lines)
    dx = lambda h: np.pad((h[:, 2:] - h[:, :-2]) / 2, ((0, 0), (1, 1)))
    dy = lambda h: np.pad((h[2:] - h[:-2]) / 2, ((1, 1), (0, 0)))
    dxt = lambda g: (lambda v: np.pad(v, ((0, 0), (2, 0))) - np.pad(v, ((0, 0), (0, 2))))(g[:, 1:-1] / 2)
    dyt = lambda g: (lambda v: np.pad(v, ((2, 0), (0, 0))) - np.pad(v, ((0, 2), (0, 0))))(g[1:-1] / 2)
    U, V = leans(P, w)
    unit = lambda n: n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
    round_ = lambda h: h - cv2.GaussianBlur(h.astype(np.float32), (0, 0), AROUND / step)
    base, W = falls(N @ R.T), sure**2
    level_ = lambda q: np.clip(q, 0.02 / step**2, 4 / step**2)
    slope_u, slope_v = level_((U**2).sum(2)), level_((V**2).sum(2))
    h = np.zeros(more.shape, np.float32)
    for _ in range(laps):
        n = unit(N - dx(h)[..., None] * U - dy(h)[..., None] * V)
        light = falls(n @ R.T)
        g = np.stack([(falls(unit(n + 0.02 * e) @ R.T) - light) / 0.02 for e in np.eye(3)], 2)
        ju, jv = -(g * U).sum(2), -(g * V).sum(2)
        left = want - (light - base) - INSIDE * round_(h)  # what the present height does not explain yet
        J = lambda d: ju * dx(d) + jv * dy(d) + INSIDE * round_(d)
        Jt = lambda r: dxt(ju * r) + dyt(jv * r) + INSIDE * round_(r)
        # Slopes and bends are dear, so that single dots stay flat and folds come out round.
        hold = lambda d: STEEP * (dxt(slope_u * dx(d)) + dyt(slope_v * dy(d))) + BEND * cv2.Laplacian(cv2.Laplacian(d.astype(np.float32), cv2.CV_32F), cv2.CV_32F) / step**4 + (1e-3 + 0.05 * (1 - lines) + 1.0 * (w <= 0)) * d
        A = LinearOperator((h.size, h.size), matvec=lambda q: (lambda d: (Jt(W * J(d)) + hold(d)).ravel())(q.reshape(h.shape).astype(np.float32)), dtype=np.float32)
        d, _ = cg(A, (Jt(W * left) - hold(h)).ravel(), rtol=2e-2, maxiter=rounds)
        h = np.clip(h + d.reshape(h.shape), -2.5, 2.5).astype(np.float32)
    n = unit(N - dx(h)[..., None] * U - dy(h)[..., None] * V)
    return h, falls(n @ R.T) - base + INSIDE * round_(h)


BROAD = 40.0  # millimetres: a cheek that fills is this wide. Slopes add up over more than that to nonsense
LIPS, TURNED = (1.0, 3.5), (0.10, 0.45)  # millimetres from the red of the lips, and how squarely a place was seen, between which the height sets in
CARRIED = 2.5  # millimetres: what is finer than this would come out ragged if the points of the body carried it, because beside the mouth they lie up to 2.2 apart
BAND = 5.0  # millimetres: what is broader than about twice this is no fold
STEEP, BEND = 0.012, 0.0015  # what a slope of one and a bend of one in a millimetre cost, against a hundredth of light missed


def poses(name: str, want: list[dict]) -> np.ndarray:
    """Where the page's own code puts the moving vertices, in metres."""
    with tempfile.TemporaryDirectory() as box:
        (Path(box) / "in.json").write_text(json.dumps(want))
        subprocess.run(["node", str(ROOT / "web" / "lab" / "expressions" / "poses.mjs"), name, f"{box}/in.json", f"{box}/out.bin"], check=True)
        return np.fromfile(f"{box}/out.bin", np.float32).reshape(len(want), -1, 3).astype(np.float64)


def numbers(name: str, want: list[dict]) -> np.ndarray:
    """The page's own 112 face numbers, less those at rest, for poses as `poses` takes them: {"moods": {name: share}} or {"raw": [383 numbers]}."""
    def table(base: Path, key: str) -> np.ndarray:
        about = json.loads(base.with_suffix(".json").read_text())
        q = about["arrays"][key]
        return np.frombuffer(base.with_suffix(".bin").read_bytes(), q["type"], int(np.prod(q["shape"])), q["at"]).reshape(q["shape"]).astype(np.float64)

    pick, own = table(HOME / "space", "pick"), json.loads((HOME / name / "face.json").read_text())["own"]
    shapes = table(HOME / name / "face", "shapes").sum(1)  # of all parts of the face
    return np.stack([pick @ np.asarray(w["raw"]) if "raw" in w else sum((v * shapes[own.index(m)] for m, v in w.get("moods", {}).items()), np.zeros(len(pick))) for w in want])


def clear(skin, x0: np.ndarray, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """0 to 1 for each moving vertex, twice. First: 0 at the edges of the lids, in the ears and down the neck. Second: also at the edges of lips and nostrils,
    where the picture's normals and ours belong to different things."""
    ease = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    far = lambda k: cKDTree(x0[k]).query(rest)[0] * 1e3
    g, inner = skin.groups, skin.cavity
    eyes = inner & (g["left_orbital_region"] + g["right_orbital_region"] + g["eye_sockets"] > 0.5)
    ears = g["ears"] > 0.5
    head = np.flatnonzero(~inner)
    near = head[cKDTree(x0[head]).query(rest)[1]]
    still = np.isin(skin.lbs_idx.numpy(), [skin.joint[b] for b in skin.names if "head" in b or "jaw" in b or "eye" in b])
    held = (skin.lbs_w.numpy() * still).sum(1)[near]
    outer = ease(2.4, 4.4, far(eyes)) * ease(1.0, 6.0, far(ears)) * ease(0.6, 0.95, held)
    return outer, outer * ease(2.0, 4.5, far(inner & ~eyes))


def rims(skin, sheet: Sheet, x0: np.ndarray, eyes: dict, mark: np.ndarray, rest: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The found points on the front edge of each lid: which ones, and how far along the lid from the inner corner each sits."""
    out = {}
    for side in ("left", "right"):
        up, low = eye_parts.lid_edges(skin, x0, np.array(eyes[side]["centre"]), side)
        for name, k, other in (("up", up, low), ("low", low, up)):
            line, ok = cKDTree(x0[k]), np.flatnonzero(mark >= 0)
            d, j = line.query(rest[mark[ok]])
            e = cKDTree(x0[other]).query(rest[mark[ok]])[0]
            hit = (d < 0.0021) & (d < e)
            t = eye_parts.along(x0[k])[j[hit]]
            order = np.argsort(t)
            out[f"{side}_{name}"] = ok[hit][order], t[order]
    return out


def lid_line(points: tuple[np.ndarray, np.ndarray], left: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """What is left along one lid, across the picture, at the given places from corner to corner."""
    k, t = points
    good = ~np.isnan(left[k, 0])
    return np.stack([np.interp(knots, t[good], left[k][good][:, c]) for c in range(2)], 1)


# The same eye by a second finder (MediaPipe): inner corner, outer corner, upper lid and lower lid from the inner corner on.
LIDS = {"left": (362, 263, (398, 384, 385, 386, 387, 388, 466), (382, 381, 380, 374, 373, 390, 249)), "right": (133, 33, (173, 157, 158, 159, 160, 161, 246), (155, 154, 153, 145, 144, 163, 7))}


class Lids:
    """How high the lids stand over the line from corner to corner, in the photographs and on our own face. The dense finder has no point on the middle of an
    upper lid, where it moves most, so eyes that open wide opened too little."""

    def __init__(self, skin, x0: np.ndarray, eyes: dict, rest: np.ndarray, r: dict, files) -> None:
        from .rest_pose import Finder

        self.find, self.r, self.files, near = Finder(), r, files, cKDTree(rest)
        self.edge = {}
        for side in ("left", "right"):
            for name, k in zip(("up", "low"), eye_parts.lid_edges(skin, x0, np.array(eyes[side]["centre"]), side)):
                self.edge[f"{side}_{name}"] = near.query(x0[k])[1], eye_parts.along(x0[k])

    @staticmethod
    def over(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """How far along from a to b points lie, 0 to 1, and how high above that line."""
        wide = np.linalg.norm(b - a)
        way = (b - a) / wide
        up = np.array([way[1], -way[0]]) * np.sign(way[0])
        return (p - a) @ way / wide, (p - a) @ up

    def photograph(self, i: int, px: float) -> dict:
        """Height of each lid, mm, as places along it."""
        rgb = Image.open(self.files(i)).convert("RGB")
        k = rgb.width / float(self.r["size"][0])
        x, y, half = (v * k for v in face_box(self.r["points"][i], self.r["unsure"][i]))
        half *= 1.35
        n = 1200
        p = self.find(np.asarray(rgb.crop([round(x - half), round(y - half), round(x + half), round(y + half)]).resize((n, n), Image.LANCZOS))) * 2 * half / n / k / px
        return {f"{side}_{name}": self.over(p[list(ids)], p[a], p[b]) for side, (a, b, up, low) in LIDS.items() for name, ids in (("up", up), ("low", low))}

    def ours(self, x: np.ndarray, cam: tuple, px: float) -> dict:
        q = through(x, cam) / px
        return {k: self.over(q[v], q[v[0]], q[v[-1]]) for k, (v, _) in self.edge.items()}

    def missing(self, photo: dict, photo0: dict, ours: dict, ours0: dict, knots: np.ndarray) -> dict:
        """How much further each lid has to go up, mm, at `knots` (shares of the lid's length): what the photograph does since the resting one, less what we do."""
        out = {}
        for k, (_, s) in self.edge.items():
            at = np.interp(knots, s, ours0[k][0])  # the same places as shares of the straight line
            height = lambda q: np.interp(at, np.r_[0, np.clip(q[0], 0.01, 0.99), 1], np.r_[0, q[1], 0])
            out[k] = height(photo[k]) - height(photo0[k]) - np.interp(knots, s, ours[k][1]) + np.interp(knots, s, ours0[k][1])
        return out


SEAM = np.arange(-26, 26.1, 0.5) * 1e-3  # places along the mouth, sideways on the average face, metres


def seam_of(x: np.ndarray, seen: "Seen") -> np.ndarray:
    """The line where closed lips meet, for each of SEAM: midway between the rims of the upper and the lower one. nan past the corners."""
    at, rim = seen.seam.T
    both = []
    for s in (1, -1):
        w = np.exp(-(((at[None] - SEAM[:, None]) / 0.001) ** 2)) * np.where(s * seen.apart > 0.002, rim**12, 0)
        both.append((w @ x) / np.maximum(w.sum(1), 1e-12)[:, None])
        both[-1][w.sum(1) < 1e-6] = np.nan
    return (both[0] + both[1]) / 2


def lips_meet(grey: np.ndarray, line: np.ndarray, px: float) -> np.ndarray:
    """How far below `line` (pixels) the picture has the dark line between the lips, mm, all along it."""
    from .rest_pose import path

    off = np.arange(-3.5, 3.51, 0.1)
    soft = lambda mm: np.log(np.maximum(cv2.GaussianBlur(grey, (0, 0), mm * px), 1))
    at = np.stack([np.repeat(line[None, :, 0], len(off), 0), line[None, :, 1] + off[:, None] * px], -1).astype(np.float32)
    return off[0] + 0.1 * path(cv2.remap((soft(1.6) - soft(0.18)).astype(np.float32), at[..., 0], at[..., 1], cv2.INTER_LINEAR), 0.1)


SIDES = ("34", "34r")  # the same expressions from three quarters, from her left and from her right, where there are such pictures
FIRST = 1.35  # so much squarer another side has to see a place before it is believed instead of the front


class Side:
    """One side from which expressions were photographed: the calm picture from there, what our face misses in it, and the light it was taken in."""

    def __init__(self, seen: Seen, view: str, sheet: Sheet, x0: np.ndarray, photo, facing_, log=print) -> None:
        self.seen, self.view, self.sheet, self.photo, self.facing_, self.log = seen, view, sheet, photo, facing_, log
        self.calm, self.size = self.picture("neutral"), float(seen.r["size"][0])
        cam, left, px = seen.camera(self.calm, x0, x0, log)
        self.left, still = left, seen.everywhere(left, x0)
        self.base = slopes(sheet, x0, cam, still, px, NORMALS / f"{seen.names[self.calm]}.npz")
        self.way = facing_(x0) @ cam[0].T
        self.light = lit(photo(seen.names[self.calm]), sheet.spread((through(x0, cam) + still * px) / self.size), 0.1 * px / self.size)
        self.falls = lamp(self.light, self.way, self.base[2])

    def picture(self, key: str) -> int | None:
        return next((i for i, n in enumerate(self.seen.names) if n.removesuffix("_half").endswith(f"_{key}_{self.view}") and (NORMALS / f"{n}.npz").exists()), None)

    def points(self, key: str, x: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The camera's turn, what the expression does to the found points that our face does not do (mm across this picture), and how far to believe each."""
        if (i := self.picture(key)) is None:
            return None
        cam, left, px = self.seen.camera(i, x, x0, self.log)
        mark = np.maximum(self.seen.mark, 0)
        away = x[mark] + cam[0].T @ cam[1]
        seen_ = -(self.sheet.normals(x)[mark] * away).sum(1) / np.linalg.norm(away, axis=1)
        return cam[0], left - self.left, np.clip((seen_ - 0.05) / 0.4, 0, 1) * np.minimum(1, 0.7 / np.maximum(self.seen.r["unsure"][i] / px, 0.05))

    def look(self, key: str, x: np.ndarray, x0: np.ndarray) -> "Look | None":
        i = self.picture(key)
        return None if i is None else Look(self, i, x, x0)


class Look:
    """One expression seen from one side: how much its skin rises over our own face there, and what is darker in it than on our own face in the same light."""

    def __init__(self, side: Side, i: int, x: np.ndarray, x0: np.ndarray) -> None:
        self.side, self.name, self.file = side, side.seen.names[i], side.photo(side.seen.names[i])
        self.cam, left, self.px = side.seen.camera(i, x, x0, side.log)
        self.shift = side.seen.everywhere(left, x)
        gx, gy, w = slopes(side.sheet, x, self.cam, self.shift, self.px, NORMALS / f"{side.seen.names[i]}.npz")
        self.gx, self.gy, self.w = gx - side.base[0], gy - side.base[1], np.minimum(w, side.base[2])

    def spot(self, x: np.ndarray) -> np.ndarray:
        return self.side.sheet.spread((through(x, self.cam) + self.shift * self.px) / self.side.size)

    def lacks(self, x: np.ndarray, N: np.ndarray) -> np.ndarray:
        s, spot = self.side, self.spot(x)
        return lit(self.file, spot, 0.1 * self.px / s.size) - s.light - (s.falls(N @ self.cam[0].T) - s.falls(s.way))


def forward(front: tuple[np.ndarray, np.ndarray], sides: list, seen: Seen, rest: np.ndarray, facing: np.ndarray) -> np.ndarray:
    """How much further towards the front camera the face is in the photographs than our own, mm, at each found point: the front says where a point lies across,
    another side sees how far out. Google's numbers leave lips too far out in a smile and too far in for a kiss, and no picture from the front can tell. front:
    the camera's turn, and what is left across the picture; facing: how squarely that camera sees each vertex. Where no other side sees a point, the same place
    on the other half of the face speaks for it. One point is about a millimetre wrong, so each asks its neighbours."""
    R, more = front
    use = np.flatnonzero((seen.mark >= 0) & ~np.isnan(more[:, 0]))
    ahead = np.maximum(np.clip((facing[seen.mark[use]] - 0.2) / 0.35, 0, 1), np.clip(2.5 * seen.lips[seen.mark[use]], 0, 1))  # the edges of the lips face up and down
    use, ahead = use[ahead > 0], ahead[ahead > 0]
    say, sure = np.zeros(len(use)), np.zeros(len(use))
    for turn, left, trust in sides:
        flat = more[use, :1] * R[0] + more[use, 1:] * R[1]
        out = -(turn[0] @ R[2])  # how far a millimetre towards the front camera goes across this picture
        t = trust[use] ** 2 * out**2 * ~np.isnan(left[use, 0])
        say += t * (np.nan_to_num(left[use, 0]) - flat @ turn[0]) / out
        sure += t
    at = np.c_[rest[seen.mark[use]], np.sign(seen.apart[seen.mark[use]]) * 0.02]  # upper and lower lip apart
    d, near = cKDTree(at).query(at * [-1, 1, 1, 1] + [2 * np.median(at[:, 0]), 0, 0, 0])
    a = 0.5 * np.exp(-((d / 0.006) ** 2))
    say, sure = say + a * say[near], sure + a * sure[near]
    d, near = cKDTree(at).query(at, k=16)
    w = np.exp(-((d / (0.009 - 0.004 * seen.lips[seen.mark[use]])[:, None]) ** 2)) * sure[near]
    each = say[near] / np.maximum(sure[near], 1e-6)
    mid = np.nan_to_num(np.nanmedian(np.where(sure[near] > 0.02, each, np.nan), axis=1, keepdims=True))
    w = w / (1 + ((each - mid) / 1.2) ** 2)
    out = np.zeros(len(more))
    out[use] = np.clip((w * each).sum(1) / (w.sum(1) + 0.1), -4.5, 4.5) * ahead
    return out


def straight(sheet: Sheet, x: np.ndarray, N: np.ndarray, cam: tuple) -> np.ndarray:
    """How squarely a camera sees each texel, 0 to 1."""
    away = sheet.spread(x) + cam[0].T @ cam[1]
    return np.clip(-(N * away).sum(2) / np.maximum(1e-9, np.linalg.norm(away, axis=2)), 0, 1)


def suits(more: np.ndarray, w: np.ndarray, step: float) -> np.ndarray:
    """How well our own face, lit as a picture is, already looks like it around each texel, 0 to 1. A fold is a narrow thing: where a picture is lighter or darker by a quarter over several
    millimetres, our face lies beside it there."""
    f = w.astype(np.float32) + 1e-4
    soft = lambda a, mm: cv2.GaussianBlur(a.astype(np.float32) * f, (0, 0), mm / step) / np.maximum(cv2.GaussianBlur(f, (0, 0), mm / step), 1e-4)
    broad = soft(np.clip(more, -1, 1), 1.5)
    return np.exp(-soft((broad - soft(np.clip(more, -1, 1), 25.0)) ** 2, 4.0) / 0.25**2)


def shares_of(squarely: list[np.ndarray], trust: list[np.ndarray], step: float) -> list[np.ndarray]:
    """Whose word counts where, for the front and then the other sides: one of them alone almost everywhere, because two pictures of the same expression never have
    their folds in quite the same places. The front comes first and gives way only where another side sees the skin much more squarely, and only over areas wider than a
    fold: a few millimetres of another picture's fold in the middle of one leave a pit there."""
    around = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), 5.0 / step)
    say = np.stack([(FIRST if k == 0 else 1) * around(f * np.clip(3 * w, 0, 1)) * np.clip(3 * w, 0, 1) for k, (f, w) in enumerate(zip(squarely, trust))])
    best = say.argmax(0)
    out = np.stack([cv2.GaussianBlur((best == k).astype(np.float32), (0, 0), 1.5 / step) * np.clip(3 * w, 0, 1) for k, w in enumerate(trust)])
    return list(out / np.maximum(out.sum(0), 1e-4))


def build(ws: Path, tag: str, name: str, pictures: Path, *, size: int = 1024, only: list[str] | None = None, trial: Path | None = None, look_at: Path | None = None, log=print) -> dict:
    """Write what the pictures show beyond the page's own movement: into the character's face file what the body's points can carry, and into
    folds.npz the finer rest, laid out like the skin's face map."""
    from .detail import Fine
    from .model import Skin

    t0 = time.monotonic()
    skin = Skin()
    fine = Fine(skin)
    from .skin import FACE as window  # the part of the texture layout the skin gives the face

    from .fine_folds import round_eyes
    from .living import within

    sheet = Sheet(skin, fine, window, size)
    eyes_ = round_eyes(window, size)
    by_mouth = dict(np.load(f)) if (f := READS / f"{name}_mouth.npz").is_file() else {}  # mouth_moves.py; the first time there is no mouth yet
    base = HOME / name / "face"
    about = json.loads(base.with_suffix(".json").read_text())
    if trial:  # everything goes into this folder, laid out like web/public, and nothing of the page is touched
        was, base = base, trial / "lab" / "expressions" / name / "face"
        base.parent.mkdir(parents=True, exist_ok=True)
        for k in (".json", ".bin"):
            if not (only and base.with_suffix(k).exists()):
                base.with_suffix(k).write_bytes(was.with_suffix(k).read_bytes())
        about = json.loads(base.with_suffix(".json").read_text())
    r = stills(READS / f"{pictures.name}.npz")
    plain = {"plain": True}  # without what this very program added earlier
    calm = poses(name, [plain])[0]
    seen = Seen(skin, fine, sheet, r, calm)
    x0 = np.load(shown(ws / tag))[: len(skin.index)]
    loose, ok = clear(skin, x0, calm)
    look = lambda i: (-(lambda c: c[0].T @ c[1])(lens(r, i, seen.frame))).tolist()  # into the lens
    moods = [m for m in about["own"] if not only or m in only]
    key = {e: k for k, e in PICTURED.items()}
    index = [picture_of(seen.names, key[m]) for m in moods]
    if missing := [seen.names[i] for i in index if not (NORMALS / f"{seen.names[i]}.npz").exists()]:
        raise SystemExit(f"[folds] No normals yet of {', '.join(missing)}. Run: python -m thrum_pipeline.sculpt.joint.folds read {pictures} --name {pictures.name}")
    X = poses(name, [plain | {"to": look(seen.calm)}] + [plain | {"moods": {m: 1}, "to": look(i)} for m, i in zip(moods, index)])
    rim = rims(skin, sheet, x0, about["eyes"], seen.mark, calm)
    knots = np.linspace(0, 1, 9)
    cam0, left0, px0 = seen.camera(seen.calm, X[0], X[0], log)
    base_slopes = slopes(sheet, X[0], cam0, seen.everywhere(left0, X[0]), px0, NORMALS / f"{seen.names[seen.calm]}.npz")
    rest_map = sheet.spread(calm)
    step = float(1e3 * np.median(np.linalg.norm(np.diff(rest_map, axis=1)[sheet.on[:, 1:] & sheet.on[:, :-1]], axis=1)))
    lids, relief, band, fine_part, trusted, shade, broad = [], [], [], [], [], [], []
    lenses = [cam0]  # of the resting picture, then of every mood
    size0 = float(r["size"][0])
    grey = lambda i: cv2.GaussianBlur(np.asarray(Image.open(pictures / f"{seen.names[i].removesuffix('_half')}.png").convert("L"), np.float32), (0, 0), 1.2)
    still = seen.everywhere(left0, X[0])  # what our face misses at rest already, it may miss in every expression
    calm_picture = unwrap(grey(seen.calm), (through(X[0], cam0) + still * px0) / size0, sheet)
    photo = lambda i: pictures / f"{seen.names[i].removesuffix('_half')}.png"
    facing_ = lambda y: (lambda n: n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True)))(sheet.spread(sheet.normals(y)))
    way = lambda y, c: facing_(y) @ c[0].T  # in the camera's frame: the lamps stay where they are when the head turns
    calm_light, calm_way = lit(photo(seen.calm), sheet.spread((through(X[0], cam0) + still * px0) / size0), 0.1 * px0 / size0), way(X[0], cam0)
    falls = lamp(calm_light, calm_way, base_slopes[2])
    lash = lashes(sheet, x0, skin, calm)
    lip = sheet.spread(fine.P[sheet.src[sheet.face]] @ np.clip(skin.groups["upper_lip"] + skin.groups["lower_lip"], 0, 1).astype(float))[..., 0]
    # The red of the lips keeps its own form (the mouth has it): what the normals say there is mostly its colour and its gloss.
    ease = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    seam_line = seam_of(X[0], seen)
    red_ = fine.P[sheet.src[sheet.face]] @ np.clip(skin.groups["upper_lip"] + skin.groups["lower_lip"], 0, 1).astype(float) > 0.4
    from_red = 1e3 * cKDTree(calm[red_]).query(calm)[0]
    off_lips = ease(*LIPS, from_red)
    seam_far = 1e3 * cKDTree(seam_line[~np.isnan(seam_line[:, 0])]).query(calm)[0] / 3.0  # 0 between the lips, 1 at 3 mm from there
    brows = Brows(skin, fine, sheet, calm_picture, step, log)
    brow_maps = sheet.spread(brows.carry), square_to(brows.off, sheet, step), sheet.spread(brows.near)[..., 0]
    plain_skin = (1 - brow_maps[2]) * (1 - np.clip(2 * lip, 0, 1))
    raw = base.with_suffix(".bin").read_bytes()
    array = lambda k: (lambda q: np.frombuffer(raw, q["type"], int(np.prod(q["shape"])), q["at"]).reshape(q["shape"]))(about["arrays"][k])
    where = np.full(int(sheet.face.max()) + 1, -1)
    where[sheet.face] = np.arange(len(sheet.face))
    slot, led = array("lid_slot"), array("lid_vertex").astype(np.int64)
    shut = dict(zip(about["own"], ~array("shapes")[:, 3:].any((1, 2))))  # expressions with closed lips have nothing left for the channels of lips and jaw
    use = (led < len(where)) & (where[np.minimum(led, len(where) - 1)] >= 0)
    lid_at, lid_eye, lid_weight = where[led[use]], slot[use] & 1, array("lid_weight")[slot[use] >> 1] / 16384
    texel = np.stack([np.zeros(len(calm)), np.zeros(len(calm))], 1)
    count = np.zeros(len(calm))
    for k in range(4):  # where each moving vertex lies in the window
        np.add.at(count, sheet.quads[:, k], 1)
        np.add.at(texel, sheet.quads[:, k], np.stack([sheet.uv[:, k, 0] * size - 0.5, (1 - sheet.uv[:, k, 1]) * size - 0.5], 1))
    texel = (texel / np.maximum(count, 1)[:, None]).astype(np.float32)
    # Upper face or lower: the brows and the mouth move by themselves, so each has its own say in how deep its folds are.
    y = calm[:, 1] * 1e3
    lid_y = [1e3 * calm[seen.mark[rim[f"{s}_low"][0]], 1].mean() for s in ("left", "right")]
    low = np.clip((np.mean(lid_y) + 4 - y) / 8 + 0.5, 0, 1)
    upper_face = sheet.spread(1 - low)[..., 0].astype(np.float32)
    down = np.stack([cv2.remap(brow_maps[1][:, :, k], texel[None, :, 0], texel[None, :, 1], cv2.INTER_LINEAR)[0] for k in (0, 1)], 1)  # the same at the vertices
    lids_ = Lids(skin, x0, about["eyes"], calm, r, photo)
    lids_photo0, lids_ours0 = lids_.photograph(seen.calm, px0), lids_.ours(X[0], cam0, px0)
    # The same expressions from other sides, read together as a set of their own.
    sides, more_of = [], READS / f"{pictures.name}_sides.npz"
    if more_of.exists():
        beside = Seen(skin, fine, sheet, stills(more_of), calm)
        calm_from = [v for v in SIDES if any(n.removesuffix("_half").endswith(f"_neutral_{v}") and (NORMALS / f"{n}.npz").exists() for n in beside.names)]
        sides = [Side(beside, v, sheet, X[0], lambda n: pictures / f"{n.removesuffix('_half')}.png", facing_, log) for v in calm_from]
    # Between closed lips: where the picture has the line, less where it has it at rest.
    big = lambda i: np.asarray(Image.open(photo(i)).convert("L"), np.float32)

    def lips_line(i: int, x: np.ndarray, cam: tuple, px: float) -> np.ndarray:
        line, g = seam_of(x, seen), big(i)
        ok, k = ~np.isnan(line[:, 0]), g.shape[1] / size0
        return np.interp(SEAM, SEAM[ok], lips_meet(g, through(line[ok], cam) * k, px * k), left=np.nan, right=np.nan)

    lips0 = lips_line(seen.calm, X[0], cam0, px0)
    for m, i, x in zip(moods, index, X[1:]):
        cam, left, px = seen.camera(i, x, X[0], log)
        lenses.append(cam)
        more = left - left0  # what this expression does in the picture and does not do in ours
        R = cam[0]
        deep = lambda flat: flat[:, :1] * R[0] + flat[:, 1:] * R[1]  # from across the picture into the resting body
        # Lids: handed to the 16 places that lead them, and what those take along is no longer missing elsewhere.
        fix = []
        short = lids_.missing(lids_.photograph(i, px), lids_photo0, lids_.ours(x, cam, px), lids_ours0, knots)
        for side in ("left", "right"):
            u, w = lid_line(rim[f"{side}_up"], more, knots), lid_line(rim[f"{side}_low"], more, knots)
            corner = (u[[0, -1]] + w[[0, -1]]) / 2
            for line, edge in ((u, f"{side}_up"), (w, f"{side}_low")):  # two witnesses: the dense one near its own points, the other everywhere
                between = corner[0, 1] + (corner[1, 1] - corner[0, 1]) * knots
                own = np.exp(-((np.abs(knots[:, None] - rim[edge][1][None]).min(1) / 0.08) ** 2))
                line[:, 1] = (own * line[:, 1] + between - short[edge]) / (own + 1)
            fix.append(deep(np.concatenate([corner[:1], u[1:-1], corner[1:], w[1:-1]])))
        lids.append(fix)
        taken = np.zeros_like(x)
        taken[lid_at] = np.einsum("nk,nkc->nc", lid_weight, np.array(fix)[lid_eye])
        across = lambda d: np.where(seen.mark[:, None] >= 0, d[np.maximum(seen.mark, 0)] @ R[:2].T, np.nan)
        # The rest of the face: along the skin by the found points, in and out by the normals.
        rest_ = more - across(taken)
        away = x + R.T @ cam[1]
        facing = -(sheet.normals(x) * away).sum(1) / np.linalg.norm(away, axis=1)
        square = np.where(seen.mark >= 0, 0.02 + ease(0.10, 0.45, facing[np.maximum(seen.mark, 0)]), 0)  # a point on the outline is where the outline is, not where that skin is
        views = [q for s in sides if (q := s.points(key[m], x, X[0])) is not None]
        if views:  # and the lips out or in, as far as another side shows it
            out_mm = forward((R, more), views, seen, X[0], facing)
            slide = seen.everywhere(np.c_[rest_[:, :1] * R[0] + rest_[:, 1:] * R[1] - out_mm[:, None] * R[2]], x, sure=square) * loose[:, None]
            near_lips = seen.mark[(seen.mark >= 0) & (seen.lips[np.maximum(seen.mark, 0)] > 0.8)]
            log(f"[folds] {m}: lips further out by {np.median(-slide[near_lips] @ R[2]):+.1f} mm in the middle of all, from {np.quantile(-slide[near_lips] @ R[2], .05):+.1f} to {np.quantile(-slide[near_lips] @ R[2], .95):+.1f}", flush=True)
        else:
            slide = deep(seen.everywhere(rest_, x, sure=square)) * loose[:, None]
        # Brows: the points say too little about their inner ends, so the hairs themselves are followed from the resting picture to this one.
        there = through(x + (taken + slide) * 1e-3, cam) + still * px
        go, before, after = follow(calm_picture, unwrap(grey(i), there / size0, sheet), *brow_maps, sheet.on, step)
        to = texel + np.einsum("nk,nkc->nc", brows.carry * go, down[:, np.repeat([0, 1], KNOTS)]).astype(np.float32)
        spot = sheet.spread(there)
        gone = (cv2.remap(spot, to[None, :, 0], to[None, :, 1], cv2.INTER_LINEAR) - cv2.remap(spot, texel[None, :, 0], texel[None, :, 1], cv2.INTER_LINEAR))[0] / px
        slide += deep(np.where(count[:, None] > 0, gone, 0)) * loose[:, None]
        log(f"[folds] {m}: brows alike {before:.2f}, then {after:.2f}; followed up to {np.linalg.norm(gone[count > 0], axis=1).max():.1f} mm", flush=True)
        if shut[m]:
            slide = keep_shut(slide, (x - X[0]) * 1e3 + taken, seen.apart, seen.seam)
            # The line between them has small waves that no found point knows of. Both lips follow it, most right beside it.
            lower = lips_line(i, x + (taken + slide) * 1e-3, cam, px) - lips0
            ok_ = ~np.isnan(lower)
            lower = np.interp(SEAM, SEAM[ok_], np.clip(cv2.GaussianBlur(lower[ok_][None], (0, 0), 2.0)[0], -1.5, 1.5)) * np.clip((0.027 - np.abs(SEAM)) / 0.004, 0, 1)
            slide += deep(np.stack([0 * slide[:, 0], np.interp(seen.seam[:, 0], SEAM, lower) * np.sqrt(seen.seam[:, 1])], 1))
            log(f"[folds] {m}: the line between the lips lay {np.sqrt(np.mean(lower**2)):.2f} mm off, up to {np.abs(lower).max():.1f}", flush=True)
        slide = unforced(slide, x + taken * 1e-3, sheet.all, sheet.edge)
        moved = x + (taken + slide) * 1e-3 + by_mouth.get(m, 0)  # where the page has the skin once jaw and lips have moved it, too
        gx, gy, w = slopes(sheet, moved, cam, seen.everywhere(left - across(taken + slide), moved), px, NORMALS / f"{seen.names[i]}.npz")
        gx, gy, w = gx - base_slopes[0], gy - base_slopes[1], np.minimum(w, base_slopes[2]) * sheet.spread(ok)[..., 0]
        w = w * skin_there(seen.names[i], sheet.spread((through(moved, cam) + seen.everywhere(left - across(taken + slide), moved) * px) / size0), lip, px / size0)
        looks = [q for s in sides if (q := s.look(key[m], moved, X[0])) is not None]
        for q in looks:
            q.w = q.w * sheet.spread(ok)[..., 0] * skin_there(q.name, q.spot(moved), lip, q.px / q.side.size)
        # Who saw it (share of the word, trust, light on skin that faces some way, the camera's turn), the front first.
        out_ = facing_(moved)
        say = shares_of([straight(sheet, moved, out_, c) for c in (cam, *(q.cam for q in looks))], [w, *(q.w for q in looks)], step) if looks else [np.ones_like(w)]
        squarely, clear_ = [straight(sheet, moved, out_, c) for c in (cam, *(q.cam for q in looks))], [w, *(q.w for q in looks)]
        who_ = [(say[0], w, falls, R), *((k, q.w, q.side.falls, q.cam[0]) for k, q in zip(say[1:], looks))]
        merged = lambda of: sum(k * a for k, a in zip(say, of))
        gx, gy, w = merged([gx, *(q.gx for q in looks)]), merged([gy, *(q.gy for q in looks)]), merged([w, *(q.w for q in looks)])
        if looks:
            log(f"[folds] {m}: also from {', '.join(q.side.view for q in looks)}, which had the say on {', '.join(f'{100 * float((k * (w > .1)).sum() / max(1, (w > .1).sum())):.0f} %' for k in say[1:])} of the face", flush=True)
        h = level(gx, gy, w, (BROAD if not views else BROAD / 2) / step)  # what is broad the points from the sides have said already
        smooth = lambda q: cv2.GaussianBlur(q.astype(np.float32), (0, 0), CARRIED / step)
        soft = smooth(h)
        at_points = lambda q: np.where(count > 0, cv2.remap(q.astype(np.float32), texel[None, :, 0], texel[None, :, 1], cv2.INTER_LINEAR)[0], 0) * ok
        # Where the skin turns away from the camera nothing is known, and a step at that border would dent the outline.
        hold = cv2.GaussianBlur(ease(*TURNED, w).astype(np.float32), (0, 0), 3.0 / step)
        red = off_lips if not shut[m] else np.maximum(off_lips, ease(0.0, 1.0, seam_far))
        level_on = sheet.spread(red)[..., 0]
        fill = cv2.GaussianBlur((soft * level_on).astype(np.float32), (0, 0), 4.0 / step) / np.maximum(cv2.GaussianBlur(level_on.astype(np.float32), (0, 0), 4.0 / step), 1e-3)
        raised = (level_on * soft + (1 - level_on) * fill) * hold  # by the points of the body, which can carry only what is smooth; the rest is relief on the skin

        # Relief on the skin only where it is seen well, off the lips and away from lashes; further down only around creases.
        fine_at = np.clip(w * 3, 0, 1) * level_on * within(np.clip(w, 0, 1).astype(np.float32), step, eyes_)

        def placed(q: np.ndarray) -> np.ndarray:
            """The relief whose slopes are q's where relief may be, and none elsewhere. Fading the height itself would put a slope of its own where it fades."""
            v, u = np.gradient(q.astype(np.float32))
            return level(u * fine_at, v * fine_at, np.ones_like(fine_at), 5 / step).astype(np.float32)

        def finer(h: np.ndarray, raised: np.ndarray) -> np.ndarray:
            q = (h - raised).astype(np.float32)
            return placed(q - cv2.GaussianBlur(q, (0, 0), 5 / step))

        def lacks(raised: np.ndarray, fine_: np.ndarray) -> tuple:
            """What each photograph has darker or lighter than our own face with its skin raised by so much."""
            last = moved + (at_points(raised)[:, None] * sheet.normals(moved)) * 1e-3
            spot = sheet.spread((through(last, cam) + seen.everywhere(left - across(taken + slide), moved) * px) / size0)
            N = tilted(facing_(last), sheet.spread(last) * 1e3, fine_, w)
            return last, N, [lit(photo(i), spot, 0.1 * px / size0) - calm_light - (falls(N @ cam[0].T) - falls(calm_way)), *(q.lacks(last, N) for q in looks)]

        # Predicted normals round every fold off. How deep it really is the light in it says.
        plain = plain_skin if not shut[m] else (1 - brow_maps[2]) * level_on  # closed lips have pleats of their own
        seen_well = lambda w_: ease(0.5, 0.95, cv2.GaussianBlur(ease(*TURNED, w_).astype(np.float32), (0, 0), 1.5 / step))  # where the skin turns away the shadow of the edge begins, which is no fold
        clean = [np.minimum(np.clip(w_ * 3, 0, 1), seen_well(w_)) * plain for _, w_, _, _ in who_]
        last, N_, more_ = lacks(raised, finer(h, raised))
        # Light tells of folds only if our face lies under the picture to a millimetre, or the bright side of a cheek counts as missing where its dark side is. The side in whose light our face
        # comes closest has the word: the front around the mouth, another side at the temples.
        lit_by = shares_of([q * suits(m_, w_, step) for q, m_, w_ in zip(squarely, more_, clear_)], clear_, step) if looks else say
        by_light = lambda of: sum(k * a for k, a in zip(lit_by, of))

        def by_slope(of: list) -> np.ndarray:
            """Heights from several pictures as one. Each has a level of its own, so between two of them it is the slopes that are mixed; mixed heights would leave a step."""
            if len(of) == 1:
                return of[0]
            v, u = (by_light(q) for q in zip(*(np.gradient(h.astype(np.float32)) for h in of)))
            return level(u, v, np.ones_like(u), 12 / step).astype(np.float32)

        got, ran = [], []
        for (_, _, falls_, R_), clean_, more in zip(who_, clean, more_):
            line, _ = creases(more, clean_, lash, step)
            ran.append(runs(line, step))
            near_line = np.clip((np.sqrt(cv2.GaussianBlur(line**2, (0, 0), 2.0 / step)) - 0.02) / 0.04, 0, 1)
            near_line = cv2.GaussianBlur(cv2.dilate(near_line, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(2.5 / step) + 1,) * 2)), (0, 0), 1.5 / step)
            got.append((*shaded(more, falls_, N_, sheet.spread(last) * 1e3, R_, clean_, near_line, step), near_line))
        deeper, (told, near_line) = by_slope([q[0] for q in got]), (by_light(q) for q in list(zip(*got))[1:])
        before_ = by_light(more_)
        (deeper,) = combed(before_, step, deeper)
        fine_at = fine_at * near_line
        raised = raised + smooth(deeper) * hold * level_on
        up = at_points(raised)
        h = level_on * (h + deeper) + (1 - level_on) * fill
        relief.append(slide + up[:, None] * sheet.normals(moved))
        # The folds alone, without the cheek that fills behind them: for numbers read from films, whose shapes (dense.py) have the cheek but no fold in it.
        f_ = np.clip(w * 3, 0, 1) + 1e-4
        there = raised
        band.append(at_points(there - cv2.GaussianBlur(there * f_, (0, 0), BAND / step) / np.maximum(cv2.GaussianBlur(f_, (0, 0), BAND / step), 1e-4))[:, None] * sheet.normals(moved))
        rest_of_it = finer(h, raised)
        # Now that the points have their part, the relief once more: as deep as the light asks for beside what the points really carry, and shallower where both together are darker than hers.
        last, N_, more_ = lacks(raised, rest_of_it)
        again = by_slope([shaded(more, falls_, N_, sheet.spread(last) * 1e3, R_, clean_, near_line, step, laps=2, rounds=40)[0] for (_, _, falls_, R_), clean_, more in zip(who_, clean, more_)])
        rest_of_it = placed(rest_of_it + combed(before_, step, again)[0])
        # What is still darker in the photograph than all of that shape makes it is light that does not get in. It is drawn as that, and as nothing else.
        last, N_, more_ = lacks(raised, rest_of_it)
        line, dark = (agreed(by_light(q), q, clean, step, upper_face) for q in zip(*(creases(more, clean_, lash, step, known) for more, clean_, known in zip(more_, clean, ran))))
        line, dark = combed(before_, step, line, dark)
        if not shut[m]:  # an open lip throws a shadow on the skin beside it, and that of the photograph's lip is no fold beside ours
            dark = dark * sheet.spread(ease(2.0, 6.0, from_red))[..., 0]
        if look_at:
            look_at.mkdir(parents=True, exist_ok=True)
            spots = [sheet.spread((through(last, cam) + seen.everywhere(left - across(taken + slide), moved) * px) / size0), *(q.spot(last) for q in looks)]
            np.savez_compressed(look_at / f"{m}.npz", before=before_, after=by_light(more_), say=np.stack(lit_by), each=np.stack(more_), trust=np.stack(clean), spots=np.stack(spots), views=np.array([str(photo(i)), *(str(q.file) for q in looks)]), told=told, deeper=deeper, near=near_line, w=w, h=h, dark=dark, up=sheet.spread(up)[..., 0], normal=N_.astype(np.float16), coarse=facing_(last).astype(np.float16), rested=calm_way.astype(np.float16), turn=cam[0], lit=calm_light.astype(np.float16), calm_trust=base_slopes[2].astype(np.float16))
        shade.append(dark.astype(np.float16))
        less = [hidden(more, dark, clean_, step) for more, clean_ in zip(more_, clean)]
        less = agreed(by_light(less), less, clean, step) * (1 - np.clip(2 * lip, 0, 1))
        broad.append(np.where(count > 0, cv2.remap(less.astype(np.float32), texel[None, :, 0], texel[None, :, 1], cv2.INTER_LINEAR)[0], 0))
        fine_part.append(rest_of_it.astype(np.float16))
        trusted.append(np.rint(255 * w).astype(np.uint8))
        log(f"[folds] {m}: lids {np.abs(np.array(fix)).max():.1f} mm (up by {', '.join(f'{k} {v[2:7].mean():+.1f}' for k, v in short.items())}), along the skin up to {np.linalg.norm(slide, axis=1).max():.1f} mm, in and out {up.min():.1f} to {up.max():.1f} mm, finer than that {np.percentile(np.abs(rest_of_it[w > .3]), 99):.2f} mm, creases darker by up to {-np.percentile(dark[w > .3], 0.2):.2f}, broad shadow up to {-broad[-1].min():.2f}", flush=True)
    out = trial or READS.parent / "folds"
    out.mkdir(parents=True, exist_ok=True)
    of = [seen.calm, *index]
    file, all_ = out / f"{name}.npz", about["own"]
    # One camera each for the resting picture and the moods in their order, seen from the resting body.
    found = dict(height=np.stack(fine_part), shade=np.stack(shade), seen=np.stack(trusted), names=np.array([seen.names[i] for i in index]), moods=np.array(moods), window=np.array(window),
                 turn=np.array([c[0] for c in lenses]), place=np.array([c[1] for c in lenses]), focal=lenses[0][2], size=np.array(r["size"]), box=np.array([face_box(r["points"][i], r["unsure"][i]) for i in of]),
                 files=np.array([os.path.relpath(photo(i).resolve(), ROOT) for i in of]))
    carried = {"relief": np.rint(np.stack(relief) * 1e3).astype(np.int16), "relief_band": np.rint(np.stack(band) * 1e3).astype(np.int16), "lid_fix": (np.array(lids) * 1e-3).astype(np.float32),
               "shade": np.rint(127 * np.clip(-np.stack(broad), 0, 1)).astype(np.uint8)}
    if only:  # these in place of what they were, everything else as it is
        had = dict(np.load(file if file.exists() else READS.parent / "folds" / f"{name}.npz"))
        for k, m in enumerate(moods):
            j = all_.index(m)
            for q in ("height", "shade", "seen"):
                had[q][j] = found[q][k]
            had["turn"][j + 1], had["place"][j + 1], had["box"][j + 1] = found["turn"][k + 1], found["place"][k + 1], found["box"][k + 1]
        found, new = had, carried
        carried = {q: array(q).copy() for q in new}
        for q, a in new.items():
            carried[q][[all_.index(m) for m in moods]] = a
    np.savez_compressed(file, **found)
    add(base, about, carried | {"relief_low": np.rint(255 * low).astype(np.uint8)})
    log(f"[folds] {name}: {len(moods)} expressions, {time.monotonic() - t0:.0f}s")
    return about


def choose(moves: list[np.ndarray], open_: list[np.ndarray], most: int) -> list[tuple[int, int]]:
    """Which pictures of which films say the most: one after the other the one that lies furthest from the resting face and from all chosen so far. moves: for
    every film (picture, spots, 3) in mm. Pictures in the middle of a quick movement are smeared, and shut eyes show nothing new, so both count for less."""
    flat = [m.reshape(len(m), -1) / np.sqrt(m.shape[1]) for m in moves]
    clear_ = []
    for f, o in zip(flat, open_):
        quick = np.linalg.norm(np.gradient(cv2.GaussianBlur(f.astype(np.float32), (1, 0), sigmaX=0.01, sigmaY=0.8), axis=0), axis=1)
        clear_.append(1 / (1 + (quick / max(np.quantile(quick, 0.6), 1e-6)) ** 2) * np.clip((o - 0.35) / 0.3, 0, 1))
    all_, good = np.concatenate(flat), np.concatenate(clear_)
    of = [(k, i) for k, f in enumerate(flat) for i in range(len(f))]
    near, out = np.linalg.norm(all_, axis=1), []
    while len(out) < most:
        k = int((near * good).argmax())
        if near[k] * good[k] < 0.15:
            break
        out.append(of[k])
        near = np.minimum(near, np.linalg.norm(all_ - all_[k], axis=1))
    return out


def films(ws: Path, tag: str, name: str, clips: list[Path], *, size: int = 1024, most: int = 28,
          many: int = 480, log=print, readings: dict[Path, Path] | None = None) -> Path:
    """What films of somebody talking show beyond our own face in the same position: lines, picture by picture, laid out like those of the photographs. The
    films must have been read (film_reader.py), and their numbers go through the page's own code, so that it is known how our skin lies each time.
    most: how many pictures are kept as fine as the photographs, to draw the lines from. many: how many are kept at half that, to learn from when they come up."""
    from . import face_reader, film_reader
    from .detail import Fine
    from .model import Skin
    from .skin import FACE as window

    t0 = time.monotonic()
    skin = Skin()
    fine = Fine(skin)
    sheet = Sheet(skin, fine, window, size)
    about = json.loads((HOME / name / "face.json").read_text())
    calm = poses(name, [{}])[0]
    x0 = np.load(shown(ws / tag))[: len(skin.index)]
    _, ok = clear(skin, x0, calm)
    step = float(1e3 * np.median(np.linalg.norm(np.diff(sheet.spread(calm), axis=1)[sheet.on[:, 1:] & sheet.on[:, :-1]], axis=1)))
    half = Sheet(skin, fine, window, size // 2)
    # ---- which pictures
    front = np.flatnonzero(ok.ravel() > 0.5)[:: max(1, int((ok > 0.5).sum() // 1500))]
    read_, moves, apart = [], [], []
    for clip in clips:
        cleaned = readings[clip] if readings is not None else film_reader.FILMS / f"{clip.stem}_clean.npz"
        with np.load(cleaned) as data:
            r = dict(data)
        read_.append(r)
        x = poses(name, [{"raw": np.round(p - r["rest"], 4).tolist()} for p in r["psi"]])
        moves.append(((x - calm)[:, front] * 1e3).astype(np.float32))
        if readings is not None:
            from .speech.creases import open_lids
            apart.append(open_lids(r["lids"]))
            continue
        p = np.load(film_reader.FILMS / f"{clip.stem}_second.npz")["points"]
        far = lambda a, b: np.linalg.norm(p[:, a] - p[:, b], axis=1)
        lid = (far(159, 145) + far(386, 374)) / (far(33, 133) + far(263, 362))
        apart.append(lid / np.quantile(lid, 0.8))
    picked = choose(moves, apart, most)
    if not picked:
        raise ValueError("No clear speaking poses for the fold measurements")
    every = max(1, round(sum(len(r["psi"]) for r in read_) / many))
    # ---- what they show
    red = fine.P[sheet.src[sheet.face]] @ np.clip(skin.groups["upper_lip"] + skin.groups["lower_lip"], 0, 1).astype(float)
    unit = lambda n: n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))
    ease = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    fixed = lambda s: (lashes(s, x0, skin, calm), s.spread(red)[..., 0], cv2.erode(s.on.astype(np.uint8), np.ones((3, 3), np.uint8)) * s.spread(ok.reshape(len(calm), -1))[..., 0])
    of_, small = {sheet: fixed(sheet), half: fixed(half)}, {k: [] for k in ("small", "small_seen", "small_poses", "small_film", "small_frame")}
    grey = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 0.8)
    rows = {k: [] for k in ("height", "shade", "seen", "poses", "names")}
    brow = None
    for k, clip in enumerate(clips):
        mine = sorted(i for c, i in picked if c == k)
        r, pictures = read_[k], face_reader.frames([clip])[0]
        if len(pictures) != len(r["psi"]):
            raise ValueError(f"Recording and face have different exposure counts for {clip.stem}")
        rest = 1 + int(np.linalg.norm(r["psi"][1 : max(4, round(0.4 * float(r["fps"])))] - r["rest"], axis=1).argmin())
        r = {**r, "size": np.asarray(r["size"])[::-1], "names": [f"{clip.stem}@{i}" + ("_neutral" if i == rest else "") for i in range(len(r["psi"]))]}
        wide = float(r["size"][0])
        seen = Seen(skin, fine, sheet, r, calm)
        some = list(range(0, len(r["psi"]), every))
        X = dict(zip(mine + some, poses(name, [{"raw": np.round(r["psi"][i] - r["rest"], 4).tolist()} for i in mine + some])))
        lens_ = {}

        def see(i: int, x: np.ndarray, s: Sheet) -> tuple:
            """The light at each texel, which way the skin faces there, how squarely it was seen, and where every moving vertex lies in the picture."""
            if i not in lens_:
                cam, left, px = seen.camera(i, x, calm, lambda *a, **q: None)
                lens_[i] = cam, (through(x, cam) + seen.everywhere(left, x) * px) / wide, px
            cam, there, px = lens_[i]
            N = unit(s.spread(s.normals(x)))
            away = unit(s.spread(x) - (-cam[0].T @ cam[1]))
            spot = s.spread(there)
            edge = np.minimum(np.minimum(spot[..., 0], 1 - spot[..., 0]), np.minimum(spot[..., 1], pictures[i].shape[0] / wide - spot[..., 1])) * wide / px  # mm to the picture's edge: these films cut heads off
            return lit(pictures[i], spot, 0.12 * px / wide), N @ cam[0].T, ease(0.22, 0.55, -(N * away).sum(2)) * ease(1.0, 4.0, edge) * of_[s][2]

        still = {}
        for s in (sheet, half):
            light0, way0, w0 = see(rest, calm, s)
            still[s] = light0, way0, w0, lamp(light0, way0, w0)
            if brow is None:
                near = Brows(skin, fine, sheet, unwrap(grey(pictures[rest]), lens_[rest][1], sheet), step, log).near
                brow = {q: 1 - q.spread(near)[..., 0] for q in (sheet, half)}

        def shows(i: int, s: Sheet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            lash, lip, _ = of_[s]
            light0, way0, w0, falls = still[s]
            light, way, w = see(i, X[i], s)
            w = np.minimum(w, w0)
            return *creases(light - light0 - (falls(way) - falls(way0)), np.clip(w * 3, 0, 1) * brow[s] * (1 - np.clip(2 * lip, 0, 1)), lash, step * size / s.size), w

        for i in mine:
            line, dark, w = shows(i, sheet)
            rows["height"].append((np.minimum(0, line) / DARK).astype(np.float16))
            rows["shade"].append(dark.astype(np.float16))
            rows["seen"].append(np.rint(255 * w).astype(np.uint8))
            rows["poses"].append((r["psi"][i] - r["rest"]).astype(np.float32))
            rows["names"].append(f"{clip.stem}@{i}")
        for i in some:
            _, dark, w = shows(i, half)
            small["small"].append(np.rint(250 * np.clip(-dark, 0, 1)).astype(np.uint8))
            small["small_seen"].append(np.rint(255 * cv2.resize(w.astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)).astype(np.uint8))
            small["small_poses"].append((r["psi"][i] - r["rest"]).astype(np.float32))
            small["small_film"].append(k)
            small["small_frame"].append(i)
        log(f"[folds] {clip.stem}: {len(some)} pictures; as fine as photographs {', '.join(map(str, mine))}, darkest lines {', '.join(f'{-np.percentile(q[still[sheet][2] > .3], 0.5):.2f}' for q in rows['shade'][-len(mine):])}; {time.monotonic() - t0:.0f}s", flush=True)
    out = READS.parent / "folds" / f"{name}_films.npz"
    from .mocap.recording import writing
    with writing(out) as staged:
        np.savez_compressed(staged, **{k: np.stack(v) if k != "names" else np.array(v) for k, v in rows.items()},
                            **{k: np.stack(v) for k, v in small.items()},
                            films=np.array([c.stem for c in clips]), window=np.array(window))
    log(f"[folds] {name}: {len(rows['names'])} and {len(small['small'])} pictures of {len(clips)} films, {time.monotonic() - t0:.0f}s, written to {out}", flush=True)
    return out


def folded(ws: Path, tag: str, name: str, pictures: Path | None = None, *, size: int = 1024, log=print) -> Path:
    """Which skin of the face lies folded while the face rests, as a grey picture in the face window. 255 around the eyes where some expression, or closing
    them, spreads the skin to more than one and a half times its area; anywhere the resting surface is hollow with a radius under 2 mm; and along every line
    that the resting photograph has darker than our own shape explains. What a photograph shows there is shadow, not colour. Red lips, ears and everything
    inside nose and mouth stay 0. Skin that open lips only stretch does not count."""
    from .detail import Fine
    from .model import Skin

    skin = Skin()
    fine = Fine(skin)
    from .skin import FACE as window

    sheet = Sheet(skin, fine, window, size)
    X = poses(name, [{}, *({"moods": {m: 1}} for m in ("SmileTeeth", "Smile", "Laugh", "Surprise", "Sad", "Worry", "Anger", "Disgust", "Doubt", "Smirk", "Kiss", "Yawn")), {"shut": 1}])
    area = lambda x: np.linalg.norm(np.cross(x[sheet.quads[:, 2]] - x[sheet.quads[:, 0]], x[sheet.quads[:, 3]] - x[sheet.quads[:, 1]]), axis=1) / 2
    at_vertices = lambda q: np.bincount(sheet.quads.ravel(), np.repeat(q, 4), len(X[0])) / np.maximum(np.bincount(sheet.quads.ravel(), minlength=len(X[0])), 1)
    small = np.maximum(at_vertices(area(X[0])), 1e-9)
    grows = np.stack([at_vertices(area(x)) / small for x in X[1:]]).max(0)
    # How the normal turns along the surface: its strongest turn towards itself is one over the radius of the hollow.
    P, N = sheet.spread(X[0]) * 1e3, sheet.spread(sheet.normals(X[0]))
    N /= np.maximum(np.linalg.norm(N, axis=2, keepdims=True), 1e-6)
    d = lambda a: (np.gradient(a, axis=1), np.gradient(a, axis=0))
    (pu, pv), (nu, nv), dot = d(P), d(N), lambda a, b: (a * b).sum(2)
    E, F, G = dot(pu, pu), dot(pu, pv), dot(pv, pv)
    e, f, g = dot(nu, pu), (dot(nu, pv) + dot(nv, pu)) / 2, dot(nv, pv)
    det = np.maximum(E * G - F * F, 1e-9)
    mean, both = (e * G - 2 * f * F + g * E) / (2 * det), (e * g - f * f) / det
    hollow = -(mean - np.sqrt(np.maximum(mean**2 - both, 0)))
    ease = lambda a, b, v: np.clip((v - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((v - a) / (b - a), 0, 1))
    solid = cv2.erode(sheet.on.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    x0 = np.load(shown(ws / tag))[: len(skin.index)]
    g_, src = skin.groups, sheet.src[sheet.face]
    onto = lambda v: sheet.spread(fine.P[src] @ v.astype(float))[..., 0]
    red = onto(np.clip(g_["upper_lip"].astype(float) + g_["lower_lip"].astype(float), 0, 1))
    never = np.clip(2 * np.maximum(red, onto(g_["ears"] > 0.5)), 0, 1)
    eyes = g_["left_orbital_region"] + g_["right_orbital_region"] + g_["eye_sockets"] > 0.5
    inside = onto(skin.cavity & ~eyes)  # nose and mouth
    hole = onto(skin.cavity & eyes)
    near_eyes = onto(np.clip(sum(np.asarray(g_[k], float) for k in ("left_orbital_region", "right_orbital_region", "eye_sockets")), 0, 1))
    mask = np.maximum(ease(1.35, 1.65, sheet.spread(grows)[..., 0]) * np.clip(2 * near_eyes, 0, 1), ease(1 / 2.4, 1 / 1.6, cv2.GaussianBlur(hollow.astype(np.float32), (0, 0), 1.5)) * solid)
    step = float(np.median(np.linalg.norm(np.diff(P, axis=1)[sheet.on[:, 1:] & sheet.on[:, :-1]], axis=1)))
    if pictures:
        r = stills(READS / f"{pictures.name}.npz")
        seen = Seen(skin, fine, sheet, r, X[0])
        file, wide = pictures / f"{seen.names[seen.calm].removesuffix('_half')}.png", float(r["size"][0])
        cam, left, px = seen.camera(seen.calm, X[0], X[0], log)
        spot = (through(X[0], cam) + seen.everywhere(left, X[0]) * px) / wide
        light, away = lit(file, sheet.spread(spot), 0.1 * px / wide), P * 1e-3 + cam[0].T @ cam[1]
        sees = ease(0.3, 0.6, -(N * away).sum(2) / np.maximum(np.linalg.norm(away, axis=2), 1e-9)) * sheet.on
        grey = cv2.GaussianBlur(np.asarray(Image.open(file).convert("L"), np.float32), (0, 0), 1.2)
        hair = sheet.spread(Brows(skin, fine, sheet, unwrap(grey, spot, sheet), step, log).near)[..., 0]
        line, _ = creases(light - lamp(light, N, sees)(N), sees * (1 - hair), lashes(sheet, x0, skin, X[0]), step)
        mask = np.maximum(mask, ease(0.10, 0.22, -cv2.GaussianBlur(line, (0, 0), 0.3 / step)))
    mask *= (1 - never) * (1 - np.clip(2 * inside, 0, 1)) * (1 - np.clip(2 * hole, 0, 1)) * sheet.on
    mask = cv2.dilate(mask.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(0.5 / step) + 1,) * 2))
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 0.4 / step)
    to = ws / tag / "folded.png"
    Image.fromarray(np.rint(255 * np.clip(mask, 0, 1)).astype(np.uint8)).save(to)
    log(f"[folds] {name}: {100 * (mask > 0.5)[sheet.on].mean():.1f}% of the face's window lies folded at rest, written to {to}", flush=True)
    return to


def add(base: Path, about: dict, arrays: dict[str, np.ndarray]) -> None:
    """Put arrays at the end of a character's face file, in place of those of the same name."""
    raw = base.with_suffix(".bin").read_bytes()
    kept = {k: np.frombuffer(raw, q["type"], int(np.prod(q["shape"])), q["at"]).reshape(q["shape"]) for k, q in about["arrays"].items() if k not in arrays}
    pack = Pack()
    for k, a in {**kept, **arrays}.items():
        pack.add(k, a)
    pack.write(base, {k: v for k, v in about.items() if k != "arrays"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    jobs = ap.add_subparsers(dest="job", required=True)
    a = jobs.add_parser("read")
    a.add_argument("pictures", type=Path)
    a.add_argument("--name", required=True)
    a.add_argument("--only", nargs="*")
    s = jobs.add_parser("sides", help="reads the pictures from three quarters, faces and normals; `expressions build` does it too")
    s.add_argument("pictures", type=Path)
    b = jobs.add_parser("build")
    b.add_argument("workspace", type=Path)
    b.add_argument("--tag", required=True)
    b.add_argument("--name", required=True)
    b.add_argument("--pictures", type=Path, required=True)
    b.add_argument("--trial", type=Path, help="write into this folder, laid out like web/public, and leave the page alone")
    b.add_argument("--only", nargs="+", help="only these expressions (Surprise Doubt ...), the others stay as they are")
    b.add_argument("--look", type=Path, help="keep here what was read of each expression on the way, to look at")
    d = jobs.add_parser("films")
    d.add_argument("workspace", type=Path)
    d.add_argument("--tag", required=True)
    d.add_argument("--name", required=True)
    d.add_argument("--clips", type=Path, nargs="+", required=True)
    d.add_argument("--most", type=int, default=28, help="how many pictures in all")
    c = jobs.add_parser("folded")
    c.add_argument("workspace", type=Path)
    c.add_argument("--tag", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--pictures", type=Path)
    a = ap.parse_args()
    torch.set_num_threads(2)
    if a.job == "read":
        read(a.pictures, a.name, a.only)
    elif a.job == "sides":
        if name := from_sides(a.pictures):
            read(a.pictures, name)
    elif a.job == "folded":
        folded(a.workspace, a.tag, a.name, a.pictures)
    elif a.job == "films":
        films(a.workspace, a.tag, a.name, a.clips, most=a.most)
    else:
        build(a.workspace, a.tag, a.name, a.pictures, only=a.only, trial=a.trial, look_at=a.look)
