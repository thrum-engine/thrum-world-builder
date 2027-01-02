"""Find the camera and the light behind a portrait of someone already sculpted, so that a page can photograph the sculpt from the same place in the same light.

    python -m thrum_pipeline.sculpt.joint.portrait workspace/joint/ciara2 --tag v7 --id ciara-v7 --light Window window_front.png ...

Writes `web/public/actors/<id>/targets/<name>.jpg` and an entry in `targets.json` beside it. The camera is given in the resting
body's own space (metres, y up, face toward +z) and moves with the head. What is left between the face points and the picture, in
millimetres, says how much this is the same face.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import least_squares

from . import film
from .sheet_colour import picture

WEB = Path(__file__).resolve().parents[3] / "web/public/actors"


def face_points(rgb: np.ndarray, skin) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Body points, where the picture shows them, and how unsure each is, in pixels."""
    from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

    from .landmarks import _build_glr_to_body_index_map
    from .skin import _faces

    slots, body = _build_glr_to_body_index_map(skin.adapter, "vit_large")
    remap = np.full(skin.adapter.num_vertices, -1)
    remap[skin.index] = np.arange(len(skin.index))
    keep = remap[body] >= 0
    slots, idx = slots[keep], remap[body][keep]
    mp, finder = _faces()
    s = min(1.0, 1024 / max(rgb.shape[:2]))
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))).face_landmarks
    if not found:
        raise RuntimeError("no face found")
    p = np.array([[q.x * rgb.shape[1], q.y * rgb.shape[0]] for q in found[0]])
    c, half = (p.min(0) + p.max(0)) / 2, 0.85 * np.ptp(p, axis=0).max()
    x0, y0, x1, y1 = (int(v) for v in (max(0, c[0] - half), max(0, c[1] - half), min(rgb.shape[1], c[0] + half), min(rgb.shape[0], c[1] + half)))
    s = 512 / max(x1 - x0, y1 - y0)
    uv, sigma, _ = detect_glr_landmarks(cv2.resize(rgb[y0:y1, x0:x1], None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), preset="vit_large")
    if uv is None:
        raise RuntimeError("no face points found")
    ok = (sigma[slots] < 6) & (skin.groups["forehead_region"][idx] < 0.5)
    return idx[ok], uv[slots[ok]] / s + [x0, y0], np.maximum(sigma[slots[ok]], 1.2) / s


def pupils(rgb: np.ndarray) -> list | None:
    """Where the picture shows the middle of each pupil, the person's right eye first, in shares of its width and height; None without a face. So the character can
    look where the person looks and not into the lens, which nobody does in a picture from the side."""
    from .eyelids import both_pupils
    from .skin import _faces

    mp, finder = _faces()

    def find(im: np.ndarray) -> np.ndarray | None:
        s = min(1.0, 1024 / max(im.shape[:2]))
        small = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        f = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(small))).face_landmarks
        return np.array([[q.x * im.shape[1], q.y * im.shape[0]] for q in f[0]]) if f and len(f[0]) >= 478 else None

    p = find(rgb)
    if p is None:
        return None
    c, half = (p.min(0) + p.max(0)) / 2, 0.62 * np.ptp(p, axis=0).max()  # once more, closer
    x0, y0, x1, y1 = (int(v) for v in (max(0, c[0] - half), max(0, c[1] - half), min(rgb.shape[1], c[0] + half), min(rgb.shape[0], c[1] + half)))
    q = find(rgb[y0:y1, x0:x1])
    p, out, irises = p if q is None else q + [x0, y0], [], []
    for k in (468, 473):  # the finder knows the iris to a millimetre
        r = float(np.linalg.norm(p[k + 1 : k + 5] - p[k], axis=1).mean())
        a, (cx, cy) = int(np.ceil(r)), np.rint(p[k]).astype(int)
        if min(cx, cy) < a or cx + a >= rgb.shape[1] or cy + a >= rgb.shape[0] or r < 3:
            return None
        irises.append((*(p[k] - 0.5), r))
    for iris, (hole, sure) in zip(irises, both_pupils(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), irises)):
        at = hole[:2] if sure > 0.3 else np.array(iris[:2])
        out.append([round(float(at[0] + 0.5) / rgb.shape[1], 5), round(float(at[1] + 0.5) / rgb.shape[0], 5)])
    return out


def head_in(rgb: np.ndarray) -> tuple[int, int, int] | None:
    """The square round the head of somebody shown from head to foot, whose face is too small to be found at once: left, top, side."""
    from .skin import _faces

    mp, finder = _faces()
    H, W = rgb.shape[:2]
    for share in (0.5, 0.34, 0.24):
        side = round(share * H)
        for top in np.arange(0, 0.6 * H, side / 2):
            for left in sorted(np.linspace(0, max(W - side, 0), 5), key=lambda v: abs(v + side / 2 - W / 2)):
                x, y = int(left), int(top)
                part = cv2.resize(rgb[y : y + side, x : x + side], (768, 768), interpolation=cv2.INTER_AREA)
                found = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(part))).face_landmarks
                if not found:
                    continue
                p = np.array([[q.x, q.y] for q in found[0]]) * side + [x, y]
                c, half = (p.min(0) + p.max(0)) / 2, int(min(1.5 * np.ptp(p, axis=0).max(), H / 2, W / 2))
                return (int(np.clip(c[0] - half, 0, W - 2 * half)), int(np.clip(c[1] - half, 0, H - 2 * half)), 2 * half)
    return None


def solve(X: np.ndarray, uv: np.ndarray, sigma: np.ndarray, size: tuple[int, int], lens_mm: float = 95.0) -> dict:
    """Camera position, turn and focal length that put these points of a stiff head where the picture has them."""
    W, H = size
    f0 = lens_mm / 36.0 * max(W, H)
    c = X.mean(0)
    up = np.array([W / 2, H / 2])

    def project(q):
        R = cv2.Rodrigues(q[:3])[0]
        p = (X - c) @ R.T + q[3:6]
        return f0 * np.exp(q[6]) * p[:, :2] / p[:, 2:] + up

    # Looking along -z at a face that looks along +z: x stays right to left, y points down, z away from the camera.
    look = np.diag([1.0, -1.0, -1.0])
    px = np.ptp(uv, axis=0).max() / np.ptp(X[:, :2], axis=0).max()
    best = None
    for turn in (0, 35, -35, 70, -70):
        a = np.radians(turn)
        R = look @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        z = f0 / px
        q0 = np.concatenate([cv2.Rodrigues(R)[0].ravel(), np.append((uv.mean(0) - up) / px, z), [0.0]])
        r = least_squares(lambda q: np.append(((project(q) - uv) / sigma[:, None]).ravel(), 6.0 * q[6]), q0, loss="soft_l1", f_scale=1.5, x_scale=[0.1] * 3 + [0.05, 0.05, 0.5, 0.2])
        best = r if best is None or r.cost < best.cost else best
    q = best.x
    R = cv2.Rodrigues(q[:3])[0]
    f = f0 * np.exp(q[6])
    left = np.linalg.norm(project(q) - uv, axis=1) * q[5] / f * 1000
    return {"position": (c - R.T @ q[3:6]).tolist(), "right": R[0].tolist(), "up": (-R[1]).tolist(), "back": (-R[2]).tolist(), "fov_y_deg": float(np.degrees(2 * np.arctan(H / 2 / f))),
            "aspect": W / H, "lens_mm": float(f * 36 / max(W, H)), "metres_away": float(np.linalg.norm(R.T @ q[3:6])),
            "face_mm": [round(float(np.median(left)), 2), round(float(np.percentile(left, 90)), 2)]}


FAR = 12.0  # metres: a sheet is drawn without perspective, and from here on nothing shows whether there is any


def of_the_sheet(ws: Path, tag: str, run: Path, skin, x: np.ndarray) -> dict[str, dict]:
    """The cameras of the heads of a character sheet, as the sculpt was fitted to them: also from the side and from below, where no face is found, and better to half a millimetre than from its points."""
    import scipy.sparse as sp

    from .ears import Cameras
    from .skin_origin import PARTS, joint_shares
    from .skin_sheets import shots

    head = np.flatnonzero(joint_shares(skin)[: len(x), list(PARTS).index("face")] > 0.98)  # what moves with the skull alone: she may hold her neck another way
    cams, out, W = Cameras(ws, tag, skin, own=True), {}, sp.identity(len(x), format="csr")
    for s in shots(ws, run, run / "skin")[0]:
        if not s.head or s.name not in cams.own:
            continue
        P, p, *_ = cams.maps(s.name, W, x)
        q = s.field(np.einsum("nij,nj->ni", P, x) + p)[head]
        X, c = x[head], x[head].mean(0)
        A, *_ = np.linalg.lstsq(np.column_stack([X - c, np.ones(len(X))]), q, rcond=None)
        r, d, at = A[:3, 0], A[:3, 1], A[3] + 0.5
        k = 0.5 * (np.linalg.norm(r) + np.linalg.norm(d))  # pixels a metre
        right = r / np.linalg.norm(r)
        up = -d + (d @ right) * right
        up /= np.linalg.norm(up)
        back, (w, h) = np.cross(right, up), s.size
        eye = c + right * (w / 2 - at[0]) / k + up * (at[1] - h / 2) / k + back * FAR
        left = np.linalg.norm(np.column_stack([X - c, np.ones(len(X))]) @ A - q, axis=1) / k * 1000
        out[s.key] = {"position": eye.tolist(), "right": right.tolist(), "up": up.tolist(), "back": back.tolist(), "fov_y_deg": float(np.degrees(2 * np.arctan(h / 2 / k / FAR))), "aspect": w / h,
                      "lens_mm": float(FAR * k * 36 / max(w, h)), "metres_away": FAR, "face_mm": [round(float(np.median(left)), 2), round(float(np.percentile(left, 90)), 2)]}
    return out


def scene(rgb: np.ndarray) -> np.ndarray:
    """What a camera with the page's film curve (web/lab/skin/film.js) must have seen to give this picture: linear, before the curve."""
    return film.scene(film.linear(rgb))


class Head:
    """The finished sculpt as something to take light from: points, normals, and the colour of its skin without any light on it."""

    def __init__(self, ws: Path, tag: str, skin, baked: str | None = None, rest: Path | None = None) -> None:
        from .detail import Fine
        from .texture import fine_uv, to_linear

        fine = Fine(skin)
        self.x = np.load(rest or next(p for p in (ws / tag / "detail_rest.npy", ws / tag / "refined_rest.npy") if p.is_file()))
        self.tris = fine.tris
        n, f = np.zeros_like(self.x), np.cross(self.x[self.tris[:, 1]] - self.x[self.tris[:, 0]], self.x[self.tris[:, 2]] - self.x[self.tris[:, 0]])
        for i in range(3):
            np.add.at(n, self.tris[:, i], f)
        self.n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        uv = np.zeros((len(self.x), 2))
        uv[fine.quads] = fine_uv(skin, fine)
        paint = cv2.GaussianBlur(np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB")).astype(np.float32), (0, 0), 4)
        side = paint.shape[0]
        at = np.clip(np.column_stack([(1 - uv[:, 1]) * side, uv[:, 0] * side]).astype(int), 0, side - 1)
        self.colour = to_linear(paint[at[:, 0], at[:, 1]].astype(np.float64))
        from .skin import HOME, shown

        if baked and (HOME / baked / "skin.json").is_file():  # the finished skin is nearer to the person than the ten views it began with
            self.colour = shown(baked, uv)
        of = lambda *names: np.max([fine.P @ np.asarray(skin.groups[k]).astype(np.float64) for k in names], 0)
        eye = self.x[np.asarray(of("left_orbital_region", "right_orbital_region")) > 0.5]
        head, low = self.x[:, 1] > eye[:, 1].mean() - 0.17, self.x[:, 1] > eye[:, 1].mean() - 0.30
        self.plain = low & (np.abs(self.x[:, 0]) < 0.085) & (fine.P @ skin.cavity.astype(np.float64) < 0.05) & (of("left_orbital_region", "right_orbital_region") < 0.3)
        self.plain &= (of("lips") < 0.05) if "lips" in skin.groups else True
        self.near = low
        self.trunk = self.x[:, 1] > eye[:, 1].mean() - 0.80  # what can stand in the light, or throw it back
        self.base, self.base_tris = self.x[: len(skin.index)], skin.tris
        self.middle = self.x[head].mean(0)


TO_Y = np.array([0.2126, 0.7152, 0.0722])
BOUNCE = 0.65  # how much of the light on nearby skin comes back from it, beside its own colour


def ways(n: int = 240) -> np.ndarray:
    """Directions spread evenly over the sphere."""
    k = np.arange(n) + 0.5
    y, a = 1 - 2 * k / n, np.pi * (1 + 5**0.5) * k
    r = np.sqrt(1 - y * y)
    return np.column_stack([r * np.sin(a), y, r * np.cos(a)])


def backdrop_of(rgb: np.ndarray) -> list[float]:
    """The colour behind the person, as light: from a strip along the top and down both sides."""
    im = cv2.resize(rgb, (round(1000 * rgb.shape[1] / rgb.shape[0]), 1000), interpolation=cv2.INTER_AREA)
    edge = np.concatenate([im[:40].reshape(-1, 3), im[:500, :25].reshape(-1, 3), im[:500, -25:].reshape(-1, 3)])
    # In a close portrait hair reaches the edges. Walls of a portrait are nearly grey, hair and skin are not.
    high = edge.max(1).astype(float)
    grey = (high - edge.min(1)) < 0.14 * np.maximum(high, 1)
    grey &= high > np.percentile(high[grey], 50) * 0.7 if grey.mean() > 0.02 else False
    if grey.mean() > 0.02:
        edge = edge[grey]
    return paper([float(q) for q in np.median(scene(edge), 0)])


PAPER = 1.11  # the light of a white wall. A photograph shows it as 252 of 255; above that the film says no more how bright it was


def paper(wall: list[float]) -> list[float]:
    """Up there one step of the picture is an eighth of the light. A wall read as 253, 254, 253 would come out an eighth too green, and too bright: single hairs before it
    turned green or vanished. So white is one white."""
    return [PAPER] * 3 if min(wall) > 1.0 and max(wall) < 1.6 * min(wall) else [round(q, 4) for q in wall]


WALL = (0.35, 0.9)  # from where to where, as the cosine of the angle to straight behind the person, the wall in the picture is taken to fill the room


def room_behind(lamp: dict, cam: dict, backdrop: list[float]) -> dict:
    """The light of a portrait, with the wall behind the person in it. A face says nothing about what is behind it, so the fit leaves that side black; but the wall is in the
    picture, and hair, ears, jaw and shoulders are lit by it from behind."""
    d = lamp["dome"]
    w, h = d["width"], d["height"]
    dome = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(h, w, 3).astype(np.float64)
    v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi - np.pi / 2, (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, indexing="ij")
    G = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1)
    far = np.clip((G @ -np.asarray(cam["back"]) - WALL[0]) / (WALL[1] - WALL[0]), 0, 1)
    wall = (far * far * (3 - 2 * far))[..., None] * np.asarray(backdrop)
    return {**lamp, "backdrop": list(backdrop), "dome": {**d, "half": base64.b64encode(np.maximum(dome, wall).astype(np.float16).tobytes()).decode()}, "behind": True}


def light_of(rgb: np.ndarray, cam: dict, head: Head, *, count: int = 5000, inside: dict | None = None) -> dict:
    """Which light, from which directions, makes this skin look as it does in the picture. Shadows that head and
    trunk throw on the face are counted in, and the light they throw back into them."""
    from scipy.optimize import lsq_linear
    from scipy.spatial import cKDTree

    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth

    H = 1000
    im = cv2.resize(rgb, (round(H * rgb.shape[1] / rgb.shape[0]), H), interpolation=cv2.INTER_AREA)
    W = im.shape[1]
    right, up, back = (np.array(cam[k]) for k in ("right", "up", "back"))
    view = CameraModel(cam_pos=np.array(cam["position"]), right=right, up=up, fwd=-back, width=W, height=H, camera_mode="pinhole", fx=H / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), cx=W / 2, cy=H / 2)
    use = head.near[head.tris].all(1)
    tris = head.tris[use]
    tid, _ = rasterize_triangle_id_and_depth(head.x, tris, view)
    ok = tid >= 0
    ok[ok] = head.plain[tris[tid[ok]]].all(1)
    # Only what looks like skin: hair, brows and cloth hide the rest.
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 1.5).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    hue, chroma = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])), np.hypot(lab[..., 1], lab[..., 2])
    h0, c0 = np.median(hue[ok]), np.median(chroma[ok])
    ok &= (np.abs(hue - h0) < 22) & (chroma < 1.7 * c0) & (chroma > 0.4 * c0)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    ys, xs = np.nonzero(ok)
    pick = np.random.default_rng(0).choice(len(ys), min(count, len(ys)), replace=False)
    ys, xs = ys[pick], xs[pick]
    t = tris[tid[ys, xs]]
    p, n, colour = head.x[t].mean(1), head.n[t].mean(1), head.colour[t].mean(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    seen = scene(cv2.GaussianBlur(im, (0, 0), 2.0))[ys, xs]
    D = ways()
    A = np.maximum(n @ D.T, 0) * (4 * np.pi / len(D)) / np.pi
    all_round = A.sum(1)
    small = head.trunk[: len(head.base)][head.base_tris].all(1)
    for j, d in enumerate(D):  # a depth picture from each direction says who stands in the light
        side = np.cross([0, 1, 0], d)
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-3 else np.array([1.0, 0, 0])
        c = CameraModel(cam_pos=head.middle + d, right=side, up=np.cross(d, side), fwd=-d, width=300, height=300, camera_mode="ortho", cx=150, cy=150, ortho_scale_m=0.5)
        _, z = rasterize_triangle_id_and_depth(head.base, head.base_tris[small], c)
        q, far = c.project(p + 0.004 * n)
        a, b = np.clip(np.rint(q[:, 0]).astype(int), 0, 299), np.clip(np.rint(q[:, 1]).astype(int), 0, 299)
        z = np.where(np.isfinite(z) & (z > 0), z, 9.0)
        A[:, j] *= far < z[b, a] + 0.004
    # Where skin stands in the way it throws light back: under the chin, beside the nose and in the eye sockets it is never as dark as shadow alone would
    # make it. Left out, that light would be taken for a lamp below the person. The share is the one the page uses (skin.js, maps.bounce).
    A += (all_round - A.sum(1))[:, None] * (BOUNCE * float((colour @ TO_Y).mean())) * A.mean(0)
    tree = cKDTree(D)
    near = tree.query(D, k=7)[1][:, 1:]
    rows = np.repeat(np.arange(len(D)), 6)
    S = np.zeros((len(rows), len(D)))
    S[np.arange(len(rows)), rows], S[np.arange(len(rows)), near.ravel()] = 1, -1
    typical = np.sqrt((A**2).sum(0).mean())
    # How much light comes from where is read from brightness alone. Its colour cannot be told from the skin's own, which is redder in every shadow,
    # so lamp and surroundings each get one tint, held close to white.
    bright, pale, w = seen @ TO_Y, colour @ TO_Y, np.ones(len(p))
    M, k = A * pale[:, None], typical * pale.mean()
    # A face hardly tells light from below from light all round, so what is not needed from there is not assumed: rooms and skies are brighter above.
    shy = 0.01 + 0.12 * np.clip(-D[:, 1] + 0.1, 0, 1)
    for _ in range(5):
        Y = lsq_linear(np.vstack([M * w[:, None], 0.10 * k * S, np.diag(shy * k)]), np.concatenate([bright * w, np.zeros(len(S) + len(D))]), bounds=(0, np.inf), max_iter=80).x
        rest = M @ Y - bright
        w = 1 / (1 + (rest / (0.10 * np.median(bright))) ** 2)
    # The brightest patch becomes a lamp, because only a lamp throws a clear shadow; what is left surrounds the person.
    one = 4 * np.pi / len(D)
    heat = np.array([Y[(D @ d) > np.cos(np.radians(28))].sum() for d in D])
    peak = D[np.where(D[:, 1] > 0.05, heat, 0).argmax()]
    patch = (D @ peak) > np.cos(np.radians(28))
    floor = np.median(Y[~patch])
    more = np.where(patch, np.maximum(Y - floor, 0), 0)
    if ((A @ more) * pale).sum() < 0.06 * bright.sum():  # it hardly reaches the face, so nothing is known about it
        more = more * 0
    lum = float(more.sum() * one)
    aim = (D * (more if lum else Y)[:, None]).sum(0)
    aim /= max(np.linalg.norm(aim), 1e-9)
    # How wide the lamp is, as half the angle of an even disc that spreads as much, in the page's own measure of soft shadows (skin.js breadth).
    off_axis = np.degrees(np.arccos(np.clip(D @ aim, -1, 1)))
    half = 2**0.5 * float(np.sqrt((more * off_axis**2).sum() / more.sum())) if lum else 9.0
    wide = round(float(np.clip((half / 0.35) ** 0.5, 1, 9)), 1)
    sky = np.where(patch, np.minimum(Y, floor), Y) if lum else Y
    parts = np.column_stack([A @ more, A @ sky])
    tint = np.ones((2, 3))
    for c in range(3):
        G = parts * colour[:, c : c + 1]
        hold = 1.0 * (G**2).sum(0)
        tint[:, c] = np.clip(np.linalg.solve((G * w[:, None]).T @ G + np.diag(hold + 1e-9), (G * w[:, None]).T @ seen[:, c] + hold + 1e-9), 0.5, 1.8)
    tint /= tint @ TO_Y[:, None]
    v, u = np.meshgrid((np.arange(24) + 0.5) / 24 * np.pi - np.pi / 2, (np.arange(48) + 0.5) / 48 * 2 * np.pi - np.pi, indexing="ij")
    G = np.stack([np.cos(v) * np.sin(u), np.sin(v), np.cos(v) * np.cos(u)], -1).reshape(-1, 3)
    share = np.exp((G @ D.T - 1) * 60)
    dome = (share @ sky)[:, None] / share.sum(1, keepdims=True) * tint[1]
    off = np.abs(rest) / np.maximum(bright, 1e-3)
    if inside is not None:  # for looking into it
        inside.update(xs=xs / W, ys=ys / H, p=p, n=n, colour=colour, seen=seen, Y=Y, D=D, A=A, more=more, sky=sky, aim=aim, tint=tint, rest=rest)
    return {"key": {"az": float(np.degrees(np.arctan2(aim[0], aim[2]))), "el": float(np.degrees(np.arcsin(aim[1]))), "colour": tint[0].round(3).tolist(), "E": round(lum, 3), "wide": wide},
            "dome": {"width": 48, "height": 24, "half": base64.b64encode(dome.astype(np.float16).tobytes()).decode()},
            "backdrop": backdrop_of(rgb),
            "left_over": round(float(np.median(off)), 3)}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True)
    a.add_argument("--light", default="Window")
    a.add_argument("--skin", help="the finished skin to read the light with, if it is not the one named like the person")
    a.add_argument("--height", type=int, default=1600)
    a.add_argument("--whole", help="which of the pictures shows the person from head to foot, as `match.py` has read it (<ws>/match/master): its light is taken from all the skin in it, because a face "
                   "cannot tell a bright floor from a bright ceiling and then the legs stand in a light that never was")
    a.add_argument("--book", default="targets.json", help="where the cameras and lights are written; another name keeps pictures that are only for a test out of everybody's way")
    a.add_argument("--lamps", action="store_true", help="only the light again, with the cameras the book has: whenever the skin or its shine has changed")
    a.add_argument("--bald", default="", help="names of the pictures in which the head is shaved, with commas: there the page leaves the hair out")
    a.add_argument("--sheet", type=Path, help="the pictures are heads of this run of sheet 1, drawn larger: their cameras are those the sculpt was fitted with")
    a.add_argument("pictures", nargs="+", type=Path)
    o = a.parse_args()
    from .detail import Fine
    from .model import Skin
    from .skin_light import light_of as light_and_shine
    from .skin_light import light_on_figure
    from .form import shown

    torch.set_num_threads(2)
    skin = Skin()
    head = Head(o.ws, o.tag, skin, o.skin or o.id)
    from .skin import HOME, Body

    finished = (HOME / (o.skin or o.id) / "skin.json").is_file()
    if finished:  # with a finished skin its shine is known, and shine is a small picture of the lamp: see skin_light.py
        head.shine = np.asarray(Fine(skin).P @ Body().shine)
        head.shine[:, 0] /= 0.25
    # A portrait with hair shows the face in the form that form.py gave it; the shaved heads show the sculpt.
    haired, bald = head, o.bald.split(",")
    if not o.sheet and shown(o.ws / o.tag).name == "form_rest.npy" and any(p.stem not in bald for p in o.pictures):
        haired = Head(o.ws, o.tag, skin, o.skin or o.id, shown(o.ws / o.tag))
        if finished:
            haired.shine = head.shine
    of_picture = lambda stem: head if stem in bald else haired
    x = head.x[: len(skin.index)]
    out = WEB / o.id / "targets"
    out.mkdir(parents=True, exist_ok=True)
    where = out.parent / o.book
    book = json.loads(where.read_text()) if where.is_file() else {}
    known = of_the_sheet(o.ws, o.tag, o.sheet, skin, x) if o.sheet else {}
    laid = o.ws / o.tag / "onto_cast.json"
    if laid.is_file():  # the face was laid onto this picture, in this camera: another one would move it off again
        told = json.loads(laid.read_text())
        known[told["picture"]] = dict(told["camera"])
    again = []  # pictures in which the person wears a grey shirt: they are read twice, see skin_light.light_of
    for path in o.pictures:
        head = of_picture(path.stem)
        x = head.x[: len(skin.index)]
        whole = rgb = np.asarray(picture(path))
        if o.lamps and finished and path.stem in book:
            cam = book[path.stem]["camera"]
            print(f"[portrait] {path.name}, light only")
            if "window" in cam and path.stem != o.whole:  # the camera is that of a square round the head
                side = whole.shape[0] / cam["window"][3]
                left, top = (round(-v * side) for v in cam["window"][:2])
                rgb = rgb[top : top + round(side), left : left + round(side)]
            lamp = light_on_figure(o.ws, o.tag, o.skin or o.id, cam) if path.stem == o.whole else light_and_shine(rgb, cam, head)
            if "cloth" in lamp:
                again.append((path.stem, rgb, cam))
            book[path.stem]["lamp"] = room_behind(lamp, cam, backdrop_of(rgb))
            continue
        try:
            window, cam = None, known.get(path.stem)
            try:
                if cam is None:
                    idx, uv, sigma = face_points(rgb, skin)
            except RuntimeError:
                window = head_in(rgb)
                if window is None:
                    raise
                left, top, side = window
                rgb = rgb[top : top + side, left : left + side]
                idx, uv, sigma = face_points(rgb, skin)
            cam = cam or solve(x[idx], uv, sigma, (rgb.shape[1], rgb.shape[0]))
            if window:  # the camera is that of the head; what it saw is this much larger, in heights of the head's square: left, top, width, height
                cam["window"] = [round(float(v) / side, 5) for v in (-left, -top, whole.shape[1], whole.shape[0])]
        except RuntimeError as e:
            print(f"[portrait] {path.name}: {e}")
            continue
        h = min(o.height * (2 if window else 1), whole.shape[0])
        Image.fromarray(whole).resize((round(h * whole.shape[1] / whole.shape[0]), h), Image.LANCZOS).save(out / f"{path.stem}.jpg", quality=95)
        if finished and path.stem == o.whole:
            lamp = light_on_figure(o.ws, o.tag, o.skin or o.id, cam)
        else:
            lamp = light_and_shine(rgb, cam, head) if finished else light_of(rgb, cam, head)
        if "cloth" in lamp:
            again.append((path.stem, rgb, cam))
        lamp = room_behind(lamp, cam, backdrop_of(rgb))
        book[path.stem] = {"picture": f"targets/{path.stem}.jpg", "from": os.path.relpath(path, WEB.parents[2]), "light": o.light, "camera": cam, "lamp": lamp, "pupils": pupils(whole), **({"bald": True} if path.stem in o.bald.split(",") else {})}
        print(f"[portrait] {path.name}: {cam['lens_mm']:.0f} mm lens from {cam['metres_away']:.2f} m, face {cam['face_mm'][0]} mm off the sculpt, nine in ten under {cam['face_mm'][1]}; "
              f"light from {lamp['key']['az']:.0f} deg round and {lamp['key']['el']:.0f} up, {lamp['left_over']:.0%} of the brightness unexplained, tints {lamp['key']['colour']}")
    if len(again) > 1:
        shirt = float(np.median([book[k]["lamp"]["cloth"] for k, _, _ in again]))
        print(f"[portrait] a grey shirt in {len(again)} pictures, which throws back {shirt:.2f} of the light")
        for k, rgb, cam in again:
            print(f"[portrait] {k} once more, with the shirt")
            book[k]["lamp"] = room_behind(light_and_shine(rgb, cam, of_picture(k), cloth=shirt), cam, backdrop_of(rgb))
    where.write_text(json.dumps(book, indent=1))


if __name__ == "__main__":
    main()
