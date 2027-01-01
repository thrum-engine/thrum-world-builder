"""What hair grows on and what it is measured from: the finished head, and the portrait the character was designed from.

`Head` reads the published character, so hair always fits the shape people see. Points on it are named by corners of the
shared once-refined mesh, whose numbering is the same for every character. `Portrait` lays that head over a photograph,
so any point of skin can be looked up in it.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..sparse_multires import catmull_clark_operator
from .model import Skin
from .texture import fine_uv, to_linear

GLTF = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
unit = lambda a: a / np.maximum(1e-12, np.linalg.norm(a, axis=-1, keepdims=True))
ramp = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x) - a) / (b - a), 0, 1))


def cover(at: np.ndarray, quads: np.ndarray, shape: tuple[int, int], near: np.ndarray = None) -> np.ndarray:
    """Pixels under quads whose corners lie at `at`: 1 there, or, given how `near` each corner is, how near the nearest quad comes (-9 where none is).
    Every quad is dotted closely instead of drawn, which is a hundred times faster and as good at a pixel or two."""
    a = np.zeros(shape, np.uint8) if near is None else np.full(shape, -9.0, np.float32)
    if not len(quads):
        return a
    p = at[quads]
    size = np.linalg.norm(np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 1], p[:, 2] - p[:, 3], p[:, 3] - p[:, 0]]), axis=2).max(0)
    for low, high, n in ((0, 6, 4), (6, 16, 10), (16, 1e9, 24)):
        k = (size > low) & (size <= high) if low else size <= high
        if not k.any():
            continue
        u, v = (g.ravel()[:, None] for g in np.meshgrid(*[(np.arange(n) + 0.5) / n] * 2))
        w = np.concatenate([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
        q = np.rint(np.einsum("sc,qcd->qsd", w, p[k])).astype(int).reshape(-1, 2)
        ok = (q >= 0).all(1) & (q < [shape[1], shape[0]]).all(1)
        if near is None:
            a[q[ok, 1], q[ok, 0]] = 1
        else:
            np.maximum.at(a, (q[ok, 1], q[ok, 0]), np.einsum("sc,qc->qs", w, near[quads[k]]).ravel()[ok].astype(np.float32))
    return cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def read_glb(path: Path) -> tuple[dict, callable, bytes, int]:
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + n])
    base = 28 + n

    def get(i: int) -> np.ndarray:
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        k, t = WIDE[a["type"]], np.dtype(GLTF[a["componentType"]])
        at, step = base + v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", k * t.itemsize)
        if step == k * t.itemsize:
            return np.frombuffer(raw, t, a["count"] * k, at).reshape(-1, k)
        return np.lib.stride_tricks.as_strided(np.frombuffer(raw, t, (step * a["count"]) // t.itemsize, at), (a["count"], k), (step, t.itemsize)).copy()

    return doc, get, raw, base


class Head:
    """The resting skin of one published character, once refined, with the body model's regions on it. Y up, Z forward, metres."""

    def __init__(self, glb: Path, shaved: bool = False) -> None:
        """shaved: as the pictures of the shaved head show it, without the form that form.py takes from the portraits with hair."""
        from .actor import given_back, split_corners

        self.skin = skin = Skin()
        op, self.quads = catmull_clark_operator(len(skin.index), skin.quads)
        src, _, self.shown = split_corners(self.quads, fine_uv(skin, None, 1))
        doc, get, self.raw, self.base = read_glb(glb)
        self.doc = doc
        mesh = next(m for m in doc["meshes"] if m["name"] == "Body")
        prim = mesh["primitives"][0]
        p = get(prim["attributes"]["POSITION"]).astype(np.float64)
        if len(p) != len(src):
            raise ValueError(f"{glb}: {len(p)} skin points, expected {len(src)}; it was not built on the shared body model")
        n = op.shape[0]
        self.x, self.n, self.glb_of = np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n, np.int64)
        turned = get(prim["attributes"]["NORMAL"])
        if shaved:
            p, turned = given_back(glb.with_name("shaved.bin"), p, turned)
        self.x[src], self.n[src], self.glb_of[src] = p, turned, np.arange(len(src))
        self.of = src  # the point behind each published vertex
        self.uv = np.zeros((n, 2))
        self.uv[src] = get(prim["attributes"]["TEXCOORD_0"])
        names = mesh["extras"]["targetNames"]
        self.morph = {}
        for name, t in zip(names, prim["targets"]):
            d = np.zeros((n, 3))
            d[src] = get(t["POSITION"])
            self.morph[name] = d
        joints, weights = get(prim["attributes"]["JOINTS_0"]), get(prim["attributes"]["WEIGHTS_0"])
        skin_doc = doc["skins"][0]
        self.bones = [doc["nodes"][j]["name"] for j in skin_doc["joints"]]
        self.unbind = get(skin_doc["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        self.joints, self.weights = np.zeros((n, 4), np.int64), np.zeros((n, 4))
        self.joints[src], self.weights[src] = joints, weights
        self.groups = {k: np.asarray(op @ np.asarray(v, np.float64)) for k, v in skin.groups.items()}
        self.lining = np.asarray(op @ skin.cavity.astype(np.float64)) > 0.5
        self.up = op
        self.eyes = {}
        for side in ("Left", "Right"):
            m = next(m for m in doc["meshes"] if m["name"] == "Eye" + side)
            v = get(m["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
            s = np.linalg.lstsq(np.c_[2 * v, np.ones(len(v))], (v**2).sum(1), rcond=None)[0]
            self.eyes[side.lower()] = (s[:3], float(np.sqrt(s[3] + s[:3] @ s[:3])))

    def colour(self, which: np.ndarray) -> np.ndarray:
        """Linear skin colour from the character's texture."""
        image = self.doc["images"][self.doc["textures"][self.doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]]
        v = self.doc["bufferViews"][image["bufferView"]]
        at = self.base + v.get("byteOffset", 0)
        with Image.open(BytesIO(self.raw[at : at + v["byteLength"]])) as im:
            small = np.asarray(im.convert("RGB").resize((1024, 1024), Image.BOX))
        p = np.clip((self.uv[which] * 1024).astype(int), 0, 1023)
        return to_linear(small[p[:, 1], p[:, 0]].astype(np.float64))

    def bare_skin(self) -> np.ndarray:
        """The character's own skin colour on cheeks and forehead, linear."""
        g = self.groups
        return np.median(self.colour((g["left_cheek_region"] + g["right_cheek_region"] + g["forehead_region"] > 0.6) & (g["skin_exterior"] > 0.99)), axis=0)

    def pivot(self, bone: str) -> np.ndarray:
        return np.linalg.inv(self.unbind[self.bones.index(bone)])[:3, 3]

    def bone_weight(self, bone: str) -> np.ndarray:
        return np.where(self.joints == self.bones.index(bone), self.weights, 0).sum(1)

    def patch(self, keep: np.ndarray) -> "Patch":
        """The triangles whose corners are all kept, for finding the nearest skin."""
        q = self.quads[keep[self.quads].all(1)]
        return Patch(self, np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]))


class Patch:
    def __init__(self, head: Head, tris: np.ndarray) -> None:
        self.head, self.tris = head, tris
        self.a, e = head.x[tris[:, 0]], head.x[tris[:, 1:]] - head.x[tris[:, :1]]
        self.e1, self.e2 = e[:, 0], e[:, 1]
        self.normal = unit(np.cross(self.e1, self.e2))
        self.area = 0.5 * np.linalg.norm(np.cross(self.e1, self.e2), axis=1)
        self.tree = cKDTree(head.x[tris].mean(1))

    def nearest(self, p: np.ndarray, k: int = 14) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For each point: triangle, weights of its three corners, distance along the smooth normal (outside positive)."""
        _, c = self.tree.query(p, k=min(k, len(self.tris)))
        w = p[:, None] - self.a[c]
        e1, e2 = self.e1[c], self.e2[c]
        a, b, d = (e1 * e1).sum(2), (e1 * e2).sum(2), (e2 * e2).sum(2)
        x, y = (w * e1).sum(2), (w * e2).sum(2)
        det = np.maximum(a * d - b * b, 1e-20)
        u, v = (d * x - b * y) / det, (a * y - b * x) / det
        # Clamp to the triangle; exact on faces, near enough on rims for triangles this small.
        over = np.maximum(u + v, 1)
        u, v = np.clip(u / over, 0, 1), np.clip(v / over, 0, 1)
        q = self.a[c] + u[..., None] * e1 + v[..., None] * e2
        far = np.linalg.norm(p[:, None] - q, axis=2)
        j = far.argmin(1)
        r = np.arange(len(p))
        t = c[r, j]
        bary = np.stack([1 - u[r, j] - v[r, j], u[r, j], v[r, j]], 1)
        n = unit(np.einsum("nk,nkc->nc", bary, self.head.n[self.tris[t]]))
        return t, bary, np.where(((p - q[r, j]) * n).sum(1) >= 0, 1, -1) * far[r, j]

    def at(self, t: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.tris[t]
        return np.einsum("nk,nkc->nc", bary, self.head.x[c]), unit(np.einsum("nk,nkc->nc", bary, self.head.n[c]))

    def scatter(self, density: np.ndarray, rng: np.random.Generator, spacing: float = 0.55) -> tuple[np.ndarray, np.ndarray]:
        """Random roots, `density` a square metre at every corner, none closer than hairs grow. Returns triangles and weights."""
        d = density[self.tris].max(1)
        over = 1.7
        count = rng.poisson(self.area * d * over)
        t = np.repeat(np.arange(len(self.tris)), count)
        s, v = np.sqrt(rng.random(len(t))), rng.random(len(t))
        bary = np.stack([1 - s, s * (1 - v), s * v], 1)
        want = (bary * density[self.tris[t]]).sum(1)
        keep = rng.random(len(t)) < want / np.maximum(d[t], 1e-9)
        t, bary, want = t[keep], bary[keep], want[keep]
        p = np.einsum("nk,nkc->nc", bary, self.head.x[self.tris[t]])
        # Thin out clusters: a root gives way to an earlier one that is too near.
        gone = np.zeros(len(t), bool)
        reach = spacing / np.sqrt(np.maximum(want, 1.0))
        if len(t):
            pairs = cKDTree(p).query_pairs(float(reach.max()), output_type="ndarray")
            if len(pairs):
                near = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1) < np.minimum(reach[pairs[:, 0]], reach[pairs[:, 1]])
                for i, j in pairs[near]:
                    if not gone[i]:
                        gone[max(i, j)] = True
        # Bring the number back to what was asked for.
        left = np.flatnonzero(~gone)
        total = int(round((density[self.tris].mean(1) * self.area).sum()))
        if len(left) > total:
            left = np.sort(rng.choice(left, total, replace=False))
        return t[left], bary[left]


@dataclass
class Portrait:
    """One photograph with the head laid over it."""

    image: np.ndarray  # linear RGB
    q: np.ndarray
    centre: np.ndarray
    warp: RBFInterpolator | None
    scale: float  # pixels a millimetre at the face
    fit: dict

    @classmethod
    def of(cls, head: Head, path: Path, cache: Path, turned: bool = False) -> "Portrait":
        """`turned`: the person looks some other way than into the camera, by how much is not known."""
        rgb = np.asarray(Image.open(path).convert("RGB"))
        if not cache.is_file():
            idx, uv, sigma = cls.landmarks(head.skin, rgb)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, idx=idx, uv=uv, sigma=sigma)
        d = dict(np.load(cache))
        idx, uv, sigma = d["idx"], d["uv"], d["sigma"]
        x = head.x[idx]  # the refined mesh keeps the first points of the coarse one
        use = (sigma < np.percentile(sigma, 85)) & (head.groups["forehead_region"][idx] < 0.5)
        w = np.minimum(1, np.median(sigma) / sigma[use])
        c = x[use].mean(0)
        s0 = np.ptp(uv[use, 1]) / np.ptp(x[use, 1])
        miss = lambda q: ((cls.camera(q, x[use], c) - uv[use]) * w[:, None]).ravel()
        # Up and down as well as round, when nobody knows how the head stands to the camera.
        ways = [Rotation.from_euler("yx", [yaw, nod]).as_rotvec() for yaw in (-1.5, -0.8, 0.0, 0.8, 1.5) for nod in (-0.4, 0.0, 0.4)] if turned else [np.zeros(3)]
        # The camera found last time serves again while the head is the same.
        mark = f"{hashlib.sha256(head.x[idx].tobytes()).hexdigest()} {turned}"
        ways = ways if str(d.get("mark")) != mark else []
        fits = [least_squares(miss, [*way, np.log(s0), *uv[use].mean(0), 0.2], loss="soft_l1", f_scale=s0 / 800, x_scale=[0.01, 0.01, 0.01, 0.01, 1, 1, 0.05]) for way in ways]
        q = min(fits, key=lambda f: f.cost).x if fits else d["q"]
        if fits:
            np.savez(cache, idx=idx, uv=uv, sigma=sigma, mark=mark, q=q)
        scale = float(np.exp(q[3]) / 1e3)
        p = cls.camera(q, x, c)
        good = sigma < np.percentile(sigma, 90)
        warp = RBFInterpolator(p[good] / scale, (uv - p)[good], neighbors=40, smoothing=2.0, kernel="thin_plate_spline")
        err = np.linalg.norm((uv - p)[good], axis=1) / scale
        fit = {"pixels_a_mm": round(scale, 2), "turn_deg": np.degrees(q[:3]).round(1).tolist(), "camera_m": round(1 / max(1e-3, q[6]), 1), "miss_mm": np.percentile(err, [50, 90]).round(2).tolist()}
        return cls(to_linear(rgb.astype(np.float64)), q, c, warp, scale, fit)

    @classmethod
    def behind(cls, head: Head, path: Path, yaw: float, pixels_a_mm: float) -> "Portrait":
        """A picture without a face in it, from a camera that stood `yaw` degrees round the head (0 in front, 90 on her left). The head is put
        under the top of the figure; `against` then moves it into place."""
        rgb = np.asarray(Image.open(path).convert("RGB"))
        h, w = rgb.shape[:2]
        edge = np.median(rgb[: max(4, h // 100)].reshape(-1, 3), axis=0)
        ys, xs = np.nonzero(np.abs(rgb.astype(int) - edge).sum(2) > 90)
        top = np.percentile(ys, 0.2)
        high = head.x[(head.groups["head"] > 0.5) & (head.groups["skin_exterior"] > 0.5)]
        c = high.mean(0)
        middle = np.median(xs[ys < top + 0.12 / 1e-3 * pixels_a_mm])
        q = np.array([*Rotation.from_euler("y", -yaw, degrees=True).as_rotvec(), np.log(1e3 * pixels_a_mm), middle, top + 1e3 * pixels_a_mm * (high[:, 1].max() - c[1] + 0.012), 0.11])
        return cls(to_linear(rgb.astype(np.float64)), q, c, None, pixels_a_mm, {"pixels_a_mm": round(pixels_a_mm, 2), "turn_deg": [0.0, float(-yaw), 0.0], "camera_m": 9.1})

    def against(self, outline: np.ndarray, ours: np.ndarray) -> "Portrait":
        """Moved and sized so that points of an outline known from the opposite side (metres) come to lie on the outline seen here (pixels)."""
        tree = cKDTree(ours)
        q = self.q.copy()

        def miss(v):
            q[3:6] = self.q[3:6] + v * [1, self.scale * 1e3, self.scale * 1e3]
            return tree.query(self.camera(q, outline, self.centre))[0] / self.scale

        v = least_squares(miss, np.zeros(3), loss="soft_l1", f_scale=2.0, x_scale=[0.02, 0.005, 0.005], bounds=([-0.06, -0.05, -0.05], [0.06, 0.05, 0.05])).x
        off = miss(v)
        scale = float(np.exp(q[3]) / 1e3)
        return replace(self, q=q.copy(), scale=scale, fit={**self.fit, "pixels_a_mm": round(scale, 2), "outline_mm": np.percentile(off, [50, 90]).round(2).tolist()})

    @staticmethod
    def landmarks(skin: Skin, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from scripts.build_mara_gnm_multires_stage0 import _build_glr_to_body_index_map
        from thrum_pipeline.verify.likeness.metrics import detect_glr_landmarks

        slots, body = _build_glr_to_body_index_map(skin.adapter, "vit_large")
        remap = np.full(skin.adapter.num_vertices, -1)
        remap[skin.index] = np.arange(len(skin.index))
        idx = remap[body]
        slots, idx = slots[idx >= 0], idx[idx >= 0]
        # The person stands in the middle. How much of them is in the picture is not known, so look for the face at several
        # sizes below the top of the figure, keep the surest find and look again closer in.
        h, w = rgb.shape[:2]
        edge = np.median(rgb[: max(4, h // 100)].reshape(-1, 3), axis=0)
        rows = np.flatnonzero((np.abs(rgb[:, w * 2 // 5 : w * 3 // 5].astype(int) - edge).sum(2) > 90).mean(1) > 0.15)
        top = rows[0] if len(rows) else 0

        def look(x, y, side):
            x, y, side = max(0, int(x)), max(0, int(y)), int(side)
            crop = rgb[y : y + side, x : x + side]
            s = 512 / side
            crop = cv2.copyMakeBorder(crop, 0, side - crop.shape[0], 0, side - crop.shape[1], cv2.BORDER_REPLICATE)
            uv, sigma, _ = detect_glr_landmarks(cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), preset="vit_large")
            return (np.inf, None, None, s) if uv is None else (float(np.median(sigma)) * side / max(1, np.ptp(uv[:, 1] / s)), uv / s + [x, y], sigma, s)

        sides = [f * (h - top) for f in (0.2, 0.4, 0.75)]
        found = min((look(w / 2 - v / 2, top - v / 12, v) for v in sides if v > 96), key=lambda f: f[0])
        for _ in range(2):
            if found[1] is None:
                raise RuntimeError("No face found in the portrait")
            lo, hi = found[1].min(0), found[1].max(0)
            side = 1.35 * (hi - lo).max()
            found = look(*((lo + hi) / 2 - side / 2), side)
        _, uv, sigma, s = found
        return idx, uv[slots], sigma[slots] / s

    @staticmethod
    def camera(q: np.ndarray, x: np.ndarray, c: np.ndarray) -> np.ndarray:
        p = Rotation.from_rotvec(q[:3]).apply(x - c)
        m = np.exp(q[3]) / (1 - q[6] * p[:, 2])
        return np.stack([q[4] + m * p[:, 0], q[5] - m * p[:, 1]], 1)

    def project(self, x: np.ndarray) -> np.ndarray:
        """Pixel positions. Landmarks pull their surroundings into place; far from the face the camera alone decides."""
        p = self.camera(self.q, x, self.centre)
        c = self.camera(self.q, self.centre[None], self.centre)
        if self.warp is None:
            return p
        near = 1 - ramp(75, 105, np.linalg.norm(p - c, axis=1) / self.scale)
        out = p.copy()
        k = near > 0
        if k.any():
            out[k] += near[k, None] * self.warp(p[k] / self.scale)
        return out

    @property
    def turn(self) -> np.ndarray:
        """Rows are the photograph's right, up and towards-the-viewer axes in the head's space."""
        return Rotation.from_rotvec(self.q[:3]).as_matrix()

    def facing(self, n: np.ndarray) -> np.ndarray:
        return n @ self.turn[2]

    def sample(self, field: np.ndarray, uv: np.ndarray) -> np.ndarray:
        g = uv.astype(np.float32).reshape(-1, 1, 2)
        out = [cv2.remap(field.astype(np.float32), g[i : i + 30000], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(g[i : i + 30000]), -1) for i in range(0, len(g), 30000)]
        return np.concatenate(out).astype(np.float64)
