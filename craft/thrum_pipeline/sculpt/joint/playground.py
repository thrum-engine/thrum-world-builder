"""Make a published character small enough to open quickly, on a phone too, for web/lab/playground.html.

    THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.sculpt.joint.playground ciara henrik

The page rebuilds the same scene from it, vertex for vertex, so whatever was made against character.glb still fits. What the body model gives
every character alike (layout, bone weights, faces and a fallback for older exports) is stored once and shared.
softbody.response supplies the actual fitted material for both the full and compact loads.

    web/public/lab/playground/shared-*.bin    once for everybody with the same skeleton, named after what is in it
    web/public/lab/playground/<id>/pack.json  what is where, and which character.glb it was made from
    web/public/lab/playground/<id>/pack.bin   shape, expressions, movement
    web/public/lab/playground/<id>/*.webp     pictures in two sizes
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import struct
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from ...contract import ROOT

HOME = ROOT / "web/public/lab/playground"
TYPES = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDE = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# Finest step kept, in the unit of the value. Positions are metres.
STEP = {"POSITION": 1e-5, "TEXCOORD_0": 1 / 65536, "JOINTS_0": 1, "WEIGHTS_0": 1 / 4095, "_FLESH_NODE": 1, "_FLESH_WEIGHT": 1 / 4095, "_BASEWEAR": 1e-4}
MORPH = {"POSITION": 5e-6, "NORMAL": 1 / 1000}
FORMAT = 1
TRUNK = ("Hips", "Spine", "Spine1", "Spine2")


# ---- numbers into bytes and back. web/lab/unpack.js does the second half in the browser.

class Ring:
    """Guesses each vertex from its neighbours with a lower number. On a subdivided mesh that is nearly right, so little is left to store."""

    def __init__(self, count: int, faces: np.ndarray) -> None:
        a, b = faces.reshape(-1), np.roll(faces, -1, 1).reshape(-1)
        self.lo, self.hi = np.minimum(a, b), np.maximum(a, b)
        self.count, self.known = count, np.bincount(self.hi, minlength=count)

    def __call__(self, q: np.ndarray) -> np.ndarray:
        s = np.stack([np.bincount(self.hi, weights=q[self.lo, k], minlength=self.count) for k in range(q.shape[1])], 1)
        guess = np.trunc(s / np.maximum(self.known, 1)[:, None]).astype(np.int64)
        alone = self.known == 0
        guess[alone] = before(q)[alone]
        return guess


def before(q: np.ndarray) -> np.ndarray:
    return np.vstack([np.zeros((1, q.shape[1]), np.int64), q[:-1]])


def planes(q: np.ndarray, guess: np.ndarray) -> tuple[bytes, int]:
    """What the guess missed, small numbers first, one byte of every number after another."""
    r = q - guess
    z = np.where(r < 0, -2 * r - 1, 2 * r).astype(np.uint64).T.reshape(-1)
    n = 1
    while n < 4 and (z >> (8 * n)).any():
        n += 1
    return b"".join(((z >> (8 * i)) & 255).astype(np.uint8).tobytes() for i in range(n)), n


def octahedral(v: np.ndarray, top: int) -> np.ndarray:
    v = v[:, :3] / np.maximum(np.abs(v[:, :3]).sum(1, keepdims=True), 1e-12)
    x, y, under = v[:, 0], v[:, 1], v[:, 2] < 0
    fold = lambda a, b: (1 - np.abs(b)) * np.where(a >= 0, 1, -1)
    return np.rint(np.stack([np.where(under, fold(x, y), x), np.where(under, fold(y, x), y)], 1) * top).astype(np.int64)


class Writer:
    def __init__(self) -> None:
        self.data, self.views = bytearray(), []

    def add(self, view: dict, blob: bytes) -> dict:
        view |= {"at": len(self.data)}
        self.data += blob
        self.views.append(view)
        return view

    def ints(self, q: np.ndarray, guess: np.ndarray | None, **more) -> dict:
        blob, n = planes(q, before(q) if guess is None else guess)
        return self.add({"kind": "ints", "count": len(q), "wide": q.shape[1], "planes": n, "ring": guess is not None, **more}, blob)

    def number(self, a: np.ndarray, step: float, ring: Ring | None, out: str = "f4") -> dict:
        q = np.rint(a.astype(np.float64) / step).astype(np.int64)
        return self.ints(q, ring(q) if ring else None, step=step, out=out)

    def direction(self, a: np.ndarray, top: int, ring: Ring | None) -> dict:
        q = octahedral(a.astype(np.float64), top)
        if a.shape[1] == 4:  # a tangent also says which way round the picture lies
            q = np.column_stack([q, np.where(a[:, 3] < 0, -1, 1)])
        return self.ints(q, ring(q) if ring else None, top=top, out="dir")

    def raw(self, a: np.ndarray) -> dict:
        return self.add({"kind": "raw", "bytes": a.nbytes}, a.tobytes())


# ---- reading a character

class Model:
    def __init__(self, path: Path) -> None:
        self.raw = path.read_bytes()
        n = struct.unpack_from("<I", self.raw, 12)[0]
        self.doc, self.base = json.loads(self.raw[20 : 20 + n]), 28 + n
        self.sha = hashlib.sha256(self.raw).hexdigest()

    def view(self, i: int) -> bytes:
        v = self.doc["bufferViews"][i]
        at = self.base + v.get("byteOffset", 0)
        return self.raw[at : at + v["byteLength"]]

    def get(self, i: int) -> np.ndarray:
        a = self.doc["accessors"][i]
        v = self.doc["bufferViews"][a["bufferView"]]
        t, k = np.dtype(TYPES[a["componentType"]]), WIDE[a["type"]]
        if v.get("byteStride", k * t.itemsize) != k * t.itemsize or "sparse" in a:
            raise ValueError("Interleaved or sparse data is not expected in a character")
        return np.frombuffer(self.raw, t, a["count"] * k, self.base + v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)


def quads_of(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool] | None:
    """Pairs of triangles back into four-sided faces, which diagonal cut each, and whether partners are neighbours in the list. None if made another way."""
    if len(tris) % 2:
        return None
    half = len(tris) // 2
    for near, a, b in ((True, tris[0::2], tris[1::2]), (False, tris[:half], tris[half:])):
        first = (a[:, 0] == b[:, 0]) & (a[:, 2] == b[:, 1])
        second = (a[:, 1] == b[:, 0]) & (a[:, 2] == b[:, 2]) if not first.all() else first
        if (first | second).all():
            return np.where(first[:, None], np.column_stack([a, b[:, 2]]), np.column_stack([a[:, 0], a[:, 1], b[:, 1], a[:, 2]])), first, near
    return None


def facing(v: np.ndarray, f: np.ndarray, weld: np.ndarray) -> np.ndarray:
    """Vertex normals that ignore texture seams."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    n = np.stack([np.bincount(weld[f].reshape(-1), weights=np.repeat(fn[:, k], 3), minlength=weld.max() + 1) for k in range(3)], 1)[weld]
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)


# ---- what all characters share

def pull_layout() -> tuple[np.ndarray, np.ndarray]:
    """How many millimetres skin gives when pulled, per exported body vertex; 255 marks the lining of mouth and eye sockets."""
    from ..sparse_multires import catmull_clark_operator
    from .actor import split_corners
    from .model import Skin
    from .texture import fine_uv

    skin = Skin()
    g, part = skin.groups, np.array(skin.parts)[skin.part]
    mm = np.full(len(skin.index), 12.0)
    for test, value in ((lambda n: n == "torso", 18), (lambda n: n.endswith("_arm"), 14), (lambda n: n.endswith("_elbow"), 10), (lambda n: n.endswith("_hand"), 4),
                        (lambda n: n.endswith("_leg"), 15), (lambda n: n.endswith("_knee"), 9), (lambda n: n.endswith("_foot"), 3), (lambda n: n == "head", 4)):
        mm[np.array([test(n) for n in part])] = value
    names = list(skin.names)
    neck = (skin.lbs_w * (skin.lbs_idx == names.index("neck"))).sum(1).numpy()
    mm = np.maximum(mm, 16 * neck)
    for name, value in (("forehead_region", 5), ("middle_brow_region", 6), ("chin_region", 11), ("nose_region", 7), ("upper_lip_region", 13), ("lower_lip_region", 13), ("upper_lip", 14), ("lower_lip", 14), ("ears", 12),
                        *((f"{s}_{n}", v) for s in ("left", "right") for n, v in (("cheek_region", 24), ("zygomatic_region", 14), ("infraorbital_region", 12), ("parotid_region", 20), ("temple_region", 7), ("orbital_region", 6), ("brow_region", 7)))):
        at = g[name] > 0.5
        mm[at] = np.maximum(value, mm[at]) if name in ("lower_lip_region", "upper_lip_region") else value
    # The upper bridge has the skull's backing. Blend to the existing
    # nasal response at the projecting tip using the shared template's
    # eye line. The final footprint is integrated on each actor's surface.
    nose = g["nose_region"] > 0.5
    orbit = (g["left_orbital_region"] > 0.5) | (g["right_orbital_region"] > 0.5)
    x = skin.v0.numpy()
    tip = x[nose & ~skin.cavity]
    high, low = np.median(x[orbit, 1]), tip[tip[:, 2].argmax(), 1]
    if high > low:
        t = np.clip((high - x[nose, 1]) / (high - low), 0, 1)
        mm[nose] = 4 + (mm[nose] - 4) * t * t * (3 - 2 * t)
    a, b = skin.quads.reshape(-1), np.roll(skin.quads, -1, 1).reshape(-1)
    known = np.maximum(np.bincount(np.r_[a, b], minlength=len(mm)), 1)
    for _ in range(24):  # tissue has no borders
        mm = 0.4 * mm + 0.6 * np.bincount(np.r_[a, b], weights=np.r_[mm[b], mm[a]], minlength=len(mm)) / known
    op, quads = catmull_clark_operator(len(skin.index), skin.quads)
    src, uv, _ = split_corners(quads, fine_uv(skin, None, 1))
    out = np.clip(np.rint(op @ mm), 1, 60)
    out[op @ skin.cavity.astype(np.float64) > 0.5] = 255
    # Same corner order and texture orientation as the exported Body (actor.build).
    layout = np.column_stack((uv[:, 0], 1 - uv[:, 1])).clip(0, 1).astype("<f4")
    return layout, out[src].astype(np.uint8)


def pull() -> np.ndarray:
    return pull_layout()[1]


def pull_for(uv: np.ndarray) -> np.ndarray | None:
    layout, field = pull_layout()
    return field if np.array_equal(layout, uv) else None


def touch_key(uv: np.ndarray) -> str:
    """The sculpt, rig and quad diagonals may change. The ordered UVs must not."""
    return "touch-" + hashlib.sha256(np.asarray(uv, dtype="<f4").tobytes()).hexdigest()


def publish_touch(layout: tuple[np.ndarray, np.ndarray] | None = None) -> Path:
    """Small shared attachment for full glTF loads. Never repack or rewrite an existing actor."""
    uv, field = pull_layout() if layout is None else layout
    HOME.mkdir(parents=True, exist_ok=True)
    path = HOME / (touch_key(uv) + ".bin")
    blob = gzip.compress(field.tobytes(), 9, mtime=0)
    if not path.is_file() or path.read_bytes() != blob:
        with tempfile.NamedTemporaryFile(dir=HOME, delete=False) as out:
            out.write(blob)
        temp = Path(out.name)
        try:
            temp.chmod(0o644)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return path


# ---- the plain suit everybody wears until there are clothes

def suit(V: np.ndarray, tris: np.ndarray, pivots: dict[str, np.ndarray], arm: np.ndarray, leg: np.ndarray, trunk: np.ndarray) -> dict[str, np.ndarray]:
    """A stretched layer over this body: how far each vertex lies inside the nearest hem, where the cloth stands off it, and which way the cloth faces.

    Cloth under tension touches what sticks out and spans what does not. That is the least stretched surface outside the body: a quadratic with a floor."""
    from scipy.sparse import coo_matrix, diags, eye
    from scipy.sparse.linalg import splu

    _, first, weld = np.unique(np.rint(V / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    P, F, arm, leg = V[first], weld[tris], arm[first], leg[first]
    N = facing(P, F, np.arange(len(P)))

    # Hems, cut by planes and cylinders on this body's own joints, so that they come out straight whatever the skin weights do.
    soft = lambda a, b, k=0.012: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
    along = lambda a, b: ((b - a) / np.linalg.norm(b - a), np.linalg.norm(b - a))
    axis, _ = along(pivots["Neck"], pivots["Head"])
    up = (P - pivots["Neck"]) @ axis
    out = np.linalg.norm(P - pivots["Neck"] - up[:, None] * axis, axis=1)
    throat = np.median(out[(np.abs(up - 0.035) < 0.006) & (arm < 0.3)])  # how thick this neck is
    # A round neck: bare is what lies near the neck's own axis, which ends at its base. Moved forward, so that the back sits higher than the front.
    away = P - pivots["Neck"] - np.array([0, 0, 0.3 * throat])
    away -= np.maximum(away @ axis, 0)[:, None] * axis
    inside = soft(0.05 - up, np.linalg.norm(away, axis=1) - 1.27 * throat, 0.03)
    for s in ("Left", "Right"):
        d, long = along(pivots[s + "Arm"], pivots[s + "ForeArm"])
        t = (P - pivots[s + "Arm"]) @ d
        mine = (arm > 0.25) & (np.sign(P[:, 0]) == np.sign(pivots[s + "Arm"][0]))
        inside[mine] = soft(inside[mine], 0.42 * long - t[mine])
        d, long = along(pivots[s + "UpLeg"], pivots[s + "Leg"])
        t = (P - pivots[s + "UpLeg"]) @ d
        mine = ((leg > 0.02) | (P[:, 1] < pivots[s + "UpLeg"][1])) & (np.sign(P[:, 0]) == np.sign(pivots[s + "UpLeg"][0])) & (arm < 0.25)
        inside[mine] = soft(inside[mine], 0.48 * long - t[mine])

    # Nobody may ever be shown without it: everything between the collarbones and the top of the thighs has to be covered.
    must = (trunk[first] > 0.6) & (P[:, 1] < pivots["Neck"][1] - 0.13)
    if must.sum() < 1000 or (inside[must] < 0.004).any():
        raise ValueError(f"The suit leaves {(inside[must] < 0.004).sum()} of {must.sum()} places on the trunk bare; its hems are wrong for this body")
    ease = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    floor = 0.0014 * ease(0, 0.004, inside) + 0.0016 * ease(0.004, 0.05, inside)
    free = np.flatnonzero(inside > 0.005)
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    e = e[(inside[e] > -0.004).all(1)]
    n = len(P)
    W = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr()
    # The cloth leaves the body along a direction that ignores folds narrower than a few centimetres.
    M = splu((eye(n) + 60 * L).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(N)
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    # Energy ½Σ|(p+dm)ᵢ-(p+dm)ⱼ|² in the one number d for each vertex.
    i, j = e.T
    dot = (M[i] * M[j]).sum(1)
    A = (diags(np.asarray(W.sum(1)).ravel()) - coo_matrix((np.r_[dot, dot], (np.r_[i, j], np.r_[j, i])), shape=(n, n))).tocsr()
    b = -((L @ P) * M).sum(1)
    held = np.setdiff1d(np.arange(n), free)
    b = (b - A[:, held] @ floor[held])[free]
    A = A[free][:, free]
    low, rho = floor[free], 0.06
    solve = splu((A + rho * eye(len(free))).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve
    z, u = low.copy(), np.zeros(len(free))
    for k in range(400):
        x = solve(b + rho * (z - u))
        old, y = z, 1.7 * x - 0.7 * z
        z = np.maximum(y + u, low)
        u += y - z
        if np.abs(z - old).max() < 1e-6:
            break
    d = floor.copy()
    d[free] = z
    d[inside <= 0] = 0
    H = P + d[:, None] * M
    # Where the direction leaves a hem it turns into the skin's own, so that the edge lies flat.
    edge = ease(0.0, 0.02, inside)[:, None]
    H = edge * H + (1 - edge) * (P + d[:, None] * N)
    worn = inside > -0.004
    face = facing(H, F, np.arange(n))
    face[~worn] = N[~worn]
    return {"inside": inside[weld], "off": (H - P)[weld], "face": face[weld], "steps": k + 1, "through": through(H[free], P, N, F)}


def through(points: np.ndarray, P: np.ndarray, N: np.ndarray, F: np.ndarray) -> float:
    """Share of points that lie more than a millimetre inside the body, by the nearest place on it."""
    from scipy.spatial import cKDTree

    _, k = cKDTree(P).query(points)
    return float((((points - P[k]) * N[k]).sum(1) < -1e-3).mean())


# ---- one character

def picture(data: bytes, size: int, *, exact: bool) -> bytes:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.width > size:
        im = im.resize((size, size), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    # Normal maps are numbers, not a picture: a lossy file would smear one axis into the other.
    im.save(out, "WEBP", **({"lossless": True, "quality": 80, "method": 6} if exact else {"quality": 88, "method": 6, "use_sharp_yuv": True}))
    return out.getvalue()


def suit_of(m: Model, p: dict, tris: np.ndarray, log) -> dict[str, np.ndarray]:
    t0 = time.monotonic()
    skin = m.doc["skins"][0]
    names = [m.doc["nodes"][j]["name"] for j in skin["joints"]]
    at = {n: np.linalg.inv(k.reshape(4, 4).T)[:3, 3] for n, k in zip(names, m.get(skin["inverseBindMatrices"]).astype(np.float64))}
    J, W = m.get(p["attributes"]["JOINTS_0"]).astype(int), m.get(p["attributes"]["WEIGHTS_0"]).astype(np.float64)
    share = lambda test: (W * np.array([test(n) for n in names])[J]).sum(1)
    out = suit(m.get(p["attributes"]["POSITION"]).astype(np.float64), tris, at, share(lambda n: any(k in n for k in ("Arm", "Hand"))), share(lambda n: any(k in n for k in ("Leg", "Foot", "Toe"))), share(lambda n: n in TRUNK))
    log(f"[playground] suit: stands up to {1000 * np.linalg.norm(out['off'], axis=1).max():.0f} mm off the skin, {100 * out['through']:.2f} % of it inside the body, {out['steps']} rounds, {time.monotonic() - t0:.0f} s")
    return out


def pack(name: str, shared: dict, *, log=print) -> dict:
    t0 = time.monotonic()
    source = ROOT / "web/public/actors" / name
    m, w = Model(source / "character.glb"), Writer()
    doc = json.loads(json.dumps(m.doc))
    home = HOME / name
    home.mkdir(parents=True, exist_ok=True)
    out: list[dict | None] = [None] * len(doc["accessors"])
    normal_maps = {doc["textures"][t["index"]]["source"] for t in (x.get("normalTexture") for x in doc["materials"]) if t}

    for mesh in doc["meshes"]:
        p = mesh["primitives"][0]
        tris, V = m.get(p["indices"]).reshape(-1, 3).astype(np.int64), m.get(p["attributes"]["POSITION"])
        q = quads_of(tris)
        faces = tris if q is None else q[0]
        common = shared if mesh["name"] == "Body" else None
        if common is not None:
            here = {"FACES": faces, **{k: m.get(p["attributes"][k]) for k in ("TEXCOORD_0", "JOINTS_0", "WEIGHTS_0")}}
            if not common.get("arrays"):
                common["arrays"] = here
                common["name"] = "shared-" + hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in here.values())).hexdigest()[:10]
            same = {k: np.array_equal(common["arrays"][k], v) for k, v in here.items()}
            if not all(same.values()):
                log(f"[playground] {name} differs from the shared body in {[k for k, v in same.items() if not v]}; it is stored whole")
                common = None
        ring = Ring(len(V), faces)
        if common is not None:
            out[p["indices"]] = w.raw(np.packbits(q[1], bitorder="little")) | {"kind": "cut", "pairs": q[2], "faces": "shared"}
        elif q is not None:
            f = w.ints(faces, None, step=1, out="u4")
            out[p["indices"]] = w.raw(np.packbits(q[1], bitorder="little")) | {"kind": "cut", "pairs": q[2], "faces": f, "out": {5123: "u2", 5125: "u4"}[m.doc["accessors"][p["indices"]]["componentType"]]}
        else:
            t = m.doc["accessors"][p["indices"]]["componentType"]
            out[p["indices"]] = w.ints(tris.reshape(-1, 1), None, step=1, out={5123: "u2", 5125: "u4"}[t])
        key = str(p["indices"])
        if mesh["name"] == "Body" and "_BASEWEAR" in p["attributes"]:
            extra = {}  # wears its own underwear
        elif mesh["name"] == "Body":
            dress = suit_of(m, p, tris, log)
            extra = {"inside": w.number(np.clip(dress["inside"], -0.05, 0.05)[:, None], 1e-4, ring), "off": w.number(dress["off"], 2e-5, ring), "face": w.direction(dress["face"], 1023, ring)}
            extra = {k: v | {"mesh": key} for k, v in extra.items()}
        for k, i in p["attributes"].items():
            a = m.get(i)
            if common is not None and k in ("TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"):
                out[i] = {"kind": "shared", "name": k}
            elif k in ("NORMAL", "TANGENT"):
                out[i] = w.direction(a, 2047 if k == "NORMAL" else 1023, ring) | {"mesh": key}
            else:
                out[i] = w.number(a, STEP[k], ring, "u1" if a.dtype == np.uint8 else "f4") | {"mesh": key}
        if p.get("targets"):
            _, weld = np.unique(np.rint(V.astype(np.float64) / 1e-6).astype(np.int64), axis=0, return_inverse=True)
            weld = weld.reshape(-1)
            flat = facing(V.astype(np.float64), tris, weld)
            for T in p["targets"]:
                d = m.get(T["POSITION"]).astype(np.float64)
                out[T["POSITION"]] = w.number(d, MORPH["POSITION"], ring) | {"mesh": key}
                # The published change of normal is measured against another level of the sculpt, so it also tilts skin that never moves.
                n = facing(V + d, tris, weld) - flat
                n[np.abs(n).max(1) < 2e-3] = 0
                out[T["NORMAL"]] = w.number(n, MORPH["NORMAL"], ring) | {"mesh": key}

    for a in doc.get("animations", []):
        for s in a["samplers"]:
            for i in (s["input"], s["output"]):
                if out[i] is None:
                    out[i] = w.number(m.get(i), 1e-5 if i == s["input"] or doc["accessors"][i]["type"] == "VEC3" else 1 / 32767, None)
    for i, o in enumerate(out):
        if o is None:
            out[i] = w.raw(m.get(i))

    # The rebuilt file has one plain view for each accessor, and its pictures beside it.
    at, views = 0, []
    for a in doc["accessors"]:
        size = a["count"] * WIDE[a["type"]] * np.dtype(TYPES[a["componentType"]]).itemsize
        a["bufferView"] = len(views)
        a.pop("byteOffset", None)
        views.append({"buffer": 0, "byteOffset": at, "byteLength": size})
        at += (size + 3) // 4 * 4
    files = {}
    for i, im in enumerate(m.doc["images"]):
        data, exact = m.view(im["bufferView"]), i in normal_maps
        stem = im["name"].lower().replace(" ", "-")
        whole = Image.open(io.BytesIO(data)).width
        sizes = [s for s in (2048, 4096) if s < whole] + [whole]
        for s in sizes if len(sizes) < 2 else [2048, whole]:
            blob = picture(data, s, exact=exact)
            (home / f"{stem}-{s}.webp").write_bytes(blob)
            files.setdefault(stem, []).append({"size": s, "bytes": len(blob)})
        doc["images"][i] = {"name": im["name"], "uri": f"{stem}-{sizes[0]}.webp", "mimeType": "image/webp"}
    doc["bufferViews"], doc["buffers"] = views, [{"byteLength": at}]
    blob = gzip.compress(bytes(w.data), 9, mtime=0)
    (home / "pack.bin").write_bytes(blob)
    info = {"format": FORMAT, "source": m.sha, "shared": shared.get("name"), "bytes": len(blob), "pictures": files, "suit": extra, "accessors": out, "gltf": doc}
    (home / "pack.json").write_text(json.dumps(info, separators=(",", ":")))
    first = len(blob) + (home / "pack.json").stat().st_size + sum(v[0]["bytes"] for v in files.values())
    log(f"[playground] {name}: {len(m.raw) / 1e6:.1f} MB becomes {first / 1e6:.2f} MB to open (shape {len(blob) / 1e6:.2f}), {sum(v[-1]['bytes'] for v in files.values() if len(v) > 1) / 1e6:.2f} MB more for the large pictures, {time.monotonic() - t0:.0f} s")
    return info


def share(shared: dict, log=print) -> None:
    """Characters packed at another time may point at another file, so one is only removed when nobody does."""
    arrays, name = shared["arrays"], shared["name"]
    w, faces = Writer(), arrays["FACES"]
    ring = Ring(len(arrays["TEXCOORD_0"]), faces)
    parts = {"FACES": w.ints(faces, None, step=1, out="u4")}
    for k in ("TEXCOORD_0", "JOINTS_0", "WEIGHTS_0"):
        parts[k] = w.number(arrays[k], STEP[k], ring, "u1" if arrays[k].dtype == np.uint8 else "f4")
    give = pull_for(arrays["TEXCOORD_0"])
    if give is not None:
        parts["GIVE"] = w.number(give[:, None], 1, ring, "u1")
    else:
        log("[playground] the body model has changed; how far skin can be pulled is left to the page's guess")
    blob = gzip.compress(bytes(w.data), 9, mtime=0)
    (HOME / f"{name}.bin").write_bytes(blob)
    (HOME / f"{name}.json").write_text(json.dumps({"format": FORMAT, "bytes": len(blob), "vertices": len(arrays["TEXCOORD_0"]), "parts": parts}, separators=(",", ":")))
    log(f"[playground] shared by everybody: {len(blob) / 1e6:.2f} MB")
    used = {json.loads(p.read_text()).get("shared") or "shared" for p in HOME.glob("*/pack.json")}
    for old in HOME.glob("shared*.*"):
        if old.stem not in used:
            old.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="Folders in web/public/actors; all of them if left out")
    ap.add_argument("--touch-only", action="store_true", help="Publish just the common touch response for existing full actors")
    a = ap.parse_args()
    print("[playground] touch:", publish_touch())
    if a.touch_only:
        raise SystemExit(0)
    listed = json.loads((ROOT / "web/public/actors/index.json").read_text())
    HOME.mkdir(parents=True, exist_ok=True)
    shared: dict = {}
    for who in a.names or [r["id"] for r in listed]:
        pack(who, shared)
    share(shared)
