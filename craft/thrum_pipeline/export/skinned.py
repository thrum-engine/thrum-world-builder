"""Portable, deterministic skinned glTFs. Bind pivots are in model metres, Y up, Z forward.

Animation samples use parent-local rotations and root translations, with no
global frame state. All parts of one actor share a single skin and timeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path

import numpy as np
from PIL import Image

from ..buildings.city.package import encode
from ..receipts import atomic_write_bytes
from .reduction import hierarchy, sparse_top


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for i in f.T:
        np.add.at(n, i, face)
    return unit(n)


def tangents(v, f, uv, n):
    """Average incident tangent frames, splitting UV seams before this step. The third direction points up the picture, against growing v, as glTF's green asks."""
    a, b, c = f.T
    p, q = v[b] - v[a], v[c] - v[a]
    ds, dt = (uv[b] - uv[a]).T
    es, et = (uv[c] - uv[a]).T
    direction = np.sign(ds * et - dt * es)[:, None]
    tangent = direction * unit(et[:, None] * p - dt[:, None] * q)
    binormal = direction * unit(ds[:, None] * q - es[:, None] * p)
    t = np.zeros_like(v)
    b = np.zeros_like(v)
    for i in f.T:
        np.add.at(t, i, tangent)
        np.add.at(b, i, binormal)
    t -= n * np.sum(n * t, axis=1, keepdims=True)
    bad = np.linalg.norm(t, axis=1) < 1e-8
    if bad.any():
        fallback = np.eye(3)[np.argmin(np.abs(n[bad]), axis=1)]
        t[bad] = np.cross(fallback, n[bad])
    t = unit(t)
    return np.c_[t, np.where(np.sum(np.cross(n, t) * b, axis=1) < 0, 1.0, -1.0)]


@dataclass
class Rig:
    family: str
    names: tuple[str, ...]
    parent: np.ndarray
    pivot: np.ndarray
    # Helper bones that share out their parent's turn about its own length: bone index to (that axis, what is added of the turn).
    twists: dict[int, tuple[np.ndarray, float]] = field(default_factory=dict)
    extras: dict = field(default_factory=dict)

    def __post_init__(self):
        if not 1 <= len(self.names) <= 255 or len(set(self.names)) != len(self.names):
            raise ValueError("A rig needs 1–255 uniquely named joints")
        if self.pivot.shape != (len(self.names), 3) or not np.isfinite(self.pivot).all():
            raise ValueError("Missing or non-finite bind position")
        if self.parent.shape != (len(self.names),) or np.count_nonzero(self.parent == -1) != 1:
            raise ValueError("A rig needs one root")
        hierarchy(self.parent)

    @property
    def root(self):
        return int(np.argmin(self.parent))

    @property
    def offsets(self):
        pos = self.pivot - self.pivot[self.parent]
        pos[self.root] = self.pivot[self.root]
        return pos

    def at(self, bone: str):
        return self.pivot[self.names.index(bone)]

    def follow(self, rotation):
        """Local rotations (… × bones × xyzw) with every helper bone set from the limb it belongs to."""
        q = rotation.copy()
        for i, (axis, add) in self.twists.items():
            p = q[..., self.parent[i], :]
            turn = (2 * np.arctan2(p[..., :3] @ axis, p[..., 3]) + np.pi) % (2 * np.pi) - np.pi
            q[..., i, :3], q[..., i, 3] = np.sin(add * turn / 2)[..., None] * axis, np.cos(add * turn / 2)
        return q

    def rigid(self, name, count):
        w = np.zeros((count, len(self.names)))
        w[:, self.names.index(name)] = 1.0
        return w


@dataclass
class Clip:
    name: str
    seconds: float
    root: np.ndarray        # frames × xyz, model space
    rotation: np.ndarray    # frames × bones × xyzw, parent-local


@dataclass
class Surface:
    name: str
    albedo: np.ndarray
    roughness: float = .77
    normal: np.ndarray | None = None
    orm: np.ndarray | None = None
    two_sided: bool = False


@dataclass
class Part:
    name: str
    surface: str
    v: np.ndarray
    f: np.ndarray
    uv: np.ndarray         # glTF coordinates, top left origin
    weights: np.ndarray
    n: np.ndarray | None = None
    morphs: dict[str, np.ndarray] = field(default_factory=dict)  # name to position offsets
    extra: dict[str, np.ndarray] = field(default_factory=dict)   # custom attributes, names starting with an underscore

    def resolved(self, rig: Rig):
        v, f, w = self.v, self.f, self.weights
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError(f"{self.name} needs positions and triangles")
        if w.shape != (len(v), len(rig.names)) or w.min() < 0 or w.sum(1).min() < 1e-8:
            raise ValueError(f"{self.name} has an unbound vertex or incompatible skin")
        if self.uv.shape != (len(v), 2) or self.uv.min() < 0 or self.uv.max() > 1:
            raise ValueError(f"{self.name} has invalid texture coordinates")
        if f.min() < 0 or f.max() >= len(v) or not np.issubdtype(f.dtype, np.integer):
            raise ValueError(f"{self.name} has an out-of-range face")
        n = self.n if self.n is not None else normals(v, f)
        if n.shape != v.shape or not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5):
            raise ValueError(f"{self.name} has collapsed normals")
        w = sparse_top(w, min(4, w.shape[1]))
        if w.shape[1] < 4:
            w = np.pad(w, ((0, 0), (0, 4 - w.shape[1])))
        j = np.argsort(-w, axis=1, kind="stable")[:, :4]
        w = np.take_along_axis(w, j, axis=1).astype("<f4")
        j[w == 0] = 0
        return dict(POSITION=v, NORMAL=n, TEXCOORD_0=self.uv, JOINTS_0=j.astype("u1"), WEIGHTS_0=w)


@dataclass
class Actor:
    rig: Rig
    surfaces: list[Surface] = field(default_factory=list)
    parts: list[Part] = field(default_factory=list)
    clips: list[Clip] = field(default_factory=list)


class _Writer:
    def __init__(self):
        self.binary = bytearray()
        self.doc = {
            "asset": dict(version="2.0", generator="Thrum Craft • skinned actor"),
            "scene": 0, "scenes": [dict(nodes=[])],
            "nodes": [], "accessors": [], "bufferViews": [],
        }

    def add(self, table, row):
        entries = self.doc.setdefault(table, [])
        entries.append(row)
        return len(entries) - 1

    def view(self, raw, target=None):
        self.binary += b"\x00" * (-len(self.binary) % 4)
        row = dict(buffer=0, byteOffset=len(self.binary), byteLength=len(raw))
        if target:
            row["target"] = target
        self.binary += raw
        return self.add("bufferViews", row)

    def accessor(self, a, *, bounds=False, target=None):
        if not np.isfinite(a).all():
            raise ValueError("Non-finite glTF data")
        component = {"u1": 5121, "<u2": 5123, "<u4": 5125, "<f4": 5126}
        dtype = "<f4" if a.dtype.kind == "f" else a.dtype.str.replace("|", "")
        a = a.astype(dtype, copy=False)
        width = 1 if a.ndim == 1 else a.shape[1]
        fmt = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[width]
        row = dict(bufferView=self.view(a.tobytes(), target), componentType=component[dtype],
                   count=len(a), type=fmt)
        if bounds:
            columns = a.reshape(-1, width)
            row.update(min=columns.min(0).tolist(), max=columns.max(0).tolist())
        return self.add("accessors", row)

    def texture(self, data, name):
        out = io.BytesIO()
        Image.fromarray(data).save(out, format="PNG")
        i = self.add("images", dict(bufferView=self.view(out.getvalue()), mimeType="image/png", name=name))
        return dict(index=self.add("textures", dict(source=i)))

    def surface(self, s):
        pbr = dict(baseColorTexture=self.texture(s.albedo, s.name + " base"),
                   metallicFactor=0, roughnessFactor=s.roughness)
        row = dict(name=s.name, doubleSided=s.two_sided, pbrMetallicRoughness=pbr)
        if s.normal is not None:
            row["normalTexture"] = self.texture(s.normal, s.name + " normal")
        if s.orm is not None:
            pbr["metallicFactor"] = 1
            row["occlusionTexture"] = pbr["metallicRoughnessTexture"] = self.texture(s.orm, s.name + " ORM")
        return self.add("materials", row)

    def armature(self, rig):
        self.doc["scenes"][0]["nodes"].append(rig.root)
        for i, (name, offset) in enumerate(zip(rig.names, rig.offsets)):
            node = dict(name=name, translation=offset.tolist())
            children = np.flatnonzero(rig.parent == i)
            if children.size:
                node.update(children=children.tolist())
            if i in rig.twists:
                axis, add = rig.twists[i]
                node.update(extras=dict(twist=[*map(float, axis), float(add)]))
            self.add("nodes", node)
        inverse = np.tile(np.eye(4), (len(rig.names), 1, 1))
        inverse[:, 3, :3] = -rig.pivot  # Column-major.
        binding = dict(name=rig.family, skeleton=rig.root, joints=list(range(len(rig.names))),
                       inverseBindMatrices=self.accessor(inverse.reshape(-1, 16)))
        if rig.extras:
            binding["extras"] = rig.extras
        self.add("skins", binding)

    def part(self, part, rig, mat, mapped):
        attr = part.resolved(rig)
        if mapped:
            attr["TANGENT"] = tangents(part.v, part.f, part.uv, attr["NORMAL"])
        attrs = {k: self.accessor(v, bounds=k == "POSITION", target=34962) for k, v in attr.items()}
        indices = part.f.ravel().astype("<u2" if len(part.v) < 65535 else "<u4")
        attrs.update({k: self.accessor(v, target=34962) for k, v in part.extra.items()})
        prim = dict(attributes=attrs, material=mat, indices=self.accessor(indices, target=34963))
        row = dict(name=part.name, primitives=[prim])
        if part.morphs:
            prim["targets"] = [dict(POSITION=self.accessor(d, bounds=True, target=34962),
                                    NORMAL=self.accessor(normals(part.v + d, part.f) - attr["NORMAL"], target=34962)) for d in part.morphs.values()]
            row.update(weights=[0.0] * len(part.morphs), extras=dict(targetNames=list(part.morphs)))
        mesh = self.add("meshes", row)
        node = self.add("nodes", dict(name=part.name, mesh=mesh, skin=0))
        self.doc["scenes"][0]["nodes"].append(node)

    def animation(self, clip, rig):
        if clip.rotation.shape != (len(clip.root), len(rig.names), 4) or clip.root.shape[1:] != (3,):
            raise ValueError(f"{clip.name} has inconsistent sample dimensions")
        if clip.seconds <= 0 or len(clip.root) < 2:
            raise ValueError(f"{clip.name} needs at least two samples over positive time")
        if not np.allclose(np.linalg.norm(clip.rotation, axis=2), 1, atol=1e-6):
            raise ValueError(f"{clip.name} needs unit quaternions")
        times = self.accessor(np.linspace(0, clip.seconds, len(clip.root)), bounds=True)
        samplers, channels = [], []

        def track(bone, path, values):
            channels.append(dict(sampler=len(samplers), target=dict(node=bone, path=path)))
            samplers.append(dict(input=times, output=self.accessor(values)))

        track(rig.root, "translation", clip.root)
        for i in range(len(rig.names)):
            q = clip.rotation[:, i].copy()
            if np.allclose(q, (0, 0, 0, 1), atol=1e-8):
                continue
            # Keep quaternion signs continuous at the 180 degree boundary.
            reverse = np.sum(q[1:] * q[:-1], axis=1) < 0
            q[1:][(np.cumsum(reverse) % 2).astype(bool)] *= -1
            track(i, "rotation", q)
        self.add("animations", dict(name=clip.name, channels=channels, samplers=samplers))


def write_actor(actor: Actor, path: Path) -> str:
    """Return a content digest for exactly the runtime bytes written."""
    out = _Writer()
    out.armature(actor.rig)
    mats = {s.name: (out.surface(s), s.normal is not None) for s in actor.surfaces}
    if set(mats) != {p.surface for p in actor.parts} or len(mats) != len(actor.surfaces):
        raise ValueError("Material names must match the referenced surfaces")
    if len(set(c.name for c in actor.clips)) != len(actor.clips):
        raise ValueError("Duplicate animation name")
    for p in actor.parts:
        out.part(p, actor.rig, *mats[p.surface])
    for c in actor.clips:
        out.animation(c, actor.rig)
    return atomic_write_bytes(path, encode(out.doc, out.binary))
