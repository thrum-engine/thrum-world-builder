"""An offline pose and attachment probe for emitted, uncompressed plant GLBs."""
from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np


def gust(vertices, paint, height, radius, beat=.37, force=.62, lean=1.0):
    # The wood shading model uses a common lean, an arm nod and
    # per-leaf flutter. This camera study chooses one lean and phase.
    x, y, z = vertices.T
    branch, flutter, phase = paint[:, 1:].T
    r = np.maximum(.05, np.hypot(x, z))
    around = (.71*x+1.13*z)/r + 2.2*y/height
    nod = np.sin(np.pi*2*(61*beat+around)) + .5*np.sin(np.pi*2*(97*beat+1.7*around+.3))
    shake = np.sin(np.pi*2*(173*beat+.61*x+.83*y+.47*z+phase))
    amount = force*height
    reach = min(.16*radius, .085*height)*lean
    a = .004*amount*shake*flutter
    b = .013*amount*nod*branch
    share = paint[:, 0]
    return np.column_stack((a+reach*share, b-.66*reach**2/height*share**1.5, -a))


def _mesh(file: Path):
    # This producer writes contiguous little-endian arrays and one mesh.
    raw = file.read_bytes()
    length, = struct.unpack_from("<I", raw, 12)
    model = json.loads(raw[20:20+length])
    types = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}

    def load(i):
        acc = model["accessors"][i]
        buf = model["bufferViews"][acc["bufferView"]]
        values = np.frombuffer(raw, types[acc["componentType"]],
                               offset=28+length+buf["byteOffset"],
                               count=buf["byteLength"]//np.dtype(types[acc["componentType"]]).itemsize)
        return values.reshape(acc["count"], -1)

    body = model["meshes"][0]
    parts = {}
    for part in body["primitives"]:
        attributes = part["attributes"]
        arrays = {k: load(attributes[k]) for k in ("POSITION", "_WIND")}
        arrays["indices"] = load(part["indices"]).reshape(-1, 3)
        parts[model["materials"][part["material"]]["name"]] = arrays
    return parts, body["extras"]


def _rings(triangles, vertices, count):
    # Each petiole is a separate consecutive run of triangles. Find the
    # terminal apex without matching nearest stems across a fork.
    delta = np.zeros(vertices, np.int32)
    np.add.at(delta, triangles.min(axis=1), 1)
    np.add.at(delta, triangles.max(axis=1), -1)
    stops = np.flatnonzero(delta.cumsum() == 0)+1
    lengths = np.diff(np.r_[0, stops])[-count:]
    if len(lengths) != count or not np.isin(lengths, [11, 5]).all():
        raise ValueError("Petiole topology changed. Recheck the organ attachments.")
    return stops[-count:]-1


def probe(file: Path, member: dict, steps=9) -> dict:
    parts, anatomy = _mesh(file)
    leaves = anatomy["leaves"]
    blade, stalk = parts["blade"], parts["petiole"]
    roots = parts.get("bark", stalk)
    root = np.linalg.norm(roots["_WIND"][np.abs(roots["POSITION"][:, 1]) < 1e-6], axis=1)
    if not root.size or root.max() > 0:
        raise ValueError("Missing or moving root.")
    stride = len(blade["POSITION"])//leaves
    anchor = anatomy["pivot_vertex"]+stride*np.arange(leaves)
    if np.any(blade["_WIND"][anchor, 2]):
        raise ValueError("The lamina flutters at its anchor.")
    stalk_end = _rings(stalk["indices"], len(stalk["POSITION"]), leaves)
    if not np.array_equal(blade["_WIND"][anchor], stalk["_WIND"][stalk_end]):
        raise ValueError("Wind paint changed across a blade attachment.")
    tip = np.where(blade["_WIND"][:, 2] > 170)[0]
    if not tip.size:
        raise ValueError("Missing blade flutter.")
    section = {k: blade[k][anchor] for k in ("POSITION", "_WIND")}
    peak = 0.0
    worst = 0.0
    for i in range(steps):
        def movement(p, ids=None):
            pos = p["POSITION"] if ids is None else p["POSITION"][ids]
            w = p["_WIND"] if ids is None else p["_WIND"][ids]
            return gust(pos, w/255., member["height_m"], member["radius_m"], beat=i*.0197)

        moved = stalk["POSITION"][stalk_end]+movement(stalk, stalk_end)
        pivots = section["POSITION"]+movement(section)
        peak = max(peak, float(np.linalg.norm(movement(blade, tip), axis=1).max()))
        worst = max(worst, float(np.linalg.norm(pivots-moved, axis=1).max()))
    return {"frames": steps, "blade_bases": leaves, "fixed_root_vertices": len(root),
            "max_leaf_displacement_m": peak, "max_base_to_stalk_axis_m": worst}
