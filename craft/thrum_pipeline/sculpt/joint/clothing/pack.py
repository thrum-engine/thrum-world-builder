"""Write a dressed character down for the page: one JSON head and one lump of bytes, read by `web/lab/clothing/outfit.js`."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from . import mesh, sew
from .body import Form
from .pattern import fabrics
from .sew import Skin, Worn

KIND = {np.dtype("<f4"): "f4", np.dtype("<u4"): "u4", np.dtype("<u2"): "u2", np.dtype("<u1"): "u1"}
SOLVER = ("tri", "taut", "fold", "far", "touch", "touchRing", "layer", "clothRing", "rim", "light", "weigh", "heft", "grip", "tag", "pin", "web")
FORMAT = 5  # raise this whenever a table changes its meaning or its shape: page and solver refuse any other (FORMAT in web/lab/clothing/solver.js)
WIDE = {"skinRest": 4, "skinBone": 4, "skinWeight": 4, "skinRing": 8, "skinFace": 4, "skinBroad": 4, "tri": 12, "taut": 16, "fold": 12, "far": 4, "touch": 4, "touchRing": 8, "layer": 4, "pin": 8, "web": 2,
        "clothRing": 8, "clothBone": 4, "clothWeight": 4, "ownAt": 4, "amid": 4, "mix": 8, "share": 8, "uv": 2, "lines": 4, "index": 3, "lipIn": 2, "lipEnds": 2, "sideOut": 3,
        "place": 3, "way": 3, "up": 3, "hang": 4, "hold": 4, "hang2": 4, "hold2": 4, "hang3": 4, "hold3": 4, "bone": 4, "weight": 4, "piece": 2, "seams": 4, "faces": 3}  # numbers an entry, where it is more than one


def tighten(a: np.ndarray, wide: int) -> tuple[bytes, int]:
    """The same bits in an order that zips well: one column after the other, as steps from the entry before where that is shorter, lowest bytes first."""
    size, flat = a.dtype.itemsize, a.reshape(-1, wide).T.copy()
    q = flat.view(f"<i{size}").astype(np.int64)
    top = 1 << (8 * size)
    d = (np.diff(q, axis=1, prepend=0) + top // 2) % top - top // 2
    best = None
    for steps, v in ((0, q % top), (1, np.where(d < 0, -2 * d - 1, 2 * d))):
        v = v.reshape(-1).astype("<u8")
        blob = b"".join(((v >> np.uint64(8 * p)) & np.uint64(255)).astype(np.uint8).tobytes() for p in range(size))
        cost = len(gzip.compress(blob, 5))
        if best is None or cost < best[0]:
            best = cost, blob, steps
    return best[1], best[2]


def loosen(head: dict, file: bytes) -> dict[str, np.ndarray]:
    """What `tighten` did, undone, for every table of an outfit. `loosen` in solver.js does the same for the page."""
    if head["format"] != FORMAT:
        raise ValueError("These clothes were packed by another version of the tailor; sew them once more.")
    raw = gzip.decompress(file)
    if raw[:8].hex() != head["stamp"]:
        raise ValueError("outfit.json and outfit.bin are not from the same sewing.")
    out, at = {}, 8
    for k, h in head["arrays"].items():
        size, n = int(h["type"][1]), h["count"]
        v = sum(np.frombuffer(raw, np.uint8, n, at + p * n).astype(np.int64) << (8 * p) for p in range(size)).reshape(h["wide"], -1)
        if h["steps"]:
            v = np.cumsum(np.where(v & 1, -(v + 1) // 2, v // 2), axis=1)
        out[k] = (v.T % (1 << (8 * size))).astype(f"<u{size}").copy(order="C").reshape(-1).view(f"<{h['type']}")
        at += n * size
    return out


def written(path: Path, blob: bytes) -> None:
    """Complete or not at all: the page may be reading while this writes."""
    part = path.with_name(path.name + ".part")
    part.write_bytes(blob)
    os.replace(part, path)


def squeeze(arrays: dict[str, np.ndarray], info: dict) -> tuple[dict, bytes]:
    """The head and the file for a set of tables, checked by reading them back."""
    raw, head, size = bytearray(), {}, 0
    for k, a in arrays.items():
        a = np.ascontiguousarray(a)
        a = a if a.dtype in KIND else np.frombuffer(a.tobytes(), "<u4")  # tables that mix whole numbers and fractions
        wide = WIDE.get(k.split(".")[-1], 1)
        blob, steps = tighten(a, wide)
        size += -size % 16
        head[k] = {"type": KIND[a.dtype], "offset": size, "count": a.size, "wide": wide, "steps": steps}  # `offset` is where it lies once unpacked
        size += len(blob)
        raw += blob
    stamp = hashlib.sha256(raw).digest()[:8]
    file = gzip.compress(stamp + bytes(raw), 9, mtime=0)
    info = {"format": FORMAT, "stamp": stamp.hex(), "bytes": size, **info, "arrays": head}
    back = loosen(info, file)
    assert all(np.array_equal(np.ascontiguousarray(a).reshape(-1).view(np.uint8), back[k].view(np.uint8)) for k, a in arrays.items()), "packing lost something"
    return info, file


SWING = 0.066  # metres over which a skirt hands the movement of one leg on to the other


def blend(form: Form, skin: Skin, w: Worn) -> tuple[np.ndarray, np.ndarray]:
    """The bones each cloth point goes with: those of the skin it hangs on, evened out over the cloth. The page is a frame or two ahead of the solver and gets
    over that with these, so where a skirt spans from one leg to the other it must not be torn between them."""
    n = int(w.start[-1])
    t = w.state["touch"].astype(np.int64)
    t = t[t[:, 2] & sew.BESIDE == 0]
    d = np.linalg.norm(w.state["at"][t[:, 0], :3] - w.state["skinAt"][t[:, 1], :3], axis=1)
    order = np.argsort(-d)  # the nearest is written last
    hold = np.zeros(n, np.int64)
    hold[t[order, 0]] = t[order, 1]
    p = skin.use[hold]
    dense = np.zeros((n, len(form.rig.names)))
    np.add.at(dense, (np.arange(n)[:, None], form.bone[p]), form.weight[p])
    ring = w.tables["clothRing"].astype(np.int64)
    at = w.state["at"][:, :3]
    for a, b, g in zip(w.start, w.start[1:], w.garments):
        edge = np.linalg.norm(at[a:b, None] - at[ring[a:b]], axis=2)
        for _ in range(12 if not len(g.pins) else round(SWING**2 / (0.3 * float((edge**2).mean())))):
            dense[a:b] = 0.4 * dense[a:b] + 0.6 * dense[ring[a:b]].mean(1)
    top = np.argsort(-dense, axis=1)[:, :4]
    share = np.take_along_axis(dense, top, 1)
    return top.astype("<u4"), (share / share.sum(1, keepdims=True)).astype("<f4")


def turned(form: Form, bone: np.ndarray, weight: np.ndarray, J: np.ndarray, x: np.ndarray, back: bool = False) -> np.ndarray:
    M = np.einsum("nk,nkij->nij", weight.astype(float), J[bone.astype(np.int64)])
    if back:
        return np.linalg.solve(M[:, :3, :3], (x - M[:, :3, 3])[:, :, None])[:, :, 0]
    return np.einsum("nij,nj->ni", M[:, :3, :3], x) + M[:, :3, 3]


def from_rim(T: np.ndarray, x: np.ndarray, rim: np.ndarray) -> np.ndarray:
    """How far each cloth point is from the nearest open edge, along the cloth."""
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    d = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1)
    g = coo_matrix((d, e.T), (len(x), len(x)))
    return dijkstra(g, directed=False, indices=np.flatnonzero(rim), min_only=True)


def beside(d: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """The table `lines` of what is drawn, with the way to a stitched seam measured on the cloth as it was sewn and not on the table. Close to such a seam cloth is
    stretched here and pushed together there, and stitches at so many millimetres from it on the table would wander."""
    lines, at = d["lines"].copy(), np.einsum("nk,nkj->nj", d["share"] / d["share"].sum(1, keepdims=True, dtype=float), x[d["mix"].astype(np.int64)])
    for p in np.unique(d["part"]):
        here = np.flatnonzero((d["part"] == p) & (lines[:, 2] > 1.5))
        off = 2 - lines[here, 2]
        seam, rest = here[off < 5e-5], here[off >= 5e-5]
        if len(seam) < 2 or not len(rest):  # the band itself, all of which counts as the seam
            continue
        s = at[seam[np.argsort(lines[seam, 3])]]
        a, way = s[:-1], np.diff(s, axis=0)
        long = np.linalg.norm(way, axis=1)
        a, way = a[(long > 1e-5) & (long < 0.03)], way[(long > 1e-5) & (long < 0.03)]
        q = at[rest][:, None] - a[None]
        t = np.clip((q * way).sum(2) / (way * way).sum(1), 0, 1)
        real, cut = np.linalg.norm(q - t[:, :, None] * way, axis=2).min(1), 2 - lines[rest, 2]
        far = np.clip((cut - 0.010) / 0.020, 0, 1)
        lines[rest, 2] = 2 - (real * (1 - far) + cut * far)
    return lines


AIR, OUTSIDE, SHUT, MOST = 1.2, 0.1, 0.008, 4.0  # kg/m3; the layer outside that moves along, metres; a gap that lets no air through, metres; how many times its own mass cloth moves with at most


def with_air(w: Worn, at: np.ndarray, below: np.ndarray, deep: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """One over the inertia of each cloth point, and the share of it that has weight. A loose sheet cannot come away from the body without drawing air
    in under its hems, or go back without pushing it out. In a gap `d` wide that is closed above and open below, `long` from end to end, that air weighs
    1.2 s (2 long - s) / 2d kilograms a square metre at a distance `s` from the opening: under a shirt, several times what the cloth does."""
    t, light, weigh, area = w.tables, w.tables["light"].astype(float), w.tables["weigh"].astype(float), w.tables["heft"].astype(float)
    ring = t["clothRing"].astype(np.int64)
    snug = np.zeros(len(at), bool)
    if len(t["taut"]):
        snug[t["taut"]["tri"]["v"].reshape(-1).astype(np.int64)] = True
    mass, by = weigh / np.maximum(light, 1e-9), np.ones(len(at))
    for i, g in enumerate(w.garments):
        a, b = int(w.start[i]), int(w.start[i + 1])
        mine = np.arange(a, b)
        gap = cKDTree(np.concatenate([below, at[:a]])).query(at[a:b])[0]
        for _ in range(3):
            gap = 0.2 * gap + 0.1 * gap[np.clip(ring[mine] - a, 0, b - a - 1)].sum(1)
        ends = (deep[i] < 1e-6) & (gap > SHUT)  # an edge that lies on the body lets nothing in
        T = g.pieces.joined[g.pieces.tris]
        s = from_rim(T, at[a:b], ends) if ends.any() else np.full(b - a, 1.0)
        free = ~snug[mine] & (gap > SHUT)
        long = float(np.percentile(s[free], 95)) if free.any() else 0.1
        s = np.minimum(s, long)
        air = AIR * (OUTSIDE + s * (2 * long - s) / (2 * np.maximum(gap, 0.01))) * area[mine]
        by[mine] = np.where(snug[mine], 1 / weigh[mine], np.minimum(1 + air / np.maximum(mass[mine], 1e-9), MOST))
    return (1 / np.maximum(mass * by, 1e-12)).astype("<f4"), (1 / by).astype("<f4")


def pack(form: Form, skin: Skin, w: Worn, out: Path, name: str, sculpt: str | None = None, file_name: str = "outfit") -> dict:
    """`sculpt` is the fingerprint of the actor these were sewn for, so that the page can refuse clothes made for an older body."""
    n = int(w.start[-1])
    J = w.state["joints"].reshape(-1, 4, 4).transpose(0, 2, 1).astype(float)
    at = w.state["at"][:, :3].astype(float)
    bone, weight = blend(form, skin, w)
    own = turned(form, bone, weight, J, at, back=True)
    arrays: dict[str, np.ndarray] = {}

    # Only skin that cloth can reach.
    reach = cKDTree(np.concatenate([at, np.concatenate([g.at for g in w.garments])]))
    rest = skin.x[skin.use]
    now = turned(form, form.bone[skin.use], form.weight[skin.use] / form.weight[skin.use].sum(1, keepdims=True), J, rest)
    keep = np.minimum(reach.query(now)[0], reach.query(rest)[0]) < 0.06
    keep[w.state["touch"][:, 1]] = keep[w.tables["side"]] = keep[w.tables["pin"]["s"].reshape(-1)] = True
    ids = np.flatnonzero(keep)
    row = np.full(len(rest), -1)
    row[ids] = np.arange(len(ids))
    for k in ("skinRest", "skinBone", "skinWeight", "skinMask", "skinSoft", "skinArea", "skinBroad"):
        arrays[k] = skin.tables[k][ids]
    ring = row[skin.tables["skinRing"][ids].astype(np.int64)]
    arrays["skinRing"] = np.where(ring < 0, np.arange(len(ids))[:, None], ring).astype("<u4")
    q = row[skin.tables["skinFace"].astype(np.int64)]
    arrays["skinFace"] = q[(q >= 0).all(1)].astype("<u4")
    arrays["skinPoint"] = skin.use[ids].astype("<u4")
    arrays["side"], arrays["sideOut"] = row[w.tables["side"].astype(np.int64)].astype("<u4"), w.tables["sideOut"]
    patch = row[w.tables["patch"].astype(np.int64)]
    arrays["patch"] = patch[patch >= 0].astype("<u4")
    arrays["near"], arrays["wide"] = (w.state[k].reshape(-1)[ids].astype("<f4") for k in ("near", "wide"))

    for k in SOLVER:
        arrays[k] = w.tables[k]
    held = w.state["taut"].astype("<u4").copy().view(sew.mesh.TAUT) if len(w.tables["taut"]) else w.tables["taut"]
    arrays["taut"] = held.reshape(-1)
    t = w.state["touch"].astype("<u4").copy()
    t[:, 1] = row[t[:, 1].astype(np.int64)]
    arrays["touch"] = t
    arrays["pin"] = w.tables["pin"].copy()
    arrays["pin"]["s"] = row[w.tables["pin"]["s"].astype(np.int64)]
    if "layer" in w.state:
        arrays["layer"] = w.state["layer"].astype("<u4")
    arrays["ownAt"], arrays["pose"] = sew.four(own), w.pose
    arrays["clothBone"], arrays["clothWeight"] = bone, weight

    # What is drawn, one garment after the other.
    kinds = fabrics()
    garments = []
    deep = []
    for i, g in enumerate(w.garments):
        a, b = int(w.start[i]), int(w.start[i + 1])
        T = g.pieces.joined[g.pieces.tris]
        deep.append(from_rim(T, at[a:b], mesh.neighbours(T, b - a)[1]))
        d = mesh.picture(g.pieces)
        d["lines"] = beside(d, at[a:b])
        for k in ("mix", "lipIn"):
            d[k] = (d[k].astype(np.int64) + a).astype("<u2")
        for k, v in d.items():
            arrays[f"{g.pieces.cut.name}.{k}"] = v
        cut = g.pieces.cut
        garments.append({"name": cut.name, "hem_mm": max(cut.hems.values()), "title": cut.title, "points": [a, b], "parts": [{"name": k, "fabric": p.fabric} for k, p in cut.panels.items()],
                         "grams": round(float(1000 * (g.tables["weigh"] / g.tables["light"]).sum()), 1)})
    arrays["clothDeep"] = np.concatenate(deep).astype("<f4")
    arrays["light"], arrays["weigh"] = with_air(w, at, now, deep)
    top = form.top
    amid = top["amid"][top["src"]]
    arrays["amid"] = np.where(amid >= 0, amid, 0xFFFFFFFF).astype("<u4")

    info, file = squeeze(arrays, {"character": name, "sha256": sculpt, "steps": 6 if file_name.endswith("light") else 14, "points": n, "skin": len(ids), "vertices": len(top["src"]), "joints": len(form.rig.names), "bones": form.rig.names, "garments": garments,
            "limbs": w.limbs, "legs": w.legs, "arms": w.arms, "fabrics": {k: kinds[k] for k in sorted({p["fabric"] for g in garments for p in g["parts"]})},
            "measures": {k: round(v, 4) for k, v in form.m.items()}, "report": [r for g in w.garments for r in g.report] + w.report})
    out.mkdir(parents=True, exist_ok=True)
    written(out / f"{file_name}.bin", file)
    written(out / f"{file_name}.json", json.dumps(info, allow_nan=False).encode())
    for g in w.garments:
        cut = g.pieces.cut
        (out / f"{cut.name}.svg").write_text(cut.drawing())
        (out / f"{cut.name}_specification.json").write_text(json.dumps(cut.specification(), indent=1))
    return info
