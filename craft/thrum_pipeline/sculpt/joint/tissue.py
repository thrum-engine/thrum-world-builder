"""Soft flesh for a character: a coarse tetrahedral block inside the body, tied to the skeleton where bone is near.

The runtime (`web/flesh.js`) lets the free nodes lag, stretch and settle, and moves the skin by how far they are from
where the skeleton alone would have put them. Written beside the character as `flesh.json` and `flesh.bin`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

# A cube cut into six tetrahedra around its main diagonal, so faces of neighbouring cubes match.
CUBE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
TETS = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7], [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])


def lattice(x: np.ndarray, n: np.ndarray, soft: np.ndarray, w: np.ndarray, *, cell: float = 0.035) -> dict:
    """`x`, `n`: skin points and normals at rest; `soft`: 0 to 1 depth of flesh; `w`: joint weights."""
    lo = x.min(0) - cell
    dims = np.ceil((x.max(0) + cell - lo) / cell).astype(int) + 1
    tree = cKDTree(x)
    ijk = np.stack(np.meshgrid(*(np.arange(d - 1) for d in dims), indexing="ij"), -1).reshape(-1, 3)
    centre = lo + (ijk + 0.5) * cell
    d, near = tree.query(centre, k=8)
    inward = ((centre[:, None] - x[near]) * n[near]).sum(2).mean(1) < 0
    # A cell counts when it holds flesh: inside the body, or cut by a soft patch of skin.
    held = np.zeros(len(ijk), bool)
    own = np.floor((x - lo) / cell).astype(int)
    code = lambda a: (a[:, 0] * (dims[1] - 1) + a[:, 1]) * (dims[2] - 1) + a[:, 2]
    held[code(own[soft > 0.02])] = True
    feel = soft[near].mean(1)
    held |= inward & (feel > 0.05)
    ijk = ijk[held]
    corner = (ijk[:, None] + CUBE[None]).reshape(-1, 3)
    key = (corner[:, 0] * dims[1] + corner[:, 1]) * dims[2] + corner[:, 2]
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    nodes = lo + corner[first] * cell
    tets = inv.reshape(-1, 8)[:, TETS].reshape(-1, 4)
    e = nodes[tets[:, 1:]] - nodes[tets[:, :1]]
    flip = np.linalg.det(e) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    d, near = tree.query(nodes, k=24)
    k = 1 / (d + 0.004) ** 2
    k /= k.sum(1, keepdims=True)
    nw = np.einsum("nk,nkj->nj", k, w[near])
    order = np.argsort(-nw, 1)[:, :4]
    top = np.take_along_axis(nw, order, 1)
    top /= top.sum(1, keepdims=True)
    move = np.einsum("nk,nk->n", k, soft[near])
    # Flesh is held by what lies beneath it, so mobility fades with depth under the skin.
    under = np.maximum(0, -((nodes[:, None] - x[near[:, :8]]) * n[near[:, :8]]).sum(2).mean(1))
    move *= np.clip(1.15 - under / 0.09, 0, 1)
    move[move < 0.06] = 0
    cellof = np.full(int(np.prod(dims - 1)), -1)
    cellof[code(ijk)] = np.arange(len(ijk))
    return {"nodes": nodes, "tets": tets, "joints": order, "weights": top, "move": move, "lo": lo, "cell": cell, "cellof": cellof, "code": code, "corner": inv.reshape(-1, 8), "dims": dims}


def embed(lat: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each skin point, the tetrahedron corners around it and their barycentric weights; zero weight outside the flesh."""
    f = (x - lat["lo"]) / lat["cell"]
    ijk = np.floor(f).astype(int)
    c = lat["cellof"][lat["code"](ijk)]
    f = f - ijk
    # The six tetrahedra are the six orderings of the local coordinates.
    order = np.argsort(-f, 1, kind="stable")
    s = np.take_along_axis(f, order, 1)
    bary = np.stack([1 - s[:, 0], s[:, 0] - s[:, 1], s[:, 1] - s[:, 2], s[:, 2]], 1)
    step = np.eye(3, dtype=int)[order]
    path = np.concatenate([np.zeros((len(x), 1, 3), int), np.cumsum(step, 1)], 1)
    local = path[..., 0] + 2 * path[..., 1] + 4 * path[..., 2]
    idx = lat["corner"][np.maximum(c, 0)[:, None], local]
    bary[c < 0] = 0
    idx[c < 0] = 0
    return idx, bary


def write(lat: dict, out: Path) -> dict:
    """Only nodes that touch a free tetrahedron are kept."""
    live = (lat["move"][lat["tets"]] > 0).any(1)
    tets = lat["tets"][live]
    used = np.unique(tets)
    remap = np.zeros(len(lat["nodes"]), np.int64)
    remap[used] = np.arange(len(used))
    blobs = {"rest": lat["nodes"][used].astype("<f4"), "move": lat["move"][used].astype("<f4"), "joints": lat["joints"][used].astype("<u4"), "weights": lat["weights"][used].astype("<f4"), "tets": remap[tets].astype("<u4")}
    head, raw = {}, b""
    for k, a in blobs.items():
        head[k] = {"offset": len(raw), "count": int(a.size), "type": a.dtype.str[1:]}
        raw += a.tobytes()
    head |= {"nodes": len(used), "tetrahedra": len(tets), "free": int((blobs["move"] > 0).sum())}
    (out / "flesh.bin").write_bytes(raw)
    (out / "flesh.json").write_text(json.dumps(head, indent=1))
    keep = np.zeros(len(lat["nodes"]), bool)
    keep[used] = True
    return {"remap": remap, "keep": keep, **{k: head[k] for k in ("nodes", "tetrahedra", "free")}}
