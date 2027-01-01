"""How much of the flesh's swing a garment takes away that lies on the skin: a share from 0 to 1 for each skin point, for `hold` of the soft body (web/lab/softbody.js).

Every point of skin is a weight on a spring, as soft and as heavy as the soft body has it (thrum_pipeline/sculpt/joint/softbody). The garment joins them: it is a net of
threads with the stiffness of its fabric along, across and askew, held up by whatever skin hardly moves, at the ribs, the shoulders and the back. Both are shaken up and
down, sideways and to and fro with the same force. What a point moves less with the garment than without it is its share.

Knits that are worn stretched press on the skin and go along with it. A woven bodice is cut to the body's size: it hardly presses, so the skin slides under it, and it holds only
where the body is in its way, at the shoulders under the straps and where the chest widens above the waist. `loose` says so.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags, identity, kron
from scipy.sparse.linalg import splu

from ..softbody.write import PUBLIC, unpack

SKIN = 60.0  # newtons for each metre of width: how firmly the skin itself holds on to the skin beside it
MOST = 0.97


def flesh(name: str) -> np.ndarray | None:
    """What swings on each skin point: its weight in kg, how firmly it is held in N/m, and whether it moves at all. None if this body has no flesh yet."""
    at = PUBLIC / name / "flesh"
    if not at.with_suffix(".json").is_file():
        return None
    tables, _ = unpack(at)
    if "sway" not in tables:
        return None
    (mass, area, fat, muscle), live = tables["flesh"][:, :4].T.astype(float), tables["flesh"][:, 7] > 0
    # The soft body holds everything as firmly as against a press, and makes what swings as much heavier. `sway` is how far it really moves aside, m/Pa.
    sway = tables["sway"].astype(float).clip(1e-9)
    return np.column_stack([mass * (fat + muscle) / sway, area / sway, live & (area > 0) & (sway > 2e-7)])


def net(x: np.ndarray, faces: np.ndarray, uv: np.ndarray, own: np.ndarray, stiff: np.ndarray, pull: np.ndarray) -> csr_matrix:
    """What it costs to move the points of a garment: three rows and columns for each. `uv`: where the corners of `faces` lie on the flat pieces, `own`: which point each
    is, `stiff`: along, across and askew for each face, `pull`: how hard it is stretched already, along and across, all in newtons a metre."""
    e = np.stack([uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]], 2)
    area = 0.5 * abs(np.linalg.det(e))
    ok = area > 1e-10
    e, area, T, stiff, pull = np.linalg.inv(e[ok]), area[ok], own[faces[ok]], stiff[ok], pull[ok]
    g = np.stack([-(e[:, 0] + e[:, 1]), e[:, 0], e[:, 1]], 1)  # how a move of each corner shows across (0) and along (1) the piece
    F = np.stack([x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]]], 2) @ e
    F /= np.linalg.norm(F, axis=1, keepdims=True).clip(1e-9)
    a, b = F[:, :, 0], F[:, :, 1]
    # One row for each kind of stretch: nine numbers, x, y and z of the three corners.
    row = lambda d, k: (d[:, None, :] * g[:, :, k, None]).reshape(-1, 9)
    kinds = [(row(b, 1), stiff[:, 0]), (row(a, 0), stiff[:, 1]), (row(a, 1) + row(b, 0), stiff[:, 2])]
    for k, much in ((1, pull[:, 0]), (0, pull[:, 1])):
        kinds += [(row(np.broadcast_to(np.eye(3)[c], (len(T), 3)), k), much) for c in range(3)]
    K = sum(np.einsum("ni,nj,n->nij", r, r, area * s) for r, s in kinds)
    at = (3 * T[:, :, None] + np.arange(3)).reshape(-1, 9)
    i, j = np.repeat(at, 9, 1).ravel(), np.tile(at, (1, 9)).ravel()
    return coo_matrix((K.ravel(), (i, j)), (3 * len(x), 3 * len(x))).tocsr()


# Pa/m. How firmly skin keeps cloth out, and how firmly it drags it along. The second is friction: about half of what presses the cloth on, which gives way over a swing
# of some 2 cm. No measurement was found for a close-cut woven bodice. 300 Pa is assumed, between the 10 Pa of its own weight and the 1 to 3 kPa of elastic. It matters
# little: from 10 Pa to 3 kPa the share over the breast goes from 7 to 22%, and with this it is 11%.
AGAINST, ALONG = 1e6, 1e4


def loose(faces: np.ndarray, n: np.ndarray, x: np.ndarray) -> csr_matrix:
    """What joins each point of a garment that only lies on the skin to the skin under it: firm square to it, next to nothing along it."""
    area = np.bincount(faces.ravel(), np.repeat(0.5 * np.linalg.norm(np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]]), axis=1) / 3, 3), len(x)).clip(1e-9)
    B = area[:, None, None] * (ALONG * np.eye(3) + (AGAINST - ALONG) * n[:, :, None] * n[:, None, :])
    k = 3 * np.arange(len(x))[:, None, None] + np.arange(3)[None, :, None]
    return coo_matrix((B.ravel(), (np.broadcast_to(k, B.shape).ravel(), np.broadcast_to(k.transpose(0, 2, 1), B.shape).ravel())), (3 * len(x),) * 2).tocsr()


def share(body: np.ndarray, quads: np.ndarray, on: csr_matrix, garment: csr_matrix, joint: csr_matrix | None = None) -> np.ndarray:
    """`body`: what `flesh` gives. `on`: where the garment's points hang, a share of each skin point. `joint`: what `loose` gives; without it the garment goes along with the
    skin. The result has one number for each skin point."""
    weight, firm, live = *body[:, :2].T, body[:, 2] > 0
    touched, quads = np.zeros(len(body), bool), quads.astype(np.int64)
    touched[np.unique(on.indices)] = True
    for _ in range(6):  # and some skin round it, which goes along
        near = touched[quads].any(1)
        touched[quads[near].ravel()] = True
    use = np.flatnonzero(touched & live)
    row = np.full(len(body), -1)
    row[use] = np.arange(len(use))
    # Bones, hands and feet, and all that the soft body leaves alone, stay where they are.
    pick = csr_matrix((np.ones(len(use)), (use, np.arange(len(use)))), (len(body), len(use)))
    P = kron(on @ pick, identity(3)).tocsr()
    q = quads[(row[quads] >= 0).all(1)]
    edge = np.unique(np.sort(np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]), axis=1), axis=0)
    a, b = row[edge].T
    L = coo_matrix((np.full(2 * len(edge), -SKIN), (np.r_[a, b], np.r_[b, a])), (len(use), len(use))).tocsr()
    L = L - diags(np.asarray(L.sum(1)).ravel())
    own = kron(diags(firm[use]) + L, identity(3)).tocsc()
    held = (own + P.T @ garment @ P).tocsc() if joint is None else bmat([[own + P.T @ joint @ P, -(P.T @ joint)], [-(joint @ P), joint + garment]]).tocsc()
    push = np.zeros((3 * len(use), 3))
    for c in range(3):
        push[c::3, c] = weight[use]
    bent = lambda K: splu(K, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(np.vstack([push, np.zeros((K.shape[0] - len(push), 3))]))[: len(push)].reshape(len(use), 3, 3)
    free, tied = bent(own), bent(held)
    much = lambda u: np.sqrt((u**2).sum((1, 2)))
    out = np.zeros(len(body))
    out[use] = np.clip(1 - much(tied) / much(free).clip(1e-12), 0, MOST)
    return out
