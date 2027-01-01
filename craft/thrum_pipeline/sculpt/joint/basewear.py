"""Plain base underwear, made as part of the body's own surface.

A character's photographs are bare because normals and depth need the skin. From then on nobody has to see them bare, so
everything the viewers load goes through `dress` first: the skin under the underwear is replaced by cloth, and there is
nothing beneath it to uncover. Points and their order stay as they are, so whatever was made for the body still fits.

The cut is drawn once, on the body model's standard figure, and every body shares that figure's points. It comes out right
on any character without settings: a bra top and briefs, or trunks for a character whose profile says male.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import splu

from ..sparse_multires import catmull_clark_operator, compute_vertex_normals
from .detail import Fine
from .model import Skin

COLOUR = (0.235, 0.228, 0.220)  # plain warm grey, linear light
HEM = 0.0075  # width of the sewn edge, metres


def style_of(ws: Path) -> str:
    """Trunks where the character's own profile says male, otherwise a bra top and briefs, which cover any body."""
    said = ws / "basewear.txt"
    if said.is_file():
        return said.read_text().strip()
    snapshot = ws / "snapshot.json"
    profile = Path(__file__).resolve().parents[3] / (json.loads(snapshot.read_text())["source"] if snapshot.is_file() else f"workspace/playground/cohort_{ws.name.rstrip('0123456789')}") / "project.json"
    dna = json.loads(profile.read_text()).get("dna", {}) if profile.is_file() else {}
    words = f"{dna.get('frame', '')} {dna.get('gender_presentation', '')} {dna.get('build', '')}".lower().replace("-", " ").split()
    male, female = ({"male", "man", "masculine"} & set(words)), ({"female", "woman", "feminine"} & set(words))
    return "trunks" if male and not female else "top and briefs"


def ease(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def cut(v: np.ndarray, limb: np.ndarray, joint: dict[str, np.ndarray], style: str) -> np.ndarray:
    """Metres inside the nearest hem for each point of the standard figure; below zero is bare skin. `limb` is 1 on arms."""
    x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]
    front = ease(-0.03, 0.05, z)
    waist = 0.980 - 0.018 * front - y
    if style == "trunks":
        hip, knee = joint["left_leg"], joint["left_knee"]
        d = (knee - hip) / np.linalg.norm(knee - hip)
        below = (np.column_stack([x, y, z]) - hip) @ d
        out = np.minimum(waist, 0.152 - below)
    else:
        # Leg openings, as how far out from the middle the hem runs at each height: along the groin in front, under the seat behind.
        rise = lambda low, k=0.012: 0.5 * (y - low + np.sqrt((y - low) ** 2 + k * k))  # zero below, straight above, rounded between
        edge = 0.036 + front * 1.08 * rise(0.775) + (1 - front) * 0.152 * (rise(0.763) / 0.15) ** 0.555
        round_off = lambda a, b, k: np.minimum(a, b) - np.maximum(k - np.abs(a - b), 0) ** 2 / (4 * k)
        out = np.minimum(waist, round_off(0.74 * (edge - x), y - 0.748, 0.016))
        # A top with a round neck and wide straps, its band well below the breasts.
        deep = 0.080 + 0.045 * ease(-0.04, 0.04, z)
        neck = ((x / 0.088) ** 2.4 + (np.maximum(1.44 - y, 0) / deep) ** 2.4) ** (1 / 2.4)
        arm = ((np.maximum(0.195 - x, 0) / 0.062) ** 2.2 + (np.maximum(1.37 - y, 0) / 0.112) ** 2.2) ** (1 / 2.2)
        arm = np.where(y > 1.37, np.maximum(0.195 - x, 0) / 0.062, arm)
        top = np.minimum(np.minimum(y - 1.156, 0.085 * (neck - 1)), 0.062 * (arm - 1))
        out = np.maximum(out, top)
    return np.where(limb > 0.5, -0.05, np.clip(out, -0.05, 0.05))


@lru_cache(maxsize=4)
def pattern(style: str) -> tuple[Skin, Fine, np.ndarray]:
    skin = Skin()
    fine = Fine(skin)
    part = np.array(skin.parts)[skin.part]
    arms = np.array([any(k in p for k in ("arm", "elbow", "hand")) for p in skin.parts])[skin.part]
    joint = {n: skin.j0[i].numpy().astype(float) for i, n in enumerate(skin.names)}
    fat = lambda a: np.asarray(fine.P @ a)
    inside = cut(fat(skin.v0.numpy().astype(float)), fat(arms.astype(float)), joint, style)
    inside[fat((part == "head").astype(float)) > 0.5] = -0.05
    return skin, fine, inside


def smoothed(P: np.ndarray, L, free: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """The body without forms narrower than about six times `reach`, larger ones left at their size."""
    S = diags(reach**2) @ L
    A = (eye(len(P)) + S.T @ S).tocsr()
    held = np.setdiff1d(np.arange(len(P)), free)
    out = P.copy()
    out[free] = splu(A[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve((P - A[:, held] @ P[held])[free])
    return out


def stretch(P: np.ndarray, quads: np.ndarray, inside: np.ndarray, soft: np.ndarray) -> np.ndarray:
    """Cloth over a body: it lies on what sticks out, spans what does not, and shows no form too small for cloth to follow.

    That is the least stretched surface outside the smoothed body, a quadratic with a floor.
    """
    n = len(P)
    e = np.unique(np.sort(np.vstack([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]]), axis=1), axis=0)
    e = e[(inside[e] > -0.02).all(1)]
    long = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1).clip(5e-4)
    graph = lambda w: (lambda W: (diags(np.asarray(W.sum(1)).ravel()) - W).tocsr())(coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr())
    body = smoothed(P, graph(1 / long**2), np.flatnonzero(inside > 0.001), soft)
    N = compute_vertex_normals(body, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
    L = graph(np.ones(len(e)))
    # Cloth leaves the body along a direction that ignores folds narrower than a few centimetres.
    M = splu((eye(n) + 60 * L).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(N)
    M /= np.linalg.norm(M, axis=1, keepdims=True).clip(1e-9)
    floor = 0.0013 * ease(0, 0.0035, inside) + 0.0009 * ease(0.0035, 0.03, inside)
    free = np.flatnonzero(inside > 0.005)
    held = np.setdiff1d(np.arange(n), free)
    # Energy ½Σ|(p+dm)ᵢ-(p+dm)ⱼ|² in the one number d for each point.
    i, j = e.T
    dot = (M[i] * M[j]).sum(1)
    degree = np.bincount(np.r_[i, j], minlength=n).astype(float)
    A = (diags(degree) - coo_matrix((np.r_[dot, dot], (np.r_[i, j], np.r_[j, i])), shape=(n, n))).tocsr()
    b = (-((L @ body) * M).sum(1) - A[:, held] @ floor[held])[free]
    low, rho = floor[free], 0.06
    solve = splu((A[free][:, free] + rho * eye(len(free))).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve
    z, u = low.copy(), np.zeros(len(free))
    for _ in range(400):
        x = solve(b + rho * (z - u))
        old, y = z, 1.7 * x - 0.7 * z
        z = np.maximum(y + u, low)
        u += y - z
        if np.abs(z - old).max() < 1e-6:
            break
    d = floor.copy()
    d[free] = z
    edge = ease(0.0, 0.02, inside)[:, None]
    return np.where(inside[:, None] > 0, body + d[:, None] * (edge * M + (1 - edge) * N), P)


def dress(x: np.ndarray, style: str) -> np.ndarray:
    """A body's finest surface, in any pose, with underwear in place of the skin beneath it."""
    skin, fine, inside = pattern(style)
    if x.shape != (len(inside), 3):
        raise ValueError(f"Expected the {len(inside)} points of the finest sculpt, got {x.shape}")
    op, quads = catmull_clark_operator(len(skin.index), skin.quads)
    n = op.shape[0]
    near = inside[:n]
    groin = ease(0.05, 0.0, np.abs(skin_height(fine, skin)[:n] - 0.84) - 0.06)
    cloth = stretch(x[:n].astype(np.float64), quads, near, 0.0075 + 0.0075 * groin)
    finer = catmull_clark_operator(n, quads)[0]
    on = ease(0.002, 0.010, inside)[:, None]
    laid = x + np.asarray(finer @ (cloth - x[:n]))
    out = (1 - on) * laid + on * np.asarray(finer @ cloth)
    out[inside < -0.012] = x[inside < -0.012]
    return out


def skin_height(fine: Fine, skin: Skin) -> np.ndarray:
    return np.asarray(fine.P @ skin.v0.numpy()[:, 1].astype(float))


def covers(x: np.ndarray, style: str) -> dict:
    """How far inside the hems the places lie that must never show, in millimetres. Anything under 15 is an error in the cut."""
    skin, fine, inside = pattern(style)
    v = np.asarray(fine.P @ skin.v0.numpy().astype(float))
    middle = (np.abs(v[:, 0]) < 0.02) & (v[:, 1] > 0.768)
    out = {"groin": round(1e3 * float(inside[middle & (v[:, 1] < 0.88)].min()), 1), "seat": round(1e3 * float(inside[middle & (v[:, 1] < 0.93) & (v[:, 2] < 0)].min()), 1)}
    if style != "trunks":
        for side in (1, -1):
            chest = (side * v[:, 0] > 0.045) & (side * v[:, 0] < 0.13) & (np.abs(v[:, 1] - 1.235) < 0.06) & (v[:, 2] > 0.05)
            tip = np.flatnonzero(chest)[np.argmax(x[chest, 2])]
            out["left breast" if side > 0 else "right breast"] = round(1e3 * float(inside[tip]), 1)
    return out


def tone(inside: np.ndarray, base: np.ndarray, blur: np.ndarray | float) -> np.ndarray:
    """Cloth painted over a colour in linear light. `blur` is the width of the hem's edge in metres."""
    on = np.clip(inside / np.maximum(blur, 1e-6) + 0.5, 0, 1)[..., None]
    seam = np.exp(-(((inside - HEM) / 0.0005) ** 2)) + np.exp(-(((inside - HEM + 0.0016) / 0.0005) ** 2))
    cloth = np.asarray(COLOUR) * (1 - 0.38 * np.clip(seam, 0, 1)[..., None]) * (1 + 0.08 * (inside < HEM)[..., None])
    return base * (1 - on) + cloth * on
