"""Skin colour for the sculpt, projected from the ten photographs with the studio light taken out.

Each view is sampled through its own fitted pose, so an arm that moved between photographs still lands on the arm.
Light and colour are told apart by redundancy: a patch of skin seen in several views turns through the light while
its colour stays the same. Broad colour is averaged over views; fine detail comes from the single best view, so
freckles are not blurred by the last millimetre of misalignment.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..sparse_multires import compute_vertex_normals
from .detail import Fine, _sample, pose_fine
from .fit import State, _freeze, camera, through_lens
from .model import Skin, View, raster


def fine_uv(skin: Skin, fine: Fine, levels: int = 2) -> np.ndarray:
    """Per-corner texture coordinates for the subdivided quads, matching `catmull_clark_operator`'s child order."""
    ad = skin.adapter
    uv = np.asarray(ad.quad_uvs_raw)[(ad.vertex_groups["skin"] > 0.5)[ad.quads].all(1)].astype(np.float64)
    for _ in range(levels):
        nxt, prv, mid = np.roll(uv, -1, 1), np.roll(uv, 1, 1), np.repeat(uv.mean(1, keepdims=True), 4, 1)
        uv = np.stack([uv, (uv + nxt) / 2, mid, (uv + prv) / 2], 2).reshape(-1, 4, 2)
    assert levels != 2 or len(uv) == len(fine.quads)
    return uv


def atlas(quads: np.ndarray, uv: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each covered texel: (row, col), the quad under it, and bilinear weights on the quad's corners."""
    px = np.stack([uv[..., 0] * size - 0.5, (1 - uv[..., 1]) * size - 0.5], -1)
    ids = np.zeros((size, size), np.int32)
    # Fill in chunks of colours that fit an int32 image; neighbours differ by at most half a texel at the rim.
    fixed = np.rint(px * 16).astype(np.int32)
    for i in range(len(quads)):
        cv2.fillConvexPoly(ids, fixed[i], int(i + 1), lineType=cv2.LINE_8, shift=4)
    rc = np.argwhere(ids > 0)
    q = ids[rc[:, 0], rc[:, 1]] - 1
    p = rc[:, ::-1].astype(np.float64)
    a, b, c, d = (px[q, k] for k in range(4))
    s = np.full((len(q), 2), 0.5)
    for _ in range(6):  # inverse bilinear by Newton steps
        u, v = s[:, :1], s[:, 1:]
        f = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d - p
        du, dv = (1 - v) * (b - a) + v * (c - d), (1 - u) * (d - a) + u * (c - b)
        det = du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0]
        det = np.where(abs(det) < 1e-9, 1e-9, det)
        s = np.clip(s - np.stack([(f[:, 0] * dv[:, 1] - f[:, 1] * dv[:, 0]) / det, (du[:, 0] * f[:, 1] - du[:, 1] * f[:, 0]) / det], 1), 0, 1)
    u, v = s[:, 0], s[:, 1]
    return rc, q, np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)


def harmonics(n: np.ndarray) -> np.ndarray:
    x, y, z = n.T
    return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)


def to_linear(c: np.ndarray) -> np.ndarray:
    c = c / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - 0.055)


def photograph(ws: Path, view: str) -> Path:
    """The photograph to take colour from: the corrected one where there is one, see `recolour.py`."""
    better = ws / "views_colour" / f"{view}.png"
    return better if better.is_file() else ws / "views" / f"{view}.png"


def observe(skin: Skin, fine: Fine, st: State, x_rest: np.ndarray, views: list[View], ws: Path, vert: np.ndarray, log=print):
    """Colour, camera-space normal and trust of every fine vertex in every view."""
    cols, nrms, wts, uvs = [], [], [], []
    for k, vw in enumerate(views):
        r, u, t, ppm, cx, cy = _freeze(camera(st, vw, k))
        y = pose_fine(skin, fine, st, x_rest, k)
        n = compute_vertex_normals(y, fine.tris)
        y = through_lens(y, (r, u, t, ppm, cx, cy), vw, float(st.lens))
        rgb = np.asarray(Image.open(photograph(ws, vw.name)).convert("RGB"))
        s = rgb.shape[0] / vw.height
        cam, (_, z) = raster(y, fine.tris, r, u, t, ppm, cx, cy, vw.width, vw.height)
        uv, zc = cam.project(y)
        near = cv2.erode(z, np.ones((3, 3), np.uint8))
        inside = (uv[:, 0] > 2) & (uv[:, 0] < vw.width - 3) & (uv[:, 1] > 2) & (uv[:, 1] < vw.height - 3)
        zb = np.where(inside, _sample(near, uv)[:, 0], -1e3)
        face = n @ t
        seen = inside & (face > 0.12) & (zc < zb + 0.003 + 0.004 * np.sqrt(1 - np.clip(face, 0, 1) ** 2))
        rim = _sample(vw.inside.astype(np.float32), uv)[:, 0]
        # Another surface just in front bleeds its colour across the edge, so keep clear of depth steps too.
        step = _sample((cv2.dilate(z, np.ones((7, 7), np.uint8)) - z > 0.012).astype(np.float32), uv)[:, 0]
        w = np.where(seen, np.clip((face - 0.12) / 0.88, 0, 1) ** 2 * np.clip((rim - 2) / 8, 0, 1) * (1 - np.clip(step, 0, 1)), 0)
        cols.append(to_linear(_sample(rgb.astype(np.float32), (uv + 0.5) * s - 0.5)))
        nrms.append((n @ np.stack([r, u, t], 1)).astype(np.float32))
        wts.append(w.astype(np.float32))
        uvs.append((uv + 0.5) * s - 0.5)
    return np.stack(cols), np.stack(nrms), np.stack(wts), np.stack(uvs)


def split_light(col: np.ndarray, nrm: np.ndarray, w: np.ndarray, use: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Alternate skin colour and one smooth light per view. Returns (albedo, harmonic coefficients per view and channel)."""
    V = len(col)
    L = np.log(np.maximum(col, 2e-3))
    H = [harmonics(n) for n in nrm]
    coef = np.zeros((V, 9, 3))
    ww = w * use
    for _ in range(rounds):
        A = sum(ww[k][:, None] * (L[k] - H[k] @ coef[k]) for k in range(V)) / np.maximum(1e-6, ww.sum(0))[:, None]
        for k in range(V):
            good = ww[k] > 0.05
            e = L[k][good] - A[good]
            h, q = H[k][good], ww[k][good]
            res = e - h @ coef[k]
            q = q / (1 + (np.linalg.norm(res, axis=1) / 0.25) ** 2)
            # The colour of the light is shared by all channels up to a small tint.
            G = (h * q[:, None]).T @ h + np.diag([1e-3] + [2e-3 * q.sum()] * 8)
            coef[k] = np.linalg.solve(G, (h * q[:, None]).T @ e)
        # Fix the scale: a surface facing the camera under the average light keeps its photographed colour.
        coef[:, 0] -= np.mean([harmonics(np.array([[0.0, 0.15, 0.989]])) @ c for c in coef], axis=0)
    return np.exp(A), coef


def beside_eyes(skin: Skin, x: np.ndarray) -> np.ndarray:
    """Trust from 0 at the lid edges to 1 a few millimetres away.

    A pixel of misalignment there paints the iris onto the lid, which shows as a dark patch when the eye shuts.
    Left untrusted, that skin takes its colour from the lid around it.
    """
    from scipy.spatial import cKDTree

    from .eyes import lid_edges

    x0, out = x[: len(skin.index)], np.ones(len(x))
    pieces = skin.adapter.split_parts(np.zeros(len(skin.adapter.identity_names)))
    for side in ("left", "right"):
        near = np.asarray(skin.groups[f"{side}_orbital_region"]) > 0.5
        model = pieces["Eye" + side.title()].vertices.mean(0) - skin.v0.numpy()[near].mean(0)
        up, low = lid_edges(skin, x0, x0[near].mean(0) + model, side)
        d = cKDTree(x0[np.r_[up, low]]).query(x)[0] * 1e3
        out = np.minimum(out, np.clip((d - 1.5) / 2.0, 0, 1))
    return out


def bake(skin: Skin, fine: Fine, st: State, x_rest: np.ndarray, views: list[View], ws: Path, out: Path, *, size: int = 4096, log=print) -> dict:
    t0 = time.monotonic()
    col, nrm, w, uv = observe(skin, fine, st, x_rest, views, ws, None)
    outer = (fine.P @ skin.cavity.astype(np.float64)) < 0.5
    w = w * beside_eyes(skin, x_rest)[None].astype(np.float32)
    lit, coef = split_light(col, nrm, w, outer)
    log(f"[texture] light split {time.monotonic() - t0:.0f}s, seen {float(((w.sum(0) > 0.05) & outer).sum() / outer.sum()):.3f}")
    # Light left in each view after the split, as a check on it.
    left = [float(np.std((np.log(np.maximum(col[k], 2e-3)) - harmonics(nrm[k]) @ coef[k] - np.log(np.maximum(lit, 2e-3)))[(w[k] > 0.2) & outer].mean(1))) for k in range(len(views))]
    fuv = fine_uv(skin, fine)
    rc, q, bw = atlas(fine.quads, fuv, size)
    log(f"[texture] atlas {time.monotonic() - t0:.0f}s, {len(rc) / size**2:.2f} covered")
    corner = fine.quads[q]
    lerp = lambda a: np.einsum("nk,nkc->nc", bw, a[corner]) if a.ndim == 2 else np.einsum("nk,nk->n", bw, a[corner])
    acc, wsum = np.zeros((len(rc), 3)), np.zeros(len(rc))
    best_w, best = np.zeros(len(rc)), np.zeros((len(rc), 3))
    base = np.zeros((size, size, 3), np.float32)
    cover = np.zeros((size, size), np.float32)
    cover[rc[:, 0], rc[:, 1]] = 1
    img_views = []
    for k, vw in enumerate(views):
        rgb = np.asarray(Image.open(photograph(ws, vw.name)).convert("RGB")).astype(np.float32)
        c = to_linear(cv2_sample(rgb, lerp(uv[k]))) / np.exp(harmonics(lerp(nrm[k].astype(np.float64))) @ coef[k])
        wk = lerp(w[k].astype(np.float64))
        acc += c * (wk**2)[:, None]
        wsum += wk**2
        img_views.append((c.astype(np.float32), wk.astype(np.float32)))
    mean = acc / np.maximum(wsum, 1e-9)[:, None]
    seen = wsum > 1e-4
    # Best view per texel, chosen on a smoothed score so the choice changes in large patches, not texel by texel.
    score = np.zeros((len(views), size // 4, size // 4), np.float32)
    small = cv2.resize(cover, (size // 4, size // 4), interpolation=cv2.INTER_AREA)
    for k, (_, wk) in enumerate(img_views):
        m = np.zeros((size, size), np.float32)
        m[rc[:, 0], rc[:, 1]] = wk
        score[k] = cv2.GaussianBlur(cv2.resize(m, (size // 4, size // 4), interpolation=cv2.INTER_AREA), (0, 0), 5) / np.maximum(cv2.GaussianBlur(small, (0, 0), 5), 1e-3)
    soft = np.exp((score - score.max(0)) * 40.0)
    soft /= soft.sum(0)
    detail = np.zeros_like(mean)
    dsum = np.zeros(len(rc))
    for k, (c, wk) in enumerate(img_views):
        s = cv2.resize(soft[k], (size, size), interpolation=cv2.INTER_LINEAR)[rc[:, 0], rc[:, 1]] * np.clip(wk / 0.1, 0, 1)
        m = np.zeros((size, size, 4), np.float32)
        m[rc[:, 0], rc[:, 1], :3] = np.log(np.maximum(c, 2e-3)) * np.clip(wk / 0.1, 0, 1)[:, None]
        m[rc[:, 0], rc[:, 1], 3] = np.clip(wk / 0.1, 0, 1)
        b = cv2.GaussianBlur(m, (0, 0), 6.0 * size / 4096)
        lowk = (b[..., :3] / np.maximum(b[..., 3:], 1e-3))[rc[:, 0], rc[:, 1]]
        detail += s[:, None] * (np.log(np.maximum(c, 2e-3)) - lowk)
        dsum += s
    detail = np.clip(detail / np.maximum(dsum, 1e-3)[:, None], -0.7, 0.7) * np.clip(dsum, 0, 1)[:, None]
    m = np.zeros((size, size, 4), np.float32)
    m[rc[:, 0], rc[:, 1], :3] = np.log(np.maximum(mean, 2e-3)) * seen[:, None]
    m[rc[:, 0], rc[:, 1], 3] = seen
    b = cv2.GaussianBlur(m, (0, 0), 6.0 * size / 4096)
    low = b[..., :3] / np.maximum(b[..., 3:], 1e-3)
    logc = low[rc[:, 0], rc[:, 1]] + detail
    base[rc[:, 0], rc[:, 1]] = np.exp(logc)
    known = np.zeros((size, size), bool)
    known[rc[:, 0], rc[:, 1]] = seen & (b[rc[:, 0], rc[:, 1], 3] > 0.02)
    base = fill(base, known, size)
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((to_srgb(base) * 255 + 0.5).astype(np.uint8)).save(out / "albedo.png")
    rep = {"seen_pct": round(100 * float(known[rc[:, 0], rc[:, 1]].mean()), 1), "light_left_log_std": [round(v, 3) for v in left], "seconds": round(time.monotonic() - t0)}
    log(f"[texture] {rep}")
    return rep


def cv2_sample(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    n = 32000
    pad = -len(uv) % n
    g = np.vstack([uv.astype(np.float32), np.zeros((pad, 2), np.float32)]).reshape(-1, n, 2)
    return cv2.remap(img, g, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 3)[: len(uv)].astype(np.float64)


def fill(img: np.ndarray, known: np.ndarray, size: int) -> np.ndarray:
    """Pull colour outward from known texels, coarse to fine, so hidden skin and island borders stay continuous."""
    pyr = [(img * known[..., None], known.astype(np.float32))]
    while pyr[-1][1].shape[0] > 4:
        a, k = pyr[-1]
        s = a.shape[0] // 2
        pyr.append((cv2.resize(a, (s, s), interpolation=cv2.INTER_AREA), cv2.resize(k, (s, s), interpolation=cv2.INTER_AREA)))
    c = pyr[-1][0] / np.maximum(pyr[-1][1], 1e-6)[..., None]
    for a, k in reversed(pyr[:-1]):
        up = cv2.resize(c, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        t = np.clip(k, 0, 1)[..., None]
        c = np.where(t > 1e-3, a / np.maximum(t, 1e-3) * t + up * (1 - t), up).astype(np.float32)
    return c
