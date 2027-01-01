"""Short hair: brows, lashes, beard and the down on skin.

Every short hair is one curve with a root on a skin triangle and two more points given in the frame of a triangle that turns
with that skin, so it follows blinks and expressions without being simulated. Where it grows, how dense, which way and what
colour come from the portrait; how a single hair is shaped comes from published anatomy, because no portrait shows it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .eyes import along, at, finer, lid_edges
from .hair_head import Head, Patch, Portrait, ramp, unit
from .hair_optics import EU, PHEO, natural

LUMA = np.array([0.25, 0.45, 0.30])
FULL = 0.84  # the share of skin hidden where a brow is at its thickest


@dataclass
class Short:
    """A batch of short hairs. Lengths in metres, points in the frame of each hair's own frame triangle."""

    kind: str
    corner: np.ndarray  # (n, 3) points of the refined mesh around the root
    bary: np.ndarray  # (n, 3)
    frame: np.ndarray  # (n, 3) points whose triangle turns the hair
    mid: np.ndarray  # (n, 3) middle control point
    tip: np.ndarray  # (n, 3)
    tuft: np.ndarray  # (n, 3) where the tip goes when wet
    radius: np.ndarray
    absorbs: np.ndarray  # (n, 3) red, green and blue light, in the units of hair_optics
    about: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.bary)


def triangle_frame(p: np.ndarray) -> np.ndarray:
    """Rows x, y, z for each triangle (n, 3, 3): along its first edge, across, and out. The viewer builds the same one."""
    x = unit(p[:, 1] - p[:, 0])
    z = unit(np.cross(x, p[:, 2] - p[:, 0]))
    return np.stack([x, np.cross(z, x), z], 1)


# ------------------------------------------------------------------ brows


def brow_chart(head: Head, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two smooth coordinates over the brow patch of the shared mesh: s from inner to outer end, v from lower to upper edge."""
    skin = head.skin
    inside = skin.groups[f"{side}_brow_region"] > 0.5
    q = skin.quads[inside[skin.quads].all(1)]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    _, first, count = np.unique(np.sort(e, 1), axis=0, return_index=True, return_counts=True)
    step = dict(e[first[count == 1]].tolist())
    loop = [next(iter(step))]
    while step[loop[-1]] != loop[0]:
        loop.append(step[loop[-1]])
    loop = np.array(loop)
    corners = np.flatnonzero(np.bincount(q.ravel(), minlength=len(inside)) == 1)
    x = np.abs(skin.v0.numpy()[:, 0]), skin.v0.numpy()[:, 1]
    top, inner, outer = corners[x[1][corners].argmax()], corners[x[0][corners].argmin()], corners[np.argsort(-x[0][corners])[:2]]
    low, high = outer[np.argsort(x[0][outer])]
    where = {int(v): i for i, v in enumerate(loop)}
    turn = lambda a, b: np.roll(loop, -where[int(a)])[: (where[int(b)] - where[int(a)]) % len(loop) + 1]
    if len(turn(top, inner)) > len(turn(inner, top)):
        loop = loop[::-1]
        where = {int(v): i for i, v in enumerate(loop)}
    ends = (turn(top, inner), turn(low, high)), (turn(inner, low), turn(high, top))
    pts = np.unique(q)
    index = np.full(len(inside), -1)
    index[pts] = np.arange(len(pts))
    a, b = index[e].T
    A = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(len(pts),) * 2)
    A = ((A + A.T) > 0).astype(np.float64)
    L = (sparse.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
    out = []
    for zero, one in ends:
        held = np.zeros(len(pts), bool)
        value = np.zeros(len(pts))
        held[index[zero]] = held[index[one]] = True
        value[index[one]] = 1
        f = ~held
        value[f] = splu(L[f][:, f]).solve(-(L[f][:, held] @ value[held]))
        full = np.zeros(len(inside))
        full[pts] = value
        out.append(np.asarray(head.up @ full))
    mask = np.asarray(head.up @ inside.astype(np.float64)) > 0.999
    return mask, out[0], out[1]


def hollows(head: Head, keep: np.ndarray, turns: int = 60) -> np.ndarray:
    """How deep each kept point sits in its surroundings, in millimetres: positive in the socket of the eye, negative on the nose."""
    q = head.quads[keep[head.quads].all(1)]
    e = np.concatenate([q[:, [i, (i + 1) % 4]] for i in range(4)])
    n = len(head.x)
    A = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    A = sparse.diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    y = head.x.copy()
    for _ in range(turns):
        y = np.where(keep[:, None], 0.5 * y + 0.5 * (A @ y), head.x)
    return 1e3 * ((y - head.x) * head.n).sum(1)


def darkness(shot: Portrait, window: tuple[int, int, int, int], inside: np.ndarray, shape: np.ndarray, usable: np.ndarray, work: float = 6.0) -> dict:
    """How far each pixel is from the bare skin that would be there, and which way fine lines run.

    `inside` marks the hair zone, `shape` holds the normal and hollowness of the head under each pixel and `usable` says where that
    is known and skin. Bare skin is a smooth picture plus how this light falls on this shape, so a shaded socket is not taken for hair.
    """
    x0, y0, x1, y1 = window
    k = max(1.0, work / shot.scale)
    size = (int((x1 - x0) * k), int((y1 - y0) * k))
    grow = lambda a: cv2.resize(a.astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
    log = np.log(np.clip(cv2.resize(shot.image[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_CUBIC), 2e-3, 1))
    zone, known = grow(inside) > 0.5, grow(usable) > 0.9
    mm = shot.scale * k
    away = cv2.distanceTransform((~zone).astype(np.uint8), cv2.DIST_L2, 5) / mm
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    X, Y = (xx / size[0] * 2 - 1).ravel(), (yy / size[1] * 2 - 1).ravel()
    a, b, c, h = grow(shape).reshape(-1, 4).astype(np.float64).T
    B = np.stack([np.ones_like(X), X, Y, X * Y, X * X, Y * Y, a, b, c, a * a, b * b, a * b, b * c, a * c, h / 3, (h / 3) ** 2], 1)
    near = (known & (away < 11)).ravel()
    ridge = np.diag([1e-6] + [2e-3 * near.sum()] * (B.shape[1] - 1)) * 0.05
    flat, w = log.reshape(-1, 3), np.where(zone.ravel()[near], 0.5, 1.0)
    first = w.copy()
    for _ in range(30):  # hair only darkens, so darker pixels count for less
        A = B[near] * w[:, None]
        fit = np.linalg.solve(A.T @ B[near] + ridge, A.T @ flat[near])
        e = (flat[near] - B[near] @ fit) @ LUMA
        w = first * np.where(e > 0, 1 / (1 + (e / 0.12) ** 2), 0.5 / (1 + (e / 0.05) ** 2))
    skin = (B @ fit).reshape(log.shape)
    dark = np.where(known, (skin - log) @ LUMA, 0)
    fine = cv2.GaussianBlur(dark, (0, 0), 0.27 * mm) - cv2.GaussianBlur(dark, (0, 0), 0.85 * mm)
    gx, gy = cv2.Sobel(fine, cv2.CV_64F, 1, 0), cv2.Sobel(fine, cv2.CV_64F, 0, 1)
    J = [cv2.GaussianBlur(t, (0, 0), 1.1 * mm) for t in (gx * gx, gx * gy, gy * gy)]
    spin = np.stack([J[0] - J[2], 2 * J[1]], 2)
    sure = np.linalg.norm(spin, axis=2) / (J[0] + J[2] + 1e-9)
    turn = 0.5 * np.arctan2(spin[..., 1], spin[..., 0]) + np.pi / 2
    return {"to": lambda uv: (uv - [x0, y0] + 0.5) * k - 0.5, "dark": dark, "log": log, "skin": skin, "turn": turn, "sure": sure, "energy": np.sqrt(np.maximum(J[0] + J[2], 0)), "zone": zone}


def window_of(shot: Portrait, uv: np.ndarray, pad: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    """Pixel box around points, padded left, up, right and down by millimetres."""
    lo, hi, h, w = uv.min(0), uv.max(0), *shot.image.shape[:2]
    m = np.array(pad) * shot.scale
    return max(0, int(lo[0] - m[0])), max(0, int(lo[1] - m[1])), min(w, int(hi[0] + m[2]) + 1), min(h, int(hi[1] + m[3]) + 1)


def drawn(shape: tuple[int, int], uv: np.ndarray, quads: np.ndarray, x0: int, y0: int) -> np.ndarray:
    out = np.zeros(shape, np.uint8)
    for q in quads:
        cv2.fillConvexPoly(out, np.rint((uv[q] - [x0, y0]) * 16).astype(np.int32), 1, shift=4)
    return out > 0


def lay(head: Head, patch: Patch, root: np.ndarray, normal: np.ndarray, way: np.ndarray, length: np.ndarray, rise: np.ndarray, clear: np.ndarray, side: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Middle and tip control points of hairs that leave the skin at `rise` radians along `way` and lie down again over it."""
    across = np.cross(normal, way)
    d0 = np.cos(rise)[:, None] * way + np.sin(rise)[:, None] * normal
    mid = root + 0.5 * length[:, None] * d0
    end = root + length[:, None] * (0.94 * way + side[:, None] * across)
    # Follow the skin: the tip and the middle of the finished curve float a little above it.
    t, b, _ = patch.nearest(end)
    p, n = patch.at(t, b)
    tip = p + n * clear[:, None]
    half = 0.25 * root + 0.5 * mid + 0.25 * tip
    t, b, h = patch.nearest(half)
    short = np.maximum(0, 0.6 * clear + 0.0003 - h)
    mid = mid + patch.at(t, b)[1] * (2 * short)[:, None]
    return mid, tip


def painted(head: Head, around: np.ndarray, root: np.ndarray, middle: np.ndarray) -> tuple[dict, callable]:
    """The brow the sculpting photographs left in the skin is where this sculpt has its brow; the portrait is fitted to the sculpt only to a few
    millimetres. Returns how well the hairs lie on it for each shift tried, and what to slide each hair by, metres, for the shift chosen."""
    mm, lo, size = 2, middle - [0.034, 0.024, 0], (96, 136)  # half a millimetre a cell
    grid = lambda p: ((p[:, :2] - lo[:2]) * 1e3 * mm).astype(np.float32)
    x, r = grid(head.x[around]), grid(root)
    near = ((x > -20) & (x < np.array(size[::-1]) + 20)).all(1)
    yy, xx = np.mgrid[0 : size[0], 0 : size[1]].astype(np.float32)
    d, k = cKDTree(x[near]).query(np.stack([xx, yy], -1).reshape(-1, 2), k=3)
    light = np.log(np.maximum(head.colour(around)[near] @ LUMA, 1e-3))
    skin = ((light[k] / (d + 0.3)).sum(1) / (1 / (d + 0.3)).sum(1)).reshape(size).astype(np.float32)
    valid = (d[:, 0].reshape(size) < 5).astype(np.float32)
    broad = lambda f, s: cv2.GaussianBlur(f, (0, 0), s * mm)
    hair = np.zeros(size, np.float32)
    ok = ((r >= 0) & (r < np.array(size[::-1]))).all(1)
    np.add.at(hair, (r[ok, 1].astype(int), r[ok, 0].astype(int)), 1.0)
    hair = broad(hair, 1.2)
    # Darker than the skin round about, and no further than 7 mm from the hairs: eyes have dark corners too.
    reach = cv2.dilate((hair > 0.15 * hair.max()).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (14 * mm + 1, 14 * mm + 1)))
    dark = np.maximum(0, broad(skin * valid, 9) / np.maximum(1e-3, broad(valid, 9)) - skin) * valid * reach
    moved = lambda i, j: cv2.warpAffine(hair, np.float32([[1, 0, i], [0, 1, j]]), size[::-1])
    fits = {(i, j): float((h * dark).sum() / np.sqrt((h * h).sum() * (dark * dark).sum() + 1e-12)) for i in range(-8, 9) for j in range(-10, 11) for h in [moved(i, j)]}

    def slide(i: int, j: int) -> np.ndarray:
        # And then up or down along the brow, where the arch differs.
        h = moved(i, j)
        level = lambda f: (f * yy).sum(0) / np.maximum(1e-9, f.sum(0))
        own = level(h)
        close = dark * (np.abs(yy - own) < 5 * mm)
        sure = close.sum(0) * (h.sum(0) > 0.1 * h.sum(0).max())
        line = lambda f: broad(f[None].astype(np.float32), 4)[0]
        lift = line(sure * np.clip(level(close) - own, -3 * mm, 3 * mm)) / (line(sure) + 0.15 * sure.max())
        at_ = np.clip(r[:, 0] + i, 0, size[1] - 1).astype(int)
        return np.stack([np.full(len(root), float(i)), j + lift[at_], np.zeros(len(root))], 1) * 1e-3 / mm

    return fits, slide


def brows(head: Head, shot: Portrait, who: dict, rng: np.random.Generator) -> tuple[Short, dict]:
    """Hairs chosen one by one until, drawn over the bare skin, they darken it as much and in the same places as the portrait."""
    parts, found, colours, notes = [], [], [], {}
    old = np.clip((who["age"] - 40) / 30, 0, 1) * (1.0 if who["frame"] == "male" else 0.3)
    width_mm = 0.060 if who["frame"] == "female" else 0.072
    x0 = head.x[: len(head.skin.index)]
    skin_ok = (head.groups["skin_exterior"] > 0.99) & (head.groups["head"] > 0.5) & (shot.facing(head.n) > 0.25)
    deep = hollows(head, skin_ok)
    bare = head.bare_skin()
    for side in ("left", "right"):
        mask, s, v = brow_chart(head, side)
        pts = np.flatnonzero(mask)
        uv = np.zeros((len(head.x), 2))
        uv[pts] = shot.project(head.x[pts])
        quads = head.quads[mask[head.quads].all(1)]
        box = window_of(shot, uv[pts], (11, 11, 11, 11))
        size = (box[3] - box[1], box[2] - box[0])
        zone = drawn(size, uv, quads, box[0], box[1])
        # The skin round about, without the eye itself.
        around = skin_ok & (np.linalg.norm(head.x - head.x[pts].mean(0), axis=1) < 0.055)
        lids = np.concatenate(lid_edges(head.skin, x0, head.eyes[side][0], side))
        around &= cKDTree(x0[lids]).query(head.x)[0] > 0.006
        wide = np.flatnonzero(around)
        where = shot.project(head.x[wide])
        shape = np.dstack([splat_field(where, f, box, 1.0, size) for f in (*(head.n[wide] @ shot.turn.T).T, np.clip(deep[wide], -6, 6))])
        usable = splat_field(where, np.ones(len(wide)), box, 1.0, size) > 0.95
        look = darkness(shot, box, zone, shape, usable)
        corner = x0[lid_edges(head.skin, x0, head.eyes[side][0], side)[0][-1]][1]
        # Where a brow can be on this patch: below the line a centimetre above the outer corner of the eye there are
        # laughter lines, never brow.
        can = np.zeros(len(head.x))
        can[pts] = ramp(0.0, 0.05, s[pts]) * ramp(0.0, 0.10, v[pts]) * ramp(corner + 0.007, corner + 0.012, head.x[pts, 1])
        # The same on a millimetre grid in the picture.
        cell, sigma = 0.25, max(0.16, 0.5 / shot.scale)
        gw, gh = (int(np.ceil((box[2 + k] - box[k]) / shot.scale / cell)) for k in (0, 1))
        gy, gx = np.mgrid[0:gh, 0:gw]
        centre = np.stack([gx, gy], -1).reshape(-1, 2) * cell * shot.scale + box[:2] + 0.5 * cell * shot.scale
        soft = cv2.GaussianBlur(look["dark"], (0, 0), 0.10 * shot.scale * max(1.0, 6.0 / shot.scale))
        dark = shot.sample(soft, look["to"](centre))[:, 0].reshape(gh, gw)
        allow = splat_field(uv[pts], can[pts], box, shot.scale * cell, (gh, gw))
        band = brow_band(np.maximum(0, dark) * allow, uv, pts, s, v, box, shot.scale * cell)
        mid, half = band(s[pts])
        can[pts] *= ramp(1.45, 1.0, np.abs(v[pts] - mid) / half)
        allow = splat_field(uv[pts], can[pts], box, shot.scale * cell, (gh, gw))
        dark = np.maximum(0, dark - 0.03) * allow
        full = float(np.percentile(dark[allow > 0.5], 97))
        streak = look["zone"] & (look["dark"] > np.percentile(look["dark"][look["zone"]], 92))
        ratio = np.exp((look["log"] - look["skin"])[streak].mean(0))
        skin_there = np.exp(look["skin"][streak].mean(0))
        # The brow's own colour in the light its skin gets, on the scale of the character's skin colour.
        # Even the darkest streaks let some skin through; take that share out.
        pure = np.maximum((ratio - (1 - FULL)) / FULL, 0.04)
        colour = pure * skin_there * (bare @ LUMA) / (skin_there @ LUMA)
        # Darkness to covered share, then to hair width laid down per area (thin hairs at random overlap).
        most = max(0.9, full * 1.12)
        cover = np.clip((1 - np.exp(-dark)) / (1 - np.exp(-most)), 0, FULL)
        target = -np.log(1 - cover)

        patch = Patch(head, np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]))
        near = head.patch(np.linalg.norm(head.x - head.x[pts].mean(0), axis=1) < 0.05)
        t, b = patch.scatter(np.where(mask, 14e6, 0.0), rng, 0.35)
        c = patch.tris[t]
        root, n = patch.at(t, b)
        mix = lambda f: (b * f[c]).sum(1)
        rs, rv = mix(s), mix(v)
        ds, dv = self_gradient(head, quads, s), self_gradient(head, quads, v)
        blend = lambda g: unit(np.einsum("nk,nkc->nc", b, g[c]))
        e1, e2 = blend(ds), blend(dv)
        way = growth(shot, look, root, n, e1, e2, rs, rv, band, rng)
        long = np.interp(rs, [0, 0.12, 0.45, 0.8, 1], [6.0, 7.5, 8.0, 6.5, 5.0]) * (1 + 0.25 * old) * 1e-3
        grown = np.where(rng.random(len(t)) < 0.30, rng.uniform(0.35, 0.75, len(t)), 1.0)
        long = long * grown * np.exp(0.13 * rng.normal(size=len(t))) * np.where(rng.random(len(t)) < 0.08 * old, 1.4, 1.0)
        rise = np.radians(np.interp(rs, [0, 0.3, 1], [30, 22, 15]) * (1 + 0.5 * old) * np.exp(0.25 * rng.normal(size=len(t))))
        clear = rng.uniform(0.15, 0.8, len(t)) * 1e-3 * (1 + 1.2 * old)
        side_ = 0.10 * rng.normal(size=len(t))
        k = np.linspace(0, 1, 13)[1::2]
        grid = shot.scale * cell

        def drawn_at(mid, tip):
            curve = (1 - k)[None, :, None] ** 2 * root[:, None] + (2 * k * (1 - k))[None, :, None] * mid[:, None] + k[None, :, None] ** 2 * tip[:, None]
            return (shot.project(curve.reshape(-1, 3)).reshape(len(t), len(k), 2) - box[:2]) / grid - 0.5

        # A groomed brow keeps its outline: hairs that would run past it are the shorter ones there.
        at_ = drawn_at(*lay(head, near, root, n, way, long, rise, clear, side_))
        inside = cv2.remap(target.astype(np.float32), at_.astype(np.float32), None, cv2.INTER_LINEAR, borderValue=0) > 0.22 * np.percentile(target[target > 0.05], 90)
        stay = np.where(inside.any(1), k[len(k) - 1 - inside[:, ::-1].argmax(1)], 0.0)
        long *= np.clip(stay + rng.uniform(0.02, 0.22, len(t)), 0.35, 1.0)
        mid, tip = lay(head, near, root, n, way, long, rise, clear, side_)
        radius = width_mm * 0.5e-3 * np.exp(0.18 * rng.normal(size=len(t))) * np.where(grown < 1, 0.8, 1.0)
        # Draw every candidate in the picture and pick.
        at_ = drawn_at(mid, tip)
        thin = 1 - 0.75 * k**1.6
        mass = 2e3 * radius[:, None] * thin * (1e3 * long[:, None] / len(k)) / cell**2
        pick = choose(at_, mass, target, root, sigma / cell, rng)
        c, b, root, way, mid, tip, radius, n = (a[pick] for a in (c, b, root, way, mid, tip, radius, n))
        found.append((near, c, b, root, n, way, mid, tip, radius, *painted(head, wide, 0.5 * (root + mid), head.x[pts].mean(0))))
        colours.append(colour)
        got = drawn_mass(at_[pick], mass[pick], target.shape)
        blur = lambda f: cv2.GaussianBlur(f, (0, 0), max(1.0, 0.8 / cell))
        miss = np.abs(blur(got) - blur(target)).sum() / max(1e-9, target.sum())
        notes[side] = {"hairs": len(pick), "darkest": round(full, 2), "against_skin": ratio.round(3).tolist(), "mismatch": round(float(miss), 3)}
    # The portrait sits askew by the same amount for both brows.
    best = max(found[0][9], key=lambda k: found[0][9][k] + found[1][9][k])
    agree = 0.5 * (found[0][9][best] + found[1][9][best])
    notes["agrees_with_skin"], notes["slid_mm"] = round(agree, 2), []
    for near, c, b, root, n, way, mid, tip, radius, _, slide in found:
        if agree > 0.45:
            move = slide(*best)
            notes["slid_mm"].append((1e3 * np.percentile(move[:, :2], [10, 50, 90], axis=0)).round(1).tolist())
            t, b, _ = near.nearest(root + move)
            c, (to, up) = near.tris[t], near.at(t, b)
            # Turned with the skin from where a hair was to where it is.
            axis = np.cross(n, up)
            turn = lambda p: p + np.cross(axis, p) + np.cross(axis, np.cross(axis, p)) / (1 + (n * up).sum(1, keepdims=True))
            mid, tip, way, root = to + turn(mid - root), to + turn(tip - root), turn(way), to
        F = triangle_frame(head.x[c])
        local = lambda p: np.einsum("nij,nj->ni", F, p - root)
        parts.append((c, b, local(mid), local(tip), local(pull_together(root, tip, way, 0.0022, rng)), radius))
    colour = np.mean(colours, 0)
    sigma = natural(colour, bare)
    notes["colour"], notes["absorbs"] = colour.round(3).tolist(), sigma.round(3).tolist()
    c, b, mid, tip, tuft, radius = (np.concatenate([p[i] for p in parts]) for i in range(6))
    tone = sigma * np.exp(0.25 * rng.normal(size=(len(c), 1)))
    return Short("brow", c, b, c, mid, tip, tuft, radius, tone, notes), notes


def splat_field(uv: np.ndarray, value: np.ndarray, box: tuple, step: float, shape: tuple[int, int]) -> np.ndarray:
    """A smooth picture of a value known at scattered points."""
    p = (uv - box[:2]) / step - 0.5
    top, low = np.zeros(shape), np.zeros(shape)
    i, j = np.floor(p).astype(int).T
    f, g = (p - np.floor(p)).T
    for di, dj, w in ((0, 0, (1 - f) * (1 - g)), (1, 0, f * (1 - g)), (0, 1, (1 - f) * g), (1, 1, f * g)):
        ok = (i + di >= 0) & (i + di < shape[1]) & (j + dj >= 0) & (j + dj < shape[0])
        np.add.at(top, (j[ok] + dj, i[ok] + di), (w * value)[ok])
        np.add.at(low, (j[ok] + dj, i[ok] + di), w[ok])
    s = max(1.0, 1.1 * np.sqrt(np.prod(np.ptp(p, axis=0)) / len(p)))
    top, low = cv2.GaussianBlur(top, (0, 0), s), cv2.GaussianBlur(low, (0, 0), s)
    return np.where(low > 0.02 * low.max(), top / np.maximum(low, 1e-12), 0) * np.clip(low / (0.25 * np.median(low[low > 0.05 * low.max()])), 0, 1)


def brow_band(field: np.ndarray, uv: np.ndarray, pts: np.ndarray, s: np.ndarray, v: np.ndarray, box: tuple, step: float) -> callable:
    """Middle height and half thickness of this brow at each distance along it: the one unbroken dark band that runs its length."""
    from scipy.interpolate import griddata

    S, V = np.linspace(0, 1, 41), np.linspace(0, 1, 33)
    g = np.stack(np.meshgrid(S, V), -1).reshape(-1, 2)
    p = griddata(np.stack([s[pts], v[pts]], 1), (uv[pts] - box[:2]) / step - 0.5, g)
    out = np.isnan(p).any(1)
    p[out] = -9
    d = cv2.remap(cv2.GaussianBlur(field, (0, 0), 2.0).astype(np.float32), p.astype(np.float32).reshape(-1, 1, 2), None, cv2.INTER_LINEAR, borderValue=0).reshape(len(V), len(S)).astype(np.float64)
    d = cv2.GaussianBlur(d, (0, 0), 1.2)
    score, back = d[:, 0].copy(), np.zeros(d.shape, int)
    jump = 0.35 * d.max() * ((V[:, None] - V[None]) / 0.06) ** 2
    for i in range(1, len(S)):
        t = score[None] - jump
        back[:, i] = t.argmax(1)
        score = t.max(1) + d[:, i]
    path = [int(score.argmax())]
    for i in range(len(S) - 1, 0, -1):
        path.append(int(back[path[-1], i]))
    path = np.array(path[::-1])
    low, high = [], []
    for i, m in enumerate(path):
        dark = d[:, i] > 0.35 * max(d[m, i], 0.25 * d.max())
        a = b = m
        while a > 0 and dark[a - 1]:
            a -= 1
        while b < len(V) - 1 and dark[b + 1]:
            b += 1
        low.append(V[a]), high.append(V[b])
    even = lambda a: np.convolve(np.pad(np.median(np.lib.stride_tricks.sliding_window_view(np.pad(a, 2, mode="edge"), 5), axis=1), 2, mode="edge"), np.ones(5) / 5, "valid")
    low, high = even(np.array(low)), even(np.array(high))
    half = np.maximum(0.08, (high - low) / 2)
    # Towards the nose a brow gets no thicker; what makes it look so is the shaded side of the nose below it, or a frown line above.
    half = np.where(S < 0.24, np.minimum(half, 1.05 * np.interp(0.24, S, half)), half)
    near = np.clip(V[path], (low + high) / 2 - 0.05, (low + high) / 2 + 0.05)
    mid = np.where(S < 0.24, even(np.where(half < (high - low) / 2 - 1e-6, V[path], near)), (low + high) / 2)
    return lambda x: (np.interp(x, S, mid), np.interp(x, S, half))


def growth(shot: Portrait, look: dict, root: np.ndarray, n: np.ndarray, e1: np.ndarray, e2: np.ndarray, rs: np.ndarray, rv: np.ndarray, middle: callable, rng: np.random.Generator) -> np.ndarray:
    """Which way brow hairs lie: up at the inner end, then along; lower ones climb and upper ones fall to meet on the ridge."""
    mid, half = middle(rs)
    off = np.clip((rv - mid) / half, -1, 1)
    # Angles from the axis of the brow, averaged over the strokes seen in the first two portraits; both agree within 10 degrees.
    sway = np.interp(rs, [0.0, 0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 1], [68, 58, 42, 27, 20, 15, 9, 4, 2]) - off * np.interp(rs, [0, 0.3, 1], [6, 11, 9])
    a = np.radians(sway)[:, None]
    prior = unit(np.cos(a) * e1 + np.sin(a) * e2)
    # The portrait's own strokes, wherever they are clear, turned to run the way hair grows.
    p2, axes = look["to"](shot.project(root)), shot.turn
    turn, sure = shot.sample(np.dstack([np.cos(2 * look["turn"]), np.sin(2 * look["turn"])]), p2), shot.sample(look["sure"], p2)[:, 0]
    ang = 0.5 * np.arctan2(turn[:, 1], turn[:, 0])
    seen = np.stack([np.cos(ang), -np.sin(ang)], 1)
    seen *= np.sign((seen * (prior @ axes[:2].T)).sum(1, keepdims=True) + 1e-9)
    flat = seen[:, :1] * axes[0] + seen[:, 1:] * axes[1]
    flat = unit(flat - (flat * n).sum(1, keepdims=True) * n)
    # Strokes far from any way a brow can grow are wrinkles or noise.
    trust = ramp(0.3, 0.7, sure) * ramp(1.0, 2.2, shot.scale) * 0.9 * ramp(0.5, 0.85, (flat * prior).sum(1))
    way = unit(prior * (1 - trust[:, None]) + flat * trust[:, None])
    return unit(way + 0.17 * rng.normal(size=(len(way), 1)) * np.cross(n, way))


def splats(at_: np.ndarray, mass: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Cells and shares for points shared between their four nearest cells; points off the grid weigh nothing."""
    i, j = np.floor(at_[..., 0]).astype(int), np.floor(at_[..., 1]).astype(int)
    f, g = at_[..., 0] - i, at_[..., 1] - j
    cells, share = [], []
    for di, dj, w in ((0, 0, (1 - f) * (1 - g)), (1, 0, f * (1 - g)), (0, 1, (1 - f) * g), (1, 1, f * g)):
        a, b = i + di, j + dj
        ok = (a >= 0) & (a < shape[1]) & (b >= 0) & (b < shape[0])
        cells.append(np.where(ok, b * shape[1] + a, 0))
        share.append(np.where(ok, w * mass, 0))
    return np.concatenate(cells, 1), np.concatenate(share, 1)


def drawn_mass(at_: np.ndarray, mass: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    cells, share = splats(at_, mass, shape)
    return np.bincount(cells.ravel(), share.ravel(), shape[0] * shape[1]).reshape(shape)


def choose(at_: np.ndarray, mass: np.ndarray, target: np.ndarray, root: np.ndarray, sigma: float, rng: np.random.Generator, apart: float = 0.00032) -> np.ndarray:
    """Greedy pick of the hairs whose drawing best makes up `target`. Stops when one more would do more harm than good."""
    n = len(at_)
    cells, share = splats(at_, mass, target.shape)
    A = sparse.csr_matrix((share.ravel(), (np.repeat(np.arange(n), cells.shape[1]), cells.ravel())), shape=(n, target.size))
    both = sigma * np.sqrt(2)  # both the picture and the drawing are this soft
    d2 = ((at_[:, :, None] - at_[:, None]) ** 2).sum(-1)
    # Hair over what the portrait shows bare is worse than a brow a little too thin.
    bare = cv2.GaussianBlur(np.exp(-target / 0.12), (0, 0), 1.0) * 1.6
    spill = A @ bare.ravel()
    own = spill + (mass[:, :, None] * mass[:, None] * np.exp(-d2 / (2 * both**2))).sum((1, 2)) / (2 * np.pi * both**2)
    left = target.astype(np.float64).copy()
    near = cKDTree(root).query_ball_point(root, apart)
    free = np.ones(n, bool)
    taste = np.exp(0.10 * rng.normal(size=n))
    picked = []
    while True:
        soft = cv2.GaussianBlur(left, (0, 0), both, borderType=cv2.BORDER_CONSTANT)
        gain = np.where(free, 2 * taste * (A @ soft.ravel()) - own, -np.inf)
        # Several far apart at once: the best ones whose neighbourhoods do not touch.
        order = np.argsort(-gain)[:24]
        took = []
        for j in order:
            if gain[j] <= 0 or gain[j] < 0.7 * gain[order[0]]:
                break
            if free[j] and all(np.linalg.norm(root[j] - root[i]) > 0.012 for i in took):
                took.append(int(j))
                free[near[j]] = False
                left -= np.bincount(cells[j], share[j], target.size).reshape(target.shape)
        if not took:
            return np.array(picked)
        picked += took


def area_of(head: Head, quads: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = head.x[quads]
    a = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1)
    out = np.zeros(len(head.x))
    np.add.at(out, quads.ravel(), np.repeat(a / 4, 4))
    return out[pts]


def self_gradient(head: Head, quads: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Direction in which `f` grows along the skin, at every point."""
    tris = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    a, b, c = (head.x[tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    twice = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(twice, 1e-15)
    g = sum(f[tris[:, k], None] * np.cross(n, e) for k, e in enumerate((c - b, a - c, b - a))) / np.maximum(twice, 1e-15)
    out = np.zeros_like(head.x)
    for k in range(3):
        np.add.at(out, tris[:, k], g * twice)
    return unit(out)


def pull_together(root: np.ndarray, tip: np.ndarray, way: np.ndarray, size: float, rng: np.random.Generator) -> np.ndarray:
    """Tips drawn towards the middle of their tuft: hairs whose roots share a cell `size` across, longer along the hair than across it."""
    if not len(root):
        return tip.copy()
    count = max(1, int(len(root) / 7))
    seed = root[rng.choice(len(root), count, replace=False)]
    _, own = cKDTree(seed).query(root + 0.35 * (tip - root))
    total = np.bincount(own, minlength=count)
    mean = np.stack([np.bincount(own, tip[:, k], count) for k in range(3)], 1) / np.maximum(1, total)[:, None]
    return 0.15 * tip + 0.85 * mean[own]


# ------------------------------------------------------------------ lashes


def rings(quads: np.ndarray, loop: np.ndarray, outer: np.ndarray, count: int) -> list[np.ndarray]:
    """Rows of points stepping away from an ordered lid edge across the outer skin, one quad at a time."""
    a, b = quads, np.roll(quads, -1, 1)
    rows = np.repeat(np.arange(len(quads)), 4)
    where = {}
    for q, u, v in zip(rows.tolist(), a.ravel().tolist(), b.ravel().tolist()):
        where.setdefault((min(u, v), max(u, v)), []).append(q)
    out, used, edge = [np.asarray(loop)], set(), [int(v) for v in loop]
    for _ in range(count):
        nxt = [None] * len(edge)
        fresh = []
        for i in range(len(edge) - 1):
            u, v = edge[i], edge[i + 1]
            hits = [q for q in where.get((min(u, v), max(u, v)), []) if q not in used and outer[quads[q]].all()]
            if not hits:
                continue
            q = quads[hits[0]].tolist()
            fresh.append(hits[0])
            j = q.index(u)
            before, after = q[j - 1], q[(j + 1) % 4]
            far_u = before if after == v else after
            far_v = next(w for w in q if w not in (u, v, far_u))
            nxt[i], nxt[i + 1] = (far_u if nxt[i] is None else nxt[i]), far_v
        used.update(fresh)
        for i in range(len(nxt)):  # a missing step at the corners stays where it was
            if nxt[i] is None:
                nxt[i] = edge[i]
        edge = nxt
        out.append(np.array(edge))
    return out


def lash_evidence(head: Head, shot: Portrait, upper: np.ndarray, away: np.ndarray) -> dict:
    """How far dark strokes reach from the lid edge in the portrait, along the lid, and how strong they are."""
    s = np.linspace(0.08, 0.95, 60)
    base = at(head.x[upper], s)
    uv = shot.project(base)
    way = shot.project(base + 0.004 * away) - uv
    way = way / np.maximum(1e-9, np.linalg.norm(way, axis=1, keepdims=True))
    along_lid = unit(np.gradient(uv, axis=0))
    side = np.stack([-along_lid[:, 1], along_lid[:, 0]], 1)
    side *= np.sign((side * way).sum(1, keepdims=True) + 1e-9)
    log = np.log(np.clip(shot.image, 2e-3, 1)) @ LUMA
    steps = np.arange(-0.5, 9.0, 0.2)
    fine = np.linspace(0.08, 0.95, 60 * 12)
    P = np.stack([np.interp(fine, s, uv[:, k]) for k in (0, 1)], 1)
    N = np.stack([np.interp(fine, s, side[:, k]) for k in (0, 1)], 1)
    grid = P[:, None] + N[:, None] * (steps * shot.scale)[None, :, None]
    band = shot.sample(log, grid.reshape(-1, 2)).reshape(len(fine), len(steps))
    # Strokes run away from the lid: remove what changes slowly along it, keep what is dark and narrow.
    per_mm = len(fine) / (np.linalg.norm(np.diff(uv, axis=0), axis=1).sum() / shot.scale)
    slow = cv2.GaussianBlur(band.T, (0, 0), sigmaX=0.9 * per_mm, sigmaY=1e-6).T
    narrow = np.maximum(0, slow - band)
    energy = cv2.GaussianBlur(narrow.T, (0, 0), sigmaX=1.5 * per_mm, sigmaY=1e-6).T
    return {"s": fine, "steps": steps, "energy": energy, "band": band}


def lashes(head: Head, shot: Portrait, who: dict, brow: np.ndarray, rng: np.random.Generator) -> tuple[Short, dict]:
    skin, parts, notes = head.skin, [], {}
    outer = skin.groups["skin_exterior"] > 0.5
    x0 = head.x[: len(skin.index)]
    female = who["frame"] == "female"
    for side in ("left", "right"):
        centre, _ = head.eyes[side]
        up, low = lid_edges(skin, x0, centre, side)
        lateral = np.array([1.0 if side == "left" else -1.0, 0, 0])
        strokes = {}
        for upper, loop in ((True, up), (False, low)):
            ring = rings(skin.quads, loop, outer, 7)
            # Lashes leave the skin just past the front corner of the lid edge, in two or three uneven rows.
            line = [x0[r] for r in ring]
            n = {True: 118 if female else 92, False: 62 if female else 48}[upper]
            s = np.sort(np.clip((np.arange(n) + 0.5 + rng.uniform(-0.7, 0.7, n)) / n, 0, 1))
            s = (0.13 if upper else 0.20) + (0.965 - (0.13 if upper else 0.20)) * s
            row = (2.3 if upper else 2.0) + rng.choice([0.0, 0.7, 1.3], n, p=[0.5, 0.35, 0.15]) + rng.uniform(-0.15, 0.15, n)
            lo = np.floor(row).astype(int)
            pts = np.stack([at(l, s) for l in line])
            root = pts[lo, np.arange(n)] * (1 - (row - lo))[:, None] + pts[lo + 1, np.arange(n)] * (row - lo)[:, None]
            region = np.zeros(len(head.x), bool)
            region[np.asarray(head.up @ np.isin(np.arange(len(skin.index)), np.concatenate(ring[1:])).astype(float)) > 0.24] = True
            patch = head.patch(region & ~(np.asarray(head.up @ (~outer).astype(float)) > 0.01))
            t, b, _ = patch.nearest(root)
            root, _ = patch.at(t, b)
            # The plate of the lid turns the lash: a triangle from a little inward to a little outward along the lid, and up it.
            k = np.clip(np.searchsorted(along(x0[loop]), s), 2, len(loop) - 3)
            frame = np.stack([ring[2][k - 2], ring[2][k + 2], ring[6][k]], 1)
            strokes[upper] = dict(s=s, root=root, corner=patch.tris[t], bary=b, frame=frame, loop=loop, ring=ring)
        # What the portrait shows of the upper lashes.
        away = np.array([0, 0.8, 0.6])
        ev = lash_evidence(head, shot, up, np.tile(away, (60, 1)))
        middle = (ev["s"] > 0.25) & (ev["s"] < 0.85)
        profile = ev["energy"][middle].mean(0)
        floor = np.percentile(profile[ev["steps"] > 6.5], 50)
        rest = np.maximum(0, profile - floor)
        strength = float(rest[(ev["steps"] > 0.6) & (ev["steps"] < 4)].mean())
        reach = float(ev["steps"][np.flatnonzero(rest > 0.22 * rest[(ev["steps"] > 0.4)].max())[-1]]) if strength > 0.01 else 0.0
        notes[side] = {"stroke_strength": round(strength, 3), "strokes_reach_mm": round(reach, 1)}
        strokes["seen"] = (strength, reach)
        for upper in (True, False):
            q = strokes[upper]
            n = len(q["s"])
            seen = np.clip((strength - 0.012) / 0.06, 0, 1)  # none visible to clearly drawn
            # Published averages: upper 8 to 12 mm, lower 6 to 8 mm along the hair, 60 to 80 micrometres thick.
            long = (8.3 + 2.0 * seen if upper else 5.4 + 1.2 * seen) * (1.0 if female else 0.92)
            bow = np.clip((q["s"] - 0.5) * 2, -1, 1)  # -1 at the nose, 1 at the temple
            L = long * (1 + 0.10 * bow) * (1 - 0.40 * np.clip(-bow - 0.35, 0, 1)) * rng.uniform(0.78, 1.08, n)
            young = rng.random(n) < 0.16
            L = np.where(young, L * rng.uniform(0.45, 0.75, n), L)
            if upper:
                # Toward the temple lashes set out level; hanging first is what the ones in the middle do.
                a0 = np.radians((-14 + 10 * seen) * (1 - 0.8 * np.clip(bow, 0, 1)) + 7 * rng.normal(size=n))
                # Bend the lash until it reaches as far up the picture as the strokes do.
                want = np.clip((reach + 0.6) / long, 0.25, 0.62) if seen > 0.3 else 0.30
                a1 = np.arcsin(np.clip(2 * want - np.sin(np.radians(-14 + 10 * seen)), 0.35, 0.96)) + np.radians(8 * rng.normal(size=n))
            else:
                a0 = np.radians(-40 + 9 * rng.normal(size=n))
                a1 = np.radians(-22 + 13 * rng.normal(size=n))
            out_xz = unit((q["root"] - centre) * [1, 0, 1])
            fan = 0.45 * bow + 0.06 + (0.13 if upper else 0.18) * rng.normal(size=n)
            ahead = unit(0.55 * out_xz + 0.45 * np.array([0, 0, 1.0]) + fan[:, None] * lateral)
            d0 = np.cos(a0)[:, None] * ahead + np.sin(a0)[:, None] * np.array([0, 1.0, 0])
            d1 = np.cos(a1)[:, None] * ahead + np.sin(a1)[:, None] * np.array([0, 1.0, 0])
            L_ = L * 1e-3
            mid = q["root"] + 0.5 * L_[:, None] * d0
            tip = mid + 0.55 * L_[:, None] * d1 + (0.10 * L_ * rng.normal(size=n))[:, None] * lateral
            tip, tuft = neighbours_meet(q["s"], tip, rng)
            F = triangle_frame(head.x[q["frame"]])
            local = lambda p: np.einsum("nij,nj->ni", F, p - q["root"])
            width = (0.068 if upper else 0.056) * (1.0 + 0.10 * seen) * rng.uniform(0.82, 1.18, n) * np.where(young, 0.72, 1.0)
            parts.append((q["corner"], q["bary"], q["frame"], local(mid), local(tip), local(tuft), 0.5e-3 * width))
            notes[side]["upper" if upper else "lower"] = {"hairs": n, "length_mm": round(float(long), 1)}
    strength = float(np.mean([notes[s]["stroke_strength"] for s in ("left", "right")]))
    # Lashes are darker than brows on everyone; clearly drawn strokes mean darker still.
    dark = np.clip((strength - 0.012) / 0.06, 0, 1)
    sigma = np.minimum(brow * (1.6 + 1.4 * dark) + (2.2 * dark + 0.1) * EU, 8)
    notes["absorbs"] = sigma.round(2).tolist()
    c, b, fr, mid, tip, tuft, radius = (np.concatenate([p[i] for p in parts]) for i in range(7))
    tone = sigma * np.exp(0.2 * rng.normal(size=(len(c), 1)))
    return Short("lash", c, b, fr, mid, tip, tuft, radius, tone, notes), notes


def neighbours_meet(s: np.ndarray, tip: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Lashes lean together: most dry tips pair up loosely, wet ones gather four to seven at a time."""
    out = []
    for most, share, pull in ((4, 0.72, (0.35, 0.85)), (7, 0.96, (0.80, 0.97))):
        p, i = tip.copy(), 0
        while i < len(s):
            n = rng.integers(2, most + 1) if rng.random() < share else 1
            j = min(len(s), i + int(n))
            aim = tip[i + rng.integers(0, j - i)] if j > i + 1 else tip[i]
            k = rng.uniform(*pull)
            p[i:j] = tip[i:j] * (1 - k) + aim * k
            i = j
        out.append(p)
    return out[0], out[1]


# ------------------------------------------------------------------ down


def down(head: Head, who: dict, rng: np.random.Generator, count: int = 26000) -> Short:
    """The pale, fine hair of a bare face: two to three hundredths of a millimetre thick, 1 to 2 mm long, lying nearly flat, down and outward."""
    x, g = head.x, head.groups
    keep = (g["head"] > 0.5) & (g["skin_exterior"] > 0.999) & (g["eye_sockets"] < 0.001) & (g["mouth_sock"] < 0.001)
    for k in ("upper_lip", "lower_lip"):
        keep &= g[k] < 0.05
    chin, brow = x[g["chin_region"] > 0.5][:, 1].min(), x[g["left_brow_region"] > 0.5][:, 1].max()
    ear = x[g["ears"] > 0.5]
    front = ear[:, 2].min()
    keep &= (x[:, 1] > chin - 0.03) & (x[:, 2] > front - 0.005)
    patch = head.patch(keep)
    # Down is denser on the cheeks, upper lip and jaw, thin on the nose and by the eyes.
    d = np.ones(len(x))
    d *= 1 - 0.85 * np.clip(g["nose_region"], 0, 1)
    d *= 1 - 0.6 * np.clip(g["left_orbital_region"] + g["right_orbital_region"], 0, 1)
    d *= 1 + 0.4 * np.clip(g["upper_lip_region"], 0, 1)
    d *= 1 - 0.5 * np.clip(g["forehead_region"], 0, 1)
    d *= ramp(brow + 0.055, brow + 0.035, x[:, 1])
    # Where the face turns sharply, as along the jaw, all of it would be seen edge on in one row: there it is sparse.
    e = np.concatenate([patch.tris[:, [0, 1]], patch.tris[:, [1, 2]], patch.tris[:, [2, 0]]])
    turn = np.linalg.norm(head.n[e[:, 0]] - head.n[e[:, 1]], axis=1) / np.maximum(1e-5, np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1))
    k = np.unique(patch.tris)
    bend, count_ = np.zeros(len(x)), np.zeros(len(x))
    np.add.at(bend, e.ravel(), np.repeat(turn, 2))
    np.add.at(count_, e.ravel(), 1)
    bend[k] /= count_[k]
    near = cKDTree(x[k]).query_ball_point(x[k], 0.004)
    d[k] *= 1 - 0.85 * ramp(22, 60, np.array([bend[k[j]].mean() for j in near]))
    density = d * count / max(1e-9, (patch.area * d[patch.tris].mean(1)).sum())
    t, b = patch.scatter(density, rng, 0.3)
    root, n = patch.at(t, b)
    c = patch.tris[t]
    flow = np.stack([0.75 * np.sign(root[:, 0]) * ramp(0.004, 0.03, abs(root[:, 0])), -0.9 * np.ones(len(root)), -0.45 * ramp(0.02, 0.05, abs(root[:, 0]))], 1)
    way = unit(flow - (flow * n).sum(1, keepdims=True) * n)
    way = unit(way + 0.35 * rng.normal(size=(len(way), 1)) * np.cross(n, way))
    ears = (b * g["ears"][c]).sum(1) > 0.5
    long = rng.uniform(0.7, 2.0, len(t)) * 1e-3 * np.where(ears, 1.1, 1.0)
    rise = np.radians(rng.uniform(5, 16, len(t)))
    mid = root + 0.5 * long[:, None] * (np.cos(rise)[:, None] * way + np.sin(rise)[:, None] * n)
    tip = mid + 0.5 * long[:, None] * (np.cos(0.4 * rise)[:, None] * way + np.sin(0.4 * rise)[:, None] * n)
    F = triangle_frame(x[c])
    local = lambda p: np.einsum("nij,nj->ni", F, p - root)
    flat = root + 0.92 * long[:, None] * way + 0.00005 * n
    radius = rng.uniform(0.010, 0.015, len(t)) * 1e-3
    return Short("down", c, b, c, local(mid), local(tip), local(flat), radius, np.tile(0.06 * EU + 0.05 * PHEO, (len(t), 1)), {"hairs": len(t)})
