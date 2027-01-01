"""Lips that roll in: pressed lips, a laugh held back, fear, a swallow.

    python -m thrum_pipeline.sculpt.joint.lips_in workspace/joint/<ws> --tag <tag> --name <id>

In a photograph of pressed lips the red is gone, but for a thin line. The head model cannot do that: its movements are straight lines learnt from faces whose
lips stay outside, and at full strength they take off a tenth of the red. Here the red is folded in by the lips' own shape, which needs no pictures: every head
has its lips in 29 columns of five points, from the edge of the red to the inner rim. The edge goes to the line where the lips meet, the red straight back
behind it, and the skin around is stretched after it like a thin sheet and loses the hollow that the lips had left.

`expressions build` does this for every character. The page (web/lab/face.js) adds it in the measure in which `LipsIn` is in the face.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .expression_library import Places, movements
from .form import shown

LEFT_MM = 0.35  # of each lip's red that stays in sight
OVER_MM = 1.0  # how far the colour of the lips goes past the edge that the head model gives them
STRETCH = 1.3  # of the skin right beside the pressed line
RIDGE_MM = 1.0  # how far the skin beside the line stands out in front of the place where the lips met
EDGE_MM = 1.1  # and how far the edge of the red lies behind that skin
SUNK = 0.3  # of the way back that the head model takes the mouth
PACKED = 0.75  # the red takes less room inside than it did outside
SMOOTH_MM = 3.0  # below this length the skin bends, above it stretches
DARK = (0.12, 0.55, 1.0)  # how much less light (natural logarithm) the pressed line leaves: first row of skin, edge of the red, all behind it


def rings(quads: np.ndarray, count: int) -> list[list[int]]:
    """The neighbours of each point in order around it."""
    after: list[dict] = [{} for _ in range(count)]
    for q in quads.tolist():
        for k in range(4):
            after[q[k]][q[(k + 1) % 4]] = q[(k + 3) % 4]
    out = []
    for v, step in enumerate(after):
        start = next((k for k in step if k not in step.values()), next(iter(step), v))
        ring, at = [], start
        while at is not None and at not in ring:
            ring.append(at)
            at = step.get(at)
        out.append(ring)
    return out


def columns(skin, base: np.ndarray, ring: list[list[int]], lip: str) -> np.ndarray:
    """One lip's red as (columns, 5) points, from its edge to its inner rim, right to left."""
    red = skin.groups[lip] > 0.5
    all_red = (skin.groups["upper_lip"] > 0.5) | (skin.groups["lower_lip"] > 0.5)
    out = []
    for v in np.flatnonzero(red):
        outside = [n for n in ring[v] if not all_red[n] and not skin.cavity[n]]
        if not outside:
            continue
        col, back = [v], outside[0]
        while len(col) < 5:
            r = ring[col[-1]]
            nxt = r[(r.index(back) + 2) % 4]
            back = col[-1]
            col.append(nxt)
        out.append(col)
    out = np.array(out)
    if not red[out].all() or len(np.unique(out)) != red.sum():
        raise ValueError(f"{lip} is not made of columns of five points")
    return out[np.argsort(base[out[:, 0], 0])]


def sheet(x: np.ndarray, quads: np.ndarray) -> tuple[sp.csr_matrix, np.ndarray]:
    """The skin as a thin sheet: its stiffness (cotangents) and the area of each point, mm."""
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]], quads[:, [1, 2, 3]], quads[:, [1, 3, 0]]])
    n, rows, cols, vals, area = len(x), [], [], [], np.zeros(len(x))
    cross = np.linalg.norm(np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), axis=1)
    for k in range(3):
        a, b, c = tri[:, k], tri[:, (k + 1) % 3], tri[:, (k + 2) % 3]
        cot = np.clip(((x[a] - x[c]) * (x[b] - x[c])).sum(1) / np.maximum(cross, 1e-9), 0.02, 20) / 4  # each quad is cut both ways, hence half of a half
        rows += [a, b]
        cols += [b, a]
        vals += [-cot, -cot]
        np.add.at(area, a, cross / 12)
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), (n, n))
    return (W - sp.diags(np.asarray(W.sum(1)).ravel())).tocsr(), np.maximum(area, 1e-4)


def outwards(ring: list[list[int]], col: np.ndarray, x: np.ndarray, most: float) -> list[int]:
    """On from the edge of the red over the skin, straight ahead, as far as `most` mm."""
    path, back, far = [int(col[0])], int(col[1]), 0.0
    while far < most and len(ring[path[-1]]) == 4 and back in ring[path[-1]]:
        r = ring[path[-1]]
        nxt = r[(r.index(back) + 2) % 4]
        far += np.linalg.norm(x[nxt] - x[path[-1]])
        back = path[-1]
        path.append(nxt)
    return path


def roll(skin, x0: np.ndarray, own: np.ndarray, log=print) -> dict:
    """What `LipsIn` lacks: how far each skin point still has to go, mm, for the upper lip and for the lower one, with what light that costs, and how high
    each lip's red stands before. `x0`: the resting skin, mm. `own`: what the head model's own `LipsIn` does to it."""
    x, n = x0 + own, len(x0)
    ring, base = rings(skin.quads, n), Places.find(skin).mean[skin.index]
    cols = {k: columns(skin, base, ring, f"{k}_lip") for k in ("upper", "lower")}
    meet = {k: x[c[:, 3]].copy() for k, c in cols.items()}  # the second last row is where they touch
    # The head model pulls the whole mouth 3 to 4 mm back as well, too close to the teeth for skin with folded lips behind it.
    for k, c in cols.items():
        meet[k][:, 2] -= (1 - SUNK) * own[c[:, 3], 2]
    line = lambda at: np.mean([np.stack([np.interp(at, m[:, 0], m[:, a]) for a in (1, 2)], 1) for m in meet.values()], 0)
    want, fixed = np.zeros((n, 2)), np.zeros(n, bool)  # up and forward
    high, dark, give = {}, np.zeros(n), {}
    C, area = sheet(x, skin.quads)
    for k, s in (("upper", 1.0), ("lower", -1.0)):
        c = cols[k]
        mid = len(c) // 2
        inwards = OVER_MM + np.c_[np.zeros(len(c)), np.cumsum(np.linalg.norm(np.diff(x[c], axis=1), axis=2), 1)]  # along the red from where its colour ends
        tall = np.abs(x[c[:, 0], 1] - line(x[c[:, 0], 0])[:, 0])
        high[k] = float(np.mean((s * (x[c[:, 0], 1] - x[c[:, 3], 1]))[mid - 6 : mid + 7]))
        soft = np.clip(tall / 3.0, 0, 1)  # towards the corners there is less and less to fold
        for row in range(5):
            v, q = c[:, row], inwards[:, row] * np.where(row, 1, soft)
            at = line(x[v, 0])
            want[v, 0] = at[:, 0] + s * np.minimum(tall, LEFT_MM * np.exp(-q) + 0.04) - x[v, 1]
            want[v, 1] = at[:, 1] + soft * (RIDGE_MM - EDGE_MM) - PACKED * q - x[v, 2]
            fixed[v] = True
        # The first row of skin comes to stand beside the line, in front of the edge, so that the skin turns into the line.
        first = np.array([outwards(ring, col, x, 0.1)[-1] for col in c])
        at, near = line(x[first, 0]), np.linalg.norm(x[first] - x[c[:, 0]], axis=1)
        full = soft > 0.99
        want[first[full], 0] = (at[:, 0] + s * (LEFT_MM + STRETCH * np.maximum(near - OVER_MM, 0.3)) - x[first, 1])[full]
        want[first[full], 1] = (at[:, 1] + RIDGE_MM - x[first, 2])[full]
        fixed[first[full]] = True
        dark[first] = DARK[0] * soft
        dark[c[:, 0]] = DARK[1] * np.clip(0.35 + soft, 0, 1)
        dark[c[:, 1:]] = DARK[2] * np.clip(0.35 + soft, 0, 1)[:, None]
        # How far the skin gives: up to the foot of the nose, down to where the chin stands out.
        middle = x[outwards(ring, c[mid], x, 26.0)]
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
        if k == "upper":
            steep = np.gradient(middle[:, 2], u) > 0.55
            far = next((u[i] for i in range(3, len(u)) if steep[i] and u[i] > 5), 13.0)
        else:
            hollow = 2 + int(np.argmin(middle[2:, 2]))
            far = u[hollow + int(np.argmax(middle[hollow:, 2]))]
        give[k] = float(np.clip(far, 8, 22))
    # Which lip a point goes with. Beyond the corners it is a bit of both.
    corner = np.array([np.mean([base[cols[k][e, 0]] for k in cols], 0) for e in (0, -1)]) * 1e3
    b = base * 1e3
    seam = np.interp(b[:, 0], *np.mean([b[c[:, 4]][:, :2] for c in cols.values()], 0).T)
    past = np.clip((np.abs(b[:, 0]) - np.abs(corner[:, 0]).mean() + 2) / 2, 0, 1)
    up = np.where(past > 0, np.clip(0.5 + (b[:, 1] - seam) / 8, 0, 1) * past + (b[:, 1] > seam) * (1 - past), b[:, 1] > seam)
    up[cols["upper"].ravel()], up[cols["lower"].ravel()] = 1, 0
    # Everything else follows. Sideways nothing moves.
    bag, reach = skin.cavity, give["upper"] * up + give["lower"] * (1 - up)
    far, deep = (cKDTree(x[np.concatenate([c[:, r] for c in cols.values()])]).query(x)[0] for r in (0, 4))
    free = np.flatnonzero(np.where(bag, deep < 12, far < reach + 4) & ~fixed)
    held = np.flatnonzero(fixed)
    spring = area * np.where(bag, np.clip((deep - 5) / 5, 0, 1) ** 2, np.clip((far - (reach - 3)) / 4, 0, 1) ** 2) * 2.0
    bends = lambda w: C.T @ sp.diags(w / area) @ C * SMOOTH_MM**2
    # In and out, the skin by the lips ends up plain: how much it is bent afterwards counts there, not how much it is bent by.
    plain = np.where(bag, 0, np.clip(1.25 - far / reach, 0, 1))
    flat = bends(plain)
    d = np.zeros((n, 3))
    d[held, 1:] = want[held]
    E = (C + bends(np.ones(n)) + sp.diags(spring)).tocsr()
    d[free, 1] = splu(E[free][:, free].tocsc()).solve(-(E[free][:, held] @ d[held, 1]))
    G = (0.1 * C + bends(1 - plain) + flat + sp.diags(spring)).tocsr()
    d[free, 2] = splu(G[free][:, free].tocsc()).solve((-(G[:, held] @ d[held, 2]) - flat @ x[:, 2])[free])
    log(f"[lips] red of {high['upper']:.1f} and {high['lower']:.1f} mm folds in; the skin gives as far as {give['upper']:.0f} mm above and {give['lower']:.0f} mm below", flush=True)
    part = {"upper": up, "lower": 1 - up}
    return {"move": {k: d * w[:, None] for k, w in part.items()}, "dark": {k: dark * w for k, w in part.items()}, "high": high, "columns": cols}


def build(ws: Path, tag: str, name: str, log=print) -> dict:
    """Add the fold to a character's face file."""
    from .detail import Fine
    from .expressions import HOME, KEEP, body_vertices
    from .folds import add
    from .model import Skin

    t = time.monotonic()
    skin = Skin()
    up, _, src = body_vertices(skin, Fine(skin))
    x0 = np.load(shown(ws / tag))[: len(skin.index)].astype(np.float64) * 1e3
    basis = skin.adapter.expression_basis[:, skin.index].astype(np.float64)
    numbers = movements(Places.find(skin))["LipsIn"]
    done = roll(skin, x0, np.tensordot(numbers, basis, 1) * 1e3, log)
    space, base = json.loads((HOME / "space.json").read_text()), HOME / name / "face"
    q = space["arrays"]["face"]
    face = np.frombuffer((HOME / "space.bin").read_bytes(), q["type"], int(np.prod(q["shape"])), q["at"])
    onto = up[src[face]]
    move = np.stack([onto @ done["move"][k] for k in ("upper", "lower")])
    dark = np.stack([onto @ done["dark"][k] for k in ("upper", "lower")])
    # How the height of each lip's red follows Google's numbers: a smile has thinned it already, and then there is less to fold.
    of = lambda c: basis[KEEP][:, c[len(c) // 2 - 6 : len(c) // 2 + 7, 0], 1].mean(1) - basis[KEEP][:, c[len(c) // 2 - 6 : len(c) // 2 + 7, 3], 1].mean(1)
    rows = np.stack([s * of(done["columns"][k]) * 1e3 for k, s in (("upper", 1), ("lower", -1))])
    about = json.loads(base.with_suffix(".json").read_text())
    about["roll"] = {"red_mm": [[round(float(done["high"][k] - r @ numbers[KEEP]), 3), round(done["high"][k], 3)] for k, r in zip(("upper", "lower"), rows)]}  # at rest, and with the model's own LipsIn
    add(base, about, {"roll": np.rint(move * 1e3).astype(np.int16), "roll_dark": np.rint(127 * np.clip(dark, 0, 1)).astype(np.uint8), "roll_red": rows.astype(np.float32)})
    log(f"[lips] {name}: up to {np.linalg.norm(move, axis=2).max():.1f} mm on top of the head model's own, {time.monotonic() - t:.0f}s")
    return about


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--name", required=True, help="The character's id in the viewer")
    a = ap.parse_args()
    build(a.workspace, a.tag, a.name)
