"""The photograph a character starts from, laid onto the finished sculpt: which colour each part of the skin has beside the face, and its blotches.

    python -m thrum_pipeline.sculpt.joint.skin_origin workspace/joint/ciara2 --tag v7 --fit master --out workspace/studies/skin/origin_ciara.npz

The ten views of a turnaround were made one by one, so their colours drift from part to part, and they are smooth. The origin photograph shows
face, neck, arms and legs of one person in one light. `match.py` stands the sculpt in it; this reads its colours through that pose, takes the
light out, and says for every place it shows how the skin differs from the ten views. `skin.py bake --origin` uses it.

Nothing is read where clothes, hair or the base underwear are, nor close to their edges.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Parts of the body that may differ in colour as a whole, by the joints that move them. The face is what the others are compared with.
PARTS = {"face": ("head", "jaw"), "neck": ("neck",), "chest": ("spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder"), "upper arm": ("left_arm", "right_arm"),
         "forearm": ("left_elbow", "right_elbow"), "hand": ("left_hand", "right_hand"), "thigh": ("left_leg", "right_leg"), "shin": ("left_knee", "right_knee"),
         "foot": ("left_foot", "right_foot", "left_toe_base", "right_toe_base")}


def joint_shares(skin) -> np.ndarray:
    """How much each body point belongs to each of the parts, in the order of PARTS."""
    idx, w, names = skin.lbs_idx.numpy(), skin.lbs_w.numpy(), skin.names
    out = np.zeros((len(idx), len(PARTS)))
    for i, joints in enumerate(PARTS.values()):
        mine = {k for k, n in enumerate(names) if n in joints or any(n.startswith(j + "_twist") for j in joints)}
        if "left_hand" in joints:
            mine |= {k for k, n in enumerate(names) if "_hand_" in n}
        out[:, i] = (w * np.isin(idx, list(mine))).sum(1)
    out[:, 0] += np.clip(1 - out.sum(1), 0, 1) * (np.asarray(skin.groups["head"]) > 0.5)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-6)


def stand(skin, fine, x: np.ndarray, folder: Path) -> SimpleNamespace:
    """The sculpt in the pose and camera that `match.py` found: where each point lies in the picture, and how far it can be believed."""
    import cv2
    from PIL import Image

    from ..sparse_multires import compute_vertex_normals
    from .detail import _sample, pose_fine
    from .fit import State, through_lens
    from .model import raster

    c = json.loads((folder / "camera.json").read_text())
    r, u, t = (np.array(c[k], np.float64) for k in ("right", "up", "toward"))
    ppm, (cx, cy), (w, h) = c["pixels_per_metre"], c["centre"], c["size"]
    y = pose_fine(skin, fine, State.load(folder / "pose.npz"), x, 0)
    n = compute_vertex_normals(y, fine.tris)
    y = through_lens(y, (r, u, t, ppm, cx, cy), SimpleNamespace(middle=(w / 2, h / 2)), c["lens"])
    # The depth picture is three times as fine as the match: at 0.74 pixels a millimetre the sides of a nose fall so fast that they count as a step.
    cam, (_, z) = raster(y, fine.tris, r, u, t, 3 * ppm, 3 * cx, 3 * cy, 3 * w, 3 * h)
    near, zc = cam.project(y)
    px, facing = near / 3, n @ t
    zb = _sample(cv2.erode(z, np.ones((3, 3), np.uint8)), near)[:, 0]
    seen = (facing > 0.2) & (zc < zb + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2))
    step = _sample(cv2.GaussianBlur((cv2.dilate(z, np.ones((5, 5), np.uint8)) - cv2.erode(z, np.ones((5, 5), np.uint8)) > 0.014).astype(np.float32), (0, 0), 1.5), near)[:, 0]
    skin_px = cv2.resize(np.asarray(Image.open(folder / "skin.png").convert("L")), (w, h), interpolation=cv2.INTER_AREA)
    rim = _sample(cv2.distanceTransform((skin_px > 200).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32), px)[:, 0] * 1000 / ppm
    trust = np.where(seen, np.clip((facing - 0.2) / 0.5, 0, 1) * np.clip((rim - 4) / 6, 0, 1) * np.clip(1 - 2 * step, 0, 1), 0)
    return SimpleNamespace(picture=c["picture"], spot=(px + 0.5) / h, trust=trust, normal=n @ np.stack([r, u, t], 1), mm=1000 / ppm * h, y=y, n=n)


def known_all(ws: Path, tag: str, size: int) -> np.ndarray:
    """The ten views' colours, smooth, as a picture in the layout."""
    import cv2
    from PIL import Image

    small = cv2.resize(np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB")), (size, size), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small.astype(np.float32), (0, 0), 3.0)


def sharper(big: np.ndarray, name: str, second: Path) -> tuple[np.ndarray, list[str]]:
    """The photograph with the parts of it that were drawn a second time, large and sharp, put in their places: their blotches, not their tint, and
    without the freckles, which are laid on by themselves (marks.py)."""
    import cv2
    from PIL import Image

    from .skin import as_in, marks_in, without_marks

    root, out, done = second.parents[3], big.astype(np.float32).copy(), []
    for part, e in json.loads(second.read_text())["parts"].items():
        if not name.endswith(e["from"]):
            continue
        im = np.asarray(Image.open(root / e["file"]).convert("RGB"))
        if (marks := root / e["file"].replace(".png", "_pigment.png")).exists():
            im = without_marks(im, marks_in(im, marks, e["px_per_mm"])[0])
        im = as_in(im, big.astype(np.uint8), e["box"], 1 / e["px_per_mm"])
        l, t, r, b = (round(v) for v in e["box"])
        im = cv2.resize(im, (r - l, b - t), interpolation=cv2.INTER_AREA).astype(np.float32)
        edge = np.minimum.outer(np.minimum(np.arange(b - t), np.arange(b - t)[::-1]), np.full(r - l, 1 << 20))
        edge = np.clip(np.minimum(edge, np.minimum(np.arange(r - l), np.arange(r - l)[::-1])[None]) / 12.0, 0, 1)[..., None]
        out[t:b, l:r] = out[t:b, l:r] * (1 - edge) + im * edge
        done.append(part)
    return out, done


SIZES = (0.02, 0.1, 0.25, 0.5, 1.0, 2.0, 1e9)  # freckles sorted by the light they take times the skin they cover, in mm2
SOFT_MM = 0.15  # spread of a freckle's edge
TAKES_RED = 0.27  # light a freckle takes from red where it takes 1 from blue, in log units


def blobs(lost: np.ndarray, mm: float, least: float = 0.05) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which freckle each pixel belongs to (0: none), where those pixels are, and how large and dark each freckle is, as light lost times mm2."""
    import cv2

    count, which = cv2.connectedComponents((lost > least).astype(np.uint8), connectivity=8)
    at = np.flatnonzero(which.ravel())
    return which, at, np.bincount(which.ravel()[at], lost.ravel()[at], count) * mm**2


def fainter(lost: np.ndarray, which: np.ndarray, at: np.ndarray, strength: np.ndarray, rest: float) -> np.ndarray:
    """Every freckle, with its soft edge, as many times as strong as `strength` says; what is too pale to belong to one, `rest` times."""
    import cv2

    s = np.zeros(lost.shape, np.float32)
    s.ravel()[at] = np.maximum(strength, 1e-4)[which.ravel()[at]]
    s = np.where(which > 0, s, cv2.dilate(s, np.ones((5, 5), np.uint8)))
    return lost * np.where(s > 0, s, np.float32(rest))


def by_size(mass: np.ndarray, table: np.ndarray, luck: bool = False) -> np.ndarray:
    """The strength that freckles of this size have, on average or, with `luck`, each one its own from as wide a spread as they have where one can see it.
    table: rows of size, average, and the strengths that a tenth, three, five, seven and nine tenths of them stay below."""
    at = np.log(np.maximum(mass, 1e-3))
    col = lambda i: np.interp(at, np.log(table[:, 0]), table[:, i])
    if not luck:
        return col(1).astype(np.float32)
    u = np.random.default_rng(5).random(len(mass)) * 10  # tenths
    j = np.clip(((u - 1) / 2).astype(int), 0, 3)
    five = np.stack([col(i) for i in range(2, 7)])
    lo, hi = np.take_along_axis(five, j[None], 0)[0], np.take_along_axis(five, j[None] + 1, 0)[0]
    return np.clip(lo + (hi - lo) * ((u - 1) / 2 - j), 0, 1.2).astype(np.float32)


def as_in_first(lost: np.ndarray, first: np.ndarray, box: list[float], on: np.ndarray | None, px_per_mm: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """A photograph that is drawn again, larger and sharper, comes back with its freckles turned up and with pale ones that nobody could see before. So how
    strong each of them is, is asked of the photograph itself: how much bluer than the skin around it is that place there, against what the sharp drawing
    would show at the same size and softness? The answer for one freckle is as good as the photograph is fine; the smaller it is, the more it goes by what
    freckles of its size have on average. `lost`: light the freckles take from blue in the sharp picture. Returns it at the photograph's strength, the
    strength by size, that of all freckles together, and what the clearest of them take from red, green and blue there."""
    import cv2

    from .skin import to_linear

    l, t, r, b = box
    w, h = round(r - l), round(b - t)
    k = lost.shape[1] / (r - l)
    mm = k / px_per_mm  # a pixel of the photograph
    crop = cv2.warpAffine(first, np.float32([[1, 0, l], [0, 1, t]]), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    skin = np.ones((h, w), np.float32) if on is None else cv2.resize(on, (w, h), interpolation=cv2.INTER_AREA)
    lit = np.log(np.maximum(to_linear(crop), 2e-3)).astype(np.float32)
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / mm)
    high = lambda a, s: blur(a, s) - blur(a * skin, 4.0) / np.maximum(blur(skin, 4.0), 0.05)
    m = high((lit[..., 0] - lit[..., 2]) / (1 - TAKES_RED), 0.05)  # shade takes all colours alike, a freckle hardly any red
    q = high(cv2.resize(lost, (w, h), interpolation=cv2.INTER_AREA), 0.5)
    use = cv2.erode((skin > 0.95).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(1.5 / mm))) > 0
    which, at, mass = blobs(lost, 1 / px_per_mm)
    n = len(mass)
    ys, xs = np.divmod(at, lost.shape[1])
    v, of = lost.ravel()[at], which.ravel()[at]
    total = np.maximum(np.bincount(of, v, n), 1e-6)
    Y, X = (np.rint(np.bincount(of, a * v, n) / total / k - 0.5).astype(int) for a in (ys, xs))
    seen = (Y > 3) & (X > 3) & (Y < h - 4) & (X < w - 4)
    seen[0] = False
    seen[seen] &= use[Y[seen], X[seen]]
    box_ = lambda a: cv2.boxFilter(a, cv2.CV_32F, (7, 7), normalize=False)
    qm, qq = box_(q * m), box_(q * q)
    num, den = np.zeros(n), np.zeros(n)
    num[seen], den[seen] = qm[Y[seen], X[seen]], qq[Y[seen], X[seen]]
    noise = 1.4826 * float(np.median(np.abs(m[use] - np.median(m[use])))) if use.any() else 0.05
    sure = den * 0.3**2 / (den * 0.3**2 + 4 * noise**2)  # freckles of one size differ by about 0.3; neighbouring pixels err together
    one, table = np.clip(num / np.maximum(den, 1e-9), 0, 1.2), []
    for lo, hi in zip(SIZES, SIZES[1:]):
        i = seen & (mass >= lo) & (mass < hi)
        if i.sum() >= 5:
            mean = float(np.clip(num[i].sum() / den[i].sum(), 0, 1.1))
            table.append((float(np.exp(np.median(np.log(mass[i])))), mean, *np.quantile(sure[i] * one[i] + (1 - sure[i]) * mean, (0.1, 0.3, 0.5, 0.7, 0.9))))
    table = np.array(table if len(table) > 1 else [(0.1, 0.35, 0.1, 0.2, 0.3, 0.45, 0.7), (2.0, 0.6, 0.3, 0.45, 0.6, 0.75, 0.9)], np.float32)
    usual = by_size(mass, table)
    strength = np.where(seen, sure * one + (1 - sure) * usual, by_size(mass, table, True)).astype(np.float32)
    all_ = float((strength * mass)[seen].sum() / max(mass[seen].sum(), 1e-9))
    clear = seen & (mass > 1.2) & (one * sure > 0.3)
    takes = np.array([-box_(q * high(lit[..., c], 0.05))[Y[clear], X[clear]].sum() for c in range(3)])
    return fainter(lost, which, at, strength, float(table[0, 1])), table, all_, takes


def freckles(skin, fine, s: SimpleNamespace, keep: np.ndarray, second: Path, size: int = 8192, tiles: int = 4, log=print) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The person's own freckles where the photograph sees the skin, as they are in it: their density from the maps that came with its sharp parts
    (`<part>_pigment.png`), laid into the layout of the body. Nothing is drawn. Pictures overlap, and in each the same freckle lies a little beside its
    place in the other: so every freckle comes whole from one picture, the one that has its place further inside. Returns the light they take from blue,
    255 being LOST, how far each place was seen, how strong freckles are by their size (on the face, and elsewhere), and their
    colour: what they take from red, green and blue."""
    import cv2
    from PIL import Image

    from scipy import ndimage

    from .skin import LOST, marks_in
    from .texture import atlas, cv2_sample, fine_uv

    root, uv, n = second.parents[3], fine_uv(skin, fine), size // tiles
    with Image.open(s.picture) as im:
        H = im.size[1]
    texel, parts, tables, takes = 960 * 1.8 / size, [], {}, []
    first = np.asarray(Image.open(s.picture).convert("RGB")).astype(np.float32)
    for part, e in json.loads(second.read_text())["parts"].items():
        marks, seen = root / e["file"].replace(".png", "_pigment.png"), root / e["file"].replace(".png", "_skin.png")
        if not s.picture.endswith(e["from"]) or not marks.exists():
            continue
        d = marks_in(np.asarray(Image.open(root / e["file"]).convert("RGB")), marks, e["px_per_mm"])[0][..., 2]
        l, t, r, b = e["box"]
        on = cv2.GaussianBlur((cv2.imread(str(seen), cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32), (0, 0), 1.5) if seen.exists() else np.ones((8, 8), np.float32)
        d, tables[part], all_, tone = as_in_first(d, first, e["box"], on if seen.exists() else None, e["px_per_mm"])
        takes += [tone / tone[2]] if tone[2] > 0 else []
        log(f"[origin] {part}: the photograph shows freckles {all_:.2f} times as strong as their sharp drawing; by size " + ", ".join(f"{a:.2f} mm2 {v:.2f}" for a, v in tables[part][:, :2]))
        d = cv2.GaussianBlur(d, (0, 0), max(SOFT_MM, 0.40 * texel) * e["px_per_mm"])  # finer than the layout can hold is averaged, not picked from
        parts.append((part, d, on, np.array([l, t]), d.shape[1] / (r - l)))
    sure, whose, all_ = np.zeros((size, size), np.uint8), np.full((size, size), 255, np.uint8), [np.zeros((size, size), np.uint8) for _ in parts]
    three = lambda a: np.dstack([a, a, a])
    parts = [(p, three(d), three(on), o, k) for p, d, on, o, k in parts]
    for i in range(tiles * tiles):
        ty, tx = divmod(i, tiles)
        at = np.stack([uv[..., 0] * tiles - tx, 1 - ((1 - uv[..., 1]) * tiles - ty)], -1)
        mine = ((at > -0.05) & (at < 1.05)).all((1, 2)) & (keep[fine.quads].max(1) > 0)
        if not mine.any():
            continue
        quads = fine.quads[mine]
        rc, q, w = atlas(quads, at[mine], n)
        corner = quads[q]
        spot = np.einsum("nk,nkc->nc", w, s.spot[corner]) * H - 0.5
        trust = np.einsum("nk,nk->n", w, keep[corner])
        best, seen_, mine_ = np.zeros(len(rc)), np.zeros(len(rc)), np.full(len(rc), 255, np.uint8)
        r0, c0 = rc[:, 0] + ty * n, rc[:, 1] + tx * n
        for j, (part, d, on, origin, k) in enumerate(parts):
            p = (spot + 0.5 - origin) * k - 0.5
            h_, w_ = d.shape[:2]
            rim = np.minimum(p, [w_ - 1, h_ - 1] - p).min(1) / np.minimum(w_, h_)  # how far inside this picture, as a share of it
            some = np.flatnonzero((rim > 0) & (trust > 0))
            if not len(some):
                continue
            g = trust[some] * np.clip(cv2_sample(on, (p[some] + 0.5) * on.shape[1] / w_ - 0.5)[:, 0], 0, 1) * np.clip(rim[some] / 0.02, 0, 1)
            all_[j][r0[some], c0[some]] = np.clip(np.rint(cv2_sample(d, p[some])[:, 0] / LOST * 255), 0, 255)
            better = g * (0.2 + rim[some]) > best[some]
            got = some[better]
            best[got], seen_[got], mine_[got] = (g * (0.2 + rim[some]))[better], g[better], j
        sure[r0, c0], whose[r0, c0] = np.clip(np.rint(seen_ * 255), 0, 255), mine_
    out, area = np.zeros((size, size), np.uint8), {}
    for j, (part, *_) in enumerate(parts):
        own = whose == j
        area[part] = int(own.sum())
        if not area[part]:
            continue
        rows, cols = np.flatnonzero(all_[j].any(1)), np.flatnonzero(all_[j].any(0))
        if not len(rows):
            continue
        cut = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        v = all_[j][cut]
        blob, count = ndimage.label(v > 1, np.ones((3, 3)))
        inside = np.bincount(blob.ravel(), own[cut].ravel(), count + 1) / np.maximum(np.bincount(blob.ravel(), minlength=count + 1), 1)
        inside[0] = 0
        out[cut] = np.maximum(out[cut], v * (inside > 0.5)[blob])
        all_[j] = None
    grid = np.array([0.05, 0.17, 0.35, 0.7, 1.4, 3.0], np.float32)
    mean = lambda names: np.column_stack([grid] + [np.mean([np.interp(np.log(grid), np.log(tables[n][:, 0]), tables[n][:, i]) for n in names], 0) for i in range(1, 7)]) if names else None
    face_, rest_ = [n for n in tables if n.startswith("face")], [n for n in tables if not n.startswith("face")]
    by = np.stack([t if t is not None else mean(list(tables)) for t in (mean(face_), mean(rest_))]) if tables else np.zeros((2, 0, 7), np.float32)
    takes = np.median(takes, 0) if takes else np.zeros(3)
    log("[origin] the photograph's freckles take " + " : ".join(f"{v:.2f}" for v in takes) + " from red, green and blue")
    log("[origin] freckles as photographed: " + ", ".join(f"{k} {v * texel**2 / 100:.0f} cm2" for k, v in area.items()))
    return out, sure, by, takes


def split(e: np.ndarray, H: np.ndarray, share: np.ndarray, w: np.ndarray, rounds: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """What sets the picture apart from the ten views: light that depends on the way a place faces, and a colour for each part of the body."""
    own = share[:, 1:] - 0.0 * share[:, :1]
    A = np.column_stack([H, own])
    hold = np.concatenate([[1e-4], np.full(H.shape[1] - 1, 0.004), np.full(own.shape[1], 0.004)]) * w.sum()
    coef = np.zeros((A.shape[1], 3))
    for _ in range(rounds):  # shadows, freckles and glints do not decide
        q = w / (1 + (np.linalg.norm(e - A @ coef, axis=1) / 0.12) ** 2)
        coef = np.linalg.solve((A * q[:, None]).T @ A + np.diag(hold), (A * q[:, None]).T @ e)
    return coef[: H.shape[1]], np.vstack([np.zeros(3), coef[H.shape[1] :]])


def tones(plain: np.ndarray, fell: np.ndarray, trust: np.ndarray, share: np.ndarray, sites: np.ndarray, rc: np.ndarray, size: int, spots: np.ndarray | None, log=print) -> tuple[np.ndarray, np.ndarray]:
    """What the photograph itself says about each part of the body, without a guess about its light: its tint beside that of the face in the same picture (log red, green,
    blue without the brightness; the light on both has one colour), and how much redness varies in blotches of 2-4, 4-8 and 8-16 mm, in log green against red.
    The lit side of anything is paler, for the light that is mirrored there, and the far side redder and warmer. So each place is held against what the face looks like
    where as much light falls on it (`fell`, log light by the shape alone, so that light which falls off along a body does not count). nan where the picture does not show it.
    plain: log light at each texel of the skin, from the photograph as it is, before anything in it was drawn sharper."""
    import cv2

    from .skin import TO_Y

    tint = lambda c: c - (c @ TO_Y)[..., None]
    here = [(trust > 0.3) & (s > 0.9) for s in sites.T]
    face = np.array([tint(np.median(plain[m], 0)) for m in here if m.sum() > 200])
    # The face's tint for every amount of light: a straight line, forehead, cheeks and chin counting the same.
    rows = [np.column_stack([fell[m], tint(plain[m]), np.full(m.sum(), 1 / m.sum())]) for m in here if m.sum() > 200]
    if rows:
        v = np.vstack(rows)
        lo, hi = np.quantile(v[:, 0], (0.05, 0.95))
        A = np.column_stack([np.ones(len(v)), v[:, 0]])
        W = v[:, 4]
        for _ in range(8):
            line = np.linalg.solve((A * W[:, None]).T @ A, (A * W[:, None]).T @ v[:, 1:4])
            off = np.linalg.norm(v[:, 1:4] - A @ line, axis=1)
            W = v[:, 4] / np.maximum(off, 0.02)
        as_face = lambda e: line[0] + np.clip(e, lo, hi)[:, None] * line[1]
    out, uneven, wide = np.full((len(PARTS), 3), np.nan), np.full((len(PARTS), 3), np.nan), np.zeros(len(PARTS))
    red, texel = plain[:, 1] - plain[:, 0], 960 * 1.8 / size
    clear = (trust > 0.4) & (np.abs(plain @ TO_Y - np.median(plain @ TO_Y)) < 2)
    if spots is not None:
        clear &= ~spots
    grid = lambda v: (lambda im: (im.__setitem__((rc[:, 0], rc[:, 1]), v), im)[1])(np.zeros((size, size), np.float32))
    for i, name in enumerate(PARTS):
        on = (share[:, i] > 0.7) & (trust > 0.3)
        if on.sum() < 400 or not len(face):
            continue
        out[i] = np.median(tint(plain[on]) - as_face(fell[on]), 0)
        out[i] -= out[i] @ TO_Y
        wide[i] = on.sum() * texel**2 / 100
        m = grid((clear & (share[:, i] > 0.7)).astype(np.float32))
        inner = cv2.erode(m, np.ones((3, 3), np.uint8))
        blur = lambda mm: cv2.GaussianBlur(grid(red) * m, (0, 0), mm / 2.35 / texel) / np.maximum(cv2.GaussianBlur(m, (0, 0), mm / 2.35 / texel), 0.05)
        steps = [blur(mm) for mm in (2, 4, 8, 16)]
        ok = inner > 0.5
        if ok.sum() > 400:
            uneven[i] = [1.4826 * np.median(np.abs((a - b)[ok] - np.median((a - b)[ok]))) for a, b in zip(steps, steps[1:])]
    if len(face):
        log(f"[origin] the face there: {np.round(face, 3).tolist()}, forehead, cheek and chin, log red green blue against their brightness; with e times the light it changes by {np.round(line[1], 3).tolist()}")
    # Of a hand hardly more than a few square centimetres show, half in shade. The fewer there are, the more the neighbour counts.
    for i, j in ((5, 4), (4, 3), (8, 7), (3, 4), (7, 6)):
        if wide[i] and wide[j]:
            out[i] = (out[i] * wide[i] + out[j] * 60) / (wide[i] + 60) if wide[j] > wide[i] else out[i]
    log("[origin] seen of each part, in square centimetres: " + ", ".join(f"{n} {w:.0f}" for n, w in zip(PARTS, wide)))
    log("[origin] tint beside the face, red green blue in %: " + ", ".join(f"{n} {np.round(100 * t).astype(int).tolist()}" for n, t in zip(PARTS, out) if np.isfinite(t).all()))
    log("[origin] blotches of 2-4, 4-8, 8-16 mm, green against red in %: " + ", ".join(f"{n} {np.round(100 * t, 1).tolist()}" for n, t in zip(PARTS, uneven) if np.isfinite(t).all()))
    return out.astype(np.float32), uneven.astype(np.float32)


def read(ws: Path, tag: str, name: str, size: int = 2048, second: Path | None = None, before: dict | None = None, log=print) -> dict:
    """The origin photograph in the texture layout: how it differs from the ten views, in log light, how sure that is, and the colour of each part."""
    import cv2
    from PIL import Image

    from . import basewear
    from .detail import Fine
    from .model import Skin
    from .skin import TO_Y, Camera, light_in, light_reaching, spread_ways, to_linear
    from .texture import atlas, beside_eyes, cv2_sample, fine_uv, harmonics

    cv2.setNumThreads(2)
    Image.MAX_IMAGE_PIXELS = None
    t0 = time.monotonic()
    skin, cam = Skin(), Camera.load()
    fine, x = Fine(skin), np.load(ws / tag / "detail_rest.npy")
    s = stand(skin, fine, x, ws / "match" / name)
    worn = basewear.pattern(basewear.style_of(ws))[2]
    keep = s.trust * beside_eyes(skin, x) * (worn < -0.010) * (1 - np.clip(fine.P @ skin.cavity.astype(np.float64), 0, 1))
    rc, q, w = atlas(fine.quads, fine_uv(skin, fine), size)
    corner = fine.quads[q]
    lerp = lambda a: np.einsum("nk,nk...->n...", w, a[corner])
    big = np.asarray(Image.open(s.picture).convert("RGB")).astype(np.float32)
    as_is = cv2_sample(cv2.GaussianBlur(big, (0, 0), max(0.6, 0.4 * 960 * 1.8 / size / (s.mm / big.shape[0]))), lerp(s.spot) * big.shape[0] - 0.5)
    if second:
        big, done = sharper(big, s.picture, second)
        log(f"[origin] drawn a second time, and used: {', '.join(done) or 'nothing'} ({time.monotonic() - t0:.0f}s)")
    texel = 960 * 1.8 / size  # millimetres, about
    spot = lerp(s.spot) * big.shape[0] - 0.5
    col = cv2_sample(cv2.GaussianBlur(big, (0, 0), max(0.6, 0.4 * texel / (s.mm / big.shape[0]))), spot)
    scene = np.log(np.maximum(cam.develop(to_linear(np.clip(col, 0, 255))), 1e-4))
    known = cv2.resize(np.asarray(Image.open(ws / tag / "actor/albedo.png").convert("RGB")), (size, size), interpolation=cv2.INTER_AREA)
    known = np.log(np.maximum(cam.develop(to_linear(cv2.GaussianBlur(known, (0, 0), 1.0)))[rc[:, 0], rc[:, 1]], 1e-4))
    trust = lerp(keep)
    # The light: from the shape of the body as it stands there, with the shadows it throws on itself.
    m0, uv_v, soft = len(skin.index), np.zeros((len(x), 2)), known_all(ws, tag, size)
    uv_v[fine.quads] = fine_uv(skin, fine)
    at_v = lambda im, p: cv2_sample(im, p)
    pic_v = cam.develop(to_linear(np.clip(at_v(cv2.GaussianBlur(big, (0, 0), 3.0 / (s.mm / big.shape[0])), s.spot[:m0] * big.shape[0] - 0.5), 0, 255)))
    known_v = cam.develop(to_linear(at_v(soft, np.stack([uv_v[:m0, 0], 1 - uv_v[:m0, 1]], 1) * size - 0.5)))
    ways = spread_ways(160)
    reach = light_reaching(s.y[:m0], s.n[:m0], skin.tris, s.y[:m0].mean(0), 2.0, ways)
    fall, say = light_in(pic_v, known_v, keep[:m0], reach, ways)
    log(f"[origin] {say} ({time.monotonic() - t0:.0f}s)")
    share, H, fell = lerp(fine.P @ joint_shares(skin)), harmonics(lerp(s.normal)), lerp(fine.P @ fall)
    scene = scene - fell
    i = np.random.default_rng(0).choice(np.flatnonzero(trust > 0.3), 250_000, replace=True)
    light, parts = split((scene - known)[i], H[i], share[i], trust[i])
    log(f"[origin] {len(rc)} texels, {100 * (trust > 0.3).mean():.0f}% of the skin seen ({time.monotonic() - t0:.0f}s)")
    left = scene - known - H @ light
    for p, d, on in zip(PARTS, parts, share.T):
        ok = (on > 0.7) & (trust > 0.3)
        if ok.sum() > 200:
            m = np.median(left[ok], 0)
            log(f"[origin] {p:10s} beside the face, in the photograph over the ten views: red {np.exp(d[0] - d @ TO_Y):.3f} green {np.exp(d[1] - d @ TO_Y):.3f} blue {np.exp(d[2] - d @ TO_Y):.3f}, light {np.exp(d @ TO_Y):.2f}; middle of what is left {np.round(m - m @ TO_Y, 3)}")
    grid = np.zeros((size, size, 3), np.float32)
    grid[rc[:, 0], rc[:, 1]] = left
    sure = np.zeros((size, size), np.float32)
    sure[rc[:, 0], rc[:, 1]] = trust
    got = {"diff": grid, "trust": sure, "parts": parts.astype(np.float32), "light": light.astype(np.float32), "size": size}
    if second:
        del big, col
        # Finding every freckle takes most of the time and changes only with the pictures or the sculpt.
        import hashlib

        files = [second, *(f.with_name(f.stem + "_pigment.png") for f in (second.parents[3] / e["file"] for e in json.loads(second.read_text())["parts"].values()))]
        got["of"] = np.frombuffer(hashlib.sha256(np.round(x, 4).tobytes() + "".join(f"{f.name}{f.stat().st_size}" for f in files if f.is_file()).encode() + Path(str(s.picture)).name.encode()).digest()[:8], np.uint8).astype(np.float32)
        names = ("freckles", "freckles_seen", "freckles_by_size", "freckle_takes")
        if before is not None and "of" in before and np.array_equal(before["of"], got["of"]):
            got |= {k: before[k] for k in names}
            log("[origin] freckles as they were found before: neither pictures nor sculpt have changed")
        else:
            got |= dict(zip(names, freckles(skin, fine, s, keep, second, log=log)))
    from .skin import Body

    body = Body()
    sites = lerp(fine.P @ np.column_stack([np.asarray(body.face[k], np.float64) for k in ("forehead", "cheek", "chin")]))
    dots = None
    if "freckles" in got:
        dots = cv2.dilate(cv2.resize(got["freckles"], (size, size), interpolation=cv2.INTER_AREA), np.ones((3, 3), np.uint8))[rc[:, 0], rc[:, 1]] > 3
    got["tones"], got["uneven"] = tones(np.log(np.maximum(cam.develop(to_linear(np.clip(as_is, 0, 255))), 1e-4)), np.asarray(fell).reshape(len(rc), -1).mean(1), trust, share, sites, rc, size, dots, log)
    log(f"[origin] done ({time.monotonic() - t0:.0f}s)")
    return got


def main() -> None:
    import torch

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--fit", default="master", help="which of the workspace's matches")
    a.add_argument("--second", type=Path, help="index.json of the parts of the photograph that were drawn a second time, sharp")
    a.add_argument("--out", type=Path, required=True)
    o = a.parse_args()
    torch.set_num_threads(2)
    got = read(o.ws, o.tag, o.fit, second=o.second, before=dict(np.load(o.out)) if o.out.is_file() else None)
    np.savez_compressed(o.out, **{k: v.astype(np.float16) if isinstance(v, np.ndarray) and v.dtype != np.uint8 else v for k, v in got.items()})


if __name__ == "__main__":
    main()
