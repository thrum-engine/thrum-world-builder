"""Where her hair is, which way it runs there and how it curls, read from all the pictures that show it.

The casting picture and the nine of her hair sheet (from the front, both sides, aslant, from behind and above) are laid onto the sculpt by their cameras. Redraws of a head differ by half a centimetre from
picture to picture, so no voxel is carved out of them: in every height the outside of her hair is one smooth round, as far out on each side as the pictures show its dense part. Where she herself stands
behind the edge of her hair a picture can only say that it reaches at least as far.

Used by hair_groom.py, which grows her hair into it. All lengths in mm from the middle of her head: x to her left, y up, z forward.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation

from . import hair_sides as hs
from . import hair_traced as h

V = 2.5
LO, HI = np.array([-220.0, -340.0, -230.0]), np.array([220.0, 190.0, 180.0])
AXIS = -25.0  # the rounds are measured from here, a little behind the middle of the head
ROUND = {"master": 0, "front": 0, "front_west": 45, "front_east": -49, "west": 90, "east": -92, "back_west": 123, "back_east": -127, "back": 180}  # about from where each looks
NAMES = ("front", "front_west", "front_east", "west", "east", "back_west", "back_east", "back", "above")
ORDER = 5  # waves round a height at most
CHEST = (-330, -230, -170, -130, -90), (24, 30, 40, 58, 90)  # what lies on her chest is as thick as a lock: at these heights so far from the skin at most
FINE = 0.35  # mm a pixel where curls are measured
SMALL = 1000  # pixels high: as large as our page is drawn to be compared with a picture


def ease(a: float, b: float, x) -> np.ndarray:
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def axes() -> list[np.ndarray]:
    n = np.round((HI - LO) / V).astype(int)
    return [LO[k] + V * (np.arange(n[k]) + 0.5) for k in range(3)]


def cells() -> np.ndarray:
    return np.stack(np.meshgrid(*axes(), indexing="ij"), -1).astype(np.float32)


class Eye:
    """From where a picture was taken."""

    def __init__(self, v: h.View) -> None:
        r, u, b, p = v.axes
        self.R, self.p, self.f = np.stack([r, u, b]), (p - v.middle) * 1000, v.f
        self.c, self.mm = np.array([v.wide / 2, v.high / 2]), v.mm

    def of(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = (x - self.p) @ self.R.T
        z = -q[..., 2]
        return np.stack([self.c[0] + self.f * q[..., 0] / z, self.c[1] - self.f * q[..., 1] / z], -1), z

    def placed(self, yaw: float, pitch: float, x: float, y: float, away: float = 1500.0) -> "Eye":
        """One that looks from there, with the middle of the head at this place of the picture."""
        out = object.__new__(Eye)
        out.R = Rotation.from_euler("zxy", [0, pitch, -yaw], degrees=True).as_matrix()
        out.p, out.f, out.c, out.mm = out.R[2] * away, away / self.mm, np.array([x, y], float), self.mm
        return out

    @property
    def yaw(self) -> float:
        return float(np.degrees(np.arctan2(self.R[2][0], self.R[2][2])))


def solid(v: h.View) -> np.ndarray:
    """All of her before the white wall, at a quarter of the size."""
    wall = (v.lab[..., 0] > 90) & (np.hypot(v.lab[..., 1], v.lab[..., 2]) < 7)
    m = cv2.morphologyEx((~wall).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)), iterations=round(1 / v.mm))
    return cv2.resize((h.blur(m.astype(np.float32), 0.5 / v.mm) > 0.5).astype(np.float32), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) > 0.5


def signed(m: np.ndarray, mm: float) -> np.ndarray:
    """How far inside of its edge a place lies, in mm."""
    m = m.astype(np.uint8)
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)) * mm


def from_behind(views: dict) -> dict[str, Eye]:
    """A picture without a face cannot be laid onto the sculpt by it. Where those from behind were taken is found by their outline: it has to be that of the body the other pictures show."""
    eyes, known = {n: Eye(v) for n, v in views.items()}, ("front", "front_east", "front_west", "east", "west")
    step = 3.0
    grid = np.stack(np.meshgrid(*[np.arange(a + step / 2, b, step) for a, b in zip((-216, -345, -216), (216, 165, 216))], indexing="ij"), -1).astype(np.float32)
    body = np.full(grid.shape[:3], 99.0, np.float32)
    for n in known:
        if n in views:
            far = signed(solid(views[n]), views[n].mm)
            q = (eyes[n].of(grid)[0] + 0.5) / 4 - 0.5
            body = np.minimum(body, ndimage.map_coordinates(far, [np.clip(q[..., 1], 0, far.shape[0] - 1), np.clip(q[..., 0], 0, far.shape[1] - 1)], order=1))
    edge = grid[(body > 0) & (ndimage.minimum_filter(body, 3) <= 0)]
    for n in ("back_east", "back_west", "back"):
        if n not in views:
            continue
        m, mm = solid(views[n]), views[n].mm * 4
        top, rows = np.flatnonzero(m.any(1))[0], round(250 / mm)  # down to the shoulders
        hers = np.array([np.flatnonzero(m[top + i])[[0, -1]] if top + i < len(m) and m[top + i].any() else (np.nan, np.nan) for i in range(rows)], float)
        # Seen from straight behind a head looks the same turned either way: that one is taken at its word.
        tries = [(180.0, 0.0)] if n == "back" else [(a, b) for a in np.arange(eyes[n].yaw - 32, eyes[n].yaw + 32.1, 4) for b in (0.0, 5.0)]
        found = []
        for yaw, pitch in tries:
            uv = eyes[n].placed(yaw, pitch, 0, 0).of(edge)[0]
            first = np.percentile(uv[:, 1], 0.02)
            row = np.floor((uv[:, 1] - first) / 4).astype(int)
            ok = (row >= 0) & (row < rows)
            left, right = np.full(rows, np.inf), np.full(rows, -np.inf)
            np.minimum.at(left, row[ok], uv[ok, 0] / 4)
            np.maximum.at(right, row[ok], uv[ok, 0] / 4)
            off = np.stack([hers[:, 0] - left, hers[:, 1] - right], 1)[int(8 / mm) + 1 :]
            off = off[np.isfinite(off).all(1)]
            shift = np.median(off)
            found.append((float(np.minimum(np.abs(off - shift) * mm, 25).mean()), yaw, pitch, shift * 4, top * 4 - first))
        _, yaw, pitch, x, y = min(found)
        eyes[n] = eyes[n].placed(yaw, pitch, x, y)
    return eyes


def reading(v: h.View, ink: np.ndarray) -> dict:
    """What a picture says about her hair, a third of a millimetre a pixel: where it is, which way it runs (as the cosine and sine of twice the angle from straight down), its light."""
    k = max(1, round(0.36 / v.mm))
    small = lambda a: cv2.resize(a.astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    size = round(SMALL * v.wide / v.high), SMALL
    plain = SimpleNamespace(cam=v.cam, wide=size[0], high=SMALL, mm=v.mm * v.high / SMALL, chin=int(v.points[152, 1] * SMALL / v.high))  # the same, for what is compared with our page
    plain.im, plain.ink = cv2.resize(v.im, size, interpolation=cv2.INTER_AREA), cv2.resize(ink.astype(np.float32), size, interpolation=cv2.INTER_AREA) > 0.5
    return {"k": k, "mm": v.mm * k, "ink": small(ink), "c": small(v.runs[0]), "s": small(v.runs[1]), "L": small(v.lab[..., 0]), "eye": Eye(v), "im": v.im, "plain": plain}


def pictures(character: str, a) -> dict[str, dict]:
    """What the casting picture (`master`) and each picture of her hair sheet say. `a` is what hair_traced.looked found."""
    from . import hair, hair_round, hair_scalp
    from .hair_head import Head, Portrait

    v, (x, quads) = a.v, a.v.flesh
    nothing = np.zeros(a.mass.shape, np.float32)
    v.runs = h.runs(v, a.mass, nothing > 0, nothing, a.wide / 1000 + a.middle, a.live)
    out = {"master": reading(v, a.mass)}
    found = hair.pictures_of(character)
    files = {n: p for n, p in found["round_"].items() if n in NAMES}
    if not files:
        return out
    head = Head(h.ROOT / "web/public/actors" / character / "character.glb")
    cache = h.ROOT / "workspace/studies/hair" / hair.person_of(character)
    seen = hair_scalp.find_hair(head, Portrait.of(head, found["portrait"], cache / f"landmarks_{found['portrait'].stem}.npz"))
    got = hair_round.look_round(head, files, cache, hair_scalp.find_hair, front=seen)
    got["front"], files["front"] = seen, found["portrait"]
    locks = a.wide[a.live] / 1000 + a.middle
    side = lambda n: hs.Side.of(files[n], got[n], x, quads, a.middle, locks, hs.marks(v))
    views = {n: side(n) for n in NAMES if n in got}
    eyes = from_behind(views)
    for n in views:
        w = views[n]
        if n.startswith("back"):
            q, c = got[n].shot.q.copy(), eyes[n]
            q[:3], q[6] = Rotation.from_matrix(c.R).as_rotvec(), 1000 / np.linalg.norm(c.p)
            q[4:6] += c.c - np.array([w.wide / 2, w.high / 2])
            got[n] = replace(got[n], shot=replace(got[n].shot, q=q, centre=a.middle))
            w = side(n)
        w.below = None
        hs.read(w, a.wide, a.live)
        out[n] = reading(w, w.ink)
    return out


# ------------------------------------------------------------------ the outside


def masks(M: dict) -> dict:
    """Where hair is, and where it is dense: single strands beside it do not make it wider."""
    out = {}
    for n, m in M.items():
        if n == "above":
            continue
        disc = lambda mm: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(mm / m["mm"]) + 1,) * 2)
        ink, p = cv2.morphologyEx((m["ink"] > 0.45).astype(np.uint8), cv2.MORPH_CLOSE, disc(2.5)), round(30 / m["mm"])
        big = cv2.copyMakeBorder(ink, p, p, p, p, cv2.BORDER_REPLICATE)
        out[n] = {"ink": ink > 0, "dense": cv2.morphologyEx(big, cv2.MORPH_OPEN, disc(6))[p:-p, p:-p] > 0}
    return out


def ends(m: dict, mask: np.ndarray, ys: np.ndarray, border: int = 3) -> np.ndarray:
    """The left and the right end of the mask in every height: the direction that looks out of it in degrees, how far it is from the axis that way, and whether the wall is beyond it."""
    cam, k, (high, wide) = m["eye"], m["k"], mask.shape
    out = np.full((len(ys), 2, 3), np.nan)
    rows = np.round((cam.of(np.stack([0 * ys, ys, 0 * ys + AXIS], 1))[0][:, 1] + 0.5) / k - 0.5).astype(int)
    wall, beside = m["L"] > 90, round(14 / m["mm"])
    for i, r in enumerate(rows):
        there = np.flatnonzero(mask[r]) if 0 <= r < high else ()
        if len(there) < 4:
            continue
        for s, u in ((0, there[0]), (1, there[-1])):
            if u <= border or u >= wide - 1 - border:  # cut by the edge of the picture
                continue
            d = (np.array([((u + 0.5) * k - 0.5 - cam.c[0]) / cam.f, 0, -1.0]) @ cam.R)[[0, 2]]
            n = np.array([d[1], -d[0]]) / np.linalg.norm(d)
            n *= np.sign(n @ cam.R[0][[0, 2]]) * (1 if s else -1)
            beyond = wall[r, max(0, u - beside) : u] if s == 0 else wall[r, u + 1 : u + 1 + beside]
            out[i, s] = np.degrees(np.arctan2(n[0], n[1])), n @ (cam.p[[0, 2]] - [0, AXIS]), (beyond.mean() if len(beyond) else 1) > 0.5
    return out


def waves_round(a: np.ndarray) -> np.ndarray:
    a = np.radians(a)[..., None] * np.arange(1, ORDER + 1)
    return np.concatenate([np.ones((*a.shape[:-1], 1)), np.cos(a), np.sin(a)], -1)


def rounds(M: dict, K: dict, ys: np.ndarray, say=print) -> tuple[np.ndarray, np.ndarray, float]:
    """How far out it reaches in every direction and height: all the ends of all the pictures at once. Also the heights there is anything at, and how much higher the crown stands in the casting picture."""
    hers = ends(M["master"], K["master"]["dense"], ys)
    up = 0.0
    if "front" in M:  # her head is drawn a little lower on the sheet
        wide = lambda r: np.nansum(r[..., 1], 1)
        again = np.nan_to_num(wide(ends(M["front"], K["front"]["dense"], ys)))
        top = np.flatnonzero(np.isfinite(hers).all((1, 2)))[:6]
        tries = np.arange(-10, 40, 0.5)
        up = float(tries[int(np.argmin([np.nanmean(np.abs(np.interp(-(ys[top] - c), -ys, again) - wide(hers)[top])) for c in tries]))])
    data = [(hers, 4.0)] + [(ends(M[n], K[n]["dense"], ys - up * ease(40, 105, ys)), 0.5 if n == "front" else 1.0) for n in K if n != "master"]
    angle, far, open_ = (np.stack([d[0][..., c] for d in data], 1).reshape(len(ys), -1) for c in range(3))
    first = np.repeat([d[1] for d in data], 2)[None] * np.isfinite(far)
    there = np.flatnonzero(np.isfinite(far).sum(1) > min(7, far.shape[1] - 1))[0], np.flatnonzero(np.isfinite(far).any(1))[-1]
    n, m = len(ys), 2 * ORDER + 1
    A, b = waves_round(np.nan_to_num(angle)), np.nan_to_num(far)
    still = np.r_[0, np.arange(1, ORDER + 1) ** 4.0, np.arange(1, ORDER + 1) ** 4.0]
    D = diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    smooth = kron((D.T @ diags(np.where(ys[2:] > ys[there[0]] - 30, 0.02, 1)) @ D) * 2500.0, eye(m)) + kron(eye(n), diags(0.02 * still + 1e-5))
    i, j, k = np.meshgrid(np.arange(n), np.arange(m), np.arange(m), indexing="ij")
    w = first.copy()
    for _ in range(14):
        N, r = np.einsum("ij,ijk,ijl->ikl", w, A, A), np.einsum("ij,ijk,ij->ik", w, A, b)
        c = spsolve((coo_matrix((N.ravel(), ((i * m + j).ravel(), (i * m + k).ravel()))) + smooth).tocsc(), r.ravel()).reshape(n, m)
        off = b - np.einsum("ijk,ik->ij", A, c)
        w = first * np.where(off < 0, np.where(open_ > 0.5, 0.35, 0.0), 1) / np.sqrt(1 + (off / 8) ** 2)  # where she herself is beyond, more may be hidden
    good = (first > 0) & (open_ > 0.5)
    say(f"[outline] rounds off the edges of {len(data)} pictures, mm 50/75/95 %: {np.percentile(np.abs(off[good]), [50, 75, 95]).round(1).tolist()}; the crown {up} mm higher than on the sheet", flush=True)
    return c, np.arange(there[0], there[1] + 1), up


def outside(M: dict, skin: np.ndarray, say=print) -> dict:
    """How deep under the outside of her hair each cell lies (negative beyond it). `skin` is how far each is from her skin."""
    K, ax = masks(M), axes()
    down = ax[1][::-1]
    c, ok, up = rounds(M, K, down, say)
    turn = np.arange(0, 360, 5.0)
    reach = (waves_round(turn) @ c.T).T[::-1]
    top, (x, z) = down[ok[0]], np.meshgrid(ax[0], ax[2] - AXIS, indexing="ij")
    along = x[..., None] * np.sin(np.radians(turn)) + z[..., None] * np.cos(np.radians(turn))
    S = np.full([len(a) for a in ax], -60.0, np.float32)
    for j, y in enumerate(ax[1]):
        S[:, j] = np.clip((reach[j] - along).min(-1), -60, 80) if y <= top + V / 2 else -np.hypot(np.maximum(np.hypot(x, z) - 5, 0), y - top)
    S /= np.maximum(np.sqrt(sum(g**2 for g in np.gradient(S, V))), 1)
    # Where the pictures show her face and the wall below the line of the cut there is none of it.
    X = cells()
    lower = X.copy()
    lower[..., 1] -= up * ease(40, 105, X[..., 1])
    at, label, much = np.degrees(np.arctan2(X[..., 0], X[..., 2] - AXIS)), 0, 0
    for n, mask in K.items():
        m, far = M[n], np.clip(signed(mask["ink"], M[n]["mm"]), -14, 14).astype(np.float32)
        q = (m["eye"].of(X if n == "master" else lower)[0] + 0.5) / m["k"] - 0.5
        w = np.clip(np.cos(np.radians(at - ROUND[n])) + 0.05, 0, None) ** 2
        if n == "master":
            w = w * 4 * ((q[..., 1] > 1) & (q[..., 1] < far.shape[0] - 2) & (q[..., 0] > 1) & (q[..., 0] < far.shape[1] - 2))
        label = label + w * ndimage.map_coordinates(far, [np.clip(q[..., 1], 0, far.shape[0] - 1), np.clip(q[..., 0], 0, far.shape[1] - 1)], order=1)
        much = much + w
    chest = ease(20, 45, X[..., 2]) * ease(-60, -90, X[..., 1])
    S = np.minimum(S, np.interp(X[..., 1], *CHEST) - skin + 80 * (1 - chest))
    S = ndimage.gaussian_filter(np.minimum(S, label / np.maximum(much, 1e-3) + 1).astype(np.float32), 1.0)
    return {"S": S.astype(np.float32), "up": up, "K": K}


def edge_of(S: np.ndarray) -> np.ndarray:
    """Points on the outside."""
    i = np.argwhere((S > 0) & (ndimage.minimum_filter(S, 3) <= 0))
    n = -unit(np.stack([g[tuple(i.T)] for g in np.gradient(S)], 1))
    return LO + V * (i + 0.5) + n * S[tuple(i.T)][:, None]


def agree(made: dict, M: dict) -> dict[str, tuple[float, float]]:
    """How much wider than her dense hair in each picture it is where the wall is beyond it, in mm: the middle, and three quarters of all places by less than."""
    P, told, ys = edge_of(made["S"]), {}, axes()[1][::-3]
    for n, mask in made["K"].items():
        m, Q = M[n], P.copy()
        y = ys if n == "master" else ys - made["up"] * ease(40, 105, ys)
        if n != "master":
            Q[:, 1] -= made["up"] * ease(40, 105, P[:, 1])
        r, uv, off = ends(m, mask["dense"], y), m["eye"].of(Q)[0], []
        rows = m["eye"].of(np.stack([0 * y, y, 0 * y + AXIS], 1))[0][:, 1]
        for i, row in enumerate(rows):
            near = np.abs(uv[:, 1] - row) < 2.5 / m["mm"] * m["k"]
            if near.sum() < 20 or not (np.isfinite(r[i, :, 1]) & (r[i, :, 2] > 0.5)).any():
                continue
            there = np.flatnonzero(mask["dense"][int(round((row + 0.5) / m["k"] - 0.5))]) * m["k"]
            sides = (there[0] - uv[near, 0].min(), uv[near, 0].max() - there[-1])
            off += [sides[s] * m["mm"] / m["k"] for s in (0, 1) if np.isfinite(r[i, s, 1]) and r[i, s, 2] > 0.5]
        if off:
            told[n] = round(float(np.median(off)), 1), round(float(np.percentile(np.abs(off), 75)), 1)
    return told


# ------------------------------------------------------------------ how it curls


def way(im: np.ndarray, ink: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Which way strands run at each place of a picture, as the cosine and sine of twice the angle from straight down, and where that is known."""
    light = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32), None, fx=mm / FINE, fy=mm / FINE, interpolation=cv2.INTER_AREA)
    inside = cv2.erode((cv2.resize(ink.astype(np.float32), light.shape[1::-1], interpolation=cv2.INTER_AREA) > 0.95).astype(np.float32), np.ones((3, 3)), iterations=int(2 / FINE))
    light -= h.blur(light, 3 / FINE)
    gx, gy = cv2.Sobel(light, cv2.CV_32F, 1, 0), cv2.Sobel(light, cv2.CV_32F, 0, 1)
    xx, yy, xy = (h.blur(a * inside, 0.8 / FINE) for a in (gx * gx, gy * gy, gx * gy))
    much = np.sqrt(xx + yy) + 1e-3
    return (xx - yy) / much, 2 * xy / much, inside


def curl(im: np.ndarray, ink: np.ndarray, mm: float, rows: list[tuple[int, int]]) -> list[dict | None]:
    """For each band of rows (of the picture): by how many degrees hair swings from the way it goes as a whole, how long a whole wave is and how wide a section goes along with it, both in mm."""
    c, s, k = way(im, ink, mm)
    C, S = h.blur(c * k, 22 / FINE), h.blur(s * k, 22 / FINE)
    turn = (0.5 * np.angle((c + 1j * s) * (C - 1j * S))).astype(np.float32)
    w, out = np.sqrt(np.hypot(c, s)) * k, []
    for a, b in rows:
        a, b = max(0, int(a * mm / FINE)), min(len(turn), int(b * mm / FINE))
        if b - a < 60 / FINE or w[a:b].sum() < 4000:
            out.append(None)
            continue
        size = 2 * (b - a), 2 * turn.shape[1]
        like = lambda q: np.fft.irfft2(np.abs(np.fft.rfft2(q[a:b], size)) ** 2, size)
        both = like(w)
        same = like(turn * w) / np.maximum(both, both[0, 0] * 0.02)
        down, across = same[: int(75 / FINE), 0] / same[0, 0], same[0, : int(60 / FINE)] / same[0, 0]
        half = int(np.argmin(down[int(8 / FINE) :]) + 8 / FINE)
        whole = half + int(np.argmax(down[half : int(2.4 * half)]))
        wide = next((i for i in range(len(across)) if across[i] < 0.5 * across[int(1.4 / FINE)]), len(across))
        out.append({"swing": float(np.degrees(np.sqrt(same[0, 0]))), "wave": whole * FINE, "section": 2 * wide * FINE})
    return out


BANDS = (60, -60), (-60, -180), (-180, -300)  # heights it is asked at


def curls(M: dict, shown: dict | None = None, names: tuple[str, ...] = ("west", "east", "back")) -> dict:
    """How it curls by height in these pictures, or in ours from the same places (`shown`): the middle of what they say."""
    told = []
    for n in names:
        if n not in M:
            continue
        m = M[n]
        im = m["im"] if shown is None else shown[n]
        mm = m["mm"] / m["k"] * m["im"].shape[0] / im.shape[0]
        y = lambda a: m["eye"].of(np.array([[0, a, AXIS]]))[0][0, 1] * im.shape[0] / m["im"].shape[0]
        told.append(curl(im, cv2.resize(m["ink"], im.shape[1::-1], interpolation=cv2.INTER_LINEAR) > 0.9, mm, [(y(a), y(b)) for a, b in BANDS]))
    middle = lambda k, i: round(float(np.median([t[i][k] for t in told if t[i]])), 1) if any(t[i] for t in told) else None
    return {k: [middle(k, i) for i in range(len(BANDS))] for k in ("swing", "wave", "section")}
