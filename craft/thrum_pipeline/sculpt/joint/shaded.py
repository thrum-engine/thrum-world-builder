"""Give a face the depth that its light and shade have in the picture its person was cast with.

A part of onto_cast.py. That brings every feature to its place in that picture, to the right and up. How far it stands out nobody knew but the sheets, and on those somebody drawn again has rounder nose wings, another
hollow under the cheek. One sees that as shade: the sides of the nose came out a fifth darker than in the picture, with a hard line round each wing. Painting the skin lighter there helps from the front and
leaves pale stripes from the side.

The lamp of the picture is known (portrait.py). So for every place one can say how much lighter it would get if it leaned a little another way, and the whole face is moved in and out, as little and as
smoothly as will do, until its shade is the one in the picture (shape from shading with a known light: Horn 1970, and as it is used to refine faces, Beeler 2010, Wu 2011). Colour has no part in it: what
differs in hue is skin. It has to be done before skin_meter.py, which paints what is left over onto the skin.

Lids, brows, lips and nostrils stay as they are; what is too dark to tell or lies in a shadow is not asked.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

LIGHT = np.array([0.2126, 0.7152, 0.0722])
SOFT = 0.7  # mm over which the picture is read: pores are relief.py's
FINEST = 3.0  # mm: a wave shorter than this is left alone
BROAD = 90.0  # mm: one longer than this comes out at half its height. So broad the light itself is not known well enough, and the sheets know better
SURE = 0.3  # how far the picture's shade is to be believed: (what light and pigment get wrong, about .05 in natural logarithms, over how much a place may lean another way, about .1) squared. Where a
# lamp stands right before a place its shade hardly tells how it leans, and with less than this the forehead came out in ripples
MOST = 3.0  # mm in or out
APART = 0.15  # natural logarithm of light: what differs by more than this counts less and less
DARK = 0.3  # of the usual light of the face: a hole or a deep shadow
SHADOW = 0.35  # natural logarithm: a place that is so much darker on the page than its lean explains lies in a shadow there
LINE = 0.15  # natural logarithm: a picture that dips by more than that between the two sides of a fold shows the fold
SLOPE = 1.9  # mm toward the camera to a mm of the picture: steeper than that a wing of the nose shades itself
EASED = 2.0  # mm: no such step takes more
REACH = 3.0, 5.5  # mm beside that line: changed in full, and no more
SQUARE = (0.35, 0.75)  # cosine: what faces the camera moves toward it and keeps its place in the picture, what stands across to it moves along its own normal
LOOKS = (0.06, 0.2)  # cosine from which on a place is asked at all
SHADES = 5.0  # mm: so far hair that lies over the skin throws its shade
FACE = ("forehead", "nose", "cheeks", "above the lip", "chin", "jaw")


class Lamp:
    """How much light falls on a place by which way it leans, and how that changes as it leans another way."""

    def __init__(self, lamp: dict):
        k, d = lamp["key"], lamp["dome"]
        w, h = d["width"], d["height"]
        im = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(h, w, 3).astype(float) @ LIGHT
        el, az = np.meshgrid((np.arange(h) + 0.5) / h * np.pi - np.pi / 2, (np.arange(w) + 0.5) / w * 2 * np.pi - np.pi, indexing="ij")
        way = np.stack([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)], -1).reshape(-1, 3)
        much = (im * np.cos(el) * (np.pi / h) * (2 * np.pi / w)).ravel()
        R = np.random.default_rng(0).normal(size=(4000, 3))
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        self.room = np.linalg.lstsq(self.parts(R), np.clip(R @ way.T, 0, None) @ much, rcond=None)[0]  # nine numbers say it all but for a hundredth (Ramamoorthi and Hanrahan 2001)
        a, e = np.radians(k["az"]), np.radians(k["el"])
        self.at, self.key = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)]), k["E"] * float(np.asarray(k["colour"]) @ LIGHT)

    @staticmethod
    def parts(n: np.ndarray) -> np.ndarray:
        x, y, z = n[:, 0], n[:, 1], n[:, 2]
        return np.stack([np.ones_like(x), x, y, z, x * y, y * z, x * z, x * x - y * y, 3 * z * z - 1], 1)

    def __call__(self, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x, y, z, o = n[:, 0], n[:, 1], n[:, 2], np.zeros(len(n))
        c, d = self.room, n @ self.at
        soft = 0.06  # a lamp is no point, and light wanders under the skin: nothing ends at a line
        falls, slope = soft * np.logaddexp(0, d / soft), 1 / (1 + np.exp(-np.clip(d / soft, -50, 50)))
        grad = np.stack([c[1] + c[4] * y + c[6] * z + 2 * c[7] * x, c[2] + c[4] * x + c[5] * z - 2 * c[7] * y, c[3] + c[5] * y + c[6] * x + 6 * c[8] * z], 1)
        return np.maximum(self.parts(n) @ c + self.key * falls, 1e-3), grad + (self.key * slope)[:, None] * self.at + o[:, None]


def crossed(x: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.cross(x[T[:, 1]] - x[T[:, 0]], x[T[:, 2]] - x[T[:, 0]])


def smoothness(x: np.ndarray, T: np.ndarray) -> tuple[sp.csr_matrix, sp.csr_matrix, np.ndarray]:
    """How much a height bends at each point (1/mm), how it changes along each edge (weighted so that its squares add up to those over the surface), and the surface round each point, mm2."""
    n = len(x)
    e = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0)
    size = np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) + 1e-6
    area = np.zeros(n)
    np.add.at(area, T.ravel(), np.repeat(np.linalg.norm(crossed(x, T), axis=1) / 6, 3))
    A = sp.coo_matrix((np.r_[1 / size, 1 / size], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    k = np.asarray(A.sum(1)).ravel()
    near = np.bincount(e.ravel(), np.repeat(size**2, 2), n) / np.maximum(np.bincount(e.ravel(), minlength=n), 1)
    bend = sp.diags(4 / np.maximum(near, 1e-6)) @ (sp.diags(1 / np.maximum(k, 1e-9)) @ A - sp.identity(n))
    m = len(e)
    share = np.sqrt((area[e[:, 0]] + area[e[:, 1]]) / 6) / size
    run = sp.csr_matrix((np.r_[-share, share], (np.r_[np.arange(m), np.arange(m)], np.r_[e[:, 0], e[:, 1]])), (m, n))
    return bend, run, np.maximum(area, 1e-2)


def moved(x: np.ndarray, T: np.ndarray, lamp, lighter: np.ndarray, sure: np.ndarray, way: np.ndarray, still: np.ndarray, rounds: int = 8, say=None) -> np.ndarray:
    """How far, in mm, every point of a piece of skin has to go its `way` so that it gets `lighter` (natural logarithm of light, at every point; `sure`, 0 to 1, of it).

    x in mm. still: how strongly a point is held where it is, 0 to 1."""
    bend, run, area = smoothness(x, T)
    n, k = len(x), 2 * np.pi / FINEST
    S = 0.16 / k**2 * (bend.T @ sp.diags(area) @ bend) + SURE * (run.T @ run) + sp.diags(area * (0.16 * (2 * np.pi / BROAD) ** 2 + 10 * still))
    N0 = crossed(x, T)
    wide = np.linalg.norm(N0, axis=1)
    want = np.log(lamp(N0 / np.maximum(wide, 1e-12)[:, None])[0]) + lighter[T].mean(1)
    trust, h = sure[T].mean(1) * wide / 2, np.zeros(n)
    for r in range(rounds):
        y = x + way * h[:, None]
        N = crossed(y, T)
        size = np.maximum(np.linalg.norm(N, axis=1), 1e-12)
        m = N / size[:, None]
        E, g = lamp(m)
        g = (g - (g * m).sum(1)[:, None] * m) / (size * E)[:, None]
        J = np.stack([(g * np.cross(way[T[:, i]], y[T[:, (i + 1) % 3]] - y[T[:, (i + 2) % 3]])).sum(1) for i in range(3)], 1)
        left = want - np.log(E)
        w = trust / (1 + (left / APART) ** 2)
        if say:
            say(r, left, trust)
        rows = np.repeat(np.arange(len(T)), 3)
        Jm = sp.csr_matrix((J.ravel(), (rows, T.ravel())), (len(T), n))
        rhs = Jm.T @ (w * (left + Jm @ h))
        h = np.clip(splu((Jm.T @ sp.diags(w) @ Jm + S).tocsc(), permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}).solve(rhs), -MOST, MOST)
    return h


def seen(x: np.ndarray, T: np.ndarray, cam: dict, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Where each point lies in the picture, and whether the camera sees it. x in metres."""
    from .onto_cast import project

    uv, z = project(x, cam, high)
    small = high // 2
    far, p, d = np.full((small, round(small * cam["aspect"])), np.inf, np.float32), np.rint(uv * small / high * 16).astype(np.int32), z[T].mean(1)
    for k in np.argsort(-d):
        cv2.fillConvexPoly(far, p[T[k]], float(d[k]), shift=4)
    far = cv2.dilate(far, np.ones((3, 3), np.uint8))
    i = np.clip((uv * small / high).astype(int), 0, [far.shape[1] - 1, small - 1])
    return uv, z < far[i[:, 1], i[:, 0]] + 0.0012


def even(im: np.ndarray, skin: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """The light on the skin in one picture, natural logarithm, without pores and glints; and how surely it is known."""
    from .face_traced import ramp, soft
    from .skin_tone import undone

    v, w = np.log(np.maximum(undone(im).astype(np.float32) @ LIGHT.astype(np.float32), 2e-3)), skin.astype(np.float32)
    w = w * (cv2.erode((v > np.median(v[skin > 0.5]) + np.log(DARK)).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(1, round(0.6 / mm))) > 0)
    w = w * ramp(v - soft(v, w, 2.5 / mm), 0.27, 0.18)  # a glint says nothing about the light on a place
    return soft(v, w, SOFT / mm), cv2.GaussianBlur(w, (0, 0), SOFT / mm)


def asked_of(shot) -> np.ndarray:
    """The skin whose shade is that of its form: no lips, lids or brows, and not where the hair that lies over it throws a shade of its own."""
    from . import close_ups as C
    from .skin_spots import no_hair

    known = np.isfinite(shot.at).all(-1)
    hair = known & (no_hair(shot.photo, known.astype(np.float32), shot.mm, 1.0) < 0.5)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=max(1, round(0.3 / shot.mm)))
    beside = cv2.distanceTransform(1 - hair, cv2.DIST_L2, 5) * shot.mm < SHADES
    return shot.aslant * np.isin(shot.area, [C.AREAS.index(a) + 1 for a in FACE]) * (1 - shot.zone) * ~shot.lids * ~beside


def without_light(r: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What is left of r (at every point) when all is taken out that goes only by which way a place faces: the lamp of the picture is never known to a hair."""
    B, c, on = Lamp.parts(n), np.zeros(9), w > 0.5
    for _ in range(8):
        k = w[on] / (1 + ((r[on] - B[on] @ c) / 0.05) ** 2)
        c = np.linalg.solve((B[on] * k[:, None]).T @ B[on] + 1e-3 * k.sum() * np.eye(9), (B[on] * k[:, None]).T @ r[on])
    return r - B @ c


def solved(x: np.ndarray, before: np.ndarray, fine, cam: dict, drew: dict, lamp: dict, photo: tuple, ours: tuple, hold: np.ndarray, high: int, say=print) -> tuple[np.ndarray, dict]:
    """The whole skin x (metres, two steps finer than the model) with the depth that the picture shows. before, drew: the skin that the page drew, and with which camera. photo, ours: what even() says of both; hold: 0 to 1, how little a
    point may move."""
    from ..sparse_multires import compute_vertex_normals
    from .face_traced import ramp

    T, light = fine.tris, Lamp(lamp)
    place = np.asarray(cam["position"], float)
    read = lambda im, uv: cv2.remap(im.astype(np.float32), *(np.resize(uv[:, k].astype(np.float32) - 0.5, (-(-len(uv) // 30000), 30000)) for k in (0, 1)), cv2.INTER_LINEAR, borderValue=0).ravel()[: len(uv)]
    n0, n = compute_vertex_normals(before, T), compute_vertex_normals(x, T)
    (uv0, free0), (uv, free) = seen(before, T, drew, high), seen(x, T, cam, high)
    look = place - x
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    facing = (n * look).sum(1)
    here, drawn = read(photo[0], uv), read(ours[0], uv0)
    trust = np.nan_to_num(np.minimum(read(photo[1], uv), read(ours[1], uv0)) * free0 * free * ramp(facing, *LOOKS))
    on = trust > 0.5
    if on.sum() < 2000:
        raise SystemExit("[shaded] too little of the face is to be seen to read its light")
    plain = drawn - np.log(light(n0)[0])
    follows = np.polyfit(np.log(light(n0[on])[0]), drawn[on], 1)[0]
    trust *= ramp(plain - np.median(plain[on]), -SHADOW, -0.6 * SHADOW)
    near = trust > 0.05
    for _ in range(round(12 / 0.55)):  # the skin round about has to go along
        near[T[near[T].any(1)].ravel()] = True
    part = np.flatnonzero(near)
    back = np.full(len(x), -1)
    back[part] = np.arange(len(part))
    t = back[T[near[T].all(1)]]
    ends = np.bincount(T.ravel(), minlength=len(x))[part] != np.bincount(t.ravel(), minlength=len(part))  # beyond these points the skin stays as it is
    s = ramp(facing[part], *SQUARE)[:, None]
    way = look[part] * s + n[part] * (1 - s)
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    told = []
    asks = np.nan_to_num(without_light(here - drawn, n, trust))
    # What the page drew leaned as `before` does. Moved to its place in the picture the skin leans a little otherwise already, and that much is done.
    asks -= np.log(light(n)[0]) - np.log(light(n0)[0])
    h = moved(x[part] * 1000, t, light, asks[part], trust[part], way, np.maximum(hold[part], ends * 100.0), say=lambda r, left, w: told.append(float(np.sqrt(np.average(left**2, weights=w)))))
    y = x.copy()
    y[part] += way * h[:, None] / 1000
    about = {"asked": int(on.sum()), "page_follows_lean": round(float(follows), 2), "light_off": [round(told[0], 3), round(told[-1], 3)], "moved_mm": np.percentile(np.abs(h[trust[part] > 0.5]), [50, 90, 99]).round(2).tolist()}
    say(f"[shaded] {about}")
    return y, about


def unlined(shot, lines: list[np.ndarray]) -> np.ndarray:
    """Pixels round these lines in the picture (where the wings of the nose meet the cheek) in which it shows nothing dark: whatever skin lies there, none of it is tucked away in a fold."""
    from .face_traced import LIGHT

    near = np.zeros(shot.area.shape, np.uint8)
    for line in lines:
        cv2.polylines(near, [np.rint(line).astype(np.int32)], False, 1, max(1, round(1.6 / shot.mm)))
    y = shot.log[0] @ LIGHT
    dip = cv2.GaussianBlur(y, (0, 0), 0.12 / shot.mm) - cv2.GaussianBlur(y, (0, 0), 1.2 / shot.mm)
    return (near > 0) & (cv2.dilate((dip < -LINE).astype(np.uint8), np.ones((3, 3)), iterations=round(0.25 / shot.mm)) == 0)


def eased(x: np.ndarray, T: np.ndarray, cam: dict, high: int, lines: list[np.ndarray], plain: np.ndarray, hold: np.ndarray, mm: float, say=print) -> tuple[np.ndarray, int]:
    """The skin x without the steps that the picture does not show: along these lines, where nothing dark is seen (`plain`, from `unlined`), it rises toward the camera no faster than SLOPE. Nose wings came out
    of the heads that were drawn again standing off the cheek by four millimetres within half a millimetre of the picture. Such a wall lies in its own shade, and round the nose stood a thin dark line,
    as in a drawing. Every point only goes nearer to the camera or away from it, so the picture from the front keeps all its places. What the camera cannot see is no such wall: it only follows the skin it
    hangs on, or nostrils are turned inside out. Nothing goes further than EASED. Returns how many points moved, too."""
    from .onto_cast import project

    if not lines or not plain.any():
        return x, 0
    at = np.vstack(lines).astype(float)
    i = np.clip(np.rint(at).astype(int), 0, np.array(plain.shape[::-1]) - 1)
    share = np.array([plain[max(0, b - 3) : b + 4, max(0, a - 3) : a + 4].mean() for a, b in i])
    k = np.exp(-0.5 * (np.linalg.norm(at[:, None] - at[None], axis=2) * mm / 1.5) ** 2)
    share = np.clip((k @ share) / k.sum(1) * 2.5 - 0.25, 0, 1)
    uv, z = project(x, cam, high)
    z = z * 1000
    d, j = cKDTree(at).query(uv)
    d = d * mm
    if not (d < 1).any():
        return x, 0
    z0 = np.median(z[(d < 4) & (z < z[d < 1].min() + 45)])  # the face there, and not the back of the head
    some = np.flatnonzero((d < REACH[1] + 6) & (abs(z - z0) < 26))
    w = share[j[some]] * np.clip((REACH[1] - d[some]) / (REACH[1] - REACH[0]), 0, 1) * (1 - np.clip(hold[some] / 0.05, 0, 1))
    w = w * w * (3 - 2 * w)
    p, q = uv[some] * mm, z[some]
    here = np.full(len(x), -1)
    here[some] = np.arange(len(some))
    t = here[T]
    t = t[(t >= 0).all(1)]
    hidden = ~seen(x[some], t, cam, high)[1]
    w, open_ = np.where(hidden, 0, w), ~hidden
    far, near = q.copy(), q.copy()  # the two slopes that just touch the skin from either side; half way between them lies the one that changes least
    for a, b in enumerate(cKDTree(p).query_ball_point(p, 6.0)):
        if w[a] > 0:
            b = np.array(b)[open_[b]]
            e = np.linalg.norm(p[b] - p[a], axis=1) * SLOPE
            far[a], near[a] = (q[b] + e).min(), (q[b] - e).max()
    flat = q + w * (0.5 * (far + near) - q)
    by, tree = np.zeros(len(q)), cKDTree(p)  # without the kinks where such a slope sets in: each point on the plane through what lies within a millimetre of it
    for a in np.flatnonzero(w > 0):
        b = np.array(tree.query_ball_point(p[a], 1.2))
        b = b[open_[b]]
        r = p[b] - p[a]
        k = np.exp(-0.5 * (r**2).sum(1) / 0.45**2)
        M = np.column_stack([np.ones(len(b)), r])
        by[a] = np.clip(np.linalg.solve(M.T @ (M * k[:, None]) + np.diag([0, 1e-3, 1e-3]), M.T @ (k * flat[b]))[0], flat[b].min(), flat[b].max()) - flat[a]
    by = np.clip(flat - q + w * by, -EASED, EASED)
    if hidden.any():
        e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        A = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(some), len(some)))
        many = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        for _ in range(60):
            by = np.where(hidden, 0.97 * (A @ by) / many, by)
    eye, out, far_ = np.asarray(cam["position"], float), x.copy(), np.abs(by) > 0.02
    out[some] = eye + (x[some] - eye) * ((q + by) / q)[:, None]
    if far_.any():
        say(f"[shaded] beside the nose the skin stood up in a step that the picture does not show; eased at {int(far_.sum())} points by {np.percentile(np.abs(by[far_]), [50, 95, 100]).round(2).tolist()} mm")
    return out, int(far_.sum())


def held(skin, fine) -> np.ndarray:
    """Where the face may not go in or out: lids, eyes, mouth and nostrils, which lashes, teeth and lips are fitted to."""
    on = lambda k: np.clip(fine.P @ (np.asarray(skin.groups[k]) > 0.5).astype(float), 0, 1)
    return np.clip(1 - fine.free, 0, 1) + on("eye_sockets") + 0.05 * (on("upper_lip") + on("lower_lip"))
