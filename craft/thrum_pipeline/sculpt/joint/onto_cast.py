"""Lay the face of a sculpt onto the sheet its person was cast with.

    python -m thrum_pipeline.sculpt.joint.onto_cast <id> [--check] [--look folder]      one round
    python -m thrum_pipeline.sculpt.joint.onto_cast <id> --settle                       as many as it takes, with the body and her eyes made again in between: about four minutes each

A sculpt follows sheets that were drawn again from that one, and each drawing moved something: a corner of the eye by a millimetre, the chin by another. Every step after it measured itself against a picture
that had been bent onto the sculpt first, so each part looked right and the face was somebody else's. Here nothing is bent but the sculpt, and that as little as will do: it is the best there is of her form.

The page is drawn in the camera of her head from the front. Nose and lips are found in both pictures by the same finder (FEATURES). The corners of her eyes are points of the model (CORNERS), since on the
page lids and lashes hide them, and the finder sees them a millimetre too far in. The outline of cheeks, jaw and chin is read in her picture. First one camera for the whole face is found from that, since a camera a little too far away makes everything wrong at once. What is left is how the face has to change: in the plane of the picture
only, as the smoothest change that brings these places where they belong, and nothing at the ears and below the throat. How deep it is comes from the sculpt and from the side view of the same sheet (onto_side.py).
A chin that is drawn back shows another outline from the front, so the two are solved by turns until neither changes any more.

Two things this must not do, since both have made a face that was off in every part:
    match skin with skin. Freckles are others on every sheet, and whoever lays one pattern on the other bends the face a millimetre here and two there.
    go on from where it ended. Every round and every run solves the whole way from the sculpt (detail_rest.npy), so it can be run as often as anybody likes.

The skin on the page has to be the one the sheets gave (as_baked()), since that was laid onto the sculpt they gave. Skin that was taken from the casting picture lies right on any shape and says nothing.

Writes `form_rest.npy` (form.shown() is what everybody after it reads), `onto_cast.json` and the new cameras in targets.json. Eyelids open and close: lids_open.py brings them onto the picture.
"""

from __future__ import annotations

import argparse
import json
import subprocess as sub
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..sparse_multires import compute_vertex_normals
from .smoothly import smoothest

HIGH = 2431  # pixels: about eight to a millimetre of face
CORNERS = (27265, 26580, 20614, 19924)  # points of the model: inner and outer corner of her right eye, inner and outer of her left one (eyelids.FRONT)
NOSE = (1, 2, 4, 5, 6, 19, 48, 64, 94, 97, 98, 129, 195, 197, 278, 294, 326, 327, 358)
LIPS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415)
FEATURES, WEIGH = np.array(NOSE + LIPS), np.r_[np.full(len(NOSE), 1.0), np.full(len(LIPS), 0.5), np.full(len(CORNERS), 3.0)]
SPREAD = 22.0  # mm over which a change spreads: an eye goes as a whole, and so does a mouth
EDGE = 0.5  # how much a place of the outline counts
FURTHEST = 4.0  # mm from where it was sculpted: an outline that asks for more is that of her hair
TURNS, STOPS = 12, 0.1  # front and side are solved by turns, at most so often, and until nothing moves by more than this many mm
OUTLINE = 0.6  # mm: four fifths of the outline of jaw and chin lie within this
LIES = 0.5  # mm: nine tenths of the features do. Two readings of one face differ by a quarter
ANOTHER = 0.16  # mm: a page that shows the same body comes out .09 off, for so well the layout can be read; one round earlier it was .3
ROOTED = 1.5  # mm: as far as the scalp may move under hair that was laid before
HIDDEN = 0.016  # m: an outline further behind the first thing in its way than this is hidden by it. Half a millimetre inside of its own outline a chin is some 6 mm nearer
JAW = (454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)


def points(im: np.ndarray, tries: int = 12) -> np.ndarray:
    """The 478 points of a face, in pixels: the middle of several readings, each of the picture turned and moved a little. One reading alone trembles by a quarter of a millimetre."""
    import mediapipe as mp

    from .skin import _faces

    finder, R, got = _faces()[1], np.random.default_rng(0), []
    h, w = im.shape[:2]
    for _ in range(tries):
        s, a = R.uniform(0.42, 0.72) * 1400 / h, np.radians(R.uniform(-4, 4))
        M = np.array([[np.cos(a) * s, -np.sin(a) * s, 0], [np.sin(a) * s, np.cos(a) * s, 0]])
        M[:, 2] = 700 + R.uniform(-40, 40, 2) - M[:, :2] @ np.array([w * 0.5, h * 0.52])
        q = cv2.warpAffine(im, M, (1400, 1400), flags=cv2.INTER_AREA, borderValue=(255, 255, 255))
        r = finder.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(q))).face_landmarks
        if r:
            got.append((np.array([[v.x * 1400, v.y * 1400] for v in r[0]]) - M[:, 2]) @ np.linalg.inv(M[:, :2]).T)
    if not got:
        raise SystemExit("[onto_cast] no face was found in one of the two pictures")
    return np.median(got, 0)


def lined(page: np.ndarray, photo: np.ndarray, mm: float) -> np.ndarray:
    """One move, turn and size (2 x 3) that brings the points of the page onto those of the picture, led by the many that then agree."""
    w = np.ones(len(page))
    for _ in range(8):
        cp, cq = (page * w[:, None]).sum(0) / w.sum(), (photo * w[:, None]).sum(0) / w.sum()
        x, y = page - cp, photo - cq
        k = np.array([(w * (x * y).sum(1)).sum(), (w * (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0])).sum()]) / (w * (x * x).sum(1)).sum()
        R = np.array([[k[0], -k[1]], [k[1], k[0]]])
        w = 1 / np.maximum(np.linalg.norm(x @ R.T - y, axis=1) * mm, 0.4)
    return np.c_[R, cq - R @ cp]


def project(x: np.ndarray, cam: dict, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (right, down) and depth in metres."""
    q = x - np.asarray(cam["position"], float)
    z = -(q @ np.asarray(cam["back"], float))
    f = 0.5 * high / np.tan(np.radians(cam["fov_y_deg"]) / 2)
    return np.stack([0.5 * high * cam["aspect"] + f * (q @ np.asarray(cam["right"], float)) / z, 0.5 * high - f * (q @ np.asarray(cam["up"], float)) / z], 1), z


def aimed(x: np.ndarray, to: np.ndarray, w: np.ndarray, cam: dict, high: int) -> dict:
    """The camera that sees the points x where the picture has them. Its opening stays: how near it stands decides the size."""
    from scipy.spatial.transform import Rotation

    axes = np.stack([np.asarray(cam[k], float) for k in ("right", "up", "back")])
    middle = np.average(x, axis=0, weights=w)
    off0 = axes @ (np.asarray(cam["position"], float) - middle)

    def at(q: np.ndarray) -> dict:
        A = Rotation.from_rotvec(q[:3]).as_matrix() @ axes
        return {**cam, "right": A[0].tolist(), "up": A[1].tolist(), "back": A[2].tolist(), "position": (middle + (off0 + q[3:]) @ A).tolist()}

    k = np.sqrt(w / w.mean())[:, None]
    got = least_squares(lambda q: ((project(x, at(q), high)[0] - to) * k).ravel(), np.zeros(6), x_scale=[0.02, 0.02, 0.02, 0.002, 0.002, 0.02], loss="soft_l1", f_scale=3.0)
    return at(got.x)


def under(x: np.ndarray, n: np.ndarray, T: np.ndarray, cam: dict, high: int, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which triangle of the skin the camera sees at each place of the picture, and where in it (the share of its three corners). Where it sees none, as in the corner of an eye, the nearest it does see."""
    uv, z = project(x, cam, high)
    look = np.asarray(cam["position"], float) - x
    T = T[(n[T] * look[T]).sum(2).mean(1) > 0]
    far = z[T].mean(1)
    T, far = T[far < np.median(far) + 0.06], far[far < np.median(far) + 0.06]
    a, b, c = (uv[T[:, k]] for k in range(3))
    across = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    whole = across(b - a, c - a)
    whole = np.where(np.abs(whole) < 1e-9, 1e-9, whole)
    tri, share = [], []
    for p in at:
        u, v = across(p - a, c - a) / whole, across(b - a, p - a) / whole
        k = np.flatnonzero((u >= 0) & (v >= 0) & (u + v <= 1))
        if len(k):
            k = k[far[k].argmin()]
        else:
            u, v = np.clip(u, 0, 1), np.clip(v, 0, 1)
            over = np.maximum(u + v, 1)
            u, v = u / over, v / over
            k = np.linalg.norm(a + (b - a) * u[:, None] + (c - a) * v[:, None] - p, axis=1).argmin()
        tri.append(T[k])
        share.append([1 - u[k] - v[k], u[k], v[k]])
    return np.array(tri), np.array(share)


def nearest(x: np.ndarray, quads: np.ndarray, cam: dict, high: int) -> np.ndarray:
    """How far away the first thing is that the camera meets, pixel by pixel, in metres."""
    uv, z = project(x, cam, high)
    far = np.full((high, round(high * cam["aspect"])), np.inf, np.float32)
    of = z[quads].mean(1)
    for k in np.argsort(-of):
        cv2.fillConvexPoly(far, np.rint(uv[quads[k]] * 16).astype(np.int32), float(of[k]), shift=4)
    return far


def rim(x: np.ndarray, n: np.ndarray, quads: np.ndarray, cam: dict, high: int, oval: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where jaw and cheeks end, as the camera sees it: pairs of points between which the skin turns away, the place in the picture, and the way out of the face there (pixels). `oval`: the line
    round the lower face, as it was found on the page; what turns away elsewhere, as nose and ears do, is none of this."""
    e = np.unique(np.sort(np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
    look = np.asarray(cam["position"], float) - x
    f = (n * look).sum(1) / np.linalg.norm(look, axis=1)
    e = e[(f[e[:, 0]] > 0) != (f[e[:, 1]] > 0)]
    k = (f[e[:, 0]] / (f[e[:, 0]] - f[e[:, 1]]))[:, None]
    p, m = x[e[:, 0]] * (1 - k) + x[e[:, 1]] * k, n[e[:, 0]] * (1 - k) + n[e[:, 1]] * k
    uv, out = project(p, cam, high)[0], np.stack([m @ np.asarray(cam["right"], float), -(m @ np.asarray(cam["up"], float))], 1)
    a, b = oval[:-1], oval[1:]
    t = np.clip(((uv[:, None] - a) * (b - a)).sum(2) / np.maximum(((b - a) ** 2).sum(1), 1e-9), 0, 1)
    near = np.linalg.norm(uv[:, None] - (a + t[..., None] * (b - a)), axis=2).min(1) * mm < 5
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    # The throat turns toward the camera again behind the chin, and the neck ends beside the jaw: neither is the outline of the face. The first is hidden, the second runs another way.
    small = high // 4
    far = nearest(x, quads, cam, small)
    i = np.clip((uv * small / high - out * 0.5).astype(int), 0, [far.shape[1] - 1, small - 1])
    near &= project(p, cam, high)[1] < far[i[:, 1], i[:, 0]] + HIDDEN
    along = np.stack([-(b - a)[:, 1], (b - a)[:, 0]], 1) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)[:, None]
    side = np.linalg.norm(uv[:, None] - (a + t[..., None] * (b - a)), axis=2).argmin(1)
    near &= np.abs((out * along[side]).sum(1)) > 0.75
    near &= (out * (uv - oval.mean(0))).sum(1) > 0
    return e[near], uv[near], out[near]


def ends(im: np.ndarray, uv: np.ndarray, out: np.ndarray, mm: float, reach: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """How many mm further out than `uv` the skin ends in a picture, and how sure that is: where the colours of the face, seen from 2 to 5 mm inside, give way to those outside of it."""
    o = np.arange(-5.0, 5.01, 0.1)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 0.15 / mm).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    q = (uv[:, None] + out[:, None] * o[None, :, None] / mm - 0.5).astype(np.float32)
    see = cv2.remap(lab, q[..., 0], q[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a, b = np.median(see[:, o < -2], 1)[:, None], np.median(see[:, o > 2], 1)[:, None]
    say = (np.linalg.norm(see - b, axis=2) - np.linalg.norm(see - a, axis=2)) / np.maximum(np.linalg.norm(a - b, axis=2), 4)
    gain = 2 * np.cumsum(say, 1) - say.sum(1, keepdims=True)
    ok = abs(o) <= reach
    k = gain[:, ok].argmax(1)
    sure = np.clip((np.linalg.norm(a - b, axis=2)[:, 0] - 8) / 12, 0, 1) * ((k > 0) & (k < ok.sum() - 1))
    found = o[ok][k]
    near = np.exp(-(((np.linalg.norm(uv[:, None] - uv[None], axis=2)) * mm / 5) ** 2)) * sure[None]
    order = np.argsort(found)
    run = np.cumsum(near[:, order], 1)
    return found[order][(run >= 0.5 * run[:, -1:]).argmax(1)], sure * np.minimum(near.sum(1), 1)  # the middle one of its neighbours: single hairs lie across the line


def other_body(at: np.ndarray, x: np.ndarray, cam: dict, mm: float) -> float:
    """How many mm the skin that a page shows (the place on the layout at every pixel) lies from where the points x say it should be. Right after a body is published a browser may still draw the last one,
    and all that was read from that would be wrong by what had just been put right."""
    from . import close_ups as C

    step = 12
    rows, cols = np.mgrid[step // 2 : at.shape[0] : step, step // 2 : at.shape[1] : step]
    place = at[rows, cols]
    ok = np.isfinite(place).all(-1)
    where = C.read(C.body().paint(np.asarray(x, np.float32), 1024), place[ok][None])[0]
    uv, _ = project(where.astype(float), cam, at.shape[0])
    far = np.linalg.norm(uv - np.stack([cols[ok] + 0.5, rows[ok] + 0.5], 1), axis=1) * mm
    far = far[np.isfinite(far)]
    return float(np.median(far)) if len(far) > 50 else np.inf


def told(who: str, name: str, cam: dict, lamp: dict, x: np.ndarray) -> dict:
    """One look at the page in the camera of the picture, and the points of the face in both."""
    from .face_traced import Front, Shot

    for _ in range(4):
        page = Front(who, None, "targets", HIGH, name)
        try:
            page.page.evaluate("([n,c])=>{beside.book[n].camera=c}", [name, cam])
            shot = Shot(page, name, {"camera": cam, "lamp": lamp})
        finally:
            page.close()
        off = other_body(shot.at, x, cam, shot.mm)
        if off < ANOTHER:
            break
        print(f"[onto_cast] the page still shows another body, {off:.2f} mm off; once more", flush=True)
        time.sleep(5)
    else:
        raise SystemExit("[onto_cast] the page does not show the body that is in the workspace: publish it first (actor.py --publish)")
    photo, ours = (np.rint(v).astype(np.uint8) for v in (shot.photo, shot.ours))
    return {"photo": photo, "ours": ours, "hers": points(photo), "here": points(ours), "mm": shot.mm}


def corners(skin, picture: Path, x: np.ndarray, cam: dict) -> np.ndarray:
    """Where a picture has CORNERS, in pixels of a picture HIGH pixels high."""
    from .eyelids import Portrait

    lens = Portrait(skin, picture, x, lambda *_: None, cam)
    return np.array([lens.found[np.flatnonzero(lens.marks == k)[0]] for k in CORNERS]) * HIGH / len(lens.image)


class Front:
    """What the picture from the front asks of a sculpt. x: the points as the page shows them, first: as they were sculpted, metres; seen: told(); eyes: corners().

    All is asked of the sculpt itself. Every time the whole way from there is solved, so what an earlier round did is found anew and not added to. The camera too is the one in which the sculpt lies best on the
    picture: a head that is turned by a degree shows a jaw that is a millimetre further to one side than eyes and mouth are, and that is not a crooked chin."""

    def __init__(self, x: np.ndarray, first: np.ndarray, skin, cam: dict, seen: dict, eyes: np.ndarray) -> None:
        self.first, self.skin, self.photo, self.mm = first, skin, seen["photo"], seen["mm"]
        hers, here = seen["hers"][:, :2], seen["here"][:, :2]
        tri, share = under(x, compute_vertex_normals(x, skin.tris), skin.tris, cam, HIGH, here[FEATURES])
        self.tri, self.share = np.r_[tri, np.repeat(np.array(CORNERS)[:, None], 3, 1)], np.r_[share, np.tile([1.0, 0, 0], (len(CORNERS), 1))]
        self.to = np.r_[hers[FEATURES], eyes]
        M = lined(here[:468], hers[:468], self.mm)
        self.jaw = here[list(JAW)] @ M[:, :2].T + M[:, 2]
        self.cam = aimed(self.at(first), self.to, WEIGH, cam, HIGH)
        for _ in range(4):
            pair, share, out, beyond, clear = self.outline(first)
            p, ok = (first[pair] * share[..., None]).sum(1), clear > 0.5
            if ok.sum() < 20:
                break
            goal = project(p, self.cam, HIGH)[0] + beyond[:, None] * out * [1, -1] / self.mm
            self.cam = aimed(np.r_[self.at(first), p[ok]], np.r_[self.to, goal[ok]], np.r_[WEIGH, clear[ok] * 0.5 * WEIGH.sum() / clear[ok].sum()], self.cam, HIGH)
        self.cam["metres_away"] = float(project(self.at(first), self.cam, HIGH)[1].mean())

    def at(self, p: np.ndarray) -> np.ndarray:
        return (p[self.tri] * self.share[..., None]).sum(1)

    def misses(self, x: np.ndarray, cam: dict | None = None) -> np.ndarray:
        """How far (mm) nose, lips and the corners of the eyes lie from where the picture has them."""
        return np.linalg.norm(project(self.at(x), cam or self.cam, HIGH)[0] - self.to, axis=1) * self.mm

    def outline(self, x: np.ndarray) -> tuple[np.ndarray, ...]:
        """The outline of cheeks, jaw and chin: pairs of points, its place between them, the way out (right, up), how many mm further out the picture has it, and how surely."""
        n = compute_vertex_normals(x, self.skin.tris)
        pair, place, out = rim(x, n, self.skin.quads, self.cam, HIGH, self.jaw, self.mm)
        beyond, clear = ends(self.photo, place, out, self.mm)
        clear = clear * np.where((beyond < 0) & (out[:, 1] < 0.55), 0.4, 1.0)  # skin outside of it is skin; hair inside of it may only lie over the cheek. None lies over the chin
        turns = (n[pair] * (np.asarray(self.cam["position"], float) - x[pair])).sum(2)
        return pair, np.stack([-turns[:, 1], turns[:, 0]], 1) / (turns[:, 0] - turns[:, 1])[:, None], out * [1, -1], beyond, clear

    def sideways(self, x: np.ndarray, d: np.ndarray) -> np.ndarray:
        """How far every point of the sculpt goes to the right and up, mm (n, 2): nothing at ears and throat, and where hair grows. x: the head as it is now, d: how far that has gone sideways."""
        first, skin = self.first, self.skin
        on = lambda k: np.asarray(skin.groups[k]) > 0.5
        ramp = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)
        low, behind = first[on("chin_region"), 1].min(), first[on("nose_region"), 2].max() - first[:, 2]
        still = 5 * np.maximum.reduce([on("ears") * 1.0, ramp(low - first[:, 1], 0.035, 0.065), ramp(behind, 0.11, 0.15), ramp(first[:, 1] - first[on("forehead_region"), 1].max(), -0.01, 0.01)])
        part = np.flatnonzero((first[:, 1] > low - 0.1) & (abs(first[:, 0] - first[on("nose_region"), 0].mean()) < 0.14))
        back = np.full(len(first), -1)
        back[part] = np.arange(len(part))
        uv, z = project(self.at(first), self.cam, HIGH)
        way = (self.to - uv) * (z * 2 * np.tan(np.radians(self.cam["fov_y_deg"]) / 2) / HIGH)[:, None] * [1000, -1000]
        pair, share, out, beyond, clear = self.outline(x)
        whole = beyond + ((d[pair] * share[..., None]).sum(1) * out).sum(1)
        ok = (back[pair] >= 0).all(1) & (abs(whole) < FURTHEST)
        rows = [(back[self.tri], np.stack([self.share * (k == 0), self.share * (k == 1)], 2), way[:, k], WEIGH) for k in (0, 1)]
        rows.append((back[pair[ok]], (share[..., None] * out[:, None])[ok], whole[ok], EDGE * clear[ok]))
        T, new = back[skin.tris], np.zeros((len(first), 2))
        new[part] = smoothest(first[part] * 1000, T[(T >= 0).all(1)], rows, still[part], SPREAD, ways=2)
        return new

    def moved(self, d: np.ndarray) -> np.ndarray:
        """That way in metres, in the plane of the picture."""
        return d[:, :1] / 1000 * np.asarray(self.cam["right"], float) + d[:, 1:] / 1000 * np.asarray(self.cam["up"], float)


def told(who: str, name: str, cam: dict, lamp: dict, x: np.ndarray) -> dict:
    """One look at the page in the camera of the picture, and the points of the face in both."""
    from .face_traced import Front, Shot

    for _ in range(4):
        page = Front(who, None, "targets", HIGH, name)
        try:
            page.page.evaluate("([n,c])=>{beside.book[n].camera=c}", [name, cam])
            shot = Shot(page, name, {"camera": cam, "lamp": lamp})
        finally:
            page.close()
        off = other_body(shot.at, x, cam, shot.mm)
        if off < ANOTHER:
            break
        print(f"[onto_cast] the page still shows another body, {off:.2f} mm off; once more", flush=True)
        time.sleep(5)
    else:
        raise SystemExit("[onto_cast] the page does not show the body that is in the workspace: publish it first (actor.py --publish)")
    photo, ours = (np.rint(v).astype(np.uint8) for v in (shot.photo, shot.ours))
    return {"photo": photo, "ours": ours, "hers": points(photo), "here": points(ours), "mm": shot.mm}


def asked(x: np.ndarray, first: np.ndarray, skin, cam: dict, seen: dict) -> tuple[dict, list[tuple], dict]:
    """The camera in which the face lies best on the picture, and what the picture then asks of the sculpt: rows for smoothest() with two ways, to the right and up, mm.

    x: the points as the page shows them, first: as they were sculpted. What is asked is the whole way from there, so what an earlier round did is found anew and not added to."""
    n, photo, mm = compute_vertex_normals(x, skin.tris), seen["photo"], seen["mm"]
    hers, here = seen["hers"][:, :2], seen["here"][:, :2]
    tri, share = under(x, n, skin.tris, cam, HIGH, here[FEATURES])
    at = lambda p: (p[tri] * share[..., None]).sum(1)
    off = lambda c: np.linalg.norm(project(at(x), c, HIGH)[0] - hers[FEATURES], axis=1) * mm
    new = aimed(at(x), hers[FEATURES], WEIGH, cam, HIGH)
    new["metres_away"] = float(project(at(x), new, HIGH)[1].mean())
    focal = 0.5 * HIGH / np.tan(np.radians(new["fov_y_deg"]) / 2)
    plane = lambda a, b, z: (a - b) * (z / focal)[:, None] * [1000, -1000]  # from b to a, mm to the right and up
    uv, z = project(at(first), new, HIGH)
    way = plane(hers[FEATURES], uv, z)
    rows = [(tri, np.stack([share * (k == 0), share * (k == 1)], 2), way[:, k], WEIGH) for k in (0, 1)]
    M = lined(here[:468], hers[:468], mm)
    pair, place, out = rim(x, n, skin.quads, new, HIGH, here[list(JAW)] @ M[:, :2].T + M[:, 2], mm)
    beyond, clear = ends(photo, place, out, mm)
    clear = clear * np.where((beyond < 0) & (out[:, 1] < 0.55), 0.4, 1.0)  # skin outside of it is skin; hair inside of it may only lie over the cheek. None lies over the chin
    turns = (n[pair] * (np.asarray(new["position"], float) - x[pair])).sum(2)
    half = np.stack([-turns[:, 1], turns[:, 0]], 1) / (turns[:, 0] - turns[:, 1])[:, None]
    out = out * [1, -1]
    (now, z), (then, _) = (project((p[pair] * half[..., None]).sum(1), new, HIGH) for p in (x, first))
    rows.append((pair, half[..., None] * out[:, None], beyond + (plane(now, then, z) * out).sum(1), EDGE * clear))
    return new, rows, {"was": off(cam), "off": off(new), "way": way, "beyond": beyond, "clear": clear, "place": place}


def sideways(first: np.ndarray, skin, cam: dict, rows: list[tuple]) -> np.ndarray:
    """How far every point of the sculpt goes, metres, in the plane of the picture: nothing at ears and throat, and where hair grows."""
    on = lambda k: np.asarray(skin.groups[k]) > 0.5
    ramp = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)
    low, behind = first[on("chin_region"), 1].min(), first[on("nose_region"), 2].max() - first[:, 2]
    still = 5 * np.maximum.reduce([on("ears") * 1.0, ramp(low - first[:, 1], 0.035, 0.065), ramp(behind, 0.11, 0.15), ramp(first[:, 1] - first[on("forehead_region"), 1].max(), -0.01, 0.01)])
    part = np.flatnonzero((first[:, 1] > low - 0.1) & (abs(first[:, 0] - first[on("nose_region"), 0].mean()) < 0.14))
    back = np.full(len(first), -1)
    back[part] = np.arange(len(part))
    T = back[skin.tris]
    rows = [tuple(v[(back[p] >= 0).all(1)] for v in (back[p], *more)) for p, *more in rows]
    d = np.zeros((len(first), 2))
    d[part] = smoothest(first[part] * 1000, T[(T >= 0).all(1)], rows, still[part], SPREAD, ways=2)
    return d[:, :1] / 1000 * np.asarray(cam["right"], float) + d[:, 1:] / 1000 * np.asarray(cam["up"], float)


def tied_again(who: str, home: Path, sha: str, moved: float) -> list[str]:
    """Hair and down were laid on the body before: where it has moved by less than ROOTED mm under them they still sit on it, and are only told which body it is now. Else they have to be made again."""
    from .settle_face import replaced

    done = []
    for name in ("hair.json", "face.json", "down.json"):
        file = home / name
        about = json.loads(file.read_text()) if file.is_file() else {}
        if moved <= ROOTED and about.get("glb_sha256", sha) != sha:
            about["glb_sha256"] = sha
            replaced(file, json.dumps(about).encode())
            done.append(name)
    return done


def as_baked(who: str) -> None:
    """The skin again as the sheets gave it. What was measured and painted onto it later was measured on another shape, and a part of it made up for that shape."""
    from .settle_face import WEB, replaced

    folder = WEB / "lab" / "skin" / who
    for file in sorted((folder / "baked").glob("*.webp")):
        replaced(folder / file.name, file.read_bytes())
    if (folder / "baked").is_dir():
        (folder / "toned.npy").unlink(missing_ok=True)


def settle(who: str, rounds: int) -> int:
    """Round after round until the face lies on the picture. Each time the body is published again, and her eyes are made again on it, since lids and brows follow the face."""
    from .eyes_make import origin
    from .settle_face import WEB

    (ws, tag), name = origin(who), " ".join(w.capitalize() if i == 0 else w for i, w in enumerate(who.split("-")))
    as_baked(who)
    run = lambda module, *a: sub.run([sys.executable, "-W", "ignore", "-m", f"{__package__}.{module}", *map(str, a)]).returncode
    for k in range(rounds):
        if k and run("onto_cast", who, "--check") == 0:
            return 0
        if run("onto_cast", who) or run("actor", ws, "--tag", tag, "--publish", name):
            raise SystemExit("[onto_cast] the face could not be laid onto the picture")
        about = json.loads((WEB / "actors" / who / "actor.json").read_text())
        moved = json.loads((ws / tag / "onto_cast.json").read_text())["scalp_mm"]
        if moved > ROOTED:
            print(f"[onto_cast] the scalp has moved by {moved} mm: her hair has to be laid again")
        tied_again(who, WEB / "lab" / "hair" / who, about["sha256"], moved)
        run("eyes_make", who)  # what it finds fault with it says, and settle_face.py goes on from there
    return run("onto_cast", who, "--check")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character")
    ap.add_argument("--check", action="store_true", help="measure only")
    ap.add_argument("--look", type=Path, help="a folder for the two pictures as they were compared")
    ap.add_argument("--settle", action="store_true", help="round after round until it lies on it, with body and eyes made again in between")
    ap.add_argument("--rounds", type=int, default=3, help="of --settle, at most")
    o = ap.parse_args()
    if o.settle:
        return settle(o.character, o.rounds)
    from . import onto_side
    from .detail import Fine
    from .eyes_make import PICTURES, origin, person
    from .form import shown
    from .model import Skin
    from .settle_face import WEB, replaced

    who, skin = o.character, Skin()
    (ws, tag), many = origin(who), len(skin.index)
    out, targets = ws / tag, WEB / "actors" / who / "targets.json"
    book = json.loads(targets.read_text())
    name = next((k for k in book if k.endswith("_cast")), None)
    if not name:
        raise SystemExit("[onto_cast] there is no picture this person was cast with")
    now, whole = (np.load(f) for f in (shown(out), out / "detail_rest.npy"))
    kind, now, whole = now.dtype, now.astype(np.float64), whole.astype(np.float64)
    x, first = now[:many], whole[:many]
    cam, lamp = book[name]["camera"], book[name]["lamp"]
    seen = told(who, name, cam, lamp, x)
    front = Front(x, first, skin, cam, seen, corners(skin, PICTURES / person(who) / f"{name}.png", first, cam))
    tell, edge = lambda v, *q: np.percentile(v, q).round(2).tolist(), lambda f: np.abs(f[3][f[4] > 0.5])
    if o.look:
        o.look.mkdir(parents=True, exist_ok=True)
        for k in ("photo", "ours"):
            cv2.imwrite(str(o.look / f"{k}.png"), seen[k][..., ::-1])

    deep, side, d = first, None, front.sideways(first, np.zeros((many, 2)))
    look = onto_side.picture_of(who)
    if look:
        photo = cv2.cvtColor(cv2.imread(str(look)), cv2.COLOR_BGR2RGB)
        with onto_side.page(who, name, lamp, len(photo)) as draw:
            side = onto_side.aim(x, first + front.moved(d), skin, photo, front.cam, draw, say=lambda v: print(v, flush=True))
    else:
        print("[onto_cast] there is no side view of this person: how deep the face is comes from the sculpt alone", flush=True)
    before = front.misses(x), edge(front.outline(x)), onto_side.misses(x, skin, front.cam, side) if side else np.zeros(1)
    say = lambda a, b, c: f"eyes, nose and lips {tell(a, 50, 90)}, outline from the front {tell(b, 50, 80)}, from the side {tell(c, 50, 90)}"
    print(f"[onto_cast] off, mm, half of it and most of it: {say(*before)}", flush=True)
    if o.check:
        said = (("features", tell(before[0], 90)[0], LIES), ("outline", tell(before[1], 80)[0], OUTLINE), ("outline from the side", tell(before[2], 90)[0], onto_side.LIES))
        bad = [f"{what} {v:.2f} mm off, allowed {most}" for what, v, most in said if v > most]
        print("GOOD" if not bad else "; ".join(bad))
        return int(bool(bad))

    way, h = np.zeros_like(first), np.zeros(many)
    for k in range(TURNS):
        half = 0.5 if k else 0.0  # from the second time on half of the last answer is kept, or the two swing to and fro under the chin
        base = first + front.moved(d)
        if side:
            way, more = onto_side.deepened(base, skin, front.cam, side)
            h = half * h + (1 - half) * more
        was, deep = deep, base + way * h[:, None] / 1000
        change = 1000 * np.linalg.norm(deep - was, axis=1).max()
        if change < STOPS:
            break
        d = half * d + (1 - half) * front.sideways(deep, d)
    size = 1000 * np.linalg.norm(deep - first, axis=1)
    after = front.misses(deep), edge(front.outline(deep)), onto_side.misses(deep, skin, front.cam, side) if side else np.zeros(1)
    print(f"[onto_cast] after {k + 1} turns ({change:.2f} mm in the last): {say(*after)}; the face goes {tell(size[size > 0.05], 50, 90, 99)} mm from the sculpt", flush=True)
    full = whole + Fine(skin).P @ (deep - first)
    np.save(out / "form_rest.npy", full.astype(kind))
    on = lambda k: np.asarray(skin.groups[k]) > 0.5
    rooted = (now[:, 1] > x[on("forehead_region"), 1].max()) | ((now[:, 1] > np.median(x[on("ears"), 1])) & (now[:, 2] < x[on("nose_region"), 2].max() - 0.103))  # where hair grows
    new = {**cam, **front.cam, "face_mm": tell(after[0], 50, 90)}
    said = {"picture": name, "camera": new, "off_mm": {k: tell(v, 50, 80, 90) for k, v in zip(("features", "outline", "side"), before)}, "left_mm": {k: tell(v, 50, 80, 90) for k, v in zip(("features", "outline", "side"), after)},
            "moved_mm": tell(size[size > 0.05], 50, 90, 99), "turned_deg": side and round(side["turned"], 1), "scalp_mm": round(float(1000 * np.linalg.norm(full - now, axis=1)[rooted].max()), 2)}
    (out / "onto_cast.json").write_text(json.dumps(said, indent=1))
    book[name]["camera"] = new
    if side:
        book[look.stem] = onto_side.shelved(look, targets.parent, onto_side.camera(side), lamp)
    replaced(targets, json.dumps(book).encode())
    print("[onto_cast] written; the actor has to be made again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
