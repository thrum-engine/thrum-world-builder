"""Lay the face of a sculpt exactly onto the picture its person was cast with.

    python -m thrum_pipeline.sculpt.joint.onto_cast <id> [--check] [--look folder]      one round
    python -m thrum_pipeline.sculpt.joint.onto_cast <id> --settle                       as many as it takes, with the body and her eyes made again in between: about four minutes each

A sculpt follows sheets that were drawn again from that picture, and each drawing moved something: a corner of the eye by .7 mm, the chin by one, the mouth by one. Every step after it measured itself
against a picture that had been bent onto the sculpt first, so each part looked right and the face was somebody else's. Here nothing is bent but the sculpt.

The page is drawn in the camera of the picture. Skin, freckles, brows and lips are hers in both, so for every place of the page one can find where it lies in the picture. First one camera for the whole
face is found from that, since a camera a little too far away makes everything wrong at once. What is left is how the face has to change: it is solved on the body model's own points, in the plane of
the picture only, as the smoothest change that brings every place where it belongs, and fades out toward ears and neck. How far everything stands out follows from the shade (shaded.py).

Writes `form_rest.npy` (form.shown() is what everybody after it reads), `onto_cast.json` and the new camera in targets.json. Eyeballs are no skin: lids_open.py brings the lids onto the picture.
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
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from ..sparse_multires import compute_vertex_normals
from .skin_tone import undone

HIGH = 2431  # pixels: about eight to a millimetre of face
SOFT = 1.6  # mm over which neighbouring places have to agree where they go
AGREE = 0.35  # mm: going there and back again ends that near to where it began, or the place was not found
STIFF = 60.0  # how much smoothness counts against the picture; features of about a centimetre still move by themselves
STILL = 0.02  # a place nobody sees stays where it is, this much
LOOSE, PULL = (1.5, 7.0), 4.0  # mm from the outline, within which a pattern says less and less; and how much more a point of the outline counts than one of them: there are few
OUTLINE = 0.6  # mm: four fifths of the outline of jaw and chin lie within this
ANOTHER = 0.16  # mm: a page that shows the same body comes out .09 off, for so well the layout can be read; one round earlier it was .3
ENOUGH = 0.25  # mm: what two readings of one face differ by
WING = 0.75  # of the nose's half width: what turns away further out is the edge of a wing, and further in a nostril
ROOTED = 1.5  # mm: as far as the scalp may move under hair that was laid before
HIDDEN = 0.016  # m: an outline further behind the first thing in its way than this is hidden by it. Half a millimetre inside of its own outline a chin is some 6 mm nearer
BESIDE = 0.4  # mm inside the outline of the face that still count: jaw and cheekbones are judged by their outline more than by anything else
EYES = ((33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7), (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249))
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


def prepared(im: np.ndarray, mm: float) -> np.ndarray:
    """What both pictures have in common: lines, freckles, edges, all about equally strong, whatever the light."""
    L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    g = L[..., 0] - 0.6 * L[..., 2]
    low = cv2.GaussianBlur(g, (0, 0), 4 / mm)
    return np.clip((g - low) / (np.sqrt(cv2.GaussianBlur((g - low) ** 2, (0, 0), 5 / mm)) + 1.2) * 42 + 128, 0, 255).astype(np.uint8)


def moves(page: np.ndarray, photo: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel of the page how far off it lies in the picture, in pixels, and how sure that is, 0 to 1."""
    a, b = prepared(photo, mm), prepared(page, mm)
    d = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    d.setFinestScale(1)
    d.setPatchSize(16)
    d.setPatchStride(4)
    d.setVariationalRefinementIterations(8)
    f, g = d.calc(b, a, None), d.calc(a, b, None)
    y, x = np.mgrid[: a.shape[0], : a.shape[1]].astype(np.float32)
    back = cv2.remap(g, x + f[..., 0], y + f[..., 1], cv2.INTER_LINEAR)
    w = np.exp(-((np.linalg.norm(f + back, axis=2) * mm / AGREE) ** 2)).astype(np.float32)
    sure = cv2.GaussianBlur(w, (0, 0), SOFT / mm)
    return np.dstack([cv2.GaussianBlur(f[..., k] * w, (0, 0), SOFT / mm) for k in (0, 1)]) / np.maximum(sure, 1e-3)[..., None], sure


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


def changed(x: np.ndarray, quads: np.ndarray, off: np.ndarray, sure: np.ndarray, right: np.ndarray, up: np.ndarray, still: np.ndarray, stiff: float = STIFF) -> np.ndarray:
    """The smoothest move of all points (same unit as `off`) that takes each place as far to the right and up as the picture asks, where it is sure."""
    n = len(x)
    e = np.unique(np.sort(np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
    A = sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    L = sp.identity(n) - sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    S = stiff * (L.T @ L) + sp.diags(np.maximum(still, 1e-6))
    out = np.zeros((n, 3))
    for axis, k in ((right, 0), (up, 1)):
        out += spsolve((S + sp.diags(sure)).tocsc(), sure * off[:, k])[:, None] * axis
    return out


def inside(p: np.ndarray, ids: tuple[int, ...], shape: tuple[int, int], grow: int = 0) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.rint(p[list(ids)]).astype(np.int32)], 1)
    return (cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=grow) if grow >= 0 else cv2.erode(m, np.ones((3, 3), np.uint8), iterations=-grow)) > 0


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


def wings(x: np.ndarray, T: np.ndarray, hold: np.ndarray, cam: dict, high: int, nose: np.ndarray, mm: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The line along which each wing of the nose meets the cheek, as the camera sees it: places in the picture from top to bottom, and the way out of the nose at each. x, T: the finest skin; hold: what belongs to
    the nostrils and the like; nose: the pixels of it."""
    n, look = compute_vertex_normals(x, T), np.asarray(cam["position"], float) - x
    lean = (n * look).sum(1) / np.linalg.norm(look, axis=1)
    uv, z = project(x, cam, high)
    i = np.floor(uv).astype(int)
    ok = ((i >= 0) & (i < [nose.shape[1], nose.shape[0]])).all(1) & (hold < 0.05)
    near = cv2.dilate(nose.astype(np.uint8), np.ones((3, 3)), iterations=round(1.5 / mm)) > 0
    ok[ok] = near[i[ok, 1], i[ok, 0]]
    if not ok.any():
        return []
    ok &= (z < np.median(z[ok & (lean > 0.5)]) + 0.04) & (lean < 0.3)
    middle, out = np.median(np.nonzero(nose)[1]), []
    for side in (-1, 1):
        d = side * (uv[:, 0] - middle)
        on = ok & (d > 0)
        if on.sum() < 30:
            continue
        on &= d > WING * np.percentile(d[on], 98)
        rows = np.arange(np.percentile(uv[on, 1], 2), np.percentile(uv[on, 1], 98), 0.25 / mm)
        w = np.exp(-0.5 * ((uv[on, 1][None] - rows[:, None]) * mm / 0.35) ** 2)
        line = np.column_stack([(w @ uv[on, 0]) / np.maximum(w.sum(1), 1e-9), rows])
        line[:, 0] = gaussian_filter1d(line[:, 0], 1.5, mode="nearest")
        t = np.gradient(line, axis=0)
        way = np.column_stack([t[:, 1], -t[:, 0]])
        way *= np.sign(way[:, 0] * side)[:, None] / np.linalg.norm(way, axis=1, keepdims=True)
        out.append((line, way))
    return out


def crossing(im: np.ndarray, line: np.ndarray, way: np.ndarray, mm: float, reach: tuple[float, float] = (-2.2, 1.6)) -> tuple[np.ndarray, np.ndarray]:
    """How far from the line, in mm along `way`, a picture has the edge between wing and cheek, and how plainly: a dark line, or the step from the shaded wing to the lighter cheek. It moves little from one place to
    the next."""
    o = np.arange(reach[0] - 1.2, reach[1] + 1.21, 0.05)
    y = np.log(np.maximum(undone(cv2.GaussianBlur(im, (0, 0), 0.1 / mm)) @ np.float32([0.2126, 0.7152, 0.0722]), 2e-3)).astype(np.float32)
    q = (line[:, None] + way[:, None] * o[None, :, None] / mm - 0.5).astype(np.float32)
    v = gaussian_filter1d(cv2.remap(y, q[..., 0], q[..., 1], cv2.INTER_LINEAR), 1.5, axis=0)
    mean = lambda a, b: np.mean([np.roll(v, -round(k / 0.05), 1) for k in np.arange(a, b + 0.01, 0.1)], 0)
    score = np.maximum(np.minimum(mean(0.4, 0.7), mean(-0.7, -0.4)) - mean(-0.1, 0.1), 0) + 0.25 * np.maximum(mean(0.2, 0.9) - mean(-0.9, -0.2), 0) + 0.25 * np.maximum(mean(0.1, 0.3) - mean(-0.3, -0.1), 0)
    ok = (o >= reach[0]) & (o <= reach[1])
    o, score = o[ok], score[:, ok] - 0.004 * o[ok] ** 2
    jump = 6.0 * (o[:, None] - o[None]) ** 2
    cost, back = -score[0], []
    for g in score[1:]:
        all_ = cost[None] + jump
        back.append(all_.argmin(1))
        cost = all_.min(1) - g
    k = [int(cost.argmin())]
    for b in back[::-1]:
        k.append(int(b[k[-1]]))
    k = np.array(k[::-1])
    return o[k], np.clip((score[np.arange(len(k)), k] - 0.04) / 0.08, 0, 1) * ((k > 0) & (k < len(o) - 1))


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


def told(who: str, name: str, cam: dict, lamp: dict, x: np.ndarray, n: np.ndarray) -> dict:
    """One look at the page in the camera of the picture: where the picture has each point of the skin it sees."""
    from .face_traced import Front, Shot

    for again in range(4):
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
    return {**read(*(np.rint(v).astype(np.uint8) for v in (shot.photo, shot.ours)), cam, x, n), "shot": shot}


def read(photo: np.ndarray, ours: np.ndarray, cam: dict, x: np.ndarray, n: np.ndarray) -> dict:
    high, wide = photo.shape[:2]
    mm = 2 * np.tan(np.radians(cam["fov_y_deg"]) / 2) * cam["metres_away"] * 1000 / high
    a, b = points(photo), points(ours)
    M = lined(b[:468], a[:468], mm)
    near = cv2.warpAffine(ours, M, (wide, high), flags=cv2.INTER_CUBIC, borderValue=(250, 250, 250))
    move, sure = moves(near, photo, mm)
    q = b @ M[:, :2].T + M[:, 2]
    face = inside(q, OVAL, photo.shape[:2], -int(BESIDE / mm))
    for ids in EYES:
        face &= ~inside(q, ids, photo.shape[:2], int(1.2 / mm))
    uv, z = project(x, cam, high)
    at = uv @ M[:, :2].T + M[:, 2]
    look = np.asarray(cam["position"], float) - x
    facing = (n * look).sum(1) / np.linalg.norm(look, axis=1)
    pick = lambda im: cv2.remap(im.astype(np.float32), at[:, 0].astype(np.float32)[None], at[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=0)[0]
    w = pick(sure * face) * np.clip((facing - 0.03) / 0.25, 0, 1)
    return {"to": at + np.stack([pick(move[..., k]) for k in (0, 1)], 1), "sure": w, "uv": uv, "depth": z, "mm": mm, "photo": photo, "ours": ours, "points": (a, b), "M": M}


def project_line(t: dict, ids: tuple[int, ...]) -> np.ndarray:
    """Points of the face as found on the page, put where the picture has them."""
    return t["points"][1][list(ids)] @ t["M"][:, :2].T + t["M"][:, 2]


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
    from . import shaded
    from .close_ups import AREAS
    from .detail import Fine
    from .eyes_make import origin
    from .form import shown
    from .model import Skin
    from .settle_face import WEB, replaced

    who, skin = o.character, Skin()
    ws, tag = origin(who)
    out, targets = ws / tag, WEB / "actors" / who / "targets.json"
    book = json.loads(targets.read_text())
    name = next((k for k in book if k.endswith("_cast")), None)
    if not name:
        raise SystemExit("[onto_cast] there is no picture this person was cast with")
    full = np.load(shown(out))
    x = full[: len(skin.index)].astype(np.float64)
    n = compute_vertex_normals(x, skin.tris)
    cam, lamp = book[name]["camera"], book[name]["lamp"]
    t = told(who, name, cam, lamp, x, n)
    on = t["sure"] > 0.3
    if on.sum() < 500:
        raise SystemExit("[onto_cast] page and picture do not have enough in common to be laid on each other")
    far = lambda c: np.linalg.norm(project(x[on], c, HIGH)[0] - t["to"][on], axis=1) * t["mm"]
    new = aimed(x[on], t["to"][on], t["sure"][on], cam, HIGH)
    new["metres_away"] = float(np.average(project(x[on], new, HIGH)[1], weights=t["sure"][on]))
    print(f"[onto_cast] face against the picture, mm 50/90/99 %: {np.percentile(far(cam), [50, 90, 99]).round(2)} as it was, {np.percentile(far(new), [50, 90, 99]).round(2)} with the camera found anew "
          f"({1000 * (new['metres_away'] - cam['metres_away']):+.0f} mm nearer or further, turned {np.degrees(np.arccos(np.clip(np.dot(new['back'], cam['back']), -1, 1))):.2f} deg)", flush=True)
    uv, z = project(x, new, HIGH)
    f = 0.5 * HIGH / np.tan(np.radians(new["fov_y_deg"]) / 2)
    off = (t["to"] - uv) * (z / f)[:, None] * [1, -1]
    chin = x[on, 1].min()
    still = STILL + 1.0 * np.clip((chin - 0.035 - x[:, 1]) / 0.03, 0, 1) + 0.3 * np.clip((x[on, 2].max() - 0.13 - x[:, 2]) / 0.03, 0, 1)
    # An outline shows itself as a step of colour and not as a pattern that has moved, so it is read for itself.
    pair, at, way = rim(x, n, skin.quads, new, HIGH, project_line(t, JAW), t["mm"])
    beyond, clear = ends(t["photo"], at, way, t["mm"])
    clear *= np.where((beyond < 0) & (way[:, 1] < 0.55), 0.4, 1.0)  # skin outside of it is skin; hair inside of it may only lie over the cheek. None lies over the chin
    # Right beside an outline freckles and lines are squeezed together, and what is found there by its pattern is not to be held against the outline itself.
    firm = clear > 0.5
    if firm.any():
        away = cKDTree(at[firm]).query(uv)[0] * t["mm"]
        t["sure"] = t["sure"] * np.clip((away - LOOSE[0]) / (LOOSE[1] - LOOSE[0]), 0.03, 1)
    for k in (0, 1):
        i, most = pair[:, k], clear > 0
        i, v, c = i[most], (way * beyond[:, None])[most] * [1, -1] / 1000, clear[most]
        along = (off[i] * (way[most] * [1, -1])).sum(1)[:, None] * way[most] * [1, -1]
        off[i] += c[:, None] * (v - along)
        t["sure"][i] = np.maximum(t["sure"][i], PULL * c)
    print(f"[onto_cast] outline of cheeks and jaw: {np.percentile(beyond[clear > 0.3], [10, 50, 90]).round(2)} mm further out in the picture, read at {int((clear > 0.3).sum())} places", flush=True)
    fine, shot, before = Fine(skin), t["shot"], full.astype(float)
    hold, edges = shaded.held(skin, fine), []
    for line, side in wings(before, fine.tris, hold, cam, HIGH, shot.area == AREAS.index("nose") + 1, shot.mm):
        (hers, clear_), (ours_, clear0) = (crossing(im, line, side, shot.mm) for im in (shot.photo, shot.ours))
        edges.append(line)
        move, c = np.clip(hers - ours_, -1.0, 1.0), clear_ * clear0
        apart, j = cKDTree(line).query(uv)
        w = np.exp(-0.5 * (apart * shot.mm / 0.6) ** 2) * c[j] * (apart * shot.mm < 1.5) * (z < np.median(z[on]) + 0.05) * (hold[: len(x)] < 0.05)
        way_ = side[j] * [1, -1]
        off += w[:, None] * (move[j] / 1000 - (off * way_).sum(1))[:, None] * way_
        t["sure"] = np.maximum(t["sure"], PULL * w)
        print(f"[onto_cast] a wing of the nose meets the cheek {np.percentile(move[c > 0.3], [10, 50, 90]).round(2) if (c > 0.3).any() else 0} mm further out in the picture, read at {int((c > 0.3).sum())} of {len(line)} places", flush=True)
    d = changed(x, skin.quads, off, t["sure"], np.asarray(new["right"], float), np.asarray(new["up"], float), still)
    after = np.linalg.norm(project((x + d)[on], new, HIGH)[0] - t["to"][on], axis=1) * t["mm"]
    size = np.linalg.norm(d, axis=1) * 1000
    print(f"[onto_cast] the face changes by {np.percentile(size[on], [50, 90, 99]).round(2)} mm; then it is off by {np.percentile(after, [50, 90, 99]).round(2)}", flush=True)
    if o.look:
        o.look.mkdir(parents=True, exist_ok=True)
        np.savez(o.look / "onto_cast.npz", rim=at, way=way, beyond=beyond, clear=clear, x=x, d=d, sure=t["sure"], to=t["to"], off=off, points_photo=t["points"][0], points_page=t["points"][1])
        for k in ("photo", "ours"):
            cv2.imwrite(str(o.look / f"{k}.png"), t[k][..., ::-1])
    mask = shaded.asked_of(shot)
    photo, ours = (shaded.even(im, mask, shot.mm) for im in (shot.photo, shot.ours))
    deep, shade = shaded.solved(before + fine.P @ d, before, fine, new, cam, lamp, photo, ours, hold, HIGH, say=lambda v: print(v, flush=True))
    deep, _ = shaded.eased(deep, fine.tris, new, HIGH, edges, shaded.unlined(shot, edges) if edges else np.zeros((1, 1), bool), hold, shot.mm, say=lambda v: print(v, flush=True))
    left, line = float(np.percentile(far(new), 90)), float(np.percentile(np.abs(beyond[clear > 0.5]), 80))
    if o.check:
        bad = [f"{what} {v:.2f} mm off, allowed {most}" for what, v, most in (("features", left, 2 * ENOUGH), ("outline", line, OUTLINE)) if v > most]
        print("GOOD" if not bad else "; ".join(bad))
        return int(bool(bad))
    np.save(out / "form_rest.npy", deep.astype(full.dtype))
    new["face_mm"] = np.percentile(after, [50, 90]).round(2).tolist()
    (out / "onto_cast.json").write_text(json.dumps({"picture": name, "camera": {**book[name]["camera"], **new}, "off_mm": np.percentile(far(new), [50, 90, 99]).round(2).tolist(), "moved_mm": np.percentile(size[on], [50, 90, 99]).round(2).tolist(), "outline_mm": round(line, 2), "shade": shade, "scalp_mm": round(float(size[x[:, 1] > x[:, 1].max() - 0.09].max()), 2), "left_mm": np.percentile(after, [50, 90, 99]).round(2).tolist()}, indent=1))
    book[name]["camera"] = {**book[name]["camera"], **new}
    replaced(targets, json.dumps(book).encode())
    print("[onto_cast] written; the actor has to be made again")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
