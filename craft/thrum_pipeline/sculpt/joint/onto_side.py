"""Her head tied to the side view of the sheet she was cast with, as onto_cast.py ties it to the front.

From the front nobody can tell how far a nose stands out, or how a chin is rounded. onto_cast.py moves the face across its line of sight, and how deep it lies used to follow from its shade. That took
the glint on the tip of a nose for a flat one, and freckles for bumps: she lost two millimetres of her nose, got a hump on its bridge, an uneven cheek and no jaw, and from the front it all looked right.
The sheet shows her from the side as well, drawn in one go with the front and in the same light.

The two views are drawings and not photographs: brows, lips and chin lie up to a millimetre higher or lower in the one than in the other. So the front decides how high and how far to the side each
place lies, and the side decides how deep, lips by lips and chin by chin:
    outline   forehead, nose, lips and chin, and under the chin as far as the throat, where the front sees nothing at all
    inside    the corner of the mouth, which lies further back than an outline can tell (moves())
Depth always starts from the sculpt (detail_rest.npy), however often this is done, and nothing adds up from one time to the next. Scalp, ears and neck stay where they are: hair, and the way she holds
her head, are no part of this. Nor are the eyes, which lids and lashes are fitted to.

onto_cast.py calls aim() once and deepened() after every change to the front. The picture is <person>_side.png beside her other pictures (from_studio.py cuts it out): her head and her neck, nothing below. It is read by the program alone.
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from ..sparse_multires import compute_vertex_normals
from .smoothly import smoothest

AFAR = 1.5  # metres from the middle of the head to the camera: what a portrait is taken from, and a side view hardly tells
STEP = 0.5  # mm between two places of an outline
TURN, AWAY = 0.35, 5.0  # two places of two outlines are alike that run the same way (radians) and do not lie further from each other (mm)
HEIGHT = 7.0  # mm of outline over which the one view may be drawn taller or shorter than the other
SPREAD = 11.0  # mm beside the outline over which the face goes along
MOST = 9.0  # mm: no place goes further
FOUND = ("eyes", "brows", "nose", "above the lip", "lips")  # where the side view shows more than freckles and plain skin: this tells where it was taken from
INSIDE, SHARE = ("lips",), 0.12  # and this how deep the face is, each point of it by so much of what one of the outline counts
LIES = 0.6  # mm: nine tenths of the outline lie within this. Two readings of it differ by .2
SOFT = 1.6  # mm over which neighbouring places have to agree where they go
AGREE = 0.35  # mm: going there and back again ends that near to where it began, or the place was not found


def figure(im: np.ndarray) -> np.ndarray:
    """What is not the white wall, without what stands by itself."""
    on = (cv2.GaussianBlur(im, (0, 0), 1.5).min(2) < 226).astype(np.uint8)
    n, label, about, _ = cv2.connectedComponentsWithStats(on)
    return label == 1 + int(about[1:, 4].argmax()) if n > 1 else on > 0


def before_her(on: np.ndarray, step: float) -> np.ndarray:
    """The outline of her face from the top of the head to where the neck leaves the picture, a place every `step` pixels. She looks to the left."""
    line = max(cv2.findContours(np.pad(on.astype(np.uint8), 1), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)[:, 0].astype(float) - 1
    top, end = int(line[:, 1].argmin()), np.flatnonzero(line[:, 1] >= line[:, 1].max() - 1)
    end, n = int(end[line[end, 0].argmin()]), len(line)
    ways = [np.roll(line, -top, 0)[: (end - top) % n + 1], np.roll(line[::-1], -(n - 1 - top), 0)[: (top - end) % n + 1]]
    way = min(ways, key=lambda p: p[:, 0].mean())
    way = np.column_stack([gaussian_filter1d(way[:, k], 0.7 * step, mode="nearest") for k in (0, 1)])
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
    at = np.arange(0, far[-1], step)
    return np.column_stack([np.interp(at, far, way[:, k]) for k in (0, 1)])


def chin_of(im: np.ndarray) -> tuple[float, float, float] | None:
    """How low (pixels) her nose and her chin lie in a side view in which she looks to the left, and how sharply the nose stands out. Nothing where there is no chin: then she looks the other way."""
    on = figure(im)
    rows = np.flatnonzero(on.any(1))
    high, line = len(rows), before_her(on, len(rows) / 400)
    middle = np.flatnonzero((line[:, 1] > rows[0] + 0.25 * high) & (line[:, 1] < rows[0] + 0.7 * high))
    nose = middle[line[middle, 0].argmin()]
    ahead = np.minimum(np.arange(len(line)) + 24, len(line) - 1)
    back = (line[ahead] - line)[:, 0] / (24 * high / 400)  # how far it runs straight back over the next 24 places
    chin = np.flatnonzero((np.arange(len(line)) > nose + 24) & (back > 0.85))
    if not len(chin):
        return None
    sharp = (line[[max(nose - 12, 0), min(nose + 12, len(line) - 1)], 0].mean() - line[nose, 0]) / high
    return float(line[nose, 1]), float(line[chin[0] : chin[0] + 24, 1].max()), float(sharp)


def looks_left(im: np.ndarray) -> bool:
    a, b = (chin_of(v) for v in (im, im[:, ::-1]))
    if not a and not b:
        raise SystemExit("[onto_side] no chin was found in the side view")
    return bool(a) and (not b or a[2] > b[2])


def head_and_neck(im: np.ndarray) -> np.ndarray:
    """The picture down to a little below her throat: nothing of her shoulders, and nothing under them."""
    nose, chin, _ = chin_of(im if looks_left(im) else im[:, ::-1])
    return im[: int(min(chin + 0.18 * (chin - nose), len(im)))]


def runs(line: np.ndarray) -> np.ndarray:
    """Which way an outline runs at each place, in radians."""
    d = np.column_stack([gaussian_filter1d(line[:, k], 1.0 / STEP, order=1, mode="nearest") for k in (0, 1)])
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def alike(ours: np.ndarray, hers: np.ndarray, mm: float) -> np.ndarray:
    """For every place of our outline the number (with a fraction) of its counterpart on hers, in the same order: nose with nose, lip with lip."""
    a, b = runs(ours), runs(hers)
    b = b + 2 * np.pi * np.round((np.median(a) - np.median(b)) / (2 * np.pi))
    cost = np.minimum(((a[:, None] - b[None]) / TURN) ** 2 + (np.linalg.norm(ours[:, None] - hers[None], axis=2) * mm / AWAY) ** 2, 30.0)
    n, m, lag = *cost.shape, 0.6  # a place that is passed over, or waited at, costs a little more
    sums, came = np.empty((n, m)), np.ones((n, m), np.int8)
    sums[0], sums[:, 0] = cost[0], np.cumsum(cost[:, 0])
    for i in range(1, n):
        over, up, row = sums[i - 1, :-1], sums[i - 1, 1:] + lag, sums[i]
        straight, kind = np.minimum(over, up) + cost[i, 1:], np.where(over <= up, 0, 1)
        for j in range(1, m):
            left = row[j - 1] + lag + cost[i, j]
            row[j], came[i, j] = (left, 2) if left < straight[j - 1] else (straight[j - 1], kind[j - 1])
    i, j, of = n - 1, int(sums[n - 1].argmin()), [[] for _ in range(n)]
    while True:
        of[i].append(j)
        if i == 0:
            return gaussian_filter1d(np.array([np.mean(v) for v in of]), 1.0 / STEP, mode="nearest")
        i, j = i - (came[i, j] != 2), j - (came[i, j] != 1)


def placed(line: np.ndarray, at: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(at, np.arange(len(line)), line[:, k]) for k in (0, 1)])


def silhouette(x: np.ndarray, T: np.ndarray, cam: dict, high: int) -> np.ndarray:
    from .onto_cast import project

    on, p = np.zeros((high, round(high * cam["aspect"])), np.uint8), np.rint(project(x, cam, high)[0] * 16).astype(np.int32)
    for t in T:
        cv2.fillConvexPoly(on, p[t], 1, shift=4)
    return on > 0


def edge(x: np.ndarray, n: np.ndarray, quads: np.ndarray, cam: dict, high: int, line: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairs of points between which the skin turns away from the camera, how far between them (share of the second), and at which place of our own outline (a number of `line`)."""
    from .onto_cast import project

    e = np.unique(np.sort(np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0)
    f = (n * (np.asarray(cam["position"], float) - x)).sum(1)
    e = e[(f[e[:, 0]] > 0) != (f[e[:, 1]] > 0)]
    k = (f[e[:, 0]] / (f[e[:, 0]] - f[e[:, 1]]))[:, None]
    d, j = cKDTree(line).query(project(x[e[:, 0]] * (1 - k) + x[e[:, 1]] * k, cam, high)[0])
    near = d * mm < 0.8
    return e[near], k[near, 0], j[near]


def ways(x: np.ndarray, n: np.ndarray, front: dict, mouth: float) -> np.ndarray:
    """Which way each place may go: along the line of sight of the front view, which then sees no difference; and under the chin, of which the front shows nothing, straight out. mouth: height, metres."""
    from .face_traced import ramp

    look = np.asarray(front["position"], float) - x
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    below = np.flatnonzero((x[:, 1] < mouth) & (x[:, 1] > mouth - 0.15))  # neighbours have to go the same way, or a few millimetres under the chin leave ripples on the throat
    far, i = cKDTree(x[below]).query(x[below], k=min(80, len(below)), distance_upper_bound=0.016)
    many = np.r_[n[below], np.zeros((1, 3))][i]
    n = n.copy()
    n[below] = (many * (np.exp(-((np.minimum(far, 1) / 0.008) ** 2)) * ((many * n[below][:, None]).sum(2) > 0.2))[..., None]).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    under = (ramp(-n[:, 1], 0.5, 0.85) * ramp(mouth - x[:, 1], 0.004, 0.016))[:, None]
    way = look * (1 - under) + n * under
    return way / np.linalg.norm(way, axis=1, keepdims=True)


def straight(line: np.ndarray, out: np.ndarray, hers: np.ndarray, mm: float, reach: float = MOST + 4) -> tuple[np.ndarray, np.ndarray]:
    """How many mm straight out (or in) from each place of our outline hers lies, and whether it was met at all."""
    t = np.arange(-reach, reach + 0.05, 0.1)
    t = t[np.argsort(abs(t), kind="stable")]
    near = cKDTree(placed(hers, np.arange(0, len(hers) - 1, 0.2))).query((line[:, None] + out[:, None] * t[None, :, None] / mm).reshape(-1, 2))[0].reshape(len(line), -1) * mm < 0.15
    return t[near.argmax(1)], near.any(1)


def piece(line: np.ndarray, top: float, mouth: float, under: float = 75.0) -> np.ndarray:
    """An outline from this height (pixels) on, and no further than `under` mm past the lowest place of the chin."""
    flat = np.flatnonzero((line[:, 1] > mouth) & (abs(np.sin(runs(line))) < 0.5))  # it runs back there and no longer down
    return line[int((line[:, 1] >= top).argmax()) : (flat[0] if len(flat) else len(line)) + int(under / STEP)]


def asked_by_outline(x: np.ndarray, skin, way: np.ndarray, front: dict, s: dict) -> tuple[tuple, dict]:
    """What the outline of the side view (`s`, from aim()) asks of the points that make ours."""
    from .onto_cast import project

    side, high, hers, mm = (s[k] for k in ("cam", "high", "hers", "mm"))
    n = compute_vertex_normals(x, skin.tris)
    low_, high_ = (project(x[np.abs(x[:, 1] - y) < 0.004], side, high)[0][:, 1].mean() for y in (s["mouth"], s["top"]))
    line = piece(before_her(silhouette(x, s["T"], side, high), STEP / mm), high_, low_)
    hers = piece(hers, high_ - 4 / mm, low_, 90.0)
    to, place = placed(hers, alike(line, hers, mm)), np.arange(len(line))
    pairs, k, at = edge(x, n, skin.quads, side, high, line, mm)
    look = np.asarray(front["position"], float) - x
    faces = (n * look).sum(1) / np.linalg.norm(look, axis=1)
    faces, order = faces[pairs[:, 0]] * (1 - k) + faces[pairs[:, 1]] * k, np.argsort(at)
    past = np.flatnonzero((np.interp(place, at[order], gaussian_filter1d(faces[order], 2, mode="nearest")) <= 0.02) & (line[:, 1] > low_))
    chin = int(past[0]) if len(past) else len(line) - 1  # the last place that the front sees
    low = gaussian_filter1d((to - line)[:, 1], HEIGHT / STEP, mode="nearest")  # how much lower the side view has each place than the front allows; what lies under the chin goes along with it
    low[chin:] = low[chin]
    d = np.column_stack([gaussian_filter1d(line[:, c], 1.0 / STEP, order=1, mode="nearest") for c in (0, 1)])
    out = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)  # away from her: to the left of a line that runs down
    much = ((to - line - np.column_stack([np.zeros(len(low)), low])) * out).sum(1) * mm
    # Under the chin one place looks like the next: there it is the distance that counts. And from the throat down it is how she holds her head that differs, and not her shape.
    under, met = straight(line, out, hers - [0, low[chin]], mm)
    after = np.flatnonzero((place > chin + 15 / STEP) & (gaussian_filter1d(out[:, 1], 2.0 / STEP, mode="nearest") < 0.75))
    throat = int(after[0]) if len(after) else len(line) - 1
    share = np.clip((place - chin) * STEP / 8, 0, 1)
    much = much * (1 - share) + gaussian_filter1d(np.where(met, under, 0), 2.0 / STEP, mode="nearest") * share
    sure = np.where(place > chin, np.clip((throat - place) * STEP / 12, 0, 1) * np.maximum(1 - share, met), 1.0)
    # A millimetre along its way moves a point by so much across our outline.
    step = np.stack([way @ np.asarray(side["right"], float), -(way @ np.asarray(side["up"], float))], 1)
    does = (step[pairs] * out[at][:, None]).sum(2) * np.column_stack([1 - k, k])
    return (pairs, does, much[at], sure[at]), {"line": line, "to": to, "at": at, "chin": chin, "throat": throat}


def first_camera(x: np.ndarray, T: np.ndarray, hers: np.ndarray, shape: tuple[int, int], top: float, mouth: float) -> dict:
    """A camera that stands exactly beside her, to her left, and has her outline as large, and where, as the picture has it."""
    high, wide = shape
    middle = np.array([0.0, 0.5 * (top + mouth), float(x[:, 2].max()) - 0.06])
    cam = {"position": (middle + [AFAR, 0, 0]).tolist(), "right": [0.0, 0.0, -1.0], "up": [0.0, 1.0, 0.0], "back": [1.0, 0.0, 0.0], "fov_y_deg": float(2 * np.degrees(np.arctan(0.15 / AFAR))), "aspect": 1.0, "metres_away": AFAR}
    mm = 300 / 1500
    ours = before_her(silhouette(x, T, cam, 1500), STEP / mm) * mm
    rows = [750 * mm - 1000 * (y - middle[1]) for y in (top, mouth)]
    ours = piece(ours, *rows, 0.0)  # forehead to chin
    nose = ours[ours[:, 0].argmin()]
    on = hers[(hers[:, 1] > 0.15 * high) & (hers[:, 1] < 0.9 * high)]
    hers_nose, tree = on[on[:, 0].argmin()], cKDTree(hers)

    def put(q: np.ndarray, p: np.ndarray) -> np.ndarray:
        c, s = np.cos(q[1]) * np.exp(q[0]), np.sin(q[1]) * np.exp(q[0])
        return (p - nose) @ np.array([[c, s], [-s, c]]) + hers_nose + q[2:] * np.exp(q[0])

    off = lambda q: tree.query(put(q, ours))[0] / np.exp(q[0])  # mm of hers
    best = None
    for a in np.linspace(np.log(high / 420), np.log(high / 180), 14):
        for turn in (-0.12, 0.0, 0.12):
            r = least_squares(off, [a, turn, 0, 0], loss="soft_l1", f_scale=1.0, x_scale=[0.05, 0.05, 2, 2])
            if best is None or r.cost < best.cost:
                best = r
    size, turn = np.exp(best.x[0]), best.x[1]
    c, s = np.cos(turn), np.sin(turn)
    right, up = np.array([0, -s, -c]), np.array([0, c, -s])  # turned in the picture by `turn`, clockwise, she needs a camera turned the other way
    at = put(best.x, np.array([[150.0, 150.0]]))[0]  # where the middle of our picture comes to lie in hers, pixels
    move = (at - [wide / 2, high / 2]) / size / 1000
    position = middle + [AFAR, 0, 0] - right * move[0] + up * move[1]
    return {"position": position.tolist(), "right": right.tolist(), "up": up.tolist(), "back": [1.0, 0.0, 0.0], "fov_y_deg": float(2 * np.degrees(np.arctan(high / size / 2000 / AFAR))), "aspect": wide / high, "metres_away": AFAR}


def size_of(cam: dict, high: int) -> float:
    """Millimetres to a pixel, in the middle of the head."""
    return 2000 * np.tan(np.radians(cam["fov_y_deg"]) / 2) * cam["metres_away"] / high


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


def found(x: np.ndarray, skin, T: np.ndarray, page: dict, areas: tuple, cam: dict, high: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the side view has each point of her, as far as the same thing is seen on the page (drawn with the camera `cam`), and how surely."""
    from . import close_ups as C
    from .onto_cast import nearest, project

    mm = size_of(cam, high)
    move, sure = moves(page["ours"], page["photo"], mm)
    label = np.nan_to_num(C.read(C.areas_on(2048), page["at"], how=cv2.INTER_NEAREST)).astype(int)
    sure = sure * np.isin(label, [C.AREAS.index(a) + 1 for a in areas])
    uv, z = project(x, cam, high)
    look = np.asarray(cam["position"], float) - x
    lean = (compute_vertex_normals(x, skin.tris) * look).sum(1) / np.linalg.norm(look, axis=1)
    small = high // 2
    far = nearest(x, skin.quads[(x[skin.quads][..., 1] > x[T][..., 1].min()).all(1)], cam, small)
    i = np.clip((uv * small / high).astype(int), 0, [far.shape[1] - 1, small - 1])
    pick = lambda im: cv2.remap(im.astype(np.float32), uv[:, 0].astype(np.float32)[None], uv[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR, borderValue=0)[0]
    w = pick(sure) * np.clip((lean - 0.05) / 0.25, 0, 1) * (z < far[i[:, 1], i[:, 0]] + 0.002)
    return uv + np.stack([pick(move[..., k]) for k in (0, 1)], 1), np.where(w > 0.4, w, 0)


def beside(x: np.ndarray, skin, photo: np.ndarray, cam: dict | None = None) -> dict:
    """What a side view shows of a head. x: its points, metres; cam: where the view was taken from, as the page has it. Where she looks to the right, all is done as in a mirror: a camera whose right is its left."""
    on = lambda k: np.asarray(skin.groups[k]) > 0.5
    left, high, at = looks_left(photo), len(photo), x[skin.tris]
    # How high the bare forehead ends, where the lower lip does (between the lips an outline runs back as it does under a chin), and the lowest place of the chin.
    top, mouth, low = x[on("forehead_region"), 1].max() - 0.006, x[on("lower_lip"), 1].min() - 0.002, x[on("chin_region"), 1].min()
    s = {"high": high, "top": top, "mouth": mouth, "low": low, "left": left, "T": skin.tris[((at[..., 1] > low - 0.15) & (abs(at[..., 0]) < 0.13)).all(1)]}
    s["photo"] = photo if left else photo[:, ::-1]
    s["shape"] = figure(s["photo"])
    return seen_by(s, cam if left else {**cam, "right": (-np.array(cam["right"])).tolist()}) if cam else s


def seen_by(s: dict, cam: dict) -> dict:
    """The same from another camera: what a millimetre is, and her outline in steps of it."""
    mm = size_of(cam, s["high"])
    return {**s, "cam": cam, "mm": mm, "hers": before_her(s["shape"], STEP / mm), "turned": float(np.degrees(np.arctan2(cam["back"][0], cam["back"][2])))}


def aim(x: np.ndarray, skin, photo: np.ndarray, front: dict, draw, say=print) -> dict:
    """Where the side view was taken from, and what it shows of her. x: the points of the model as the page shows them, metres. draw(camera) gives the page in that camera: {"ours", "at"}."""
    from .onto_cast import aimed, project

    s = beside(x, skin, photo)
    left, high, photo = s["left"], s["high"], s["photo"]
    way = ways(x, compute_vertex_normals(x, skin.tris), front, s["mouth"])
    cam = first_camera(x * [1 if left else -1, 1, 1], s["T"], before_her(s["shape"], max(1.0, high / 600)), photo.shape[:2], s["top"], s["mouth"])
    if not left:
        cam |= {k: (np.array(cam[k]) * [-1, 1, 1]).tolist() for k in ("position", "right", "up", "back")}

    def drawn(c: dict) -> dict:
        page = draw(c if left else {**c, "right": (-np.array(c["right"])).tolist()})
        return {"photo": photo, **{k: v if left else v[:, ::-1] for k, v in page.items()}}

    for _ in range(3):
        to, sure = found(x, skin, s["T"], drawn(cam), FOUND, cam, high)
        if (sure > 0).sum() < 60:
            raise SystemExit("[onto_side] page and side view do not have enough in common to be laid on each other")
        for _ in range(2):  # with what is found inside the face and its outline together, or forehead and chin lean
            (pairs, _, _, _), a = asked_by_outline(x, skin, way, front, seen_by(s, cam))
            q = a["at"] < a["chin"]
            p, i = x[pairs[q]].mean(1), sure > 0
            goal = project(p, cam, high)[0] + (a["to"] - a["line"])[a["at"][q]]
            cam = aimed(np.r_[x[i], p], np.r_[to[i], goal], np.r_[sure[i], np.full(len(p), sure[i].sum() / max(len(p), 1))], cam, high)
            cam["metres_away"] = float(np.linalg.norm(np.asarray(cam["position"]) - x[i].mean(0) * [0, 1, 1]))
    to, sure = found(x, skin, s["T"], drawn(cam), INSIDE, cam, high)
    s = seen_by(s, cam) | {"to": to, "sure": sure}
    say(f"[onto_side] the side view was taken from {s['turned']:.1f} degrees")
    return s


def camera(s: dict) -> dict:
    """The camera of the side view as the page wants it, whichever way she looks."""
    return s["cam"] if s["left"] else {**s["cam"], "right": (-np.array(s["cam"]["right"])).tolist()}


def misses(x: np.ndarray, skin, front: dict, s: dict) -> np.ndarray:
    """How far (mm) each place of her outline lies from that of the side view."""
    (_, _, much, sure), _ = asked_by_outline(x, skin, ways(x, compute_vertex_normals(x, skin.tris), front, s["mouth"]), front, s)
    return np.abs(much[sure > 0.5])


def deepened(base: np.ndarray, skin, front: dict, s: dict, rounds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Which way each point goes, and how far in mm, for a head (`base`, as deep as it was sculpted) to be as deep as the side view has it."""
    from .face_traced import ramp
    from .onto_cast import project

    on = lambda k: np.asarray(skin.groups[k]) > 0.5
    way = ways(base, compute_vertex_normals(base, skin.tris), front, s["mouth"])
    behind = base[on("nose_region"), 2].max() - base[:, 2]  # the tip of the nose
    still = np.maximum.reduce([on("ears") * 1.0, on("eye_sockets") * 1.0, ramp(s["low"] - 0.045 - base[:, 1], 0, 0.035), ramp(behind, 0.10, 0.15) * (base[:, 1] > s["low"]), ramp(behind, 0.15, 0.18),
                               ramp(base[:, 1] - s["top"] - 0.002, 0, 0.012)])
    part = np.flatnonzero((base[:, 1] > s["low"] - 0.18) & (abs(base[:, 0]) < 0.14))
    back = np.full(len(base), -1)
    back[part] = np.arange(len(part))
    t = back[skin.tris]
    t, h = t[(t >= 0).all(1)], np.zeros(len(base))
    across = way @ np.asarray(s["cam"]["right"], float)
    other = cKDTree(skin.v0.numpy() * [-1, 1, 1]).query(skin.v0.numpy())[1]  # the same place on the other side, of which a side view says nothing: both corners of a mouth go the same way
    seen = np.flatnonzero((s["sure"] > 0) & (back >= 0) & (back[other] >= 0))
    for _ in range(rounds):
        y = base + way * h[:, None] / 1000
        (pairs, does, much, firm), _ = asked_by_outline(y, skin, way, front, s)
        free = (still[pairs].max(1) < 0.9) & (back[pairs] >= 0).all(1)
        off = (s["to"][seen] - project(y[seen], s["cam"], s["high"])[0])[:, 0] * s["mm"]
        ok = abs(off) < 4
        i = seen[ok]
        inside = across[i][:, None], off[ok] + across[i] * h[i], SHARE * s["sure"][i]
        new = smoothest(base[part] * 1000, t, [(back[pairs[free]], does[free], (much + (does * h[pairs]).sum(1))[free], firm[free]), (back[i][:, None], *inside), (back[other[i]][:, None], *inside)], 0.5 * still[part], SPREAD)
        h = np.zeros(len(base))
        h[part] = np.clip(new, -MOST, MOST)
    return way, h


def picture_of(who: str) -> Path | None:
    """The side view of the sheet somebody was cast with."""
    from .eyes_make import PICTURES, person

    file = PICTURES / person(who) / f"{person(who)}_side.png"
    return file if file.is_file() else None


@contextlib.contextmanager
def page(who: str, name: str, lamp: dict, high: int, sculpt: bool = False):
    """The page without hair, drawn beside her, as she is published or as she was sculpted: the light of the picture `name` comes round with the camera, as on the sheet, where every view has the same lamps before it."""
    from . import close_ups as C
    from .hair_sides import turned

    class Bare(C.Close):
        extra = "&only=skin,eyes,clothing&fine=1" + ("&head=shaved" if sculpt else "")

    shown = Bare(who, None, "targets", high, name)

    def draw(cam: dict) -> dict:
        shown.page.evaluate("([n,c])=>{Object.assign(beside.book[n],{camera:c,pupils:null,view:'side'})}", [name, cam])
        ours = shown.draw(name, turned(lamp, float(np.degrees(np.arctan2(cam["back"][0], cam["back"][2])))), 0.8)[1]
        return {"ours": ours, "at": shown.where()}

    try:
        yield draw
    finally:
        shown.close()


def shelved(file: Path, home: Path, cam: dict, lamp: dict) -> dict:
    """The side view as an entry of targets.json, so that it can be laid beside her on the page like her other pictures."""
    from .hair_sides import turned

    im = cv2.imread(str(file))
    (home / "targets").mkdir(exist_ok=True)
    cv2.imwrite(str(home / "targets" / f"{file.stem}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"picture": f"targets/{file.stem}.jpg", "from": str(file), "light": "Photograph", "view": "side", "camera": cam, "lamp": turned(lamp, float(np.degrees(np.arctan2(cam["back"][0], cam["back"][2]))))}
