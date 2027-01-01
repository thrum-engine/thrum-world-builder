"""What each picture of a film shows: joints, hands, face, which garment every pixel belongs to, and the outlines between them.

Everything is found picture by picture and kept with its own sureness. Smoothing is the solver's business.
"""

from __future__ import annotations

import json
import subprocess as sp
from pathlib import Path

import cv2
import numpy as np

from ....contract import ROOT
from .recording import current, measurement, writing

MODELS = ROOT / ".cache"
NONE, SHIRT, RIGHT, LEFT, SKIN, HAIR = range(6)  # RIGHT and LEFT: that leg's half of the leggings
cv2.setNumThreads(2)


def film(path: Path) -> tuple[np.ndarray, float]:
    s = json.loads(sp.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(path)], capture_output=True, check=True).stdout)["streams"][0]
    a, b = map(int, s["r_frame_rate"].split("/"))
    raw = sp.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, s["height"], s["width"], 3), a / b


def _task(kind: str, **more):
    from mediapipe.tasks.python import BaseOptions, vision

    path = {"Pose": "body83/pose_landmarker_full.task", "Hand": "body83/hand_landmarker.task", "Face": "face_landmarker.task"}[kind]
    return getattr(vision, kind + "Landmarker").create_from_options(getattr(vision, kind + "LandmarkerOptions")(base_options=BaseOptions(model_asset_path=str(MODELS / path)), **more))


def _image(a: np.ndarray):
    import mediapipe as mp

    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(a))


def body(rgb: np.ndarray, log=print) -> dict[str, np.ndarray]:
    """33 joints a picture: x, y in pixels and sureness, and the same in metres round the hips (x right, y up, z to the camera)."""
    det, H, W = _task("Pose"), *rgb.shape[1:3]
    out, deep = np.full((len(rgb), 33, 3), np.nan), np.full((len(rgb), 33, 3), np.nan)
    for i, im in enumerate(rgb):
        r = det.detect(_image(im))
        if r.pose_landmarks:
            out[i] = [[p.x * W, p.y * H, p.visibility] for p in r.pose_landmarks[0]]
            deep[i] = [[p.x, -p.y, -p.z] for p in r.pose_world_landmarks[0]]
    log(f"[look] body found in {np.isfinite(out[:, 0, 0]).sum()} of {len(rgb)}")
    return {"pose": out, "deep": deep}


def _held(p: np.ndarray, width: int = 9) -> np.ndarray:
    """A track with gaps closed and single slips taken out."""
    q = p.copy()
    t = np.arange(len(p))
    for k in np.ndindex(p.shape[1:]):
        c = q[(slice(None), *k)]
        ok = np.isfinite(c)
        c[:] = np.interp(t, t[ok], c[ok]) if ok.any() else 0
        pad = np.pad(c, width // 2, mode="edge")
        c[:] = np.median(np.lib.stride_tricks.sliding_window_view(pad, width), 1)
    return q


def hands(rgb: np.ndarray, pose: np.ndarray, log=print) -> dict[str, np.ndarray]:
    """21 points for each hand and picture, looked for where the forearm points.

    The detector is easily fooled by a hand that points at the lens, and just as sure of itself then. So each hand is looked at eight times, larger, smaller,
    turned and in a mirror. Looks that agree form one opinion, and of several opinions that one is taken which many looks share and which fits the pictures
    before and after.
    """
    det, H, W = _task("Hand", num_hands=1, min_hand_detection_confidence=0.25), *rgb.shape[1:3]
    tall = np.nanmedian(np.ptp(pose[:, :, 1], axis=1))
    out, deep = np.full((len(rgb), 2, 21, 3), np.nan), np.full((len(rgb), 2, 21, 3), np.nan)
    ways = [(half, spin, flip) for flip in (False, True) for half, spin in ((0.080, 0), (0.095, 45), (0.105, 90), (0.125, 0))]
    for h, (elbow, wrist) in enumerate(((13, 15), (14, 16))):
        e, w = _held(pose[:, elbow, :2]), _held(pose[:, wrist, :2], 5)
        way = w - e
        c = w + 0.045 * tall * way / np.maximum(0.12 * tall, np.linalg.norm(way, axis=1, keepdims=True))
        opinions = []
        for i, im in enumerate(rgb):
            q, d, v = [], [], []
            for half, spin, flip in ways:
                M = cv2.getRotationMatrix2D((float(c[i, 0]), float(c[i, 1])), spin, 384 / (2 * half * tall))
                M[:, 2] += 192 - c[i]
                a = cv2.warpAffine(im, M, (384, 384), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                r = det.detect(_image(a[:, ::-1] if flip else a))
                if not r.hand_landmarks:
                    continue
                x = np.array([[a.x * 384, a.y * 384] for a in r.hand_landmarks[0]])
                y = np.array([[a.x, -a.y, -a.z] for a in r.hand_world_landmarks[0]])
                if flip:
                    x[:, 0], y[:, 0] = 383 - x[:, 0], -y[:, 0]
                k, s = np.cos(np.radians(spin)), -np.sin(np.radians(spin))
                name = r.handedness[0][0]
                q.append((x - M[:, 2]) @ np.linalg.inv(M[:, :2]).T)
                d.append(y @ np.array([[k, -s, 0], [s, k, 0], [0, 0, 1.0]]).T)  # back from the turned picture
                v.append(name.score if (name.category_name == ("Left", "Right")[h]) != flip else 0.25 * name.score)
            opinions.append(_opinions(np.array(q), np.array(d), np.array(v), 0.009 * tall) if len(q) > 1 else [])
        for i, o in enumerate(_through(opinions, 0.02 * tall)):
            if o:
                x, y, spread, share = o
                out[i, h] = np.column_stack([x, np.clip(0.004 / np.maximum(spread / tall, 0.002), 0.1, 1.0) * min(1.0, 1.5 * share)])
                deep[i, h] = y
        # Both searches can end on the nearer hand.
    same = np.linalg.norm(out[:, 0, :, :2] - out[:, 1, :, :2], axis=2).mean(1) < 0.02 * tall
    for i in np.flatnonzero(same):
        d = [np.linalg.norm(out[i, h, 0, :2] - pose[i, k, :2]) for h, k in ((0, 15), (1, 16))]
        out[i, int(np.argmax(d))] = np.nan
    log(f"[look] left hand read in {np.isfinite(out[:, 0, 0, 0]).mean():.0%}, right in {np.isfinite(out[:, 1, 0, 0]).mean():.0%}")
    return {"hand": out, "hand_deep": deep}


def _opinions(q: np.ndarray, d: np.ndarray, v: np.ndarray, near: float) -> list[tuple]:
    """Looks at one hand gathered into what they say: the points, how far they scatter, and the share of all votes."""
    D = np.linalg.norm(q[:, None] - q[None], axis=3).mean(2) < near
    left, out = np.ones(len(q), bool), []
    while len(out) < 3 and left.any():
        k = int(np.argmax(np.where(left, (D & left) @ v, -1)))
        g = D[k] & left
        left &= ~g
        if g.sum() > 1:
            x = np.average(q[g], axis=0, weights=v[g])
            out.append((x, np.average(d[g], axis=0, weights=v[g]), np.linalg.norm(q[g] - x, axis=2).max(0), float(v[g].sum() / v.sum())))
    return out


def _through(opinions: list[list[tuple]], step: float) -> list[tuple | None]:
    """The way through the opinions of all pictures that is believed by many looks and never jumps, as far as there is one."""
    out: list[tuple | None] = [None] * len(opinions)
    on = [i for i, o in enumerate(opinions) if o]
    if not on:
        return out
    cost, back = [np.array([-np.log(o[3]) for o in opinions[on[0]]])], []
    shape = lambda o: o[0] - o[0][:1]
    for a, b in zip(on[:-1], on[1:]):
        J = np.array([[min(3.0, np.linalg.norm(shape(p) - shape(q), axis=1).mean() / step) / (b - a) for p in opinions[a]] for q in opinions[b]])
        T = cost[-1][None] + J
        back.append(T.argmin(1))
        cost.append(T.min(1) - np.log([o[3] for o in opinions[b]]))
    k = int(cost[-1].argmin())
    for i, b in zip(on[::-1], [*back[::-1], None]):
        out[i] = opinions[i][k]
        k = int(b[k]) if b is not None else k
    return out


def face(rgb: np.ndarray, pose: np.ndarray, log=print) -> dict[str, np.ndarray]:
    """478 points of the face, where it can be seen."""
    det = _task("Face", num_faces=1, min_face_detection_confidence=0.3)
    tall = np.nanmedian(np.ptp(pose[:, :, 1], axis=1))
    c = _held(pose[:, :11, :2]).mean(1)
    half = 0.085 * tall
    out = np.full((len(rgb), 478, 2), np.nan)
    for i, im in enumerate(rgb):
        s = 384 / (2 * half)
        M = np.float32([[s, 0, 192 - s * c[i, 0]], [0, s, 192 - s * c[i, 1]]])
        r = det.detect(_image(cv2.warpAffine(im, M, (384, 384), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)))
        if r.face_landmarks:
            out[i] = (np.array([[a.x * 384, a.y * 384] for a in r.face_landmarks[0]]) - M[:, 2]) / s
    log(f"[look] face read in {np.isfinite(out[:, 0, 0]).mean():.0%}")
    return {"face": out}


def before_wall(lab: np.ndarray, clothed: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Whatever stands before the plain backdrop, whatever colour it has: a pale shirt in bright light is as grey as the wall, but not as dark."""
    H, W = clothed.shape
    y, x = np.mgrid[4:H:8, 4:W:8]
    u = lambda x, y: np.stack([np.ones_like(x, float), x / W, y / H, (x / W) ** 2, (y / H) ** 2, x * y / W / H, (x / W) ** 3, (y / H) ** 3], -1)
    free = cv2.dilate(clothed.astype(np.uint8), np.ones((61, 61), np.uint8))[y, x] == 0
    A, c = u(x, y), lab[y, x]
    low = int(np.clip(pose[[23, 24], 1].mean() / 8, 8, len(y) - 1))  # the wall ends somewhere behind the legs
    use = free & (np.arange(len(y))[:, None] < low)
    if use.sum() < 200:
        return np.zeros((H, W), bool)
    for _ in range(4):
        k = np.linalg.lstsq(A[use], c[use], rcond=None)[0]
        off = np.linalg.norm(A @ k - c, axis=-1)
        use = free & (np.arange(len(y))[:, None] < low) & (off < max(1.5, 2.5 * np.median(off[use])))
    fits = np.array([(off[i][free[i]] < 5).mean() if free[i].sum() > 5 else 1.0 for i in range(len(y))])
    end = next((i for i in range(8, len(y)) if fits[i] < 0.85), len(y)) - 2
    Y, X = np.mgrid[: max(1, end * 8), :W]
    out = np.zeros((H, W), bool)
    out[: len(Y)] = np.linalg.norm(u(X, Y) @ k - lab[: len(Y)], axis=-1) > 7
    return out


def garments(im: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """Which of shirt, right leg, left leg, skin and hair each pixel shows. Told by colour, for the clothes that shots.py asks for."""
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 0.8).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    c, h = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    out = np.zeros(c.shape, np.uint8)
    out[(c > 11) & (h > 5) & (h < 84)] = SKIN
    out[(c > 11) & (h >= 84) & (h < 125)] = SHIRT
    out[(c > 45 + 0.12 * np.maximum(0, L - 60)) & (h > 25) & (h < 78)] = RIGHT
    out[(c > 13) & (h < -40)] = LEFT
    # Copper hair and orange cloth are alike; only one of them is on a head.
    head = pose[:11, :2]
    size = max(20.0, 2.2 * np.ptp(head[[7, 8, 0, 9]], axis=0).max())
    y, x = np.ogrid[: c.shape[0], : c.shape[1]]
    near = (np.hypot(x - head[:, 0].mean(), y - head[:, 1].mean()) < 2.4 * size) & (y < pose[[23, 24], 1].mean() - 0.5 * size)
    out[near & (out == RIGHT)] = HAIR
    out[near & (out == SKIN) & ((c > 34) | (L < 38))] = HAIR
    # Bright cloth without colour takes the name of what lies next to it.
    bare = before_wall(lab, out > 0, pose) & (out == NONE)
    if bare.any():
        d, near_ = cv2.distanceTransformWithLabels((out == NONE).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        name = np.zeros(near_.max() + 1, np.uint8)
        name[near_[out != NONE]] = out[out != NONE]
        bare &= d < 0.06 * c.shape[0]
        out[bare] = name[near_[bare]]
    # One figure without holes.
    on = cv2.morphologyEx((out > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8)
    if n < 2:
        return out * 0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    mask = (lb == k).astype(np.uint8)
    for j in range(1, n):  # hands and feet cut off by a strap of shadow still belong
        if j != k and st[j, cv2.CC_STAT_AREA] > 60:
            grown = cv2.dilate((lb == j).astype(np.uint8), np.ones((9, 9), np.uint8))
            if (grown & (lb == k)).any():
                mask |= lb == j
    out[mask == 0] = NONE
    return cv2.medianBlur(out, 5) * (cv2.medianBlur(mask, 3))


def edges(label: np.ndarray) -> np.ndarray:
    """Outline points: x, y, the way out (nx, ny), what is inside, what is outside. A garment's outline is found on a soft picture of it."""
    rows = []
    H, W = label.shape
    for k in (SHIRT, RIGHT, LEFT, SKIN, HAIR):
        m = (label == k).astype(np.uint8)
        if m.sum() < 80:
            continue
        soft = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)
        gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=1 / 8)
        for c in cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) < 24:
                continue
            p = c[::3, 0, :]
            g = np.stack([gx[p[:, 1], p[:, 0]], gy[p[:, 1], p[:, 0]]], 1)
            s = np.linalg.norm(g, axis=1)
            ok = s > 0.03
            p, g, s = p[ok], g[ok], s[ok]
            n = -g / s[:, None]
            q = p + ((soft[p[:, 1], p[:, 0]] - 0.5) / s)[:, None].clip(-1.5, 1.5) * n  # where the soft picture crosses one half
            o = np.rint(q + 4 * n).astype(int)
            inside = (o[:, 0] >= 0) & (o[:, 0] < W) & (o[:, 1] >= 0) & (o[:, 1] < H)
            far = np.where(inside, label[o[:, 1].clip(0, H - 1), o[:, 0].clip(0, W - 1)], 255)
            keep = (far != k) & (far != 255)
            rows.append(np.column_stack([q, n, np.full(len(q), k), far])[keep])
    return np.concatenate(rows) if rows else np.zeros((0, 6))


def look(path: Path, out: Path, *, again: bool = False, only_hands: bool = False, log=print) -> dict[str, np.ndarray]:
    """All of it, kept in one file beside the film's solution."""
    source = measurement(path)
    if not again and current(out, "recording", source):
        with np.load(out) as saved:
            d = dict(saved)
        if only_hands:
            d |= hands(film(path)[0], d["pose"], log)
            with writing(out) as stream:
                np.savez_compressed(stream, **d)
        return d
    rgb, fps = film(path)
    d = body(rgb, log)
    if not np.isfinite(d['pose'][:, :, 0]).any():
        raise ValueError(f'{path.name}: no person detected in the film')
    pose = _held(d["pose"])
    d |= hands(rgb, d["pose"], log) | face(rgb, d["pose"], log)
    rows, on = [], []
    for i, im in enumerate(rgb):
        lab = garments(im, pose[i])
        e = edges(lab)
        rows.append(np.column_stack([np.full(len(e), i), e]))
        on.append([(lab == k).sum() for k in range(1, 6)])
    d |= {"edge": np.concatenate(rows).astype(np.float32), "area": np.array(on), "fps": np.array(fps), "size": np.array([rgb.shape[2], rgb.shape[1]])}
    log(f"[look] {len(d['edge'])} outline points")
    if measurement(path) != source:
        raise RuntimeError(f"{path.name} changed while landmarks were being read")
    d["recording"] = np.array(source)
    with writing(out) as stream:
        np.savez_compressed(stream, **d)
    return d
