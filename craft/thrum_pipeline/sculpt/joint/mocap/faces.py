"""Where the face detector sets its 478 points on a character's own head: the head is filmed from seven sides, the detector looks at the pictures, and every
point is followed back to the skin. After that, the same points in a film say where the head is and which way it faces.
"""

from __future__ import annotations

import json
import subprocess as sp

import numpy as np
from scipy.spatial import cKDTree

from ....contract import ROOT
from . import look
from .rig import HOME, Body
from .solve import Camera


def hit(o: np.ndarray, d: np.ndarray, v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First place where each ray (N, 3) meets the mesh, and how squarely (0 where it misses)."""
    a, e, g = v[f[:, 0]], v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
    n = np.cross(e, g)
    out, square = np.zeros((len(d), 3)), np.zeros(len(d))
    for i, r in enumerate(d):
        den = -(n @ r)
        ok = den > 1e-12
        s = o - a
        t = (s * n).sum(1) / np.where(ok, den, 1)
        q = np.cross(s, r)
        u = (g * q).sum(1) / np.where(ok, den, 1)
        w = -(e * q).sum(1) / np.where(ok, den, 1)
        k = np.flatnonzero(ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t > 0))
        if len(k):
            j = k[np.argmin(t[k])]
            out[i], square[i] = o + t[j] * r, den[j] / np.linalg.norm(n[j])
    return out, square


def skull(b: Body) -> np.ndarray:
    """A few hundred points of this head, by which it is known again."""
    k = np.flatnonzero(b.v[:, 1] > b.pivot[b.at["Head"], 1])
    return b.v[k[:: max(1, len(k) // 400)]]


def known(b: Body, d) -> bool:
    """Whether the detector's points were found on this very head. New skin, brows or lashes on the same head leave them where they are."""
    if str(d.get("sha", "")) == b.sha:
        return True
    x = skull(b)
    return "skull" in d and len(d["skull"]) and float(cKDTree(d["skull"]).query(x)[0].max()) < 0.0015 and float(cKDTree(x).query(d["skull"])[0].max()) < 0.0015


def know(b: Body, log=print) -> None:
    """Finds the detector's 478 points on this head, unless that has been done for the head as it is now."""
    who, cache = b.who, HOME / "body" / f"{b.who}_face.npz"
    if cache.is_file() and known(b, np.load(cache)):
        return
    lead = np.array([b.names[i] for i in b.j[np.arange(len(b.v)), b.w.argmax(1)]])
    eye = (b.pivot[b.at["EyeLeft"]] + b.pivot[b.at["EyeRight"]]) / 2
    size, away, long = (1024, 1024), 1.6, 5200.0
    mid = np.array([0, eye[1] - 0.02, eye[2] - 0.06])
    cam = Camera(size, [np.log(long), mid[1], 0.0, 0.0])
    turns = np.radians([-45, -30, -15, 0, 15, 30, 45])
    hips = b.pivot[b.at["Hips"]]
    frames, poses = [], []
    for a in turns:
        c, s = np.cos(a), np.sin(a)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        shift = np.array([0, 0, -away]) - R @ [0, 0, mid[2]]
        q = np.zeros((len(b.names), 4))
        q[:, 3] = 1
        q[b.at["Hips"]] = [0, np.sin(a / 2), 0, np.cos(a / 2)]
        frames.append(dict(q=q.reshape(-1).tolist(), at=(R @ hips + shift).tolist(), ground=[0, 0]))
        poses.append((R, shift))
    info = dict(who=who, size=size, fps=24, names=b.names, camera=dict(position=cam.at.tolist(), right=cam.r.tolist(), up=cam.u.tolist(), back=(-cam.f).tolist(), fov_y=float(np.degrees(2 * np.arctan(size[1] / 2 / long)))), frames=frames)
    (HOME / "known").mkdir(exist_ok=True)
    j = HOME / "known" / f"face_{who}.json"
    j.write_text(json.dumps(info))
    film = HOME / "known" / f"face_{who}.mp4"
    sp.run(["node", str(ROOT / "web/lab/motion/tools/film.mjs"), str(j), str(film)], check=True)
    rgb, _ = look.film(film)
    det = look._task("Face", num_faces=1)
    v, f = b.v, b.f[np.isin(lead[b.f], ["Head", "Jaw", "Neck"]).any(1)]
    P, W = np.zeros((len(turns), 478, 3)), np.zeros((len(turns), 478))
    for i, (im, (R, shift)) in enumerate(zip(rgb, poses)):
        r = det.detect(look._image(im))
        if not r.face_landmarks:
            log(who, "no face at", np.degrees(turns[i]))
            continue
        uv = np.array([[a.x * size[0], a.y * size[1]] for a in r.face_landmarks[0]])
        ray = np.column_stack([(uv[:, 0] - size[0] / 2) / long, -(uv[:, 1] - size[1] / 2) / long, -np.ones(478)])
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        o = R.T @ (cam.at.numpy() - shift)
        P[i], square = hit(o, ray @ R, v, f)
        W[i] = np.clip(square - 0.3, 0, None) ** 2
    at = (P * W[..., None]).sum(0) / np.maximum(1e-9, W.sum(0))[:, None]
    off = np.sqrt((((P - at) ** 2).sum(2) * W).sum(0) / np.maximum(1e-9, W.sum(0))) * 1000
    np.savez(cache, sha=b.sha, at=at, sure=W.sum(0) > 0.3, spread=off, skull=skull(b))
    log("[face]", who, "points on the skin", int((W.sum(0) > 0.3).sum()), "of 478; the views agree within", np.median(off).round(1), "mm, 90% within", np.quantile(off, 0.9).round(1), "; nose tip", at[4].round(3), "outer eye corners", at[33].round(3), at[263].round(3))
