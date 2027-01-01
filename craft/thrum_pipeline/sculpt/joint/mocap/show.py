"""Pictures of a solved film: the body laid over it, and the same body seen from other sides. Always drawn dressed, in the film's colours."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from .follow import Found, dressed
from .look import LEFT, RIGHT, SHIRT, film
from .rig import Body
from .solve import D, Camera, Moves

COLOUR = {SHIRT: (226, 218, 120), RIGHT: (240, 130, 40), LEFT: (60, 100, 220)}


class Painter:
    def __init__(self, body: Body) -> None:
        self.body, self.m = body, Moves(body)
        may, _ = dressed(body)
        c = np.full((len(body.v), 3), (222, 184, 164), float)
        hem = body.pivot[body.at["Hips"]][1] - 0.02
        for k, rgb in COLOUR.items():
            on = (may >> k) & 1 == 1
            if k == SHIRT:
                on &= (body.v[:, 1] > hem) & ~((may >> 4) & 1 == 1)
            else:
                on &= (body.v[:, 1] < hem) & (body.v[:, 1] > body.pivot[body.at["LeftFoot"]][1] + 0.05)
            c[on] = rgb
        self.paint = c[body.f].mean(1)

    def draw(self, x: np.ndarray, n: np.ndarray, cam: Camera, on: np.ndarray | None = None, strength: float = 1.0, floor: float | None = None) -> np.ndarray:
        """One body (N, 3) over a picture, or over grey."""
        W, H = cam.size
        img = np.full((H, W, 3), 92, np.uint8) if on is None else on.copy()
        at, f = cam.at.numpy(), cam.f.numpy()
        if floor is not None:
            self._grid(img, cam, x)
        uv = cam.see(torch.as_tensor(x)).numpy()
        t = self.body.f
        a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
        fn = np.cross(b - a, c - a)
        mid = (a + b + c) / 3
        front = (fn * (at - mid)).sum(1) > 0
        k = np.flatnonzero(front)
        k = k[np.argsort(-((mid[k] - at) @ f))]
        shade = fn / np.maximum(1e-12, np.linalg.norm(fn, axis=1, keepdims=True)) @ np.array([0.35, 0.75, 0.56])
        rgb = (self.paint * (0.62 + 0.38 * shade.clip(-1, 1))[:, None]).clip(0, 255)
        top = img.copy() if strength < 1 else img
        q = np.rint(uv[t] * 16).astype(np.int32)
        for i in k:
            cv2.fillConvexPoly(top, q[i], rgb[i].tolist(), cv2.LINE_8, 4)
        return cv2.addWeighted(top, strength, img, 1 - strength, 0) if strength < 1 else top

    @staticmethod
    def _grid(img, cam, x, step=0.25):
        c = np.round(x.mean(0) / step) * step
        for k in np.arange(-8, 9):
            for p, q in (((c[0] + k * step, 0, c[2] - 2), (c[0] + k * step, 0, c[2] + 2)), ((c[0] - 2, 0, c[2] + k * step), (c[0] + 2, 0, c[2] + k * step))):
                s = cam.see(torch.as_tensor(np.array([p, q], float))).numpy()
                cv2.line(img, tuple(int(v) for v in s[0]), tuple(int(v) for v in s[1]), (120, 120, 120), 1, cv2.LINE_AA)


def around(cam: Camera, x: np.ndarray, degrees: float) -> tuple[Camera, np.ndarray]:
    """The same camera with the body turned under it, for a look from another side."""
    c = np.array([np.median(x[..., 0]), 0, np.median(x[..., 2])])
    a = np.radians(degrees)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return R, c


def sheet(body: Body, now: Found, path: Path, frames, out: Path, sides=(90,), scale: float = 0.5, crop=None) -> None:
    rgb, _ = film(path)
    p = Painter(body)
    cam = Camera((rgb.shape[2], rgb.shape[1]), now.cam)
    th = now.th[list(frames)]
    x, n = (a.numpy() for a in p.m.skin(p.m.pose(th, now.grow)))
    cols = []
    for i, f in enumerate(frames):
        rows = [rgb[f], p.draw(x[i], n[i], cam, rgb[f], 0.62)]
        for s in sides:
            R, c = around(cam, x, s)
            rows.append(p.draw((x[i] - c) @ R.T + c, n[i] @ R.T, cam, floor=0.0))
        if crop:
            rows = [r[crop[1] : crop[3], crop[0] : crop[2]] for r in rows]
        cols.append(np.vstack([cv2.resize(r, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for r in rows]))
    cv2.imwrite(str(out), np.hstack(cols)[..., ::-1])
