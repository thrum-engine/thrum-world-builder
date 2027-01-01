"""The skin of a head laid flat: how far a texel leads over it, and pictures brought there. Every place then has the photograph, our page and all its answers at one address, lids included, and
heights can be solved where they will be used.

The square is the first quarter of the layout, row 0 at the top. Its texels are not square on the skin: the layout stretches a face, most of all in its middle, and leans in places."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIZE = 1024  # texels a side for solving: about .4 mm each, five to the finest wave there is anything to say about


def even(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """a averaged over what w lets count."""
    g = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), sigma)
    return g(a * (w[..., None] if a.ndim == 3 else w)) / np.maximum(g(w), 1e-3)[(...,) + (None,) * (a.ndim - 2)]


@dataclass
class Skin:
    """right: mm a texel leads along the skin when one steps to the right. up, lean: the same for a step up, across that direction and along it. bend: how much the head itself bends there, 1/mm,
    hollows up: along the layout to the right, up it, and the mixed part."""

    right: np.ndarray
    up: np.ndarray
    lean: np.ndarray
    known: np.ndarray
    bend: np.ndarray

    @classmethod
    def of(cls, place: np.ndarray, size: int = SIZE) -> Skin:
        """place: where in space every texel lies (metres; not a number where there is no skin), from close/head.py: usual."""
        known = np.isfinite(place).all(2)
        x = np.nan_to_num(place).astype(np.float32) * 1000
        k = known.astype(np.float32)
        gu = np.zeros_like(x)
        gv = np.zeros_like(x)
        ok_u, ok_v = np.zeros_like(k), np.zeros_like(k)
        gu[:, 1:-1], ok_u[:, 1:-1] = (x[:, 2:] - x[:, :-2]) / 2, k[:, 2:] * k[:, :-2]
        gv[1:-1], ok_v[1:-1] = (x[:-2] - x[2:]) / 2, k[2:] * k[:-2]
        far = lambda g, ok: ok * (np.linalg.norm(g, axis=2) < 4 * 1024 / place.shape[0])  # a seam is no step
        gu, gv = even(gu, far(gu, ok_u), 1.5), even(gv, far(gv, ok_v), 1.5)
        a = np.maximum(np.linalg.norm(gu, axis=2), 1e-3)
        t = gu / a[..., None]
        b = (gv * t).sum(2)
        c = np.maximum(np.linalg.norm(gv - b[..., None] * t, axis=2), 1e-3)
        e1, e2 = t, (gv - b[..., None] * t) / c[..., None]
        n = np.cross(e1, e2)
        n = even(n, k, 1.5 / float(np.median(a[known])))
        n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
        turn = lambda v: (np.pad((v[:, 2:] - v[:, :-2]) / 2, ((0, 0), (1, 1), (0, 0))), np.pad((v[:-2] - v[2:]) / 2, ((1, 1), (0, 0), (0, 0))))
        nu, nv = turn(n)
        nu = nu / a[..., None]
        nv = (nv - b[..., None] * nu) / c[..., None]
        round_ = np.dstack([-(nu * e1).sum(2), -(nv * e2).sum(2), -((nu * e2).sum(2) + (nv * e1).sum(2)) / 2])
        round_ = np.nan_to_num(np.where(k[..., None] > 0, np.clip(round_, -0.5, 0.5), 0))
        s = place.shape[0] / size
        to = lambda v: cv2.resize(v, (size, size), interpolation=cv2.INTER_AREA if s >= 1 else cv2.INTER_LINEAR).astype(np.float32) * s
        return cls(to(a), to(c), to(b), cv2.resize(k, (size, size), interpolation=cv2.INTER_AREA) > 0.99, to(round_) / s)

    @property
    def mm(self) -> np.ndarray:
        return np.sqrt(self.right * self.up)

    def slopes(self, h: np.ndarray) -> np.ndarray:
        """How steep heights (mm) are along the layout to the right and up it."""
        gu, gv = np.zeros_like(h), np.zeros_like(h)
        gu[:, 1:-1] = (h[:, 2:] - h[:, :-2]) / 2
        gv[1:-1] = (h[:-2] - h[2:]) / 2
        sx = gu / self.right
        return np.dstack([sx, (gv - self.lean * sx) / self.up]).astype(np.float32)


def from_page(layout: np.ndarray, pictures: dict[str, np.ndarray], size: int = SIZE) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """layout: which place every pixel of the page shows (studio.layout). pictures: values for every pixel, one or more. Returns their mean over every texel, how many pixels fell into each,
    and where in the picture they lay."""
    h, w = layout.shape[:2]
    q = layout * 2 * size
    on = np.isfinite(q).all(2) & (np.nan_to_num(q, nan=-1).min(2) >= 0) & (np.nan_to_num(q, nan=1e9).max(2) < size)
    x, y = (np.floor(q[on]).astype(np.int64)).T
    cell = y * size + x
    count = np.bincount(cell, minlength=size * size).astype(np.float32)
    mean = lambda v: (np.bincount(cell, v[on].astype(np.float64), size * size) / np.maximum(count, 1)).reshape(size, size).astype(np.float32)
    out = {k: np.dstack([mean(v[..., c]) for c in range(v.shape[2])]) if v.ndim == 3 else mean(v) for k, v in pictures.items()}
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return out, count.reshape(size, size), np.dstack([mean(xx), mean(yy)])


def from_photo(picture: np.ndarray, at: np.ndarray, size: int = SIZE) -> np.ndarray:
    """The mean of a picture over every texel. at: where the picture has every place (wrap/places.npz: 0 to 65535 over its width and height), several times as fine as `size`."""
    n = at.shape[0]
    xy = at.astype(np.float32) / 65535 * np.float32([picture.shape[1], picture.shape[0]]) - 0.5
    fine = cv2.remap(picture, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(fine, (size, size), interpolation=cv2.INTER_AREA) if n > size else fine
