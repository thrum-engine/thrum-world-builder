"""Where on a face a picture shows what, and how strong its fine light and shade is there."""

from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from .. import film
from ..skin_even import AXES

EYES_MM = 63.0  # from pupil to pupil: what a pixel is worth where no camera says it
CUT = 0.1874  # a blur of this times a wave length leaves half of that wave
Y = np.float32([0.2126, 0.7152, 0.0722])
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
TOGETHER = np.array([[a[i] * a[j] for i, j in PAIRS] for a in AXES] + [[1.0, 1, 1, 0, 0, 0]]).T  # how two colours vary together: by shade, by brown, by blood, and by noise, which each has for itself
MIX = np.float32([0.32, 0.63, 0.05])  # the light that fine shape is read from: little blue, because that is where a picture has most noise

LIPS = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
INNER = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95)
LIDS = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246), (263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466))
BROWS = ((70, 63, 105, 66, 107, 55, 65, 52, 53, 46), (300, 293, 334, 296, 336, 285, 295, 282, 283, 276))
NOSTRILS = (98, 97, 2, 326, 327)
JAW = (234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454)
OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
PLACES = {
    "forehead": (109, 338, 296, 336, 107, 66),
    "near cheek": (117, 50, 205, 36, 101, 118),
    "far cheek": (346, 280, 425, 266, 330, 347),
    "nose": (6, 122, 49, 4, 279, 351),
    "under near eye": (228, 229, 230, 231, 232, 121, 120, 119, 118, 117),
    "under far eye": (448, 449, 450, 451, 452, 350, 349, 348, 347, 346),
    "upper lip": (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78),
    "lower lip": (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78),
    "chin": (106, 182, 83, 18, 313, 406, 335, 396, 175, 171),
    "outer near cheek": (50, 123, 147, 213, 192, 214, 212, 57, 186),
    "outer far cheek": (280, 352, 376, 433, 416, 434, 432, 287, 410),
}


def smooth(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return v * v * (3 - 2 * v)


def disk(r: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r)) + 1,) * 2)


def load(file: Path) -> np.ndarray:
    a = cv2.imread(str(file))
    if a is None:
        raise SystemExit(f"{file} is missing")
    return a[..., ::-1].copy()


@lru_cache(1)
def _finder():
    from ..skin import _faces

    return _faces()[1]


def points(rgb: np.ndarray) -> np.ndarray:
    """The 478 landmarks of the face in a picture, in its own pixels; they are looked for in a smaller copy of a large one."""
    from ..likeness import points as find

    k = min(1.0, 1500 / max(rgb.shape[:2]))
    q = find((rgb if k == 1 else cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)).copy(), _finder())
    if q is None:
        raise SystemExit("there is no face in this picture")
    return q / k


def mm_of(q: np.ndarray) -> float:
    return EYES_MM / float(np.linalg.norm(q[468] - q[473]))


def lay_on(q0: np.ndarray, q1: np.ndarray, size: tuple[int, int], step: float = 1.0, soft: float = 4.0) -> np.ndarray:
    """For every place of one picture (height and width, one place every `step` pixels) where the same place of the face lies in another, by the landmarks of both."""
    from scipy.interpolate import RBFInterpolator

    h, w = size
    yy, xx = np.mgrid[0:h:8, 0:w:8]
    at = RBFInterpolator(q0[:468], q1[:468], neighbors=24, smoothing=soft, kernel="thin_plate_spline", degree=1)(np.c_[xx.ravel() * step, yy.ravel() * step])
    m = np.float32([[1 / 8, 0, 0], [0, 1 / 8, 0]])  # picture the coarse grid in full size without moving it by half a cell
    grid = np.meshgrid(np.arange(w, dtype=np.float32) * m[0, 0], np.arange(h, dtype=np.float32) * m[1, 1])
    return cv2.remap(at.reshape(*yy.shape, 2).astype(np.float32), *grid, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def away(shape: tuple[int, int], q: np.ndarray, ids, mm: float, hull: bool = True) -> np.ndarray:
    """How many millimetres every pixel lies outside a part of the face; 0 within it."""
    a, p = np.zeros(shape, np.uint8), np.rint(q[list(ids)]).astype(np.int32)
    cv2.fillPoly(a, [cv2.convexHull(p) if hull else p], 1)
    return cv2.distanceTransform(1 - a, cv2.DIST_L2, 5) * mm


def place(shape: tuple[int, int], q: np.ndarray, name: str, mm: float, inside: float = 1.0) -> np.ndarray:
    a = np.zeros(shape, np.uint8)
    cv2.fillPoly(a, [np.rint(q[list(PLACES[name])] * 8).astype(np.int32)], 1, shift=3)
    return cv2.erode(a, disk(inside / mm), borderValue=0) > 0


def soft(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.25 else a


def even(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    return soft(a * w, sigma) / np.maximum(soft(w, sigma), 1e-3)


BANDS = (0.25, 0.5, 1.0, 2.0)  # wave lengths in mm; finer ones a page cannot show, broader ones are form


def parted(c: np.ndarray) -> np.ndarray:
    """c: how red, green and blue vary together (..., 6: PAIRS). How much of that all three share, squared: lines, pores and shine. Freckles, blood and noise of the picture are told apart from it.
    To weigh the colours so that freckles cancel out would do for the eye of a judge, but not for a yardstick: it makes the noise of the colours nearly three times as strong, and that is no relief."""
    k = np.sqrt([1.0, 1, 1, 2, 2, 2])  # what stands twice in the table counts twice
    a, y = TOGETHER * k[:, None], c.reshape(-1, 6) * k
    best, shade = (y**2).sum(1), np.zeros(len(y))
    for n in range(1, 5):  # nothing can be less than nothing there: of all choices of causes that need no such thing, the one that explains most
        for which in combinations(range(4), n):
            x = y @ np.linalg.pinv(a[:, which]).T
            left = ((y - x @ a[:, which].T) ** 2).sum(1)
            better = (x >= 0).all(1) & (left < best)
            best[better], shade[better] = left[better], x[better, 0] if 0 in which else 0
    return shade.reshape(c.shape[:-1]).astype(np.float32)


def by_size(v: np.ndarray, mm: float, w: np.ndarray, reach: float = 3.0) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """v: light(). How strongly a picture's shade varies in each band, and how strongly all its lightness does, freckles and all; squared, averaged over `reach` millimetres around every place, and twice as far for the longest waves, of which fewer fit in. What w
    leaves out is filled with what lies beside it. A single deep mark is not texture: nothing counts for more than twice what is usual around it."""
    fill = lambda a: a * (w > 0.02) + even(a, w, 1.2 / mm) * (w <= 0.02)
    v = np.dstack([fill(v[..., c]) for c in range(3)])
    blurred = lambda longest: np.dstack([soft(v[..., c], CUT * longest / mm) for c in range(3)])
    k = max(1, round(0.4 / mm))  # averages need no more than a value every .4 mm
    small = lambda a: cv2.resize(a, (v.shape[1] // k, v.shape[0] // k), interpolation=cv2.INTER_AREA)
    large = lambda a: cv2.resize(a, v.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    few = small(w)
    last, shades, all_ = blurred(BANDS[0]), [], []
    for longest in BANDS[1:]:
        now = blurred(longest)
        wave, far = last - now, reach * (2 if longest >= 2 else 1) / mm / k
        around = lambda a: even(small(a * w) / np.maximum(few, 1e-3), few, far)
        high = np.abs(wave.mean(2))
        wave *= np.minimum(1, 2 * large(np.sqrt(around(high**2))) / np.maximum(high, 1e-7))[..., None]
        together = np.dstack([around(wave[..., a] * wave[..., b]) for a, b in PAIRS])
        shades.append(large(parted(together)))
        all_.append(large((together @ np.float32([MIX[a] * MIX[b] * (1 + (a != b)) for a, b in PAIRS])).astype(np.float32)))
        last = now
    return shades, all_


def light(rgb: np.ndarray) -> np.ndarray:
    """The light of the scene behind a picture, the camera's curve taken off, as logarithms of red, green and blue."""
    return np.log(np.maximum(film.scene(film.linear(rgb)), 2e-3)).astype(np.float32)


def table(photo: np.ndarray, pages: dict[str, Path], least: float = 0.25) -> dict[str, dict[str, list[float]]]:
    """How strong the fine contrast of lightness is in each place and band: the photograph's in L*, each page's as a share of it."""

    def read(im: np.ndarray, mm: float | None) -> tuple[dict, float]:
        q = points(im)
        mm = mm_of(q) if mm is None else mm
        lab, out = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0], {}
        for name in PLACES:
            m = place(lab.shape, q, name, mm, 0.6 if "lip" in name or "eye" in name else 1.0)
            if m.sum() < 200:
                continue
            blurs = [soft(lab, max(0.3, CUT * b / mm)) for b in (*BANDS, 4.0)]
            out[name] = [float((a - b)[m].std()) for a, b in zip(blurs, blurs[1:])]
        return out, mm

    first, mm = read(photo, None)
    found = {n: read(load(f), mm)[0] for n, f in pages.items()}
    return {"photograph": first} | {n: {k: [a / max(b, 1e-6) for a, b in zip(v[k], first[k])] for k in first if k in v} for n, v in found.items()}


def told(rows: dict[str, dict[str, list[float]]]) -> str:
    names = list(rows)
    head = f"{'waves in mm: ' + ' '.join(f'{a}-{b}' for a, b in zip((*BANDS,), (*BANDS[1:], 4.0))):44s}" + "".join(f"{n:>26s}" for n in names)
    return "\n".join([head] + [f"  {k:42s}" + "".join(f"{' '.join(f'{v:.2f}' for v in rows[n].get(k, []))}".rjust(26) for n in names) for k in rows[names[0]]])
