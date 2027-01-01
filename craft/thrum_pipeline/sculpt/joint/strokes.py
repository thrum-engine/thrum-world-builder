"""Follows the single strokes that fine hairs draw on a picture, each from the line it grows from to its tip.

The picture beside that line is laid out flat first. There a stroke is a path that moves on from row to row, bends little and stays on dark places. The best of all such
paths is found at once by dynamic programming, what it explains is wiped out, and the next one is looked for. A thick stroke is followed several times, once for each of the
hairs that lie together in it, and each time to a root of its own. Used for the lashes; nothing in here knows about eyes.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

STEP = 0.05  # mm between the places of the flat picture
LEANS = np.linspace(-2.1, 2.1, 43)  # how far a stroke runs along the line for each mm away from it
HAIR = 0.065  # mm on either side that one hair explains


@dataclass
class Stroke:
    along: np.ndarray  # mm along the line, one place for every STEP away from it
    away: np.ndarray  # mm from the line
    dark: np.ndarray  # how dark the picture is there

    @property
    def long(self) -> float:
        return float(np.hypot(np.diff(self.along), np.diff(self.away)).sum())


def flat_picture(ink: np.ndarray, line: np.ndarray, out: np.ndarray, per_mm: float, reach: float) -> np.ndarray:
    """`line` is a place in the picture for every STEP along it and `out` the way from there. Across runs the line, down the way from it. Dark lines along it are left out:
    folds of the skin, not hairs."""
    d = np.arange(0, reach, STEP)
    p = line[None] + out[None] * (d * per_mm)[:, None, None]
    flat = map_coordinates(ink, [p[..., 1], p[..., 0]], order=1, mode="nearest").astype(np.float32)
    folds = cv2.morphologyEx(flat, cv2.MORPH_OPEN, np.ones((1, int(0.9 / STEP)), np.uint8))
    return np.clip(flat - 1.15 * cv2.GaussianBlur(folds, (0, 0), 1.0), 0, None)


def leaning(flat: np.ndarray, half: float = 0.2, beside: float = 0.14) -> np.ndarray:
    """For each lean and place: how dark a short piece of a line is there, against the darker of its two sides."""
    n, (h, w) = int(round(half / STEP)), flat.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    out = np.zeros((len(LEANS), h, w), np.float32)
    for i, m in enumerate(LEANS):
        near, side = np.zeros_like(flat), beside * np.sqrt(1 + m * m) / STEP
        left, right = np.zeros_like(flat), np.zeros_like(flat)
        for k in range(-n, n + 1, 2):
            dy = k / np.sqrt(1 + m * m)
            take = lambda off: cv2.remap(flat, x + float(m * dy + off), y + float(dy), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            near, left, right = near + take(0), left + take(-side), right + take(side)
        out[i] = (near - 0.7 * np.minimum(left, right) - 0.1 * np.maximum(left, right)) / len(range(-n, n + 1, 2))
    return out


def drawn_wide(flat: np.ndarray, usual: float = HAIR) -> float:
    """Mm on either side that one stroke of this picture takes up: how far to the side a row of the flat picture is still like itself. Picture models draw lashes two or three times as wide as they are,
    and a sharp picture shows that; followed as thin hairs, each stroke would become a sheaf of three and pale ones beside it would never have their turn."""
    a = flat[int(0.6 / STEP) : int(3.0 / STEP)]
    a = a - cv2.GaussianBlur(a, (0, 0), 0.6 / STEP)
    like = np.array([(a[:, k:] * a[:, : a.shape[1] - k]).sum() / a.shape[1] for k in range(12)])
    under = np.flatnonzero(like < 0.5 * like[0])
    if like[0] <= 0 or not len(under):
        return usual
    k = under[0]
    half = (k - 1 + (like[k - 1] - 0.5 * like[0]) / max(like[k - 1] - like[k], 1e-9)) * STEP
    return float(np.clip(0.9 * half, usual, 0.15))


def follow(flat: np.ndarray, faint: float, least: float, starts: float, most: int, bend: float = 0.16, apart: float = 1.0, hair: float = HAIR) -> list[Stroke]:
    """Up to `most` strokes, the plainest first. `faint`: how dark a place must be to be worth going on for. `least`: mm of darkness beyond that, below which a stroke is
    none. `starts`: so many mm from the line at most is where one sets out."""
    flat, (h, w), M = flat.copy(), flat.shape, len(LEANS)
    arc = np.sqrt(1 + LEANS**2) * STEP
    back = np.arange(w)[None] - LEANS[:, None]
    i0 = np.clip(np.floor(back).astype(int), 0, w - 2)
    part = np.clip(back - i0, 0, 1).astype(np.float32)
    off = (back < 0) | (back > w - 1)
    R, found = leaning(flat), []
    while len(found) < most:
        gain = (R - faint) * arc[:, None, None]
        best, turn, fresh = np.zeros((h, M, w), np.float32), np.zeros((h, M, w), np.int8), np.zeros((h, M, w), bool)
        best[0], fresh[0] = gain[:, 0], True
        for y in range(1, h):
            last, ways = best[y - 1], np.full((3, M, w), -9.0, np.float32)
            for k in (-1, 0, 1):
                a, b = max(0, -k), min(M, M - k)
                src = last[a + k : b + k]
                ways[k + 1, a:b] = np.take_along_axis(src, i0[a:b], 1) * (1 - part[a:b]) + np.take_along_axis(src, i0[a:b] + 1, 1) * part[a:b] - (bend * (LEANS[1] - LEANS[0]) if k else 0)
            k = ways.argmax(0)
            v = np.take_along_axis(ways, k[None], 0)[0]
            v[off] = -9
            begin = (v < 0) if y * STEP <= starts else np.zeros_like(off)
            best[y], fresh[y], turn[y] = gain[:, y] + np.where(begin, 0, v), begin, k - 1
        took, ends = 0, best.reshape(h * M, w)
        peak, top = ends.max(0), float(best.max())
        taken: list[tuple[float, float]] = []
        for _ in range(40):
            x = int(peak.argmax())
            if peak[x] < max(least, 0.5 * top) or len(found) >= most:
                break
            y, i = divmod(int(ends[:, x].argmax()), M)
            peak[max(0, x - 3) : x + 4] = -9
            way, fx = [], float(x)
            while True:
                way.append((y, fx))
                c = int(np.clip(round(fx), 0, w - 1))
                if fresh[y, i, c] or y == 0:
                    break
                k, fx, y = int(turn[y, i, c]), fx - LEANS[i], y - 1
                i = int(np.clip(i + k, 0, M - 1))
            way = np.array(way[::-1])
            if any(a - apart / STEP < way[:, 1].max() and way[:, 1].min() < b + apart / STEP for a, b in taken):
                continue
            taken.append((way[:, 1].min(), way[:, 1].max()))
            peak[max(0, int(way[:, 1].min() - apart / STEP)) : int(way[:, 1].max() + apart / STEP)] = -9
            took += 1
            rows, cols = way[:, 0].astype(int), way[:, 1]
            seen = map_coordinates(flat, [rows, cols], order=1)
            found.append(Stroke(cols * STEP, rows * STEP, seen))
            # What one hair explains is wiped out.
            slope = np.gradient(cols) if len(cols) > 1 else np.zeros(1)
            a, b = max(0, int(cols.min()) - 6), min(w, int(cols.max()) + 7)
            far = np.abs(np.arange(a, b)[None] - cols[:, None]) * STEP / np.sqrt(1 + slope[:, None] ** 2)
            flat[rows, a:b] *= 1 - np.exp(-((far / hair) ** 4))
            a0, b0 = max(0, a - 16), min(w, b + 16)
            lo, hi = max(0, rows[0] - 10), min(h, rows[-1] + 11)
            R[:, lo:hi, a:b] = leaning(flat[max(0, lo - 6) : hi + 6, a0:b0])[:, lo - max(0, lo - 6) : lo - max(0, lo - 6) + hi - lo, a - a0 : b - a0]
        if not took:
            break
    return found


def trimmed(s: Stroke, share: float = 0.2, bends: float = 0.9) -> Stroke:
    """Without what a hair does not do: go on far paler than it was, or turn off sharply. There the path has run on along something else."""
    n = max(3, int(0.3 / STEP))
    soft = np.convolve(np.pad(s.dark, n, mode="edge"), np.ones(2 * n + 1) / (2 * n + 1), "valid")
    lean = np.gradient(np.convolve(np.pad(s.along, n, mode="reflect", reflect_type="odd"), np.ones(2 * n + 1) / (2 * n + 1), "valid"), STEP) if len(s.along) > 2 * n else np.zeros(len(s.along))
    usual = np.percentile(soft, 65)
    end, m = len(s.along), int(1.2 / STEP)
    for i in range(m, len(s.along)):
        if soft[i] < share * usual or abs(np.arctan(lean[i]) - np.arctan(lean[max(0, i - m)])) > bends * 0.75 or abs(np.arctan(lean[i]) - np.arctan(lean[: max(1, i)]).mean()) > bends:
            end = i
            break
    return Stroke(s.along[:end], s.away[:end], s.dark[:end])
