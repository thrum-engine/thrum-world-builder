"""The place of her hair, as one flat shape in space that every camera sees. Without it each view of a sheet gets hair of its own length: ends 304 to 387 mm below the middle
of the head, with it 273 to 300.

How wide the hair is at every height, and how far down it reaches, is read from her picture; how far it stands off the back of the head is the same for everybody. It is a place
holder: locks, curls and ends come from the photograph the model is shown.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import clay as C
from .parts import IS

STEP = 2.0  # millimetres between points
THICK = 30.0  # behind the skull
BEHIND = 70.0
SHIRT = (150, 153, 158)


@dataclass
class Hair:
    points: np.ndarray  # metres, on the clay
    colour: np.ndarray
    top: float  # mm above the middle of the head
    long: float  # mm below it


def middle(c: C.Clay) -> np.ndarray:
    """The middle of the head: 118 mm under the crown."""
    return np.array([0, float(c.v[:, 1].max()) - .118, .02])


def ramp(a: float, b: float, x: np.ndarray) -> np.ndarray:
    s = np.clip((x - a) / (b - a), 0, 1)
    return s * s * (3 - 2 * s)


def widths(rgb: np.ndarray, parts: np.ndarray, face: np.ndarray, high: float, brow: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Her hair in the picture: heights in mm from the middle of the head, how far it reaches to her right and to her left there, and its colour.
    `high`: from the brow (face point 9) to the chin (152) on the clay in mm; `brow`: how far the brow lies above the middle of the head."""
    mm = high / (face[152, 1] - face[9, 1])
    m = (parts == IS["hair"]).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, l, st, _ = cv2.connectedComponentsWithStats(m)
    m = l == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else m > 0
    x0 = (face[9, 0] + face[152, 0]) / 2
    rows = np.flatnonzero(m.sum(1) * mm > 8)
    y = brow - (rows - face[9, 1]) * mm
    ends = np.array([(x0 - np.flatnonzero(m[r]).min(), np.flatnonzero(m[r]).max() - x0) for r in rows]) * mm
    out = []
    for side in ends.T:  # the lowest rows show a lock on one side only; there the width above it counts
        there = (side > 40) | (rows < face[9, 1])
        out.append(soft(np.interp(np.arange(len(side)), np.flatnonzero(there), side[there]), 12 / mm))
    return y, out[0], out[1], np.percentile(rgb[m], 65, axis=0)


def soft(a: np.ndarray, s: float) -> np.ndarray:
    r = int(3 * s)
    k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
    return np.convolve(np.pad(a.astype(float), r, mode="edge"), k / k.sum(), "valid")


def shape(c: C.Clay, rgb: np.ndarray, parts: np.ndarray, face: np.ndarray, clay_face: np.ndarray, clay_mm: float, clay_mid_y: float) -> Hair:
    """`face` and `clay_face`: the same face points in her picture and in a front view of the clay with `clay_mm` millimetres a pixel, whose middle of the head stands at the height `clay_mid_y`."""
    high, brow = (clay_face[152, 1] - clay_face[9, 1]) * clay_mm, (clay_mid_y - clay_face[9, 1]) * clay_mm
    y, right, left, colour = widths(rgb, parts, face, high, brow)
    top, long = float(y.max()), float(-np.quantile(y, .012))
    long += BEHIND * ramp(110, 150, np.array(long))  # hair that reaches the shoulders goes on behind them, where a picture from the front doesn't show it
    o = np.argsort(y)
    vm = (c.v[:c.eyes] - middle(c)) * 1e3
    X, Y, Z = np.meshgrid(np.arange(-210, 211, STEP), np.arange(-long, top, STEP), np.arange(-220, 131, STEP), indexing="ij")
    wide = np.where(X < 0, np.interp(Y, y[o], right[o]), np.interp(Y, y[o], left[o]))
    back = float(vm[vm[:, 1] > -20, 2].min())
    levels = np.arange(-long - 10, -60, 5)
    spine = np.array([vm[(abs(vm[:, 1] - h) < 6) & (abs(vm[:, 0]) < 70), 2].min() for h in levels]) if len(levels) else np.array([back])
    spine = np.interp(Y, levels, spine) if len(levels) else np.full(Y.shape, back)
    dome = np.sqrt(np.clip(1 - ((Y + 35) / (top + 35)).clip(0, 1) ** 2.6, 0, 1))
    # Hair lies behind this line: over the forehead, down the temple to the ear, behind the ear, and from the neck on behind the shoulders.
    line = np.where(Y > 62, 60 + (Y - 62) * -.2, np.where(Y > 5, 60 - (62 - Y), np.where(Y > -20, 3 - (5 - Y) * .8, -17)))
    s = ramp(-80, -165, Y)
    line = (1 - s) * line + s * (spine + 6)
    front, deep = (1 - s) * 75 + s * (spine + 6), (1 - s) * (back - THICK) + s * (spine - THICK - 6)
    w = (1 - s) * wide + s * np.minimum(wide, 132 - 38 * ramp(-165, -max(long, 166), Y))
    on = (abs(X) / np.maximum(w, 1)) ** 2.4 + (abs(Z - (front + deep) / 2) / np.maximum((front - deep) / 2 * dome, 1)) ** 2.4 < 1
    on &= Z < line
    return Hair(np.stack([X[on], Y[on], Z[on]], 1) / 1e3 + middle(c), colour, top, long)


def paint(got: dict[str, np.ndarray], hair: Hair, yaw: float, pitch: float, mm: float, at: np.ndarray) -> None:
    """The shape over a view that clay.view has drawn of the same place."""
    h, w = got["on"].shape
    right, up, toward = C.axes(yaw, pitch)
    q = hair.points - at
    x, y, z = np.rint(w / 2 + q @ right * 1000 / mm).astype(int), np.rint(h / 2 - q @ up * 1000 / mm).astype(int), (q @ toward * 1000).astype(np.float32)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    near = np.full((h, w), -1e6, np.float32)
    np.maximum.at(near, (y[ok], x[ok]), z[ok])
    r = int(np.ceil(STEP / mm)) | 1
    near = cv2.dilate(near, np.ones((max(3, r),) * 2, np.uint8))
    on = (near > np.where(got["on"], np.nan_to_num(got["depth"], nan=-1e5), -1e5) + 1) & (near > -9e5)
    on = cv2.GaussianBlur(on.astype(np.float32), (0, 0), max(.8, 1.5 / mm)) > .5
    got["rgb"][on] = hair.colour
    got["normal"][on] = 0
    got["depth"][on] = near[on]
    got["fabric"][on] = False
    got["parts"][on] = IS["hair"]
    got["on"] |= on


def shirt(got: dict[str, np.ndarray], c: C.Clay, yaw: float, pitch: float, mm: float, at: np.ndarray) -> None:
    """A plain grey T-shirt as one flat shape, so that hair is seen against one colour: everything of the figure below the collar."""
    h, w = got["on"].shape
    right, up, toward = C.axes(yaw, pitch)
    y, x = np.nonzero(got["on"] & (got["parts"] != IS["hair"]))
    p = at + np.outer((x + .5 - w / 2) * mm / 1000, right) - np.outer((y + .5 - h / 2) * mm / 1000, up) + np.outer(got["depth"][y, x] / 1000, toward)
    neck = float(c.joint["head"][1])
    collar = neck - .085 + .05 * np.clip((.05 - p[:, 2]) / .10, 0, 1)
    low = (p[:, 1] < collar) | ((abs(p[:, 0]) > .105) & (p[:, 1] < neck + .02))
    a, b = y[low], x[low]
    got["rgb"][a, b] = SHIRT
    got["fabric"][a, b] = True
    got["parts"][a, b] = IS["upper_clothing"]
