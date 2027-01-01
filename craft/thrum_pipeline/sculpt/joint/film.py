"""What a camera makes of light, and back again. web/lab/skin/film.js draws with the same curve: change both or neither, tests/test_joint_film.py holds them together.

Every colour goes through the curve by itself, as in a camera. That is most of what makes skin look photographed: where it is brightly lit red is squeezed before green and
blue, so it goes pale, and in the shade it keeps more and more of its colour. A curve that leaves hues alone gives the same orange in light and shade, as a painted doll has.
The curve was measured on 1,800 freckles in five pictures of one face: a freckle takes the same share of light from every lamp, so how much darker it is shown at each
brightness is the slope there: 2.1 at a tenth, 1.35 at a third, 0.75 at seven tenths. It is that of the camera, not of the person.
"""

from __future__ import annotations

import os

import numpy as np

A, B, P = 0.70, 0.727, 0.70  # shown = exp(A - B light^-P); middle grey, 0.18, is shown as it is
TOE, STEEP = 0.1, 2.1  # darker than this it goes on as a plain power
SOFT = 0.9  # lighter than this it rolls off, and only a wall in full light becomes white
MOST = float(np.exp(A))
ROLL = (MOST - SOFT) / (1 - SOFT)
E_TOE = ((A - np.log(TOE)) / B) ** (-1 / P)
OLD = os.environ.get("THRUM_FILM") == "old"  # the curve before 30 December 2026: 1.35 all the way, hues kept


def shown(light: np.ndarray) -> np.ndarray:
    """How bright a picture shows this much light: linear numbers, 1 is white."""
    e = np.maximum(np.asarray(light, np.float64), 1e-9)
    if OLD:
        c = 0.18 * (e / 0.18) ** 1.35
        p = c.max(-1, keepdims=True)
        q = np.where(p < 0.7, p, 1 - 0.09 / np.maximum(p - 0.4, 1e-6))
        return np.where(p < 0.7, c, c * q / np.maximum(p, 1e-9) + (q - c * q / np.maximum(p, 1e-9)) * (1 - 1 / (0.15 * (p - q) + 1)))
    y = np.where(e < E_TOE, TOE * (e / E_TOE) ** STEEP, np.exp(A - B * e**-P))
    return np.where(y < SOFT, y, 1 - (1 - SOFT) * np.clip((MOST - y) / (MOST - SOFT), 0, 1) ** ROLL)


def scene(shown_: np.ndarray, most: float = 0.9925) -> np.ndarray:
    """How much light it was that a picture shows as this, on linear numbers. most: what is as white as this could be any brighter, and is taken for this white."""
    q = np.clip(np.asarray(shown_, np.float64), 0, None)
    if OLD:
        top = q.max(-1, keepdims=True)
        p = np.where(top < 0.7, top, 0.09 / np.maximum(1 - top, 0.02) + 0.4)
        return 0.18 * np.maximum(q * p / np.maximum(top, 1e-6) / 0.18, 1e-9) ** (1 / 1.35)
    q = np.minimum(q, most)
    y = np.where(q < SOFT, q, MOST - (MOST - SOFT) * (np.maximum(1 - q, 1e-9) / (1 - SOFT)) ** (1 / ROLL))
    return np.where(y < TOE, E_TOE * (np.maximum(y, 1e-7) / TOE) ** (1 / STEEP), ((A - np.log(np.maximum(y, TOE))) / B) ** (-1 / P))


def slope(shown_: np.ndarray) -> np.ndarray:
    """How much darker, in log units, a picture shows what lost one log unit of light: where a mark on the skin is this light."""
    y = np.clip(np.asarray(shown_, np.float64), 1e-4, 0.985)
    if OLD:
        return np.full(y.shape, 1.35)
    d = 1e-3
    return (np.log(shown(scene(y) * (1 + d))) - np.log(shown(scene(y)))) / np.log(1 + d)


def linear(rgb: np.ndarray) -> np.ndarray:
    """Bytes of a picture as linear numbers."""
    c = np.asarray(rgb, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
