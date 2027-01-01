"""Travel and distant work assembled from field noise and contact sounds."""

from __future__ import annotations

import numpy as np

from .dsp import RATE, Rng, add, band, drift, early_reflections, fade, frames, noise, phase, scatter, unit
from .field import lap, water
from .objects import creak, rope, tap


def skiff(n: int, rng: Rng, *, motor: float = .0) -> np.ndarray:
    wake = water(n, rng, swell=.42, density=.81)
    surge = drift(rng, n, .94)
    x = .76 * wake + (.18 + .09 * surge) * noise(rng, n, 1270, 6900)
    x += .35 * noise(rng, n, 72, 179) * (.8 + .26 * drift(rng, n, 2.71))
    if motor:
        angle = phase(51 * (1 + .029 * surge + .012 * drift(rng, n, 11)))
        x += motor * np.tanh(np.sin(angle) + np.sin(angle * 2) + .71 * np.sin(angle * 6))
    for at in scatter(rng, n / RATE, 1.57):
        add(x, at, lap(rng, rng.uniform(.26, .53), .57), .77)
        add(x, at, tap(rng, weight=.94), .25)
    for at in scatter(rng, n / RATE, .67):
        add(x, at, creak(frames(.62), rng, tension=.28), .17)
    return x


def cart(n: int, rng: Rng, *, speed: float = .42) -> np.ndarray:
    wobble = phase((1.7 + 1.21 * speed) * (1 + .077 * drift(rng, n, 2.61)))
    x = .32 * noise(rng, n, 61, 220) * (.73 + .33 * np.cos(wobble))
    x += .14 * noise(rng, n, 280, 1140) * (.72 + .26 * drift(rng, n, 27))
    for at in scatter(rng, n / RATE, 7 + 12 * speed):
        stone = tap(rng, weight=rng.uniform(.56, .94))
        add(x, at, stone, rng.uniform(.11, .38))
        add(x, at + .028, stone, .14)
        if rng.random() < .24:
            add(x, at + .021, tap(rng, metal=True, weight=.89), .11)
    for at in scatter(rng, n / RATE, 1.47):
        add(x, at, creak(frames(rng.uniform(.17, .43)), rng, tension=.62), .39)
    return x


def workyard(n: int, rng: Rng, *, bustle: float = .51) -> np.ndarray:
    """Distant quay activity, without speech, rhythmic loops or recorded crowds."""
    x = .21 * noise(rng, n, 47, 149) * (.79 + .22 * drift(rng, n, .77))
    # Stagger muffled breaths and indistinct vowel-like noise in the distance.
    for at in scatter(rng, n / RATE, 4 + 8 * bustle):
        m = frames(rng.uniform(.17, .74))
        body = noise(rng, m, 128, 480)
        jaw = rng.uniform(530, 1180)
        body += .43 * noise(rng, m, jaw, jaw + 177)
        body *= (.58 + .4 * drift(rng, m, 8.3)) * (.67 + .3 * np.sin(phase(156 + 34 * drift(rng, m, 4))))
        add(x, at, fade(body, .076, .21), rng.uniform(.043, .22))
    work = np.zeros(n)
    for onset in scatter(rng, n / RATE, .27 + .48 * bustle):
        for _ in range(rng.integers(1, 5)):
            add(work, onset, tap(rng, weight=.75), .91)
            add(work, onset + .004, tap(rng, metal=True, weight=.52), .77)
            onset += rng.uniform(.21, .57)
    for at in scatter(rng, n / RATE, .34):
        add(work, at, rope(frames(rng.uniform(.46, 1.12)), rng), .29)
        add(work, at + .31, creak(frames(.92), rng, tension=.75), .26)
    return x + .091 * unit(early_reflections(band(work, 129, 2630), rng, 1.42, 3.0))
