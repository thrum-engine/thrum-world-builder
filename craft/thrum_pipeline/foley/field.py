"""Air, water and rain. Shape broad continua with correlated physical events."""

from __future__ import annotations

import numpy as np

from .dsp import RATE, Rng, add, band, drift, envelope, fade, frames, noise, phase, scatter, time, unit


def bubble(rng: Rng, size: float) -> np.ndarray:
    """A collapsing air pocket. Smaller voids have shorter, higher resonances."""
    hz = rng.uniform(584, 2150) / size
    decay = rng.uniform(.0029, .0096) * size
    t = time(frames(decay * 5))
    angle = phase(hz * (1 + rng.uniform(.042, .134) * (1 - np.exp(-t / .006))))
    ring = np.sin(angle + .18 * np.sin(angle * 1.24))
    spray = rng.standard_normal(len(t))
    return (ring + .62 * spray) * envelope(t, .00056, decay)


def lap(rng: Rng, seconds: float, size: float) -> np.ndarray:
    n = frames(seconds)
    t = time(n)
    # First the short pressure front, then a cluster of bubbles and foam.
    x = .34 * noise(rng, n, 68, 294) * envelope(t, .034, seconds * .25)
    x += .32 * noise(rng, n, 390, 2850) * envelope(t, .071, seconds * .32)
    x += .13 * noise(rng, n, 2610, 7700) * envelope(t, .067, seconds * .24)
    x *= .87 + .36 * drift(rng, n, 22)
    for at in scatter(rng, seconds * .69, 93):
        add(x, at, bubble(rng, rng.uniform(.51, 1.38) * size), rng.uniform(.083, .34))
    return fade(x, .004, .068)


def water(n: int, rng: Rng, *, swell: float = .2, density: float = .6) -> np.ndarray:
    """Sheltered shallows through to the broken wash on a harbour wall."""
    seconds = n / RATE
    surge = drift(rng, n, .34 + .4 * (1 - swell))
    eddy = drift(rng, n, 1.72)
    x = (.11 + .32 * swell) * noise(rng, n, 59, 205) * (1 + .35 * surge)
    x += .14 * noise(rng, n, 149, 626) * (1 + .34 * eddy)
    x += (.067 + .14 * swell) * noise(rng, n, 540, 4430) * (1 + .39 * surge + .28 * eddy)
    current = np.zeros(n)
    for at in scatter(rng, seconds, 95 + 190 * density):
        scale = rng.uniform(.4, 1.47)
        add(current, at, bubble(rng, scale), rng.uniform(.04, .23) * scale)
    x += band(current, 138, 5270) * (1.77 + .71 * eddy)
    for at in scatter(rng, seconds, 1.6 + 1.3 * density):
        length = rng.uniform(.22, .61) * (1 + swell)
        strike = lap(rng, length, .76 + swell)
        add(x, at, strike, (.7 + .43 * surge[frames(at) % n]) * rng.uniform(.77, 1.85))
    return x


def wind(n: int, rng: Rng, *, foliage: float = .6) -> np.ndarray:
    """The same gust opens the fronds, whistles in the gaps and passes."""
    gust = .7 + .57 * drift(rng, n, .37) + .13 * drift(rng, n, 1.76)
    x = .75 * noise(rng, n, 79, 315)
    x += .34 * noise(rng, n, 252, 810)
    x += .22 * noise(rng, n, 490, 4580) * (1 + .55 * drift(rng, n, 7.1))
    x += .09 * noise(rng, n, 1510, 6950)
    x *= gust
    # Short crinkling packets, concentrated on the gust's crest.
    for at in scatter(rng, n / RATE, 14 * foliage):
        level = gust[frames(at) % n]
        m = frames(rng.uniform(.093, .52))
        fronds = noise(rng, m, 900, 4770) * (.58 + .4 * drift(rng, m, 34))
        fronds += .28 * noise(rng, m, 4200, 7600)
        add(x, at, fade(fronds, .051, .19), level ** 1.7 * rng.uniform(.05, .34))
    return x


def rain(n: int, rng: Rng, *, density: float = .65, canopy: float = .75) -> np.ndarray:
    """Far hiss, spray on water and sparse near impacts on broad leaves."""
    intensity = .92 + .16 * drift(rng, n, .47) + .09 * drift(rng, n, 1.73)
    x = noise(rng, n, 338, 2801) * .43 + noise(rng, n, 2130, 9120) * .33
    x += .22 * noise(rng, n, 154, 740)
    for lo, hi, rate, level in [(895, 6140, 2900, .28), (820, 1860, 238, .17), (318, 589, 58, .13)]:
        impacts = np.zeros(n)
        times = (scatter(rng, n / RATE, rate * density) * RATE).astype(int)
        impacts[times] = rng.normal(size=len(times))
        x += level * unit(band(impacts, lo, hi)) if len(times) else 0
    for at in scatter(rng, n / RATE, 42 * canopy):
        m = frames(rng.uniform(.026, .091))
        t = time(m)
        hz = rng.uniform(367, 930)
        pat = np.sin(phase(hz * (1 - .27 * (1 - np.exp(-t / .012)))))
        pat += .56 * noise(rng, m, 1190, 8310)
        add(x, at, pat * envelope(t, .0011, m / RATE * .18), rng.uniform(.28, 1.13))
    return x * intensity
