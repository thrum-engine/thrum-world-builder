"""Resonant objects, stick-slip friction and contact with different walking surfaces."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .dsp import RATE, Rng, add, band, drift, early_reflections, envelope, fade, frames, impact, noise, phase, scatter, time, unit
from .field import bubble, lap


def tap(rng: Rng, *, metal: bool = False, weight: float = .5) -> np.ndarray:
    materials = (
        [(136, .69, .041), (247, .45, .029), (369, .34, .028), (593, .27, .019), (1235, .24, .014)],
        [(483, .42, .016), (1363, .46, .014), (2351, .29, .011), (3197, .28, .009)],
    )
    scale = (1.35 - .71 * weight) * rng.uniform(.92, 1.07)
    modes = [(hz * scale * rng.uniform(.86, 1.14), gain, decay) for hz, gain, decay in materials[int(metal)]]
    n = frames(.26)
    x = impact(n, modes, .00042)
    x += .69 * noise(rng, n, 237, 1994 if metal else 605) * envelope(time(n), .0013, .021)
    x += .64 * noise(rng, n, 688, 8770 if metal else 3540) * envelope(time(n), .00039, .012)
    if metal:
        add(x, rng.uniform(.004, .013), x.copy(), .37)
    return fade(x, .00031, .029)


def bell(n: int, rng: Rng, *, weight: float = .6) -> np.ndarray:
    """A mooring bell has beating pairs of inharmonic rim and shell modes."""
    modes = [(246, .44, .72), (461, .83, .86), (463.6, .48, .71),
             (631, .48, .51), (891, .73, .36), (1172, .76, .35),
             (1603, .56, .26), (2159, .32, .19), (2861, .24, .104), (4013, .22, .051)]
    x = impact(n, [(f * (1.35 - .61 * weight), gain, decay) for f, gain, decay in modes], .0024)
    add(x, 0, tap(rng, metal=True, weight=.94), .64)
    add(x, .067, tap(rng, metal=True, weight=.36), .19)
    add(x, .134, x.copy(), .16)
    return early_reflections(x, rng, .55, 1.6)


def creak(n: int, rng: Rng, *, tension: float = .44) -> np.ndarray:
    """Strain rises, slips in small impulses and loads up once more."""
    t = time(n)
    u = t / max(t[-1], .01)
    stress = (.22 + .78 * np.sin(np.pi * u) ** .56) * (.62 + .38 * drift(rng, n, 5))
    # Stick-slip yields irregular bursts of force. They all excite the
    # same plank, so its body resonances stay put as the strain changes.
    force = np.zeros(n)
    at = .002
    while at < n / RATE:
        pressure = stress[min(frames(at), n - 1)]
        m = frames(rng.uniform(.005, .029))
        pulse = rng.standard_normal(m) * envelope(time(m), .00037, .0016)
        add(force, at, pulse, (.21 + pressure) * rng.uniform(.69, 1.41))
        at += rng.uniform(.51, 1.46) / ((11 + 62 * tension) * (.37 + 1.31 * pressure))
    x = np.zeros(n)
    for hz, gain, q in [(141, .12, 4), (243, .19, 9), (473, .18, 19), (817, .14, 14), (1510, .068, 14)]:
        b, a = signal.iirpeak(hz * rng.uniform(.91, 1.07) * (.71 + .78 * tension), q, fs=RATE)
        x += gain * unit(signal.lfilter(b, a, force))
    x += .056 * unit(band(force, 367, 3391))
    # A thin sustained rub between slips. Near-resonant partials come and
    # go as different wood fibres take the load.
    for hz, q, amount in [(216, 18, .24), (546, 27, .16), (1190, 11, .093)]:
        b, a = signal.iirpeak(hz * (.67 + .79 * tension), q, fs=RATE)
        scrape = unit(signal.lfilter(b, a, rng.standard_normal(n)))
        x += amount * scrape * stress * (1 + .69 * drift(rng, n, 5))
    x = np.tanh(.89 * x) * .62
    friction = np.zeros(n)
    for j in range(5):
        pitch = rng.uniform(173, 261) * (1 + .41 * tension)
        scrape = phase(pitch * (1 + .059 * drift(rng, n, 4) + .061 * drift(rng, n, 113)))
        friction += np.sin(scrape) * (.57 + .39 * drift(rng, n, 6.7))
    x += .24 * friction * stress
    x += .137 * noise(rng, n, 527, 2413) * stress
    return fade(x, .008, .053)


def rope(n: int, rng: Rng, *, tension: float = .68) -> np.ndarray:
    t = time(n)
    tension_wave = np.sin(np.pi * t / max(t[-1], .01))
    rub = .71 * noise(rng, n, 431, 1612) + .24 * noise(rng, n, 1590, 6950)
    weave = phase(44 + tension * (127 * tension_wave + 23 * drift(rng, n, 6)))
    x = rub * (.33 + .29 * np.sin(weave)) * (.68 + .48 * drift(rng, n, 19))
    x += .29 * creak(n, rng, tension=tension)
    x *= .19 + .81 * tension_wave
    add(x, .012, tap(rng, weight=.51), .21)
    return fade(x, .006, .088)


def latch(n: int, rng: Rng) -> np.ndarray:
    x = np.zeros(n)
    add(x, 0, tap(rng, metal=True, weight=.62), .84)
    add(x, .034, tap(rng, metal=True, weight=.88), .31)
    add(x, .076, tap(rng, weight=.95), .69)
    add(x, .084, tap(rng, metal=True, weight=.76), .48)
    return x


def door(n: int, rng: Rng, *, weight: float = .75) -> np.ndarray:
    x = np.zeros(n)
    add(x, 0, latch(frames(.24), rng), .53)
    add(x, .047, creak(round(n * .76), rng, tension=.79), .63)
    add(x, .073, creak(round(n * .62), rng, tension=.19), .34)
    hinge = phase((746 + 112 * drift(rng, n, 3.1)) * (1 + .056 * noise(rng, n, 130, 834)))
    x += .34 * np.sin(hinge) * (.61 + .38 * drift(rng, n, 5)) * envelope(time(n), .14, .44)
    add(x, n / RATE * .79, tap(rng, weight=weight), .69)
    return early_reflections(x, rng, .35)


def ratchet(n: int, rng: Rng, *, speed: float = .54) -> np.ndarray:
    x = .78 * rope(n, rng) + .24 * creak(n, rng, tension=.24)
    rim = impact(frames(.38), [(1156, .48, .054), (1793, .61, .061), (2643, .37, .042), (3687, .19, .013)])
    cursor = .002
    while cursor < n / RATE * .94:
        force = np.sin(np.pi * cursor * RATE / n)
        add(x, cursor, tap(rng, metal=True, weight=.76), rng.uniform(.26, .38))
        add(x, cursor + .013, rim, rng.uniform(.18, .39))
        add(x, cursor + .019, tap(rng, weight=.71), .21)
        cursor += (.204 - .08 * speed) * rng.uniform(.81, 1.13) / (.61 + force)
    add(x, n / RATE * .87, latch(frames(.28), rng), .73)
    return early_reflections(x, rng, .22)


def foot(n: int, rng: Rng, *, surface: str = "wood") -> np.ndarray:
    """Differentiated heel, sole roll, toe release and surface response."""
    hard = surface in {"stone", "wood"}
    x = np.zeros(n)
    for heel, at in [(True, .001), (False, rng.uniform(.063, .105))]:
        size = rng.uniform(.91, 1.17) * (1 if heel else 1.27)
        m = frames(.28)
        heel_gain = .83 if heel else .48
        low = impact(m, [(81 * size, .65, .041), (133 * size, .49, .028)], .003)
        low += .53 * noise(rng, m, 79, 277) * envelope(time(m), .0027, .033)
        add(x, at, low, heel_gain)
        if surface == "wood":
            add(x, at, tap(rng, weight=.86 if heel else .41), heel_gain * .64)
        if surface == "water":
            add(x, at, lap(rng, .24, .85), heel_gain * 1.31)
    toe = noise(rng, frames(.16), 520 if hard else 171, 5700 if hard else 1620)
    add(x, .034, fade(toe, .062, .09), .063 if hard else .121)
    if surface == "wood":
        add(x, .023, creak(frames(.22), rng, tension=.36), .19)
    if surface == "stone":
        add(x, .002, tap(rng, weight=.26), .37)
        for at in scatter(rng, .16, 134):
            grit = noise(rng, frames(.014), 1102, 6951)
            add(x, at, fade(grit, .0013, .01), rng.uniform(.044, .16))
    if surface in {"mud", "water"}:
        wet = surface == "water"
        release = noise(rng, frames(.22), 198, 3960 if wet else 1090)
        add(x, .072, fade(release, .077, .148), .14)
        for at in scatter(rng, .33, 161 if wet else 87):
            add(x, .032 + at, bubble(rng, rng.uniform(.53, 1.25) if wet else rng.uniform(.86, 2.06)), rng.uniform(.13, .26))
    return early_reflections(x, rng, .19)
