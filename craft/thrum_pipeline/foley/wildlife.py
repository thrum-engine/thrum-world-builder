"""Parameterized animal calls. These evoke a habitat and do not identify a species."""

from __future__ import annotations

import numpy as np

from .dsp import RATE, TAU, Rng, add, band, drift, early_reflections, fade, frames, noise, phase, time, unit


def insects(n: int, rng: Rng, *, activity: float = .65) -> np.ndarray:
    """A distant chorus with nearer individual trills at uneven intervals."""
    x = .22 * noise(rng, n, 3210, 6650) * (.79 + .18 * drift(rng, n, 4))
    for _ in range(7):
        carrier = rng.uniform(3150, 6240)
        speed = rng.uniform(28, 79)
        texture = noise(rng, n, carrier * .97, carrier * 1.037)
        pulse = np.cos(phase(speed * (1 + .13 * drift(rng, n, 1.6))))
        activity_curve = (.5 + .5 * drift(rng, n, rng.uniform(.72, 2.67))) ** 1.5
        x += texture * (.52 + .42 * pulse) * activity_curve * rng.uniform(.23, .62)
    for _ in range(3):
        at = rng.uniform(.04, .81)
        hz = rng.uniform(3020, 5030)
        while at < n / RATE:
            count = rng.integers(2, 6)
            for _ in range(count):
                t = time(frames(rng.uniform(.032, .086)))
                angle = phase(hz * (1 + .042 * drift(rng, len(t), 48) + .027 * np.sin(TAU * t * 94)))
                wing = np.sin(angle) + .32 * noise(rng, len(t), hz * .87, hz * 1.13)
                add(x, at, fade(wing, .011, .018), rng.uniform(.24, .71))
                at += rng.uniform(.068, .112)
            at += rng.uniform(.18, .98) / max(.1, activity)
    return x


def frog(n: int, rng: Rng, *, size: float = .69) -> np.ndarray:
    """Pulsed throat excitation through two moving vocal-sac resonances."""
    t = time(n)
    length = max(t[-1], .1)
    if size < .39:
        # A smaller tree frog's short rising peep carries above the water.
        pitch = rng.uniform(1620, 2450)
        contour = .79 + .29 * (1 - np.exp(-t / .056)) + .019 * drift(rng, n, 67)
        voice = np.sin(phase(pitch * contour))
        voice += .16 * noise(rng, n, pitch * .86, pitch * 1.37)
        voice *= .75 + .23 * np.sin(phase(39 + 11 * drift(rng, n, 18)))
        return fade(voice * (.79 + .21 * drift(rng, n, 8)), .028, .084)
    pitch = rng.uniform(134, 219) * (1.65 - .96 * size)
    air = drift(rng, n, 34)
    swell = np.sin(np.pi * t / length)
    angle = phase(pitch * (.92 + .28 * swell + .058 * air))
    voice = np.tanh(2.4 * np.sin(angle) + .51 * np.sin(2.16 * angle))
    voice += .39 * noise(rng, n, 221, 1306)
    sac = 715 * (1.67 - size)
    vowel = .67 * unit(band(voice, sac * .67, sac * 1.4))
    vowel += .27 * unit(band(voice, sac * 1.7, sac * 2.29))
    pulse_hz = rng.uniform(8, 24) * (1 + .37 * swell + .19 * drift(rng, n, 9.2))
    pulses = (.5 + .5 * np.cos(phase(pulse_hz))) ** 1.6
    body = (.19 * voice + vowel) * (.49 + .51 * pulses)
    return fade(body * (.37 + .63 * swell), .009, .063)


def heron(n: int, rng: Rng, *, size: float = .77) -> np.ndarray:
    """Rasping, downward air-sac call shaped by a rough constricted throat."""
    t = time(n)
    x = t / max(t[-1], .01)
    push = np.sin(np.pi * x) ** .68
    pitch = rng.uniform(264, 331) * (1.44 - .62 * size)
    jitter = .088 * drift(rng, n, 96) + .046 * drift(rng, n, 173)
    throat = phase(pitch * (1.21 - .5 * x + .11 * push + jitter))
    hiss = noise(rng, n, 280, 3990)
    rasp = np.tanh(2.2 * (np.sin(throat) + .57 * np.sin(throat * .48 + .27 * hiss)))
    rasp += .74 * hiss
    bark = .54 * unit(band(rasp, 478, 915)) + .61 * unit(band(rasp, 1150, 1840))
    bark += .38 * unit(band(rasp, 1870, 4150))
    bark *= np.clip(.8 + .29 * drift(rng, n, 71), .1, 1.1)
    return fade(bark * (.26 + .74 * push), .013, .089)


def _rattle(n: int, rng: Rng) -> np.ndarray:
    """A distant short rattling chatter over the creek."""
    t = time(n)
    beat = phase(19 * (1 + .29 * drift(rng, n, 8)))
    freq = rng.uniform(1490, 2110) * (1 + .19 * np.sin(beat) + .044 * drift(rng, n, 54))
    whistle = np.sin(phase(freq))
    whistle += .36 * noise(rng, n, 1740, 3420)
    return fade(whistle * (.5 + .5 * np.cos(beat)) ** 1.7, .042, .104)


def colony(n: int, rng: Rng, *, birds: bool = False, density: float = .52) -> np.ndarray:
    """Stagger individuals and call-and-response timing on a single emitter."""
    x = np.zeros(n)
    for voice in range(4 if birds else 5):
        body_size = rng.uniform(.39, .98)
        at = voice * (1.72 if birds else .74) + rng.uniform(.17, 1.14) if voice else -.032
        while at < n / RATE:
            if birds and voice % 2:
                event = _rattle(frames(rng.uniform(.24, .65)), rng)
            elif birds:
                event = heron(frames(rng.uniform(.23, .41)), rng, size=body_size)
            else:
                event = frog(frames(rng.uniform(.15, .41)), rng, size=.26 if voice == 2 else body_size)
            depth = rng.uniform(.21, .76) * (.48 if voice > 1 else .77)
            add(x, at, event, depth)
            if rng.random() < (.33 if birds else .72):
                stretch = rng.uniform(.91, 1.07)
                reply = np.interp(np.arange(0, len(event), stretch), np.arange(len(event)), event)
                add(x, at + len(event) / RATE + rng.uniform(.084, .25), reply, depth * .71)
            at += rng.uniform(2.25, 4.9) * (1.16 if birds else .72) / max(.17, density)
    # Distant ripples reflect the calls across an open stretch of water.
    return early_reflections(band(x, 152, 4140), rng, .68, 2.76)
