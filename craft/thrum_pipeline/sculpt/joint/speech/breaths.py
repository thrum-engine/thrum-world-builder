"""Gives a recording what a voice model leaves out: air drawn in before a phrase, and a room that is not dead silent between words.

Air rushing in is noise, coloured by the mouth it passes. The colour is taken from the speaker's own whisper, so the breath belongs to the voice.
How long and how loud: speakers draw breath in 0.3 to 0.6 s before a sentence and faster within one, some 25 to 35 dB below their voice.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, lfilter, resample_poly, sosfilt

from .align import QUIET

HALF = 22050  # the colour is worked out at half the rate, which is plenty for noise


def tract(x: np.ndarray, hz: int, order: int = 20) -> np.ndarray:
    """The mouth as a filter, from the voiceless parts of a whisper."""
    y = resample_poly(x, 1, hz // HALF) if hz != HALF else x
    y = lfilter([1, -0.86], [1], y)  # what voice is left in a whisper leans on the low tones; rushing air does not
    n, step = int(0.03 * HALF), int(0.01 * HALF)
    w = y[np.arange(0, len(y) - n, step)[:, None] + np.arange(n)] * np.hanning(n)
    loud = (w**2).sum(1)
    crossings = (np.diff(np.sign(w), axis=1) != 0).mean(1)
    own = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[:, : n // 2]
    hum = own[:, HALF // 420 :].max(1) / np.maximum(own[:, 0], 1e-12)  # how much voice there is in it: whispers have some left
    heard = loud > np.percentile(loud, 40)
    keep = heard & (crossings < np.percentile(crossings[heard], 55)) & (hum < np.percentile(hum[heard], 40))  # open sounds, not s and sh, and breathed
    r = np.fft.irfft((np.abs(np.fft.rfft(w[keep] / np.sqrt(loud[keep, None]), 2 * n)) ** 2).mean(0))[: order + 1]
    r[0] *= 1.0005
    return np.r_[1, -solve_toeplitz(r[:-1], r[1:])] * 0.945 ** np.arange(order + 1)  # with the voice box open the mouth rings less sharply


def draw(seconds: float, a: np.ndarray, hz: int, rng, shaky: float = 0.0) -> np.ndarray:
    """One breath in, loudest near its end, peak level 1."""
    n = int(seconds * HALF)
    x = lfilter([1], a, rng.standard_normal(n + 400))[400:]
    x = sosfilt(butter(2, [380, 7000], "bandpass", fs=HALF, output="sos"), lfilter(*butter(1, 2400, fs=HALF), x))  # strongest near 1.6 kHz, as breaths are
    t = np.arange(n) / n
    e = np.clip(t / 0.72, 0, 1) ** 1.4 * np.clip((1 - t) / 0.16, 0, 1) ** 0.8
    flow = np.interp(np.arange(n), np.linspace(0, n, max(4, int(seconds * 14))), 1 + 0.13 * rng.standard_normal(max(4, int(seconds * 14))))
    if shaky:  # held-back tears: the air comes in two or three pulls
        flow = flow * (1 - shaky * (0.5 + 0.5 * np.cos(2 * np.pi * (5.6 * seconds * t + 0.15))))
    x = x * e * flow
    x /= np.sqrt(np.convolve(x**2, np.ones(441) / 441, "same").max()) + 1e-9
    return resample_poly(x, hz // HALF, 1) if hz != HALF else x


def where(sounds: list, first: float = 0.46, need: float = 0.30) -> list[tuple[float, float]]:
    """In which silences there is time to draw breath, and when: before the first word, and before a new phrase once some air has gone."""
    spoken = [(a, b) for u, a, b, *_ in sounds if u != QUIET]
    start, out = spoken[0][0], []
    out.append((max(0.0, start - 0.05 - min(first, start - 0.06)), start - 0.05))
    last = start
    for (_, b), (a, _) in zip(spoken, spoken[1:]):
        if a - b >= need and a - last > 1.6:
            long = min(0.42, a - b - 0.09)
            out.append((a - 0.045 - long, a - 0.045))
            last = a
    return [(float(a), float(b)) for a, b in out if b - a > 0.14]


def breathe(x: np.ndarray, hz: int, sounds: list, a: np.ndarray, *, level: float = -27.0, shaky: float = 0.0, seed: int = 0, floor: float = -66.0) -> tuple[np.ndarray, list]:
    """The recording with breaths in its silences, and when they are. level: dB against the loud passages of the voice."""
    rng = np.random.default_rng(seed)
    n = int(0.03 * hz)
    power = np.convolve(x**2, np.ones(n) / n, "same")
    loud = np.sqrt(np.percentile(power[power > power.max() * 1e-3], 85))
    y, times = x.astype(np.float64).copy(), where(sounds)
    for k, (p, q) in enumerate(times):
        b = draw(q - p, a, hz, rng, shaky) * loud * 10 ** ((level + (0 if k == 0 else 1.5) + rng.uniform(-1.5, 1.5)) / 20)
        i = int(p * hz)
        b = b[: len(y) - i]
        y[i : i + len(b)] += b
    room = lfilter([1], [1, -0.97], rng.standard_normal(len(y)))
    y += room / room.std() * loud * 10 ** (floor / 20)
    return np.clip(y, -1, 1).astype(np.float32), [[round(p, 3), round(q, 3)] for p, q in times]


def trim(x: np.ndarray, hz: int, before: float = 0.56, after: float = 0.30) -> np.ndarray:
    """The same silence before every line, long enough to draw breath in, and a gentle end."""
    n = int(0.01 * hz)
    dB = 10 * np.log10(np.convolve(x**2, np.ones(n) / n, "same") + 1e-12)
    on = np.flatnonzero(dB > dB.max() - 52)
    a, b = max(0, on[0] - int(0.012 * hz)), min(len(x), on[-1] + int(0.02 * hz))
    y = x[a:b].copy()
    k = min(len(y), int(0.018 * hz))
    y[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)) ** 2
    y[: int(0.004 * hz)] *= np.linspace(0, 1, int(0.004 * hz))
    return np.r_[np.zeros(int(before * hz), np.float32), y, np.zeros(int(after * hz), np.float32)].astype(np.float32)
