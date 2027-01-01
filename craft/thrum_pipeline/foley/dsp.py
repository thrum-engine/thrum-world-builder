"""Small deterministic building blocks for mono location sound, in metres and seconds."""

from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from scipy import signal

RATE = 48_000
TAU = 2 * np.pi
Rng = np.random.Generator


def stream(*keys: str) -> Rng:
    """Reordering cues or adding an unrelated layer cannot disturb another take."""
    key = hashlib.sha256("\0".join(keys).encode()).digest()[:16]
    return np.random.Generator(np.random.PCG64(int.from_bytes(key, "little")))


def frames(seconds: float) -> int:
    return round(RATE * seconds)


def time(n: int) -> np.ndarray:
    return np.arange(n) / RATE


def db(value: float) -> float:
    return float(20 * np.log10(max(1e-10, value)))


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x * x)))


def unit(x: np.ndarray) -> np.ndarray:
    return x / max(rms(x), 1e-10)


@lru_cache(maxsize=256)
def _filter(low: float, high: float, order: int) -> np.ndarray:
    return signal.butter(order, (low, high), btype="bandpass", fs=RATE, output="sos")


def band(x: np.ndarray, low: float, high: float, order: int = 2) -> np.ndarray:
    return signal.sosfilt(_filter(low, high, order), x)


def noise(rng: Rng, n: int, low: float, high: float, order: int = 2) -> np.ndarray:
    return unit(band(rng.standard_normal(n), low, high, order))


def drift(rng: Rng, n: int, hz: float) -> np.ndarray:
    """Continuous random modulation with a fixed, bounded range of -1 to 1."""
    steps = np.arange(n) * (hz / RATE)
    values = rng.uniform(-1, 1, int(steps[-1]) + 2)
    k = steps.astype(np.int32)
    fraction = steps - k
    smooth = fraction * fraction * (3 - 2 * fraction)
    return values[k] + (values[k + 1] - values[k]) * smooth


def phase(hz: np.ndarray) -> np.ndarray:
    return np.cumsum(hz) * (TAU / RATE)


def envelope(t: np.ndarray, attack: float, decay: float) -> np.ndarray:
    return -np.expm1(-t / attack) * np.exp(-t / decay)


def fade(x: np.ndarray, attack: float, release: float) -> np.ndarray:
    result = x.copy()
    for seconds, view in [(attack, result), (release, result[::-1])]:
        length = min(len(x), max(1, frames(seconds)))
        view[:length] *= np.sin(np.linspace(0, TAU / 4, length)) ** 2
    return result


def add(dst: np.ndarray, at: float, clip: np.ndarray, gain: float = 1.0) -> None:
    """Layer an event, clipping its time interval to the capture window."""
    offset = frames(at)
    lo, hi = max(0, -offset), min(len(clip), len(dst) - offset)
    if lo < hi:
        dst[offset + lo : offset + hi] += gain * clip[lo:hi]


def scatter(rng: Rng, seconds: float, per_second: float) -> np.ndarray:
    count = rng.poisson(seconds * per_second)
    return np.sort(rng.uniform(0, seconds, count))


def impact(n: int, modes: list[tuple[float, float, float]], attack: float = .001) -> np.ndarray:
    """Each mode is a physical resonance (Hz, relative amplitude, decay seconds)."""
    t = time(n)
    out = np.zeros(n)
    for hz, amplitude, decay in modes:
        out += amplitude * np.sin(TAU * hz * t) * envelope(t, attack, decay)
    return out


def early_reflections(x: np.ndarray, rng: Rng, wet: float, scale: float = 1.0) -> np.ndarray:
    """Short early arrivals off local surfaces. Leave the room tail to the game."""
    reflections = np.zeros_like(x)
    for delay, gain in ((.009, .47), (.023, -.32), (.036, .28), (.063, .23), (.087, -.18)):
        add(reflections, delay * rng.uniform(.86, 1.14) * scale, x, gain)
    return x + wet * band(reflections, 108, 4360)


def join_loop(x: np.ndarray, n: int) -> np.ndarray:
    """Equal-power overlap, with both sides of the wrap from adjacent samples."""
    overlap = len(x) - n
    angle = np.linspace(0, TAU / 4, overlap)
    out = x[:n].copy()
    out[:overlap] = np.sin(angle) * x[:overlap] + np.cos(angle) * x[n:]
    # Move the seam by at most 4 ms to a low-slope crossing. No repeated
    # endpoint sample, musical time grid or imposed silence at the join.
    width = min(n - 1, frames(.004))
    score = np.abs(np.diff(out[: width + 1])) + .015 * np.abs(out[1 : width + 1])
    return np.roll(out, -1 - int(np.argmin(score)))
