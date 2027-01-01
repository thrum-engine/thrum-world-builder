"""One recording of one line, as the page wants it: every sound with its times, when the lips must be shut, how loud, and what is stressed."""

from __future__ import annotations

import numpy as np

from .align import QUIET, Model, Speech, align
from .words import VOWELS

LOUD_HZ = 100


def _band(x: np.ndarray, hz: int, low: float, high: float, wide: float = 0.006, hop: float = 0.001) -> np.ndarray:
    """Energy in dB between two frequencies, one value a millisecond."""
    n = int(wide * hz)
    at = (np.arange(int(len(x) / hz / hop) + 1) * hop * hz).astype(int)
    P = np.abs(np.fft.rfft(np.pad(x, (n // 2, 2 * n))[at[:, None] + np.arange(n)] * np.hanning(n), 1024)) ** 2
    f = np.arange(513) * hz / 1024
    return 10 * np.log10(P[:, (f >= low) & (f <= high)].sum(1) + 1e-9)


PAUSE = 0.15  # a silence longer than this is a pause; a shorter one before p or b is the lips being shut


def closures(x: np.ndarray, hz: int, sounds: list) -> list[dict]:
    """When the lips are shut, read off the sound itself: they shut where the ringing of the open mouth stops and part at the burst.

    May be a little before the recording begins. The aligner says roughly where to look. m and b still hum while shut, so only the band above the hum counts, and it is averaged
    over 14 ms, longer than one pulse of a deep voice. Only the burst of p and b is looked for in fine steps.
    """
    fine, E = _band(x, hz, 700, 6000), _band(x, hz, 700, 6000, 0.014)
    level = lambda a, b, q: float(np.percentile(E[max(0, int(a * 1e3)) : max(max(0, int(a * 1e3)) + 1, int(b * 1e3))], q))

    def crossing(at: float, reach: float, height: float, up: bool) -> float | None:
        """The moment nearest `at` at which the energy passes `height`."""
        t = np.arange(max(1, int((at - reach) * 1e3)), min(len(E), int((at + reach) * 1e3)))
        hit = t[(E[t] >= height) & (E[t - 1] < height)] if up else t[(E[t] < height) & (E[t - 1] >= height)]
        return hit[np.argmin(abs(hit - at * 1e3))] / 1e3 if len(hit) else None

    n, out, i = len(sounds), [], 0
    lips = lambda k: 0 <= k < n and sounds[k][0] in "MBP"
    gap = lambda k: sounds[k][2] - sounds[k][1] if 0 <= k < n and sounds[k][0] == QUIET else 0.0
    while i < n:
        if not lips(i):
            i += 1
            continue
        j = i
        while lips(j + 1) or (0 < gap(j + 1) < PAUSE and lips(j + 2)):
            j += 1 if lips(j + 1) else 2  # "mam packed": shut once, not twice
        a, b, last = sounds[i][1], sounds[j][2], sounds[j][0]
        silent = lambda part: all(s[0] == QUIET for s in part)  # nothing said before, or nothing after
        rested, final = silent(sounds[:i]) or gap(i - 1) >= PAUSE, silent(sounds[j + 1 :]) or gap(j + 1) >= PAUSE
        # ---- they part
        if last == "M":
            opened = b
            if not final:
                high, low = level(b + 0.015, b + 0.05, 50), level(max(a, b - 0.05), b - 0.01, 50)
                if high - low > 5:
                    opened = crossing(b, 0.025, (high + low) / 2, True) or b
        else:
            stop = sounds[j][1]
            t = np.arange(int(max(0, stop - (0.04 if gap(j - 1) else -0.012)) * 1e3), min(len(fine), int((b + 0.03) * 1e3)))
            low, high = np.percentile(fine[t], 10), fine[t].max()
            t = t[np.argmin(E[t]) :]  # after the quietest moment, or the hum of an m just before would pass for the burst
            over = t[fine[t] > low + 0.45 * (high - low)]
            opened = over[0] / 1e3 if high - low > 6 and len(over) else b
        # ---- they shut
        if rested:
            shut = min(a, opened) - (0.05 if sounds[i][0] == "M" else 0.09)
        elif gap(i - 1):
            shut = sounds[i - 1][1]  # the short silence before "big" is its b
        else:
            before, quiet = level(a - 0.055, a - 0.015, 60), level(a + 0.012, max(a + 0.02, min(opened - 0.005, a + 0.055)), 35)
            shut = (crossing(a, 0.03, (before + quiet) / 2, False) if before - quiet > 6 else None) or a
            if sounds[i - 1][0] in VOWELS and i == j and last != "M":  # "above", "fable": from the quietest moment back to where the vowel still rang, however late the aligner was
                k = max(0, int((opened - 0.07) * 1e3)) + int(np.argmin(E[max(0, int((opened - 0.07) * 1e3)) : max(1, int((opened - 0.004) * 1e3))]))
                rang = (E[k] + level(shut - 0.16, shut - 0.005, 75)) / 2
                while k > 0 and E[k] < rang:
                    k -= 1
                shut = min(shut, k / 1e3)
            if sounds[i - 1][0] in "TDKG":  # "it back": the tongue shuts first, so nobody hears when the lips join in. At least 50 ms before they part
                shut = min(shut, max(sounds[i - 1][1] + 0.01, opened - 0.05))
        out.append({"sounds": [i, j], "shut": round(float(shut), 3), "open": round(float(max(opened, shut + 0.02)), 3), "rested": bool(rested), "final": bool(final)})
        i = j + 1
    return out


def pitch(x: np.ndarray, hz: int) -> np.ndarray:
    """Pitch in Hz, 100 times a second, 0 where there is none."""
    n, step, out = int(0.04 * hz), hz // LOUD_HZ, []
    y = np.pad(x, (n // 2, n))
    lo, hi = int(hz / 400), int(hz / 65)
    for i in range(int(len(x) / step) + 1):
        w = y[i * step : i * step + n] * np.hanning(n)
        r = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[: hi + 1]
        k = lo + int(r[lo:].argmax())
        out.append(hz / k if r[0] > 1e-4 and r[k] > 0.35 * r[0] else 0.0)
    return np.array(out)


def loudness(x: np.ndarray, hz: int) -> np.ndarray:
    """dB below this recording's loud passages, 100 times a second."""
    n, step = int(0.03 * hz), hz // LOUD_HZ
    y = np.pad(x, (n // 2, n)) ** 2
    c = np.r_[0, np.cumsum(y)]
    at = np.arange(int(len(x) / step) + 1) * step
    dB = 10 * np.log10((c[at + n] - c[at]) / n + 1e-9)
    return dB - np.percentile(dB[dB > dB.max() - 30], 85)


def stress(sounds: list, dB: np.ndarray, hz: np.ndarray, marks: list[int]) -> dict[int, float]:
    """The vowels a listener hears as stressed, 0..1: longer, louder and higher than the others in this line."""
    v = [i for i, s in enumerate(sounds) if s[0] in VOWELS]
    span = lambda a, i: a[int(sounds[i][1] * LOUD_HZ) : int(sounds[i][2] * LOUD_HZ) + 1]
    rows = np.array([[np.log(sounds[i][2] - sounds[i][1]), span(dB, i).max(), np.log(max(60, np.percentile(span(hz, i), 80)))] for i in v])
    z = (rows - rows.mean(0)) / (rows.std(0) + 1e-3) @ [0.4, 0.35, 0.45]
    return {i: round(float(np.clip(0.35 + 0.45 * s, 0, 1)), 2) for i, s in zip(v, z) if marks[i] == 1 and s > 0.25}


def take(model: Model, x: np.ndarray, hz: int, about: dict, voice: str, slack: float | None = 0.06) -> dict:
    s = Speech.of(x, hz, about, voice)
    found = align(model, s, slack)
    sounds = [(u, a, b) for u, a, b, _ in found]
    # Stress as the dictionary has it, found again by counting the sounds of each word.
    digit, left = [], {i: [q for q in w[2]] for i, w in enumerate(s.words)}
    for u, _, _, w in found:
        d = 0
        if w >= 0:
            while left[w]:
                q = left[w].pop(0)
                if q.strip("()012") == u:
                    d = 1 if q[-1] == "1" else 0
                    break
        digit.append(d)
    dB, f0 = loudness(x, hz), pitch(x, hz)
    first = {}
    for u, a, b, w in found:
        if w >= 0:
            first[w] = [first.get(w, [a])[0], b]
    strong = stress(sounds, dB, f0, digit)
    return {
        "text": about["text"],
        "seconds": round(len(x) / hz, 3),
        "sounds": [[u, round(a, 3), round(b, 3), strong.get(i, 0)] for i, (u, a, b) in enumerate(sounds)],
        "words": [[w[1], w[1] + len(w[0]), *(round(t, 3) for t in first[i])] for i, w in enumerate(s.words) if i in first],
        "shut": closures(x, hz, sounds),
        "loud": np.clip(np.rint(dB), -60, 12).astype(int).tolist(),
    }
