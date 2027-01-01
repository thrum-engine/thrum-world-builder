"""When does each sound happen? Finds it from a recording and its text.

The usual way: every sound is three short states with a typical spectrum, learned from sentences whose words are known, and the text is laid
over the recording along the most probable path. Learned here from scratch in numpy, from twenty-six people reading aloud and our own voices. A voice that
delivers its own times for sounds (Kokoro, Inworld, Azure) does not need this; one that knows only words or letters (ElevenLabs) gives it a head start.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dct
from scipy.ndimage import binary_erosion, uniform_filter1d

from .words import SOUNDS, spell

HOP = 0.005  # seconds between looks
STATES = 3
QUIET = "."  # silence, also between words
UNITS = [QUIET, *SOUNDS]
SPOKEN = 30  # dB below the loud passages: what is quieter counts as silence


def look(x: np.ndarray, hz: int, hop: float = HOP) -> np.ndarray:
    """Log energy in 26 bands from 60 to 7600 Hz, one row every 5 ms, each row centred on its moment."""
    n, step = 1024, hop * hz
    wide = int(0.020 * hz)
    rows = int(len(x) / step) + 1
    y = np.pad(np.append(x[0], x[1:] - 0.97 * x[:-1]), (wide // 2, wide))
    at = (np.arange(rows) * step).astype(int)
    P = np.abs(np.fft.rfft(y[at[:, None] + np.arange(wide)] * np.hanning(wide), n)) ** 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    edge = 700 * (10 ** (np.linspace(mel(60), mel(7600), 28) / 2595) - 1)
    f = np.arange(n // 2 + 1) * hz / n
    bank = np.clip(np.minimum((f - edge[:-2, None]) / np.diff(edge)[:-1, None], (edge[2:, None] - f) / np.diff(edge)[1:, None]), 0, None)
    return np.log(P @ bank.T + 1e-7)


def features(E: np.ndarray) -> np.ndarray:
    """Shape of the spectrum and how it is changing: 39 numbers per look."""
    c = dct(E, norm="ortho")[:, :13]
    slope = lambda a: sum(k * (np.roll(a, -k, 0) - np.roll(a, k, 0)) for k in (1, 2, 3)) / 28
    d = slope(c)
    return np.c_[c, 4 * d, 12 * slope(d)].astype(np.float32)


@dataclass
class Speech:
    """One recording ready to be aligned."""

    F: np.ndarray
    words: list
    marks: np.ndarray | None  # when each word starts, if known
    loud: np.ndarray  # dB below the loud passages, for each look
    voice: str = ""
    text: str = ""

    @classmethod
    def of(cls, x, hz, about, voice="") -> "Speech":
        words = spell(about["text"])
        known = {w["at"]: w["time"] for w in about.get("words", [])}
        marks = np.array([known.get(at, np.nan) for _, at, _ in words])
        E = look(x, hz)
        dB = 10 * np.log10(np.exp(E).sum(1))
        return cls(features(E), words, None if np.isnan(marks).all() else marks, dB - np.percentile(dB, 90), voice, about["text"])

    def chain(self):
        """The sounds in order: (unit, may be left out, word number or -1)."""
        out = [(QUIET, True, -1)]
        for i, (_, _, sounds) in enumerate(self.words):
            out += [(s.strip("()012"), s[0] == "(", i) for s in sounds]
            out.append((QUIET, True, -1))
        return out


@dataclass
class Model:
    """Mean and spread of the features in every state of every sound, with two or more typical forms each."""

    mean: np.ndarray = None  # (units, states, forms, 39)
    var: np.ndarray = None
    share: np.ndarray = None
    level: dict = field(default_factory=dict)  # each voice's own average and spread

    def fit_level(self, voice: str, speech: list[Speech]) -> None:
        """From what is spoken only, so that long pauses in one recording do not shift everything else."""
        a = np.concatenate([s.F[s.loud > -SPOKEN] for s in speech])
        self.level[voice] = (a.mean(0), a.std(0) + 1e-3)

    def norm(self, s: Speech) -> np.ndarray:
        m, d = self.level[s.voice]
        return (s.F - m) / d

    def score(self, F: np.ndarray) -> np.ndarray:
        """Log probability of each look in each state: (looks, units, states)."""
        U, S, forms, n = self.mean.shape
        tight = (1 / self.var).reshape(-1, n)
        flat = self.mean.reshape(-1, n)
        F = F.astype(np.float64)
        ll = F @ (flat * tight).T - 0.5 * (F * F) @ tight.T - 0.5 * (flat * flat * tight + np.log(self.var.reshape(-1, n))).sum(1) + np.log(self.share).ravel()
        ll = ll.reshape(-1, U, S, forms)
        top = ll.max(-1)
        return top + np.log(np.exp(ll - top[..., None]).sum(-1))


def hush(score: np.ndarray, loud: np.ndarray) -> np.ndarray:
    """Two things that hold for every voice, whatever its spectrum looks like: a pause is not loud, and nothing is said deep inside a silence."""
    quiet = UNITS.index(QUIET)
    score[:, quiet] -= 2 * np.maximum(0, loud + SPOKEN / 2)[:, None]
    deep = binary_erosion(loud < -SPOKEN, np.ones(2 * round(0.12 / HOP) + 1), border_value=1)
    score[np.ix_(deep, np.arange(len(UNITS)) != quiet)] -= 30
    return score


def path(score: np.ndarray, chain: list, enter: np.ndarray | None = None, stay: float = -0.25, go: float = -1.5, *, endings: list[float] | None = None) -> np.ndarray:
    """Most probable place in the chain for every look. enter: (items, 2) first and last look at which an item may begin."""
    T, n = len(score), len(chain)
    unit = np.array([UNITS.index(u) for u, _, _ in chain])
    S = score[:, unit].reshape(T, n * STATES)
    skip = np.array([o for _, o, _ in chain])
    # Where an item may be entered from: the one before, and past any that may be left out.
    froms = []
    for i in range(n):
        f, j = [], i - 1
        while j >= 0:
            f.append(j)
            if not skip[j]:
                break
            j -= 1
        froms.append(f)
    V = np.full(n * STATES, -np.inf)
    back = np.zeros((T, n * STATES), np.int32)
    idx = np.arange(n * STATES)
    start = [0]
    while skip[start[-1]]:
        start.append(start[-1] + 1)
    for i in start:
        V[i * STATES] = S[0, i * STATES]
    width = max(map(len, froms))
    table = np.array([[3 * j + 2 for j in f] + [-1] * (width - len(f)) for f in froms])
    for t in range(1, T):
        W = np.append(V, -np.inf)
        stay_, move = V + stay, np.r_[-np.inf, V[:-1]] + go
        best = np.where(stay_ >= move, idx, idx - 1)
        val = np.maximum(stay_, move)
        k = W[table].argmax(1)
        src = table[np.arange(n), k]
        v = W[src] + go
        if enter is not None:
            v = np.where((t < enter[:, 0]) | (t > enter[:, 1]), -np.inf, v)
        first = idx[::STATES]
        a = V[first] + stay
        best[first] = np.where(a >= v, first, src)
        val[first] = np.maximum(a, v)
        V = val + S[t]
        back[t] = best
    def finish(i):
        j = i
        while j > 0 and skip[j]:
            j -= 1
        return max((STATES * (e + 1) - 1 for e in range(i, j - 1, -1)), key=lambda e: V[e])

    if endings is not None:
        # A chain has a possibly silent slot before its first word and
        # after each word. The same alignment scores every prefix for free.
        endings.extend(float(V[finish(i)]) for i, (_, _, word) in enumerate(chain) if word < 0)
    s = finish(n - 1)
    if not np.isfinite(V[s]):
        raise ValueError("The text does not fit this recording")
    out = np.empty(T, np.int32)
    for t in range(T - 1, -1, -1):
        out[t] = s
        s = back[t, s]
    return out


def windows(s: Speech, chain, slack: float) -> np.ndarray | None:
    """Each word may only begin within `slack` seconds of its mark."""
    if s.marks is None or slack is None:
        return None
    enter = np.tile([0, 10**9], (len(chain), 1))
    seen = -1
    for i, (_, _, w) in enumerate(chain):
        if w > seen:
            seen = w
            if np.isfinite(s.marks[w]):
                enter[i] = [round((s.marks[w] - slack) / HOP), round((s.marks[w] + slack) / HOP)]
    return enter


def first_guess(s: Speech, chain) -> np.ndarray:
    """Every word cut into equal parts, longer ones for vowels. Good enough to start learning from."""
    T = len(s.F)
    out = np.zeros(T, np.int32)
    loud = uniform_filter1d(s.F[:, 0], 7)
    quiet = loud < np.percentile(loud, 5) + 0.18 * (np.percentile(loud, 95) - np.percentile(loud, 5))
    if s.marks is None:  # nobody knows when the words start: share out the time in which something is said
        size = np.cumsum([0] + [sum(1.6 if q[0] in "AEIOU" else 1.0 for q in w[2]) for w in s.words])
        said = np.flatnonzero(~quiet)
        marks = said[np.minimum((size / size[-1] * len(said)).astype(int), len(said) - 1)] * HOP
    else:
        known = np.isfinite(s.marks)
        marks = np.append(np.interp(np.arange(len(s.marks)), np.flatnonzero(known), s.marks[known]), T * HOP)
    for w in range(len(s.words)):
        items = [i for i, c in enumerate(chain) if c[2] == w and not c[1]]
        a, b = int(marks[w] / HOP), int(marks[w + 1] / HOP)
        span = np.arange(a, min(b, T))
        live = span[~quiet[span]] if (~quiet[span]).sum() > 3 * len(items) * STATES else span
        hush = np.setdiff1d(span, live)
        out[hush] = 3 * (items[-1] + 1) + 1
        size = np.repeat([1.6 if chain[i][0][0] in "AEIOU" else 1.0 for i in items], STATES)
        cut = np.searchsorted(np.cumsum(size) / size.sum(), (np.arange(len(live)) + 0.5) / len(live))
        out[live] = np.repeat(items, STATES)[cut] * STATES + np.tile(np.arange(STATES), len(items))[cut]
    return out


def learn(speech: list[Speech], rounds: int = 10, slack: float = 0.05, log=print) -> Model:
    """Starts with the shortest recordings, where a first guess cannot be far off, and lets the others join when it has an idea."""
    m, few, more = Model(), 3, (4, 6, 8)
    speech = sorted(speech, key=lambda s: len(s.F))
    for v in {s.voice for s in speech}:
        m.fit_level(v, [s for s in speech if s.voice == v])
    chains = [s.chain() for s in speech]
    F = [m.norm(s) for s in speech]
    paths = {i: first_guess(speech[i], chains[i]) for i in range(len(speech) if len(speech) < 300 else len(speech) // 3)}
    floor = 0.03 * np.concatenate(F).var(0)
    forms = 1
    rng = np.random.default_rng(0)
    for r in range(rounds):
        where = [np.array([[UNITS.index(c[0]) * STATES + k for k in range(STATES)] for c in chains[i]]).ravel()[p] for i, p in paths.items()]
        lab, every = np.concatenate(where), np.concatenate([F[i] for i in paths])
        if r in more:
            forms *= 2
        U = len(UNITS)
        mean, var, share = np.zeros((U * STATES, forms, 39)), np.ones((U * STATES, forms, 39)), np.full((U * STATES, forms), 1 / forms)
        for q in range(U * STATES):
            X = every[lab == q]
            if len(X) < 4:
                X = every[lab // STATES == q // STATES]
            if len(X) < 2:
                X = every
            if len(X) > 20000:  # silence, mostly
                X = X[rng.choice(len(X), 20000, replace=False)]
            if forms == 1 or len(X) < 12 * forms:
                mean[q], var[q] = X.mean(0), X.var(0) + floor
                continue
            c = X[rng.choice(len(X), forms, replace=False)]
            v, w = np.tile(X.var(0) + floor, (forms, 1)), np.full(forms, 1 / forms)
            for _ in range(8):
                ll = -0.5 * (((X[:, None] - c) ** 2 / v) + np.log(v)).sum(-1) + np.log(w)
                g = np.exp(ll - ll.max(1, keepdims=True))
                g /= g.sum(1, keepdims=True)
                n = g.sum(0) + 1e-3
                c = (g.T @ X) / n[:, None]
                v = np.maximum((g.T @ X**2) / n[:, None] - c**2, 0) + floor
                w = (n + 2) / (n + 2).sum()
            mean[q], var[q], share[q] = c, v, w
        m.mean, m.var, m.share = (a.reshape(U, STATES, *a.shape[1:]) for a in (mean, var, share))
        total, lost = [], 0
        for i in range(len(speech)) if r >= few - 1 else list(paths):
            s, sc = speech[i], hush(m.score(F[i]), speech[i].loud)
            try:
                paths[i] = path(sc, chains[i], windows(s, chains[i], slack))
            except ValueError:  # too fast for so many sounds, or a word swallowed
                lost += 1
                paths.pop(i, None)
                continue
            total.append(sc.reshape(len(sc), -1)[np.arange(len(sc)), np.array([UNITS.index(chains[i][k // STATES][0]) * STATES + k % STATES for k in paths[i]])].mean())
        log(f"[align] round {r + 1}: {np.mean(total):.2f} per look, {forms} form(s), {len(paths)} recordings" + (f", {lost} do not fit their text" if lost else ""))
    return m


def align(m: Model, s: Speech, slack: float | None = 0.05) -> list[tuple[str, float, float, int]]:
    """(sound, start, end, word number) for all sounds that are there, silences included."""
    if s.voice not in m.level:
        m.fit_level(s.voice, [s])
    chain = s.chain()
    p = path(hush(m.score(m.norm(s)), s.loud), chain, windows(s, chain, slack)) // STATES
    cut = np.flatnonzero(np.diff(p)) + 1
    a, b = np.r_[0, cut], np.r_[cut, len(p)]
    # A look is centred on its moment, so the border lies halfway between two.
    return [(chain[p[i]][0], max(0.0, (i - 0.5) * HOP), (j - 0.5) * HOP, chain[p[i]][2]) for i, j in zip(a, b)]


def likeliest(m: Model, some: list[Speech]) -> Speech:
    """The same recording with different texts: which one it says."""
    sc = hush(m.score(m.norm(some[0])), some[0].loud)
    flat = sc.reshape(len(sc), -1)

    def fit(s: Speech) -> float:
        chain = s.chain()
        p = path(sc, chain)
        at = np.array([UNITS.index(c[0]) for c in chain])[p // STATES] * STATES + p % STATES
        return float(flat[np.arange(len(flat)), at].sum()) - 40.0 * len(s.words)  # a longer text always fits a little better

    return max(some, key=fit)


def doubt(m: Model, s: Speech, *, missing: list[str] | None = None) -> tuple[list[tuple[str, float]], list[tuple[float, float, bool]]]:
    """Word by word, how badly the recording fits what should have been said (2 to 5 is usual, a missing word is beyond 15), and the pauses: from, to, and whether the text has a stop there."""
    chain = s.chain()
    sc = hush(m.score(m.norm(s)), s.loud)
    endings = []
    p = path(sc, chain, endings=endings)
    if missing is not None and endings:
        # A forced alignment can squeeze whole words into the final vowel.
        # Prefer the full line on a tie, including optional final sounds.
        count = len(endings) - 1 - int(np.argmax(endings[::-1]))
        missing.extend(word for word, _, _ in s.words[count:])
    flat = sc.reshape(len(sc), -1)
    at = np.array([UNITS.index(c[0]) for c in chain])[p // STATES] * STATES + p % STATES
    gap, word = flat.max(1) - flat[np.arange(len(flat)), at], np.array([c[2] for c in chain])[p // STATES]
    gaps = [(s.words[w][0], float(gap[word == w].mean()) if (word == w).any() else 99.0) for w in range(len(s.words))]
    out, on = [], np.flatnonzero(word >= 0)
    for i, j in zip(on, on[1:]):
        if (j - i) * HOP > 0.12:
            a, b = s.words[word[i]], s.words[word[j]]
            out.append((i * HOP, j * HOP, any(c in ",.!?;:" for c in s.text[a[1] + len(a[0]) : b[1]])))
    return gaps, out
