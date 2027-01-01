"""How one hair scatters light, worked out once for every colour and written as a small table the viewer looks up.

The model is the hair of Chiang et al. 2016 (also in pbrt): light reflects off the cuticle (R), passes through (TT), reflects once
inside (TRT) or more often (the rest). Averaged over the width of the hair, because on screen a hair is thinner than a pixel.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

AZIMUTH, TILT, DEPTH = 64, 32, 16  # samples of the angle around the hair, the angle along it, and how dark it is
ETA, ROUGH_AROUND = 1.55, 0.3


def fresnel(c: np.ndarray, eta: float = ETA) -> np.ndarray:
    s2 = (1 - c * c) / eta**2
    t = np.sqrt(np.maximum(0, 1 - s2))
    a, b = (eta * c - t) / (eta * c + t), (c - eta * t) / (c + eta * t)
    return 0.5 * (a * a + b * b)


def spread(x: np.ndarray, s: float) -> np.ndarray:
    """Logistic bump of width s on the circle."""
    x = np.abs((x + np.pi) % (2 * np.pi) - np.pi) / s
    e = np.exp(-x)
    whole = 1 / (1 + np.exp(-np.pi / s)) - 1 / (1 + np.exp(np.pi / s))
    return e / (s * (1 + e) ** 2) / whole


def tables() -> tuple[np.ndarray, np.ndarray]:
    """Lobes [depth, tilt, azimuth, (R, TT, TRT, rest)] and shares [depth, tilt, (forward, back, back after many, all)]."""
    b = ROUGH_AROUND
    s = 0.626657 * (0.265 * b + 1.194 * b * b + 5.372 * b**22)
    n = 160
    h = (np.arange(n) + 0.5) / n * 2 - 1
    phi = np.linspace(0, np.pi, AZIMUTH)
    lobes = np.zeros((DEPTH, TILT, AZIMUTH, 4))
    shares = np.zeros((DEPTH, TILT, 4))
    for i in range(TILT):
        theta = 0.5 * np.pi * 0.99 * i / (TILT - 1)
        so, co = np.sin(theta), np.cos(theta)
        ct = np.sqrt(1 - (so / ETA) ** 2)
        go, gt = np.arcsin(h), np.arcsin(h / (np.sqrt(ETA**2 - so**2) / co))
        f = fresnel(co * np.cos(go))
        ring = [np.mean((spread(phi[:, None] - (2 * p * gt - 2 * go + p * np.pi), s), spread(-phi[:, None] - (2 * p * gt - 2 * go + p * np.pi), s)), 0) for p in range(3)]
        for k in range(DEPTH):
            T = np.exp(-8 * (k / (DEPTH - 1)) ** 2 * 2 * np.cos(gt) / ct)
            a1 = (1 - f) ** 2 * T
            a2 = a1 * T * f
            a3 = a2 * f * T / (1 - f * T)
            for p, a in enumerate((f, a1, a2)):
                lobes[k, i, :, p] = (ring[p] * a).mean(1)
            lobes[k, i, :, 3] = a3.mean() / (2 * np.pi)
            total = lobes[k, i].sum(1)
            w = np.full(AZIMUTH, np.pi / (AZIMUTH - 1))
            w[[0, -1]] *= 0.5
            back, ahead = 2 * (total * w)[phi <= np.pi / 2].sum(), 2 * (total * w)[phi > np.pi / 2].sum()
            q = 1 - min(ahead, 0.985) ** 2
            many = back * ahead**2 / q + back**3 * ahead**2 / q**3
            shares[k, i] = ahead, back, min(many, 1 - 0.5 * back), ahead + back
    return lobes, shares


def write(path: Path) -> None:
    lobes, shares = tables()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(lobes.astype("<f2").tobytes() + shares.astype("<f2").tobytes())


def dies(ahead: np.ndarray, back: np.ndarray) -> np.ndarray:
    """How fast light dies away on its way into thick hair, per hair: one stream goes on, one comes back (Kubelka and Munk)."""
    return np.sqrt(np.maximum((1 - ahead) ** 2 - back**2, 1e-4))


TURN = 19  # angles between eye and light at which the paths are counted


def among(lobes: np.ndarray, shares: np.ndarray, paths: int = 160000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """What a hair in the midst of others sends to the eye besides the light that reaches it straight, for one tilt: (after, always), [depth, azimuth] each.

    Light that is t hairs away from its lamp makes `(exp(-dies * t) - exp(-t)) * after + exp(-dies * t) * always`: the first is light other hairs have
    passed on, the second what comes back out of the hair around. Found by following light through locks of equal hairs, thick and thin, lying at all
    angles to eye and lamp; every path counts for all depths of pigment at once."""
    rng, fine = np.random.default_rng(seed), np.linspace(0, np.pi, 2048)
    look = np.stack([np.interp(fine, np.linspace(0, np.pi, AZIMUTH), q.sum(1)) for q in lobes]).astype(np.float32)  # depth, angle
    p = look.mean(0)
    odds = np.r_[0, np.cumsum(0.5 * (p[1:] + p[:-1]))]
    much = p / (2 * odds[-1] * (fine[1] - fine[0]))
    odds /= odds[-1]
    spot = lambda a: np.minimum(np.abs((a + np.pi) % (2 * np.pi) - np.pi) * (2047 / np.pi), 2047).astype(np.int32)
    eye = np.arcsin(rng.uniform(-1, 1, paths))  # against the outward normal of the lock, as often as one sees it
    thick = np.where(rng.random(paths) < 0.5, 40.0, np.exp(rng.uniform(np.log(0.7), np.log(8), paths)))
    turns = np.linspace(0, np.pi, TURN)
    toward = np.cos(eye[:, None] + np.where(rng.random(paths) < 0.5, 1, -1)[:, None] * turns)
    lamp = eye[:, None] + np.where(np.isclose(np.cos(eye[:, None] + turns), toward), 1, -1) * turns
    away = lambda d: np.where(toward > 1e-3, d[:, None] / np.maximum(toward, 1e-3), np.maximum(thick - d, 0)[:, None] / np.maximum(-toward, 1e-3))
    deep = rng.exponential(size=paths) * np.cos(eye)
    seen, t = deep < thick, away(deep)
    w, way, sum_ = np.ones((len(lobes), paths), np.float32) * seen, eye + np.pi, np.zeros((len(lobes), TURN, paths), np.float32)
    for k in range(40):
        if k:
            on = np.flatnonzero(w[0] > 1e-3)
            if len(on) < 200:
                break
            clear = np.exp(-np.minimum(away(np.clip(deep, 0, thick)), 50.0)).astype(np.float32)
            for j in range(TURN):
                sum_[:, j, on] += w[:, on] * look[:, spot(way[on] + np.pi - lamp[on, j])] * clear[on, j]
        u = np.interp(rng.random(paths), odds, fine)
        i = spot(u)
        w *= look[:, i] / much[i].astype(np.float32)
        way = way + np.pi + np.where(rng.random(paths) < 0.5, u, -u)
        deep = deep - np.cos(way) * rng.exponential(size=paths)
        w[:, (deep < 0) | (deep > thick)] = 0
    edge = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6])
    after, always = np.zeros((2, len(lobes), TURN))
    for j in range(TURN):
        box = [np.flatnonzero(seen & (t[:, j] >= a) & (t[:, j] < b) & (np.abs(toward[:, j]) > 0.05)) for a, b in zip(edge, edge[1:])]
        box = [b for b in box if len(b) > 100]
        for d in range(len(lobes)):
            K = dies(shares[d, 0], shares[d, 1])
            y = np.array([sum_[d, j, b].mean() for b in box])
            A = np.array([((np.exp(-K * t[b, j]) - np.exp(-t[b, j])).mean(), np.exp(-K * t[b, j]).mean()) for b in box])
            g = np.sqrt([len(b) for b in box]) / np.maximum(y, 0.1 * y.max())
            q = np.linalg.lstsq(A * g[:, None], y * g, rcond=None)[0]
            if q.min() < 0:  # one of the two alone
                one = (A * (y * g * g)[:, None]).sum(0) / (A * A * (g * g)[:, None]).sum(0)
                q = np.array([one[0], 0]) if q[1] < 0 else np.array([0, one[1]])
            after[d, j], always[d, j] = q
    # Both are smooth round the hair: a few waves tell all of it.
    wave = lambda a: np.cos(a[:, None] * np.arange(7))
    fit = np.linalg.pinv(wave(turns))
    full = wave(np.linspace(0, np.pi, AZIMUTH))
    return tuple(np.maximum((full @ (fit @ q.T)).T, 0) for q in (after, always))


def many(steps: int = 9, paths: int = 160000) -> np.ndarray:
    """`among` for all tilts: [depth, tilt, azimuth, (after, always)]."""
    lobes, shares = tables()
    at = np.linspace(0, TILT - 1, steps).round().astype(int)
    got = np.stack([np.stack(among(lobes[:, i], shares[:, i], paths, seed=int(i)), -1) for i in at], 1)  # depth, step, azimuth, 2
    j = np.clip(np.searchsorted(at, np.arange(TILT), "right") - 1, 0, steps - 2)
    f = ((np.arange(TILT) - at[j]) / (at[j + 1] - at[j]))[None, :, None, None]
    return got[:, j] * (1 - f) + got[:, j + 1] * f


def write_many(path: Path) -> None:
    """Takes some minutes, and only changes when the hair of this module does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(many().astype("<f2").tobytes())


EU, PHEO = np.array([0.419, 0.697, 1.37]), np.array([0.187, 0.4, 1.05])  # absorption of the dark and the red pigment


def on_skin(sigma: np.ndarray, skin: np.ndarray, sun: float = 0.7) -> np.ndarray:
    """How bright a loose layer of hair looks lying on skin, lit from the front: 1 is white paper. `sun` is the direct share of the light."""
    lobes, shares = tables()
    z = np.sqrt(np.clip(sigma / 8, 0, 1)) * (DEPTH - 1)
    look = lambda column: np.stack([np.interp(z[..., c], np.arange(DEPTH), column) for c in range(3)], -1)
    face = lobes[:, 0:9, 0:22].mean((1, 2))  # hairs roughly across the view, light within 60 degrees of the eye
    ahead, back, many, whole = (look(shares[:, 6, k]) for k in range(4))
    direct = np.pi * 0.7 * (face[0, 0] + look(face[:, 1]) + look(face[:, 2]) + look(face[:, 3])) + 0.35 * 0.7 * many
    return sun * direct / 0.75 + 0.5 * whole * ((1 - sun) + skin)


def natural(colour: np.ndarray, skin: np.ndarray) -> np.ndarray:
    """The mixture of the two pigments hair really has that makes a brow on this skin look most like `colour`. A photograph's own colouring, and
    skin shining through pale hairs, would otherwise ask for hair of a red that nobody has."""
    much = np.r_[0, np.geomspace(0.003, 8, 90)]
    sigma = np.clip(much[:, None, None] * EU + much[None, :, None] * PHEO, 1e-3, 8)
    miss = np.log(on_skin(sigma, skin)) - np.log(np.maximum(colour, 0.01))
    e = (miss**2 * [1, 1, 0.5]).sum(-1)
    return sigma[np.unravel_index(e.argmin(), e.shape)]


def absorption_of(colour: np.ndarray) -> np.ndarray:
    """The same for thick hair in even light (Chiang et al. 2016, equation 9, at this module's roughness)."""
    return (np.log(np.clip(colour, 0.004, 0.96)) / 5.888) ** 2
