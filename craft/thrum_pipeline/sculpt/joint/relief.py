"""Pores, fine lines, colour and shine of skin, from pictures of the same skin in different light.

    from thrum_pipeline.sculpt.joint.relief import relief
    out = relief({"even": rgb, "left": rgb, "above": rgb, "parallel": rgb}, normal, seen, px_mm)

Each picture shows the same skin in the light its name says: evenly, from the lens and without shine (`even`), by one lamp without shine (`left`, `right`,
`above`, `below`), evenly with the shine of the surface (`parallel`). `normal` is the broad shape as the camera sees it (x right, y up, z to the camera), at
any smaller size, `seen` says where it is known and shows skin. What comes back lies in the same frame:

    height   millimetres, plus is outward, along the broad normal; nothing broader than the sculpt's own detail (BROAD_MM)
    trust    0 to 1
    colour   natural log of the skin's own colour, without light
    shine    how much more the surface mirrors than is usual at that place of a face, 1 = usual
    rough    the same for how rough it is below a pixel

How it works. A lamp picture divided by the even one is shading alone: the colour of the skin cancels, however freckled it is. Where the lamp stands is
found from the broad shading, because words do not aim a lamp. In windows of a centimetre the shading is then turned into the surface that throws it. Forms
that run along the light throw none, so there a second lamp helps out; how much each picture counts depends on how much of its light one lamp explains.

Drawn pictures are not photographs: colour and pores lie at the same places in all of them, but each draws its own fine lines, those that its lamp would
show best. So the best lit one leads and the others only add what it cannot see, and what comes out is one surface, believable, though nobody's true one.

A single photograph with its colour known, {"photo": rgb, "albedo": linear colour}, goes through the same function; `trust` is lower.
"""

from __future__ import annotations

import cv2
import numpy as np

BROAD_MM = 1.0  # forms with a longer wave than 5.3 mm (half of one: 2.7 mm) are left to the sculpt: the spread of the blur that is taken away
STEP = 4  # lamps, weights and everything else that changes slowly is worked out on a picture so many times smaller
PLACES = {"cross": (0, 0), "parallel": (0, 0), "even": (0, 0), "camera": (0, 0), "left": (-45, 0), "right": (45, 0), "above": (0, 45), "below": (0, -45)}  # degrees to the right and up, as the words say
SOFT = 0.12  # light still reaches a little past the edge of night on a face: lamps have a size and skin lets light wander
# How far light wanders sideways in skin before it comes out again, millimetres, and how much of red, green and blue does (skin.build_table).
WASH_MM = np.float32([0.084, 0.168, 0.35, 0.7, 1.4, 2.8, 5.6])
WASH = np.float32([[0.125, 0.250, 0.397], [0.052, 0.111, 0.133], [0.171, 0.285, 0.315], [0.257, 0.334, 0.154], [0.299, 0.020, 0.001], [0.092, 0, 0], [0.004, 0, 0]])


# ---------------------------------------------------------------- small tools
def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma) if sigma > 0.25 else a


def even(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """`a` blurred where `w` says it is known."""
    d = np.maximum(blur(w, sigma), 1e-4)
    return blur(a * (w[..., None] if a.ndim == 3 else w), sigma) / (d[..., None] if a.ndim == 3 else d)


def sized(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Another size of the same picture."""
    if a.shape[:2] == tuple(shape):
        return a
    return cv2.resize(a, (shape[1], shape[0]), interpolation=cv2.INTER_AREA if shape[0] < a.shape[0] else cv2.INTER_LINEAR)


def fine(a: np.ndarray, w: np.ndarray, mm: float) -> np.ndarray:
    """What is finer than the sculpt's own detail."""
    k = max(1, int(BROAD_MM / mm / 6))
    small = (max(8, a.shape[0] // k), max(8, a.shape[1] // k))
    ws = sized(w.astype(np.float32), small)
    low = sized(a * (w[..., None] if a.ndim == 3 else w), small) / np.maximum(ws, 1e-3)[(...,) + (None,) * (a.ndim - 2)]
    return a - sized(even(low, ws, BROAD_MM / mm / k), a.shape[:2])


def ggx(cos: np.ndarray, rough: float) -> np.ndarray:
    """How many of the tiny mirrors of a surface of this roughness (alpha) face so far from its normal."""
    c2 = np.clip(cos, 0, 1) ** 2
    return rough**2 / (np.pi * (c2 * (rough**2 - 1) + 1) ** 2) * (cos > 0)


# The film curve of the picture maker: how much contrast it gives to light that a picture shows at this level (natural log of its linear value). Measured on
# 1,800 freckles in five pictures of one face: a freckle takes the same share of light from every lamp. The level of skin in soft light (1.35) is from skin.Camera.
FILM = np.float32([[-2.3, -1.9, -1.5, -1.1, -0.9, -0.7, -0.5, -0.3, -0.1], [2.1, 1.83, 1.60, 1.35, 1.20, 1.04, 0.86, 0.70, 0.56]])
_LOG = None


def log_light(rgb: np.ndarray) -> np.ndarray:
    """Natural log of the light in the scene, from a picture of eight bits: the film curve is taken off. Middle grey stays middle grey."""
    global _LOG
    if _LOG is None:
        from .skin import to_linear

        at = np.linspace(-8, 0, 4000)
        slope = 1 / np.interp((at[1:] + at[:-1]) / 2, *FILM)
        scene = np.concatenate([[0], np.cumsum(slope * np.diff(at))])
        scene += np.log(0.18) - np.interp(np.log(0.18), at, scene)
        _LOG = np.interp(np.log(np.maximum(to_linear(np.arange(256)), 3e-4)), at, scene).astype(np.float32)
    return _LOG[rgb]


# ---------------------------------------------------------------- the lamps
class Lamp:
    """One lamp and the light that comes back from the room. `to` points to the lamp, `around` is the share of the room."""

    def __init__(self, to: np.ndarray, around: float, gain: np.ndarray | None = None):
        self.to, self.around, self.gain = unit(np.asarray(to, float)), float(around), np.zeros(3) if gain is None else gain

    def light(self, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Light on a surface that faces n, and how much of it comes from the lamp itself."""
        c = n @ self.to.astype(np.float32)
        s = 0.5 * (c + np.sqrt(c * c + SOFT**2))
        own = (1 - self.around) * s
        return own + self.around * (0.6 + 0.4 * n[..., 2]), own

    def pull(self, n: np.ndarray) -> np.ndarray:
        """How much the log light grows when the surface tips one unit to the right and one unit up in the picture. Slopes are those of depth in the picture."""
        c = n @ self.to.astype(np.float32)
        E, _ = self.light(n)
        rise = 0.5 * (1 + c / np.sqrt(c * c + SOFT**2)) * (1 - self.around)
        g = rise[..., None] * self.to.astype(np.float32)
        g[..., 2] += 0.4 * self.around
        g /= E[..., None]
        out = g - n * (g * n).sum(-1, keepdims=True)
        return (out[..., :2] * n[..., 2:3]).astype(np.float32)

    def angles(self) -> tuple[float, float]:
        """Degrees to the right of the camera and above it."""
        x, y, z = self.to
        return float(np.degrees(np.arctan2(x, z))), float(np.degrees(np.arcsin(np.clip(y, -1, 1))))


def _way(az: float, el: float) -> np.ndarray:
    a, e = np.radians(az), np.radians(el)
    return np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], -1)


def find_lamps(names: list[str], logs: np.ndarray, n: np.ndarray, sure: np.ndarray, uneven: float = 0.12) -> tuple[list[Lamp], np.ndarray]:
    """Where the lamps stand, from the broad light at many places: `logs` (pictures x places x 3), `n` (places x 3).

    All pictures share the colour of the skin, which is nearly even over a face; what they do not share is light. A place in the shadow of the nose or
    the chin does not fit and loses its say. Returns the lamps, and at each place what no lamp explains (pictures x places).
    """
    from scipy.optimize import least_squares

    y, K = logs[..., 1:].mean(-1), len(names)
    start = np.array([[*PLACES.get(k, (0, 25)), -2.2] for k in names], float)
    free = [i for i, k in enumerate(names) if k != "albedo"]
    noise = 0.06

    def rest(q: np.ndarray) -> np.ndarray:
        q = q.reshape(-1, 3)
        r = y.copy()
        for j, i in enumerate(free):
            r[i] = y[i] - np.log(np.maximum(Lamp(_way(q[j, 0] * 50, q[j, 1] * 50), 0.5 / (1 + np.exp(-q[j, 2]))).light(n)[0], 1e-4))
        return r

    def settled(r: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Takes out what is the picture's own brightness and what is the skin's own colour."""
        skin = np.zeros(r.shape[1])
        for _ in range(6):
            own = ((r - skin) * w).sum(1) / w.sum(1)
            skin = ((r - own[:, None]) * w).sum(0) / (w.sum(0) + (noise / uneven) ** 2)
        return r - own[:, None] - skin, skin, own

    w = np.broadcast_to(sure, y.shape).copy()
    q0 = (start[free] / [50, 50, 1]).ravel()
    q = q0.copy()
    for _ in range(4):
        def miss(q):
            e, skin, _ = settled(rest(q), w)
            return np.concatenate([(e * np.sqrt(w) / noise).ravel() / np.sqrt(y.shape[1]), skin * np.sqrt(sure) / uneven / np.sqrt(y.shape[1]), 0.03 * (q - q0)])

        q = least_squares(miss, q, method="trf", diff_step=1e-3, max_nfev=30).x
        e, _, own = settled(rest(q), w)
        w = sure / (1 + (e / 0.15) ** 2) ** 2
    lamps, q = [], q.reshape(-1, 3)
    for i, k in enumerate(names):
        if i in free:
            j = free.index(i)
            lamps.append(Lamp(_way(q[j, 0] * 50, q[j, 1] * 50), 0.5 / (1 + np.exp(-q[j, 2]))))
        else:
            lamps.append(None)
    for i, l in enumerate(lamps):
        if l is not None:
            r = logs[i] - np.log(np.maximum(l.light(n)[0], 1e-4))[:, None]
            l.gain = np.array([np.average(r[:, c], weights=np.maximum(w[i], 1e-6)) for c in range(3)])
    return lamps, e


# ---------------------------------------------------------------- from pictures to slopes
def fill(a: np.ndarray, known: np.ndarray, reach: float) -> np.ndarray:
    """Carries `a` from where it is known into the gaps, ever more broadly."""
    out, have = a * known[..., None], known.copy()
    s = 1.5
    while s < reach:
        b, d = blur(a * known[..., None], s), blur(known, s)
        take = (have < 0.5) & (d > 0.02)
        out[take], have[take] = b[take] / d[take][:, None], 1
        s *= 1.6
    return out


def wash_out(wave: np.ndarray, mm: tuple | np.ndarray = WASH_MM, share: np.ndarray = WASH) -> np.ndarray:
    """How much of a slope still shows in red, green and blue, for forms that repeat `wave` radians a millimetre."""
    return np.exp(-0.5 * (np.asarray(mm)[:, None] * np.ravel(wave)[None]) ** 2).T @ share


class Slopes:
    """Slopes of the skin as red, green and blue show them, washed out as light in skin does, and their spectrum split in two: what a surface can have
    (`along` the wave) and what it cannot (`across`, curl)."""

    def __init__(self, t: list[np.ndarray], mm: float):
        from scipy import fft

        self.shape, self.mm = t[0].shape[:2], mm
        h, w = self.shape
        self.size = (fft.next_fast_len(h + int(4 / mm), True), fft.next_fast_len(w + int(4 / mm), True))
        ky, kx = -2 * np.pi * fft.fftfreq(self.size[0], mm).astype(np.float32)[:, None], 2 * np.pi * fft.rfftfreq(self.size[1], mm).astype(np.float32)[None]
        self.k = np.sqrt(kx * kx + ky * ky)
        d = np.maximum(self.k, 1e-6)
        self.ux, self.uy, self.along, self.across = kx / d, ky / d, [], []
        for one in t:
            X, Y = (fft.rfft2(one[..., i], self.size, workers=2).astype(np.complex64) for i in (0, 1))
            self.along.append(self.ux * X + self.uy * Y)
            self.across.append(self.ux * Y - self.uy * X)

    def rings(self, count: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Power by size of detail: the middle of each ring in radians a millimetre, the power along and across (3 x 3, the colours against each other)."""
        edges = np.geomspace(2 * np.pi / 8, np.pi / self.mm * 1.05, count + 1)
        which = np.digitize(self.k.ravel(), edges)
        n = np.maximum(np.bincount(which, minlength=count + 2)[1:-1], 1)
        m = len(self.along)
        power = np.zeros((2, count, m, m))
        for j, part in enumerate((self.along, self.across)):
            for a in range(m):
                for b in range(a, m):
                    v = (part[a].real * part[b].real + part[a].imag * part[b].imag).ravel()
                    power[j, :, a, b] = power[j, :, b, a] = np.bincount(which, v, minlength=count + 2)[1:-1] / n
        return np.sqrt(edges[1:] * edges[:-1]), power[0], power[1], n

    def height(self, wash=wash_out, say=None) -> tuple[np.ndarray, dict]:
        """Depth in millimetres whose slopes these are, with the wash undone as far as the noise allows."""
        from scipy import fft

        k, P, N, n = self.rings()
        m = P.shape[1]
        S = wash(k)[:, :m] if m == 3 else wash(k)[:, 1:3]
        gain, part, true = np.zeros((len(k), m)), np.zeros(len(k)), np.zeros(len(k))
        # The power of the slopes themselves, by colours weighed with what each shows of them. Where the wash has left next to nothing it cannot be read:
        # there skin is as rough as the trend of the coarser forms says, and no rougher.
        for i in range(len(k)):
            v = np.linalg.solve(N[i] + 1e-6 * np.trace(P[i]) * np.eye(m), S[i])
            v /= v @ S[i]
            true[i] = v @ (P[i] - N[i]) @ v
        sure = np.sqrt((S**2).sum(1)) > 0.1
        sure &= true > 0
        a, b = np.polyfit(np.log(k[sure & (k > 2)]), np.log(true[sure & (k > 2)]), 1) if (sure & (k > 2)).sum() > 3 else (0.0, np.log(max(true.max(), 1e-30)))
        trend = np.exp(np.polyval((min(a, 0.0), b + (a - min(a, 0.0)) * np.log(k[sure & (k > 2)]).mean() if (sure & (k > 2)).any() else b), np.log(k)))
        true = np.where(sure, np.maximum(true, 0), np.minimum(np.maximum(true, 0), trend))
        for i in range(len(k)):
            gain[i] = np.linalg.solve(N[i] + true[i] * np.outer(S[i], S[i]) + 1e-9 * np.trace(P[i]) * np.eye(m) + 1e-30 * np.eye(m), S[i]) * true[i]
            part[i] = gain[i] @ S[i]
        out = np.zeros(self.k.shape, np.complex64)
        lk = np.log(np.maximum(self.k, 1e-3)).ravel()
        for c in range(m):
            out += self.along[c] * np.interp(lk, np.log(k), gain[:, c]).reshape(self.k.shape).astype(np.float32)
        out *= 1j / np.maximum(self.k, 1e-3) * (self.k > 0.3)
        z = fft.irfft2(out, self.size, workers=2)[: self.shape[0], : self.shape[1]].astype(np.float32)
        return z, {"wave_mm": 2 * np.pi / k, "kept": part, "signal": np.stack([np.diag(P[i] - N[i]) for i in range(len(k))]), "noise": np.stack([np.diag(N[i]) for i in range(len(k))]), "wash": S, "slope": true}


def lamp_weights(lamps: list, off: list[np.ndarray], n: np.ndarray, known: np.ndarray, mm: float) -> list[np.ndarray]:
    """How far each picture can be believed at each place: not where its lamp does not reach, where something throws a shadow or where a shadow ends."""
    out = []
    for l, e in zip(lamps, off):
        if l is None:
            out.append(known.copy())
            continue
        E, own = l.light(n)
        gy, gx = np.gradient(blur(e, 0.4 / mm))
        edge = np.hypot(gx, gy) / mm  # log light a millimetre
        w = (own / E) ** 2 / (1 + (np.minimum(e, 0) / 0.30) ** 4) / (1 + (blur(edge, 0.8 / mm) / 0.10) ** 2)
        out.append((w * known).astype(np.float32))
    return out


def combine(pulls: list[np.ndarray], weights: list[np.ndarray], damp: float = 0.02) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Weights with which the log pictures add up to the slopes, at each place: least squares with the skin's colour unknown.

    Also the two strengths with which the lamps fix a slope (the weaker one tells how well the place is lit), and the middle pull."""
    w = np.maximum(sum(weights), 1e-6)
    mid = sum(p * v[..., None] for p, v in zip(pulls, weights)) / w[..., None]
    q = [(p - mid) * v[..., None] for p, v in zip(pulls, weights)]
    a = sum(x[..., 0] * (p - mid)[..., 0] for x, p in zip(q, pulls)) + damp
    b = sum(x[..., 0] * (p - mid)[..., 1] for x, p in zip(q, pulls))
    d = sum(x[..., 1] * (p - mid)[..., 1] for x, p in zip(q, pulls)) + damp
    det = a * d - b * b
    out = [np.dstack([(d * x[..., 0] - b * x[..., 1]) / det, (a * x[..., 1] - b * x[..., 0]) / det]).astype(np.float32) for x in q]
    half, gap = (a + d) / 2 - damp, np.sqrt(((a - d) / 2) ** 2 + b * b)
    return out, np.dstack([half - gap, half + gap]).astype(np.float32), mid


# ---------------------------------------------------------------- all of it
def relief(pictures: dict[str, np.ndarray], normal: np.ndarray, seen: np.ndarray, px_mm: float, *, wash=wash_out, log=None) -> dict:
    """Height, trust, colour, shine and roughness of the skin in a set of pictures. See the top of this file."""
    say = log or (lambda *_: None)
    cv2.setNumThreads(2)
    names = [k for k in pictures if k != "parallel"]
    shape, mm = next(iter(pictures.values())).shape[:2], 1 / px_mm
    small = (shape[0] // STEP, shape[1] // STEP)
    n, known = sized(np.nan_to_num(normal.astype(np.float32)), small), sized(np.nan_to_num(seen.astype(np.float32)), small)
    has = (np.linalg.norm(n, axis=2) > 0.9).astype(np.float32)
    n = unit(fill(unit(n), has, 8 / mm / STEP)).astype(np.float32)
    # 1. Where the lamps stand.
    logs = {}
    for k in names:
        logs[k] = np.log(np.maximum(pictures[k].astype(np.float32), 1e-5)) if k == "albedo" else log_light(pictures[k])
    q = max(1, round(0.8 / mm / STEP))  # a place is a square of 0.8 mm
    tiny = (small[0] // q, small[1] // q)
    low = np.stack([sized(sized(v, small), tiny) for v in logs.values()])
    nt, st = unit(sized(n, tiny)), sized(known * has, tiny)
    at = np.flatnonzero(st.ravel() > 0.5)
    pick = np.random.default_rng(0).choice(at, min(5000, len(at)), replace=False)
    lamps, _ = find_lamps(names, low.reshape(len(names), -1, 3)[:, pick], nt.reshape(-1, 3)[pick].astype(float), st.ravel()[pick])
    for k, l in zip(names, lamps):
        if l is not None:
            say(f"[relief] {k}: lamp {l.angles()[0]:+.0f} degrees to the right, {l.angles()[1]:+.0f} up, {100 * l.around:.0f}% of its light from the room")
    # 2. Weights that make slopes of the pictures.
    lit = [np.zeros(small, np.float32) if l is None else np.log(np.maximum(l.light(n)[0], 1e-4)).astype(np.float32) for l in lamps]
    broad = [even(sized(logs[k], small), np.maximum(known, 1e-3), 0.5 / mm / STEP) for k in names]
    left = [(b - e[..., None] - (0 if l is None else l.gain.astype(np.float32)))[..., 1:].mean(2) for b, e, l in zip(broad, lit, lamps)]
    middle = np.median(np.stack(left), 0) if len(left) > 2 else np.zeros(small, np.float32)
    weights = lamp_weights(lamps, [e - middle for e in left], n, np.maximum(known, 0), mm * STEP)
    pulls = [np.zeros((*small, 2), np.float32) if l is None else l.pull(n) for l in lamps]
    mix, strength, _ = combine(pulls, weights)
    # 3. Slopes, colour by colour.
    mask = blur(cv2.erode(sized(known, shape), np.ones((3, 3), np.uint8)), 0.15 / mm)
    t = [np.zeros((*shape, 2), np.float32) for _ in range(3)]
    for k, m in zip(names, mix):
        f, m = fine(logs[k], mask, mm), sized(m, shape)
        for c in range(3):
            t[c] += m * f[..., c : c + 1]
    for c in range(3):
        t[c] *= mask[..., None]
    s = Slopes(t, mm)
    z, spectrum = s.height(wash, say)
    height = fine(z * sized(n, shape)[..., 2], mask, mm) * (mask > 0.05)
    return {"height": height, "trust": mask, "lamps": dict(zip(names, lamps)), "spectrum": spectrum, "slopes": t, "normal": n, "strength": strength, "mask": mask}
