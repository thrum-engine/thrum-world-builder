"""Pores and fine lines of skin as height in millimetres. The pattern comes from lamp pictures, the depth from measured skin and from an ordinary portrait.

Raking light exaggerates, and drawn raking light does so twice. So a lamp says only where pores and lines are, how they are shaped and which way they run.
How deep they are is not read from it. Two limits set that. No square centimetre goes deeper from its highest to its lowest point than has been measured on
faces (RZ_MM). And the relief never makes more fine light and shade than the person's own soft portrait shows, which also says where skin is smoother.

Works in the frame of the portrait. Uses the lamp model, the film curve and the small tools of thrum_pipeline.sculpt.joint.relief as they are.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..relief import FILM, PLACES, STEP, WASH, WASH_MM, Lamp, _way, blur, even, ggx, log_light, sized, unit

CUT = 0.1874  # a blur of this times a wave length leaves half of that wave
WAVES = {"0.1-0.3": 0.3, "0.3-1": 1.0, "1-3": 3.0}  # the longest wave of each band, millimetres. What is broader than 3 mm is the sculpt's
RZ_MM = 0.0475  # from the highest to the lowest point within 2.5 mm: upper cheeks of eight women of 33 on average (PMC4341846)
AT_LIMIT = 75  # of a hundred places so many are as deep as that, the rest is as much smoother as the portrait shows it to be
PORE_MM = 0.42  # a dark spot wider than this is colour, not a pore
FAR_MM = (8.0, 18.0)  # skin less far away has the same run of lines, skin further away another
FINEST = 0.2  # below a third of a millimetre pictures are drawn as if light wandered no further in the skin
SHARE = np.float32([0.184, 0.360, 0.503])  # how much of a slope red, green and blue see on the page


# ---------------------------------------------------------------- small tools
def ease(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0, 1)
    return np.float32(t * t * (3 - 2 * t))


def disk(r: float) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(r)) + 1,) * 2)


def linear(rgb: np.ndarray) -> np.ndarray:
    a = np.arange(256) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)[rgb]


def film(level: np.ndarray) -> np.ndarray:
    """Contrast of the picture maker's film at this level (natural log of the picture's linear value)."""
    return np.interp(level, *FILM).astype(np.float32)


def bands(a: np.ndarray, w: np.ndarray, mm: float) -> dict[str, np.ndarray]:
    """`a` split by wave length, asked only where `w` says it is known."""
    out, last = {}, a
    for k, wave in WAVES.items():
        now = even(a, w, CUT * wave / mm)
        out[k], last = last - now, now
    return out


def spread(a: np.ndarray, w: np.ndarray, small: tuple, mm: float, reach: float = 5.0) -> np.ndarray:
    """How strong `a` is round every place, on the small picture."""
    ws = sized(w, small)
    return np.sqrt(np.maximum(even(sized(a * a * w, small) / np.maximum(ws, 1e-3), ws + 1e-4, reach / mm / STEP), 1e-12))


# ---------------------------------------------------------------- the lamps
def find_lamps(names: list[str], logs: np.ndarray, n: np.ndarray, sure: np.ndarray, uneven: float = 0.12) -> list[Lamp]:
    """Where the lamps stand, from the broad light at many places: `logs` (pictures x places), `n` (places x 3).

    All pictures share the colour of the skin, which is nearly even over a face; what they do not share is light. A place in the shadow of the nose or
    the chin does not fit and loses its say. A flash at the lens is held there: lamps turning all together is what ratios cannot tell."""
    from scipy.optimize import least_squares

    noise, scale = 0.06, np.array([50.0, 50.0, 1.0])
    q0 = np.array([[*PLACES.get(k, (0, 25)), -2.2] for k in names], float) / scale
    hold = np.array([[8.0, 8.0, 0.3] if k in ("even", "camera", "cross") else [0.03, 0.03, 0.03] for k in names])
    lamp = lambda q: Lamp(_way(q[0] * 50, q[1] * 50), 0.5 / (1 + np.exp(-q[2])))

    def left(q: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What no lamp explains, once each picture's own brightness and the skin's own colour are out."""
        r = logs - np.stack([np.log(np.maximum(lamp(p).light(n)[0], 1e-4)) for p in q.reshape(-1, 3)])
        skin = np.zeros(r.shape[1])
        for _ in range(6):
            own = ((r - skin) * w).sum(1) / w.sum(1)
            skin = ((r - own[:, None]) * w).sum(0) / (w.sum(0) + (noise / uneven) ** 2)
        return r - own[:, None] - skin, skin

    w, q, many = np.broadcast_to(sure, logs.shape).copy(), q0.ravel().copy(), np.sqrt(logs.shape[1])
    for _ in range(4):
        def miss(q: np.ndarray) -> np.ndarray:
            e, skin = left(q, w)
            return np.concatenate([(e * np.sqrt(w)).ravel() / noise / many, skin * np.sqrt(sure) / uneven / many, (hold * (q.reshape(-1, 3) - q0)).ravel()])

        q = least_squares(miss, q, diff_step=1e-3, max_nfev=30).x
        w = sure / (1 + (left(q, w)[0] / 0.15) ** 2) ** 2
    return [lamp(p) for p in q.reshape(-1, 3)]


def tiny(a: np.ndarray, known: np.ndarray, mm: float) -> np.ndarray:
    q = max(1, round(0.8 / mm / STEP))
    return sized(a, (known.shape[0] // q, known.shape[1] // q))


# ---------------------------------------------------------------- what is colour and not relief
def find_spots(level: np.ndarray, mask: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Freckles and other brown spots of the even picture, larger than a pore: numbered, and a soft mask of them."""
    e = blur(level, 0.06 / mm)
    r = int(1.6 / mm) | 1
    q = max(1, r // 15)  # what closes a spot of up to three millimetres, on a smaller picture
    low = cv2.resize(e, (e.shape[1] // q, e.shape[0] // q), interpolation=cv2.INTER_AREA)
    dark = sized(blur(cv2.morphologyEx(low, cv2.MORPH_CLOSE, disk(r // q)), 0.5 / mm / q), e.shape) - e
    core = (dark > max(0.10, 4.4 * float(np.median(np.abs(dark - np.median(dark)))))) & (mask > 0.3)
    return numbered(cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), mm)


def numbered(core: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    _, which, box, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    big = 2 * np.sqrt(box[:, cv2.CC_STAT_AREA] / np.pi) * mm > PORE_MM
    big[0] = False
    which = cv2.dilate((np.cumsum(big) * big)[which].astype(np.float32), disk(0.10 / mm)).astype(np.int32)
    return which, blur((which > 0).astype(np.float32), 0.05 / mm)


def pigment_out(f: np.ndarray, plain: np.ndarray, mm: float) -> np.ndarray:
    """What a lamp adds to the even picture. Spots are not drawn equally strong in both, so how strong is asked of each neighbourhood."""
    around, calm = (lambda a: blur(a, 1.5 / mm)), 0.012**2
    return f - (around(f * plain) + calm) / (around(plain * plain) + calm) * plain


def under_spots(shade: np.ndarray, plain: np.ndarray, which: np.ndarray, soft: np.ndarray, mm: float) -> np.ndarray:
    """Shading without what is left of the spots. A drawn freckle is paler or darker in one light than in another, each a little differently, so how much
    is left is asked of every single one. Under it only what is finer than the spot itself is believed; broader shading is carried in from its rim."""
    n = int(which.max()) + 1
    if n < 2:
        return shade
    w, e = which.ravel(), np.where(which > 0, plain, 0).ravel()
    total = lambda a: np.bincount(w, a, minlength=n)
    size = np.maximum(total(np.ones_like(e)), 1)
    me, ms = total(e) / size, total(shade.ravel()) / size
    left = (total(e * shade.ravel()) / size - me * ms) / (total(e * e) / size - me**2 + 1e-4)
    left[0] = 0
    out = shade - left[which] * plain * soft
    return out * (1 - soft) + (out - even(out, soft + 1e-3, 0.12 / mm) + even(out, np.clip(1 - soft, 0, 1), 0.45 / mm)) * soft


def stands(h: np.ndarray, which: np.ndarray, mm: float, ring_mm: float = 0.35) -> np.ndarray:
    """How far each spot stands above the skin round it, on average."""
    n = int(which.max()) + 1
    ring = cv2.dilate(which.astype(np.float32), disk(max(2, ring_mm / mm))).astype(np.int32)
    ring[which > 0] = 0
    mean = lambda l: np.bincount(l.ravel(), h.ravel(), minlength=n) / np.maximum(np.bincount(l.ravel(), minlength=n), 1)
    off = mean(which) - mean(ring)
    off[0] = 0
    return off


def level_spots(h: np.ndarray, which: np.ndarray, mm: float) -> np.ndarray:
    """No spot stands above or below the skin round it: what it does on average is taken away with soft edges."""
    for _ in range(3 if which.max() else 0):
        h = h - blur(stands(h, which, mm)[which].astype(np.float32), 0.08 / mm)
    return h


# ---------------------------------------------------------------- shading into a surface
def surface(shade: list[np.ndarray], pulls: list[np.ndarray], say: list[np.ndarray], mm: float, side_mm: float = 10.0) -> np.ndarray:
    """Depth in millimetres of a surface that throws this shading.

    `shade` holds log light, pigment out, for each lamp; `pulls` (small) how it answers to a slope; `say` (small) how much each lamp counts at each place.
    Worked out in windows so small that light and skin are the same all over them. In each window the waves that run across a lamp's direction, which it
    cannot show, tell how much of its picture is not relief at all; what several lamps show is weighed by that. Among forms finer than a millimetre, what
    none shows well is made as strong as skin is in the other directions; among broader ones that would only make stripes."""
    from scipy import fft

    N = fft.next_fast_len(int(side_mm / mm / 2)) * 2
    hop, (h, w) = N // 2, shade[0].shape
    q = pulls[0].shape[0] / h
    win = np.sin(np.pi * (np.arange(N) + 0.5) / N).astype(np.float32)
    win = np.outer(win, win)
    ky, kx = -2 * np.pi * fft.fftfreq(N, mm).astype(np.float32)[:, None], 2 * np.pi * fft.rfftfreq(N, mm).astype(np.float32)[None]
    k = np.maximum(np.hypot(kx, ky), 1e-6)
    wash = np.maximum((np.exp(-0.5 * (WASH_MM[:, None] * k.ravel()[None]) ** 2).T @ WASH)[:, 1:].mean(1), FINEST).reshape(k.shape).astype(np.float32)
    ux, uy, rings = kx / k, ky / k, 12
    edges = np.geomspace(2 * np.pi / 6.5, np.pi / mm, rings + 1)
    ring = np.clip(np.digitize(k, edges) - 1, 0, rings - 1)
    mid, turn = np.sqrt(edges[1:] * edges[:-1]), 2 * np.pi / 2.2
    one = np.zeros((k.size, rings), np.float32)
    one[np.arange(k.size), ring.ravel()] = (k.ravel() > 0.5) * 1.0
    calm = lambda a: np.exp((lambda b: 0.25 * b[:, :-2] + 0.5 * b[:, 1:-1] + 0.25 * b[:, 2:])(np.pad(np.log(a), ((0, 0), (1, 1)), mode="edge")))
    big = [np.pad(a, ((hop, N), (hop, N))) for a in shade]
    out = np.zeros(big[0].shape, np.float32)
    at = lambda a, y, x: a[min(max(int(y * q), 0), a.shape[0] - 1), min(max(int(x * q), 0), a.shape[1] - 1)]
    todo = [(y, x) for y in range(0, h + hop, hop) for x in range(0, w + hop, hop) if max(at(v, y, x) for v in say) > 0.01]  # y, x: middle of the window
    for i in range(0, len(todo), 48):
        part = todo[i : i + 48]
        F, G, R, up, low = [], [], [], 0, 0
        most = np.maximum(np.max([[at(v, y, x) for y, x in part] for v in say], 0), 1e-3).astype(np.float32)[:, None]  # trust weighs the lamps against each other, it does not flatten the skin
        for b, p, v in zip(big, pulls, say):
            f = fft.rfft2(np.stack([b[y : y + N, x : x + N] for y, x in part]) * win, workers=2)
            P, r = np.stack([at(p, y, x) for y, x in part]).astype(np.float32), np.array([at(v, y, x) for y, x in part], np.float32)[:, None] / most
            lean = P[:, 0, None, None] * ux + P[:, 1, None, None] * uy
            blind = (np.abs(lean) < 0.3 * np.linalg.norm(P, axis=1)[:, None, None]).astype(np.float32)
            e = (f.real**2 + f.imag**2).astype(np.float32)
            sums = lambda a: a.reshape(len(part), -1) @ one
            noise = calm((sums(e * blind) + 1e-12) / np.maximum(sums(blind), 1))
            see, g = sums(e * (1 - blind)), lean * k * wash
            power = sums(g * g * (1 - blind))
            clear = r * (power / noise / np.maximum(sums(1 - blind), 1)) ** 2  # of two lamps the one that shows it more clearly says how strong the relief is
            up, low = up + clear * np.maximum(see - noise * sums(1 - blind), 0.02 * see) / np.maximum(power, 1e-20), low + clear
            F.append(f)
            G.append(g)
            R.append(r / noise)
        each = lambda a: a[:, ring.ravel()].reshape(len(part), *k.shape)
        # What is left of the broad light looks like broad forms. On skin the slopes of forms twice as broad are 0.6 of those at 1 to 2 mm, so no more is let through.
        octave = calm(up / np.maximum(low, 1e-20) + 1e-20) * mid**4
        fine_ = np.median(octave[:, (mid > turn) & (mid < 2 * np.pi / 0.6)], 1, keepdims=True)
        less = 1 / np.maximum(each(np.minimum(octave, np.where(mid > turn, np.inf, fine_ * (mid / turn) ** 1.5)) / mid**4), 1e-20)
        top, bottom = 0, 0
        for f, g, r in zip(F, G, R):
            r = each(r)
            top, bottom = top + r * g * f, bottom + r * g * g
        kept = bottom / (bottom + less)
        z = 1j * top / (bottom + less) * (1 + (np.minimum(1.5, 1 / np.sqrt(np.maximum(kept, 0.05))) - 1) * np.clip((k - 4) / 5, 0, 1)) * (k > 0.5)
        z = fft.irfft2(z, (N, N), workers=2).astype(np.float32) * win
        for j, (y, x) in enumerate(part):
            out[y : y + N, x : x + N] += z[j]
    return out[hop : hop + h, hop : hop + w]


def lamp_pattern(pictures: dict[str, np.ndarray], base: str, n: np.ndarray, known: np.ndarray, mm: float, say) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The surface that the lamps show, where they can be believed (small), and the numbered spots. Its depth means nothing yet.

    `pictures` holds the evenly lit picture `base` and the lamps. A lamp divided by the even picture is shading alone."""
    shape, small, s = pictures[base].shape[:2], known.shape, mm * STEP
    mask = blur(sized(known, shape), 0.15 / mm)
    fines, broads = {}, {}
    for k, v in pictures.items():
        v = log_light(v)[..., 1:].mean(2)
        broads[k] = sized(v, small)
        fines[k] = (v - sized(even(broads[k], known + 1e-3, 1.0 / s), shape)) * mask
        if k == base:
            which, soft = find_spots(v, mask, mm)
    st, nt = tiny(known, known, mm).ravel(), unit(tiny(n, known, mm)).reshape(-1, 3)
    at = np.flatnonzero(st > 0.5)
    at = np.random.default_rng(0).choice(at, min(5000, len(at)), replace=False)
    lamps = dict(zip(pictures, find_lamps(list(pictures), np.stack([tiny(b, known, mm).ravel()[at] for b in broads.values()]).astype(float), nt[at].astype(float), st[at])))
    plain, E0, P0 = fines[base], np.log(lamps[base].light(n)[0]), lamps[base].pull(n)
    shade, pulls, trusts = [], [], []
    for k in pictures:
        if k == base:
            continue
        l = lamps[k]
        E, own = l.light(n)
        e = blur((broads[k] - broads[base] - np.log(E) + E0).astype(np.float32), 0.4 / s)
        e -= np.median(e[known > 0.9])
        gy, gx = np.gradient(blur(e, 0.4 / s))
        edge, p = blur(np.hypot(gx, gy) / s, 0.8 / s), (l.pull(n) - P0).astype(np.float32)
        # Not in a cast shadow nor at its rim. Not where the light only grazes the skin or has faded: there pictures draw cracks and fuzz. Not where the skin
        # looks straight into the lamp: there no slope shows at all.
        slant = np.linalg.norm(p, axis=2)
        v = (own / E) ** 2 * known / (1 + (np.minimum(e, 0) / 0.25) ** 4) / (1 + (edge / 0.10) ** 4) * ease(slant, 0.25, 0.5) * (1 - ease(slant, 0.95, 1.35)) * ease(E / np.percentile(E[known > 0.9], 95), 0.4, 0.65)
        v = blur(np.clip(1.6 * v, 0, 1).astype(np.float32), 0.6 / s)
        V = sized(blur(ease(v, 0.10, 0.30), 0.3 / s), shape)
        f = under_spots(pigment_out(fines[k], plain, mm), plain, which, soft, mm)
        f -= even(f, V + 1e-4, CUT * 3.0 / mm)  # before anything is made of it, and asked of believed skin alone: a dark jaw line would throw ripples over the cheek
        usual = np.sqrt(sized(even(sized(f * f, small), known + 1e-3, 2.0 / s), shape)) + 1e-4
        shade.append(np.clip(f, -4.0 * usual, 2.2 * usual) * V)  # what is much brighter than the skin round it is a hair or a glint
        pulls.append(p)
        trusts.append(v)
        a = l.angles()
        say(f"{k}: lamp {a[0]:+.0f} degrees to the right, {a[1]:+.0f} up; believed on {100 * (v > 0.3).sum() / max((known > 0.5).sum(), 1):.0f}% of the skin that is seen well")
    z = surface(shade, pulls, trusts, mm)
    sure = ease(np.maximum.reduce(trusts), 0.10, 0.40) * known
    sure = blur(cv2.erode(sure, disk(2.0 / s)), 0.7 / s)  # beside the rim of what is believed the blurs have only one side to look at
    w = sized(sure, shape) + 1e-3
    z = z - even(z, w, CUT * 3.0 / mm)
    return z, sure * not_grain(z, sure, mm) * not_glass(z, sure, mm), which


def not_grain(z: np.ndarray, sure: np.ndarray, mm: float) -> np.ndarray:
    """0 where the finest grain outweighs pores and lines: that is noise of the picture, and what is left where skin looks nearly into the lamp."""
    w = sized(sure, z.shape) + 1e-4
    b = bands(z, w, mm)
    r = spread(b["0.3-1"], w, sure.shape, mm, 2.5) / np.maximum(spread(b["0.1-0.3"], w, sure.shape, mm, 2.5), 1e-7)
    return ease(r / np.median(r[sure > 0.9]), 0.5, 0.75)


def steepness(z: np.ndarray, sure: np.ndarray, mm: float, reach: float) -> np.ndarray:
    gy, gx = np.gradient(z)
    return np.sqrt(even(sized(gx * gx + gy * gy, sure.shape), sure + 1e-4, reach / mm / STEP))


def not_glass(z: np.ndarray, sure: np.ndarray, mm: float) -> np.ndarray:
    """0 where the lamps show no relief: too white, or they look straight into the skin. Nobody's cheek is glass. And a step back from there, because the
    pattern needs a few millimetres to reach its strength, which would leave a smooth strip."""
    a = steepness(z, sure, mm, 0.8)
    return blur(cv2.erode(ease(a / np.median(a[sure > 0.9]), 0.45, 0.75), disk(2.0 / mm / STEP)), 0.5 / mm / STEP)


# ---------------------------------------------------------------- skin that no lamp shows
def borrowed(z: np.ndarray, sure: np.ndarray, skin: np.ndarray, n: np.ndarray, mm: float, side_mm: float = 8.0, mild: float = 0.85) -> np.ndarray:
    """The pattern on all of the skin: where the lamps cannot be believed, that of skin nearby which they show well, a little milder.

    Pieces overlap. Each lies wholly in believed skin, near by and facing about the same way, so that it belongs to the same part of the face. A crease
    belongs where it is, so plain pieces are lent out, and never the same one twice in a row, or skin turns into wallpaper. Where the skin slants, a piece is
    laid on foreshortened, as the camera would see it, so that pores are round again on the head. The way the lines run means something only near by: what
    comes from another part of the face is turned any which way, or the lines of forehead and cheeks would run in rings round the tip of the nose."""
    B = int(side_mm / mm / STEP / 4) * 4  # side of a piece on the small picture
    usual = steepness(z, sure, mm, 2.5)
    level = float(np.median(usual[sure > 0.9]))
    slant = np.maximum(n[..., 2], 0.3)
    z = z * sized(level / np.maximum(usual, 0.4 * level) * slant, z.shape)  # height along the skin. How strong comes later, and not from the lamps
    ok = cv2.erode((sure > 0.55).astype(np.uint8), np.ones((B + 1, B + 1), np.uint8))
    ys, xs = np.nonzero(ok[:: B // 6, :: B // 6])
    ys, xs = ys * (B // 6), xs * (B // 6)
    if not len(ys):
        raise ValueError(f"no piece of skin {side_mm} mm wide is shown well by any lamp")
    gy, gx = np.gradient(z)
    xx, yy, xy, four = (cv2.blur(sized(a, sure.shape), (B, B))[ys, xs] for a in (gx * gx, gy * gy, gx * gy, (gx * gx + gy * gy) ** 2))
    del gy, gx
    peak = four / np.maximum(xx + yy, 1e-12) ** 2
    odd = 25 * np.sqrt((xx - yy) ** 2 + 4 * xy**2) / np.maximum(xx + yy, 1e-12) + 25 * np.maximum(np.log(peak / np.median(peak)), 0)
    win = np.sin(np.pi * (np.arange(B * STEP) + 0.5) / (B * STEP)).astype(np.float32)
    win, (h, w) = np.outer(win, win), sure.shape
    need = blur(((skin > 0.02) & (sure < 0.98)).astype(np.float32), 1.0)
    N, used, rng = n[ys, xs], np.zeros(len(ys)), np.random.default_rng(0)
    side, whole = B * STEP, np.pad(np.zeros_like(z), B * STEP // 2)
    sum2, middle, warp = whole + 1e-3, (B * STEP - 1) / 2, cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    for y in range(0, h, B // 4):
        for x in range(0, w, B // 4):
            steep = slant[y, x] < 0.75  # there a piece covers less of the picture, so there are more of them
            if (not steep and (y % (B // 2) or x % (B // 2))) or need[max(0, y - B // 2) : y + B // 2, max(0, x - B // 2) : x + B // 2].max() < 0.05:
                continue
            j = int(np.argmin(np.hypot(ys - y, xs - x) * STEP * mm + 20 * (1 - N @ n[y, x]) + rng.uniform(0, 12, len(ys)) + 15 * used + odd))
            used *= 0.9
            used[np.hypot(ys - ys[j], xs - xs[j]) < B / 3] += 1
            a = rng.uniform(-np.pi, np.pi) * float(ease(np.hypot(ys[j] - y, xs[j] - x) * STEP * mm, *FAR_MM))
            to, spin = seen_on_skin(n[y, x]), np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            by = np.linalg.inv(seen_on_skin(N[j])) @ np.diag([rng.choice([-1.0, 1.0]), 1.0]) @ spin @ to  # from the picture to the skin, turned, mirrored or not, and to the picture again
            from_ = np.float64([xs[j] * STEP - 0.5, ys[j] * STEP - 0.5])
            piece = cv2.warpAffine(z, np.column_stack([by, from_ - by @ [middle, middle]]), (side, side), flags=warp, borderMode=cv2.BORDER_REFLECT)
            soft = cv2.warpAffine(win, np.column_stack([to, middle - to @ [middle, middle]]), (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            at = np.s_[y * STEP : y * STEP + side, x * STEP : x * STEP + side]
            whole[at] += piece * soft
            sum2[at] += soft * soft
    out = (whole / np.sqrt(sum2))[side // 2 : side // 2 + z.shape[0], side // 2 : side // 2 + z.shape[1]]
    t = sized(sure, z.shape)
    return (t * z + np.sqrt(np.clip(1 - t * t, 0, 1)) * mild * out) * sized(skin / slant, z.shape)


def seen_on_skin(n: np.ndarray, most: float = 2.5) -> np.ndarray:
    """What takes a step in the picture (right, down) to the step on the skin: longer in the direction in which the skin turns away."""
    flat = float(np.hypot(n[0], n[1]))
    if flat < 0.05:
        return np.eye(2)
    t = np.array([n[0], -n[1]]) / flat
    return np.eye(2) + (min(1 / max(float(n[2]), 1e-3), most) - 1) * np.outer(t, t)


# ---------------------------------------------------------------- how it looks in the portrait's own light
def soft_lamp(red: np.ndarray, n: np.ndarray, known: np.ndarray, mm: float) -> Lamp:
    """The portrait's own light, from how its broad red light falls on the broad shape. Red, because brown and pink skin differ least in it."""
    st, nt, v = tiny(known, known, mm).ravel(), unit(tiny(n, known, mm)).reshape(-1, 3), tiny(sized(red, known.shape), known, mm).ravel()
    at = np.flatnonzero(st > 0.9)
    return find_lamps(["photo"], v[None, at].astype(float) / 1.2, nt[at].astype(float), st[at])[0]


def mirrored(portrait: np.ndarray, plain: np.ndarray, known: np.ndarray, mm: float) -> np.ndarray:
    """How much of the portrait's green light the surface mirrors (small): shine is white, light from inside the skin has the skin's colour, which `plain`
    shows without shine. On a picture without any shine the method reads a tenth or more, so the least shiny quarter of the face is taken as having none."""
    broad = lambda p: np.dstack([even(np.exp(sized(log_light(p[..., c]), known.shape)), known + 1e-4, 1.2 / mm / STEP) for c in range(3)])
    A, C = broad(portrait), broad(plain)
    r, ok = A / C, known > 0.9
    r = r / r[..., 1:2]
    C = C * np.array([1 / np.percentile(1 / r[..., 0][ok], 12), 1, np.percentile(r[..., 2][ok], 12)])
    k = (A[..., 0] - A[..., 2]) / np.maximum(C[..., 0] - C[..., 2], 1e-3)
    m = np.clip(A[..., 0] - k * C[..., 0], 0, None) / A[..., 1]
    m = np.clip(m - np.percentile(m[ok], 25), 0.02, 0.35).astype(np.float32)
    return blur(np.where(known > 0, m, 0.04).astype(np.float32), 1.0 / mm / STEP)


def shown(z: np.ndarray, n: np.ndarray, lamp: Lamp, mm: float, shine: np.ndarray, colours=(0, 1, 2), rough: float = 0.27, wide: float = 0.3) -> np.ndarray:
    """What the relief adds to the log light of a picture in soft light, for each colour, the way the page draws skin.

    z: depth in the picture's plane (height over the slant of the skin); n: broad normals at STEP; shine: `mirrored`. Light that wanders in the skin sees
    less of a slope, the more the redder it is. The film of oil on top sees all of it: two lobes, wider for a wide lamp."""
    H, W = z.shape
    out = np.empty((H, W, len(colours)), np.float32)
    half = unit(lamp.to + np.array([0, 0, 1.0])).astype(np.float32)
    F, r1, r2 = 0.028 + 0.972 * (1 - float(half[2])) ** 5, 0.6 * rough + 0.33 * wide, 1.2 * rough + 0.33 * wide
    col = lambda count, y: np.broadcast_to(((np.arange(W) + 0.5) / STEP - 0.5).astype(np.float32), (count, W)).copy()
    for y in range(0, H, 256):  # in strips, because normals of the whole picture would fill a gigabyte
        a, b = max(0, y - 2), min(H, y + 258)
        gy, gx = np.gradient(z[a:b], mm)
        gy, gx = gy[y - a : y - a + 256], gx[y - a : y - a + 256]
        h = gx.shape[0]
        row = np.broadcast_to(((np.arange(y, y + h) + 0.5) / STEP - 0.5).astype(np.float32)[:, None], (h, W)).copy()
        big = lambda m: cv2.remap(m, col(h, y), row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = big(n)
        nz = np.maximum(m[..., 2], 0.2)
        tx, ty = m[..., 0] / nz, m[..., 1] / nz

        def way(s: float) -> np.ndarray:
            v = np.dstack([tx - s * gx, ty + s * gy, np.ones_like(tx)])
            return v / np.linalg.norm(v, axis=2, keepdims=True)

        mirror = lambda s1, s2: np.pi * F * (0.38 * ggx(way(s1) @ half, r1) + 0.62 * ggx(way(s2) @ half, r2)) / (4 * nz) * (1 - lamp.around) + 0.045 * lamp.around
        glint, M, E0 = mirror(1.0, 0.5) / mirror(0.0, 0.0), big(shine), lamp.light(way(0.0))[0]
        for i, c in enumerate(colours):
            of = np.clip(M * (0.62, 1.0, 1.25)[c], 0, 0.9)  # shine is white, skin is not: of its red light less is shine, of its blue more
            out[y : y + h, :, i] = np.log((1 - of) * lamp.light(way(float(SHARE[c])))[0] / E0 + of * glint)
    return out


# ---------------------------------------------------------------- how deep
def ranges(h: np.ndarray, mask: np.ndarray, mm: float, side_mm: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """From the highest to the lowest point along lines of 2.5 mm, averaged over the lines across and down each square of that size: what skin studies call Rz."""
    N = int(side_mm / mm)
    H, W = h.shape[0] // N, h.shape[1] // N
    q = h[: H * N, : W * N].reshape(H, N, W, N)
    known = mask[: H * N, : W * N].reshape(H, N, W, N).mean((1, 3)) > 0.95
    return 0.5 * ((q.max(3) - q.min(3)).mean(1) + (q.max(1) - q.min(1)).mean(2)), known


def per_cm2(h: np.ndarray, mask: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """The same, averaged over about a square centimetre."""
    R, known = ranges(h, mask, mm)
    return even(R.astype(np.float32), known + 1e-4, 2.0), known


def most(h: np.ndarray, mask: np.ndarray, small: tuple, mm: float) -> np.ndarray:
    """The largest strength at which this relief stays within what has been measured on faces, in every square centimetre."""
    return cv2.resize(RZ_MM / np.maximum(per_cm2(h, mask, mm)[0], 1e-6), (small[1], small[0]), interpolation=cv2.INTER_LINEAR)


def within(h: np.ndarray, mask: np.ndarray, small: tuple, mm: float) -> np.ndarray:
    """Never above what has been measured, whatever came before."""
    for _ in range(4):
        c = np.minimum(0.97 * most(h, mask, small, mm), 1.0)
        if c[sized(mask, small) > 0.9].min() > 0.995:
            break
        h = h * sized(blur(cv2.erode(c, np.ones((3, 3), np.uint8)), 1.0), h.shape)
    return h


def set_depth(z: np.ndarray, light: np.ndarray, free: np.ndarray, mask: np.ndarray, n: np.ndarray, lamp: Lamp, mm: float, shine: np.ndarray, say) -> tuple[np.ndarray, dict]:
    """The pattern as deep as skin has been measured, smoother where the portrait shows smoother skin, and never with more light and shade than the portrait has
    at any size: `light` is its log light in green without the marks, `free` where there are none. One strength for each neighbourhood.

    How smooth skin is, is asked of forms of 1 to 3 mm. Finer ones also vanish where the picture is out of focus, as on the tip of a nose, which would come out
    as smooth as wax."""
    small = n.shape[:2]
    level, know = film(sized(light, small)), sized(free, small) > 0.5
    want = {k: spread(v, free, small, mm) for k, v in bands(light, free, mm).items()}
    calm = lambda a: np.exp(even(np.log(np.clip(a, 0.02, 50)).astype(np.float32), sized(mask, small) + 1e-3, 4.0 / mm / STEP))
    cap = calm(most(z * np.maximum(sized(n, z.shape)[..., 2], 0.2), mask, small, mm))
    s, part = cap.copy(), 1.0
    for turn in range(5):
        now = z * sized(s, z.shape)
        add = shown(now, n, lamp, mm, shine, colours=(1,))[..., 0] * sized(level, z.shape)
        have = {k: spread(v, free, small, mm) for k, v in bands(add, free, mm).items()}
        ratio = [want[k] / np.maximum(have[k], 1e-5) for k in WAVES]
        full, broad = s * calm(np.minimum.reduce(ratio)), s * calm(ratio[-1])  # the strengths that show all of the portrait's contrast: at no size more than all, and at 1 to 3 mm
        if turn < 4:
            part = min(1.0, float(np.percentile((cap / broad)[know], AT_LIMIT)))  # the same share of it everywhere, so that the portrait says where skin is smoother
            s = np.minimum(np.minimum(part * broad, full), cap)
    share = {k: float(np.median((have[k] / np.maximum(want[k], 1e-6))[know])) for k in have}
    say("depth: the relief shows " + ", ".join(f"{100 * v:.0f}% ({k} mm)" for k, v in share.items()) + f" of the portrait's fine contrast; measured skin is the limit on {100 * (s > 0.97 * cap)[know].mean():.0f}% of the face")
    return now, share


# ---------------------------------------------------------------- shine
def gloss(parallel: np.ndarray, plain: np.ndarray, h: np.ndarray, n: np.ndarray, known: np.ndarray, mm: float, say) -> dict[str, np.ndarray]:
    """Shine and roughness as factors around 1, from the light that only the surface mirrors: the parallel picture without the even one.

    One film of oil on one skin explains most of it: how bright it is and how fast it fades where the skin turns away from the lens. A place that is brighter
    than that shines more; one where it reaches further is rougher. Where a drawn face shines is habit more than measurement, so only the root of it counts."""
    from scipy.optimize import least_squares

    s, small = mm * STEP, known.shape
    A, C = (np.exp(sized(log_light(v), small)) for v in (parallel, plain))
    ratio = A / np.maximum(C, 1e-3)
    tint = np.array([np.percentile(ratio[..., c][known > 0.9], 15) for c in range(3)], np.float32)
    # Light from inside the skin takes its colour along, the mirrored light has none: so where all three colours rise least, there is none of it.
    base = blur(cv2.erode(blur((ratio / tint).min(2).astype(np.float32), 0.2 / s), np.ones((5, 5), np.uint8)), 2.5 / s)
    more = np.maximum((A / tint - base[..., None] * C).mean(2), 0).astype(np.float32)
    w = known * (blur(known, 1.0 / s) > 0.8)
    wide = even(more, np.maximum(w, 1e-4), 1.6 / s)
    at = np.flatnonzero(w.ravel() > 0.9)
    at = np.random.default_rng(1).choice(at, min(12000, len(at)), replace=False)
    N, y = n.reshape(-1, 3)[at].astype(float), wide.ravel()[at].astype(float)

    def coat(q: np.ndarray, N: np.ndarray) -> np.ndarray:
        c = np.clip(N @ unit(np.array([q[1], q[2], 1.0])), 0.05, 1)
        return np.exp(q[0] - (1 / c**2 - 1) / np.exp(2 * q[3])) / c**4 + np.exp(q[4])

    q = least_squares(lambda q: (coat(q, N) - y) / (0.02 + y.mean()), [np.log(y.max() + 1e-3), 0, 0, np.log(0.2), np.log(0.005)], loss="soft_l1", max_nfev=200).x
    say(f"shine: brightest {np.degrees(np.arctan(q[1])):+.0f} degrees to the right and {np.degrees(np.arctan(q[2])):+.0f} up of what faces the lens, fades with a spread of {np.exp(q[3]):.2f}")
    told = coat(q, n.reshape(-1, 3).astype(float)).reshape(small).astype(np.float32)
    near = told / (told + 0.15 * float(np.exp(q[0])))  # how much a place has to say at all
    lean = (1 / np.clip(n @ unit(np.array([q[1], q[2], 1.0])).astype(np.float32), 0.05, 1) ** 2 - 1) / np.exp(2 * q[3])
    off = np.clip(np.log((wide + 0.004) / (told + 0.004)), -1.6, 1.6) * w * near
    around = lambda a, r: blur(a, r / s) / np.maximum(blur(w * near, r / s), 0.05)
    lean = lean - around(lean * w * near, 6.0)
    # Off the middle of the shine a rougher film is brighter, in the middle it is darker: that sets roughness apart from strength.
    tilt = around(off * lean, 6.0) / np.maximum(around(lean**2 * w * near, 6.0), 0.2)
    centred = lambda a: a - np.average(a, weights=np.maximum(w * near, 1e-6))
    shine = np.exp(centred(np.clip(0.5 * around(off, 1.5), -0.6, 0.6)) * np.clip(blur(w * near, 1.5 / s) * 1.5, 0, 1))
    rough = np.exp(centred(np.clip(0.25 * tilt * np.clip(blur(w * near, 6.0 / s) * 1.5, 0, 1), -0.4, 0.4)))
    pit = np.maximum(blur(h, 0.30 / mm) - blur(h, 0.05 / mm), 0)  # a pit mirrors less: part of the light that should reach its floor, or leave it, meets a wall
    shine = sized(shine.astype(np.float32), h.shape) * (1 - 0.5 * np.clip(pit / 0.04, 0, 1))
    return {"shine": np.clip(shine, 0.5, 2).astype(np.float32), "rough": np.clip(sized(rough.astype(np.float32), h.shape), 0.5, 2).astype(np.float32)}
