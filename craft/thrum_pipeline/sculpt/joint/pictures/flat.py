"""The skin of a whole head as one flat picture (the head's own texture layout, opened out like a map), drawn once more by H3 so that gaps, seams and uneven light go.

    flat prepare <person> <flat.png> <trust.png> <sheet.png> [--mm 0.15 | --mm mm.npy] [--even 1] [--calm 0.7]
    flat draw <person> [--seeds 0,1] [--priority 0]
    flat check <person> <draft> [...]      numbers into <person>/flat/index.json, a picture of every freckle kept, lost and new beside the draft
    flat paint <person> <draft>            one skin over the whole sheet with the freckles of the projection: <person>/flat/head.png, the map to use

How to read the check (tried on a sheet made of Ciara's finished faces, 8 pixels to a mm, 26 gaps cut in and shade laid over it): a perfect drawing that is only moved by 0.25 mm measures 0.249 mm, keeps 79 / 95 / 97 % of the
freckles under 0.4, up to 0.8 and over 0.8 mm (so that is the ceiling), and has pores and marks in the gaps of 1.0 and 0.98 of those around them; gaps that are only blurred have 0.18 and 0.18.

trust: 255 where the flat picture is right, 0 where it is to be drawn (gaps, a strip of 1 to 2 mm on both sides of every seam, brows, anything smeared). sheet: 255 where the layout holds skin, 0 outside and in the
openings for eyes, nostrils and mouth. mm: millimetres of skin to a pixel of the flat picture, one number or an array of any size over the whole picture.

Everything is drawn from nothing with the flat picture as <Picture 1>, like every other second pass. Holding the trusted pixels and drawing only the gaps was tried in two ways and showed every border.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, label
from scipy.spatial import cKDTree

from . import PICTURES, ask, graft, people, pigment
from . import queue_ as q
from .ways import SHOWN, SIDE, SQUARE

N = SIDE
GREY = 35  # what lies outside the sheet
STREAK = .42  # fine structure that runs one way more than this is not skin but a stretched picture of it
WHO = people.Words("flat")


def words(person: str) -> str:
    """What is named gets drawn: so nothing here names what must not be there, except once and as a plain fact about the sheet."""
    w = WHO[person]
    return (f"<Picture 1> is <Subject 1>: an unwrapped skin texture map, the flat colour (albedo) map of an evenly lit, cross-polarised skin scan of {w['who']}: the skin of the whole head opened out into one flat sheet, with the face in the middle, the cheeks, the jaw and the neck around it and the shaved, bare scalp spread out in two round lobes above, on a plain dark grey ground.\n"
            "The target image is the very same texture map, finished: a single sharp, flat colour map in exactly the same layout. The outline of the sheet, the openings, the nose, the lips and the plain dark grey ground all lie exactly where <Picture 1> has them, in the same size. "
            "The two oval openings and the two small round ones below them stay plain dark grey. It is a flat sheet of skin, not a head and not a portrait.\n"
            f"Every {w['kind']} that can be seen in <Picture 1> stays exactly where it is and as large as it is, and none is added where the skin is clear. Seen this close they are {w['marks']}.\n"
            f"Only this is new: the soft, blurred patches now carry the same sharp skin as the skin that lies around them, with the same pores, the same colour and {'just as many freckles' if w['kind'] == 'freckle' else 'here and there a small mark'}; the skin runs on through the seams without any line or step in colour; the skin around the two oval openings, above them and at the sides of the face is plain, smooth and bare like the forehead; "
            "and the colour is perfectly even, as measured with crossed polarising filters: only the colour of the skin itself, without shine, without shade, no side lighter than the other.\n"
            f"{w['skin']}.\n"
            "Every pore and every fine line is sharp, equally from edge to edge, as in a skin scan. True colour, not retouched.")


# ---------------------------------------------------------------- reading and preparing
def read(f: Path, n: int = N) -> np.ndarray:
    im = Image.open(f)
    im = im.convert("RGB" if im.mode not in ("L", "I;16", "1") else "L")
    return np.asarray(im if im.width == n else im.resize((n, n), Image.LANCZOS if im.width > n else Image.BICUBIC))


def millimetres(v: str | None, n: int = N) -> np.ndarray | float:
    if v is None or not Path(v).exists():
        return float(v or .15)
    a = np.load(v).astype(np.float32)
    if a.size == 1:
        return float(a)
    k = a.shape[1] / n  # of its own pixels to one of the picture
    return cv2.resize(np.nan_to_num(a, nan=float(np.nanmedian(a))) * k, (n, n), interpolation=cv2.INTER_LINEAR)


def low(d: np.ndarray, w: np.ndarray, r: float) -> np.ndarray:
    """Weighted mean over a neighbourhood of `r` pixels, looking past everything that has no weight."""
    k = max(1, round(r / 5))
    h_, w_ = d.shape[:2]
    small = lambda a: cv2.resize(a, (w_ // k, h_ // k), interpolation=cv2.INTER_AREA)
    G = lambda a: cv2.GaussianBlur(a, (0, 0), r / k)
    x, s = G(small(d * (w[..., None] if d.ndim == 3 else w))), G(small(w))
    out = x / np.maximum(s[..., None] if d.ndim == 3 else s, 1e-4)
    return cv2.resize(out, (w_, h_), interpolation=cv2.INTER_CUBIC).astype(np.float32)


def filled(d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Gaps closed with the colour of what lies around them, from fine to coarse."""
    if min(d.shape[:2]) <= 4:
        return np.where(w[..., None] > 1e-3, d, (d * w[..., None]).sum((0, 1)) / max(w.sum(), 1e-3)).astype(np.float32)
    half = lambda a: cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)
    ws = half(w)
    ds = half(d * w[..., None]) / np.maximum(ws[..., None], 1e-4)
    up = cv2.resize(filled(ds, np.minimum(ws * 2, 1)), (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)
    return d * w[..., None] + up * (1 - w[..., None])


def evened(d: np.ndarray, w: np.ndarray, r: float, share: float = 1.0) -> np.ndarray:
    """Take the light out as far as it is wider than `r` pixels and falls on all three colours alike. Differences in colour, such as pink cheeks, stay."""
    L = d.mean(2)
    v = w.copy()
    for _ in range(3):  # lips, lids and nostrils are darker by themselves: they do not count as shade
        wide = low(L, v, r)
        v = w * np.exp(-((L - wide) / .30) ** 2)
    wide -= float(np.median(wide[w > .5]))
    return d - share * wide[..., None]


def levelled(d: np.ndarray, t: np.ndarray, on: np.ndarray, n: int = 512, hold: float = 2e-5) -> np.ndarray:
    """Steps in colour between the photographs taken out: the slopes inside each photograph are kept, slopes across seams and gaps are set to nothing, and the colours that fit those slopes best are
    solved for (Poisson). What is left of the difference between two photographs is spread over the whole of both."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import cg
    w = cv2.erode((t > .5).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    s = lambda a: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    ws, sheet = s(w), s(on.astype(np.float32)) > .5
    ds = s(d * w[..., None]) / np.maximum(ws, 1e-4)[..., None]
    good = (ws > .35) & sheet
    idx = np.full((n, n), -1)
    idx[sheet] = np.arange(sheet.sum())
    m = int(sheet.sum())
    A, B, G, W = [], [], [], []
    for ax in (0, 1):
        a, b = (slice(None, -1), slice(None)) if ax == 0 else (slice(None), slice(None, -1)), (slice(1, None), slice(None)) if ax == 0 else (slice(None), slice(1, None))
        both, sure = sheet[a] & sheet[b], good[a] & good[b]
        A.append(idx[a][both]), B.append(idx[b][both])
        G.append(np.where(sure[..., None], ds[b] - ds[a], 0)[both])
        W.append(np.where(sure, 1.0, .12)[both])
    A, B, G, W = np.concatenate(A), np.concatenate(B), np.concatenate(G), np.concatenate(W)
    L = coo_matrix((np.r_[W, W, -W, -W], (np.r_[A, B, A, B], np.r_[A, B, B, A])), shape=(m, m)).tocsr() + diags(np.where(good[sheet], hold, 0) + 1e-9)
    out = np.zeros((n, n, 3), np.float32)
    M = diags(1 / L.diagonal())
    for c in range(3):
        rhs = np.bincount(B, W * G[:, c], m) - np.bincount(A, W * G[:, c], m) + np.where(good[sheet], hold, 0) * ds[..., c][sheet]
        x0 = np.where(good[sheet], ds[..., c][sheet], np.median(ds[..., c][good]))
        out[..., c][sheet] = cg(L, rhs, x0=x0, rtol=1e-6, maxiter=4000, M=M)[0]
    more = np.where(good[..., None], out - ds, 0)  # what to add, known where the photographs are; carried on into the gaps
    g = good.astype(np.float32)
    k = lambda a: cv2.GaussianBlur(a, (0, 0), 1.2)
    more = k(more) / np.maximum(k(g), 1e-3)[..., None] * (k(g) > 1e-3)[..., None]
    more = .45 * np.tanh(more / .45)  # a small piece shut in by seams, such as the hollow of an ear, may not be lifted without end
    return d + cv2.resize(more, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)


def openings(on: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """Two zones around the holes of the sheet, 0 to 1: the lips (around the long, thin opening) and the lids (around the two largest others)."""
    n, lab, stat, mid = cv2.connectedComponentsWithStats((~on).astype(np.uint8), connectivity=4)
    h, w = on.shape
    holes = [i for i in range(1, n) if stat[i, 0] > 0 and stat[i, 1] > 0 and stat[i, 0] + stat[i, 2] < w and stat[i, 1] + stat[i, 3] < h and stat[i, 4] > (.8 * px) ** 2]
    near = lambda ids, a, b: np.clip((b - distance_transform_edt(~np.isin(lab, ids)) / px) / (b - a), 0, 1).astype(np.float32) if ids else np.zeros((h, w), np.float32)
    slit = [i for i in holes if stat[i, 2] > 6 * stat[i, 3]]
    if not slit:  # a slit one pixel wide falls to pieces: take what is thin and lies in one row below the nostrils
        thin = [i for i in range(1, n) if stat[i, 3] < 1.5 * px and stat[i, 1] > .3 * h and stat[i, 0] > .2 * w and stat[i, 0] + stat[i, 2] < .8 * w and i not in holes]
        slit = thin
    eyes = sorted((i for i in holes if i not in slit), key=lambda i: -stat[i, 4])[:2]
    return near(slit, 9, 12), near(eyes, 4, 6)


def flattened(d: np.ndarray, t: np.ndarray, px: float, lips: np.ndarray, most: float = .10) -> np.ndarray:
    """Shade between 2 and 18 mm wide, from folds, hollows and the rims of the ears. Skin itself hardly varies by more than a tenth in brightness at that size, so what is more is pressed down; freckles are
    smaller and lips are left alone."""
    w = np.maximum(t, 1e-3)
    band = low(d, w, 1.6 * px) - low(d, w, 18 * px)  # every colour by itself: a hollow glows red as well as being dark
    over = band - most * np.tanh(band / most)
    return d - over * (1 - lips)[..., None]


def steps(d: np.ndarray, t: np.ndarray, on: np.ndarray, px: float, lips: np.ndarray) -> np.ndarray:
    """Edges of colour that nobody marked: long lines where the tint changes at once."""
    k = max(1, round(px / 4))
    h, w = on.shape
    s = lambda a: cv2.resize(a, (w // k, h // k), interpolation=cv2.INTER_AREA)
    q_ = px / k
    ws = s(t)
    tint = np.dstack([s((d[..., 0] - d[..., 1]) * t), s((d[..., 1] - d[..., 2]) * t), s(d.mean(2) * t) * .6]) / np.maximum(ws, 1e-3)[..., None]
    f = np.dstack([cv2.GaussianBlur(tint[..., c] * ws, (0, 0), .7 * q_) for c in range(3)]) / np.maximum(cv2.GaussianBlur(ws, (0, 0), .7 * q_), 1e-3)[..., None]
    r = max(1, round(.8 * q_))
    step = np.maximum(np.abs(np.roll(f, r, 0) - np.roll(f, -r, 0)).max(2), np.abs(np.roll(f, r, 1) - np.roll(f, -r, 1)).max(2))
    line = ((step > .085) & (ws > .9) & (s(lips) < .1)).astype(np.uint8)
    n, lab, stat, _ = cv2.connectedComponentsWithStats(line, connectivity=8)
    long_ = np.maximum(stat[:, 2], stat[:, 3]) > 9 * q_
    long_[0] = False
    return cv2.resize(cv2.dilate(long_[lab].astype(np.uint8), np.ones((3, 3), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) * on


def calmed(d: np.ndarray, t: np.ndarray, px: float, share: float) -> np.ndarray:
    """Broad patches of colour (wider than about 35 mm), left over from photographs of slightly different tint, drawn in towards the middle colour of the sheet."""
    wide = low(d, t, 35 * px)
    return d - share * (wide - np.median(wide[t > .5], 0))


def not_skin(d: np.ndarray, t: np.ndarray, on: np.ndarray, px: float) -> np.ndarray:
    """What the trust map lets through and is not skin: shine, and single hairs and lashes (long, thin and dark). 1 where it lies."""
    L = d.mean(2)
    f = L - low(L, t, 5 * px)
    shine = cv2.morphologyEx((f > .28).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stat, _ = cv2.connectedComponentsWithStats(shine)
    shine = np.isin(lab, np.flatnonzero((stat[:, 4] > (1.2 * px) ** 2) & (np.arange(n) > 0)))
    thin = cv2.morphologyEx(L, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.45 * px)) + 1,) * 2)) - L
    found = np.zeros(on.shape, bool)
    for least, length in ((.16, 3.5), (.08, 8)):  # strong and short, such as lashes; faint and long, such as a loose hair
        n, lab, stat, _ = cv2.connectedComponentsWithStats(((thin > least) & on).astype(np.uint8), connectivity=8)
        hairs = np.zeros(n, bool)
        for i in np.flatnonzero(np.maximum(stat[:, 2], stat[:, 3]) > length * px):
            hairs[i] = i > 0 and stat[i, 4] < .8 * px * np.hypot(*stat[i, 2:4])
        found |= hairs[lab]
    out = (shine | found) & on
    return cv2.dilate(out.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.7 * px)) + 1,) * 2)).astype(np.float32)


def prepare(person: str, flat: str, trust: str, sheet: str, mm: str | None, even: float, calm: float, find: bool = True) -> None:
    """All corrections are smooth, so they are worked out at half size and laid over the full picture: that takes 15 seconds and little memory."""
    out = PICTURES / person / "flat/start"
    out.mkdir(parents=True, exist_ok=True)
    n = N // 2
    d, t, on = graft.light(read(Path(flat), n)), read(Path(trust), n).astype(np.float32) / 255, read(Path(sheet), n).astype(np.float32) / 255 > .5
    t = (t if t.ndim == 2 else t[..., 0]) * on
    m = millimetres(mm, n)
    if not isinstance(m, np.ndarray):
        m *= Image.open(flat).width / n  # one number is meant for a pixel of the file itself
    px = 1 / float(np.median(m[on]) if isinstance(m, np.ndarray) else m)  # of the half-size picture
    raw, before, given = d, spread(d, t, px), float((t > .5)[on].mean())
    lips, lids = openings(on, px)
    if find:
        t = np.where(lips > .5, on.astype(np.float32), t * (1 - lids))
        t = t * (1 - not_skin(d, t, on, px) * (lips < .5)) * (1 - steps(d, t, on, px, lips))
        t = np.where((low((t > .5).astype(np.float32), on.astype(np.float32), 2.5 * px) < .5) & (lips < .5), 0, t)  # crumbs between gaps, as in the ears, only mislead
    d = levelled(d, t, on)
    d = evened(d, t, 18 * px, even)
    d = flattened(d, t, px, lips)
    d = calmed(d, t, px, calm)
    after = spread(d, t, px)
    sure = np.clip(t * 2 - 1, 0, 1)
    fill = filled(d, sure)
    big = lambda a_: cv2.resize(a_, (N, N), interpolation=cv2.INTER_LINEAR)
    more = big(d - raw)
    del raw, d
    full = graft.light(read(Path(flat)))
    full += more
    del more
    w = big(sure)[..., None]
    full *= w
    full += big(fill) * (1 - w)
    del fill, w
    whole = read(Path(sheet))
    whole = (whole if whole.ndim == 2 else whole[..., 0]).astype(np.float32) / 255 > .5
    edge = cv2.GaussianBlur(whole.astype(np.float32), (0, 0), .8)[..., None]
    full = full * edge + np.float32(np.log((GREY / 255) ** 2.2)) * (1 - edge)
    im = Image.fromarray(graft.picture(full))
    del full, edge
    im.save(out / "flat.png", compress_level=3)
    im.resize((n, n), Image.LANCZOS).save(out / "flat_half.png")
    gap = ((t < .5) & on).astype(np.uint8)  # what will be drawn anew: the gaps and half a millimetre around them
    gap = cv2.dilate(gap, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(.5 * px)) + 1,) * 2)).astype(np.float32) * on
    Image.fromarray((big(t) * 255).astype(np.uint8)).save(out / "trust.png")
    Image.fromarray(whole.astype(np.uint8) * 255).save(out / "sheet.png")
    if isinstance(m, np.ndarray):
        np.save(out / "mm.npy", cv2.resize(m, (512, 512), interpolation=cv2.INTER_AREA) * n / 512)  # millimetres to one of its own pixels
    about = {"flat": str(flat), "px_per_mm": round(px * 2, 2), "sheet_cm2": area(on, m), "to_be_drawn_share": round(float(gap.sum() / on.sum()), 3), "trusted_share_given_and_used": [round(given, 3), round(float((t > .5)[on].mean()), 3)],
             "light_wider_than_18_mm_spread": [before, after], "evened": even, "calmed": calm}
    (out / "start.json").write_text(json.dumps(about, indent=1))
    print(about)


def area(on: np.ndarray, m) -> int:
    return round(float((np.asarray(m, np.float32) ** 2 * on).sum() / 100))


def spread(d: np.ndarray, w: np.ndarray, px: float) -> float:
    """How uneven the light is: from the darkest to the brightest twentieth of the sheet, in shares of light, everything finer than 18 mm left out."""
    L = d.mean(2)
    v = w * np.exp(-((L - low(L, w, 18 * px)) / .30) ** 2)
    a = low(L, v, 18 * px)[w > .5]
    return round(float(np.exp(np.percentile(a, 95) - np.percentile(a, 5)) - 1), 3)


# ---------------------------------------------------------------- drawing
def draw(person: str, seeds: list[int], priority: int) -> None:
    jobs = [{"name": f"{person}_flat_free" + (f"_s{n + 1}" if n else ""), "person": person, "folder": f"{person}/flat/drafts", "study": "flat", "answers": f"{person}/flat/head", "prompt": words(person), "size": SQUARE, "seed": ask.seed(f"{person}_flat", n), "base": None,
             "sources": [{"file": f"{person}/flat/start/flat.png", "as_it_is": True}], "how": dict(SHOWN), "priority": priority, "order": i} for i, n in enumerate(seeds)]
    print(q.add(jobs), "added:", " ".join(j["name"] for j in jobs))


# ---------------------------------------------------------------- checking
def fine(d: np.ndarray, w: np.ndarray, px: float) -> np.ndarray:
    return d - low(d, w, 2.4 * px)


def moves(a: np.ndarray, b: np.ndarray, t: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, int]:
    """Where windows of 9 mm of `a` are found again in `b`: middle and offset in pixels, and how many windows were looked for."""
    band = lambda d, w: cv2.GaussianBlur(fine(d, w, px)[..., 1:].mean(2), (0, 0), max(.8, .08 * px))
    fa, fb = band(a, t), band(b, t)
    r, s = round(4.5 * px), round(2 * px)
    at, off, tried = [], [], 0
    for y in range(r + s, a.shape[0] - r - s, round(6 * px)):
        for x in range(r + s, a.shape[1] - r - s, round(6 * px)):
            win = (slice(y - r, y + r + 1), slice(x - r, x + r + 1))
            if t[win].mean() < .97 or fa[win].std() < .012:
                continue
            tried += 1
            c = cv2.matchTemplate(fb[y - r - s: y + r + s + 1, x - r - s: x + r + s + 1], fa[win], cv2.TM_CCOEFF_NORMED)
            _, best, _, (u, v) = cv2.minMaxLoc(c)
            if best < .35 or not (0 < u < 2 * s and 0 < v < 2 * s):
                continue
            part = lambda lo, mid, hi: (lo - hi) / (2 * (lo - 2 * mid + hi) - 1e-9)
            at.append((x, y))
            off.append((u - s + part(c[v, u - 1], c[v, u], c[v, u + 1]), v - s + part(c[v - 1, u], c[v, u], c[v + 1, u])))
    return np.array(at, np.float32).reshape(-1, 2), np.array(off, np.float32).reshape(-1, 2), tried


def freckles(d: np.ndarray, w: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Density map, and middle (pixels), diameter (mm) and strength of every freckle."""
    own = pigment.spots(graft.marks(fine(d, w, px), px), px)
    n, _, stat, mid = cv2.connectedComponentsWithStats((own > .06).astype(np.uint8))
    lab_mean = stat[1:, 4] / px ** 2
    size = 2 * np.sqrt(lab_mean / np.pi)
    ok = size > .22
    peak = cv2.dilate(own, np.ones((5, 5), np.uint8))
    m = mid[1:][ok]
    return own, m, size[ok], peak[np.clip(m[:, 1].round().astype(int), 0, d.shape[0] - 1), np.clip(m[:, 0].round().astype(int), 0, d.shape[1] - 1)] if len(m) else np.zeros(0)


def pairs(pa: np.ndarray, sa: np.ndarray, pb: np.ndarray, sb: np.ndarray, px: float, reach: float = .8) -> tuple[np.ndarray, np.ndarray]:
    """Each freckle of the first list with the one of the second that is nearest and about as large, every one used once."""
    if not len(pa) or not len(pb):
        return np.zeros((0, 2), int), np.zeros(0)
    dist, j = cKDTree(pb).query(pa, k=min(4, len(pb)), distance_upper_bound=reach * px)
    dist, j = dist.reshape(len(pa), -1), j.reshape(len(pa), -1)
    c = [(dist[i, k], i, j[i, k]) for i in range(len(pa)) for k in range(j.shape[1]) if np.isfinite(dist[i, k]) and .4 < sb[j[i, k]] / sa[i] < 2.5]
    A, B, out, far = set(), set(), [], []
    for r, i, k in sorted(c):
        if i not in A and k not in B:
            A.add(i), B.add(k), out.append((i, k)), far.append(r / px)
    return np.array(out, int).reshape(-1, 2), np.array(far)


def gap_rows(d: np.ndarray, own: np.ndarray, t: np.ndarray, on: np.ndarray, px: float) -> list[dict]:
    """Does the skin in the gaps look like the skin around them? Colour, pores and freckles inside against a ring of 6 mm outside; and the step in colour across the edge against steps found anywhere in trusted skin."""
    hole = (t < .5) & on
    lab, n = label(hole)
    f = fine(d, on.astype(np.float32), px).mean(2)
    pores = cv2.GaussianBlur(f, (0, 0), max(.7, .06 * px)) - cv2.GaussianBlur(f, (0, 0), .35 * px)
    soft = low(d, on.astype(np.float32), .8 * px)
    rows = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        cm = len(ys) / px ** 2 / 100
        if cm < .04:
            continue
        g = round(7 * px)
        c = (slice(max(0, ys.min() - g), ys.max() + g), slice(max(0, xs.min() - g), xs.max() + g))
        me = lab[c] == i
        out, inn = distance_transform_edt(~me) / px, distance_transform_edt(me) / px
        good = (t[c] > .8) & on[c]
        ring, core = good & (out > .5) & (out < 6), me & (inn > .3)
        if ring.sum() < 50 or core.sum() < 50:
            continue
        edge = lambda sel_a, sel_b: float(np.abs(soft[c][sel_a].mean(0) - soft[c][sel_b].mean(0)).max())
        away = lambda lo, hi: good & (out > lo) & (out < hi)
        rows.append({"at": [round(float(xs.mean())), round(float(ys.mean()))], "cm2": round(cm, 2),
                     "colour_off": [round(float(v), 3) for v in np.exp(d[c][core].mean(0) - d[c][ring].mean(0)) - 1],
                     "pores": round(float(pores[c][core].std() / max(pores[c][ring].std(), 1e-5)), 2),
                     "marks": round(float((own[c][core] > .06).mean() / max((own[c][ring] > .06).mean(), .002)), 2),
                     "step": round(edge(me & (inn < 1.5), away(0, 1.5)) / max(edge(away(1.5, 3), away(3, 4.5)), .004), 2)})
    return rows


def gaps(rows: list[dict]) -> dict:
    if not rows:
        return {"gaps": 0}
    a = np.array([r["cm2"] for r in rows])

    def middle(k: str) -> float:  # half of the area of all gaps is better than this
        v = np.array([np.abs(r[k]).max() if isinstance(r[k], list) else r[k] for r in rows])
        o = np.argsort(v)
        return round(float(v[o][np.searchsorted(np.cumsum(a[o]), a.sum() / 2)]), 3)

    bad = sorted(rows, key=lambda r: -(max(map(abs, r["colour_off"])) * 8 + abs(np.log(max(r["pores"], .05))) + abs(np.log(max(r["marks"], .1))) * .4) * r["cm2"] ** .3)
    return {"gaps": len(rows), "cm2": round(float(a.sum()), 1), "colour_off": middle("colour_off"), "pores": middle("pores"), "marks": middle("marks"), "step_at_the_edge": middle("step"), "worst": bad[:5]}


def load(person: str) -> tuple:
    at = PICTURES / person / "flat/start"
    s = json.loads((at / "start.json").read_text())
    t, on = read(at / "trust.png").astype(np.float32) / 255, read(at / "sheet.png") > 127
    return graft.light(read(at / "flat.png")), t, on, s["px_per_mm"], s


def check(person: str, draft: str, quiet: bool = False) -> dict:
    """In four strips, so that it needs little memory and can run beside everything else."""
    at_ = PICTURES / person / "flat/start"
    about = json.loads((at_ / "start.json").read_text())
    px = about["px_per_mm"]
    f = PICTURES / person / "flat/drafts" / f"{draft}.png"
    A, B, T, S = read(at_ / "flat.png"), read(f), read(at_ / "trust.png"), read(at_ / "sheet.png")
    edge, step = round(9 * px), N // 4
    at, off, tried, fa, fb, rows, same, any_, cm, wide = [], [], 0, [], [], [], 0, 0, 0.0, []
    for k in range(4):
        y0, y1 = k * step, (k + 1) * step
        s0, s1 = max(0, y0 - edge), min(N, y1 + edge)
        a, b, t, on = graft.light(A[s0:s1]), graft.light(B[s0:s1]), T[s0:s1].astype(np.float32) / 255, S[s0:s1] > 127
        w = on.astype(np.float32)
        mine = lambda p: (p[:, 1] + s0 >= y0) & (p[:, 1] + s0 < y1) if len(p) else np.zeros(0, bool)
        p, o, n = moves(a, b, t, px)
        c = mine(p)
        at.append(p[c] + [0, s0]), off.append(o[c])
        tried += round(n * step / (s1 - s0))
        ob = None
        for d, out in ((a, fa), (b, fb)):
            ob, m, size, _ = freckles(d, w, px)
            if len(m):
                sure = t[np.clip(m[:, 1].round().astype(int), 0, len(t) - 1), np.clip(m[:, 0].round().astype(int), 0, N - 1)] > .8
                c = mine(m) & sure
                out.append(np.c_[m[c] + [0, s0], size[c]])
        rows += [{**r, "at": [r["at"][0], r["at"][1] + s0]} for r in gap_rows(b, ob, t, on, px) if y0 <= r["at"][1] + s0 < y1]
        c = slice(y0 - s0, y0 - s0 + step)
        skin = np.abs(b[c] - np.log((GREY / 255) ** 2.2)).max(2) >= .5
        same, any_, cm = same + (skin & on[c]).sum(), any_ + (skin | on[c]).sum(), cm + float((t[c] > .8).sum()) / px ** 2 / 100
        k_ = 4
        wide.append((cv2.resize(b[c], (N // k_, step // k_), interpolation=cv2.INTER_AREA), cv2.resize(t[c], (N // k_, step // k_), interpolation=cv2.INTER_AREA)))
    at, off = np.concatenate(at), np.concatenate(off)
    fa, fb = (np.concatenate(v) if v else np.zeros((0, 3)) for v in (fa, fb))
    far = np.hypot(*off.T) / px if len(off) else np.zeros(1)
    pa, sa, pb, sb = fa[:, :2], fa[:, 2], fb[:, :2], fb[:, 2]
    pr, dist = pairs(pa, sa, pb, sb, px)
    kept = np.zeros(len(pa), bool)
    kept[pr[:, 0]] = True
    share = lambda sel: round(float(kept[sel].mean()), 3) if sel.any() else None
    out = {"made_as": draft, "seed": q.read(q.JOBS, {}).get(draft, {}).get("seed"),
           "moved_mm": {"median": round(float(np.median(far)), 3), "95 %": round(float(np.percentile(far, 95)), 3), "worst": round(float(far.max()), 2), "windows_found_again": round(min(1, len(off) / max(tried, 1)), 3), "windows": tried},
           "freckles": {"in_the_start": len(pa), "kept": share(np.ones(len(pa), bool)), "kept_under_0.4_mm": share(sa < .4), "kept_0.4_to_0.8_mm": share((sa >= .4) & (sa < .8)), "kept_over_0.8_mm": share(sa >= .8),
                        "moved_mm": [round(float(np.percentile(dist, v)), 3) for v in (50, 95)] if len(dist) else None, "new_per_cm2": round((len(pb) - len(pr)) / max(cm, 1), 2), "per_cm2_in_the_start": round(len(pa) / max(cm, 1), 2)},
           "gaps": gaps(rows), "light_spread": {"start": about["light_wider_than_18_mm_spread"][1], "draft": spread(np.concatenate([v[0] for v in wide]), np.concatenate([v[1] for v in wide]), px / 4)},
           "sheet_kept": round(float(same / any_), 4)}
    if quiet:
        return out
    ix_f = PICTURES / person / "flat/index.json"
    ix = json.loads(ix_f.read_text()) if ix_f.exists() else {"drafts": {}}
    ix["drafts"][draft] = out
    ix_f.write_text(json.dumps(ix, indent=1))
    show = cv2.resize(B, (N // 2, N // 2), interpolation=cv2.INTER_AREA)
    for sel, p, col in ((kept, pa, (0, 200, 60)), (~kept, pa, (255, 0, 0)), (~np.isin(np.arange(len(pb)), pr[:, 1]), pb, (0, 120, 255))):
        for x, y in p[sel] / 2:
            cv2.circle(show, (round(float(x)), round(float(y))), max(3, round(.7 * px / 2)), col, 1, cv2.LINE_AA)
    Image.fromarray(show).save(f.with_name(f"{draft}_freckles.jpg"), quality=88)
    np.savez_compressed(f.with_name(f"{draft}_moved.npz"), at=at, off=off)
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- painting: one skin, her own freckles
PIG = np.float32([1.0, 1.455, 2.56])  # light lost to a unit of pigment, as in pigment.py


def streaks(f: np.ndarray, px: float) -> np.ndarray:
    """0 to 1: how much the fine structure runs one way. Skin seen at a flat angle and laid out again is drawn into streaks; real skin is not."""
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0), cv2.Sobel(f, cv2.CV_32F, 0, 1)
    G = lambda a: cv2.GaussianBlur(a, (0, 0), 2.5 * px)
    a, b, c = G(gx * gx), G(gy * gy), G(gx * gy)
    return np.sqrt((a - b) ** 2 + 4 * c * c) / np.maximum(a + b, 1e-9)


def beside(bad: np.ndarray, good: np.ndarray, px: float, side: float = 10, lap: float = 2.5) -> list[tuple[int, int, int, int]]:
    """For every tile that touches bad skin: where the nearest good skin of the same size lies. Everything in pixels of the picture given; `side` and `lap` in millimetres."""
    k = max(1, round(px / 1.2))  # the search runs on a small picture
    h, w = bad.shape
    small = lambda a: cv2.resize(a.astype(np.float32), (w // k, h // k), interpolation=cv2.INTER_AREA)
    q_, b, g = px / k, small(bad), small(good)
    n = max(3, round((side + lap) * q_))
    share = cv2.boxFilter(g, -1, (n, n), borderType=cv2.BORDER_CONSTANT)
    rings = [(r * np.cos(a), r * np.sin(a)) for r in np.arange(8, 95, 3.0) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False) + r]
    out, step, last = [], side * px, {}
    for iy in range(int(h / step) + 1):
        for ix in range(int(w / step) + 1):
            cx, cy = (ix + .5) * step, (iy + .5) * step
            x0, x1, y0, y1 = (int(max(v, 0) / k) for v in (cx - (side + lap) / 2 * px, cx + (side + lap) / 2 * px, cy - (side + lap) / 2 * px, cy + (side + lap) / 2 * px))
            if not b[y0: y1 + 1, x0: x1 + 1].any():
                continue
            best = None
            for want in (.995, .95, .85):
                for dx, dy in [o for o in (last.get((ix - 1, iy)), last.get((ix, iy - 1))) if o] + rings:  # the neighbour's step first: then the skin runs on without a join
                    u, v = int((cx + dx * px) / k), int((cy + dy * px) / k)
                    if 0 <= u < share.shape[1] and 0 <= v < share.shape[0] and share[v, u] >= want:
                        best = (dx, dy)
                        break
                if best:
                    break
            if best:
                last[ix, iy] = best
                out.append((round(cx), round(cy), round(best[0] * px), round(best[1] * px)))
    return out


def laid(a: np.ndarray, tiles: list, px: float, side: float = 10, lap: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
    """The tiles copied to where they are wanted, each fading into the next over `lap` millimetres."""
    h, w = a.shape[:2]
    out, sw = np.zeros(a.shape, np.float32), np.zeros((h, w), np.float32)
    r, f = round((side + lap) / 2 * px), lap * px
    e = np.clip((r - np.abs(np.arange(-r, r) + .5)) / f, 0, 1)
    e = (e * e * (3 - 2 * e)).astype(np.float32)
    win = e[:, None] * e[None]
    for cx, cy, dx, dy in tiles:
        y0, y1, x0, x1 = max(cy - r, 0, -dy), min(cy + r, h, h - dy), max(cx - r, 0, -dx), min(cx + r, w, w - dx)
        if y1 <= y0 or x1 <= x0:
            continue
        g = win[y0 - cy + r: y1 - cy + r, x0 - cx + r: x1 - cx + r]
        out[y0:y1, x0:x1] += a[y0 + dy: y1 + dy, x0 + dx: x1 + dx] * (g[..., None] if a.ndim == 3 else g)
        sw[y0:y1, x0:x1] += g
    np.maximum(sw, 1e-3, out=sw)
    for y in range(0, h, 512):
        out[y: y + 512] /= sw[y: y + 512, :, None] if a.ndim == 3 else sw[y: y + 512]
    return out, sw


def registered(B: np.ndarray, f: Path, px: float) -> np.ndarray:
    """The draft pushed back to where the start has things, smoothly."""
    m = np.load(f.with_name(f"{f.stem}_moved.npz"))
    if len(m["off"]) <= 12:
        return B
    g = np.linspace(0, N - 1, 65)
    gx, gy = np.meshgrid(g, g)
    r = RBFInterpolator(m["at"] / N, m["off"], smoothing=1e-2, kernel="thin_plate_spline", neighbors=60)(np.c_[gx.ravel(), gy.ravel()] / N).reshape(65, 65, 2).clip(-2 * px, 2 * px).astype(np.float32)
    X = cv2.resize(r[..., 0], (N, N), interpolation=cv2.INTER_CUBIC) + np.arange(N, dtype=np.float32)[None]
    Y = cv2.resize(r[..., 1], (N, N), interpolation=cv2.INTER_CUBIC) + np.arange(N, dtype=np.float32)[:, None]
    return cv2.remap(B, X, Y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def strips(margin: int, rows: int = 1024):
    """(first and last row to keep, first and last row to read)"""
    for y in range(0, N, rows):
        yield y, y + rows, max(0, y - margin), min(N, y + rows + margin)


def layers(im: np.ndarray, on: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A picture taken apart: fine skin without freckles, the freckles as they look (light lost in each colour), and their pigment."""
    skin, spots, own = np.zeros((N, N, 3), np.float16), np.zeros((N, N, 3), np.float16), np.zeros((N, N), np.float16)
    for y0, y1, s0, s1 in strips(round(12 * px), 512):
        d, w = graft.light(im[s0:s1]), on[s0:s1].astype(np.float32)
        o = freckles(d, w, px)[0]
        m = cv2.GaussianBlur(cv2.dilate((o > .02).astype(np.float32), np.ones((2 * round(.12 * px) + 1,) * 2, np.uint8)), (0, 0), .12 * px)  # the freckle and its soft rim
        free = w * (1 - m)
        bare = low(d, np.maximum(free, 1e-4), .8 * px)  # the skin as it would be without it
        lost = np.minimum(d - bare, 0) * m[..., None]
        s = d * (1 - m[..., None]) + bare * m[..., None]
        s -= low(s, w, 3 * px)
        s = .2 * np.tanh(s / .2)
        c = slice(y0 - s0, y1 - s0)
        skin[y0:y1], spots[y0:y1], own[y0:y1] = s[c], lost[c], o[c]
    return skin, spots, own


def paint(person: str, draft: str, to: str = "head") -> None:
    """One skin over the whole sheet: the fine skin of the draft, the broad colour of the projection, and every freckle of the projection back at its exact place, looking as it did. Where the projection has
    gaps, or where skin was drawn into streaks, the nearest good skin beside it is laid in, so that nothing the model made up (lids, brows, folds of an ear) gets onto the map."""
    at_, out = PICTURES / person / "flat/start", PICTURES / person / "flat"
    about = json.loads((at_ / "start.json").read_text())
    px, on = about["px_per_mm"], read(at_ / "sheet.png") > 127
    f = out / "drafts" / f"{draft}.png"
    if not f.with_name(f"{draft}_moved.npz").exists():
        check(person, draft)
    # small pictures for everything that is broad
    n, h_ = N // 2, px / 2
    small = lambda a_: cv2.resize(a_, (n, n), interpolation=cv2.INTER_AREA)
    t = small(read(at_ / "trust.png")).astype(np.float32) / 255
    on2 = small(on.astype(np.uint8) * 255) > 127
    lips = openings(on2, h_)[0]
    A = read(at_ / "flat.png")
    _, spots, own = layers(A, on, px)
    # broad colour: that of the projection without its freckles; what is still shade (neutral, 3 to 60 mm wide) is pressed down, tints stay
    a2 = graft.light(small(A)) - small(spots.astype(np.float32))
    w2 = on2.astype(np.float32)
    broad = low(a2, w2, 3 * h_)
    rg = (broad[..., 0] - broad[..., 1])
    red = lips * np.clip((rg - float(np.median(rg[(t > .8) & on2])) - .06) / .12, 0, 1)
    lips = cv2.GaussianBlur(cv2.dilate(red.astype(np.float32), np.ones((round(1.5 * h_),) * 2, np.uint8)), (0, 0), .6 * h_)  # the lips themselves and the line between them, not the skin around them
    # what a gap was filled with may glow from an ear's hollow: fill it once more, from good skin only
    sure = np.clip(cv2.GaussianBlur((t > .5).astype(np.float32), (0, 0), 2 * h_) * 2 - 1, 0, 1) * w2
    near = low(broad, np.maximum(sure, 1e-5), 9 * h_)
    broad = broad * sure[..., None] + near * (1 - sure[..., None])
    skin2 = np.maximum(w2 * (1 - lips), 1e-5)
    for wide, most in ((25, .045), (60, .06)):  # edges of patches and leftover shade; the second one neutral, so that pink cheeks stay
        band = broad - low(broad, skin2, wide * h_)
        if wide > 30:
            band = band.mean(2, keepdims=True)
        broad -= (band - most * np.tanh(band / most)) * (1 - lips)[..., None]
    del a2
    skin, _, hers = layers(registered(read(f), f, px), on, px)
    g = small(skin.astype(np.float32).mean(2))
    run, rough = streaks(cv2.GaussianBlur(g, (0, 0), max(.5, .08 * h_)), h_), np.sqrt(cv2.GaussianBlur(g * g, (0, 0), 3 * h_))
    face = float(np.median(rough[(t > .8) & on2]))
    gap = (t < .5) & on2 & (lips < .5)
    odd = on2 & (lips < .5) & ((run > STREAK) | (rough > 1.9 * face) | (rough < .45 * face))
    odd = cv2.morphologyEx(odd.astype(np.uint8), cv2.MORPH_OPEN, np.ones((round(1.5 * h_),) * 2, np.uint8)) > 0
    bad = gap | odd
    good = on2 & ~(cv2.dilate(bad.astype(np.uint8), np.ones((round(1.0 * h_),) * 2, np.uint8)) > 0) & (lips < .02)
    share = lambda v: round(float(v.sum() / on2.sum()), 3)
    print("gaps:", share(gap), " streaky or uneven besides:", share(odd & ~gap), " good:", share(good))
    tiles = beside(bad, good, h_)
    tiles = [tuple(2 * v for v in k) for k in tiles]
    large = cv2.morphologyEx(own.astype(np.float32), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(.45 * px) + 1,) * 2)) > .05  # a large freckle must not appear twice
    few = (1 - cv2.dilate(large.astype(np.float32), np.ones((round(.8 * px),) * 2, np.uint8))).astype(np.float16)
    big = lambda a_: cv2.resize(a_, (N, N), interpolation=cv2.INTER_LINEAR)
    soft = lambda m, grow, blur: np.clip(cv2.GaussianBlur(cv2.dilate(m.astype(np.float32), np.ones((max(1, round(grow * h_)),) * 2, np.uint8)), (0, 0), blur * h_) * 1.25 - .125, 0, 1)
    more, sw = laid(skin, tiles, px)
    z = big(soft(bad, .8, .5)) * (sw > .5)
    for y0, y1, _, _ in strips(0):
        skin[y0:y1] = skin[y0:y1] * (1 - z[y0:y1, :, None]) + more[y0:y1] * z[y0:y1, :, None]
    del more
    # coarse and smooth skin run into each other over some centimetres instead of ending at an edge
    g = small(skin.astype(np.float32).mean(2))
    rough = np.log(np.sqrt(cv2.GaussianBlur(g * g, (0, 0), 2.5 * h_)) + 2e-3)
    even = big(np.exp(np.clip(low(rough, w2, 18 * h_) - rough, -.7, .55)).astype(np.float32))
    for y0, y1, _, _ in strips(0):
        skin[y0:y1] *= even[y0:y1, :, None]
    del even
    z = big(soft(gap, .1, .3)) * (sw > .5)  # in streaky places the freckles of the projection stay
    dots, _ = laid((own * few).astype(np.float16), tiles, px)
    # freckles grow fewer with the distance from real ones, instead of ending at the edge of a tile
    k_, lab, _, mid = cv2.connectedComponentsWithStats((cv2.dilate(dots, np.ones((3, 3), np.uint8)) > .02).astype(np.uint8))
    far = distance_transform_edt(gap | ~on2) / h_
    at = np.clip((mid / 2).astype(int), 0, n - 1)
    stay = np.random.default_rng(1).random(k_) < np.exp(-far[at[:, 1], at[:, 0]] / 9)
    stay = stay[lab]
    dots *= stay
    more, _ = laid((spots * few[..., None]).astype(np.float16), tiles, px)
    for y0, y1, _, _ in strips(0):
        more[y0:y1] *= stay[y0:y1, :, None]
    del lab, stay
    for y0, y1, _, _ in strips(0):
        spots[y0:y1] = spots[y0:y1] * (1 - z[y0:y1, :, None]) + more[y0:y1] * z[y0:y1, :, None]
        own[y0:y1] = own[y0:y1] * (1 - z[y0:y1]) + dots[y0:y1] * z[y0:y1]
    del more, dots, sw
    lips, whole = big(lips), np.empty((N, N, 3), np.uint8)
    B = big(broad).astype(np.float16)
    for y0, y1, _, _ in strips(0):
        d = B[y0:y1].astype(np.float32) + skin[y0:y1] + spots[y0:y1]
        m = lips[y0:y1, :, None]
        whole[y0:y1] = graft.picture(d * (1 - m) + graft.light(A[y0:y1]) * m)
    whole[~on] = GREY
    del skin, spots, B, z, A
    im = Image.fromarray(whole)
    im.save(out / f"{to}.png", compress_level=3)
    im.resize((n, n), Image.LANCZOS).save(out / f"{to}_half.png")
    cv2.imwrite(str(out / f"{to}_pigment.png"), (own.astype(np.float32) / 1.2 * 65535).clip(0, 65535).astype(np.uint16))
    Image.fromarray(((bad & on2) * 255).astype(np.uint8)).save(out / f"{to}_laid_in.png")
    rows, T = [], cv2.resize(np.where(bad, 0, np.maximum(t, .6)).astype(np.float32), (N, N), interpolation=cv2.INTER_NEAREST)
    for y0, y1, s0, s1 in strips(round(9 * px)):
        rows += [{**r, "at": [r["at"][0], r["at"][1] + s0]} for r in gap_rows(graft.light(whole[s0:s1]), own[s0:s1].astype(np.float32), T[s0:s1], on[s0:s1], px) if y0 <= r["at"][1] + s0 < y1]
    ix_f = out / "index.json"
    ix = json.loads(ix_f.read_text()) if ix_f.exists() else {"drafts": {}}
    ix[to] = {"file": f"{person}/flat/{to}.png", "pigment": f"{person}/flat/{to}_pigment.png", "laid_in": f"{person}/flat/{to}_laid_in.png", "made_from": [about["flat"], draft], "laid_in_share": share(bad), "gaps_share": share(gap), "px_per_mm": px,
              "about": "Same layout as the projection. Fine skin from the draft, broad colour (wider than 3 mm) from the projection, freckles from the projection at their exact places and in their own colour. Where the projection had gaps or streaks (white in laid_in), skin and small freckles from right beside. "
                       "pigment: 16 bit, 65535 is a density of 1.2, light lost per unit 1.0 red, 1.455 green, 2.56 blue; the same freckles as in the picture.",
              "gaps": gaps(rows)}
    ix_f.write_text(json.dumps(ix, indent=1))
    print(json.dumps({k: v for k, v in ix[to]["gaps"].items() if not isinstance(v, (list, dict))}, indent=1))


def main() -> None:
    cv2.setNumThreads(2)
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    rest = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or a[i - 1] not in opt)]
    what, person = rest[:2]
    if what == "prepare":
        prepare(person, *rest[2:5], opt.get("--mm"), float(opt.get("--even", 1)), float(opt.get("--calm", .7)))
    elif what == "draw":
        draw(person, [int(s) for s in opt.get("--seeds", "0,1").split(",")], int(opt.get("--priority", 0)))
    elif what == "words":
        print(words(person))
    else:
        for d in rest[2:]:
            {"check": check, "paint": paint}[what](person, d)


if __name__ == "__main__":
    main()
