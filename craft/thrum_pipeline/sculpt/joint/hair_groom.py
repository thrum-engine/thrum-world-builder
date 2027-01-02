"""Her hair from the roots up, in the order one thinks of it:

  1 the hairline on the bald scalp          as it grows on her head (hair_scalp.py)
  2 the roots                               evenly all over it, closer where no other hair comes over them, and toward the hairline ever fewer, finer and shorter ones
  3 the cut                                 how long each hair is, by the line of the cut in her pictures
  4 the nature of a strand                  its curl, how hairs gather, how fine and how unruly they are
  5 the comb                                a few broad strokes (hair_brush.py)

Her pictures give what makes it hers: the length, how full it is (hair_outline.py), how large her curls are and how much they swing, and the colour. They are not copied strand by strand. Everything else is
the recipe below, a handful of numbers with a check each. A person's own are kept in workspace/studies/hair/<id>/recipe.json and go before these.

  python -m thrum_pipeline.sculpt.joint.hair_groom ciara-new-v1             grow it, put it on the page, read its colour
  python -m thrum_pipeline.sculpt.joint.hair_groom ciara-new-v1 --colour    only the colour, in the light as it is now
  python -m thrum_pipeline.sculpt.joint.hair_groom ciara-new-v1 --check     what came out beside her pictures; fails where it is off

It is written as own.bin (hair_traced.write), which web/lab/hair/strands.js draws.
"""

from __future__ import annotations

import argparse
import base64
import json
import pickle
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import film
from . import hair_brush as brush
from . import hair_hang as hang
from . import hair_outline as outline
from . import hair_sides as hs
from . import hair_traced as h
from .hair_outline import LO, ease, unit
from .onto_cast import project

ALONG, STEP = 129, 2.5  # points of a hair while it is made, and mm from one to the next while it is combed
BACK = tuple(round(mm / STEP) for mm in (40, 80, 160))  # steps in which a hair has to have come half as far
RECIPE = {
    "comb": {"parting": -14.0, "leans": 8.0, "waver": 1.6, "crown": 8.0, "away": -0.2},  # see hair_brush.combed. Below 0 her hair falls over temple and ear; at 0.5 it is swept back and bares them
    "cut": {"layers": 0.30, "ends": 0.20},  # how much shorter the shortest section is than the line of the cut, and a hair than its section
    "hairline": {"deep": 11.0, "few": 0.2, "short": 0.6},  # mm over which hair begins; share of the hairs that grow at its very edge, and how many of these are short and fine
    "density": {"roots": 90, "more": 14000},  # hairs drawn on a square centimetre of scalp; how many more at most where nothing comes over them
    "curl": {"coil": 1.25, "starts": (45.0, 160.0), "alike": 0.8, "twist": 0.6},  # how round a wave is, over which mm from the root it begins, how much neighbours wave together, how far a section turns about itself
    "section": {"flat": 0.22, "wisps": 26, "wisp": 1.9, "gathers": (50.0, 150.0), "tip": 0.7},  # hair that was curled as one: how flat, of how many wisps, how wide these are, where it comes together, how much of its width is left at the end
    "texture": {"frizz": 0.10, "astray": 0.025, "fly": 0.012, "loose": 0.12, "out": (4.0, 22.0)},  # mm a hair strays by itself; shares of hairs that keep to no section, that fly, and of wisps that hang loose, and how far these stand off
    "light": {"sun": 0.8, "room": 1.0, "white": 0.05, "uneven": (0.10, 0.09, 0.10)},  # of the lamp and the room as they shine on her skin; what a hair sends back white from its outside; doublings by which light and dark change along a hair, from hair to hair, from section to section
}
LIMITS = {"outline": 7.0, "roots": 70, "short": 0.02, "swing": 5.0, "colour": 0.12}  # mm beside the pictures in the middle of all places, to the cm2, share of hairs that end before the line of the cut, degrees, doublings


def recipe(character: str, seen: dict) -> dict:
    """The numbers her hair is made by: these, her own, and for the curl what her pictures show."""
    own = h.ROOT / "workspace/studies/hair" / character / "recipe.json"
    hers = json.loads(own.read_text()) if own.is_file() else {}
    out = {k: {**v, **hers.get(k, {})} for k, v in RECIPE.items()}
    # A picture also tells single hairs that cross for a swing: with none asked for, our page still shows eight degrees.
    swing = [None if m is None else float(np.sqrt(max(m * m - 64, 0))) for m in seen["swing"]]
    known = [s for s in swing if s is not None] or [0.0]
    swing = [known[0] if s is None else s for s in swing]
    size = lambda k, usual: float(np.median([w for w in seen[k][1:] if w] or [usual]))
    wave, section = size("wave", 70.0), size("section", 16.0)
    # About as many as a curling iron makes of a head. Of more there are so many layers that they run through one another, and of none of them more than a sliver is seen.
    out["curl"] = {"swing": [(110, 0.35 * swing[0]), (0, swing[0]), (-120, swing[1]), (-240, swing[2])], "length": 1.12 * wave, **out["curl"]}
    out["section"] = {"wide": section, "many": int(np.clip(90 * (16 / section) ** 2, 50, 420)), **out["section"]}
    return out


# ------------------------------------------------------------------ 1 and 2: scalp and roots


def scalp(v: h.View, surface: np.ndarray, grows: np.ndarray, rng: np.random.Generator, many: int = 400000) -> SimpleNamespace:
    """Points all over the skin that hair grows on, as close as it grows there, and the way out of it."""
    x, quads = v.flesh
    c = (x[quads] - v.middle) * 1000
    c = c[(cKDTree(surface).query(c.mean(1))[0] < 9) & (c.mean(1)[:, 1] > -90)]
    n = np.cross(c[:, 2] - c[:, 0], c[:, 3] - c[:, 1])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = unit(n) * np.sign(np.median((unit(n) * unit(c.mean(1) - [0, 10, -15])).sum(1)))
    k = rng.choice(len(c), many, p=area / area.sum())
    a, b = rng.random((2, many, 1))
    p = (1 - a) * (1 - b) * c[k, 0] + a * (1 - b) * c[k, 1] + a * b * c[k, 2] + (1 - a) * b * c[k, 3]
    d, j = cKDTree(surface).query(p, 3)
    w = 1 / (d + 0.3)
    thick = (grows[j].astype(float) * w).sum(1) / w.sum(1) / 255
    keep = rng.random(many) < ease(0.25, 0.7, thick)
    edge = cKDTree(p[thick < 0.45]).query(p[keep])[0] if (thick < 0.45).any() else np.full(keep.sum(), 1e3)  # mm from where no hair grows
    return SimpleNamespace(p=p[keep].astype(np.float32), n=n[k[keep]].astype(np.float32), edge=edge.astype(np.float32), cm2=area.sum() * keep.mean() / 100)


def spread(p: np.ndarray, many: int, rng: np.random.Generator) -> np.ndarray:
    """That many of the points, each as far from the next as so many can be."""
    order, lo, hi, got = rng.permutation(len(p)), 0.1, 40.0, np.zeros(0, int)
    for _ in range(11):
        r = (lo * hi) ** 0.5
        key = (np.floor(p[order] / (r / 3**0.5)).astype(np.int64) * np.array([73856093, 19349663, 83492791])).sum(1)
        first = np.sort(np.unique(key, return_index=True)[1])
        near, close = p[order[first]], np.zeros(len(first), bool)
        pairs = cKDTree(near).query_pairs(r, output_type="ndarray")
        for a, b in pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]:
            if not close[a]:
                close[b] = True
        got = order[first[~close]]
        lo, hi = (r, hi) if len(got) > many else (lo, r)
    return np.r_[got, rng.choice(len(p), many - len(got))] if len(got) < many else got[:many]


def hairline(r: np.ndarray, edge: np.ndarray, line: dict, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nowhere does a head of hair begin with all its hair at once. Toward its edge (`edge`: mm from there, for every place that roots `r` are numbers of) fewer and fewer grow, and more and more of them are
    short and lie as they like. Returns the roots that stay, which of them are such short ones, and which set out finer."""
    r = r[rng.random(len(r)) < line["few"] + (1 - line["few"]) * ease(0, line["deep"], edge[r])]
    begins = lambda deep: 1 - ease(0, deep, edge[r])
    return r, rng.random(len(r)) < line["short"] * begins(0.8 * line["deep"]), rng.random(len(r)) < begins(line["deep"])


# ------------------------------------------------------------------ 3: as long as the cut lets it


def resampled(p: np.ndarray) -> tuple[np.ndarray, float]:
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, s[-1], ALONG)
    return np.stack([np.interp(u, s, p[:, k]) for k in range(3)], 1).astype(np.float32), float(s[-1])


def ways(F: brush.Brushed, root: np.ndarray, out_of: np.ndarray, rng: np.random.Generator, most: float = 660.0) -> tuple[np.ndarray, np.ndarray, float]:
    """From each root out of the skin and on the way it was combed to the line of the cut. Also how long each is, and the share that did not get there."""
    n, steps = len(root), int(most / STEP)
    x = root + out_of * 0.2
    went, count, go = np.zeros((steps + 1, n, 3), np.float32), np.zeros(n, int), np.ones(n, bool)
    went[0], so_far, until = x, np.zeros(n), rng.uniform(0, 9, n)
    before = unit(0.45 * out_of + unit(F.at(x + out_of * 2)[:, 3:6]))  # a comb lays hair down right at the root
    for k in range(steps):
        i = np.flatnonzero(go)
        if not len(i):
            break
        a = F.at(x[i])
        S, B, end, outer, skin = a[:, 0], a[:, 1], a[:, 12], unit(a[:, 6:9]), unit(a[:, 9:12])
        t = unit(unit(a[:, 3:6]) + before[i] * (0.9 * (1 - ease(0, 26, so_far[i])) + 0.3)[:, None])
        stay = ease(1.5, -2, S) * (end > 12)  # under the outside, off the skin
        t = unit(t - outer * ((np.maximum((t * outer).sum(1), 0) + 0.35) * stay)[:, None])
        t = unit(t - skin * (np.minimum((t * skin).sum(1), 0) * ease(5, 1, B))[:, None])
        y = x[i] + STEP * t
        b, floor = F.at(y), np.minimum(0.3 + 0.06 * so_far[i], 1.3)
        low = b[:, 1] < floor
        y[low] += np.minimum(floor[low] - b[low, 1], 3)[:, None] * unit(b[low, 9:12])
        far = np.linalg.norm(y - x[i], axis=1)
        stop = ((b[:, 12] < until[i]) & (so_far[i] > 60)) | (far < 0.2 * STEP) | (b[:, 0] < -9)
        before[i], x[i], so_far[i], went[k + 1, i], count[i] = unit(y - x[i]), y, so_far[i] + far, y, k + 1
        # Where the combing leads round and round, as it may below the last of her hair, a whole section went on to its full length in one place and lay there as a ball.
        for back in (b for b in BACK if b <= k + 1):
            round_ = ~stop & (np.linalg.norm(y - went[k + 1 - back, i], axis=1) < 0.5 * back * STEP)
            count[i[round_]] = k + 1 - back
            stop |= round_
        go[i[stop]] = False
    P, long = np.zeros((n, ALONG, 3), np.float32), np.zeros(n)
    for q in range(n):
        P[q], long[q] = resampled(went[: max(3, count[q] + 1), q])
    return P, long, float((F.at(P[:, -1])[:, 12] > 16).mean())


def along(P: np.ndarray, long: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Points of these lines at so many mm from their roots."""
    k = np.clip(s / long[:, None], 0, 1) * (P.shape[1] - 1)
    i = np.minimum(k.astype(int), P.shape[1] - 2)
    f, j = (k - i)[..., None].astype(np.float32), np.arange(len(P))[:, None]
    return P[j, i] * (1 - f) + P[j, i + 1] * f


# ------------------------------------------------------------------ 4: what a strand is like


def framed(x: np.ndarray, F: brush.Brushed) -> tuple[np.ndarray, np.ndarray]:
    """At each point of these lines: to the side, and outward."""
    soft = lambda a, s: np.stack([gaussian_filter1d(a[..., k], s, axis=1, mode="nearest") for k in range(3)], -1)
    n = unit(soft(unit(F.at(x.reshape(-1, 3))[:, 6:9]).reshape(x.shape), 5))
    t = unit(np.gradient(soft(x, 2.5), axis=1))
    n = unit(n - t * (n * t).sum(-1, keepdims=True))
    return np.cross(t, n), n


def off_the_skin(x: np.ndarray, F: brush.Brushed, gap: float = 0.35) -> np.ndarray:
    for _ in range(2):
        b = F.at(x.reshape(-1, 3))
        s = np.arange(x.shape[1])[None] / 8.0
        need = np.clip(np.minimum(gap + 0.9 * np.minimum(s, 1), 1.25) - b[:, 1].reshape(x.shape[:2]), 0, 14) * (s > 0.15)
        x = x + unit(b[:, 9:12]).reshape(x.shape) * gaussian_filter1d(need, 1.0, axis=1)[..., None]
    return x.astype(np.float32)


def filled(x: np.ndarray, F: brush.Brushed, long: np.ndarray, hair: float = 0.1, cover: float = 1.0, near: float = 1.5, middle=(0, 10, -15)) -> np.ndarray:
    """Hair on a head lies where one sees it, and under it there may be air. Where too few hairs reach the outside to close it, those beneath rise until they do; none goes beyond it."""
    many, lo, bins = 3000, -6.0, 42
    k = np.arange(many) + 0.5
    a, b = np.arccos(1 - 2 * k / many), np.pi * (1 + 5**0.5) * k
    D = np.c_[np.cos(b) * np.sin(a), np.cos(a), np.sin(b) * np.sin(a)]
    tree = cKDTree(D)
    kin = tree.query(D, 9)[1]
    for _ in range(2):
        some = x[::2, 2::3]
        q = F.at(some.reshape(-1, 3))
        out = some.reshape(-1, 3) + unit(q[:, 6:9]) * q[:, :1] - middle
        r = np.linalg.norm(out, axis=1)
        ok = (q[:, 2] < 95) & (out[:, 1] > -45) & (q[:, 0] < lo + bins) & (q[:, 0] > lo)
        seg = np.repeat(long[::2], some.shape[1])[ok] / (ALONG - 1) * 3 * 2 * hair / (4 * np.pi * r[ok] ** 2 / many)
        much = np.zeros((many, bins))
        np.add.at(much, (tree.query(out[ok] / r[ok, None])[1], (q[ok, 0] - lo).astype(int)), seg)
        much = np.cumsum(much[kin].mean(1), 1)
        deep = lo + 1 + (much < np.minimum(cover, 0.6 * much[:, -1])[:, None]).sum(1)
        deep = np.clip(np.where(much[:, -1] < 0.15, near, deep)[kin].mean(1), near, 30)
        y = x[:, 1:].reshape(-1, 3)
        q = F.at(y)
        S, n = q[:, 0], unit(q[:, 6:9])
        out = y + n * S[:, None] - middle
        d, j = tree.query(unit(out), 4)
        d = 1 / (d + 0.01)
        d = (deep[j] * d).sum(1) / d.sum(1)
        root = (np.arange(1, ALONG)[None] / (ALONG - 1) * long[:, None]).ravel()
        up = (d - near) * np.clip(S / d, 0, 1) * ease(18, 5, S - d) * ease(4, 26, root) * ease(90, 55, q[:, 2]) * ease(-50, -10, out[:, 1])
        x[:, 1:] = (y + n * up[:, None]).reshape(x[:, 1:].shape)
    return x


def grown(R: dict, f: dict, v: h.View, surface: np.ndarray, grows: np.ndarray, seed: int = 1, say=print) -> SimpleNamespace:
    """Every hair of her head, all over from root to tip."""
    rng, t0 = np.random.default_rng(seed), time.time()
    sc = scalp(v, surface, grows, rng)
    some = slice(None, None, max(1, len(sc.p) // 60000))
    came = brush.come(f, sc.p[some], sc.n[some])
    f = brush.brushed(f, sc.p[some], came, say)
    F = brush.Brushed(f)
    bare = np.flatnonzero(rng.random(len(sc.p)) < ease(34, 8, came[cKDTree(sc.p[some]).query(sc.p, 4)[1]].mean(1)))
    hairs, wisps, sections = int(R["density"]["roots"] * sc.cm2), R["section"]["many"] * R["section"]["wisps"], R["section"]["many"]
    r = np.r_[spread(sc.p, hairs, rng), bare[spread(sc.p[bare], min(R["density"]["more"], len(bare) // 2), rng)]]
    r, baby, fine_ = hairline(r, sc.edge, R["hairline"], rng)
    (hp, hn), (wp, wn), (lp, ln) = ((sc.p[k], sc.n[k]) for k in (r, spread(sc.p, wisps, rng), spread(sc.p, sections, rng)))
    # A wisp belongs to the nearest section that is combed the same way, and a hair to the nearest such wisp.
    like = lambda p, n: np.c_[p, 13 * unit(F.at(p + n * 3)[:, 3:6])]
    of_section, of_wisp = cKDTree(like(lp, ln)).query(like(wp, wn))[1], cKDTree(like(wp, wn)).query(like(hp, hn))[1]
    (L, Ll, short), (W, Wl, _) = ways(F, lp, ln, rng), ways(F, wp, wn, rng)
    deep = ease(2, 16, F.at(L[:, int(ALONG * 0.55)])[:, 0])
    many, u = len(hp), np.linspace(0, 1, ALONG)[None].astype(np.float32)
    say(f"[groom] {len(hp)} roots on {sc.cm2:.0f} cm2 of scalp, {wisps} wisps in {sections} sections; to the line of the cut {np.percentile(Ll, [5, 50, 95]).round().tolist()} mm", flush=True)
    cut, curl, sec, tex = R["cut"], R["curl"], R["section"], R["texture"]
    Lc = Ll * (1 - rng.beta(1.1, 2.6, sections) * cut["layers"])
    s = u * Lc[:, None]
    L = along(L, Ll, s)
    weave = 2.5 * np.sin(2 * np.pi * s / rng.uniform(110, 240, (sections, 1)) + rng.uniform(0, 6.3, (sections, 1))) * ease(60, 150, s)
    L = L + framed(L, F)[1] * weave[..., None]  # they go over and under each other
    side, outward = framed(L, F)
    field = ndimage.gaussian_filter(rng.normal(size=(20, 24, 20)), 0.9)
    there = lambda x, size: (field / field.std())[tuple(np.moveaxis(np.clip(((x - LO) / size).astype(int), 0, np.array(field.shape) - 1), -1, 0))]
    wave = curl["length"] * rng.uniform(0.8, 1.25, (sections, 1)) * (1.06 - 0.22 * ease(120, 420, s))
    begins = there(L[:, ALONG // 2], 32.0) * 2.6 * curl["alike"] + rng.uniform(-np.pi, np.pi, sections) * (1 - curl["alike"])
    phase = np.cumsum(2 * np.pi / wave * (Lc[:, None] / (ALONG - 1)), 1) + begins[:, None]
    heights, swing = np.array(curl["swing"], float).T
    size = np.tan(np.radians(np.minimum(np.interp(-L[..., 1], -heights, swing) * 2**0.5, 55))) * wave / (2 * np.pi) * ease(*curl["starts"], s) * rng.uniform(0.5, 1.5, (sections, 1))
    hand = np.sign(there(L[:, ALONG // 3] + 40, 22.0) + 0.6 * rng.normal(size=sections))[:, None]
    turn = rng.uniform(-1.3, 1.3, (sections, 1)) * ease(0.15, 1, u) * np.pi * curl["twist"] * 0.6 + 0.35 * np.sin(phase + 1.2) * ease(*curl["starts"], s)
    width = sec["wide"] * rng.uniform(0.6, 1.5, (sections, 1)) * (1 - (1 - sec["tip"]) * ease(0.45, 1, u))
    a = rng.uniform(0, 2 * np.pi, wisps)
    wx, wy = np.sqrt(rng.random(wisps)) * (np.cos(a), np.sin(a))
    w_late, w_size, w_cut = rng.normal(0, 0.10, wisps), rng.normal(1, 0.06, wisps), 1 - rng.random(wisps) * cut["ends"] * 0.5
    loose = rng.random(wisps) < tex["loose"]
    w_off = np.where(loose & (deep[of_section] < 0.3), rng.uniform(*tex["out"], wisps), 0)
    of = of_section[of_wisp]
    free = rng.random(many) < tex["astray"]
    strays = tex["frizz"] * rng.gamma(1.5, 0.7, (many, 1)) * np.where(free, 2.2, 1)[:, None]
    long = Lc[of] * w_cut[of_wisp] * np.clip(1 - rng.beta(1.2, 3.2, many) * cut["ends"], 0.3, 1)
    long = np.where(baby, np.minimum(long, 9 + rng.gamma(2.2, 11, many) + 2 * sc.edge[r]), long)
    leans = np.where(baby, rng.normal(0, 0.3, many), 0)
    beside, angle, fine = hp - wp[of_wisp], rng.uniform(0, 2 * np.pi, (many, 1)), sec["wisp"] * rng.rayleigh(1.0, (many, 1))
    x = np.zeros((many, ALONG, 3), np.float32)
    for q in np.array_split(np.arange(many), 12):
        l, w, mm = of[q], of_wisp[q], u * long[q][:, None]
        slow = lambda lo, hi: np.sin(2 * np.pi * mm / rng.uniform(lo, hi, (len(q), 1)) + rng.uniform(0, 6.3, (len(q), 1)))
        take = lambda b: along(b[l][..., None] if b.ndim == 2 else b[l], Lc[l], mm)[..., 0 if b.ndim == 2 else slice(None)]
        gathers = ease(*sec["gathers"], mm) * np.where(free[q], 0.3, 1)[:, None]
        c, n = np.cos(take(turn)), np.sin(take(turn))
        p = take(phase) + (w_late[w] + np.where(free[q], rng.normal(0, 0.9, len(q)), rng.normal(0, 0.08, len(q))))[:, None] * ease(40, 200, mm)
        high = take(size) * (w_size[w] * np.where(free[q], rng.uniform(0.3, 1.1, len(q)), rng.normal(1, 0.05, len(q))))[:, None]
        wide, thin, close = take(width) * np.where(loose[w], 1.3, 1)[:, None], np.where(loose[w], 1.3, 1)[:, None], 1 - 0.55 * ease(0.5, 1, u)
        by = (wx[w][:, None] * c - wy[w][:, None] * n) * wide + fine[q] * np.cos(angle[q]) * close + high * thin * np.cos(p) + strays[q] * (0.5 + u) * (0.15 * slow(14, 30) + 2.6 * slow(55, 140))
        off = (wx[w][:, None] * n + wy[w][:, None] * c) * wide / thin * sec["flat"] + fine[q] * np.sin(angle[q]) * close * 0.7 + high * curl["coil"] * hand[l] * np.sin(p) + strays[q] * (0.5 + u) * (0.15 * slow(14, 30) + 2.2 * slow(60, 150)) + w_off[w][:, None] * ease(0.2, 0.8, u)
        sd, no = take(side), take(outward)
        together = take(L) + sd * by[..., None] + no * off[..., None]
        apart = along(W[w], Wl[w], mm) + beside[q][:, None] * (1 - 0.5 * ease(60, 160, mm))[..., None] + sd * (strays[q] * (0.4 + ease(0, 60, mm)) * slow(50, 120) + leans[q][:, None] * mm)[..., None] + no * (strays[q] * 1.6 * ease(0, 50, mm) * (1 + slow(60, 140)))[..., None]
        x[q] = apart * (1 - gathers[..., None]) + together * gathers[..., None]
    fly = (rng.random(many) < tex["fly"]) & (deep[of] < 0.45)
    k = np.flatnonzero(fly)
    if len(k):
        sd, no = framed(x[k], F)
        mm, far = u * long[k][:, None], rng.gamma(1.6, 3.2, (len(k), 1)) * ease(0.08, 0.8, u)
        slow = lambda: np.sin(2 * np.pi * mm / rng.uniform(42, 90, (len(k), 1)) + rng.uniform(0, 6.3, (len(k), 1)))
        x[k] += no * (far * (0.9 + 0.5 * slow()))[..., None] + sd * (far * 0.7 * slow())[..., None]
    x = off_the_skin(np.where(baby[:, None, None], x, filled(x, F, long)), F)
    x[baby, 1:] = gaussian_filter1d(x[baby], 5, axis=1, mode="nearest")[:, 1:]  # the skin pushed them off in steps
    q = F.at(x[:, 8:70:3].reshape(-1, 3))
    face = ((q[:, 1] < 5) & (q[:, 2] > 7)).reshape(many, -1) & (x[:, 8:70:3, 1] > -75) & (x[:, 8:70:3, 2] > 35)
    keep = face.sum(1) < 2  # none lies on her face
    x[:, 0] = hp + hn * 0.15
    say(f"[groom] grown in {time.time() - t0:.0f} s; {int((~keep).sum())} lay on her face", flush=True)
    return SimpleNamespace(x=x[keep], long=long[keep], of=of[keep], wisp=of_wisp[keep], fly=fly[keep], fine=fine_[keep], baby=baby[keep], section=L, section_long=Lc, wisps=W, wisps_long=Wl, wisp_of=of_section, density=len(hp) / sc.cm2, short=short, f=f)


# ------------------------------------------------------------------ onto the page


def pieces(x: np.ndarray, long: np.ndarray, most: float = 110.0) -> tuple[np.ndarray, ...]:
    """The page draws hairs of 25 points. Long ones are so many pieces, end to end. Also of which hair each is, the how manieth, and how many it has."""
    c = np.ceil(long / most).astype(int)
    a = np.repeat(np.arange(len(x)), c)
    nth = np.arange(len(a)) - np.repeat(np.cumsum(c) - c, c)
    u = (nth[:, None] + np.linspace(0, 1, h.POINTS)[None]) / c[a][:, None]
    return along(x[a], np.ones(len(a)), u), a, nth, c[a]


def uneven(R: dict, section: np.ndarray, hair: np.ndarray, nth: np.ndarray, of: np.ndarray, long: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light and dark along each piece in doublings: that of its hair, of its section, and what one hair is lighter than the next."""

    def slow(many: int, far: float) -> np.ndarray:
        e = gaussian_filter1d(rng.normal(size=(many, 64)), far, axis=1)
        return e / e.std()

    own, theirs, one, (a, b, c) = slow(len(long), 5), slow(section.max() + 1, 7), rng.normal(size=len(long)), R["light"]["uneven"]
    at = (nth[:, None] + np.linspace(0, 1, h.FINE)[None]) / of[:, None] * long[hair][:, None] / 620 * 63
    i = np.minimum(at.astype(int), 62)
    w = at - i
    get = lambda e, r: e[r[:, None], i] * (1 - w) + e[r[:, None], i + 1] * w
    return (a * get(own, hair) + b * one[hair][:, None] + c * get(theirs, section[hair])).astype(np.float32)


def linear(im: np.ndarray) -> np.ndarray:
    return film.scene(film.linear(np.arange(256)))[im].astype(np.float32)


def inner(m: np.ndarray, mm: float, by: float) -> np.ndarray:
    return cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(by / mm) + 1,) * 2)).astype(np.float32)


def swallows(page, v: h.View, x: np.ndarray, front: np.ndarray, mass: np.ndarray, light: dict) -> list[float]:
    """How much of each colour her hair keeps, so that in this light it is as light and as red as in the casting picture. Its strands are not those of the picture, so only the middle of all of it is compared."""
    told = [np.frombuffer(base64.b64decode(t), "<f2").reshape(4096, 8, h.POINTS, 4).transpose(1, 0, 2, 3).reshape(-1, 4).astype(float) for t in page.page.evaluate(h.ASK, [8, list(h.DARK), h.LIT])]
    n = min(len(x), 4096 * 8)
    told = [b[: n * h.POINTS] for b in told]
    uv, _ = project(x[:n].reshape(-1, 3) / 1000 + v.middle, v.cam, v.high)
    ok = (told[0][:, 3] > 0.5) & np.repeat(front[:n], h.POINTS) & (h.sampled(inner(mass, v.mm, 3.0), uv) > 0.5)
    seen = h.blur(v.own, 0.25 / v.mm)
    want = [float(np.median(np.log(np.maximum(h.sampled(seen[..., c], uv[ok]), 1e-4)))) for c in range(3)]
    D, room, white, steps, out = np.stack([b[ok, :3] for b in told[:6]]), told[6][ok, :3], told[7][ok, :3], np.log(h.DARK), []
    for c in range(3):
        lo, hi = steps[0], steps[-1]
        for _ in range(30):
            s = (lo + hi) / 2
            q = np.clip(np.interp(s, steps, np.arange(len(steps))), 0, len(steps) - 1.001)
            k, f = int(q), q - int(q)
            made = light["sun"] * (D[k][:, c] * (1 - f) + D[k + 1][:, c] * f) + light["room"] * room[:, c] * np.exp(-5.888 * np.exp(s / 2)) + light["white"] * white[:, c]
            lo, hi = (s, hi) if np.median(np.log(np.maximum(made, 1e-4))) > want[c] else (lo, s)
        out.append(round(float(np.exp((lo + hi) / 2)), 4))
    return out


def dressed(character: str, a: SimpleNamespace, g: SimpleNamespace, M: dict, f: dict, R: dict) -> dict:
    """The grown hairs bound to the locks that carry them, in the colour of her pictures. Returns what there is to check."""
    from .settle_face import Face

    v, mass, name, lamp = a.v, a.mass, a.picture.stem, a.book[a.picture.stem]["lamp"]
    rng = np.random.default_rng(1)
    x, hair, nth, of = pieces(g.x, g.long)
    n = len(x)
    kind = ((rng.random(len(g.x)) < 0.25)[hair] + 2 * g.fly[hair] + 4 * (nth == of - 1) + 8 * (nth == 0) + 16 * (g.baby[hair] | (g.long < 70)[hair] | (nth == 0) & g.fine[hair])).astype(np.uint8)
    tone, order = uneven(R, g.of, hair, nth, of, g.long, rng) + 0.25 * g.baby[hair][:, None].astype(np.float32), rng.permutation(n)  # any first part of them is a fair sample
    x, kind, tone = x[order].astype(float), kind[order], tone[order]
    hangs = hang.made(g, a.body[0], R["curl"]["length"], a.body[1])
    hold = hang.hold(hangs, hair[order], nth[order], of[order], g.long, h.POINTS)
    p, turn = h.frames(hangs.locks, hangs.side, hold)
    hang.write(a.out, hangs, character)
    parts = {"hangs": True, "grown": len(g.x), "beside": np.einsum("nkij,nkj->nki", turn, x - p), "tone": tone, "hold": hold, "kind": kind, "grows": h.growing(v, a.surface, a.grows)}
    h.write(a.out, a.picture, parts)
    # Each hair takes its colour where a picture looks straight at it.
    some, K = x[:, ::4], x[:, ::4].shape[1]
    q = some.reshape(-1, 3)
    nn, S = brush.taken(f["n"], q).reshape(n, K, 3), brush.taken(f["S"], q).reshape(n, K)
    views = {k: M[k]["plain"] for k in M if k not in ("above", "front")}
    uv, sees = {}, {}
    for k, w in views.items():
        uv[k] = project(q / 1000 + v.middle, w.cam, w.high)[0].reshape(n, K, 2)
        inside = ((uv[k] > 2) & (uv[k] < [w.wide - 2, w.high - 2])).all(-1)
        sees[k] = (np.clip(nn @ np.asarray(w.cam["back"], float) - 0.1, 0, None) ** 2 * inside * np.exp(-np.maximum(S, 0) / 12) * (4 if k == "master" else 1)).astype(np.float32)
    much = np.maximum(sum(sees.values()), 1e-6)
    Face.extra = "&only=skin,eyes,hair&fine=1"
    page, told, shown = Face(character, None, "targets", 1215, name), {}, {}
    try:
        page.page.evaluate(h.ALL)
        page.draw(name, lamp, 2.0)
        front = (sees["master"].mean(1) > 0.5 * much.mean(1)) & (sees["master"].mean(1) > 0.05) & (S.mean(1) < 5) & ((kind & 2) == 0)
        light = R["light"]
        look = {"absorbs": swallows(page, v, x, front, mass, light), "sun": light["sun"], "parts": [light["room"], light["white"], 0.0, 1.0], "stray": h.STRAY, "follows": h.coloured(page, v, x, np.where(front, 1, 0), mass)[0]["follows"], "common": [0, 0, 0]}
        put = lambda dye: page.page.evaluate(h.DYES, [base64.b64encode(h.bytes_of(dye)).decode(), look])
        whole = lambda im, m, mm: np.median(np.log2(np.maximum(np.dstack([h.blur(im[..., c] * m, 2 / mm) for c in range(3)])[m > 0.5] / np.maximum(h.blur(m, 2 / mm)[m > 0.5], 0.05)[:, None], 1e-5)), axis=0)
        tint = np.zeros(3)
        if "front" in M:  # every redraw is a little off in colour, and the same way all over
            two = []
            for w in (M["master"]["plain"], M["front"]["plain"]):
                m = w.ink.copy()
                m[w.chin :] = False
                two.append(whole(linear(w.im), inner(m, w.mm, 2.5), w.mm))
            tint = two[0] - two[1]
        dye = np.zeros((n, K, 3), np.float32)
        for turn in range(5):
            put(dye)
            more = np.zeros_like(dye)
            for view, w in views.items():
                ours = page.draw(name, lamp, 0.2)[1].astype(np.uint8) if view == "master" else hs.shown(page.page, view, w, name, lamp, v)
                shown[view] = ours = cv2.resize(ours, (w.wide, w.high), interpolation=cv2.INTER_AREA)
                m = inner(w.ink, w.mm, 4.0)
                smooth = lambda im: np.dstack([h.blur(linear(im)[..., c] * m, 11 / w.mm) for c in range(3)])
                off = np.log2(np.maximum(smooth(w.im), 1e-5) / np.maximum(smooth(ours), 1e-5)) + (0 if view == "master" else tint)
                told[view] = np.median(off[m > 0.5], axis=0)
                off = np.where((h.blur(m, 11 / w.mm) > 0.25)[..., None], np.clip(off, -1.2, 1.2), told[view]).astype(np.float32)
                more += np.stack([h.sampled(off[..., c], uv[view]) for c in range(3)], -1) * (sees[view] / much)[..., None]
            if turn == 4:
                break
            if turn == 3:  # what is left is shared among the pictures, and the one she was cast with counts as much as three others
                left = np.average(list(told.values()), 0, [3 if k == "master" else 1 for k in told])
                dye, look["common"] = (dye + left).astype(np.float32), [round(c + float(d), 3) for c, d in zip(look["common"], left)]
                continue
            known = (much > 1e-3)[..., None]
            dye += (0.9 if turn == 0 else 0.7) * np.where(known, more, np.mean(list(told.values()), 0))
            # It is one head of hair: lighter and darker places are followed in part, other colours less.
            middle = np.median(dye[known[..., 0]], axis=0)
            light_ = (dye - middle).mean(-1, keepdims=True)
            dye = middle + np.clip(0.8 * light_ + 0.5 * (dye - middle - light_), -0.55, 0.55)
            dye = gaussian_filter1d(dye, 1.0, axis=1, mode="nearest").astype(np.float32)
            look["common"] = [round(float(c), 3) for c in middle]
    finally:
        page.close()
    parts["dye"] = dye
    h.write(a.out, a.picture, parts, look)
    # And as strong from strand to strand, asked at the full size of the picture.
    page = Face(character, None, "targets", v.high, name)
    try:
        m, strong = inner(mass, v.mm, 3.0) > 0, []
        for turn in range(2):
            ours = cv2.cvtColor(cv2.resize(page.draw(name, lamp, 1.0)[1].astype(np.uint8), (v.wide, v.high)).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
            fine = [np.std((h.blur(q, 0.08 / v.mm) - h.blur(q, 0.8 / v.mm))[m]) for q in (v.lab[..., 0], ours)]
            strong.append(float(fine[1] / fine[0]))
            if turn == 0:
                look["parts"][3] = round(float(np.clip(1 / strong[0], 0.4, 1.6)), 3)
                page.page.evaluate(h.DYES, [base64.b64encode(h.bytes_of(dye)).decode(), look])
    finally:
        page.close()
    h.write(a.out, a.picture, parts, look)
    print(f"[groom] {n} hairs written, {(a.out / 'own.bin').stat().st_size / 1e6:.0f} MB; strands stand out {strong[1]:.2f} times as much as in the picture", flush=True)
    return {"colour": {k: [round(float(c), 2) for c in t] for k, t in told.items()}, "shown": shown, "strong": round(strong[1], 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character")
    ap.add_argument("--colour", action="store_true", help="only read its colour anew")
    ap.add_argument("--check", action="store_true", help="only say how it is beside her pictures")
    a = ap.parse_args()
    home = h.ROOT / "workspace/studies/hair" / a.character
    kept, t0 = home / "groom.pkl", time.time()
    if a.check:
        raise SystemExit(check(json.loads((home / "groom.json").read_text())))
    with_ = h.looked(a.character)
    M = outline.pictures(a.character, with_)
    print(f"[groom] {len(M)} pictures read, {time.time() - t0:.0f} s", flush=True)
    if a.colour and kept.is_file():
        g, f, told = pickle.loads(kept.read_bytes())
    else:
        skin, out_of = brush.skin_of(*with_.v.flesh, with_.middle)
        B = brush.from_skin(skin, out_of)
        made = outline.outside(M, B)
        seen = outline.curls(M)
        R = recipe(a.character, seen)
        f = brush.fields(made, B, with_.surface[with_.grows > 110], R["comb"])
        g = grown(R, f, with_.v, with_.surface, with_.grows)
        told = {"outline": outline.agree(made, M), "roots": round(g.density, 1), "short": round(g.short, 3), "curls": seen, "recipe": R}
        f, g.f = {k: g.f[k].astype(np.float16) for k in ("n", "S")}, None
        kept.write_bytes(pickle.dumps((g, f, told), protocol=5))
    got = dressed(a.character, with_, g, M, {k: w.astype(np.float32) for k, w in f.items()}, told["recipe"])
    told |= {"colour": got["colour"], "strong": got["strong"], "ours": outline.curls(M, got["shown"])}
    (home / "groom.json").write_text(json.dumps(told, indent=1, default=float))
    print(f"[groom] done in {time.time() - t0:.0f} s", flush=True)
    raise SystemExit(min(1, check(told)))


def check(told: dict) -> int:
    """Each number of the recipe beside what came out. How many are off."""
    off = []

    def say(what: str, value, ok: bool) -> None:
        print(f"[groom] {'ok ' if ok else 'OFF'} {what}: {value}", flush=True)
        off.append(not ok)

    beside = {n: w[0] for n, w in told["outline"].items()}
    say("mm wider than her dense hair, by picture", beside, float(np.median(np.abs(list(beside.values())))) < LIMITS["outline"])
    say("roots to the square centimetre", told["roots"], told["roots"] >= LIMITS["roots"])
    say("share that ends before the line of the cut", told["short"], told["short"] <= LIMITS["short"])
    for k in ("swing", "wave", "section"):
        pairs = [(p, q) for p, q in zip(told["curls"][k], told["ours"][k]) if p and q]
        say(f"curls, {k}, hers and ours from top to ends", pairs, k != "swing" or all(abs(p - q) < LIMITS["swing"] for p, q in pairs))
    colour = {k: float(np.mean(np.abs(c))) for k, c in told["colour"].items()}
    say("doublings off in colour, by picture", {k: round(c, 2) for k, c in colour.items()}, all(c < LIMITS["colour"] for c in colour.values()))
    return sum(off)


if __name__ == "__main__":
    main()
