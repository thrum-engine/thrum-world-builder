"""What her hair hangs from, so that it moves: a few hundred guides that the page works out (web/lab/hair/hair.rs), the wisps they carry, and the hairs in the wisps.

The groom (hair_groom.py) says where every hair lies. Here
  1 every wisp gets a line, that of the hair which runs nearest to its middle: its carrier;
  2 a few hundred carriers without their curls are the guides, which gravity, wind, skin and hands act on;
  3 the guides hang on her body as it stands on the page, and what they are drawn to is set so that they hang where they were combed;
  4 each carrier keeps its place beside three guides, and each hair its place beside its carrier.

Hair that lies on the scalp is held there by the hair around it. Hair that hangs is hardly held: it swings, falls forward when she looks down, and stays where a hand puts it. It is kept as hang.bin and
hang.json beside own.bin, and web/lab/hair/carry.js reads it.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .hair_outline import ease, unit

CARRIED, GUIDES, POINTS, LEADERS = 65, 640, 24, 216  # points of a carrier; guides, and points of each; guides that a phone works out
AWAY = 0.004, 0.015  # metres from where a hair lies in its style: as little is none of a hand's or the wind's doing, and from here on it is kept out of head and skin
SWAY = {"lying": 2600.0, "hangs": (55.0, 22.0), "bend": (22.0, 3200.0)}  # how firmly hair is held where it lies on the scalp, and where it hangs, from there to its end; how firmly it keeps its shape, 1/s2
SCALE = 0.02  # mm, the step in which places beside a guide are kept


def along(P: np.ndarray, long: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Places so many mm (n, k) along lines of evenly spaced points (n, K, 3) that are `long` mm."""
    K = P.shape[1]
    f = np.clip(s / np.maximum(long, 1e-6)[:, None], 0, 1) * (K - 1)
    i = np.minimum(f.astype(int), K - 2)
    t, r = (f - i)[..., None], np.arange(len(P))[:, None]
    return P[r, i] * (1 - t) + P[r, i + 1] * t


def even(x: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Lines cut into equally long pieces. Returns them and how long a whole one is."""
    for many in (4 * points, points, points, points):
        d = np.linalg.norm(np.diff(x, axis=1), axis=2)
        s = np.concatenate([np.zeros((len(x), 1)), np.cumsum(d, 1)], 1)
        want = np.linspace(0, 1, many)[None] * s[:, -1:]
        i = np.clip((s[:, None, :] <= want[..., None]).sum(2) - 1, 0, x.shape[1] - 2)
        r = np.arange(len(x))[:, None]
        t = ((want - s[r, i]) / np.maximum(s[r, i + 1] - s[r, i], 1e-9))[..., None]
        x = x[r, i] * (1 - t) + x[r, i + 1] * t
    return x, np.linalg.norm(np.diff(x, axis=1), axis=2).sum(1)


def carriers(g, points: int = CARRIED) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A line for every wisp, how long it is, and for every hair the number of its wisp's line."""
    many = int(g.wisp.max()) + 1
    k = np.flatnonzero(~g.fly)
    k = k[np.lexsort((-g.long[k], g.wisp[k]))]
    w = g.wisp[k]
    first = np.maximum.accumulate(np.where(np.r_[True, w[1:] != w[:-1]], np.arange(len(k)), 0))
    k = k[np.arange(len(k)) - first < np.maximum(1, np.ceil(0.3 * np.bincount(w, minlength=many)[w]))]  # the longest of each
    w, n = g.wisp[k], np.maximum(np.bincount(g.wisp[k], minlength=many), 1)
    reach = np.full(many, np.inf)
    np.minimum.at(reach, w, g.long[k])
    y = along(g.x[k], g.long[k], np.linspace(0, 1, 9)[None, 1:] * reach[w][:, None])
    middle = np.zeros((many, 8, 3))
    np.add.at(middle, w, y)
    off = ((y - (middle / n[:, None, None])[w]) ** 2).sum(-1).mean(1)
    o = np.lexsort((off, w))
    best = k[o[np.r_[True, w[o][1:] != w[o][:-1]]]]
    number = np.full(many, -1)
    number[g.wisp[best]] = np.arange(len(best))
    x = along(g.x[best].astype(float), g.long[best], np.linspace(0, 1, points)[None] * g.long[best][:, None])
    x[:, 1:-1] = gaussian_filter1d(x, 1.0, axis=1, mode="nearest")[:, 1:-1]
    of = number[g.wisp]
    if (of < 0).any():  # a wisp of nothing but flying hairs goes with the nearest other
        lost = np.flatnonzero(of < 0)
        of[lost] = cKDTree(x[:, points // 3]).query(along(g.x[lost], g.long[lost], (g.long[lost] / 3)[:, None])[:, 0])[1]
    return x, g.long[best].astype(float), of


def straight(x: np.ndarray, long: np.ndarray, wave: float) -> np.ndarray:
    """Lines without their curls."""
    K, out = x.shape[1], x.copy()
    for lo in np.arange(0, long.max() + 40, 40):
        k = np.flatnonzero((long >= lo) & (long < lo + 40))
        if not len(k):
            continue
        far = 0.38 * wave / ((lo + 20) / (K - 1))
        n = min(K - 1, int(np.ceil(3 * far)))
        wide = np.pad(x[k], ((0, 0), (n, n), (0, 0)), mode="reflect", reflect_type="odd")
        out[k] = gaussian_filter1d(wide, far, axis=1, mode="nearest")[:, n : n + K]
    return out


def looks(x: np.ndarray, long: np.ndarray) -> np.ndarray:
    """What makes two lines neighbours: root, and where they run further down."""
    y = along(x, long, np.array([[0, 90, 190, 1e4]]).repeat(len(x), 0))
    return np.concatenate([y[:, 0], 0.5 * y[:, 1], 0.5 * y[:, 2], 0.35 * y[:, 3]], 1)


def spread(f: np.ndarray, many: int, first: int) -> np.ndarray:
    """An even sample: each next one is the one furthest from all before it."""
    out, d = [first], np.full(len(f), np.inf)
    for _ in range(min(many, len(f)) - 1):
        d = np.minimum(d, ((f - f[out[-1]]) ** 2).sum(1))
        out.append(int(d.argmax()))
    return np.array(out)


def curve(P: np.ndarray, side: np.ndarray, which: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a guide runs at point `f` (n, k) of it, and its own axes there: along, beside, above. The same lines are in carry.js."""
    n = P.shape[1]
    f = np.clip(f, 0, n - 1)
    i = np.minimum(f.astype(int), n - 2)
    t, w = (f - i)[..., None], which[:, None]
    b, c = P[w, i], P[w, i + 1]
    a, e = np.where((i > 0)[..., None], P[w, np.maximum(i - 1, 0)], 2 * b - c), np.where((i < n - 2)[..., None], P[w, np.minimum(i + 2, n - 1)], 2 * c - b)
    q, r = 0.5 * (c - a), 0.5 * (e - b)
    x, y = 2 * (b - c) + q + r, 3 * (c - b) - 2 * q - r
    way = unit((3 * x * t + 2 * y) * t + q)
    s = side[w, i] * (1 - t) + side[w, i + 1] * t
    s = unit(s - way * (s * way).sum(-1, keepdims=True))
    return ((x * t + y) * t + q) * t + b, np.stack([way, s, np.cross(way, s)], -2)


def tied(x: np.ndarray, long: np.ndarray, G: np.ndarray, side: np.ndarray, each: np.ndarray, near: np.ndarray) -> np.ndarray:
    """Where every point of every carrier lies beside each of its three guides, in the axes the guide has there. `each`: how long a piece of a guide is."""
    K = x.shape[1]
    s = np.linspace(0, 1, K)[None] * long[:, None]
    out = np.zeros((len(x), K, 3, 3))
    for j in range(3):
        p, turn = curve(G, side, near[:, j], s / each[near[:, j]][:, None])
        out[:, :, j] = np.einsum("nkij,nkj->nki", turn, x - p)
    return out


def carried(rest: np.ndarray, share: np.ndarray, long: np.ndarray, G: np.ndarray, side: np.ndarray, each: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the carriers are with the guides as they are now, and their sides. The same lines are in carry.js: a carrier keeps its place beside each of its guides, and where these part it goes with the first."""
    K = rest.shape[1]
    s = np.linspace(0, 1, K)[None] * long[:, None]
    at, sides = [], []
    for j in range(3):
        p, turn = curve(G, side, near[:, j], s / each[near[:, j]][:, None])
        at.append(p + np.einsum("nkij,nki->nkj", turn, rest[:, :, j]))
        sides.append(turn[..., 1, :])
    part = np.stack([np.linalg.norm(a - at[0], axis=-1) for a in at], -1)
    w = share[:, None] * (1 - ease(0.012, 0.040, part))
    w = w / w.sum(-1, keepdims=True)
    return sum(a * w[..., j, None] for j, a in enumerate(at)), sum(a * w[..., j, None] for j, a in enumerate(sides))


# ------------------------------------------------------------------ hanging


def seat(bones: np.ndarray, x: np.ndarray, neck: np.ndarray) -> np.ndarray:
    """From the resting pose to where head and neck have it now. `bones`: both as the page has them, columns first."""
    m = bones.reshape(2, 4, 4)
    a, b = (x @ q[:3, :3] + q[3, :3] for q in m)
    return a + (b - a) * neck.reshape(-1, *[1] * (x.ndim - 1))


def unseat(bones: np.ndarray, y: np.ndarray, neck: np.ndarray) -> np.ndarray:
    m = bones.reshape(2, 4, 4).astype(float)
    n = neck.reshape(-1, 1, 1)
    R, t = m[0, :3, :3] * (1 - n) + m[1, :3, :3] * n, m[0, 3, :3] * (1 - n[:, 0]) + m[1, 3, :3] * n[:, 0]
    return np.einsum("nkj,nji->nki", y - t[:, None], np.linalg.inv(R))


def hung(G: np.ndarray, each: np.ndarray, side: np.ndarray, neck: np.ndarray, body: SimpleNamespace, solver, kin: np.ndarray, rounds: int = 30, sway: dict = SWAY) -> SimpleNamespace:
    """The guides as they come to rest on her, and what each point is drawn to so that this is where they were combed (`G`, metres, as the page stands). `body`: see `asked`."""
    from .hair_scalp import knobs

    N, P = G.shape[:2]
    d, i = cKDTree(body.surface).query(G.reshape(-1, 3), 6, workers=6)
    over = np.einsum("nkj,nkj->nk", G.reshape(-1, 1, 3) - body.surface[i], body.normal[i])
    off = np.where(d[:, 0] < 0.03, np.median(over, 1), d[:, 0]).reshape(N, P)
    grows = (body.grows[i].mean(1) > 110).reshape(N, P)
    lying = np.minimum.accumulate(gaussian_filter1d((ease(0.045, 0.022, off) * grows).astype(float), 1.0, axis=1, mode="nearest"), axis=1)
    lying[:, :2] = 1
    rank, u = np.clip(off / 0.035, 0, 1), np.linspace(0, 1, P)[None]
    left = each[:, None] * np.arange(P - 1, -1, -1)
    hold = sway["lying"] * lying * (1 - 0.5 * rank) + (sway["hangs"][0] + (sway["hangs"][1] - sway["hangs"][0]) * ease(0.2, 1.0, u)) * (1 - lying)
    bend = np.clip(0.0113 / np.maximum(left, 1e-3) ** 4, *sway["bend"])
    gap = np.clip(off * np.where(lying > 0.5, 0.55, 0.8), 0.0016, 0.05)
    trait = np.stack([hold, bend, gap, (0.25 + 0.75 * rank) * (1 - 0.6 * lying)], 2)
    pad = lambda a: np.concatenate([a, np.zeros(a.shape[:-1] + (4 - a.shape[-1],))], -1)
    combed = unseat(body.bones, G, neck)
    z = solver
    z.put("knobs", knobs(body.corner, body.cell, body.count))
    rest = z.put("rest", pad(combed))
    z.put("start", pad(combed)), z.put("trait", trait), z.put("guide", np.stack([each, neck, 0 * neck, 0 * neck], 1)), z.put("side", pad(side)), z.put("bones", body.bones), z.put("field", body.field)
    z.put("skin", body.skin), z.put("skin_up", body.up), z.put("skin_ring", body.ring), z.put("near", kin)
    out, sides = z.put("out", np.zeros((N, P, 4))), z.put("out_side", np.zeros((N, P, 4)))
    z.lib.ready(N, P, len(body.skin))
    z.lib.reset()
    run = unit(np.gradient(G, axis=1))
    sag = np.minimum(1.3 * 9.81 / np.maximum(hold, 30), 0.25)
    said, best = [], None
    for r in range(rounds):
        for _ in range(45):
            z.lib.frame(1 / 60)
        gone = out[..., :3].astype(float) - G
        miss = 1e3 * np.linalg.norm(gone, axis=2)
        said.append([round(float(np.sqrt((miss[k] ** 2).mean())), 1) for k in (lying > 0.5, lying <= 0.5)])
        if best is None or said[-1][1] < best[0]:
            best = said[-1][1], rest[..., :3].astype(float).copy()
        if r < rounds - 1:
            # Aim higher by as much as it sank, and only square to the hair: a hair has its length, and no pull on it brings its end higher.
            more = 0.6 * (gone - run * (gone * run).sum(-1, keepdims=True))
            more[:, 1:-1] = 0.5 * more[:, 1:-1] + 0.25 * (more[:, :-2] + more[:, 2:])
            aim = seat(body.bones, rest[..., :3].astype(float), neck) - G - more
            aim[:, 1:-1] += 0.03 * (aim[:, :-2] + aim[:, 2:] - 2 * aim[:, 1:-1])
            size = np.linalg.norm(aim, axis=2)
            aim *= (np.minimum(size, sag) / np.maximum(size, 1e-9))[..., None]
            aim[:, :2] = 0
            rest[..., :3] = unseat(body.bones, G + aim, neck)
            z.lib.reshape()
    rest[..., :3] = best[1]
    z.lib.reshape()
    for _ in range(180):
        z.lib.frame(1 / 60)
    at, now = out[..., :3].astype(float).copy(), sides[..., :3].astype(float).copy()
    return SimpleNamespace(rest=best[1], start=unseat(body.bones, at, neck), at=at, sides=now, trait=trait, rank=rank, lying=lying, neck=neck, each=each, side=side, kin=kin, said=said, off=1e3 * np.linalg.norm(at - G, axis=2))



# ------------------------------------------------------------------ fingers


def ways(body: SimpleNamespace, ears: dict, guides: np.ndarray) -> dict:
    """Ways that a finger or a flat hand takes through her hair, in the resting pose: behind either ear, and back over either shoulder. Each is a rounded stick that lies along `axis` and whose middle goes along
    the `points` of one stroke after the other; it moves with her head, or with her `neck`."""
    out, P = {}, body.skin[:, :3]
    stroke = lambda s, path, **more: {"points": [[round(float(v), 4) for v in (s * p, q, r)] for p, q, r in path], **more}
    for name, s in (("left", 1), ("right", -1)):
        E = ears[name]
        (low, top), (back, front), x = (E[:, 1].min(), E[:, 1].max()), (E[:, 2].min(), E[:, 2].max()), np.abs(E[:, 0]).max()
        mid = (low + top) / 2
        # From before the hair beside her cheek over the top of the ear and down behind it. What is rooted right above the ear cannot be lifted over it: the second stroke slides that along the ear and off behind it.
        over = [(x, mid - 0.030, front + 0.075), (x, mid - 0.012, front + 0.060), (x, mid + 0.014, front + 0.025), (x, top + 0.008, front), (x - 0.007, top + 0.010, back), (x - 0.013, top - 0.008, back - 0.022), (x - 0.017, mid - 0.008, back - 0.034)]
        off = [(x + 0.014, mid + 0.008, front + 0.065), (x + 0.014, mid + 0.014, front + 0.010), (x + 0.014, mid + 0.018, back), (x + 0.004, mid + 0.014, back - 0.020), (x - 0.004, mid + 0.008, back - 0.045)]
        as_ = {"half": 0.06, "radius": 0.010, "cling": 0.2, "seconds": 1.1, "waits": 0.3}
        out[f"tuck_{name}"] = {"axis": [s, 0, 0], "neck": 0, "strokes": [stroke(s, over, **as_), stroke(s, off, **as_)]}
        # Up along her skin, so that it gets beneath what lies there, and back over the shoulder; then once more from before her, higher up. It lies along the slope from neck to shoulder, or what hangs beside the
        # neck would slip through beneath it.
        high = [float(P[np.abs(P[:, 0] * s - x) < 0.012, 1].max()) for x in (0.060, 0.150)]
        lean, y, x = (high[1] - high[0]) / 0.09, (high[0] + high[1]) / 2 + 0.035, 0.095
        ahead = max(0.14, float(np.percentile(guides[guides[:, -1, 0] * s > 0, -1, 2], 97)) + 0.07) + 0.03
        skin = lambda h: max((float(q[2]) for q in P[(np.abs(P[:, 0] * s - x) < 0.02) & (np.abs(P[:, 1] - h) < 0.012)]), default=0.05) + 0.012
        lift = [*((x, y - d, skin(y - d)) for d in (0.17, 0.13, 0.09, 0.05)), (x, y - 0.008, 0.03), (x, y - 0.005, -0.01), (x, y - 0.015, -0.10), (x, y - 0.08, -0.22)]
        sweep = [(x, y - 0.10, ahead), (x, y - 0.05, 0.12), (x, y - 0.012, 0.05), (x, y - 0.008, 0.0), (x, y - 0.015, -0.10), (x, y - 0.08, -0.22)]
        as_ = {"half": 0.11, "radius": 0.022, "cling": 0.15, "seconds": 0.9, "waits": 0.0}
        out[f"back_{name}"] = {"axis": (np.array([s, lean, 0]) / np.hypot(1, lean)).round(4).tolist(), "neck": 1, "strokes": [stroke(s, lift, **as_), stroke(s, sweep, **as_)]}
    return out


# ------------------------------------------------------------------ all of it


def made(g, body: SimpleNamespace, wave: float, ears: dict, solver=None, say=print) -> SimpleNamespace:
    """Carriers and guides of a groom, hung on her body. The carriers in the groom's own millimetres: `locks`, `side` and, for every hair, which of them it is in."""
    from .hair_scalp import KNOBS, Solver

    x, long, of = carriers(g)
    X = world(body, x)
    line, L = even(world(body, straight(x, long, wave)), POINTS)
    L, f = L * 1000, looks(1000 * line, L * 1000)
    pick = spread(f, GUIDES, int(np.argmax(L)))  # so any first part of them is an even sample as well
    G, each = line[pick], L[pick] / 1000 / (POINTS - 1)
    way, n = unit(G[:, 1] - G[:, 0]), body.normal[cKDTree(body.surface).query(G[:, 0])[1]]
    side = np.cross(way, n)
    side = unit(side - way * (side * way).sum(-1, keepdims=True))
    d, i = cKDTree(body.surface).query(G[:, 0], 4)
    neck = body.neck[i].mean(1)
    back = np.linalg.inv(body.bones.reshape(2, 4, 4)[0, :3, :3].T)
    kin = cKDTree(f[pick]).query(f[pick], k=5)[1][:, 1:]
    h = hung(G, each, side @ back.T, neck, body, solver or Solver(), kin)
    d, near = cKDTree(f[pick]).query(f, 3)
    share = 1 / (d + 3) ** 2
    share /= share.sum(1, keepdims=True)
    rest = tied(X, long / 1000, h.at, h.sides, each, near)
    at, sides = carried(rest, share, long / 1000, h.at, h.sides, each, near)
    turn = np.linalg.inv(body.head[:3, :3])
    say(f"[hang] {len(x)} wisps on {len(pick)} guides; these hang {np.median(h.off):.1f} mm (one in ten {np.percentile(h.off, 90):.1f}) beside where they were combed, and every wisp where it was to {1000 * np.abs(at - X).max():.3f} mm", flush=True)
    lead = cKDTree(f[pick][:LEADERS]).query(f[pick])[1]
    return SimpleNamespace(locks=x, side=unit(sides @ turn), long=long, of=of, near=near, share=share, rest=1000 * rest, hung=h, lead=lead, knobs={**KNOBS, "grip": 4.0}, ways=ways(body, ears, h.start), lies=x)


def write(out: Path, m: SimpleNamespace, character: str) -> dict:
    """hang.bin and hang.json, which web/lab/hair/guides.js and carry.js read."""
    from .hair import Pack

    h, pack, K = m.hung, Pack(), m.rest.shape[1]
    for name, a, kind, step in (("rest", h.rest, "f4", 2e-5), ("start", h.start, "f4", 2e-5), ("trait", h.trait, "f2", 0), ("side", h.side, "f4", 1e-4), ("look", np.stack([h.each, h.neck], 1), "f4", 1e-6), ("near", h.kin, "u2", 0), ("lead", m.lead, "u2", 0),
                                ("rank", np.stack([h.rank, h.lying], 2), "f2", 0.005)):
        pack.add(f"guide.{name}", a, kind, *([step] if step else []))
    pack.add("carry.guides", m.near, "u2")
    pack.add("carry.share", m.share, "f2", 1 / 1024)
    pack.add("carry.long", m.long[:, None] / 1000, "f4", 1e-6)
    # Beside each of its three guides, and with these, number by number, where it lies round the middle of her head.
    pack.add("carry.rest", np.concatenate([m.rest, m.lies[..., None]], -1).reshape(-1, 4), "f2", SCALE)
    about = {"character": character, "scalp": {"guides": len(h.rest), "points": h.rest.shape[1], "leaders": LEADERS, "knobs": m.knobs}, "carried": {"wisps": len(m.rest), "points": K, "away": list(AWAY)}, "ways": m.ways}
    size = pack.write(out, about, "hang")
    print(f"[hang] hang.bin, {size / 1e6:.1f} MB", flush=True)
    return about


def hold(m: SimpleNamespace, hair: np.ndarray, nth: np.ndarray, of: np.ndarray, long: np.ndarray, points: int) -> np.ndarray:
    """For every drawn piece of a hair its carrier, where along it the piece begins, and how much further on each next point of it lies, as hair_traced.held gives it."""
    c, K = m.of[hair], m.rest.shape[1]
    one = long[hair] / m.long[c] * (K - 1)
    return np.stack([c, one * nth / of, one / of / (points - 1)], 1).astype(np.float32)


BODY = """async()=>{const l=beside.stage.others.hair.long,g=l.guides,s=beside.stage.surface,n=s.count,P=new Float32Array(3*n),U=new Float32Array(3*n),N=[0,0,0];
  g.look(true);for(let v=0;v<n;v++){const o=s.pose(v);for(let a=0;a<3;a++)P[3*v+a]=s.p[o+a];s.facing(v,N);U.set(N,3*v)}
  const text=a=>{const b=new Uint8Array(a.buffer,a.byteOffset,a.byteLength);let t='';for(let i=0;i<b.length;i+=32768)t+=String.fromCharCode(...b.subarray(i,i+32768));return btoa(t)};
  const f=g.about.field;return {surface:text(P),normal:text(U),grows:text(beside.stage.body.geometry.attributes.scalp.array.slice()),skin:text(g.view('skin')),up:text(g.view('skinUp')),ring:text(g.view('skinRing')),bones:text(g.view('bones')),field:text(g.view('field')),
    corner:f.corner,cell:f.cell,count:f.count,head:g.head.elements.slice(),middle:l.uniforms.skullMiddle.value.toArray()}}"""


def asked(page) -> SimpleNamespace:
    """Her body as it stands on the page, metres: all of her skin, where hair grows, the points that hair lands on, how head and neck are turned, and the room round the head."""
    import base64

    got = page.evaluate(BODY)
    read = lambda k, kind, wide: np.frombuffer(base64.b64decode(got[k]), kind).reshape(-1, wide).copy()
    grows = read("grows", np.uint8, 4)[:, 0]
    return SimpleNamespace(surface=read("surface", "<f4", 3).astype(float), normal=read("normal", "<f4", 3).astype(float), grows=grows, skin=read("skin", "<f4", 4), up=read("up", "<f4", 4), ring=read("ring", "<u4", 8), bones=read("bones", "<f4", 32)[0],
                           field=np.frombuffer(base64.b64decode(got["field"]), "<f4").copy(), corner=got["corner"], cell=got["cell"], count=got["count"], head=np.array(got["head"], float).reshape(4, 4), middle=np.array(got["middle"], float))


def body_of(character: str, page) -> tuple[SimpleNamespace, dict]:
    """The same with what her sculpt knows of each point of skin: how far it goes with the neck rather than the head, and the ears in the resting pose."""
    from ...contract import ROOT
    from .hair_head import Head

    body, head = asked(page), Head(ROOT / "web/public/actors" / character / "character.glb")
    neck, skull = head.bone_weight("Neck")[head.of], head.bone_weight("Head")[head.of]
    body.neck = neck / np.maximum(neck + skull, 1e-6) * (neck + skull > 0.2)
    ear = head.x[head.groups["ears"] > 0.5]
    return body, {"left": ear[ear[:, 0] > 0], "right": ear[ear[:, 0] < 0]}


def world(body: SimpleNamespace, x: np.ndarray) -> np.ndarray:
    """From millimetres round the middle of her head, as the groom has it, to where that is on the page."""
    return (x / 1000 + body.middle) @ body.head[:3, :3] + body.head[3, :3]


def grooms(body: SimpleNamespace, y: np.ndarray) -> np.ndarray:
    return ((y - body.head[3, :3]) @ np.linalg.inv(body.head[:3, :3]) - body.middle) * 1000
