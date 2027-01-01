"""Where the skin on the page has another tint, or a rougher pattern, than in the portraits, place by place, for the next bake.

    python3 workspace/studies/tools/turn.py --gb 3.5 --name skin -- .venv/bin/python -W ignore -m thrum_pipeline.sculpt.joint.skin_page_colour ciara-v8 --skin <a baked skin> \
        --names head,hair_front,hair_front_west,hair_front_east,ciara_neutral,face --sharp face --out places.npz [--before places.npz] [--look <folder>]

A flat map comes from a network that takes the light out of pictures. Where hair hangs beside a cheek it leaves the hair's orange in the skin, where an eye socket is grey it leaves olive, and
where strands crossed the skin it leaves scales. No single portrait can tell that from light, but several from several sides can: light changes from one to the next, skin does not. So the page is
drawn under the lamps of each portrait (skin_light_page.py), the photograph is laid onto it, and at every pixel the page says which place of the layout it shows.

tint     What portraits in different light lack in the same place and in the same colour is the skin's, and only that is given back, only as a tint, and nothing finer than some millimetres,
         because features lie up to a millimetre apart. How light a place is stays the map's own. Portraits whose lamp stands in the same place can all be wrong in the same way, so together
         they have one voice.
pattern  How much of the map's pattern the portrait taken from closest shows in each place, for sizes of .4 to 2 mm and of 2 to 8 mm, in light and in colour. Never more than the map has.
moles    Below the jaw, how many marks a square centimetre the photograph shows. A network draws freckles there because the face has some.

The file holds what all rounds have found together; run again on the skin baked with it, it finds little left to do. skin.py takes it as `--places`.
"""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import finished
from .skin import KINDS
from .skin_light_page import TO_Y, Page, Places
from .skin_tone import undone

N, HEAD, WIDE = 512, 0.5, 3.5  # texels of the head's quarter of the layout; its side; how far a tint is blurred, in millimetres of skin
MOST, SAME = 0.14, 0.035  # the strongest tint that is given back, in log light; how far portraits may lie apart before they are not believed
MM = 960.0 * HEAD / N  # millimetres of skin a texel, on the head (skin.py: the head is drawn 1.8 times as large as the body)
SIZES = {"fine": (0.3, 1.0), "middle": (1.0, 3.0), "patch": (3.0, 8.0)}  # of the pattern, millimetres
LEAST = {"fine": 0.35, "middle": 0.5, "patch": 0.5}  # so much of it stays at least
# And so much stronger than in the flat map it may get where a portrait has more, in light, brown and blood: laid over one another, sharp pictures lose some, and light that wanders in the skin
# takes more. Light and shade finer than some millimetres is relief, which has a map of its own.
TOP = {"fine": (1.0, 1.5, 2.4), "middle": (1.1, 1.6, 2.0), "patch": (1.4, 1.6, 2.0)}


def onto_layout(at: np.ndarray, value: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What pixels say, put down where the layout has the skin they show: the mean at every texel, and how much stands behind it."""
    ok = np.isfinite(at[..., 0]) & (at < HEAD - 1e-3).all(-1) & (at > 0).all(-1) & (weight > 0)
    i = np.floor(at[ok] / HEAD * N).astype(int)
    i = i[:, 1] * N + i[:, 0]
    w = np.bincount(i, weight[ok], N * N)
    v = np.stack([np.bincount(i, weight[ok] * value[..., c][ok], N * N) for c in range(value.shape[-1])], -1)
    return (v / np.maximum(w, 1e-9)[:, None]).reshape(N, N, -1).astype(np.float32), w.reshape(N, N).astype(np.float32)


def spread(v: np.ndarray, w: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """A picture of the layout blurred by so many millimetres of skin, from the texels that hold something."""
    s = mm / MM
    seen = np.minimum(w, 4)
    k = cv2.GaussianBlur(seen, (0, 0), s)
    return cv2.GaussianBlur(v * seen[..., None], (0, 0), s).reshape(*k.shape, -1) / np.maximum(k, 1e-3)[..., None], np.clip(k / 0.6, 0, 1)


def lacks(ours: np.ndarray, at: np.ndarray, places: Places) -> tuple[np.ndarray, np.ndarray]:
    """The tint, in log light, that one portrait has beyond the page at every texel of the head, and how surely."""
    soft = lambda im: cv2.GaussianBlur(undone(im).astype(np.float32), (0, 0), places.size * 0.006)
    d = np.log(np.maximum(soft(places.photo), 1e-4)) - np.log(np.maximum(soft(ours), 1e-4))
    y = d @ TO_Y
    skin = np.any(places.areas[:3], 0)
    # Where the two differ much in brightness there is a glint, a strand of hair or a shadow in one of them.
    sure = skin / (1 + ((y - np.median(y[skin])) / 0.2) ** 2)
    v, w = onto_layout(at, d - y[..., None], sure.astype(np.float32))
    v -= np.average(v[w > 0], axis=0, weights=w[w > 0])  # one tint for all of a portrait is the lamp's, or the whole skin's
    return spread(v, w, WIDE)


def common(each: list[tuple[np.ndarray, np.ndarray]], lamps: list[float], near: float = 25.0, alone: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """What several portraits lack alike. lamps: from where each is lit, degrees; those within `near` of each other have one voice, and one voice alone is half believed."""
    v, w, left, voices = np.stack([a for a, _ in each]), np.stack([b for _, b in each]), list(range(len(each))), []
    while left:
        voices.append([i for i in left if abs(lamps[i] - lamps[left[0]]) < near])
        left = [i for i in left if i not in voices[-1]]
    mean, seen, noise = [], [], []
    for g in voices:
        t = w[g].sum(0)
        m = (v[g] * w[g][..., None]).sum(0) / np.maximum(t, 1e-6)[..., None]
        mean.append(m)
        seen.append(np.clip(t, 0, 1))
        noise.append((((v[g] - m) ** 2).sum(-1) * w[g]).sum(0) / np.maximum(t, 1e-6) / np.maximum(t, 1))
    mean, seen, noise = np.stack(mean), np.stack(seen), np.stack(noise)
    total = seen.sum(0)
    m = (mean * seen[..., None]).sum(0) / np.maximum(total, 1e-6)[..., None]
    apart = ((((mean - m) ** 2).sum(-1) + noise) * seen).sum(0) / np.maximum(total, 1e-6)
    size, sure = (m**2).sum(-1), np.clip(total, 0, 1) * np.clip(alone + (1 - alone) * (total - 1), alone, 1)
    return MOST * np.tanh(m / MOST) * (sure * size / (size + apart / np.maximum(total, 1) + (0.25 * SAME) ** 2))[..., None], sure


def pattern(ours: np.ndarray, at: np.ndarray, places: Places) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The strength of the pattern of each size, in light, brown and blood (KINDS), squared, of photograph and page, at every texel; and how surely. Between the marks: those are laid down by
    themselves (skin_marks.py)."""
    mm = 118 / places.size  # brow line to chin
    skin = np.any(places.areas[:3], 0)
    inside = cv2.erode(skin.astype(np.uint8), np.ones((round(3 / mm) | 1,) * 2, np.uint8)) > 0
    logs = [np.log(np.maximum(undone(im).astype(np.float32), 2e-3)) for im in (places.photo, ours)]
    two = [g @ KINDS.T for g in logs]
    m, out = skin.astype(np.float32), {}
    # A strand of hair or the edge of a shadow is stronger than any pattern: nothing is learnt within some millimetres of one.
    rough = np.maximum(*[np.abs(cv2.GaussianBlur(a[..., 0], (0, 0), 0.6 / mm) - cv2.GaussianBlur(a[..., 0], (0, 0), 3 / mm)) for a in two])
    dots = np.any([cv2.GaussianBlur(g[..., 1:].mean(-1), (0, 0), 1.0 / mm) - cv2.GaussianBlur(g[..., 1:].mean(-1), (0, 0), 0.12 / mm) > 0.10 for g in logs], 0)
    n, which, box, _ = cv2.connectedComponentsWithStats((rough > 0.16).astype(np.uint8))
    edge = (np.maximum(box[:, 2], box[:, 3]) * mm > 4) & (np.arange(n) > 0)  # a large freckle is none
    calm = cv2.dilate(edge[which].astype(np.uint8), np.ones((round(4 / mm) | 1,) * 2, np.uint8)) == 0
    m *= 1 - cv2.dilate(dots.astype(np.float32), np.ones((round(0.6 / mm) | 1,) * 2))
    for size, (lo, hi) in SIZES.items():
        if mm > 0.9 * lo:
            continue
        soft = lambda im, s: cv2.GaussianBlur(im * m[..., None], (0, 0), max(s / 2.35 / mm, 0.3)) / np.maximum(cv2.GaussianBlur(m, (0, 0), max(s / 2.35 / mm, 0.3)), 1e-3)[..., None]
        ok = inside & calm & (m > 0)
        e = [np.abs(soft(a, lo) - soft(a, hi)) for a in two]
        most = 3 * np.median(e[0][ok], 0)
        v, w = onto_layout(at, np.dstack([np.minimum(d, most) ** 2 for d in e]), ok.astype(np.float32))
        v, sure = spread(v, w, 9.0)
        out[size] = v[..., :3], v[..., 3:], sure
    return out


# The four parts of the shine (web/lab/skin/shader.js, SHINE) set to these numbers, or back to what they were.
LOBES = """v=>{const f=[...beside.features.list.values()].find(f=>f.topic==='skin'),u=(f.uniforms??f.api?.uniforms??f.made?.uniforms??Object.values(f).find(v=>v?.uniforms?.skinOwn)?.uniforms).skinLobes.value;
  window.lobes0??=u.toArray();u.set(...(v??window.lobes0))}"""


def shine(ours: np.ndarray, none: np.ndarray, at: np.ndarray, places: Places) -> tuple[np.ndarray, np.ndarray]:
    """How much light comes off the skin's surface, in photograph and page, as a share of what comes out of the skin; at every texel. Light off the surface is white and light out of the skin has
    the skin's colour: hers is what has to be taken from her picture for its colour to become the page's without shine (`none`). Broad only, over 3 mm."""
    mm = 118 / places.size
    m = cv2.erode(places.areas[0].astype(np.uint8), np.ones((round(2 / mm) | 1,) * 2, np.uint8)).astype(np.float32)
    broad = lambda a: cv2.GaussianBlur(undone(a).astype(np.float32) * m[..., None], (0, 0), 1.5 / mm) / np.maximum(cv2.GaussianBlur(m, (0, 0), 1.5 / mm), 1e-3)[..., None]
    y, skin, both, hers, ok = TO_Y.astype(np.float32), broad(none), broad(ours), broad(places.photo), m > 0.5
    c, tint = skin / np.maximum(skin @ y, 1e-4)[..., None], np.ones(3, np.float32)
    for _ in range(12):  # where her skin shines least it doesn't at all: what is left there is the lamp's tint, or the whole skin's
        h = np.maximum(hers / tint, 1e-3)
        a, b = c / h, 1 / h  # h = out * c + off * white, each colour counted relative to itself
        aa, ab, bb, a1, b1 = (a * a).sum(-1), (a * b).sum(-1), (b * b).sum(-1), a.sum(-1), b.sum(-1)
        d = np.maximum(aa * bb - ab**2, 1e-9)
        out, off = (a1 * bb - b1 * ab) / d, (aa * b1 - ab * a1) / d
        low = ok & (off < np.quantile(off[ok], 0.25))
        tint *= np.exp(np.median((np.log(h) - np.log(np.maximum(c * out[..., None] + np.maximum(off, 0)[..., None], 1e-4)))[low], 0))
        tint /= tint @ y
    share = np.dstack([np.clip(off, 0, None) / np.maximum(out, 1e-3), np.maximum((both - skin) @ y, 0) / np.maximum(skin @ y, 1e-4)])
    return onto_layout(at, np.clip(share, 0, 0.8), ok.astype(np.float32))


def shine_wanted(each: list[tuple[np.ndarray, np.ndarray]], usual: float = 0.04) -> tuple[np.ndarray, float]:
    """By how much the skin has to shine more at every texel, from several portraits: where the page shows shine at all, hers over ours. usual: the shine below which a place says little: her
    shade is cooler than her light, and that looks like a little white as well. There it gets what the whole face needs."""
    up, down = sum(spread((v[..., :1] * v[..., 1:]) * 1.0, w, 7.0)[0][..., 0] * spread(v, w, 7.0)[1] for v, w in each), sum(spread(v[..., 1:] ** 2, w, 7.0)[0][..., 0] * spread(v, w, 7.0)[1] for v, w in each)
    whole = float(sum((v[..., 0] * v[..., 1] * w).sum() for v, w in each) / max(sum((v[..., 1] ** 2 * w).sum() for v, w in each), 1e-9))
    return np.clip((up + whole * usual**2) / (down + usual**2), 0.6, 2.6), whole


RIM = 1024  # texels of the head's quarter for what lies round the eyes


def rims(ours: np.ndarray, at: np.ndarray, places: Places, finder) -> np.ndarray:
    """What the skin round the eyes takes from light beyond the page, natural log, at every texel; not a number where this portrait doesn't say. Bakes leave out what lies closer to a lid than some
    millimetres, because lashes hang there, and so lose the darker, redder rim that eyes have. Lashes are left out here, one by one. Beside the skin 8 to 14 mm from the lids, so that the light
    of neither picture counts."""
    from . import skin_even

    q = finished.points(ours, finder)
    mm = 63 / float(np.linalg.norm(q[468] - q[473])) if len(q) > 473 else 118 / places.size
    hair = lambda im: cv2.dilate(skin_even.lashes(skin_even.logs(im), q.astype(np.float32), mm), np.ones((round(0.3 / mm) | 1,) * 2, np.uint8))
    m = (skin_even.skin(places.photo, q.astype(np.float32), mm) > 0) & (skin_even.skin(ours, q.astype(np.float32), mm) > 0) & (hair(places.photo) == 0) & (hair(ours) == 0)
    w = m.astype(np.float32)
    broad = lambda im: cv2.GaussianBlur(np.log(np.maximum(undone(im).astype(np.float32), 2e-3)) * w[..., None], (0, 0), 0.5 / mm) / np.maximum(cv2.GaussianBlur(w, (0, 0), 0.5 / mm), 1e-3)[..., None]
    d = np.clip(broad(places.photo) - broad(ours), -0.6, 0.6)
    out, there = np.zeros((RIM * RIM, 3)), np.zeros(RIM * RIM)
    for ids in skin_even.EYES:
        eye = np.zeros(m.shape, np.uint8)
        cv2.fillConvexPoly(eye, cv2.convexHull(np.rint(q[list(ids)]).astype(np.int32)), 1)
        far = cv2.distanceTransform(1 - eye, cv2.DIST_L2, 5) * mm
        beside = m & (far > 8) & (far < 14)
        if beside.sum() < 200:
            continue
        fade = np.clip((10 - far) / 4, 0, 1)
        v = (d - np.median(d[beside], 0)) * (fade * fade * (3 - 2 * fade))[..., None]
        ok = m & (far < 11) & np.isfinite(at[..., 0]) & (at < HEAD - 1e-3).all(-1) & (at > 0).all(-1)
        i = np.floor(at[ok] / HEAD * RIM).astype(int)
        i = i[:, 1] * RIM + i[:, 0]
        there += np.bincount(i, minlength=RIM * RIM)
        out += np.stack([np.bincount(i, v[..., c][ok], RIM * RIM) for c in range(3)], -1)
    s, t = 0.8 / (MM * N / RIM), np.minimum(there, 3).reshape(RIM, RIM).astype(np.float32)
    out = (out / np.maximum(there, 1)[:, None]).reshape(RIM, RIM, 3).astype(np.float32)
    k = cv2.GaussianBlur(t, (0, 0), s)
    return np.where(k[..., None] > 0.3, cv2.GaussianBlur(out * t[..., None], (0, 0), s) / np.maximum(k, 1e-3)[..., None], np.nan).astype(np.float32)


def rim_of_all(each: list[np.ndarray]) -> np.ndarray:
    """What most portraits say of the skin round the eyes; nothing where fewer than two do."""
    v = np.stack(each)
    many = np.isfinite(v[..., 0]).sum(0)
    with np.errstate(all="ignore"):
        m = np.nan_to_num(np.nanmedian(v, 0))
        apart = np.nan_to_num(np.nanmedian(np.abs(v - m), 0)).mean(-1)
    size = np.abs(m).mean(-1)
    sure = np.where(many > 1, size / (size + 0.7 * apart / np.sqrt(np.maximum(many - 1, 1)) + 0.01), 0)
    m = m * sure[..., None].astype(np.float32)
    known = (many > 1).astype(np.float32)
    return (cv2.GaussianBlur(m * known[..., None], (0, 0), 1.0) / np.maximum(cv2.GaussianBlur(known, (0, 0), 1.0), 0.3)[..., None]).astype(np.float32)


def moles(places: Places, dark: float = 0.07) -> float | None:
    """Marks a square centimetre that the photograph shows on the neck."""
    mm, neck = 118 / places.size, places.areas[1]
    neck = cv2.erode(neck.astype(np.uint8), np.ones((round(6 / mm) | 1,) * 2, np.uint8)) > 0
    if neck.sum() * mm * mm < 1500:
        return None
    g = np.log(np.maximum(undone(places.photo).astype(np.float32), 2e-3)) @ TO_Y.astype(np.float32)
    dip = cv2.GaussianBlur(g, (0, 0), 2.2 / mm) - cv2.GaussianBlur(g, (0, 0), 0.3 / mm)
    n, _, facts, _ = cv2.connectedComponentsWithStats(((dip > dark) & neck).astype(np.uint8))
    return float((np.maximum(facts[1:, 2], facts[1:, 3]) * mm < 6).sum() / (neck.sum() * mm * mm / 100))


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--names", required=True)
    a.add_argument("--sharp", default="", help="those of them that are taken from so close that their pattern counts")
    a.add_argument("--skin", required=True, help="the baked skin the page shows")
    a.add_argument("--before", type=Path, help="what that skin was baked with, from an earlier round")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--look", type=Path)
    a.add_argument("--high", type=int, default=1600)
    o = a.parse_args()
    from .skin import _faces

    book, names, finder, each, rows, spots, lit, round_eyes = json.loads(Path(f"web/public/actors/{o.id}/targets.json").read_text()), o.names.split(","), _faces()[1], [], [], [], [], []
    signal.alarm(290)
    page = Page(o.id, o.skin, "targets", o.high, names[0])
    for name in names:
        photo, ours = page.draw(name, book[name]["lamp"], 1.0)
        at, places = page.where(), Places(photo, ours, finder)
        page.page.evaluate(LOBES, [0, 0, 0, 0])
        lit.append(shine(ours, page.draw(name, book[name]["lamp"], 0.3)[1], at, places))
        page.page.evaluate(LOBES, None)
        each.append(lacks(ours, at, places))
        rows.append(pattern(ours, at, places))
        round_eyes.append(rims(ours, at, places, finder))
        spots.append(moles(places) if name in o.sharp.split(",") else None)
        v, w = each[-1]
        part = lambda p, b, s: "/".join(f"{np.sqrt(np.average(b[..., i] / np.maximum(p[..., i], 1e-7), weights=s + 1e-9)):.2f}" for i in range(3))
        say = "ours over the photograph's in light/brown/blood: " + ", ".join(f"{k} pattern {part(*v)}" for k, v in rows[-1].items())
        print(f"[places] {name}: off by {np.sqrt(np.average((v**2).sum(-1), weights=w)):.3f} in tint from place to place, {100 * (w > 0.5).mean():.0f}% of the head's layout seen; {say}" + (f"; {spots[-1]:.2f} moles a cm2 of neck" if spots[-1] is not None else ""), flush=True)
    said = page.close()
    tint, sure = common(each, [book[n]["lamp"]["key"]["az"] for n in names])
    old = dict(np.load(o.before)) if o.before and o.before.is_file() else {}
    more, whole = shine_wanted(lit)
    out = {"tint": old.get("tint", 0) + tint, "sure": sure, "shine": np.clip(old.get("shine", 1.0) * more, 0.4, 4.0), "rims": np.clip(old.get("rims", 0) + 0.9 * rim_of_all(round_eyes), -0.7, 0.4)}
    near = np.abs(out["rims"]).max(-1) > 0.02
    print(f"[places] round the eyes the skin is to lose {np.round(-np.median(out['rims'][near], 0), 2).tolist()} of red, green and blue light (natural log, the middle), {np.round(-np.quantile(out['rims'][near], 0.1, 0), 2).tolist()} in the strongest tenth, on {near.sum() * (MM * N / RIM) ** 2 / 100:.1f} cm2")
    told = [np.quantile(v[..., k][w > 0], 0.95) for v, w in lit for k in (0, 1)]
    print("[places] broad shine, the brightest twentieth, hers/ours: " + ", ".join(f"{n} {told[2 * i]:.2f}/{told[2 * i + 1]:.2f}" for i, n in enumerate(names)) + f"; all in all times {whole:.2f}")
    for size in SIZES:
        # What is finer than some millimetres only the portrait from close by shows as it is; from further away the picture model leaves it out, where a camera would merely blur it. The broad
        # patches are the same in all of them.
        near = [r[size] for n, r in zip(names, rows) if size in r and (size == "patch" or n in o.sharp.split(","))]
        k, w = np.zeros((N, N, 3)), np.zeros((N, N, 1))
        if near:
            s = np.stack([g[2] for g in near])[..., None]
            ratio = np.stack([0.5 * np.log((g[0] + 1e-6) / (g[1] + 1e-6)) for g in near])
            w = np.clip(s.sum(0), 0, 1)
            k = w * (ratio * s).sum(0) / np.maximum(s.sum(0), 1e-6)
        was = old.get(size, old.get("patch", np.ones((N, N, 3))))
        was = was if was.shape[-1] == 3 else was[..., [0, 1, 1]]  # of a run that knew only light and colour
        out[size] = np.clip(was * np.exp(k), LEAST[size], np.float32(TOP[size]))
        on = w[..., 0] > 0.5
        print(f"[places] {size} pattern, light/brown/blood: times " + "/".join(f"{np.median(out[size][..., i][on]):.2f}" for i in range(3)) + ", a tenth of it under " + "/".join(f"{np.quantile(out[size][..., i][on], 0.1):.2f}" for i in range(3)) + ", a tenth over " + "/".join(f"{np.quantile(out[size][..., i][on], 0.9):.2f}" for i in range(3)))
    got = [s for s in spots if s is not None]
    if got:
        out["moles"] = np.array(np.mean(got))
    np.savez_compressed(o.out, **{k: np.asarray(v, np.float16 if np.ndim(v) else np.float32) for k, v in out.items()})
    print(f"[places] tint in common: {np.sqrt(np.average((tint**2).sum(-1), weights=sure + 1e-9)):.3f}, at most {np.abs(tint).max():.3f}" + (f"; the page complains: {said}" if said else ""))
    if o.look:
        o.look.mkdir(parents=True, exist_ok=True)
        show = lambda v, w: (np.clip(0.5 + v * 3, 0, 1) * 255 * (w[..., None] > 0.2)).astype(np.uint8)
        gains = [np.dstack([(np.clip(out[s][..., i] / 2, 0, 1) * 255).astype(np.uint8)] * 3) for s in SIZES for i in range(3)]
        rows = [[show(*e) for e in each], [show(tint, sure), *gains]]
        wide = max(len(r) for r in rows)
        rows = [r + [np.zeros((N, N, 3), np.uint8)] * (wide - len(r)) for r in rows]
        Image.fromarray(np.vstack([np.hstack(r[: max(len(rows[0]), 1)]) for r in rows])).save(o.look / "places.png")


if __name__ == "__main__":
    main()
