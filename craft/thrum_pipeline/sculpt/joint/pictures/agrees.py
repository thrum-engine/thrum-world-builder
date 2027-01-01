"""Does a close-up show the same skin as the picture it was drawn over? A second pass may add pores and lines under a quarter of a millimetre. Freckles, colour and shape have to be the picture's.

    agrees <person> take <part> [...]                     for each part the best of all its drafts that passes, toned, under its final name (master/second/<part>.png, with a map of its own marks).
                                                          If none passes, two more are asked for, and after TRIES somebody has to look. What is in place and passes stays
    agrees <person> [<draft> ...] [--parts face,neck] [--sheet <file.jpg>]       only measures drafts and finished parts, and lays them beside the picture they were drawn over
    agrees <person> --tone <draft> [...]                  writes <draft>_toned: what the model did to the picture as a whole, undone

Both pictures are brought to the finer of the old picture's own scale and FINEST, and then measured square by square, on bare skin only: marks to a square centimetre, how dark the darkest hundredth is, colour in Lab.
Also how far everything firm has moved: eyes, brows, lips, outlines, folds. A picture passes when no more than one square in ten is off and no more than one window in ten has moved MOVED mm. The numbers of every part stand in master/second/agrees.json.
"""
from __future__ import annotations

import json
import sys
from functools import cache

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, crops, people
from . import queue_ as q

FINEST = 6.0  # pixels to a millimetre: nothing under a quarter of a millimetre is compared
FINE, SLOW, RIM = .2, 1.6, 1.5  # mm: what is finer is pores and may be new, what is slower is shade; so far away from lashes, hair and cloth
MARK, SMALL, LARGE = .10, .35, 2.0  # a freckle takes this much brown (log units) and is so wide (mm)
BROWN = np.array([-.24, -.57, .81], np.float32)  # what pigment takes from red, green and blue (1 : 1.455 : 2.56), so that neither shade (1 : 1 : 1) nor blood (.15 : 1 : .75) counts
THIRD, FEW, FAINT = 1 / 3, 1.6, .08  # counts and darkness may differ by a third, or by this many a square centimetre and this much light (as much as pores take) where the portrait shows next to nothing
SOME = .1  # a picture passes when no more than one square in ten is off, and no more than one window in ten has moved
BLACK = .8  # darker than any mark: lashes, a nostril
TRIES = 6  # drafts of one part, before somebody has to look
TONE = 5.0  # mm: colour that changes more slowly than this is taken from the portrait
COLOUR, MOVED = (2.0, 1.5, 1.5), .6  # L, a, b; mm
PLACES = {"forehead": 151, "cheek right": 205, "cheek left": 425, "outer cheek right": 123, "outer cheek left": 352, "jaw right": 172, "jaw left": 397, "chin": 199, "under the right eye": 119, "under the left eye": 348}
SHOW = ("forehead", "cheek right", "outer cheek left", "under the right eye")


def light(rgb: np.ndarray) -> np.ndarray:
    return np.log(np.maximum((rgb.astype(np.float32) / 255) ** 2.2, 2e-3))


class Skin:
    """One picture at the scale of the comparison: marks, colour, and where bare skin is."""

    def __init__(self, rgb: np.ndarray, size: tuple[int, int], to: float) -> None:
        from .pigment import skin
        self.rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if size[0] < rgb.shape[1] else cv2.INTER_CUBIC)
        self.to, on = to, (skin(self.rgb, to) > .7).astype(np.uint8)
        self.bare = on
        m, rim = on.astype(np.float32), 2 * round(RIM * to) + 1
        self.on = cv2.erode(cv2.copyMakeBorder(on, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rim, rim)))[1:-1, 1:-1] > 0
        g = lambda a, s: cv2.GaussianBlur(a, (0, 0), s * to)
        l, fine = light(self.rgb), max(FINE, .42 / to)
        band = lambda d: np.where(on > 0, g(d * m, fine) / np.maximum(g(m, fine), .05) - g(d * m, SLOW) / np.maximum(g(m, SLOW), .05), 0)
        self.d, self.brown = band(l[..., 1:].mean(-1)), band(l @ BROWN)
        self.lab = cv2.cvtColor(cv2.GaussianBlur(self.rgb, (0, 0), .5 * to).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)

    def at(self, x: float, y: float, side: float, both: np.ndarray) -> dict | None:
        """The square `side` mm wide round a point (pixels of this scale), where both pictures show bare skin."""
        r = round(side / 2 * self.to)
        s = np.s_[max(0, round(y) - r):max(0, round(y) + r), max(0, round(x) - r):max(0, round(x) + r)]
        on = both[s]
        cm2 = on.sum() / (self.to * 10) ** 2
        if cm2 < .4 * (side / 10) ** 2:
            return None
        n, _, st, _ = cv2.connectedComponentsWithStats(((self.brown[s] < -MARK) & on).astype(np.uint8))
        size = st[1:, cv2.CC_STAT_AREA] / self.to ** 2
        wide = max(SMALL, 1.2 / self.to)
        return {"marks": float(((size > np.pi / 4 * wide ** 2) & (size < np.pi / 4 * LARGE ** 2)).sum() / cm2), "dark": float(-np.percentile(self.d[s][on], 1)), "lab": np.median(self.lab[s][on], 0)}


@cache
def picture(file: str) -> np.ndarray:
    return crops.load(PICTURES / file)


def moved(new: Skin, old: Skin, side: float = 14.0, most: float = 2.0) -> np.ndarray:
    """How far eyes, brows, lips, outlines and folds have moved, in mm: windows of the old picture that show something firm and some skin, found again in the new one by their own look."""
    to, r, m = old.to, round(side / 2 * old.to), round(most * old.to)

    def firm(rgb: np.ndarray) -> np.ndarray:
        l = np.log(np.maximum((cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255) ** 2.2, 1e-2))
        return cv2.GaussianBlur(l, (0, 0), .25 * to) - cv2.GaussianBlur(l, (0, 0), 3 * to)
    a, b, out = firm(new.rgb), firm(old.rgb), []
    top = lambda p, q_, n: (p - n) / (2 * (p - 2 * q_ + n)) if p - 2 * q_ + n else 0  # the top of a hill through three heights
    for y in range(r + m, b.shape[0] - r - m, round(1.5 * r)):
        for x in range(r + m, b.shape[1] - r - m, round(1.5 * r)):
            t = b[y - r:y + r, x - r:x + r]
            if t.std() < .06 or old.bare[y - r:y + r, x - r:x + r].mean() < .4:
                continue
            c = cv2.matchTemplate(a[y - r - m:y + r + m, x - r - m:x + r + m], t, cv2.TM_CCOEFF_NORMED)
            i, j = np.unravel_index(c.argmax(), c.shape)
            if c[i, j] > .8 and 0 < i < 2 * m and 0 < j < 2 * m:
                out.append(np.hypot(i + top(c[i - 1, j], c[i, j], c[i + 1, j]) - m, j + top(c[i, j - 1], c[i, j], c[i, j + 1]) - m) / to)
    return np.array(out)


def parts(person: str) -> dict:
    f = PICTURES / person / "master/second/index.json"
    return json.loads(f.read_text()).get("parts", {}) if f.exists() else {}


def pair(person: str, name: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """A draft or a finished part, the picture it was drawn over in the same frame, the draft's pixels to a millimetre, and the portrait's own."""
    there, jobs = parts(person), q.read(q.JOBS, {})
    if name in there:
        e = there[name]
        made, px, j = picture(e["file"]), e["px_per_mm"], jobs.get(e["made_as"], {})
    else:
        j = jobs[name]
        e = there.get(j["answers"].rpartition("/")[2], {})
        made, px = picture(f"{j['folder']}/{name}.png"), j.get("px_per_mm") or e["px_per_mm"]
    src = next(iter(j.get("sources") or []), None)
    if name in there and (not src or "drawn_over" not in e):  # the frame in the picture that it lies in
        im = picture(e["from"])
        x0, y0, x1, y1 = e["box"]
    else:
        im = picture(src["file"])
        x0, y0, x1, y1 = np.array(src.get("part") or [0, 0, 1, 1]) * np.tile(im.shape[1::-1], 2)
    over = cv2.warpAffine(im, np.float32([[1, 0, x0], [0, 1, y0]]), (round(x1 - x0), round(y1 - y0)), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return made, over, px, j["portrait_px_per_mm"] if j.get("portrait_px_per_mm") else over.shape[1] / made.shape[1] * px


def compare(person: str, name: str) -> dict:
    made, over, px, own = pair(person, name)
    part = name if name in parts(person) else q.read(q.JOBS, {})[name]["answers"].rpartition("/")[2]
    to = min(own, FINEST)
    w, h = (round(v * to / px) for v in made.shape[1::-1])
    a, b = (Skin(im, (w, h), to) for im in (made, over))
    both, side, far = a.on & b.on, 16.0 if to > 4 else 24.0, moved(a, b)
    spots = {f"{y / to / 10:.0f} cm down, {x / to / 10:.0f} across": (x, y) for y in np.arange(side * to / 2, h, side * to) for x in np.arange(side * to / 2, w, side * to)}
    if part == "face" and (old := crops.face(cv2.resize(over, (1024, round(1024 * h / w)), interpolation=cv2.INTER_AREA))) is not None:
        spots = {n: old[i][:2] * w / 1024 for n, i in PLACES.items()} | spots
    rows, wrong = {}, {}
    for n, (x, y) in spots.items():
        new, old = a.at(x, y, side, both), b.at(x, y, side, both)
        if not new or not old or old["dark"] > BLACK:
            continue
        off = {"marks": (new["marks"] - old["marks"]) / max(old["marks"] * THIRD, FEW), "dark": (new["dark"] - old["dark"]) / max(old["dark"] * THIRD, FAINT), **{c: (new["lab"][i] - old["lab"][i]) / COLOUR[i] for i, c in enumerate("Lab")}}
        rows[n] = {"marks": [round(old["marks"], 1), round(new["marks"], 1)], "dark": [round(old["dark"], 3), round(new["dark"], 3)], "lab": [round(float(v), 1) for v in new["lab"] - old["lab"]], "off": {c: round(float(v), 2) for c, v in off.items()}}
        if bad := [f"{c} {rows[n][c][0]} -> {rows[n][c][1]}" if c in ("marks", "dark") else f"{c} {rows[n]['lab']['Lab'.index(c)]:+}" for c, v in off.items() if abs(v) > 1]:
            wrong[n] = ", ".join(bad)
    every = [abs(v) for r in rows.values() for v in r["off"].values()]
    gone = float((far > max(MOVED, .75 / to)).mean()) if len(far) else 0.0  # a coarse picture says no more than to three quarters of its pixel
    return {"name": name, "part": part, "scale": round(to, 2), "at": {n: [round(float(v) / to, 2) for v in xy] for n, xy in spots.items()}, "places": rows, "wrong": wrong,
            "moved_mm": [round(float(np.percentile(far, v)), 2) for v in (50, 90)] if len(far) else None, "gone": round(gone, 3),
            "off": round(float(np.mean(every)), 2) if every else 9.9, "passes": bool(rows) and gone <= SOME and len(wrong) <= max(1, SOME * len(rows))}


CELL, THREADS = 512, (4, 14)  # pixels: the pieces in which threads are looked for, and how far apart they may lie


def threads(f: np.ndarray, axis: int) -> np.ndarray:
    """How strongly each line of a spectrum stands out that is an even pattern of threads across the whole piece: 1 where it does not."""
    n, a = CELL, np.abs(f)
    k = np.arange(n // THREADS[1], n // THREADS[0] + 1)
    line, near = [0, 1, 2, -1, -2], [*range(5, 14), *range(-13, -4)]  # threads run straight up or straight across; natural skin has as much a few steps beside that direction
    a = a if axis else a.T
    level = np.median(np.abs(a[np.ix_(near, k)]), 0)
    level = cv2.GaussianBlur(level[None].astype(np.float32), (0, 0), 6)[0]
    out = np.ones(a.shape, np.float32)
    out[np.ix_(line, k)] = np.maximum(a[np.ix_(line, k)] / np.maximum(level, 1e-9), 1)
    return out if axis else out.T


def unwoven(im: np.ndarray, px: float) -> tuple[np.ndarray, list[float]]:
    """The model lays a faint pattern of straight threads over smooth skin, eight or nine pixels apart, whatever it is shown. This takes exactly those lines out of the spectrum and leaves all else.
    Also returns how much light the threads took on bare skin before and after, in per cent."""
    from . import graft
    from .pigment import skin
    h, w = im.shape[:2]
    if min(h, w) < CELL:  # only in a rehearsal
        return im, [0.0, 0.0]
    on = cv2.resize(skin(cv2.resize(im, (w // 8, h // 8), interpolation=cv2.INTER_AREA), px / 8), (w, h), interpolation=cv2.INTER_LINEAR)
    l, n, win = graft.light(im), CELL, np.sqrt(np.outer(*[np.hanning(CELL + 1)[:-1]] * 2)).astype(np.float32)
    fine = np.clip(l - cv2.GaussianBlur(l, (0, 0), THREADS[1]), -.15, .15) * on[..., None]  # threads are faint: outlines stay out and moles and lashes are cut down, or they would leave lines of their own
    off, was, left, seen = np.zeros_like(l), 0.0, 0.0, 0
    ys, xs = (sorted({*range(0, v - n + 1, n // 2), v - n}) for v in (h, w))
    lap = np.zeros((h, w), np.float32)
    for y in ys:
        for x in xs:
            s = np.s_[y:y + n, x:x + n]
            lap[s] += win ** 2
            if on[s].mean() < .3:
                continue
            f = np.fft.fft2(fine[s] * win[..., None], axes=(0, 1))
            g = f.mean(-1)
            much = np.maximum(threads(g, 1), threads(g, 0))
            much = np.maximum(much, np.roll(much[::-1, ::-1], (1, 1), (0, 1)))  # a real picture has a mirrored spectrum
            keep = np.where(much > 2.5, 1 / much, 1)
            d = np.fft.ifft2(f * (keep - 1)[..., None], axes=(0, 1)).real
            off[s] += d * win[..., None]
            if on[s].mean() > .95:
                e = lambda k: float((np.abs(g[k]) ** 2).sum()) / (win ** 2).sum() / n ** 2
                was, left, seen = was + e(much > 2.5), left + float((np.abs(g * keep)[much > 2.5] ** 2).sum()) / (win ** 2).sum() / n ** 2, seen + 1
    out = graft.picture(l + off / np.maximum(lap, 1e-3)[..., None] * on[..., None])
    return out, [round(100 * float(np.sqrt(v / max(seen, 1))), 2) for v in (was, left)]


def toned(person: str, name: str) -> str:
    """What the model did to the picture as a whole, undone: skin a little redder with every edit, and its threads. The draft <name>_toned has the portrait's own colour again, where that changes
    slowly, and keeps everything finer."""
    from . import graft
    from .pigment import skin
    made, over, px, _ = pair(person, name)
    h, w = made.shape[:2]
    size = (round(w / px * 2), round(h / px * 2))  # two pixels to a millimetre
    a, b = (cv2.resize(im, size, interpolation=cv2.INTER_AREA if size[0] < im.shape[1] else cv2.INTER_CUBIC) for im in (made, over))
    on = (np.minimum(skin(a, 2), skin(b, 2)) > .7).astype(np.float32)[..., None]
    off = (graft.light(b) - graft.light(a)) * on
    g = lambda v: cv2.GaussianBlur(v, (0, 0), TONE * 2).reshape(*v.shape[:2], -1)
    mean, share = off.sum((0, 1)) / max(float(on.sum()), 1), np.clip(g(on) * 3, 0, 1)
    slow = g(off) / np.maximum(g(on), 1e-3) * share + mean * (1 - share)
    # up to the very edge of the skin, and not a step into white, grey or the eyes: those keep the colour they were drawn in
    soft = cv2.GaussianBlur(a, (0, 0), 1).astype(np.float32)
    coloured = np.clip((1 - soft.min(-1) / np.maximum(soft.max(-1), 1) - .08) / .1, 0, 1)
    near = cv2.GaussianBlur(cv2.dilate(on, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))), (0, 0), 2)
    out, lines = unwoven(graft.picture(graft.light(made) + cv2.resize((slow * (near * coloured)[..., None]).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)), px)
    new, j = f"{name}_toned", q.read(q.JOBS, {})[name]
    to = PICTURES / j["folder"] / f"{new}.png"
    Image.fromarray(out).save(to, compress_level=4)
    Image.fromarray(out).resize((w // 2, h // 2), Image.LANCZOS).save(to.with_name(f"{new}_half.png"), compress_level=4)
    with q.opened(q.JOBS, {}) as jobs:
        jobs[new] = {**{k: v for k, v in j.items() if k not in ("machine", "sent", "whole", "tries")}, "name": new, "state": "made", "toned": {"from": name, "slower_than_mm": TONE, "log_light": [round(float(v), 3) for v in mean], "threads_pct_before_after": lines}}
    return new


def ranked(person: str, names: list[str]) -> list[dict]:
    return sorted((compare(person, n) for n in names), key=lambda r: (not r["passes"], len(r["wrong"]) / max(len(r["places"]), 1), r["off"]))


def take(person: str, part: str) -> bool:
    """The best draft of a part that passes goes under its final name. Without one two more are asked for. False: there were TRIES already."""
    from . import neck, pigment, second
    jobs, there = q.read(q.JOBS, {}), parts(person).get(part, {}).get("made_as")
    mine = {n: j for n, j in jobs.items() if j.get("person") == person and j.get("answers") == f"master/second/{part}" and "toned" not in j and "px_per_mm" in j and j["state"] != "not needed"}  # drawn in this way, not in an older one
    if any(j["state"] in ("new", "sent") for j in mine.values()):
        print(f"{part}: still to be drawn")
        return True
    drawn = [n for n, j in mine.items() if j["state"] == "made" and (PICTURES / j["folder"] / f"{n}.png").is_file()]
    some = ranked(person, [toned(person, n) for n in drawn])
    good = [r for r in some if r["passes"]]
    f = PICTURES / person / "master/second/agrees.json"
    log = q.read(f, {})
    log[part] = {r["name"]: {"passes": r["passes"], "squares_off": len(r["wrong"]), "of": len(r["places"]), "off": r["off"], "moved_mm_median_9_in_10": r["moved_mm"], "wrong": r["wrong"]} for r in some}
    for r in some:
        print(told(r))
    if good:
        best = next((r["name"] for r in good if there and there.removesuffix("_joined") == r["name"]), good[0]["name"])
        log[part]["taken"] = best
        pigment.save(person, part, neck.join(person, best) if part == "neck" else best)
        print(f"{part}: {best}")
    f.write_text(json.dumps(log, indent=1))
    if good:
        return True
    if len(mine) < TRIES:
        more = [second.job(person, part, n) for n in range(TRIES) if second.job(person, part, n)["name"] not in jobs][:2]
        q.add(more)
        print(f"{part}: none passes. Asked for {len(more)} more: " + " ".join(j["name"] for j in more))
        return True
    print(f"{part}: none of {len(mine)} passes. The nearest is {some[0]['name']}. Look at it, and at the words. To take it all the same: pigment {person} {part} {some[0]['name']}" if some else f"{part}: nothing was drawn")
    return False


def sheet(person: str, results: list[dict], file: str, wide: float = 22, cell: int = 330) -> None:
    """The portrait and each close-up beside it, place under place at one scale, with the numbers under each."""
    from PIL import ImageDraw
    some = [n for n in SHOW if any(n in r["places"] for r in results)] or list(results[0]["places"])[:4]
    cols = [("portrait", None)] + [(r["name"], r) for r in results]
    im = Image.new("RGB", (len(cols) * (cell + 6), 20 + (len(some) + 1) * (cell + 46)), "white")
    d = ImageDraw.Draw(im)
    for c, (name, r) in enumerate(cols):
        made, over, px, _ = pair(person, (r or results[0])["name"])
        a = made if r else cv2.resize(over, made.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        X, own = c * (cell + 6), json.loads(json.dumps((r or results[0])["at"]))
        d.text((X + 2, 4), name.removeprefix(f"{person}_") + ("" if not r else f"  {len(r['wrong'])} wrong, {r['off']}"), fill="black")
        small = Image.fromarray(a)
        small.thumbnail((cell, cell))
        im.paste(small, (X + (cell - small.width) // 2, 20))
        for k, n in enumerate(some, 1):
            Y, half = 20 + k * (cell + 46), round(wide / 2 * px)
            if n not in own:
                continue
            x, y = (round(v * px) for v in own[n])
            tile = cv2.copyMakeBorder(a, half, half, half, half, cv2.BORDER_REPLICATE)[y:y + 2 * half, x:x + 2 * half]
            im.paste(Image.fromarray(cv2.resize(tile, (cell, cell), interpolation=cv2.INTER_AREA)), (X, Y))
            p, i = (r or results[0])["places"].get(n), 1 if r else 0
            if p:
                d.text((X + 2, Y + cell + 2), f"{n}: {p['marks'][i]:.0f} marks a cm2, darkest {p['dark'][i]:.2f}\n" + (f"colour L {p['lab'][0]:+} a {p['lab'][1]:+} b {p['lab'][2]:+}" if r else ""), fill="black")
    im.save(file, quality=90)
    print(file, im.size)


def told(r: dict) -> str:
    mean = lambda what, i: np.mean([p[what][i] for p in r["places"].values()]) if r["places"] else float("nan")
    return (f"{r['name']} at {r['scale']} px/mm: {'passes' if r['passes'] else 'DOES NOT PASS'}, {len(r['wrong'])} of {len(r['places'])} squares off, {r['off']} of what is allowed on average\n"
            f"   marks a cm2 {mean('marks', 0):.1f} -> {mean('marks', 1):.1f}, darkest hundredth {mean('dark', 0):.3f} -> {mean('dark', 1):.3f}, colour " + " ".join(f"{c} {mean('lab', i):+.1f}" for i, c in enumerate("Lab"))
            + (f", moved {r['moved_mm'][0]} mm, 9 in 10 less than {r['moved_mm'][1]}" + (f"; {100 * r['gone']:.0f} % OF THE WINDOWS MOVED TOO FAR" if r["gone"] > SOME else "") if r["moved_mm"] else "") + "".join(f"\n   {n}: {v}" for n, v in list(r["wrong"].items())[:6]))


def main() -> None:
    a = sys.argv[1:]
    person = a[0]
    people.said(person)
    if len(a) > 2 and a[1] == "take":
        done = [take(person, part) for part in a[2:]]
        raise SystemExit(0 if all(done) else 1)
    if "--tone" in a:
        print("\n".join(toned(person, n) for n in a[1:] if not n.startswith("--")))
        return
    names = (a[a.index("--parts") + 1].split(",") if "--parts" in a else []) + [n for i, n in enumerate(a) if i and not n.startswith("--") and a[i - 1] not in ("--parts", "--sheet")]
    some = ranked(person, names)
    print("\n".join(told(r) for r in some))
    if "--sheet" in a:
        sheet(person, sorted(some, key=lambda r: names.index(r["name"])), a[a.index("--sheet") + 1])


if __name__ == "__main__":
    main()
