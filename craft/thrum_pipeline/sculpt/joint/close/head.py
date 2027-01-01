"""One head from three portraits: every place belongs to one picture, because the pores of two pictures never fall on each other. The front has what it sees squarely, a side what lies beside
that, and the front once more what no side sees. Where no
picture sees the skin (under hair, behind a fold, on the neck) it gets none: what is not in her pictures is not made up, it has to be photographed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy import fft

from ..relief import STEP
from . import face
from .face import LIDS, LIPS, disk, smooth
from .fast import backward, forward
from .gauge import Lacks
from .portrait import VIEWS, Portrait
from .solve import DEEP

SOFTER = 0.36  # texels: how much a picture is smoothed before it is laid on the head, so that nothing finer than a texel flickers
LIFT = 2.2  # the page takes slopes over two texels, which swallows fine waves: at most this much is made good beforehand
SMOOTHEST, USUAL = 0.38, 0.8  # roughness: the smoothest skin against usual; and what the solver calls usual
SHARE = 0.5  # freckles: half from these pictures, half from the freckle map, which knows each of them from several views
FINE = 3.0  # mm: broader patches stay as the freckle map has them
ENDS = 6.0  # mm over which it runs out at the hairline and on the neck, where the last picture ends
FINER, STRIP = 2.5, 1024  # eyes and mouth once more: so many times finer, in a strip so many texels high below the head's relief
PANES = ((LIDS[0], 896), (LIDS[1], 896), (LIPS, 1280))  # round what, and how wide in that strip; together as wide as the relief


def usual(ws: Path, tag: str) -> dict[str, np.ndarray]:
    """How rough skin usually is at every place of the head's window, and how many mm a texel of the page's relief is there: what skin.py's gloss_of needs of the body. And where in space the sculpt
    has every place of the layout's first quarter (metres; not a number where there is no skin)."""
    from ..skin import CLOSE, CLOSE_TEXELS, Body, layout_scale

    body = Body()
    body.texels(2048)
    x = np.load(ws / tag / "detail_rest.npy")[: len(body.x)].astype(np.float64)
    a, c, d = (round(v * 2048) for v in CLOSE)
    f = body.paint(np.column_stack([body.shine[:, 1], layout_scale(body, x), x - x.mean(0), np.ones(len(x))]), 2048)
    place = np.where(f[:1024, :1024, 5:6] > 0.999, f[:1024, :1024, 2:5], np.nan).astype(np.float32)
    f = f[c : c + d, a : a + d, :2]
    f = cv2.resize(f, (CLOSE_TEXELS // 2,) * 2, interpolation=cv2.INTER_CUBIC)
    return {"rough": f[..., 0].astype(np.float32), "mm": np.maximum(f[..., 1] * CLOSE[2] / CLOSE_TEXELS, 0.03).astype(np.float32), "window": np.float32(CLOSE), "place": place}


def texels(usual_: dict[str, np.ndarray], places) -> np.ndarray:
    """How many mm a texel of places.npz is, for every second one: the layout stretches the face, most of all in its middle."""
    n = places["face_seen"].shape[0]
    left, top, side = usual_["window"]
    k = usual_["mm"].shape[0]
    yy, xx = np.mgrid[0:n:2, 0:n:2].astype(np.float32)
    at = lambda v, first: ((v + 0.5) / n * 0.5 - first) / side * k - 0.5
    mm = cv2.remap(usual_["mm"], at(xx, left), at(yy, top), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return mm * (0.5 / n) / (side / (2 * k))


def in_sight(at: np.ndarray, size: tuple, seen: np.ndarray, place: np.ndarray, open_: np.ndarray | None = None) -> np.ndarray:
    """How well a picture sees every place of the head, by the sculpt alone: from 0 at the rim to 1 where skin faces the camera, and 0 behind something else. wrap.py's `seen` serves colour and leaves
    out highlights and single hairs. Relief shows best in a highlight, and hair is the solver's business.

    at: where the picture has every place, in pixels. size: of the picture, height first. seen: wrap.py's, 0 to 1, which only helps to find the camera. place: `usual`. open_: where nothing is asked about what lies in front. All of the same size."""
    known = np.isfinite(place).all(2)
    sure = known & (seen > 0.6)
    if sure.sum() < 1000:
        return seen
    x = np.nan_to_num(place)
    some = np.flatnonzero(sure)[:: max(1, int(sure.sum()) // 6000)]
    h = np.hstack([x.reshape(-1, 3)[some], np.ones((len(some), 1), np.float32)]).astype(np.float64)
    right, down = np.linalg.lstsq(h, at.reshape(-1, 2)[some].astype(np.float64), rcond=None)[0].T[:, :3]  # what way in space leads there in the picture
    towards = np.cross(right, -down)
    towards = (towards / np.linalg.norm(towards)).astype(np.float32)  # to the camera, which is far enough away for one direction to do
    far = -(x @ towards)
    turn = np.cross(np.gradient(x, axis=1), np.gradient(x, axis=0))
    facing = (turn @ towards) / np.maximum(np.linalg.norm(turn, axis=2), 1e-15)
    facing *= np.sign(np.median(facing[sure]))
    both = sure[:, 1:] & sure[:, :-1]
    along = lambda v: np.linalg.norm(np.diff(v, axis=1), axis=2)[both]
    cell = 0.001 * float(np.median(along(at) / np.maximum(along(x), 1e-9)))  # pixels to a millimetre
    q = np.floor(at / cell).astype(int)
    within = ((q >= 0) & (at < np.array(size[::-1]))).all(2)
    first = np.full([int(v / cell) + 2 for v in size], 1e3, np.float32)  # what is nearest to the camera in every square millimetre of the picture
    on = known & within
    np.minimum.at(first, (q[on][:, 1], q[on][:, 0]), far[on])
    first = cv2.erode(first, np.ones((3, 3), np.uint8))
    clear = np.zeros(known.shape, bool)
    clear[on] = far[on] < first[q[on][:, 1], q[on][:, 0]] + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing[on], 0, 1) ** 2)
    if open_ is not None:
        clear |= on & open_
    return np.where(clear, np.clip((facing - 0.12) / 0.6, 0, 1), 0).astype(np.float32)


def sights(places, usual_: dict[str, np.ndarray], key: str, size: tuple[int, int], marks: np.ndarray | None = None) -> np.ndarray:
    """`in_sight` for one picture, as fine and in the same form as the merge step's own `<picture>_seen`. marks: the landmarks of the face in it, if it shows both eyes. The sculpt's upper lid is
    tucked in behind the fold above it, on the page and in the picture it is in full view (web/lab/eyes/lids.js)."""
    n, place = places[f"{key}_seen"].shape[0], usual_["place"]
    k = n // place.shape[0]
    at = places[f"{key}_at"][k // 2 :: k, k // 2 :: k].astype(np.float32) / 65535 * np.float32([size[1], size[0]])
    open_ = None
    if marks is not None:
        mm, h, w = face.mm_of(marks) * STEP, size[0] // STEP, size[1] // STEP
        near = np.minimum(*(face.away((h, w), marks / STEP, lid, mm, False) for lid in LIDS)).astype(np.float32)
        open_ = cv2.remap(near, at[..., 0] / STEP, at[..., 1] / STEP, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=99) < 6
    v = in_sight(at, size, places[f"{key}_seen"][k // 2 :: k, k // 2 :: k].astype(np.float32) / 255, place, open_)
    return np.clip(cv2.resize(v, (n, n), interpolation=cv2.INTER_LINEAR) * 255 + 0.5, 0, 255).astype(np.uint8)


def panes(p: Portrait, at: np.ndarray, seen: np.ndarray, window: np.ndarray, wide: int) -> np.ndarray:
    """Where eyes and mouth lie on the flat head (left, top, right, bottom, in shares of the layout) and in the strip (the same in its texels). at, seen: from `view`; wide: texels of the strip."""
    n, (h, w), left, out = seen.shape[0], (p.size[0] // STEP, p.size[1] // STEP), 0, []
    texel = float(window[2]) / wide / FINER
    for ids, across in PANES:
        near = face.away((h, w), p.marks / STEP, ids, p.mm * STEP, False)
        on = (cv2.remap(near, at[::4, ::4, 0] / STEP, at[::4, ::4, 1] / STEP, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=99) < (0.5 if ids is LIPS else 4.0)) & (seen[::4, ::4] > 0.05)
        _, which, box, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
        y, x = np.nonzero(on & (which == 1 + np.argmax(box[1:, 4])))  # the inner mouth lies elsewhere in the layout but at the same place of the picture
        mid = [float(np.quantile(v, 0.005) + np.quantile(v, 0.995)) / 2 * 4 / n * 0.5 for v in (x, y)]
        u, v = (np.clip(m, window[i] + d, window[i] + window[2] - d) - d for i, (m, d) in enumerate(zip(mid, (across / 2 * texel, STRIP / 2 * texel))))
        out.append((u, v, u + across * texel, v + STRIP * texel, left, 0, left + across, STRIP))
        left += across
    return np.array(out, np.float64)


def finer(v: np.ndarray, pane: np.ndarray, how: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Part of a map of the head (which fills the first quarter of the layout), as fine as the strip."""
    k = v.shape[0] / 0.5
    size = [int(pane[i + 6] - pane[i + 4]) for i in (0, 1)]
    r = [(pane[i + 2] - pane[i]) * k / size[i] for i in (0, 1)]
    m = np.float64([[r[0], 0, pane[0] * k - 0.5 + r[0] / 2], [0, r[1], pane[1] * k - 0.5 + r[1] / 2]])
    return cv2.warpAffine(v, m, size, flags=how | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def view(p: Portrait, places, sight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a picture has every place of the head, in its pixels, and how squarely it sees it."""
    key, mm = VIEWS[p.name], float(places["mm"])
    seen = cv2.morphologyEx(places[f"{key}_seen"], cv2.MORPH_CLOSE, disk(1.2 / mm))  # single hairs and lines were dealt with by the solver
    return places[f"{key}_at"].astype(np.float32) / 65535 * np.float32([p.size[1], p.size[0]]) - 0.5, np.maximum(seen, sight).astype(np.float32) / 255


def lay(p: Portrait, solved: dict[str, np.ndarray], light: np.ndarray, lacks: Lacks | None, at: np.ndarray, lay_mm: float) -> dict[str, np.ndarray]:
    """One picture's maps on the flat head. at: where the picture has every place, in its pixels."""
    x, y = (at - np.float32([p.box[2], p.box[0]])).astype(np.float32).transpose(2, 0, 1)
    get = lambda v, how=cv2.INTER_LINEAR: cv2.remap(v.astype(np.float32), x, y, how, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    softly = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), max(SOFTER * lay_mm / p.mm, 0.25))
    full = lambda v: cv2.resize(v.astype(np.float32), p.use.shape[::-1], interpolation=cv2.INTER_LINEAR)
    rough = np.ones(x.shape, np.float32)
    if p.name == "front":
        r = cv2.GaussianBlur(solved["rough"], (0, 0), 1.0 / p.mm / STEP)
        rough = np.clip(get(full(r)) / USUAL, SMOOTHEST, 1)
    more = np.ones(x.shape, np.float32) if lacks is None else cv2.remap(full(lacks.brown), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    height = solved["height"] if lacks is None else solved["height"] * full(lacks.depth)
    return {"height": get(softly(height), cv2.INTER_CUBIC), "light": get(softly(light)), "rough": rough - 1, "spots": get(softly(p.brown)), "more": more, "carried": get(p.carried), "use": get(cv2.GaussianBlur(p.use, (0, 0), 1.2))}


def owned(owner: np.ndarray, p: Portrait, places) -> np.ndarray:
    """Which skin of a portrait's small picture (STEP) wears relief from this very portrait: 1 there. Only that can it judge, for her pictures do not agree how strong one and the same place is."""
    every = max(1, round(0.7 * STEP * p.mm / float(places["mm"])))
    x, y = on_small(p, places, every, np.nonzero(owner[::every, ::every] == 1 + tuple(VIEWS).index(p.name)))
    out = np.zeros((p.use.shape[0] // STEP, p.use.shape[1] // STEP), np.uint8)
    out[y, x] = 1
    return cv2.morphologyEx(out, cv2.MORPH_CLOSE, disk(2)).astype(np.float32)


def on_small(p: Portrait, places, every: int, texels: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Where these places of the head (every so many texels of its map) lie on a portrait's small picture."""
    at = places[f"{VIEWS[p.name]}_at"][::every, ::every][texels].astype(np.float32) / 65535 * np.float32([p.size[1], p.size[0]]) - np.float32([p.box[2], p.box[0]])
    return tuple(np.clip(at[:, i] / STEP, 0, p.use.shape[1 - i] // STEP - 1).astype(int) for i in (0, 1))


def across(values: list[np.ndarray], a: Portrait, b: Portrait, places) -> list[np.ndarray]:
    """What portrait a says on its small picture, laid on the small picture of portrait b by way of the head; endless where a does not see the place."""
    every = max(1, round(0.7 * STEP * b.mm / float(places["mm"])))
    seen = [places[f"{VIEWS[p.name]}_seen"][::every, ::every] > 90 for p in (a, b)]  # well enough to tell how strong a pattern is
    both = np.nonzero(seen[0] & seen[1])
    (x0, y0), (x1, y1) = (on_small(p, places, every, both) for p in (a, b))
    known = cv2.resize(a.use * (1 - a.carried), (a.use.shape[1] // STEP, a.use.shape[0] // STEP), interpolation=cv2.INTER_AREA)[y0, x0] > 0.8
    out = []
    for v in values:
        w, s = (np.zeros((b.use.shape[0] // STEP, b.use.shape[1] // STEP), np.float32) for _ in range(2))
        w[y1[known], x1[known]], s[y1[known], x1[known]] = 1, v[y0[known], x0[known]]
        near = cv2.GaussianBlur(w, (0, 0), 2)
        out.append(np.where(near > 0.1, cv2.GaussianBlur(s, (0, 0), 2) / np.maximum(near, 1e-6), np.inf).astype(np.float32))
    return out


def ends(trust: np.ndarray, mm: float) -> np.ndarray:
    """From 0 to 1 within ENDS of the border beyond which no picture shows the skin. Holes at eyes, mouth and nostrils keep their edge."""
    n, which, box, _ = cv2.connectedComponentsWithStats((trust < 0.5).astype(np.uint8))
    if n < 2:
        return np.ones_like(trust)
    beyond = which == 1 + np.argmax(box[1:, 4])
    return smooth(cv2.distanceTransform((~beyond).astype(np.uint8), cv2.DIST_L2, 5) * mm / ENDS).astype(np.float32)


def lifted(v: np.ndarray, mm: float) -> np.ndarray:
    """The page takes slopes over two texels, which swallows fine waves: that is made good beforehand."""
    fy, fx = np.abs(fft.fftfreq(v.shape[0], mm)).astype(np.float32)[:, None], fft.rfftfreq(v.shape[1], mm).astype(np.float32)[None]
    f = np.hypot(fx, fy)
    lost = np.sinc(np.minimum(2 * f * mm, 0.96)) * np.exp(-2 * (np.pi * SOFTER * mm * f) ** 2)
    lift = np.minimum(1 / np.maximum(lost, 1e-3), LIFT) * np.exp(-((f * mm / 0.42) ** 8))
    return backward(forward(v, v.shape) * lift, v.shape).astype(np.float32)


def join(portraits: dict[str, Portrait], solved: dict[str, dict], light: dict[str, np.ndarray], lacks: dict[str, Lacks], places, seen_from: dict[str, np.ndarray], usual_: dict[str, np.ndarray], shine: np.ndarray | None, say) -> dict[str, np.ndarray]:
    """The maps of the head, in the format of wrap.py's relief.npz with more in it: light (mm, how deep a place counts for light), spots and spots_more (freckles), owner, carried (0 to 1: how far
    a place shows lines of its neighbours, because a lash or a brow hides its own), and eyes and mouth once more: fine_height, fine_light, and in fine_window where they belong (`panes`).
    seen_from: `sights`."""
    mm, n, window = float(places["mm"]), places["face_seen"].shape[0], usual_["window"]
    at, seen = {}, {}
    for k, p in portraits.items():
        at[k], seen[k] = view(p, places, seen_from[k])
    laid = {k: lay(p, solved[k], light[k], lacks.get(k), at[k], mm) for k, p in portraits.items()}
    where = panes(portraits["front"], at["front"], seen["front"], window, sum(w for _, w in PANES))
    small = [{k: lay(p, solved[k], light[k], lacks.get(k), finer(at[k], one), mm * n / 0.5 * float(one[2] - one[0]) / float(one[6] - one[4])) for k, p in portraits.items()} for one in where]
    keep = ("height", "light")
    total, fine = {k: np.zeros((n, n), np.float32) for k in ("height", "light", "rough", "spots", "more", "carried")}, [{k: np.zeros(one["front"]["use"].shape, np.float32) for k in keep} for one in small]
    left, owner = np.ones((n, n), np.float32), np.zeros((n, n), np.uint8)
    for i, (name, low, wide) in enumerate((("front", 0.60, 0.25), ("west", 0.45, 0.30), ("east", 0.45, 0.30), ("front", 0.28, 0.25))):
        if name not in laid:
            continue
        v = laid[name]
        w = np.minimum(cv2.GaussianBlur(np.minimum(smooth(v["use"]), smooth((seen[name] - low) / wide)), (0, 0), 0.5 / mm) * (v["use"] > 0.02), left)
        left -= w
        owner[w > 0.5] = 1 + i % 3
        for k in total:
            total[k] += w * v[k]
        for one, to, of in zip(where, fine, small):
            for k in keep:
                to[k] += finer(w, one) * of[name][k]
        say(f"{name}: has {float((w > 0.5).sum()) * mm * mm / 100:.0f} cm2 of the head")
    del laid, small
    trust = 1 - left
    whole = lambda v, t=trust: v / np.maximum(t, 0.3) * np.clip(t / 0.3, 0, 1)
    deep = lambda v, t, texel: whole(lifted(v, texel) * np.clip(t * 3, 0, 1), t).astype(np.float32)
    shade = lambda v, t: np.clip(whole(v, t), *DEEP).astype(np.float32)
    strip = {k: np.zeros((STRIP, int(where[-1][6])), np.float32) for k in keep}
    for one, of in zip(where, fine):
        x0, y0, x1, y1 = one[4:].astype(int)
        t = finer(trust, one)
        strip["height"][y0:y1, x0:x1] = deep(of["height"], t, mm * n / 0.5 * float(one[2] - one[0]) / (x1 - x0))
        strip["light"][y0:y1, x0:x1] = shade(of["light"], t)
    height, dark = deep(total["height"], trust, mm), shade(total["light"], trust)
    skin = cv2.resize(np.isfinite(usual_["place"]).all(2).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    say(f"no sharp picture shows {100 * float((skin * (1 - trust)).sum() / max(float(skin.sum()), 1)):.0f}% of the skin on the map of the head: it stays without relief of its own")
    gloss = np.ones((n, n), np.float32) if shine is None else cv2.resize(shine, (n, n), interpolation=cv2.INTER_LINEAR)
    return {"height": height.astype(np.float32), "light": np.clip(dark, *DEEP).astype(np.float32), "trust": (trust * ends(trust, mm)).astype(np.float16), "rough": (1 + cv2.GaussianBlur(total["rough"], (0, 0), 1.2 / mm)).astype(np.float16),
            "shine": gloss.astype(np.float16), "spots": whole(total["spots"]).astype(np.float16), "spots_more": (1 + whole(total["more"]) - np.clip(trust / 0.3, 0, 1)).astype(np.float16), "carried": np.clip(total["carried"], 0, 1).astype(np.float16), "owner": owner,
            "fine_height": strip["height"], "fine_light": strip["light"], "fine_window": where, "window": np.array((0.0, 0.0, 0.5)), "mm": np.float32(mm)}


def freckles(full: np.ndarray, relief: dict, blue: float, had: np.ndarray | None = None) -> np.ndarray:
    """The freckle map of the head with what the sharp pictures say about the finest of them. full: how strong freckles are, on the head's part of the layout; blue: how much light a freckle of
    strength 1 takes from blue (log), which is what relief.npz has them in. had: `spots_more` of the run whose freckles the map carries already; then they only become as strong as this one wants them."""
    n = full.shape[0]
    mm, get = float(relief["mm"]) * relief["trust"].shape[0] / n, lambda k: relief[k].astype(np.float32) if relief[k].shape[0] == n else cv2.resize(relief[k].astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
    w = get("trust" if "height_trust" not in relief else "height_trust")
    if "carried" in relief:
        w = w * (1 - np.clip(get("carried"), 0, 1))  # there nobody has seen a freckle
    w = np.clip(cv2.GaussianBlur(cv2.erode(w, np.ones((5, 5), np.uint8)), (0, 0), 2.0), 0, 1)
    broad = lambda v: face.even(v, w, face.CUT * FINE / mm)
    mine = get("spots") / blue
    base = broad(full)
    fine = (1 - SHARE) * (full - base) + SHARE * (mine - broad(mine)) if had is None else (full - base) / np.maximum(cv2.resize(had.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA), 0.2)
    return full * (1 - w) + w * np.maximum(base + get("spots_more") * fine, 0)


def strip(relief: dict, window: tuple, share: np.ndarray) -> tuple[np.ndarray, dict]:
    """Eyes and mouth as they stand below the face's relief in relief.webp: height and light in mm, two pictures as wide as that one; and what skin.json has to say about them. share: how far the
    relief is this one, over the page's window."""
    n = share.shape[0]
    if "fine_height" not in relief:
        return np.zeros((2, 0, n), np.float32), {}
    out, on = np.stack([relief["fine_height"], relief["fine_light"]]).astype(np.float32), []
    if out.shape[2] != n:
        raise SystemExit(f"the strip of eyes and mouth is {out.shape[2]} texels wide and the page's relief {n}: run thrum_pipeline.sculpt.joint.close once more")
    for one in relief["fine_window"]:
        x0, y0, x1, y1 = (int(v) for v in one[4:])
        x, y, x_, y_ = (float((one[i] - window[i % 2]) / window[2] * n) for i in range(4))
        r = (x_ - x) / (x1 - x0), (y_ - y) / (y1 - y0)
        to = np.float64([[r[0], 0, x - 0.5 + r[0] / 2], [0, r[1], y - 0.5 + r[1] / 2]])
        out[:, y0:y1, x0:x1] *= cv2.warpAffine(share, to, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        on.append([round(x, 3), round(y, 3), round(x_ - x, 3), round(y_ - y, 3), x0, y0, round(1 / r[0], 5)])
    return out, {"face_relief_panes": {"rows": out.shape[1], "of": on}}


def resting(ws: Path, tag: str, file: Path) -> np.ndarray:
    """The broad resting forms (resting/: `height` in mm on the map of the head, plus is out of the skin; perhaps `light`, what a fold loses of it, as a natural logarithm) as the page takes them."""
    from ..resting.flat import Skin
    from ..resting.studio import SIDE, layer

    with np.load(file) as z:
        fit = lambda k: cv2.resize((z[k].astype(np.float32) * z["trust"].astype(np.float32)), (SIDE, SIDE), interpolation=cv2.INTER_CUBIC)
        return layer(Skin.of(usual(ws, tag)["place"], SIDE).slopes(fit("height")), fit("light") if "light" in z.files else np.zeros((SIDE, SIDE), np.float32))


def bare(live: Path, to: Path) -> None:
    """The live skin with the relief of the sharp pictures allowed everywhere, for the questions of answers.py: they are asked of smooth skin that is lit as this relief will be."""
    from PIL import Image

    to.mkdir(parents=True, exist_ok=True)
    for f in live.iterdir():
        if f.is_file():
            shutil.copy(f, to / f.name)
    skin = np.asarray(Image.open(live / "face.webp")).copy()
    skin[..., 2] = 255
    Image.fromarray(skin).save(to / "face.webp", quality=95, alpha_quality=100, method=4, exact=True)
    (to / "skin.json").write_text(json.dumps(json.loads((live / "skin.json").read_text()) | {"face_light": True}))


def dress(relief: dict, live: Path, to: Path, usual_: dict, size: int = 4096, had: np.ndarray | None = None) -> None:
    """A private skin that wears this relief, with everything else as the live one has it: what the studio photographs. The sums are those of skin.py (face_from_wrap, gloss_of)."""
    from PIL import Image

    to.mkdir(parents=True, exist_ok=True)
    for f in live.iterdir():
        if f.is_file():
            shutil.copy(f, to / f.name)
    j = json.loads((live / "skin.json").read_text())
    left, top, side = j["face_window"]
    n, texels = relief["height"].shape[0], j["face_relief_size"]
    r = side / 0.5 * n / texels
    at = np.float32([[r, 0, left / 0.5 * n - 0.5 + r / 2], [0, r, top / 0.5 * n - 0.5 + r / 2]])
    crop = lambda k: cv2.warpAffine(np.nan_to_num(relief[k].astype(np.float32)), at, (texels, texels), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    mm = float(relief["mm"]) * r
    has = cv2.GaussianBlur(cv2.erode(np.clip(crop("trust"), 0, 1), disk(0.3 / mm)), (0, 0), 0.5 / mm)
    level = lambda v: np.clip(np.rint(128 + np.clip(v / 0.2, -1, 1) * 127), 0, 255).astype(np.uint8)
    height, light = np.clip(crop("height") * has, -0.2, 0.2), np.clip(crop("light") * has, -0.2, 0.2)
    wide = lambda k: cv2.resize(usual_[k], (texels, texels), interpolation=cv2.INTER_LINEAR)
    rough, texel = wide("rough"), wide("mm")
    slopes = 0.5 * (cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=1) ** 2 + cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=1) ** 2) / 4 / texel**2
    g = lambda v: cv2.GaussianBlur(v, (0, 0), 6 / float(np.median(texel)))
    below = np.sqrt(np.maximum(rough**2 - g(slopes) / np.maximum(g(has**2), 0.05), 0.25 * rough**2)) * np.clip(crop("rough"), 0.3, 2)
    a, b, c = j["face_gloss_range"]
    gloss = cv2.resize(np.dstack([below / a, np.clip(crop("shine"), 0.2, 2) / b, texel / c]), (texels // 2,) * 2, interpolation=cv2.INTER_AREA)
    exact = {"lossless": True, "quality": 100, "method": 2, "exact": True}  # each colour of these pictures is a picture by itself: storing with loss would blur one into the other
    Image.fromarray(np.clip(np.rint(gloss * 255), 0, 255).astype(np.uint8)).save(to / "face_gloss.webp", **exact)
    more, entry = strip(relief, (left, top, side), has)
    height, light = (np.vstack([level(v), level(m)]) for v, m in ((height, more[0]), (light, more[1])))
    Image.fromarray(np.dstack([height, light, np.full(height.shape, 128, np.uint8)])).save(to / "relief.webp", **exact)
    (to / "skin.json").write_text(json.dumps({k: v for k, v in j.items() if k != "face_relief_panes"} | {"face_light": True} | entry))
    skin = np.asarray(Image.open(live / "face.webp")).copy()
    less = lambda v: cv2.resize(v, skin.shape[1::-1], interpolation=cv2.INTER_AREA)
    skin[..., 2], skin[..., 3] = np.clip(less(has) * 255 + 0.5, 0, 255), np.clip(less(np.clip(crop("shine"), 0.2, 2)) / b * 255 + 0.5, 0, 255)
    Image.fromarray(skin).save(to / "face.webp", quality=95, alpha_quality=100, method=4, exact=True)
    marks = np.asarray(Image.open(live / "marks_fine.webp")).copy()  # one square of the layout in each colour of each layer; the head fills the first of them
    s = marks.shape[1]
    q = n // s
    squares = [(np.s_[y * s : (y + 1) * s, x * s : (x + 1) * s], np.s_[(y * 4 + x) // 4 * s : ((y * 4 + x) // 4 + 1) * s, :, (y * 4 + x) % 4]) for y in range(q) for x in range(q)]
    full = np.zeros((n, n), np.uint8)
    for a_, b_ in squares:
        full[a_] = marks[b_]
    whole = 1.5 * j["marks_range"]  # what 255 stands for
    if had is not None and np.array_equal(had, relief["spots_more"]):
        return
    new = freckles(full.astype(np.float32) / 255 * whole, relief, float(j["freckle_takes"][2]), had) / whole
    new = np.clip(new * 255 + 0.5, 0, 255).astype(np.uint8)
    for a_, b_ in squares:
        marks[b_] = new[a_]
    Image.fromarray(marks).save(to / "marks_fine.webp", **exact)
