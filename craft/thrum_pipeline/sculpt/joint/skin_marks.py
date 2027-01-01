"""Freckles, moles and the dark mouths of pores as somebody's sharp portraits have them: each as deep, as wide and as soft as it is there.

The flat map of the head (wrap.py) holds its marks cut out by a threshold, all small ones about equally dark and with hard rims; laid down like that they look printed. Here they are read once more
from the portraits themselves, through the places that wrap.py found (`wrap/places.npz`): how much darker the skin is at a mark than beside it, with the camera's curve taken out. What is
long and thin is a line or a hair, not a mark. The skin under each mark goes on as it is beside it.

    python -m thrum_pipeline.sculpt.joint.skin_marks workspace/joint/<ws> --tag <tag> --pictures workspace/studies/pictures/<who>/master/second [--look <picture>]

Leaves <ws>/<tag>/close/soft_marks.npz, which skin.py takes instead of the map's own: `lost` (light lost in blue, natural log, as the skin loses it), `under` (0 to 1: where the map's own colour is
to be filled from beside) and `sure`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from . import film
WAY = np.float32([0.48, 0.75, 1.0])  # what a freckle takes from red, green and blue
FIRST = "face"  # what this one shows counts; the others tell of places that it doesn't see
SEES = (0.05, 0.14)  # from how squarely on a picture is believed, and wholly believed
FAINT, LONG = 0.045, 2.4  # a mark takes at least so much light, natural log; and is at most so many times as long as wide
DROP = (0.75, 1.1)  # millimetres across: smaller ones are drops, larger ones have a shape of their own
STEP = (1.0, 1.4)  # points of the picture for each tenth of a millimetre of skin: from where on it is believed, and wholly
LARGE = (0.68, 0.84)  # the same for marks of a millimetre and a half and more: a real one of that size takes three fifths. The groove above a lip is dark too, but in all colours
HOLLOW = (0.04, 0.12)  # millimetres that a place lies below the skin some millimetres round it: from where on it is a groove (above and below the lips, beside the nose), and surely
SHADE = (0.82, 0.98)  # what takes so much of red for each part of blue is all mark, or no mark at all but shade


def grooves(folder: Path, size: int) -> np.ndarray:
    """0 to 1 over the head's layout: how surely a place lies in a groove of the sculpt, or at the edge of a lip."""
    from scipy import sparse

    from ..sparse_multires import compute_vertex_normals
    from .detail import Fine
    from .model import Skin
    from .wrap import Flat

    skin = Skin()
    fine, x = Fine(skin), np.load(folder / "detail_rest.npy").astype(np.float64)
    n, t = compute_vertex_normals(x, fine.tris), fine.tris
    i, j = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]), np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    near = sparse.coo_matrix((np.ones(2 * len(i)), (np.concatenate([i, j]), np.concatenate([j, i]))), shape=(len(x),) * 2).tocsr()
    near.data[:] = 1
    near = sparse.diags(1 / np.maximum(np.asarray(near.sum(1)).ravel(), 1)) @ near
    apart = float(np.median(np.linalg.norm(x[t[:, 0]] - x[t[:, 1]], axis=1)[np.asarray(fine.P @ np.asarray(skin.groups["head"], float))[t[:, 0]] > 0.5]))
    soft = x.copy()
    for _ in range(int(round((0.004 / apart) ** 2))):  # as if blurred over four millimetres
        soft = 0.5 * soft + 0.5 * (near @ soft)
    flat = Flat(skin, fine, x, 1024)
    deep = flat.grid(flat.lerp((((soft - x) * n).sum(1) * 1000).astype(np.float32)))
    lip = flat.grid(flat.lerp(np.clip(fine.P @ (np.asarray(skin.groups["upper_lip"], float) + np.asarray(skin.groups["lower_lip"], float)), 0, 1).astype(np.float32)))
    wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(1.5 / flat.mm) + 1,) * 2)
    out = np.maximum(np.clip((cv2.GaussianBlur(deep, (0, 0), 0.6 / flat.mm) - HOLLOW[0]) / (HOLLOW[1] - HOLLOW[0]), 0, 1), lip)
    return cv2.resize(cv2.dilate(out, wide), (size, size), interpolation=cv2.INTER_LINEAR)


def read(pic: np.ndarray, at: np.ndarray, seen: np.ndarray, known: np.ndarray, open_: np.ndarray, groove: np.ndarray, mm: float, least: float = 1.5 * FAINT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One portrait's marks on the layout. at: where in the picture each place is, 0 to 1. seen: how squarely it is seen. known: marks that wrap.py found, for a first look at the skin between them. open_: where the
    skin is bare, no brow, no lid, no lip. groove: where the skin lies deep, see grooves. least: how dark the middle of a mark has to be.
    Returns the light they take, where they are, and how far the picture is believed."""
    from scipy import ndimage

    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s / mm)
    size = np.float32([pic.shape[1], pic.shape[0]])
    log = cv2.GaussianBlur(np.log(np.maximum(film.scene(film.linear(pic)), 1e-3)).astype(np.float32), (0, 0), 0.8)
    p = at * size - 0.5
    l = cv2.remap(log, p[..., 0], p[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(r / mm)) + 1,) * 2)
    sees = cv2.morphologyEx(seen, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (round(4 / mm) | 1,) * 2))  # highlights and single hairs were left out of it
    sees = np.clip((cv2.erode(sees, np.ones((round(1.0 / mm) | 1,) * 2)) - SEES[0]) / (SEES[1] - SEES[0]), 0, 1)
    # Where skin turns away, a round freckle is a stroke of two points: no picture is believed there about the shape of one.
    step = blur(np.minimum(*(np.linalg.norm(cv2.Sobel(p, cv2.CV_32F, i, 1 - i, ksize=3) / 8, axis=-1) for i in (0, 1))), 1.0) / mm
    sees = blur(sees * np.clip((step * 0.1 - STEP[0]) / (STEP[1] - STEP[0]), 0, 1), 0.5)
    d = l[..., 1:].mean(-1)
    there = cv2.dilate((known > 0.05).astype(np.float32), np.ones((3, 3)))
    for _ in range(2):  # the skin beside the marks: its middle, down hair and lines and all, but for what is clearly a mark
        free = 1 - there
        w = blur(free, 1.0)
        base = blur(d * free, 1.0) / np.maximum(w, 1e-3)
        base[w < 0.05] = blur(d, 1.6)[w < 0.05]
        soft = blur(base - d, 0.10)  # wide enough for the gaps between down hairs to go
        there = cv2.dilate((soft > 2.5 * FAINT).astype(np.float32), disk(0.1))
    texture = np.sqrt(blur((soft * free) ** 2, 1.5) / np.maximum(blur(free, 1.5), 0.02))
    # Every mark has a middle, and what lies round it belongs to the nearest one downhill: so two that touch stay two.
    top = (soft >= cv2.dilate(soft, disk(0.22))) & (soft > np.maximum(least, 2.0 * texture)) & (sees > 0.02)
    middle, n = ndimage.label(top, np.ones((3, 3)))
    middle[soft < 0.3 * FAINT] = -1
    own = ndimage.watershed_ift(np.clip(65535 * (1 - np.clip(soft, 0, 1.2) / 1.2), 0, 65535).astype(np.uint16), middle.astype(np.int32), np.ones((3, 3)))
    own[(own < 0) | (sees <= 0.02)] = 0
    peak = np.zeros(n + 1)
    y, x = np.nonzero(own)
    np.maximum.at(peak, own[y, x], soft[y, x])
    core = soft > 0.5 * peak[own]
    core[own == 0] = False
    y, x = np.nonzero(core)
    k = own[y, x]
    a = np.maximum(np.bincount(k, minlength=n + 1), 1)
    mean = lambda v: np.bincount(k, v, n + 1) / a
    mx, my = mean(x), mean(y)
    xx, yy, xy = mean(x * x.astype(float)) - mx**2 + 1 / 12, mean(y * y.astype(float)) - my**2 + 1 / 12, mean(x * y.astype(float)) - mx * my
    turn = np.sqrt(np.maximum((xx - yy) ** 2 / 4 + xy**2, 0))
    one, two = np.sqrt((xx + yy) / 2 + turn), np.sqrt(np.maximum((xx + yy) / 2 - turn, 1e-3))
    # A line or a fold takes as much from red as from blue. A mark takes less from red, a small one three quarters, a large one half.
    way = [blur(l[..., c] * free, 1.0) / np.maximum(w, 1e-3) - l[..., c] for c in (0, 2)]
    red, blue = (np.bincount(k, (v * soft)[y, x], n + 1) for v in way)
    area = a * mm * mm
    wide = np.clip((np.sqrt(area) - 0.6) / 0.9, 0, 1)
    low, high = (SHADE[i] + (LARGE[i] - SHADE[i]) * wide for i in (0, 1))
    brown = np.clip((high - red / np.maximum(blue, 1e-6)) / (high - low), 0, 1)
    keep = (area > 0.02) & (one / two < LONG) & (area < 9)
    # Beside brows, lids and lips a dark stroke is a hair or a fold; a small round spot is still a freckle, for hers go right up to the hairs of the brow.
    away = cv2.erode((open_ > 0.5).astype(np.uint8), disk(1.6))
    middle_ = np.clip(np.rint(np.nan_to_num(my)).astype(int), 0, len(d) - 1), np.clip(np.rint(np.nan_to_num(mx)).astype(int), 0, d.shape[1] - 1)
    # In a groove lies shade. It is as brown as a freckle, but it is neither small nor round.
    keep &= ((away[middle_] > 0) & (groove[middle_] < 0.5)) | ((one < 1.5 * two) & (area < 0.35) & (peak > (1 + groove[middle_]) * least))
    keep[0] = False
    # A small one is laid down as the drop it is, round or a little oval, of the depth and width it has in the picture: read point by point, it brings along the lines and the down that cross
    # it, and looks frayed. A large one has a shape of its own.
    out, real = np.zeros_like(d), np.clip(base - d, 0, None)
    sizes = np.sqrt(area)
    large = np.clip((sizes - DROP[0]) / (DROP[1] - DROP[0]), 0, 1)
    turned = 0.5 * np.arctan2(2 * xy, xx - yy)
    most = np.zeros(n + 1)
    np.maximum.at(most, k, blur(real, 0.05)[y, x])
    y, x = np.nonzero(own)
    whole = np.bincount(own[y, x], np.where(soft > 0.2 * peak[own], soft, 0)[y, x], n + 1)  # all the light it takes, which no blur changes
    narrow = lambda r: np.sqrt(np.maximum((2 * r) ** 2 - (1.18 * 0.10 / mm) ** 2, (0.12 / mm) ** 2))  # half as deep out there; the blur by a tenth of a millimetre taken out again. Finer than the map no mark can be
    one, two = narrow(one), narrow(two)
    one = np.minimum(one, 1.6 * two)
    deep = np.clip(whole / (1.249 * np.pi * one * two), 0.9 * peak, np.maximum(1.1 * most, 0.9 * peak)) * brown
    for i in np.nonzero(keep & (brown > 0.05) & (large < 1))[0]:
        r1, r2 = one[i], two[i]
        s = int(np.ceil(2.2 * r1)) + 1
        cx, cy = int(round(mx[i])), int(round(my[i]))
        y0, y1, x0, x1 = max(0, cy - s), min(len(d), cy + s + 1), max(0, cx - s), min(d.shape[1], cx + s + 1)
        yy_, xx_ = np.mgrid[y0:y1, x0:x1]
        u, v = xx_ - mx[i], yy_ - my[i]
        c, e = np.cos(turned[i]), np.sin(turned[i])
        q = ((u * c + v * e) / r1) ** 2 + ((v * c - u * e) / r2) ** 2
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], (1 - large[i]) * deep[i] * np.exp(-0.693 * q**1.25))
    big = blur(cv2.dilate((core * (keep & (large > 0))[own] * (brown * large)[own]).astype(np.float32), disk(0.15)), 0.12)
    shape = blur(cv2.morphologyEx(cv2.GaussianBlur(real, (0, 0), 0.6), cv2.MORPH_CLOSE, disk(0.2)), 0.08) * np.clip(big, 0, 1)
    out = np.maximum(out, shape)
    under = np.clip(blur(cv2.dilate((out > 0.3 * FAINT).astype(np.float32), disk(0.12)), 0.1), 0, 1)
    return out / float(WAY[1:].mean()), under, sees


def of_head(folder: Path, pictures: Path, log=print) -> dict:
    """All of the head's marks. folder: <ws>/<tag>."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    places, wrap = np.load(folder / "wrap/places.npz"), np.load(folder / "wrap.npz")
    mm, known = float(places["mm"]), np.nan_to_num(wrap["lost"].astype(np.float32))
    open_ = cv2.morphologyEx(np.nan_to_num(wrap["trust"].astype(np.float32)), cv2.MORPH_CLOSE, np.ones((9, 9)))
    groove = grooves(folder, len(known))
    names = [k[:-3] for k in places.files if k.endswith("_at") and (pictures / f"{k[:-3]}.png").is_file()]
    names.sort(key=lambda k: k != FIRST)
    out, sure, under, first = np.zeros(known.shape, np.float32), np.zeros(known.shape, np.float32), np.zeros(known.shape, np.float32), None
    for name in names:
        pic = np.asarray(Image.open(pictures / f"{name}.png").convert("RGB"))
        m, on, sees = read(pic, places[f"{name}_at"].astype(np.float32) / 65535, places[f"{name}_seen"].astype(np.float32) / 255, known, open_, groove, mm, (2.6 if name == "neck" else 1.5) * FAINT)  # a neck is nearly without: what is hardly there on it is its lines
        both = (sees > 0.9) & (sure > 0.9)  # every picture counts as it is. Where two see the same skin they have to agree, or one of them is wrong
        times = float(m[both].mean() / max(float(out[both].mean()), 1e-6)) if both.sum() > 2e5 else np.nan
        left = (1 - sure) * sees
        out, under, sure = out + left * m, under + left * on, sure + left
        first = first or name
        log(f"[marks] {name}: {int((left > 0.5).sum() * mm * mm / 100)} cm2 of skin, marks on {100 * float(on[left > 0.5].mean()) if (left > 0.5).any() else 0:.1f}% of it" + (f"; where {first} sees them too, they are {times:.2f} times as strong here" if np.isfinite(times) and name != first else ""))
    return {"lost": out, "under": np.clip(cv2.GaussianBlur(cv2.dilate(under, np.ones((3, 3))), (0, 0), 0.8), 0, 1), "sure": sure}


SCALP = 0.175  # of the layout, from its top: forehead and all that lies under the hair above it. The layout is the same for everybody.
REACH = (20.0, 32.0)  # millimetres to which the forehead's pattern goes on under the hair, in full and at all


def under_hair(lost: np.ndarray, colour: np.ndarray, sure: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
    """Marks and the fine pattern of the colour go on beyond the hairline of her portraits. Hair there covers what a hair of another shape, or the wind, lays open: left as it is, the pattern
    ends along an arc. What goes on is the forehead's own, turned over at that arc and moved along it, so that nobody sees the same mark twice side by side."""
    side = len(sure)
    rows = round(SCALP / 0.5 * side)
    s = sure[:rows]
    inside = cv2.GaussianBlur(s, (0, 0), 3.0 / mm) > 0.6
    if not inside.any():
        return lost, colour
    _, label = cv2.distanceTransformWithLabels((~inside).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    y, x = np.nonzero(inside)
    of = np.zeros((label.max() + 1, 2), np.float32)
    of[label[y, x]] = np.stack([x, y], -1)
    edge = cv2.GaussianBlur(of[label], (0, 0), 2.0 / mm)
    here = np.dstack([a.astype(np.float32) for a in np.meshgrid(np.arange(side), np.arange(rows))])
    away = here - edge
    far = np.linalg.norm(away, axis=-1, keepdims=True)
    out = away / np.maximum(far, 1e-3)
    at = edge - away - out * (1.5 / mm) + np.dstack([-out[..., 1], out[..., 0]]) * (9.0 / mm)
    take = lambda a: cv2.remap(a, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=0)
    k = (1 - s) * take(s) * np.clip((REACH[1] - far[..., 0] * mm) / (REACH[1] - REACH[0]), 0, 1)
    lost, colour, c = lost.copy(), colour.copy(), colour[:rows]
    # Moles and the few large freckles that she is known by do not come twice.
    ball = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(r / mm) + 1,) * 2)
    known = cv2.dilate(cv2.morphologyEx(lost[:rows], cv2.MORPH_OPEN, ball(0.35)), ball(0.4)) > 0.06
    lost[:rows] = lost[:rows] * (1 - k) + take(np.where(known, 0, lost[:rows]).astype(np.float32)) * k
    colour[:rows] = c + np.dstack([take(c[..., i] - cv2.GaussianBlur(c[..., i], (0, 0), 3.0 / mm)) for i in range(3)]) * k[..., None]
    return lost, colour


def lay(wrap: dict, soft: dict, takes=WAY) -> dict:
    """The head's flat map with these marks instead of its own. Its colour and marks are light by now, see skin.lost_on_skin. takes: the colour of this person's freckles, on the skin.

    A map whose colour still holds everything the pictures show (`with_marks`) gets back what the marks take, so that both together are as dark as the pictures, down to the soft patch round a
    freckle that is too faint for a mark of its own. In an older one skin goes on under each mark as it is beside it, and that patch is lost."""
    lost, under, sure = (np.nan_to_num(soft[k].astype(np.float32)) for k in ("lost", "under", "sure"))
    if "with_marks" in wrap:
        t, mm = np.float32(takes) / np.float32(takes)[2], float(soft["mm"]) if "mm" in soft else 0.103
        c = np.nan_to_num(wrap["colour"].astype(np.float32)) + (lost * sure * np.clip(np.nan_to_num(wrap["trust"].astype(np.float32)), 0, 1))[..., None] * t
        lost, colour = under_hair(lost * sure, c, sure, mm)
        return wrap | {"lost": lost, "colour": colour, "marks_as_seen": True}
    was = np.nan_to_num(wrap["lost"].astype(np.float32))
    trust = np.clip(np.nan_to_num(wrap["trust"].astype(np.float32)), 0, 1)
    c = np.nan_to_num(wrap["colour"].astype(np.float32))
    # Rims that the threshold left in the colour lie round the old marks as well.
    k = np.maximum(under * sure, cv2.GaussianBlur(cv2.dilate((was > 0.05).astype(np.float32), np.ones((3, 3))), (0, 0), 0.8))
    free = (1 - k) * trust
    w = cv2.GaussianBlur(free, (0, 0), 6.0)
    beside = np.dstack([cv2.GaussianBlur(c[..., i] * free, (0, 0), 6.0) / np.maximum(w, 1e-3) for i in range(3)])
    k = (k * np.clip(w * 20, 0, 1))[..., None]
    lost, colour = under_hair(lost * sure, c * (1 - k) + beside * k, sure, float(soft["mm"]) if "mm" in soft else 0.103)
    return wrap | {"lost": lost, "colour": colour, "marks_as_seen": True}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workspace", type=Path)
    p.add_argument("--tag", required=True)
    p.add_argument("--pictures", type=Path, required=True)
    p.add_argument("--look", type=Path)
    a = p.parse_args()
    folder = a.workspace / a.tag
    if not (folder / "wrap/places.npz").is_file():
        raise SystemExit(f"[marks] {folder}/wrap/places.npz is missing: run wrap.py first. Without it the flat map's own marks are used.")
    got = of_head(folder, a.pictures)
    (folder / "close").mkdir(exist_ok=True)
    np.savez_compressed(folder / "close/soft_marks.npz", mm=np.float32(np.load(folder / "wrap/places.npz")["mm"]), **{k: v.astype(np.float16) for k, v in got.items()})
    strong = got["lost"][got["lost"] > FAINT]
    print(f"[marks] {folder}/close/soft_marks.npz: marks take {np.round(np.quantile(strong, (0.5, 0.9, 0.99)), 2).tolist()} of blue light, natural log (half, nine in ten, 99 in 100 texels of them)")
    if a.look:
        from PIL import Image

        Image.fromarray((255 * np.exp(-2.0 * np.clip(got["lost"], 0, None))).astype(np.uint8)).save(a.look)


if __name__ == "__main__":
    main()
