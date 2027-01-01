"""The dressed twin of a bare sheet: the same photographs with the small grey two-piece of the body scans put on.

The bare sheet is for the programs: normals, depth and skin are read from it, and cloth would be baked into all three. The twin is for whoever looks: the studio shows it while SFW is
on, and nobody has to open the bare one to judge the light, the face, the hands or the skin.

It is drawn from the bare sheet alone, and only the clothing is asked for. A drawing of a drawing always changes a little everywhere, so only the cloth is taken from it and laid on the
sheet itself. Everything that shows skin in the twin is the sheet, pixel for pixel, so what is seen there is true of what the sculpt is made from.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import clay as C, cover
from .sheets import LCM, WEAR, Order, layout, spoken

SHEETS = ("body",)  # the sheets that show skin where the two-piece belongs
SIZES = {"draft": (1664, 2496), "final": (3328, 4992)}  # cloth has no fine detail to lose
LEAST = 0.93  # share of the places where the cloth has to be that are grey in the finished twin
LARGEST = 1.8  # times the clothing. Where the model draws the clay figure in her place, the whole trunk is grey, and that is three to six times as much
WORDS = ("<Picture 1> is a sheet of studio photographs of <Subject 1>.\n"
         f"The target image is the same sheet, photograph for photograph, with one thing added: in the whole figures of the first and the second row she wears {WEAR}. "
         "The faces, the skin, the poses, the light, the places and the sizes of all photographs stay as they are in <Picture 1>. Plain white background.")


# Told in words alone, the model cuts the two pieces as it likes: on Ciara (1 January 2027) they covered 84 % of the places from in front and 55 from the side. Shown on clay figures in a
# second picture, it drew those figures in her place. So the clothing is marked in her own pictures, and the model only has to turn the marks into cloth.
MARKED = ("<Picture 1> is a sheet of studio photographs of <Subject 1>. In the whole figures of the first and the second row, flat grey shapes mark where the clothing is.\n"
          f"The target image is the same sheet with photographed clothing in place of the flat shapes, in exactly their cut: {WEAR}, with its hems and the soft shading of cloth on a body. "
          "Everything else stays as it is in <Picture 1>: the faces, the skin, the poses, the light, the places and the sizes of all photographs. Plain white background.")


def order(said: dict, picture: Path, size: str, seed: int, mark: bool = False) -> Order:
    """What to draw for the finished picture of a bare order. `mark`: `picture` is the one in which the clothing is marked (marked())."""
    w, h = SIZES[size]
    k = w / said["width"]
    fields = [{**f, **{n: round(f[n] * k) for n in ("x", "y", "w", "h")}} for f in said["fields"]]
    given = [{"label": "sheet", "path": str(picture), "why": "the sheet itself, with the place of the clothing marked" if mark else "the bare sheet itself; only the clothing is added"}]
    return Order(said["sheet"], f"{said['name']}_grey", w, h, seed, spoken(MARKED if mark else WORDS, said["settings"]["clay"].get("frame")), given, dict(LCM), fields)


def marked(bare: Path, said: dict, wider_mm: float, tall: int | None = None) -> Image.Image:
    """The bare sheet, `tall` pixels high, with flat grey shapes over it where the two-piece belongs, `wider_mm` larger all round: a drawn figure lies some millimetres beside the mannequin."""
    Image.MAX_IMAGE_PIXELS = None
    cloth = fitted(cloth_of(said), said, maps_of(bare)).astype(np.uint8)
    k = len(cloth) / said["height"]
    for f in said["fields"]:
        x, y, w, h = (round(f[n] * k) for n in ("x", "y", "w", "h"))
        r = 2 * max(1, round(wider_mm / f["mm_per_px"] * k)) + 1
        cloth[y : y + h, x : x + w] = cv2.dilate(cloth[y : y + h, x : x + w], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))
    with Image.open(bare) as im:
        im = im.convert("RGB")
        if tall and tall < im.height:
            im = im.resize((round(im.width * tall / im.height), tall), Image.LANCZOS)
        rgb = np.array(im)
    rgb[cv2.resize(cloth, rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0] = 120
    return Image.fromarray(rgb)


def cloth_of(said: dict, tall: int = 3072) -> np.ndarray:
    """Where the cloth is on a mannequin that wears it, laid out like the sheet."""
    clay = said["settings"]["clay"]
    c = C.clay(clay.get("figure"), clay.get("frame"), clothed=True)
    k = tall / said["height"]
    from .sheets import Field

    fields = []
    for f in said["fields"]:
        d = {**f, **{n: int(round(f[n] * k)) for n in ("x", "y", "w", "h")}, "cx": f["cx"] * k, "cy": f["cy"] * k, "mm_per_px": f["mm_per_px"] / k, "at": tuple(f["at"]), "only": tuple(f.get("only", ()))}
        fields.append(Field(**{n: d[n] for n in Field.__dataclass_fields__ if n in d}))
    return layout(c, fields, round(said["width"] * k), tall)["fabric"]


def maps_of(bare: Path) -> Path:
    """Where the studio keeps the normals and masks of a sheet."""
    return bare.parent / "maps" / bare.stem


ASIDE, UNDER, HEM = 80.0, 130.0, 12.0  # mm the upper piece may be wider and longer on her than on the mannequin, and how far its hem lies below the crease


def fitted(cloth: np.ndarray, said: dict, maps: Path) -> np.ndarray:
    """The clothing cut for her. The mannequin has a middling chest: on a fuller one its upper piece would end above the lower edge and short of the sides. So that piece goes on to where her chest
    ends at the sides, and down for as long as her normals say that the surface looks down. Without normals it is made longer by 45 mm instead."""
    cloth = cloth.copy()
    k = len(cloth) / said["height"]
    for f in (f for f in said["fields"] if f["group"] == "body"):
        x, y, w, h = (round(f[n] * k) for n in ("x", "y", "w", "h"))
        part, mm = cloth[y : y + h, x : x + w], f["mm_per_px"] / k
        n, label, _, centre = cv2.connectedComponentsWithStats(part.astype(np.uint8))
        rows = np.flatnonzero(part.any(1))
        upper = np.isin(label, [i for i in range(1, n) if centre[i][1] < rows.mean()]) if n > 2 else np.zeros((h, w), bool)
        if not upper.any():  # a man wears briefs only
            continue
        new, on, looks_down = upper.copy(), np.ones((h, w), bool), None
        shape = [maps / f"{f['id']}_{what}.png" for what in ("mask", "normal")]
        if all(p.is_file() for p in shape):
            on = cv2.resize(cv2.imread(str(shape[0]), 0), (w, h), interpolation=cv2.INTER_AREA) > 127
            normal = cv2.resize(cv2.imread(str(shape[1])), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1  # blue first: to the viewer, up, to the right
            looks_down = cv2.GaussianBlur(normal[..., 1], (0, 0), 3 / mm) < -0.3
            away = np.zeros((h, w), np.float32)  # mm from the viewer, where it was read
            if (p := maps / f"{f['id']}_depth.npy").is_file():
                away = cv2.resize(np.nan_to_num(np.load(p)).astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            wide = upper.sum(1)
            for r in np.flatnonzero(wide > 0.6 * wide.max()):  # not along the straps
                c = np.flatnonzero(upper[r])
                for a, step in ((c[0], -1), (c[-1], 1)):
                    far = _edge(on[r, a::step], normal[r, a::step, 0], away[r, a::step])
                    if far * mm <= ASIDE:
                        new[r, max(0, a - far) if step < 0 else a : a + 1 if step < 0 else a + far] = True
        low = np.full(w, -1)
        for c in np.flatnonzero(new.any(0)):
            low[c] = np.flatnonzero(new[:, c])[-1]
        low[low < np.percentile(low[low >= 0], 60) - 50 / mm] = -1  # a strap, with the opening for the arm below it
        for c in np.flatnonzero(low >= 0):
            if looks_down is None:
                low[c] += round(45 / mm)
            elif np.cos(np.radians(f["yaw"])) > -0.1 or not upper[:, c].any():  # from behind only what was added at the sides goes down
                below = looks_down[low[c] + 1 : low[c] + round(UNDER / mm), c]
                gap = int(np.argmax(below)) if below[: round(30 / mm)].any() else 0  # the lowest point of the chest, where the surface still looks ahead
                under = below[gap:]
                low[c] += (gap + (int(np.argmin(under)) if not under.all() else len(under)) + round(HEM / mm)) if below[: round(30 / mm)].any() else 0
        c = np.flatnonzero(low >= 0)
        own = np.flatnonzero((low >= 0) & upper.any(0))
        low[c] = np.minimum(low[c], np.interp(c, own, low[own]) + 40 / mm)  # what was added at the sides ends with the rest, and not down along an arm
        for q in c if looks_down is not None else ():
            if not upper[:, q].any():  # nor on to what lies behind her chest there
                a = np.flatnonzero(new[:, q])[-1]
                z = away[a : low[q] + 1, q]
                jump = np.abs(z[3:] - z[:-3]) > 25
                low[q] = min(low[q], a + int(np.argmax(jump)) + 2) if jump.any() else low[q]
        even = np.full(w, -1)
        r = max(3, round(120 / mm)) | 1
        even[c[0] : c[-1] + 1] = cv2.morphologyEx(np.interp(np.arange(c[0], c[-1] + 1), c, low[c]).astype(np.float32)[None], cv2.MORPH_CLOSE, np.ones((1, r), np.uint8), borderType=cv2.BORDER_REPLICATE)[0]
        for q in c:
            new[np.flatnonzero(new[:, q])[-1] : even[q] + 1, q] = True
        part |= new & on
    return cloth


WAIST = 45.0  # mm: the model likes briefs that sit lower than the mannequin's


def needed(cut: np.ndarray, mm: float) -> np.ndarray:
    """The part of a figure's clothing that has to be there however it is cut: without the top of the lower piece."""
    out, rows = cut.copy(), np.flatnonzero(cut.any(1))
    if not len(rows):
        return out
    n, label, _, centre = cv2.connectedComponentsWithStats(cut.astype(np.uint8))
    lower = np.isin(label, [i for i in range(1, n) if centre[i][1] > rows.mean()])
    out[lower & (np.cumsum(lower, 0) * mm <= WAIST)] = False
    return out


def _edge(on: np.ndarray, ahead: np.ndarray, away: np.ndarray) -> int:
    """How far it is, going outward, to where the body ends, or turns away and something else begins behind or before it."""
    most = len(on) if on.all() else int(np.argmin(on))
    if most < 4:
        return most
    turned = np.minimum.accumulate(ahead[:most])
    other = (turned < 0.5) & (ahead[:most] > turned + 0.15)
    other[3:] |= np.abs(away[3:most] - away[: most - 3]) > 25  # mm, over three pixels
    return int(np.argmax(other)) if other.any() else most


def _follow(bare: np.ndarray, drawn: np.ndarray, cloth: np.ndarray) -> np.ndarray:
    """`drawn` moved so that its figure lies on that of `bare`. Under the cloth, where the two cannot be compared, the movement is carried on from around it."""
    g = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in (bare, drawn)]
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*g, None)
    k = np.ones((9, 9), np.uint8)
    say = ((cv2.dilate(cloth.astype(np.uint8), k) == 0) & (cv2.dilate((np.abs(cv2.Laplacian(cv2.GaussianBlur(g[0], (0, 0), 1.5), cv2.CV_32F)) > 1).astype(np.uint8), k) > 0)).astype(np.float32)
    s = len(bare) / 60
    even = cv2.GaussianBlur(flow * say[..., None], (0, 0), s) / np.maximum(1e-3, cv2.GaussianBlur(say, (0, 0), s))[..., None]
    y, x = np.mgrid[: bare.shape[0], : bare.shape[1]].astype(np.float32)
    return cv2.remap(drawn, x + even[..., 0], y + even[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _cloth(picture: np.ndarray, want: np.ndarray) -> np.ndarray:
    """The garment in a drawn figure: everything grey that hangs together with where the two-piece belongs. Drawn a little larger than the clay's, it is taken as it is, not cut off."""
    tall = len(picture)
    r = lambda share: np.ones((max(3, round(share * tall)) | 1,) * 2, np.uint8)
    on = cover.grey(picture).astype(np.uint8) & cv2.dilate(want.astype(np.uint8), r(.16))
    on = cv2.morphologyEx(cv2.morphologyEx(on, cv2.MORPH_OPEN, r(.002)), cv2.MORPH_CLOSE, r(.010))
    n, label, stats, _ = cv2.connectedComponentsWithStats(on)
    keep = [i for i in range(1, n) if stats[i][4] > 2e-4 * on.size and (want & (label == i)).sum() > .1 * stats[i][4]]
    on = np.isin(label, keep).astype(np.uint8)
    holes = cv2.floodFill(np.pad(on, 1), None, (0, 0), 2)[1][1:-1, 1:-1] == 0  # a seam or a shadow in the middle of the cloth is cloth
    return (on > 0) | holes


MENDED = 0.5  # share of each piece that has to be there from which a hem that ends a little early is made longer with the same cloth


def _laid(rgb: np.ndarray, x: int, y: int, w: int, h: int, d: np.ndarray, want: np.ndarray, must: np.ndarray | None = None) -> np.ndarray:
    """Lay the cloth of `d`, one drawn figure at the working size, on the figure in `rgb`; `want` says where the two-piece belongs, `must` what of it has to be covered. Returns where cloth was laid."""
    b = cv2.resize(rgb[y:y + h, x:x + w], want.shape[1::-1], interpolation=cv2.INTER_AREA)
    d = _follow(b, d, _cloth(d, want))
    on = _cloth(d, want)
    n, label, stats, _ = cv2.connectedComponentsWithStats(must.astype(np.uint8)) if must is not None else (1, None, None, None)
    if n > 1 and all(on[label == i].mean() >= MENDED for i in range(1, n) if stats[i][4] > 0.1 * must.sum()):
        sure = cv2.erode(on.astype(np.uint8), np.ones((7, 7), np.uint8))  # its rim has the white of the ground in it
        gap, share = must & (sure == 0), sure.astype(np.float32)
        weight, middle = cv2.GaussianBlur(share, (0, 0), 0.02 * len(d))[..., None], np.median(d[sure > 0], 0)
        near = (cv2.GaussianBlur(d.astype(np.float32) * share[..., None], (0, 0), 0.02 * len(d)) + 0.02 * middle) / (weight + 0.02)  # far from any cloth it has the colour of all of it
        d = np.where(gap[..., None], near, d).clip(0, 255).astype(np.uint8)
        on |= gap
    soft = cv2.GaussianBlur(cv2.dilate(on.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), .9)
    soft = cv2.resize(soft, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)[..., None]
    big = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    rgb[y:y + h, x:x + w] = (soft * big + (1 - soft) * rgb[y:y + h, x:x + w] + .5).clip(0, 255).astype(np.uint8)
    return on


def _at(a: np.ndarray, box: tuple[int, int, int, int], W: int, H: int, size: tuple[int, int], how: int | None = None) -> np.ndarray:
    """The part of `a` that shows the box of a picture W x H, at the working size."""
    x, y, w, h = box
    u, v = a.shape[1] / W, a.shape[0] / H
    part = a[round(y * v): round((y + h) * v), round(x * u): round((x + w) * u)]
    return cv2.resize(part, size, interpolation=how if how is not None else cv2.INTER_AREA if part.shape[0] > size[1] else cv2.INTER_CUBIC)


def put_on(bare: np.ndarray, drawn: list[np.ndarray], said: dict, cloth: np.ndarray) -> tuple[np.ndarray, dict[str, float], dict[str, float]]:
    """The bare sheet with the clothing of the drawn ones on it, how much of what has to be covered is, and how many times as large as the clothing all is that was taken for it.
    Nothing but the clothing comes from a drawing, so each figure takes it from the first one in which it came out."""
    H, W = bare.shape[:2]
    out, covered, larger, q = bare.copy(), {}, {}, cloth.shape[1] / said["width"]
    for f in (f for f in said["fields"] if f["group"] == "body"):
        x, y, w, h = box = tuple(round(f[n] * W / said["width"]) for n in ("x", "y", "w", "h"))
        k = min(1.0, 1400 / h)  # the cloth is found and placed at this size
        size = (round(w * k), round(h * k))
        want = _at(cloth.astype(np.uint8), box, W, H, size, cv2.INTER_NEAREST) > 0
        u, v, cw, ch = (round(f[n] * q) for n in ("x", "y", "w", "h"))
        must = needed(cloth[v:v + ch, u:u + cw], f["mm_per_px"] / q)
        best = None
        for d in drawn:
            part = bare[y:y + h, x:x + w].copy()
            much = float(_laid(part, 0, 0, w, h, _at(d, box, W, H, size), want, cv2.resize(must.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0).sum() / max(1, want.sum()))
            share = cover.fields_covered(part, must, [(f["id"], 0, 0, cw, ch)]).get(f["id"], 0.0)
            rank = (share >= LEAST and much <= LARGEST, much <= LARGEST, share)
            if best is None or rank > best[0]:
                best = rank, part, much
            if rank[0]:
                break
        (_, _, covered[f["id"]]), out[y:y + h, x:x + w], larger[f["id"]] = best
    return out, covered, larger


CHEST, HIPS = (.20, .30), (.44, .53)  # where the two pieces sit, as shares of the figure's height from the top
ACROSS = {"front": (.40, .40), "side": (.40, .22), "back": (0, .40)}  # how far the cloth goes across the trunk there at least: from the side an arm hides some of it, from behind the hair may hide the upper piece


def worn(rgb: np.ndarray, on: np.ndarray, chest: bool, view: str = "front") -> bool:
    """Does this one figure (`on`: its pixels) wear the two pieces? In both bands the cloth has to go across the trunk, not only hang from it."""
    g, ys = cover.grey(rgb) & on, np.flatnonzero(on.any(1))
    top, tall = ys[0], np.ptp(ys)
    legs = np.flatnonzero(on[top + int(.60 * tall): top + int(.68 * tall)].any(0))  # as wide as the thighs; the arms are further out
    wide = max(8, np.ptp(legs)) * .8
    across = lambda band: float(np.percentile(g[top + int(band[0] * tall): top + int(band[1] * tall)].sum(1), 80)) / wide
    upper, lower = ACROSS[view]
    return across(HIPS) > lower and (not chest or not upper or across(CHEST) > upper)


def dress(bare: np.ndarray, drawn: np.ndarray, figures: dict[str, tuple[int, int, int, int]], *, chest: bool = True) -> np.ndarray | None:
    """A picture with whole figures (view -> x, y, w, h) and the clothing of its drawn twin laid on; nothing if a figure would not be dressed.

    Here no mannequin says where the clothing belongs, only the height at which it is worn."""
    H, W = bare.shape[:2]
    out = bare.copy()
    for view, (x, y, w, h) in figures.items():
        pad = round(.02 * h)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        box = (x0, y0, min(W, x + w + pad) - x0, min(H, y + h + pad) - y0)
        k = min(1.0, 1400 / box[3])
        size = (round(box[2] * k), round(box[3] * k))
        d = _at(drawn, box, W, H, size)
        lab = cv2.cvtColor(d.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        on = np.linalg.norm(lab - np.median(np.concatenate([lab[:, :3].reshape(-1, 3), lab[:, -3:].reshape(-1, 3)]), 0), axis=2) > 7
        want, tall = np.zeros(size[::-1], bool), h * k
        for a, b in (CHEST, HIPS) if chest else (HIPS,):
            want[round((y - y0) * k + a * tall): round((y - y0) * k + b * tall)] = True
        _laid(out, *box, d, want & on)
        if not worn(_at(out, box, W, H, size), on, chest, view):
            return None
    return out


def check(got: dict[str, float], said: dict, larger: dict[str, float] | None = None) -> dict:
    names = {f["id"]: f["label"] for f in said["fields"]}
    rows = [{"id": "covered", "title": "Dressed", "field": n, "value": round(v, 3), "limit": LEAST, "ok": v >= LEAST, "meaning": f"{names[n]}: {100 * v:.0f} % of the places the underwear has to cover are covered."} for n, v in got.items()]
    rows += [{"id": "larger", "title": "Skin", "field": n, "value": round(v, 2), "limit": LARGEST, "ok": v <= LARGEST, "meaning": f"{names[n]}: {v:.1f} times as much is grey as the clothing takes up. Above {LARGEST}, clay was drawn in place of her skin."} for n, v in (larger or {}).items()]
    return {"ok": len(got) == sum(f["group"] == "body" for f in said["fields"]) and all(r["ok"] for r in rows), "checks": rows}


def finish(bare: Path, drawn: list[Path], said: dict, out: Path) -> dict:
    """Lay the cloth on and check it. A twin that does not pass is not written."""
    a, *b = (np.asarray(Image.open(p).convert("RGB")) for p in (bare, *drawn))
    got, covered, larger = put_on(a, b, said, fitted(cloth_of(said), said, maps_of(bare)))
    report = check(covered, said, larger)
    if report["ok"]:
        Image.fromarray(got).save(out, compress_level=3)
    return report


def said_of(folder: Path, name: str) -> dict:
    return json.loads((folder / f"order_{name}.json").read_text())
