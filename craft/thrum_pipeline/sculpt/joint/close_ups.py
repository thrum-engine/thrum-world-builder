"""A head area by area, up close: the picture it was made from, the page, and what the maps say in the same place.

    python -m thrum_pipeline.sculpt.joint.close_ups <id> [--areas lips,nose] [--pictures head_front,…] [--book close_ups] [--skin <another bake>] [--out folder] [--check]

A whole head hides what is wrong with it. Here every area stands beside the full-size picture at the same number of millimetres a pixel, in all pictures that see it well, and under each
pair lie the maps the page has drawn it from, seen by the same camera: colour without light, relief, roughness, shine, how far light gets through, and where the relief comes from a picture at all.
So one can tell at which step a difference comes in: it is in the maps, or the page makes it.

Beside the pictures there are numbers, in report.json and on the screen, and what lies outside LIMITS is named:

  light, tint   how much lighter (L) and redder or yellower (a, b) an area is than in the picture, in the middle of it
  uneven        the same from place to place once that middle is taken out: a pale patch, a rim, a missing shadow
  detail        how strongly light varies within the area, ours over the picture's, for sizes from an eighth of a millimetre up to four
  alike         whether the pattern is the picture's own: 1 the same marks in the same places, 0 other ones

The pictures come from a book of their own, close_ups.json beside targets.json, which `portrait.py --book close_ups.json` writes with the camera and light of the large heads of sheet 6.
Pictures without clothes are for programs only: `--check` gives the numbers and writes no picture.
"""

from __future__ import annotations

import argparse
import gzip
import json
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from . import finished
from .skin_light_page import Page, Places
from .skin_tone import undone

WEB = Path(__file__).resolve().parents[3] / "web/public"
OUT = Path(__file__).resolve().parents[3] / "workspace/studies/close_ups"
AREAS = ("forehead", "brows", "eyes", "nose", "cheeks", "above the lip", "lips", "chin", "jaw", "ears", "neck")
BANDS = ((0.12, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0))  # millimetres
LIMITS = {"light": 2.0, "tint": 1.5, "uneven light": 1.8, "uneven tint": 1.3, "detail": (0.75, 1.33), "alike": 0.35}  # Lab, and shares
AROUND = 5.0  # mm of what lies round an area that its picture shows as well
TILE = 640  # pixels of a map's picture


class Close(Page):
    extra = "&only=skin,eyes,hair,clothing&times=4"


@cache
def body():
    from .skin import Body

    return Body()


@cache
def areas_on(size: int = 2048) -> np.ndarray:
    """The number of the area at every texel of the layout, from 1 on; 0 is the rest of the body."""
    from .skin_origin import joint_shares, PARTS

    b = body()
    g = {n: np.asarray(v) > 0.5 for n, v in b.skin.groups.items() if np.asarray(v).ndim == 1}
    both = lambda n: g["left_" + n] | g["right_" + n]
    neck = joint_shares(b.skin)[:, list(PARTS).index("neck")] > 0.5
    lip = b.lip & ~b.hidden
    of = {"neck": neck, "jaw": both("parotid_region") | both("temple_region"), "ears": g["ears"], "forehead": g["forehead_region"], "cheeks": b.face["cheek"], "nose": b.face["nose"],
          "above the lip": b.face["moustache"], "chin": g["chin_region"] | (g["lower_lip_region"] & ~b.lip), "eyes": b.face["eyelid"], "brows": b.face["brow"], "lips": lip}
    name = np.zeros(len(b.x))
    for k, m in of.items():
        name[m & ~b.hidden] = AREAS.index(k) + 1
    # Every area by itself, so that the border between two of them is not taken for a third.
    much = b.paint(np.column_stack([name == i for i in range(len(AREAS) + 1)]).astype(np.float64), size)
    return much.argmax(-1).astype(np.uint8)


def read(im: np.ndarray, at: np.ndarray, window: tuple = (0.0, 0.0, 1.0), how=cv2.INTER_LINEAR) -> np.ndarray:
    """A map at the places of the layout that a picture's pixels show; not a number where there is none."""
    left, top, side = window
    n = im.shape[0]
    q = ((at - np.array([left, top])) / side * n - 0.5).astype(np.float32)
    out = cv2.remap(im.astype(np.float32), q[..., 0], q[..., 1], how, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan,) * 4)
    return out


class Maps:
    """What the skin of somebody holds, as the page reads it."""

    def __init__(self, who: str) -> None:
        from .skin import GLOSS_RANGE, Table

        self.home = home = WEB / "lab/skin" / who
        self.about = a = json.loads((home / "skin.json").read_text())
        im = lambda f: np.asarray(Image.open(home / f))
        self.pigment, self.face, self.window, self.table = im(a["pigment"]), im(a["face"]), tuple(a["face_window"]), Table()
        self.relief, self.gloss = im(a["face_relief"]), im(a["face_gloss"])
        self.rough, self.much = GLOSS_RANGE[0], 2.0
        self.thin = np.frombuffer(gzip.decompress((home / a["thin"]).read_bytes()), np.float16).reshape(a["thin_size"], a["thin_size"], -1).astype(np.float32)

    def colour(self, at: np.ndarray) -> np.ndarray:
        """The skin as an even white light without any shade would show it, 0 to 1 and linear."""
        a = self.about
        m, b = a["melanin_log_range"], a["blood_log_range"]
        p, f = read(self.pigment, at), read(self.face, at, self.window)
        near = np.isfinite(f[..., 0])
        mel, blood = (np.where(near, f[..., i], p[..., i]) / 255 for i in (0, 1))
        fair = (p[..., 2] - 128) / 255 * a["fair_range"]
        rosy = (p[..., 3] - 128) / 127 * a["rosy_range"] if p.shape[-1] > 3 else 0 * fair
        c = self.table(np.nan_to_num(m[0] + mel * (m[1] - m[0]), nan=m[0]).ravel(), np.nan_to_num(blood * (b[1] - b[0]) + b[0], nan=b[0]).ravel()).reshape(at.shape[:2] + (3,))
        c = c * np.asarray(a["own_colour"]) * np.exp(np.dstack([fair, fair, fair + rosy])) * a.get("exposure", 1.0)
        return np.where(np.isfinite(p[..., :1]), c, np.nan)

    def height(self) -> np.ndarray:
        """The relief of the face in millimetres."""
        r = self.relief if self.relief.ndim == 3 else np.dstack([self.relief] * 3)
        v = r[..., 0].astype(np.float32) - 128
        return (v + (r[..., 2].astype(np.float32) - 128) / 254 if self.about.get("relief_in_two") else v) / 127 * self.about["relief_range_mm"]

    def looks(self, at: np.ndarray) -> dict[str, np.ndarray]:
        """Pictures of every map from the camera that sees `at`, 0 to 1."""
        h = self.height()
        g = self.gloss[..., 2].astype(np.float32) / 255 * 0.25 * self.gloss.shape[0] / h.shape[0]  # millimetres a texel
        g = np.maximum(cv2.resize(g, h.shape[::-1], interpolation=cv2.INTER_LINEAR), 0.03)
        slope = np.dstack([cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=1), cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=1)]) / 2 / g[..., None]
        s = read(slope, at, self.window)
        lit = np.clip(0.5 - 0.9 * (0.6 * s[..., 0] + 0.8 * s[..., 1]), 0, 1)
        thin = read(self.thin[..., 2], at)
        about = self.about
        shine = read(self.face, at, self.window)
        return {"colour": srgb(self.colour(at) * 1.6), "relief": lit, "roughness": read(self.gloss, at, self.window)[..., 0] / 255 * self.rough / 0.4,
                "shine": shine[..., 3] / 255 * self.much / 2 * (about.get("shine", 1.0) if about.get("face_light") else 1), "thin, light gets through": np.clip(1 - thin / 16, 0, 1), "from a picture": shine[..., 2] / 255}


def srgb(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - 0.055)


def full(who: str, name: str, about: dict, high: int) -> np.ndarray | None:
    """The picture itself, as large as it is drawn here: the book's copy is a small one."""
    src = WEB.parents[1] / about.get("from", "")
    if not src.is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(src).convert("RGB")
    return np.asarray(im.resize((round(im.width * high / im.height), high), Image.LANCZOS))


def own_height(about: dict) -> int | None:
    """How many pixels high the picture itself is."""
    src = WEB.parents[1] / about.get("from", "")
    if not src.is_file():
        return None
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(src) as im:
        return im.height


def softer(ours: np.ndarray, own: int | None) -> np.ndarray:
    """What the page draws, as it would look photographed only `own` pixels high. Beside a picture that is smaller than ours everything fine of ours seems too strong otherwise."""
    high, wide = ours.shape[:2]
    if not own or own >= high:
        return ours
    return cv2.resize(cv2.resize(ours, (round(wide * own / high), own), interpolation=cv2.INTER_AREA), (wide, high), interpolation=cv2.INTER_CUBIC)


def laid(photo: np.ndarray, ours: np.ndarray, on: np.ndarray, mm: float) -> np.ndarray:
    """The picture moved onto the page by what still lies between them, at most two millimetres: only then can one ask whether a line is the same line."""
    q = max(1, round(0.25 / mm))
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (im.shape[1] // q, im.shape[0] // q), interpolation=cv2.INTER_AREA).astype(np.float32)
    even = lambda a: np.clip((a - cv2.GaussianBlur(a, (0, 0), 24)) / (np.sqrt(cv2.GaussianBlur((a - cv2.GaussianBlur(a, (0, 0), 24)) ** 2, (0, 0), 24)) + 2) * 40 + 128, 0, 255).astype(np.uint8)
    a, b = even(small(ours)), even(small(photo))
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = dis.calc(a, b, None)
    w = cv2.resize(on.astype(np.float32), a.shape[::-1], interpolation=cv2.INTER_AREA)
    r = 4.0 / mm / q  # four millimetres of skin move together: a line may not be pulled onto its neighbour
    flow = cv2.GaussianBlur(flow * w[..., None], (0, 0), r) / np.maximum(cv2.GaussianBlur(w, (0, 0), r), 1e-3)[..., None]
    far = np.linalg.norm(flow, axis=-1, keepdims=True) * q * mm
    flow *= np.minimum(1, 2.0 / np.maximum(far, 1e-6))
    flow = cv2.resize(flow, ours.shape[1::-1], interpolation=cv2.INTER_LINEAR) * q
    y, x = np.mgrid[: ours.shape[0], : ours.shape[1]].astype(np.float32)
    return cv2.remap(photo, x + flow[..., 0], y + flow[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def pair(page: Page, who: str, name: str, about: dict, finder=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """The picture laid onto the page, the page, which place of the layout every pixel shows, how many millimetres a pixel is, and where there is skin."""
    photo, ours = page.draw(name, about["lamp"], 0.8)
    at = page.where()
    large = full(who, name, about, ours.shape[0])
    if large is not None:
        photo = cv2.resize(large, ours.shape[1::-1], interpolation=cv2.INTER_LANCZOS4) if large.shape != ours.shape else large
    shown, cam = np.isfinite(at[..., 0]), about["camera"]
    mm = 2000 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / ours.shape[0] * (cam["window"][3] if "window" in cam else 1)
    if finder is not None:
        try:
            photo = Places(photo, ours, finder).photo
        except Exception:  # a face from the side has no points; the camera alone is good to a millimetre
            pass
    return laid(photo, ours, shown, mm), ours, at, mm, shown


def compare(photo: np.ndarray, ours: np.ndarray, on: np.ndarray, mm: float) -> dict:
    """The numbers of one area in one picture. `on`: where both show it."""
    w = cv2.erode(on.astype(np.uint8), np.ones((max(1, round(0.6 / mm)) | 1,) * 2, np.uint8)).astype(np.float32)
    if w.sum() * mm * mm < 25:
        return {}
    inside = w > 0
    soft = lambda a, r: cv2.GaussianBlur(a * (w if a.ndim == 2 else w[..., None]), (0, 0), r / mm) / np.maximum(cv2.GaussianBlur(w, (0, 0), r / mm), 1e-3)[(...,) + (None,) * (a.ndim - 2)]
    L = [cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for im in (ours, photo)]
    broad = soft(L[0], 1.0) - soft(L[1], 1.0)
    v = broad[inside]
    mid = np.median(v, 0)
    rest = np.minimum(np.abs(v - mid), 15)
    log = [np.log(np.maximum(undone(im).astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32), 2e-3)) for im in (ours, photo)]
    detail, alike = [], []
    for lo, hi in BANDS:
        if lo < 1.6 * mm:
            detail.append(None)
            alike.append(None)
            continue
        a, b = (soft(l, lo / 2.35) - soft(l, hi / 2.35) for l in log)
        a, b = a[inside], b[inside]
        lim = [np.quantile(np.abs(x), 0.995) for x in (a, b)]  # one lash across the skin is not the skin
        k = (np.abs(a) < lim[0]) & (np.abs(b) < lim[1])
        a, b = a[k], b[k]
        detail.append(round(float(a.std() / max(b.std(), 1e-5)), 2))
        alike.append(round(float(np.corrcoef(a, b)[0, 1]), 2))
    return {"light": round(float(mid[0]), 1), "tint": [round(float(t), 1) for t in mid[1:]], "uneven light": round(float(np.sqrt((rest[:, 0] ** 2).mean())), 2),
            "uneven tint": round(float(np.sqrt((rest[:, 1:] ** 2).sum(1).mean())), 2), "detail": detail, "alike": alike, "cm2": round(float(inside.sum() * mm * mm / 100), 1)}


def beyond(name: str, n: dict) -> list[str]:
    """What of these numbers is outside its limit, in words."""
    if not n:
        return []
    out = []
    if abs(n["light"]) > LIMITS["light"]:
        out.append(f"{abs(n['light'])} {'lighter' if n['light'] > 0 else 'darker'}")
    for v, more, less in ((n["tint"][0], "redder", "greener"), (n["tint"][1], "yellower", "bluer")):
        if abs(v) > LIMITS["tint"]:
            out.append(f"{abs(v)} {more if v > 0 else less}")
    out += [f"{k} {n[k]}" for k in ("uneven light", "uneven tint") if n[k] > LIMITS[k]]
    lo, hi = LIMITS["detail"]
    for (a, b), d, c in zip(BANDS, n["detail"], n["alike"]):
        if d is not None and not lo <= d <= hi:
            out.append(f"detail of {a:g}-{b:g} mm {d} times")
        if c is not None and a >= 0.5 and c < LIMITS["alike"]:
            out.append(f"other marks at {a:g}-{b:g} mm ({c})")
    return out


def boxes(area: np.ndarray, on: np.ndarray, mm: float) -> list[tuple[int, int, int, int]]:
    """Where an area lies in a picture: one box, or two where it comes twice, like eyes."""
    m = cv2.morphologyEx((area & on).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((round(6 / mm) | 1,) * 2, np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for x, y, w, h, a in sorted(stats[1:].tolist(), key=lambda s: -s[4])[:2]:
        if a * mm * mm > 60:
            p = round(AROUND / mm)
            out.append((max(0, x - p), max(0, y - p), min(m.shape[1], x + w + p), min(m.shape[0], y + h + p)))
    if len(out) == 2 and (out[1][2] - out[1][0]) * (out[1][3] - out[1][1]) < 0.15 * (out[0][2] - out[0][0]) * (out[0][3] - out[0][1]):
        out = out[:1]
    return sorted(out)


def whole(at: np.ndarray, reach: float = 6.0) -> np.ndarray:
    """The page says of single pixels at the seams of the layout that they are nowhere: those take the place of the nearest one that is somewhere, within `reach` pixels."""
    gone = np.isnan(at[..., 0])
    if not gone.any() or gone.all():
        return at
    far, (y, x) = ndimage.distance_transform_edt(gone, return_indices=True)
    return np.where((far <= reach)[..., None], at[y, x], at)


def sheet(photo: np.ndarray, ours: np.ndarray, at: np.ndarray, maps: Maps, box: tuple, mm: float, words: str) -> Image.Image:
    """Picture and page above, and below them where they differ in light, and the maps."""
    from PIL import ImageDraw, ImageFont

    x0, y0, x1, y1 = box
    s = np.s_[y0:y1, x0:x1]
    k = min(3.0, 3 * TILE / 2 / (x1 - x0), 1150 / (y1 - y0))
    big = lambda im: Image.fromarray(im).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.LANCZOS)
    L = [cv2.cvtColor(im[s].astype(np.float32) / 255, cv2.COLOR_RGB2LAB) for im in (ours, photo)]
    d = cv2.GaussianBlur(L[0], (0, 0), 0.8 / mm) - cv2.GaussianBlur(L[1], (0, 0), 0.8 / mm)
    apart = np.clip(0.5 + np.dstack([d[..., 0], d[..., 0], d[..., 0]]) / 24 + np.dstack([d[..., 1], -d[..., 1], -d[..., 2]]) / 40, 0, 1)
    small = {"ours less the picture": apart} | maps.looks(whole(at[s]))
    tops = [big(photo[s]), big(ours[s])]
    n = len(small)
    w = (2 * tops[0].width + 8 - 8 * (n - 1)) // n
    h = round(w * (y1 - y0) / (x1 - x0))
    font, wide, lines = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 19), 2 * tops[0].width, [""]
    for word in f"picture | page      {words}".split(" "):
        if font.getlength(lines[-1] + " " + word) > wide and lines[-1]:
            lines.append("")
        lines[-1] += (" " if lines[-1] else "") + word
    head = 6 + 24 * len(lines)
    out = Image.new("RGB", (wide + 8, head + tops[0].height + 34 + h), "white")
    draw = ImageDraw.Draw(out)
    for i, line in enumerate(lines):
        draw.text((4, 4 + 24 * i), line, fill="black", font=font)
    for i, t in enumerate(tops):
        out.paste(t, (i * (t.width + 8), head))
    for i, (name, v) in enumerate(small.items()):
        v = np.nan_to_num(np.dstack([v] * 3) if v.ndim == 2 else v, nan=1.0)
        out.paste(Image.fromarray((np.clip(v, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS), (i * (w + 8), head + 34 + tops[0].height))
        draw.text((i * (w + 8) + 2, head + 10 + tops[0].height), name, fill="black", font=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--areas", default=",".join(AREAS))
    p.add_argument("--pictures", help="names in the book, joined by commas; without it all")
    p.add_argument("--book", default="close_ups")
    p.add_argument("--skin", help="a baked skin that is not live yet")
    p.add_argument("--high", type=int, default=4400, help="pixels of a picture from top to bottom")
    p.add_argument("--out", type=Path)
    p.add_argument("--check", action="store_true", help="only the numbers")
    a = p.parse_args()
    from .skin import _faces

    who, finder = a.character, _faces()[1]
    book = json.loads((WEB / "actors" / who / f"{a.book}.json").read_text())
    names = [n for n in (a.pictures.split(",") if a.pictures else book) if book[n].get("lamp")]
    out = a.out or OUT / (a.skin or who)
    out.mkdir(parents=True, exist_ok=True)
    maps, label, want = Maps(a.skin or who), areas_on(), [v for v in a.areas.split(",") if v in AREAS]
    page, report = Close(who, a.skin, a.book, a.high, names[0]), {}
    try:
        for name in names:
            photo, ours, at, mm, shown = pair(page, who, name, book[name], finder)
            here = cv2.medianBlur(np.nan_to_num(read(label, at, how=cv2.INTER_NEAREST), nan=0).astype(np.uint8), 9)  # a hair across the skin says anything
            lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 1.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
            bare = shown & (lab[..., 0] < 96)
            for area in want:
                on = (here == AREAS.index(area) + 1) & bare
                numbers = compare(photo, ours, on, mm)
                if not numbers or numbers["cm2"] < 0.8:
                    continue
                report.setdefault(area, {})[name] = numbers
                if not a.check:
                    for i, box in enumerate(boxes(here == AREAS.index(area) + 1, bare, mm)):
                        words = f"{area}, {name}: light {numbers['light']:+}, tint {numbers['tint']}, uneven {numbers['uneven light']} / {numbers['uneven tint']}, detail {numbers['detail']}, alike {numbers['alike']}"
                        sheet(photo, ours, at, maps, box, mm, words).save(out / f"{area.replace(' ', '_')}_{name}{'_' + str(i + 1) if i else ''}.jpg", quality=93)
            print(f"[close_ups] {name}: {mm:.3f} mm a pixel", flush=True)
    finally:
        said = page.close()
    (out / "report.json").write_text(json.dumps(report, indent=1))
    bad = 0
    for area, rows in report.items():
        for name, n in rows.items():
            wrong = beyond(name, n)
            bad += bool(wrong)
            print(f"  {area:14s} {name:20s} light {n['light']:+5.1f} tint {n['tint']} uneven {n['uneven light']}/{n['uneven tint']} detail {n['detail']} alike {n['alike']}" + ("  <- " + "; ".join(wrong) if wrong else ""))
    print(f"[close_ups] {sum(len(r) for r in report.values()) - bad} of {sum(len(r) for r in report.values())} within limits; {out}" + (f"; the page said: {said}" if said else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
