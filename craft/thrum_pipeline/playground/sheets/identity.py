"""Is it still the same person? Every view of a sheet beside the photograph of the casting sheet that shows her from the nearest side, and how far the two are apart.

`checks.py` asks whether a sheet was drawn well: places, directions, light, sharpness. This module asks whether it still shows whoever was cast. The two are kept apart, because a sheet
can be drawn without a fault and show somebody else (Ciara, 1 January 2027: a head accepted with every check passed was .64 like her, two rolls of the same words are .59 alike).

What is measured, each against the casting sheet itself:
  face       how alike SFace finds the two faces; from the front and half turned
  shape      how far the points of the face lie apart once both are laid over each other, in per cent of the size of the face; from the front
  freckles   how much of the cheek is darker spots
  skin       how far the colour of the cheek is off
  length, width, colour, curl   of the hair, from behind and from the sides, in millimetres, in LAB, and for the curl how strongly lock stands out against lock

`compare(order, picture, cast, tall)` returns one entry for every view: what stands beside it, which part of both pictures shows the same piece of her, and the numbers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import checks as K
from .parts import IS

# What may be off before it is another person: (good up to here, lost from here). Between the two it is worth a look and nothing is refused.
# `bald` holds for a shaved head, whose face SFace knows less well than one with its hair.
LIMITS = {
    "face": (.80, .70), "face_bald": (.66, .58), "face_turned": (.60, .50), "face_turned_bald": (.52, .44), "shape": (1.9, 2.5),
    "freckles": (35.0, 60.0), "skin": (4.0, 7.0), "length": (6.0, 10.0), "width": (10.0, 18.0), "colour": (4.0, 7.0), "curl": (30.0, 45.0),
}
NAMES = {"face": "Face", "shape": "Face shape", "freckles": "Freckles", "skin": "Skin colour", "length": "Hair length", "width": "Hair width", "colour": "Hair colour", "curl": "Curl"}
MORE_IS_BETTER = ("face",)


def level(kind: str, value: float) -> str:
    good, lost = LIMITS[kind]
    v = abs(value)
    return ("ok" if v >= good else "look" if v >= lost else "lost") if kind.split("_")[0] in MORE_IS_BETTER else ("ok" if v <= good else "look" if v <= lost else "lost")


def nearest(field: dict) -> tuple[str, bool] | None:
    """The photograph that shows her from the nearest side, and whether it has to be mirrored: she was photographed from her left only."""
    yaw, head = field["yaw"], field["group"] in ("head", "feel", "face", "eyes", "teeth", "mouth", "ear")
    if field["group"] in ("hand", "foot"):
        return None
    side = abs(yaw)
    if side <= 60:
        return ("head" if head else "front"), False
    if side <= 112:
        return ("profile" if head else "side"), yaw < 0
    return "back", False


# ---------- the photographs ----------

def unit(points: np.ndarray) -> np.ndarray:
    q = points - points.mean(0)
    return q / np.sqrt((q ** 2).sum(1).mean())


def apart(a: np.ndarray, b: np.ndarray) -> float:
    """How far the points of two faces lie apart once place, size and turn are taken out, in per cent of the size of the face."""
    a, b = unit(a), unit(b)
    u, _, v = np.linalg.svd(a.T @ b)
    return float(100 * np.sqrt((((a @ u @ v) - b) ** 2).sum(1).mean()))


def cheek(rgb: np.ndarray, points: np.ndarray) -> dict:
    """Freckles and colour of both cheeks, at one size for every picture."""
    s = 400 / np.ptp(points[:, 1])
    im, p = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC), points * s
    lab, seen = K.lab(im), []
    for k in (50, 280):
        x, y = p[k].astype(int)
        part = lab[max(0, y - 28): y + 28, max(0, x - 28): x + 28]
        if part.size:
            d = cv2.GaussianBlur(part[..., 0], (0, 0), 1) - cv2.GaussianBlur(part[..., 0], (0, 0), 7)
            seen.append([*part.reshape(-1, 3).mean(0), 100 * float((d < -1.6).mean())])
    m = np.mean(seen, 0)
    return {"lab": [float(v) for v in m[:3]], "freckles": float(m[3])}


def hair(rgb: np.ndarray, mm: float) -> dict | None:
    """Length, width, colour and curl of the hair, read at .8 mm a pixel whatever the size of the picture."""
    k = mm / .8
    im = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    t = max(im.shape[:2])
    pad = np.full((t, t, 3), 255, np.uint8)
    pad[:im.shape[0], :im.shape[1]] = im
    parts = K.reader().read(cv2.resize(pad, (1024, 1024), interpolation=cv2.INTER_AREA if t > 1024 else cv2.INTER_CUBIC), fine=False)
    m = cv2.resize((parts == IS["hair"]).astype(np.uint8), (t, t), interpolation=cv2.INTER_NEAREST) > 0
    if m.sum() < 2000:
        return None
    ys, xs = np.nonzero(m)
    return {"length": float(np.ptp(ys)) * .8, "width": float(np.percentile(xs, 98) - np.percentile(xs, 2)) * .8, "lab": [float(v) for v in np.median(K.lab(pad)[m], 0)], "curl": locks(pad, m)}


def locks(rgb: np.ndarray, m: np.ndarray) -> float:
    """How strongly lock stands out against lock in the hair `m`, at .8 mm a pixel: light and shade between locks one to two millimetres wide. Ten sheets of one head (1 January 2027) had 79 to 88 % of
    what the casting sheet has where the model had seen her from behind and drew her tight curls, and 24 to 53 % where it had not: three times loose waves, twice the flat brown of the clay. How far the
    strands swing did not tell the two apart."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    band = cv2.GaussianBlur(grey, (0, 0), 1) - cv2.GaussianBlur(grey, (0, 0), 2)
    ys = np.flatnonzero(m.any(1))
    low = m.copy()
    low[: ys.min() + int(.40 * np.ptp(ys))] = False  # the ends, where curls show; above, hair follows the skull
    low = cv2.erode(low.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return float(band[low].std()) if low.any() else 0.0


def lips(rgb: np.ndarray) -> tuple[float, float] | None:
    """The middle of the mouth, in pixels: the one point of a head that front and profile share."""
    t = max(rgb.shape[:2])
    k = 768 / t
    parts = K.reader().read(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), fine=False)
    ys, xs = np.nonzero(np.isin(parts, K.LIPS))
    return (float(xs.mean() / k), float(ys.mean() / k)) if len(ys) > 8 else None


def standing(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """x, y, width and height of what stands on the white ground."""
    k = 800 / max(rgb.shape[:2])
    im = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA).astype(np.int16)
    on = (np.abs(im - im[2, 2]).sum(2) > 30).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(on)
    if n < 2:
        return 0, 0, rgb.shape[1], rgb.shape[0]
    return tuple(int(v / k) for v in st[1 + int(np.argmax(st[1:, 4])), :4])


def size_of(portrait: np.ndarray, figure: np.ndarray, mm: float) -> float | None:
    """Millimetres a pixel of a portrait, or nothing if it cannot be read. The same head stands on the whole figure seen from the same side, whose size is known (`mm`): the face of the portrait is laid
    over it at one size after another, and where its edges fit best it is as large as there. Faces from the front agree with their points to 1.5 %; a profile has no points to go by."""
    def head(rgb: np.ndarray) -> tuple | None:  # the classes, how small they are, and the heights of lips and crown
        k = 1024 / max(rgb.shape[:2])
        parts = K.reader().read(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), fine=False)
        y = np.nonzero(np.isin(parts, K.LIPS))[0]
        return (parts, k, y.mean() / k, np.flatnonzero(np.isin(parts, [IS["hair"], IS["face_neck"]]).any(1))[0] / k) if len(y) > 8 else None

    def edges(rgb: np.ndarray, k: float) -> np.ndarray:  # between one and four millimetres wide
        g = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC), cv2.COLOR_RGB2GRAY).astype(np.float32)
        return cv2.GaussianBlur(g, (0, 0), 1 / .6) - cv2.GaussianBlur(g, (0, 0), 4 / .6)
    top = standing(figure)[1]
    figure = figure[max(0, top - int(20 / mm)): top + int(330 / mm)]
    here, there = head(portrait), head(figure)
    if not here or not there or here[2] <= here[3] or there[2] <= there[3]:
        return None
    parts, k, y, crown = here
    about = mm * (there[2] - there[3]) / (y - crown)  # by the height from the lips to the crown, where hair may lie higher on one of the two
    face = np.flatnonzero(np.isin(parts[int(max(0, y - 110 / about) * k): int((y + 45 / about) * k)], [IS["face_neck"], *K.LIPS]).any(0)) / k
    if not len(face):
        return None
    part = portrait[int(max(0, y - 110 / about)): int(y + 45 / about), int(max(0, face.min() - 12 / about)): int(face.max() + 12 / about)]
    whole, sizes, like = edges(figure, mm / .6), np.arange(.84, 1.18, .01), []
    for s in sizes:
        face = edges(part, about * s / .6)
        like.append(float(cv2.matchTemplate(whole, face, cv2.TM_CCOEFF_NORMED).max()) if face.shape[0] <= whole.shape[0] and face.shape[1] <= whole.shape[1] else -1.0)
    i = int(np.argmax(like))
    if like[i] < .4 or not 0 < i < len(sizes) - 1:
        return None
    bend = like[i - 1] - 2 * like[i] + like[i + 1]
    return float(about * (sizes[i] + (.005 * (like[i - 1] - like[i + 1]) / bend if bend else 0)))


@lru_cache(maxsize=2)
def facts(paths: tuple, tall: float) -> dict:
    """What the casting sheet says: of every photograph the millimetres a pixel and one point to lay it over a view by, and of face and hair what they are compared by."""
    cast, out = {n: K.load(p) for n, p in paths}, {}
    for n in ("front", "side", "back"):
        if n in cast:
            x, y, w, h = standing(cast[n])
            out[n] = {"mm": tall / h, "at": (x + w / 2, y), "box": (x, y, w, h), "size": cast[n].shape[1::-1]}
    face = K.face(cast["head"])
    small = K.face(K.head_of(cast["front"]))
    mm = out["front"]["mm"] * np.ptp(small["points"][:, 1]) / np.ptp(face["points"][:, 1])  # the portrait is as large as the same face on the whole figure says
    out["head"] = {"mm": float(mm), "at": lips(cast["head"]), "size": cast["head"].shape[1::-1]}
    if "profile" in cast:  # not drawn as large as the portrait beside it: .91 to 1.13 of that on sixteen casting sheets (2 January 2027)
        own = size_of(cast["profile"], cast["side"], out["side"]["mm"]) if "side" in out else None
        out["profile"] = {"mm": own or float(mm), "measured": own is not None, "at": lips(cast["profile"]), "size": cast["profile"].shape[1::-1]}
    out["who"], out["points"], out["cheek"] = face["who"], face["points"], cheek(cast["head"], face["points"])
    out["hair"] = {n: hair(cast[n], out[n]["mm"]) for n in ("back", "side") if n in cast}
    return out


def of_portrait(rgb: np.ndarray) -> dict | None:
    """What two rolls are compared by, in plain numbers."""
    f = K.face(rgb)
    return {"who": f["who"].tolist(), "points": f["points"].tolist(), "cheek": cheek(rgb, f["points"])} if f else None


def two(a: dict, b: dict) -> list[dict]:
    """How far roll `a` is from roll `b`, both from `of_portrait`."""
    d = apart(np.array(a["points"]), np.array(b["points"]))
    like = float(np.array(a["who"]) @ np.array(b["who"]))
    return [_line("face", like, f"{like:.2f} alike"), _line("shape", d, f"{d:.1f} % off"), *_cheeks(a["cheek"], b["cheek"])]


# ---------- a sheet beside it ----------

def _cheeks(c: dict, m: dict) -> list[dict]:
    v = 100 * (c["freckles"] / max(m["freckles"], .5) - 1) if m["freckles"] >= 2 else c["freckles"] - m["freckles"]
    a, b = np.array(c["lab"]), np.array(m["lab"])
    words = [w for d, up, down in ((a[1] - b[1], "redder", "paler"), (a[2] - b[2], "yellower", "less yellow")) if abs(d) > 1.5 for w in [up if d > 0 else down]]
    return [_line("freckles", v, _signed(v, " %")), _line("skin", float(np.linalg.norm((a - b)[1:])), " and ".join(words) or "the same")]  # how light it is depends on the light


def _line(kind: str, value: float, said: str, limit: str = "") -> dict:
    return {"id": kind, "title": NAMES[kind], "value": round(float(value), 2), "level": level(limit or kind, value), "said": said}


def _signed(v: float, unit_: str) -> str:
    return f"{'+' if v > 0 else '−'}{abs(v):.0f}{unit_}"


def _beside(f: dict, view: np.ndarray, known: dict, sheet: str) -> dict | None:
    """Which part of the photograph shows what the view shows: x, y, width, height in its pixels. It may reach over the edge, where there is only white."""
    near = nearest(f)
    if not near or near[0] not in known:
        return None
    name, mirrored = near
    shot, mm = known[name], f["mm_per_px"]
    h, w = view.shape[:2]
    if name in ("head", "profile"):
        here = lips(view)
        there = shot["at"]
    else:
        x, y, a, _ = standing(view)
        here, there = (x + a / 2, y), shot["at"]
    if not here or not there:
        return None
    k = mm / shot["mm"]
    cx = (w - here[0]) if mirrored else here[0]  # a mirrored photograph is cut out as it is and turned round by whoever shows it
    return {"photo": name, "mirrored": mirrored, "box": [round(there[0] - cx * k, 1), round(there[1] - here[1] * k, 1), round(w * k, 1), round(h * k, 1)], "size": list(shot["size"])}


def compare(order, picture, cast: dict, tall: float) -> list[dict]:
    o, rgb = K.plain(order), K.load(picture)
    s, known, out = rgb.shape[1] / o["width"], facts(tuple(sorted(cast.items())), tall), []
    bald = o["sheet"] != "hair"
    for f in o["fields"]:
        x, y, w, h = (round(f[k] * s) for k in "xywh")
        view, lines = rgb[y: y + h, x: x + w], []
        g = {**f, "mm_per_px": f["mm_per_px"] / s}
        beside = _beside(g, view, known, o["sheet"])
        if f["group"] == "head" and abs(f["yaw"]) <= 46 and abs(f["pitch"]) < 20:
            turned, q = abs(f["yaw"]) > 10, K.face(view)
            kind = "face" + ("_turned" if turned else "") + ("_bald" if bald else "")
            like = float(q["who"] @ known["who"]) if q else 0.0
            lines.append(_line("face", like, f"{like:.2f} alike", kind))
            if q and not turned:
                d = apart(q["points"], known["points"])
                lines.append(_line("shape", d, f"{d:.1f} % off"))
                lines += _cheeks(cheek(view, q["points"]), known["cheek"])
        photo = {180: "back", 90: "side", -90: "side"}.get(round(f["yaw"]))
        if o["sheet"] == "hair" and photo and abs(f["pitch"]) < 20 and known["hair"].get(photo):
            a, b = hair(view, g["mm_per_px"]), known["hair"][photo]
            if a:
                for n in ("length", "width"):
                    v = 100 * (a[n] / b[n] - 1)
                    lines.append(_line(n, v, _signed(v, " %")))
                v = float(np.linalg.norm(np.array(a["lab"][1:]) - b["lab"][1:]))
                lines.append(_line("colour", v, "the same" if v < 2 else "redder" if a["lab"][1] - b["lab"][1] > 1.5 else "paler" if a["lab"][1] - b["lab"][1] < -1.5 else "another tone"))
                v = 100 * (a["curl"] / max(b["curl"], 1e-3) - 1)
                lines.append(_line("curl", v, "hardly any locks" if v < -65 else "much looser" if v < -45 else "looser" if v < -30 else "tighter" if v > 30 else "the same"))
        out.append({"field": f["id"], "beside": beside, "lines": lines, "level": max((ln["level"] for ln in lines), key=["ok", "look", "lost"].index, default="")})
    return out
