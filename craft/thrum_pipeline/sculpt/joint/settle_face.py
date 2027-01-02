"""The last step of a character: photograph it like the person's own pictures were taken, lay both on top of each other, and correct every colour until they agree.

    python -m thrum_pipeline.sculpt.joint.settle_face <id> [--face rehearsal_neutral] [--cast rehearsal_hair_front] [--hair rehearsal_hair_front] [--rounds 3] [--check]

What a hair, an iris or a lid looks like depends on everything around it: the lids that shade the eye, light that has been through skin, hairs that light each other. Read off a picture alone those
colours come out a little wrong, and always in the same direction. So the page is asked. It draws the character through the camera of a picture and in the light that picture was taken in (portrait.py
has to have found both), and what still differs goes back into the character's own data:

    irises and white      the colour table of iris.json, ring by ring; the white from the side of the temple; how black the pupil is
    inner corners         how the white reddens toward the nose, millimetre by millimetre, in lids.json
    wet rim               the colour of the lower lid's edge beside the eyeball, in lids.json
    brows and lashes      how thick their hairs are and how much of the two pigments that hair has they hold, in face.bin
    lids and sockets      melanin, blood and lightness of the skin map, within a centimetre and a half of the eyes
    hair of the head      how much it absorbs, in hair.json

Asked is the picture the person was cast with, or else the portrait with the hair. The largest of the resting face was drawn again from a shaved head, and every time a head is drawn again its eyes come
out a little different: brows narrower and more orange, lashes paler, and the skin between the lower ones without the dark that frames the eye. It is asked only where there is no other.

A portrait is softer than the page, and a thin dark lash in a soft picture is a pale one. So the photograph is taken as large as it is, not from the small copy of the book, and ours is drawn as softly.

Needs the page (npm run dev) with targets.json. About a minute a round. --check changes nothing and ends with 1 if something is further off than one can see."""

from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares, nnls

from ...contract import ROOT
from . import close_ups, film, finished
from .eyelids import IRIS, Socket
from .lashes import WEIGH, look_of
from .skin_light_page import Page, Places

WEB = ROOT / "web" / "public"
HIGH = 3000  # of the picture of the face
TAKE = 0.85  # of what is missing, a round
STAIN = 1.0, 1.0, 1.0  # how deep the skin under a brow is tinted to begin with; more, and it does the work of the hairs
UNDER = 2.4  # mm below the upper lid, over which its shade on the eyeball falls to a third: web/lab/eyes/ball.js has the same number
HOLE = 0.030, 0.021, 0.029  # what a pupil sends back until somebody has looked: the number in web/lab/eyes/ball.js
SHINE = 5.888  # how the colour of thick hair follows from what one hair absorbs (Chiang et al. 2016, as in hair_optics.absorption_of)
PIGMENTS = np.array([[0.419, 0.697, 1.37], [0.187, 0.40, 1.05]])  # what brown and red hair pigment absorb in red, green and blue light (d'Eon et al. 2011)
OWN = 0.7, 1.6  # so far a brow hair may leave the colour that single ones have in the largest picture, as shares of what it absorbs
THICKER = {"brow": (0.6, 1.35), "lash": (0.75, 1.25)}  # times what the portrait's strokes said. A brow of thicker, paler hairs is as dark on the whole, but its gaps are darker than its hairs, and one sees combed lines
# Lashes were read stroke by stroke in the picture she was cast with. Where ours are shorter or fewer than hers thickness would make up for it from the front, and seen from the side they stand like a brush.
LIMIT = {"iris": 6.0, "white": 6.0, "pupil": 6.0, "corner": 6.0, "rim": 8.0, "brow": 6.0, "lash": 8.0, "lid": 5.0, "hair": 5.0}  # distance in Lab that one sees beside the photograph
BROWS = {"right": (70, 63, 105, 66, 107, 55, 65, 52, 53, 46), "left": (300, 293, 334, 296, 336, 285, 295, 282, 283, 276)}
LIDS = {"right": (33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7), "left": (263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249)}


def linear(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float64) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def light(a: np.ndarray) -> np.ndarray:
    """How much light a picture's colours stand for."""
    return np.maximum(film.scene(linear(a)), 1e-4)


def picture(a: np.ndarray) -> np.ndarray:
    """The colours in a picture, 0 to 255, that so much light becomes."""
    v = np.clip(film.shown(np.asarray(a, np.float32)), 0, 1)
    return 255 * np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-6) ** (1 / 2.4) - 0.055)


def lab(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.float32(a).reshape(1, -1, 3) / 255, cv2.COLOR_RGB2LAB)[0]


class Face(Page):
    extra = "&only=skin,eyes,hair&fine=1"


def filled(ids, p: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.rint(p[list(ids)]).astype(np.int32)], 1)
    return m


def arrays(path: Path, about: dict, name: str) -> tuple[np.ndarray, bytes]:
    """One packed array of a hair file (hair.Pack), and the whole file."""
    data, v = gzip.decompress(path.read_bytes()), about["arrays"][name]
    wide, n = v["shape"][-1], int(np.prod(v["shape"])) // v["shape"][-1]
    size = n * wide
    z = sum(np.frombuffer(data, np.uint8, size, v["at"] + k * size).astype(np.int64) << 8 * k for k in range(v["planes"])).reshape(wide, n)
    if v.get("signed"):
        z = np.where(z & 1, -(z + 1) // 2, z // 2)
    return (np.cumsum(z, 1) if v.get("delta") else z).T * v.get("step", 1), data


def dye(kind: str, now: np.ndarray, took: np.ndarray, skin: np.ndarray, most: float = np.inf, own: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """How much more of the skin the short hairs of a kind have to hide, and what they have to absorb, to look like those in the photograph.

    now: what they absorb today. took: the light they take from the skin in the photograph and in ours, natural log. skin: the light of that skin.
    most: how many times as thick they may still get; where that is not enough they have to be darker instead.
    own: what single hairs of theirs were seen to absorb. They stay near it, and thickness does what is left to do; else brows end as black wires on yellow skin, right only on average.
    Hair holds two pigments, and no mixture of them is as red as a thin brow seems on red skin. Asked for the colours alone one gets crimson hairs; what the pigments cannot say, the hairs' thickness has to."""
    seen = np.exp(-np.asarray(took, np.float64))
    model = lambda cover, sigma: np.maximum(1 - cover + cover * look_of(kind, sigma, skin), 1e-3)
    less = look_of(kind, now, skin) - 1
    cover = float(np.clip(less @ (seen[1] - 1) / (less @ less), 0.08, 0.95))
    aside = np.log(seen[1] / model(cover, now))  # what the model does not know of
    start = np.log(np.maximum(nnls(PIGMENTS.T, now)[0], 0.02))
    odds = lambda c: np.log(c / (1 - c))
    end = min(4.0, odds(np.clip(1 - (1 - cover) ** most, 0.03, 0.98)))

    def off(q):
        c = 1 / (1 + np.exp(-q[0]))
        return np.r_[(np.log(model(c, np.exp(q[1:]) @ PIGMENTS)) + aside - np.log(seen[0])) / 0.03, (q[0] - odds(cover)) / 2, (q[1:] - start) / 3]

    q = least_squares(off, np.r_[min(odds(cover), end - 1e-3), start], bounds=([-4, -7, -7], [end, 2.0, 2.0])).x
    c = 1 / (1 + np.exp(-q[0]))
    if own is not None:
        colour = np.clip(np.exp(q[1:]) @ PIGMENTS, OWN[0] * own, OWN[1] * own)
        less = look_of(kind, colour, skin) - 1
        c = float(np.clip(less @ (seen[0] - 1) / (less @ less), 0.08, 1 - (1 - cover) ** most if np.isfinite(most) else 0.95))
        return float(np.log(1 - c) / np.log(1 - cover)), colour
    return float(np.log(1 - c) / np.log(1 - cover)), np.exp(q[1:]) @ PIGMENTS


def dyed(who: str, kind: str, how) -> str:
    """Part of the way there, for every hair of one kind: lighter ones stay lighter than the rest. how: from what they absorb now, and how many times as thick they may still get, to how much thicker they should be, and what to absorb."""
    folder = WEB / "lab" / "hair" / who
    about = json.loads((folder / "face.json").read_text())
    look, data = arrays(folder / "face.bin", about, f"{kind}.look")
    deep = look[:, 1:] @ WEIGH
    now = np.median(look[:, 1:], 0)
    was = about.setdefault("thicker", {}).get(kind, 1.0)
    thicker, colour = how(now, THICKER[kind][1] / was)
    thicker = float(np.clip(was * np.clip(thicker, 0.7, 1.5) ** TAKE, *THICKER[kind]) / was)
    before = now if kind == "lash" else nnls(PIGMENTS.T, now)[0] @ PIGMENTS  # black lashes hold neither of the two
    colour = np.maximum(before, 0.01) ** (1 - TAKE) * colour**TAKE
    look[:, 1:] = np.clip(np.clip(deep / np.median(deep), 0.3, 3.0)[:, None] * colour, 0.005, 12)
    look[:, 0] *= thicker
    about["thicker"][kind] = round(was * thicker, 4)
    v = about["arrays"][f"{kind}.look"]
    q = np.rint(look / v["step"]).astype(np.int64).T
    if v.get("delta"):
        q = np.diff(q, axis=1, prepend=0)
    z = np.where(q < 0, -2 * q - 1, 2 * q) if q.min() < 0 or v.get("signed") else q
    raw = b"".join((z >> 8 * k & 255).astype(np.uint8).tobytes() for k in range(v["planes"]))
    if z.max() >> 8 * v["planes"]:
        raise ValueError(f"{kind}: too dark for how the file keeps it")
    if q.min() < 0:
        v["signed"] = 1
    data = gzip.compress(data[: v["at"]] + raw + data[v["at"] + len(raw) :], 9, mtime=0)
    about["bytes"] = len(data)
    replaced(folder / "face.bin", data)
    replaced(folder / "face.json", json.dumps(about, indent=1).encode())
    return f"{kind} x{about['thicker'][kind]:.2f} as thick, absorbs {np.round(np.median(look[:, 1:], 0), 2).tolist()}"


def replaced(path: Path, data: bytes) -> None:
    new = path.with_name(path.name + ".new")
    new.write_bytes(data)
    os.replace(new, path)


def eyes_of(p: Page, shot: dict, high: int, wide: int) -> list[tuple[str, float, float, float]]:
    """Where each iris is in the picture: her right and her left, x, y and radius. The page turns the eyes so that the pupils lie where the photograph has them."""
    cam = shot["camera"]
    a_pixel = 2e3 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / high
    size = p.page.evaluate("()=>Object.fromEntries(beside.stage.others.eyes.forms.map(f=>[f.centre[0]>0?'left':'right',f.size]))")
    return [(s, u * wide, v * high, IRIS * size[s] / a_pixel) for s, (u, v) in zip(("right", "left"), shot["pupils"])]


def around(im: np.ndarray, x: float, y: float, r: np.ndarray, a: np.ndarray) -> np.ndarray:
    A, R = np.meshgrid(a, r)
    X, Y = (x + R * np.cos(A)).astype(np.float32), (y + R * np.sin(A)).astype(np.float32)
    return np.stack([cv2.remap(im[..., c].astype(np.float32), X, Y, cv2.INTER_LINEAR) for c in range(3)], -1)


def high_as(book: dict, name: str, like: str) -> int:
    """How high a picture has to be drawn for a millimetre to be as large in it as in another one, drawn HIGH."""
    tall = [2 * c["metres_away"] * np.tan(np.radians(c["fov_y_deg"]) / 2) for c in (book[name]["camera"], book[like]["camera"])]
    return int(round(HIGH * tall[0] / tall[1]))


def look(who: str, name: str, book: dict, finder, called: str = "targets", tall: int = HIGH) -> dict:
    """Photograph and page through the same camera, the photograph laid onto the page, and what every part looks like in both."""
    page = Face(who, None, called, tall, name)
    try:
        best = -1.0
        for _ in range(4):  # she is alive and blinks: the look with the eyes widest open counts
            photo, now = page.draw(name, book[name]["lamp"], 0.7)
            q = finished.points(now, finder)
            wide_open = -1.0 if q is None else min(np.linalg.norm(q[a] - q[b]) for a, b in ((159, 145), (386, 374)))
            if wide_open > best:
                best, ours, found, at = wide_open, now, q, page.where()
        high, wide = photo.shape[:2]
        large = close_ups.full(who, name, book[name], high)
        if large is not None:
            photo = large if large.shape == photo.shape else cv2.resize(large, (wide, high), interpolation=cv2.INTER_AREA)
        ours = close_ups.softer(ours, close_ups.own_height(book[name]))
        eyes = eyes_of(page, book[name], high, wide)
    finally:
        page.close()
    laid = Places(photo, ours, finder)
    return {"photo": photo, "laid": laid.photo, "ours": ours, "at": at, "eyes": eyes, "points": found, "mm": 2e3 * book[name]["camera"]["metres_away"] * np.tan(np.radians(book[name]["camera"]["fov_y_deg"]) / 2) / high}


def irises(s: dict, pupil: float) -> dict:
    """Ring by ring from the pupil to the rim, and the white beside it: light in the photograph over light in ours, and both colours. Each picture's rings begin at its own pupil: read from the same place in
    both, a pupil that is a tenth of a millimetre too wide on the page lay in the first ring, which was made lighter for it, and she had a pale yellow ring round each pupil."""
    from .eyelids import both_pupils

    side = np.radians(np.r_[np.arange(-22, 203, 2.0)])
    white = {"right": np.radians(np.arange(158, 192, 1.5)), "left": np.radians(np.arange(-12, 22, 1.5))}  # beside the nose it is redder in everybody: corners()
    rho, out, low = np.linspace(0.08, 0.95, 14), {"iris": [], "white": [], "seen": [], "hole": [], "pupil": []}, np.radians(np.arange(20, 161, 5.0))
    grey = [im.astype(np.float32) @ np.float32([0.299, 0.587, 0.114]) for im in (s["photo"], s["ours"])]
    pairs = [both_pupils(g, [(x, y, R) for _, x, y, R in s["eyes"]]) for g in grey]
    for k, (name, x, y, R) in enumerate(s["eyes"]):
        found = [pair[k] for pair in pairs]
        edges = [float(np.clip(c[2] / R, 0.12, 0.7)) if sure > 0.3 else pupil / 2 / IRIS for c, sure in found]
        if min(sure for _, sure in found) > 0.3:
            out["pupil"].append(np.log(edges[0] / edges[1]))
        rings = [np.median(around(im, x, y, R * (edge + (1 - edge) * rho), side), 1) for im, edge in zip((s["photo"], s["ours"]), edges)]
        beside = [np.percentile(around(im, x, y, R * np.linspace(1.15, 1.42, 7), white[name]).reshape(-1, 3), 60, axis=0) for im in (s["photo"], s["ours"])]
        out["iris"].append(np.log(light(rings[0]) / light(rings[1])))
        out["white"].append(np.log(light(beside[0]) / light(beside[1])))
        holes = [np.median(around(im, x, y, R * edge * np.linspace(0.15, 0.7, 6), low).reshape(-1, 3), 0) for im, edge in zip((s["photo"], s["ours"]), edges)]  # its lower half, where no lamp is mirrored
        out["hole"].append(np.log(light(holes[0]) / light(holes[1])))
        out["seen"].append([np.median(r[3:10], 0) for r in rings] + beside + holes)
    seen = np.mean(out["seen"], 0)
    return {"pupil": float(np.mean(out["pupil"])) if out["pupil"] else 0.0, "rho": rho, "iris": np.mean(out["iris"], 0), "white": np.mean(out["white"], 0), "hole": np.mean(out["hole"], 0), "hole_off": float(np.linalg.norm(np.subtract(*lab(seen[4:6])))), "iris_off": float(np.linalg.norm(np.subtract(*lab(seen[:2])))), "white_off": float(np.linalg.norm(np.subtract(*lab(seen[2:4])))), "seen": seen}


def corners(s: dict, forms: list, camera: dict) -> dict:
    """The white between iris and nose, at every millimetre from the inner corner: light in the photograph over light in ours. Both eyes, her left first, as in lids.json."""
    H, W = s["ours"].shape[:2]
    tall = np.tan(np.radians(camera["fov_y_deg"]) / 2)
    axes = np.array([camera["right"], camera["up"], camera["back"]])
    log, seen = [], []
    for e in forms:
        eye = object.__new__(Socket)
        eye.R, eye.size = 11.6 * e["size"], e["size"]
        for k in ("A", "F", "U", "ends", "nook", "gaze"):
            setattr(eye, k, np.array(e[k], np.float64))
        x0, y0, wx, wy, _ = eye.nook[0]
        a, b = (v.ravel() for v in np.meshgrid(np.arange(0.3, 12, 0.08), np.arange(-7, 7, 0.08), indexing="ij"))
        d = eye.unchart(np.stack([x0 + a * wx - b * wy, y0 + a * wy + b * wx], 1))
        lam, phi = eye.polar(d)
        tab = np.linspace(0, 1, len(e["upper"]))
        low, high = (np.interp(eye.place(lam), tab, e[k]) for k in ("lower", "upper"))
        q = (d * (eye.R + eye.corner(d))[:, None] / 1000 + np.array(e["centre"]) - camera["position"]) @ axes.T
        at = np.stack([(0.5 + 0.5 * q[:, 0] / -q[:, 2] / tall / camera["aspect"]) * W, (0.5 - 0.5 * q[:, 1] / -q[:, 2] / tall) * H], 1)
        x, y, r = next(v[1:] for v in s["eyes"] if v[0] == e["side"])
        free = (np.hypot(*(at - [x, y]).T) > 1.12 * r) & (eye.R * (phi - low) > 0.35) & (eye.R * (high - phi) > 0.6)
        light_ = [np.stack([cv2.remap(np.log(light(im))[..., c].astype(np.float32), np.float32(at[None, :, 0] - 0.5), np.float32(at[None, :, 1] - 0.5), cv2.INTER_LINEAR)[0] for c in range(3)], 1) for im in (s["laid"], s["ours"])]
        rows, pair = np.full((12, 3), np.nan), np.full((12, 2, 3), np.nan)
        for mm in range(12):
            k = free & (np.abs(a - mm) < 0.6)
            for v in light_:  # neither glints nor lashes
                y_ = v.sum(1)
                k &= (y_ > np.percentile(y_[free], 4)) & (y_ < (np.percentile(y_[k], 85) if k.sum() > 20 else np.inf))
            if k.sum() > 25:
                pair[mm] = [np.median(v[k], 0) for v in light_]
                rows[mm] = pair[mm, 0] - pair[mm, 1]
        known = np.flatnonzero(~np.isnan(rows[:, 0]))
        if len(known) < 3:
            log.append(None)
            continue
        rows = np.stack([np.interp(np.arange(12), known, rows[known, c]) for c in range(3)], 1)
        log.append(0.5 * rows + 0.25 * (rows[np.maximum(np.arange(12) - 1, 0)] + rows[np.minimum(np.arange(12) + 1, 11)]))
        seen.append(pair[known])
    if not seen:
        return {"log": log, "off": 0.0, "seen": np.zeros((2, 3))}
    seen = 255 * np.clip(film.shown(np.exp(np.concatenate(seen))), 0, 1)
    seen = 255 * np.where(seen / 255 <= 0.0031308, seen / 255 * 12.92, 1.055 * np.maximum(seen / 255, 1e-6) ** (1 / 2.4) - 0.055)
    return {"log": log, "off": float(np.linalg.norm(lab(seen[:, 0]) - lab(seen[:, 1]), axis=1).mean()), "seen": np.median(seen, 0)}


def reddened(who: str, off: dict, white: np.ndarray) -> None:
    """What the corners lack goes into the rows of lids.json, less what the white of the whole eye is about to get."""
    path = WEB / "lab" / "eyes" / who / "lids.json"
    about = json.loads(path.read_text())
    for e, rows in zip(about["eyes"], off["log"]):
        if rows is not None:
            now = np.clip(np.array(e["blush"]) * np.exp(TAKE * np.clip(rows - white, -1.2, 1.2)), 0.12, 1.8)
            for _ in range(2):  # from one millimetre to the next it changes softly, or one sees stripes
                now = 0.5 * now + 0.25 * (now[np.maximum(np.arange(12) - 1, 0)] + now[np.minimum(np.arange(12) + 1, 11)])
            e["blush"] = now.round(4).tolist()
    replaced(path, json.dumps(about).encode())


def rims(s: dict, forms: list, camera: dict) -> dict:
    """The wet rim of the lower lids, from a sixth to two thirds of a millimetre below the white: light in the photograph over light in ours."""
    H, W = s["ours"].shape[:2]
    tall, axes, got = np.tan(np.radians(camera["fov_y_deg"]) / 2), np.array([camera["right"], camera["up"], camera["back"]]), []
    for e in forms:
        eye = object.__new__(Socket)
        eye.R, eye.size = 11.6 * e["size"], e["size"]
        for k in ("A", "F", "U", "ends", "nook", "gaze"):
            setattr(eye, k, np.array(e[k], np.float64))
        a, b = (v.ravel() for v in np.meshgrid(np.arange(-16, 16, 0.08), np.arange(-9, 5, 0.08), indexing="ij"))
        d = eye.unchart(np.stack([a, b], 1))
        lam, phi = eye.polar(d)
        place = eye.place(lam)
        below = eye.R * (np.interp(place, np.linspace(0, 1, len(e["lower"])), e["lower"]) - phi)
        k = (below > 0.17) & (below < 0.65) & (place > 0.2) & (place < 0.8)
        q = (d[k] * eye.R / 1000 + np.array(e["centre"]) - camera["position"]) @ axes.T
        at = np.float32([(0.5 + 0.5 * q[:, 0] / -q[:, 2] / tall / camera["aspect"]) * W - 0.5, (0.5 - 0.5 * q[:, 1] / -q[:, 2] / tall) * H - 0.5])
        if k.sum() > 50:
            got.append([np.median([cv2.remap(np.log(light(im))[..., c].astype(np.float32), at[None, 0], at[None, 1], cv2.INTER_LINEAR)[0] for c in range(3)], 1) for im in (s["laid"], s["ours"])])
    if not got:
        return {"log": np.zeros(3), "seen": np.zeros((2, 3)), "off": 0.0}
    got = np.mean(got, 0)
    seen = np.clip(film.shown(np.exp(got)), 0, 1)
    seen = 255 * np.where(seen <= 0.0031308, seen * 12.92, 1.055 * np.maximum(seen, 1e-6) ** (1 / 2.4) - 0.055)
    return {"log": got[0] - got[1], "seen": seen, "off": float(np.linalg.norm(np.subtract(*lab(seen))))}


def wetted(who: str, off: np.ndarray) -> None:
    path = WEB / "lab" / "eyes" / who / "lids.json"
    about = json.loads(path.read_text())
    about["rim"] = np.clip(np.array(about.get("rim", [1.0, 1.0, 1.0])) * np.exp(TAKE * off), 0.4, 2.5).round(3).tolist()
    replaced(path, json.dumps(about).encode())


LOWER = (7, 163, 144, 145, 153, 154, 155), (249, 390, 373, 374, 380, 381, 382)  # the lower lids, as the face reader numbers them


def threads(im: np.ndarray, points: np.ndarray, mm: float) -> float:
    """How far a thread of light stands out along the very edge of both lower lids, over the eyeball inside it and the lid outside it. Each place is straightened to the edge first, which is found by its
    colour, since a glint hides it in the light: read in a band a few millimetres wide, the wet roots of the lashes were taken for tears, and she had a hard white line under each iris."""
    y = (light(im) @ np.array([0.2126, 0.7152, 0.0722])).astype(np.float32)
    red = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 1]
    o, u, out = np.arange(-2, 2.01, 0.05), np.arange(-1, 1.01, 0.05), []
    for ids in LOWER:
        line = np.stack([np.interp(np.linspace(0.6, 5.2, 120), range(7), points[list(ids), c]) for c in (0, 1)], 1)
        way = np.gradient(line, axis=0)
        n = np.c_[-way[:, 1], way[:, 0]] / np.linalg.norm(way, axis=1, keepdims=True)
        n *= np.sign(n[:, 1].sum())  # downward
        q = (line[:, None] + n[:, None] * o[None, :, None] / mm).astype(np.float32)
        v, r = (cv2.remap(g, q[..., 0], q[..., 1], cv2.INTER_LINEAR) for g in (y, red))
        step, mid = np.gradient(ndimage.gaussian_filter(r, (6, 3)), axis=1), np.abs(o) < 1.2
        at = ndimage.gaussian_filter1d(ndimage.median_filter(o[mid][step[:, mid].argmax(1)], 15), 4)
        w = np.stack([np.interp(a + u, o, row) for a, row in zip(at, v)])
        beside = np.maximum(*(np.median(w[:, (u * k > 0.35) & (u * k < 0.8)], 1) for k in (-1, 1)))
        out.append(np.maximum(w[:, np.abs(u) <= 0.3].max(1) - beside, 0).mean())
    return float(np.mean(out))


def tears(s: dict) -> float:
    """How bright the thread of tears along the lower lid is in the photograph, against ours."""
    hers, ours = (threads(im, s["points"], s["mm"]) for im in (s["laid"], s["ours"]))
    return (hers + 5e-4) / (ours + 5e-4)


def over(s: dict, now: list) -> list:
    """How much light the upper lid and its lashes take from iris and white right under them, beyond what the page's lamps lose there: `now` for the page as it is, and this is what it should be. The shade runs
    out downward over UNDER mm, the same on every eye, and the lower half of each iris says what is no shade but its colour."""
    H, W = s["ours"].shape[:2]
    y = [light(im) @ np.array([0.2126, 0.7152, 0.0722]) for im in (s["laid"], s["ours"])]
    steps, out = np.r_[0.5:2:0.5, 2:6.1:1], []
    for part, now_ in zip(("iris", "white"), now):
        g_, d_ = [], []
        for ids, (_, x, h, R) in zip(LIDS.values(), s["eyes"]):
            open_ = filled(ids, s["points"], (H, W)) > 0
            r = np.hypot(np.arange(W)[None] - x, np.arange(H)[:, None] - h) / R
            on = open_ & ((r > 0.4) & (r < 0.9) if part == "iris" else (r > 1.15) & (r < 2.6)) & (np.maximum(*y) < 0.75)  # no lamp
            below = (np.arange(H)[:, None] - np.where(open_.any(0), open_.argmax(0), H)[None]) * s["mm"]
            for a, b in zip(steps[:-1], steps[1:]):
                m = on & (below >= a) & (below < b)
                if m.sum() > 25:
                    g_.append((a + b) / 2)
                    d_.append(np.log(np.median(y[0][m]) / np.median(y[1][m])))
        g, d = np.exp(-np.array(g_) / UNDER), np.array(d_)
        if len(d) < 6 or g.min() > 0.25:  # an eye that hardly opens: no half of it is out of that shade
            out.append(now_)
            continue
        tried = np.arange(0, 0.61, 0.01)
        left = [(lambda e: np.abs(e - np.median(e)).mean())(d + np.log(1 - now_ * g) - np.log(1 - a * g)) for a in tried]
        out.append(float(tried[int(np.argmin(left))]))
    return out


def lashes(s: dict) -> dict:
    """How dark the strokes of the upper lashes are against the skin right beside them, in both pictures, a little way out from their roots, where one stands apart from the next."""
    H, W = s["ours"].shape[:2]
    mm, ink, seen = s["mm"], [], []
    zone = np.zeros((H, W), bool)
    for ids, (_, x, y, R) in zip(LIDS.values(), s["eyes"]):
        open_ = filled(ids, s["points"], (H, W))
        up = np.arange(H)[:, None] < y + 0.3 * R
        zone |= (cv2.distanceTransform(1 - open_, cv2.DIST_L2, 5) * mm < 7) & (cv2.dilate(open_, np.ones((3, 3), np.uint8), iterations=max(1, int(1.6 / mm))) == 0) & up & (np.abs(np.arange(W)[None] - x) < 3.2 * R)
    for ids in BROWS.values():
        zone &= cv2.dilate(filled(ids, s["points"], (H, W)), np.ones((3, 3), np.uint8), iterations=max(1, int(1.5 / mm))) == 0
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.6 / mm) | 1,) * 2)
    for im in (s["laid"], s["ours"]):
        a = np.log(light(im)).astype(np.float32)
        beside = np.dstack([cv2.GaussianBlur(cv2.morphologyEx(a[..., c], cv2.MORPH_CLOSE, disc), (0, 0), 0.4 / mm) for c in range(3)])
        d = (beside - a)[zone]
        k = d @ WEIGH
        core = k > np.percentile(k, 88)
        ink.append(np.maximum(k - 0.05, 0).mean())
        seen.append(np.median(im[zone][core], 0))
    return {"ink": np.array(ink), "seen": np.array(seen), "off": float(np.linalg.norm(np.subtract(*lab(np.array(seen)))))}


def brows(s: dict) -> dict:
    """How much light the brows take from the skin they lie on, in both pictures, where they are dense."""
    H, W = s["ours"].shape[:2]
    took, seen, skin, k = [[], []], [[], []], [], max(3, int(3.5 / s["mm"]))
    for ids in BROWS.values():
        m = filled(ids, s["points"], (H, W))
        m = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, int(0.6 / s["mm"])))
        ring = cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=k) - cv2.dilate(m, np.ones((3, 3), np.uint8), iterations=max(1, k // 2))
        for i, im in enumerate((s["laid"], s["ours"])):
            q = im[m > 0]
            y = light(q) @ [0.25, 0.5, 0.25]
            core = np.median(q[y < np.percentile(y, 40)], 0)
            skin.append(light(np.median(im[ring > 0], 0)))
            took[i].append(np.maximum(np.log(skin[-1] / light(core)), 0.02))
            seen[i].append(core)
    return {"took": np.mean(took, 1), "skin": np.mean(skin, 0), "seen": np.mean(seen, 1), "off": float(np.linalg.norm(np.subtract(*lab(np.mean(seen, 1)))))}


CREASE = 0.434  # a unit of `crease` in lids.json takes so much of the light in the middle of the line, as a natural logarithm: lids.js, half the logarithm of .42


def creases(s: dict) -> dict:
    """How dark the line is where the upper lid goes in under its fold, in both pictures: the darkest place three to nine mm over the edge of the lid, against the skin a good millimetre to both sides of it.
    Every column finds its own line first, since none lies as high as the next."""
    up, out = np.arange(0, 12, 0.1), []
    for im in (s["laid"], s["ours"]):
        y = (np.log(light(im)) @ [0.2126, 0.7152, 0.0722]).astype(np.float32)
        deep = []
        for top in (159, 386):
            x0, y0 = s["points"][top][:2]
            cols = []
            for dx in np.arange(-4, 4.1, 0.25):
                q = cv2.remap(y, np.full((1, len(up)), x0 + dx / s["mm"], np.float32), (y0 - up / s["mm"]).astype(np.float32)[None], cv2.INTER_LINEAR)[0]
                i = np.flatnonzero((up > 2.8) & (up < 8.5))
                j = i[np.argmin((q - cv2.GaussianBlur(q[None], (0, 0), 12)[0])[i])]
                cols.append(0.5 * (np.median(q[j - 14 : j - 7]) + np.median(q[j + 8 : j + 15])) - np.median(q[j - 1 : j + 2]))
            deep.append(float(np.median(cols)))
        out.append(float(np.mean(deep)))
    return {"deep": out, "off": out[0] - out[1]}


def stained(who: str, took: np.ndarray) -> list[float]:
    """The tint of the skin under a brow. No mixture of the two pigments is as red as a thin red brow looks: light that comes back between the hairs has been through them more than once, and the skin there is
    pinker. How light the brow is as a whole the hairs say themselves; what is left over in the one colour more than in the others goes into the tint. took: what the brow takes, in the photograph and in ours."""
    file = WEB / "lab" / "eyes" / who / "lashes.json"
    about = json.loads(file.read_text())
    if not about.get("stain"):
        return []
    if about.get("brows", {}).get("traced"):  # read stroke by stroke beside the page (face_traced.py): nothing is left to be made up for
        return about["stain_depth"]
    tint = np.asarray(Image.open(file.parent / "brows.png").convert("RGB")).reshape(-1, 3) / 255
    dense = -np.log(np.maximum(np.median(tint[tint[:, 1] <= np.percentile(tint[tint[:, 1] < 0.97, 1], 40)], 0), 0.02))
    depth = np.array(about.get("stain_depth", STAIN))
    more = np.asarray(took[0]) - took[1]
    own = about.get("brows", {}).get("own_strokes", False)  # then the tint holds the strokes of her own picture, and how dark the brow is as a whole is its business too. The page takes its root, and light passes hairs on its way in and out: 4
    about["stain_depth"] = np.clip(depth + TAKE * (2 * more if own else more - more.mean()) / np.maximum(dense, 0.05), 0.0, 6.0 if own else 1.6).round(3).tolist()
    replaced(file, json.dumps(about).encode())
    return about["stain_depth"]


def known(at: np.ndarray) -> np.ndarray:
    """Where the page's answer to which place of the skin a pixel shows can be believed. On the rims of lids and nostrils two surfaces share a pixel, and what comes out is a place in between that
    belongs to neither: far from what the pixels around it say."""
    ok = np.isfinite(at).all(-1)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    u = np.where(ok[..., None], np.nan_to_num(at), 0).astype(np.float32)
    odd = np.max([np.abs(u[..., c] - cv2.medianBlur(u[..., c], 5)) for c in range(2)], 0)
    return ok & (odd < 4 * np.median(odd[ok]) + 1.5e-3)


def under_lashes(shape: tuple[int, int], points: np.ndarray, mm: float) -> np.ndarray:
    """Where the lower lashes stand: from half a millimetre below the lower lid to four below it, and round the outer corner. 0 to 1."""
    H, W = shape
    out, y, x = np.zeros((H, W), np.float32), *np.mgrid[:H, :W].astype(np.float32)
    for ids in LIDS.values():
        outer, inner = points[ids[0]], points[ids[8]]
        along = (inner - outer) / max(np.linalg.norm(inner - outer), 1e-6)
        down = np.array([-along[1], along[0]]) * (1 if along[0] > 0 else -1)
        a, b = (((x - outer[0]) * v[0] + (y - outer[1]) * v[1]) * mm for v in (along, down))
        far = cv2.distanceTransform(1 - filled(ids, points, (H, W)), cv2.DIST_L2, 5) * mm
        wide = np.linalg.norm(inner - outer) * mm
        ramp = lambda v, lo, hi: np.clip((v - lo) / (hi - lo), 0, 1)
        w = ramp(far, 0.4, 0.8) * (1 - ramp(far, 2.6, 4.2)) * ramp(b, -1.5, 0.5) * ramp(a, -5.0, -3.0) * (1 - ramp(a, 0.72 * wide, 0.9 * wide))
        out = np.maximum(out, w)
    return out


def sockets(s: dict) -> dict:
    """The skin around the eyes: what light the photograph has more of than ours, colour by colour, without lashes and brows.

    On the lids lashes stand so close that hardly a place is free of them in both pictures at once. So each picture is asked by itself what colour the skin between its own lashes has.
    The lower lashes stand in skin that is dark itself, and that frames the eye: what there is lighter between two of them is no measure for it. There lashes and skin count together."""
    H, W = s["ours"].shape[:2]
    mm, bare = s["mm"], known(s["at"])
    hair = np.zeros((H, W), np.uint8)
    for ids in BROWS.values():
        hair |= cv2.dilate(filled(ids, s["points"], (H, W)), np.ones((3, 3), np.uint8), iterations=int(1.0 / mm))
    open_ = np.zeros((H, W), np.uint8)
    for ids in LIDS.values():
        open_ |= filled(ids, s["points"], (H, W))
    far = np.min([np.hypot((np.arange(W)[None] - x), 1.35 * (np.arange(H)[:, None] - y)) for _, x, y, _ in s["eyes"]], 0) * mm
    over = np.min([np.where(np.abs(np.arange(W) - x) < 3 * R, y, H) for _, x, y, R in s["eyes"]], 0)[None] > np.arange(H)[:, None]
    skin = np.where((hair == 0) & (cv2.dilate(open_, np.ones((3, 3), np.uint8), iterations=max(1, int(0.7 / mm))) == 0), 1.0, 0.0)
    soft = lambda a, r: cv2.GaussianBlur(a.astype(np.float32), (0, 0), r / mm)
    colours, sure, all_ = [], [], []
    for im in (s["laid"], s["ours"]):
        log = np.log(light(im)).astype(np.float32)
        all_.append(np.dstack([soft(log[..., c], 0.5) for c in range(3)]))
        y = log @ np.float32([0.2126, 0.7152, 0.0722])
        # A lash is darker than the lightest skin within a millimetre of it.
        w = np.clip(1 - (cv2.dilate(soft(y, 0.12), np.ones((int(1.6 / mm) | 1,) * 2)) - y - 0.08) / 0.12, 0.0, 1)
        if im is s["ours"]:
            # Where our lashes are is known. Skin that is dark without any of them in front is dark by mistake; only above the eye it is their roots.
            covered = 1 - bare.astype(np.uint8)
            roots = (cv2.dilate(covered, np.ones((int(2.0 / mm) | 1,) * 2)) > 0) & over
            # Between lashes that stand close the gaps are two or three pixels wide. What lies beside a lash there is told by how dark it is, or no skin would be left.
            w = np.where(roots, w * (1 - covered), 1 - cv2.dilate(covered, np.ones((3, 3), np.uint8)))
        w = w * skin
        # Finer on the lids, where a few millimetres lie between lashes and fold.
        colours.append([np.dstack([soft(log[..., c] * w, r) for c in range(3)]) / np.maximum(soft(w, r), 1e-3)[..., None] for r in (1.3, 0.6)])
        sure.append([soft(w, r) for r in (1.3, 0.6)])
    whole, fine = (np.minimum(a, b) for a, b in zip(*sure))
    near = (np.clip((15 - far) / 4, 0, 1) * np.clip(fine / 0.12, 0, 1))[..., None]
    broad, sharp = (a - b for a, b in zip(*colours))
    off = np.clip(broad + (sharp - broad) * near, -0.7, 0.7)
    low = under_lashes((H, W), s["points"], mm)
    off = off * (1 - low[..., None]) + np.clip(all_[0] - all_[1], -0.7, 0.35) * low[..., None]
    # The upper lid itself, from beside its edge to three millimetres above it.
    above = cv2.dilate(open_, np.ones((int(6.4 / mm) | 1, 3), np.uint8), iterations=1) > 0
    lid = np.zeros((H, W), bool)
    for _, x, y, R in s["eyes"]:
        lid |= above & (np.abs(np.arange(W)[None] - x) < 1.6 * R) & (np.arange(H)[:, None] < y)
    k = lid & (fine > 0.08)
    if k.sum() < 30:  # the lids stay as the skin has them, and whoever reads the log should look at them
        print("[settle] REMARK: no skin to be seen on the lids, neither beside nor between the lashes, so their colour was not compared", flush=True)
        none = np.zeros((2, 3))
        return {"log": np.where(lid[..., None], 0, off), "under": [1.0, 1.0], "sure": np.zeros((H, W)), "seen": none, "off": 0.0}
    seen = picture(np.array([np.exp(np.median(c[1][k], 0)) for c in colours]))
    return {"log": off, "under": [float(np.exp((v @ np.array([0.2126, 0.7152, 0.0722]))[low > 0.5].mean())) for v in all_], "sure": np.maximum(np.clip(whole / 0.12, 0, 1), low) * cv2.dilate(bare.astype(np.float32), np.ones((int(0.4 / mm) | 1,) * 2)) * np.clip((24 - far) / 10, 0, 1), "seen": seen, "off": float(np.linalg.norm(np.subtract(*lab(seen))))}


def repainted(who: str, s: dict, off: dict) -> float:
    """The correction of the skin around the eyes, laid into the skin's maps the way skin_meter.py does it for the whole face."""
    from . import brow_skin, close_ups as C
    from .skin_meter import HEAD, N, repaint

    # The lids only. Skin beside them and round the brows is measured with all the rest (skin_meter.py): what two steps paint drifts, for each makes up for the other.
    lids = cv2.GaussianBlur((C.areas_on(2048) == C.AREAS.index("eyes") + 1).astype(np.float32) * ~brow_skin.on(who, 2048, 1.0), (0, 0), 2.5)
    off = off | {"sure": off["sure"] * np.nan_to_num(C.read(lids, s["at"]))}
    y, x = np.nonzero((off["sure"] > 0.02) & (np.nan_to_num(s["at"], nan=9) < HEAD / N).all(-1))
    y, x = y[::3], x[::3]
    uv, want, sure = s["at"][y, x], np.clip(TAKE * off["log"][y, x], -0.6, 0.6), off["sure"][y, x]
    sums = np.zeros((HEAD, HEAD, 4), np.float32)
    np.add.at(sums, tuple(np.clip((uv * N).astype(int), 0, HEAD - 1)[:, ::-1].T), np.c_[want * sure[:, None], np.ones(len(want))].astype(np.float32))  # toward the rim the correction itself fades
    near, wide = (np.dstack([cv2.GaussianBlur(sums[..., c], (0, 0), r) for c in range(4)]) for r in (3.2, 14.0))  # the skin tucked into the fold is not seen: it goes with the skin beside it
    both = near + 0.02 * wide
    much = both[..., 3:]
    add = both[..., :3] / np.maximum(much, 1e-6) * np.clip(much / (0.3 * np.percentile(much[..., 0][sums[..., 3] > 0], 50)) - 0.3, 0, 1)
    return repaint(who, add)


def hair(who: str, name: str, book: dict) -> dict:
    """The hair of the head in both pictures at the same lightness, so that light and shade do not count as colour."""
    page = Face(who, None, "targets", 1200, name)
    try:
        photo, ours = page.draw(name, book[name]["lamp"], 0.8)
    finally:
        page.close()
    means, seen = [], []
    for im in (photo, ours):
        L = cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
        h = book[name]["hair_mask"] if "hair_mask" in book[name] else _hair(L)
        a, y = light(im[h]), L[..., 0][h]
        means.append(a.mean(0))
        seen.append([np.median(im[h][np.abs(y - l) < 4], 0) for l in np.percentile(y, (25, 50, 75))])
    seen = np.array(seen)
    return {"ratio": np.log(means[0] / means[1]), "seen": seen, "off": float(np.linalg.norm(lab(seen[0]) - lab(seen[1]), axis=1).mean())}


def _hair(L: np.ndarray) -> np.ndarray:
    """What is coloured like the hair above the forehead and lies beside the face."""
    h, w = L.shape[:2]
    top = L[: int(0.45 * h)].reshape(-1, 3)
    dark = top[top[:, 0] < 60]
    mid = np.median(dark, 0)
    near = np.hypot(L[..., 1] - mid[1] * np.clip(L[..., 0] / max(mid[0], 1), 0.6, 1.3), L[..., 2] - mid[2] * np.clip(L[..., 0] / max(mid[0], 1), 0.6, 1.3)) < 14
    m = (near & (L[..., 0] < 66) & (L[..., 0] > 6)).astype(np.uint8)
    m[int(0.62 * h) :] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, label, stat, _ = cv2.connectedComponentsWithStats(m)
    return np.isin(label, 1 + np.flatnonzero(stat[1:, cv2.CC_STAT_AREA] > 0.002 * h * w))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--face", help="the picture of the face, by its name in targets.json; without it the one called ..._neutral")
    p.add_argument("--cast", help="the picture that shows this person as cast; without it the one called ..._cast, or ..._hair_front, or else the face")
    p.add_argument("--hair", help="the picture of the hair from the front; without it the one called ..._hair_front")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--lids", action="store_true", help="correct the skin map around the eyes too")
    p.add_argument("--check", action="store_true")
    p.add_argument("--look", type=Path, help="a folder for what was compared")
    a = p.parse_args()
    from .skin import _faces

    who, book, finder = a.character, json.loads((WEB / "actors" / a.character / "targets.json").read_text()), _faces()[1]
    face, front = a.face or next((k for k in book if k.endswith("neutral")), None), a.hair or next((k for k in book if k.endswith("hair_front")), None)
    if not face:
        raise SystemExit(f"{who} has no picture of the face alone in targets.json; portrait.py puts it there")
    cast = a.cast or next((k for k in book if k.endswith("_cast")), None) or front or face
    if front and not a.hair and json.loads((WEB / "lab" / "hair" / who / "hair.json").read_text())["scalp"].get("look"):
        front = None  # hair_shine.py has fitted her hair to all portraits, dark and light places by themselves; one mean colour from the front would only spoil that
    ring = WEB / "lab" / "eyes" / who / "iris.json"
    bad: dict = {}
    lids = ring.parent / "lids.json"
    if not a.check:  # from here on the rows of the inner corners are what the page shows, without what form.js adds to them for eyes nobody has compared
        form = json.loads(lids.read_text())
        for e in form["eyes"]:
            e["blush"], e["blush_read"] = e.get("blush") or np.ones((12, 3)).tolist(), True
        replaced(lids, json.dumps(form).encode())
    # How much single lashes absorb is read in the close-up of one open eye. In a portrait dark thin ones and pale thick ones look alike, until light falls through them from behind.
    seen = json.loads((ring.parent / "lashes.json").read_text())
    inked = np.array(seen.get("measured", {}).get("absorbs") or [0, 0, 0], float)
    single = seen.get("brows", {}).get("absorbs", {}).get("strong")
    single = None if single is None else np.maximum(np.array(single, float), 0.05)
    for turn in range(1 if a.check else a.rounds + 1):
        last = a.check or turn == a.rounds
        s = look(who, cast, book, finder, tall=HIGH if cast == face else high_as(book, cast, face))
        about = json.loads(ring.read_text())
        i, b, k, wet, l = irises(s, about["pupil_mm"]), brows(s), sockets(s), tears(s), lashes(s)
        c, r = (f(s, json.loads(lids.read_text())["eyes"], book[cast]["camera"]) for f in (corners, rims))
        h = hair(who, front, book) if front else None
        bad = {"iris": i["iris_off"], "white": i["white_off"], "pupil": i["hole_off"], "corner": c["off"], "rim": r["off"], "brow": b["off"], "lash": l["off"], "lid": k["off"]} | ({"hair": h["off"]} if h else {})
        print(f"[settle] {'at the end' if last else 'round ' + str(turn + 1)}: off by " + ", ".join(f"{n} {v:.1f}" for n, v in bad.items()) + " (Lab)", flush=True)
        two = lambda q: " / ".join(str(np.rint(v).astype(int).tolist()) for v in q)
        print(f"         photograph / ours: iris {two(i['seen'][:2])}, white {two(i['seen'][2:4])}, pupil {two(i['seen'][4:6])}, toward the nose {two(c['seen'])}, wet rim {two(r['seen'])}, brow {two(b['seen'])}, lashes {two(l['seen'])}, lid {two(k['seen'])}, under the lower lashes light {k['under'][0]:.3f} / {k['under'][1]:.3f}, thread of tears x{wet:.2f}" + (f", hair {two(h['seen'][:, 1])}" if h else ""), flush=True)
        print(f"         her pupils are {np.exp(i['pupil']):.2f} times as wide as ours", flush=True)
        print("         light of the iris from the pupil to the rim, photograph over ours: " + " ".join(f"{v:.2f}" for v in np.exp(i["iris"]).mean(1)), flush=True)
        if a.look:
            a.look.mkdir(parents=True, exist_ok=True)
            x0, x1, y0, y1 = (int(v) for v in (min(e[1] for e in s["eyes"]) - 45 / s["mm"], max(e[1] for e in s["eyes"]) + 45 / s["mm"], s["eyes"][0][2] - 32 / s["mm"], s["eyes"][0][2] + 24 / s["mm"]))
            Image.fromarray(np.vstack([im[max(0, y0) : y1, max(0, x0) : x1] for im in (s["photo"], s["ours"])])).save(a.look / f"eyes_{turn}.png")
        if last:
            break
        rho = np.linspace(0, 0.92, len(about["fibre"]))
        g = np.exp(TAKE * np.clip(np.stack([np.interp(rho, i["rho"], cv2.GaussianBlur(i["iris"].astype(np.float32), (1, 5), 1.0)[:, c]) for c in range(3)], 1), -1.0, 1.0))
        for key in ("fibre", "gap"):
            about[key] = np.clip(np.array(about[key]) * g, 0.002, 0.95).round(4).tolist()
        about["white"] = np.clip(np.array(about["white"]) * np.exp(TAKE * i["white"]), 0.2, 1.6).round(4).tolist()
        about["hole"] = np.clip(np.array(about.get("hole", HOLE)) * np.exp(TAKE * np.clip(i["hole"], -1.5, 1.5)), 2e-4, 0.05).round(5).tolist()
        about["pupil_mm"] = round(float(np.clip(about["pupil_mm"] * np.exp(TAKE * np.clip(i["pupil"], -0.3, 0.3)), 1.5, 8)), 3)
        about["tear"] = round(float(np.clip(about.get("tear", 1.0) * np.clip(wet, 0.3, 2) ** TAKE, 0.05, 3)), 3)
        about["over"] = [round(w + TAKE * (v - w), 3) for v, w in zip(over(s, about.get("over", [0.0, 0.0])), about.get("over", [0.0, 0.0]))]
        replaced(ring, json.dumps(about).encode())
        reddened(who, c, i["white"])
        wetted(who, r["log"])
        form = json.loads(lids.read_text())
        fold = creases(s)
        if not seen.get("brows", {}).get("traced"):  # else face_traced.py has read the line itself, as wide and as uneven as it is
            form["crease"] = round(float(np.clip(form.get("crease", 0.0) + TAKE * fold["off"] / CREASE, 0, 6)), 3)
        replaced(lids, json.dumps(form).encode())
        print(f"         the crease of the upper lids takes {1 - np.exp(-fold['deep'][0]):.0%} of the light in the photograph and {1 - np.exp(-fold['deep'][1]):.0%} on the page: {form['crease']} deep")
        combed = "hairs of the brows as they were read" if seen.get("brows", {}).get("own_strokes") else dyed(who, "brow", lambda now, most: dye("brow", now, b["took"], b["skin"], most, single))
        print("         " + combed + "; " + dyed(who, "lash", lambda now, most: (l["ink"][0] / max(l["ink"][1], 1e-3), np.maximum(now, inked))) + f", hiding {np.round(100 * l['ink'], 1).tolist()}% of the lid's light", flush=True)
        print(f"         tint under the brows {stained(who, b['took'])} deep")
        if a.lids:
            repainted(who, s, k)
        if h:
            file = WEB / "lab" / "hair" / who / "hair.json"
            q = json.loads(file.read_text())
            colour = np.exp(-SHINE * np.sqrt(np.array(q["scalp"]["absorbs"]))) * np.exp(TAKE * np.clip(h["ratio"], -0.5, 0.5))
            q["scalp"]["absorbs"] = ((np.log(np.clip(colour, 0.004, 0.96)) / SHINE) ** 2).round(4).tolist()
            replaced(file, json.dumps(q, indent=1).encode())
    left = [f"{n} by {v:.1f}, allowed {LIMIT[n]:.0f}" for n, v in bad.items() if v > LIMIT[n]]
    print("GOOD" if not left else "still further off than one should see: " + "; ".join(left))
    return int(bool(left))


if __name__ == "__main__":
    raise SystemExit(main())
