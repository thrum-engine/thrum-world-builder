"""What the eyes in a photograph mirror: the window or lamp in front of the person, read out of both corneas.

    python -m thrum_pipeline.sculpt.joint.eye_mirror ciara-v8 <picture> [<picture> ...]      after portrait.py and eyes_make.py; 5 seconds a picture

The bright spot in a pupil is what makes eyes look alive, and it is a picture of the lamp: the front of an eye is a small round mirror whose form is known, and portrait.py knows
where the camera stood. So every point of an iris shows one direction of the room. What is brighter there than the iris round it, divided by how much a wet eye throws back, is how
bright the room is that way. The light worked out from the shading of a face (portrait.py) cannot give that: it knows how much light comes from where to within some 30 degrees.

Written into targets.json as `glint` of the picture's lamp: a small map of the room, in degrees round and up. web/lab/light.js puts it into the room that the eyes mirror.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .eyelids import Socket
from .settle_face import WEB, light, replaced

STEP = 0.7  # degrees to a point of the map
SPAN = (-75.0, 75.0), (-30.0, 80.0)  # round and up
BRIGHT = 3.0  # times a white wall: less than that is the room, which the shading of the face knows better
LID = 0.6  # mm below the edge of the upper lid: nearer to it stand the roots of its lashes, and lids are never quite where the sculpt has them
STREAK = 6.0  # degrees: the lashes hang before the lamp as dark streaks this wide at most
TO_Y = np.array([0.2126, 0.7152, 0.0722])


def cornea(eye: dict, gaze: np.ndarray, th: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points on the front of an eye in millimetres from its centre, and which way the surface faces there. The same form as `shell` in web/lab/eyes/ball.js."""
    bulge = lambda t: (1 - np.minimum(1, (t / eye["end"]) ** 2)) ** 2 * np.polyval(eye["bulge"][::-1], np.minimum(1, (t / eye["end"]) ** 2))
    r, h = eye["ball"] + bulge(th), 0.002
    slope = (bulge(th + h) - bulge(np.abs(th - h))) / (2 * h) / r
    z = gaze / np.linalg.norm(gaze)
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    way = np.cos(a)[..., None] * x + np.sin(a)[..., None] * y
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    n = (s - slope[..., None] * c) * way + (c + slope[..., None] * s) * z
    return (s * way + c * z) * r[..., None], n / np.linalg.norm(n, axis=-1, keepdims=True)


def sight(eyes: list[dict], about: dict, shot: dict) -> np.ndarray:
    """Where she looks, as `sight` in web/lab/beside.js has it: the line through each pupil of the picture meets the eyeball there."""
    cam, total = shot["camera"], np.zeros(3)
    high, w = np.tan(np.radians(cam["fov_y_deg"]) / 2), cam.get("window") or [0, 0, cam["aspect"], 1]
    for e in eyes:
        u, v = shot["pupils"][1 if e["centre"][0] > 0 else 0]
        d = np.array(cam["right"]) * (2 * (w[0] + u * w[2]) / cam["aspect"] - 1) * high * cam["aspect"] + np.array(cam["up"]) * (1 - 2 * (w[1] + v * w[3])) * high - np.array(cam["back"])
        d /= np.linalg.norm(d)
        c, deep = np.array(cam["position"]) - e["centre"], (about["limbus"] + 0.4) * e["size"] * 1e-3
        b = c @ d
        total += (c + d * (-b - np.sqrt(max(0.0, b * b - c @ c + deep * deep)))) / deep / 2
    return total / np.linalg.norm(total)


def between(e: dict, d: np.ndarray) -> np.ndarray:
    """Which directions from the middle of an eye come out between its lids."""
    eye = object.__new__(Socket)
    eye.R, eye.size = 11.6 * e["size"], e["size"]
    for k in ("A", "F", "U", "ends", "nook", "gaze"):
        setattr(eye, k, np.array(e[k], np.float64))
    lam, phi = eye.polar(d.reshape(-1, 3))
    tab = np.linspace(0, 1, len(e["upper"]))
    low, high = (np.interp(eye.place(lam), tab, e[k]) for k in ("lower", "upper"))
    return ((eye.R * (high - phi) > LID) & (eye.R * (phi - low) > 0.2)).reshape(d.shape[:-1])


def seen_in(e: dict, about: dict, gaze: np.ndarray, shot: dict, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One eye's map of the room, in white walls, and how well each direction of it is seen."""
    cam = shot["camera"]
    th, a = np.meshgrid(np.linspace(0.004, np.arcsin(about["iris"] * 0.93 / about["ball"]), 150), np.linspace(-np.pi, np.pi, 720, endpoint=False), indexing="ij")
    p, n = cornea(about, gaze, th, a)
    free = between(e, p / np.linalg.norm(p, axis=-1, keepdims=True))
    p = p * e["size"] * 1e-3 + e["centre"]
    v = np.array(cam["position"]) - p
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    c = (n * v).sum(-1, keepdims=True)
    r = 2 * c * n - v
    q, H, W = (p - cam["position"]) @ np.array([cam["right"], cam["up"], cam["back"]]).T, *rgb.shape[:2]
    high, w = np.tan(np.radians(cam["fov_y_deg"]) / 2), cam.get("window") or [0, 0, cam["aspect"], 1]
    x = ((0.5 + 0.5 * q[..., 0] / -q[..., 2] / high / cam["aspect"]) * cam["aspect"] - w[0]) / w[2] * W
    y = ((0.5 - 0.5 * q[..., 1] / -q[..., 2] / high) - w[1]) / w[3] * H
    got = np.stack([cv2.remap(rgb[..., k].astype(np.float32), np.float32(x - 0.5), np.float32(y - 0.5), cv2.INTER_LINEAR) for k in range(3)], -1)
    got = light(got)
    # The iris itself, ring by ring, from the lower two thirds: the lamp stands above and so do the lashes.
    down = np.sin(a[0]) < 0.35
    own = np.nanmedian(np.where(free[..., None], got, np.nan)[:, down], 1)[:, None]
    back = 0.025 + 0.975 * (1 - np.clip(c, 0, 1)) ** 5
    room = np.maximum(got - 1.25 * own, 0) / back
    az, el = np.degrees(np.arctan2(r[..., 0], r[..., 2])), np.degrees(np.arcsin(np.clip(r[..., 1], -1, 1)))
    (a0, a1), (e0, e1) = SPAN
    wide, tall = round((a1 - a0) / STEP), round((e1 - e0) / STEP)
    i, j = np.floor((az - a0) / STEP).astype(int), np.floor((el - e0) / STEP).astype(int)
    ok = (i >= 0) & (i < wide) & (j >= 0) & (j < tall) & (r[..., 2] > 0.05) & free
    k = (j * wide + i)[ok]
    part = (th * 1.0)[ok]  # every pixel of the eye counts alike, however many rays the grid sends there
    weight = np.bincount(k, part, wide * tall)
    total = np.stack([np.bincount(k, part * room[..., q_][ok], wide * tall) for q_ in range(3)], -1)
    s = 0.6 / STEP
    weight, total = cv2.GaussianBlur(weight.reshape(tall, wide), (0, 0), s), np.stack([cv2.GaussianBlur(total[:, q_].reshape(tall, wide), (0, 0), s) for q_ in range(3)], -1)
    return total / np.maximum(weight, 1e-9)[..., None], weight > 1e-4


def lamp_of(room: np.ndarray, seen: np.ndarray) -> np.ndarray | None:
    """The lamp alone, without the streaks that lashes draw over it. Row 0 is the lowest."""
    size = max(3, int(round(STREAK / STEP)) | 1)
    whole = cv2.morphologyEx(room.astype(np.float32), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    y = whole @ TO_Y.astype(np.float32)
    n, mark, stats, _ = cv2.connectedComponentsWithStats(((y > BRIGHT) & seen).astype(np.uint8))
    if n < 2:
        return None
    best = 1 + int(np.argmax([y[mark == k].sum() for k in range(1, n)]))
    if stats[best, cv2.CC_STAT_AREA] * STEP**2 < 12:  # a speck of tears, no lamp
        return None
    near = cv2.dilate((mark == best).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    out = np.where(near[..., None], whole, 0)
    # The upper lid hides its top. There it goes on as it was, so that lids that stand a hair higher do not show a cut edge.
    for i in np.nonzero(near.any(0))[0]:
        top = np.nonzero(near[:, i])[0].max()
        if not seen[min(top + 3, len(seen) - 1), i] or top > len(seen) - 4:
            out[top : top + round(8 / STEP), i] = out[max(0, top - 2), i]
    return out


def shifted(a: np.ndarray, by: np.ndarray) -> np.ndarray:
    return cv2.warpAffine(a.astype(np.float32), np.float32([[1, 0, by[0]], [0, 1, by[1]]]), a.shape[1::-1])


def read(rgb: np.ndarray, shot: dict, forms: dict) -> dict | None:
    """The lamp that both eyes of this picture mirror, or None where they show none."""
    gaze = sight(forms["eyes"], forms["eye"], shot)
    maps = [lamp_of(*seen_in(e, forms["eye"], gaze, shot, rgb)) for e in forms["eyes"]]
    maps = [m for m in maps if m is not None]
    if not maps:
        return None
    grid = np.stack(np.meshgrid(np.arange(maps[0].shape[1]), np.arange(maps[0].shape[0])), -1)
    middle = [(m @ TO_Y)[..., None] for m in maps]
    middle = [(grid * w).sum((0, 1)) / w.sum() for w in middle]
    if len(maps) == 2 and np.linalg.norm(middle[0] - middle[1]) * STEP > 25:  # not the same thing in both
        maps, middle = [max(zip(maps, middle), key=lambda q: q[0].sum())[0]], [np.mean(middle, 0)]
    at = np.mean(middle, 0)
    lamp = np.mean([shifted(m, at - c) for m, c in zip(maps, middle)], 0)
    y = lamp @ TO_Y
    lamp = y[..., None] + 0.5 * (lamp - y[..., None])  # its colour is read beside an iris that has more of one light than of another
    rows, cols = np.nonzero(y.max(1) > 0.02)[0], np.nonzero(y.max(0) > 0.02)[0]
    r0, r1, c0, c1 = max(rows[0] - 2, 0), rows[-1] + 3, max(cols[0] - 2, 0), cols[-1] + 3
    lamp = lamp[r0:r1, c0:c1]
    lit = lamp @ TO_Y > BRIGHT
    return {"az": round(SPAN[0][0] + (c0 + 0.5) * STEP, 3), "el": round(SPAN[1][0] + (r0 + 0.5) * STEP, 3), "step": STEP, "width": int(lamp.shape[1]), "height": int(lamp.shape[0]),
            "half": base64.b64encode(lamp.astype(np.float16).tobytes()).decode(),
            "seen": {"round": round(float(SPAN[0][0] + (at[0] + 0.5) * STEP), 1), "up": round(float(SPAN[1][0] + (at[1] + 0.5) * STEP), 1), "square_degrees": round(float(lit.sum()) * STEP**2),
                     "white_walls": round(float(np.median((lamp @ TO_Y)[lit])), 1), "eyes": len(maps), "apart": round(float(np.linalg.norm(middle[0] - middle[-1]) * STEP), 1)}}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("pictures", nargs="+", type=Path)
    p.add_argument("--check", action="store_true", help="only tells, changes nothing")
    a = p.parse_args()
    shelf = WEB / "actors" / a.character / "targets.json"
    forms = json.loads((WEB / "lab" / "eyes" / a.character / "lids.json").read_text())
    for path in a.pictures:
        shot = json.loads(shelf.read_text()).get(path.stem) or {}
        if not shot.get("pupils") or not shot.get("lamp"):
            print(f"[eye mirror] {path.stem}: no camera with both pupils in targets.json (portrait.py finds them), left out")
            continue
        got = read(np.asarray(Image.open(path).convert("RGB")), shot, forms)
        print(f"[eye mirror] {path.stem}: " + (f"a lamp {got['seen']['round']:.0f} degrees round and {got['seen']['up']:.0f} up, {got['seen']['square_degrees']} square degrees, as bright as {got['seen']['white_walls']:.0f} white walls, "
              f"seen in {got['seen']['eyes']} eyes that differ by {got['seen']['apart']:.1f} degrees" if got else "no lamp in the eyes"), flush=True)
        if a.check:
            continue
        book = json.loads(shelf.read_text())  # as it is by now
        book[path.stem]["lamp"]["glint"] = got or {"width": 0, "height": 0}  # eyes that mirror no lamp must not get one on the page
        replaced(shelf, json.dumps(book, indent=1).encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
