"""Turn 360 degree photographs of real places into light the pages can use: a lamp for the shadows, the light from all round, and a picture for behind.

    python -m thrum_pipeline.sculpt.joint.places        writes web/public/lab/light/{places.json, <place>.bin, <place>_all.bin, <place>_behind.bin, <place>.jpg}

The strongest light of a place (window, sun, softbox) becomes a lamp, since only a lamp throws a clear shadow, and is taken out of the light from all round.
`<place>_all.bin` still has it, for what shows in an eye or on a wet lip. Every place is turned so that its lamp stands in front of the person, to the left of the picture.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FROM, TO = ROOT / "workspace/downloads/polyhaven", ROOT / "web/public/lab/light"
LUM = np.float32([0.2126, 0.7152, 0.0722])
EMBER = np.float32([2.203, 0.734, 0.095])  # light of 2300 K, brightness 1: the sun on the horizon is no redder, but a camera that runs out of green and blue says it is

# pale: how far the place's own colours are taken out, for a room whose walls would tint the skin; lift: how much higher the lamp stands than the photograph has it.
# at: how far the photograph is turned, in degrees; reach: how wide the lamp's own light is cut out; blur: how far the background is out of focus, in degrees.
PLACES = {
    "Window": {"file": "lebombo", "lamp": (35, -1), "az": 50, "reach": (32, 28), "wide": 7.6, "white": 1.0, "pale": 0.7, "lift": 14, "blur": 1.0, "behind": 1.0, "about": "Beside a large window in a bright room with pale walls"},
    "Door": {"file": "small_empty_room_1", "lamp": (52, 2), "az": -48, "reach": (26, 34), "wide": 6, "blur": 0.9, "behind": 0.9, "about": "Beside a balcony door in an empty room, dim behind"},
    "Shade": {"file": "forest_slope", "lamp": None, "az": -38, "reach": (16, 16), "wide": 5, "blur": 1.0, "behind": 1.0, "about": "Among tall trees, sun through the branches"},
    "Sun": {"file": "kloofendal_48d_partly_cloudy", "lamp": None, "az": -42, "reach": (9, 9), "wide": 1, "blur": 0.7, "behind": 1.0, "about": "Open land, sun at 48 degrees, a few clouds"},
    "Evening": {"file": "venice_sunset", "lamp": None, "az": 148, "reach": (10, 10), "wide": 2, "blur": 0.9, "behind": 1.0, "about": "By the water at sunset, the sun behind"},
    "Studio": {"file": "studio_small_09", "flip": True, "lamp": (125, 14), "az": -48, "reach": (20, 20), "wide": 7, "blur": 0.6, "behind": 1.0, "about": "Photo studio with two large softboxes"},
}


def sphere(h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direction, azimuth, elevation and solid angle of every pixel, laid out as three.js reads such a picture: azimuth 0 is where the camera stands,
    90 the person's left and the middle column; row 0 is straight up."""
    w = 2 * h
    el = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    az = np.pi / 2 - ((np.arange(w) + 0.5) / w * 2 - 1) * np.pi
    E, A = np.meshgrid(el, az, indexing="ij")
    return np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1).astype(np.float32), np.degrees(A), np.degrees(E), (np.cos(E) * (np.pi / h) * (2 * np.pi / w)).astype(np.float32)


def turned(a: np.ndarray, degrees: float) -> np.ndarray:
    return np.roll(a, -round(degrees / 360 * a.shape[1]), 1)


def disc(a: np.ndarray, degrees: float) -> np.ndarray:
    """What a lens focused on the person makes of it: every point a small disc. Wider towards the poles, as the map is."""
    h, w = a.shape[:2]
    r = degrees / 180 * h
    if r < 0.6:
        return a
    pad = int(np.ceil(r * 4)) + 2
    b, out = np.concatenate([a[:, -pad:], a, a[:, :pad]], 1), np.zeros_like(a)
    step = 32
    for y in range(0, h, step):
        el = abs((0.5 - (y + step / 2) / h) * np.pi)
        rx = min(r / max(np.cos(el), 0.12), pad - 1)
        yy, xx = np.mgrid[-int(np.ceil(r)) : int(np.ceil(r)) + 1, -int(np.ceil(rx)) : int(np.ceil(rx)) + 1]
        k = np.clip((1.0 - np.hypot(yy / r, xx / rx)) * r + 0.5, 0, 1).astype(np.float32)
        y0, y1 = max(0, y - k.shape[0]), min(h, y + step + k.shape[0])
        part = cv2.filter2D(b[y0:y1], -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
        out[y : y + step] = part[y - y0 : y - y0 + step, pad:-pad]
    return out


def small(a: np.ndarray, d_h: int, weight: np.ndarray) -> np.ndarray:
    """Averaged down, every pixel counted by the area of sky it stands for."""
    size = (2 * d_h, d_h)
    return cv2.resize(a * weight[..., None], size, interpolation=cv2.INTER_AREA) / cv2.resize(weight, size, interpolation=cv2.INTER_AREA)[..., None]


def make(name: str, p: dict) -> dict:
    a = cv2.imread(str(FROM / f"{p['file']}.hdr"), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    if p.get("flip"):
        a = a[:, ::-1]
    d, az, el, area = sphere(a.shape[0])
    if p["lamp"] is None:
        y = cv2.GaussianBlur(a @ LUM, (0, 0), 4) * (el > 0)
        j, i = np.unravel_index(y.argmax(), y.shape)
        at = (float(az[j, i]), float(el[j, i]))
    else:
        at = p["lamp"]
    a = turned(a, p["az"] - at[0])
    a += ((a @ LUM)[..., None] - a) * p.get("pale", 0)
    # The camera's white balance: three quarters of the way, unless told otherwise, to what a white card in front of the person would need.
    face = np.maximum(d[..., 2] * 0.9 + d[..., 1] * 0.35, 0)
    white = (a * (area * face)[..., None]).sum((0, 1))
    a = a * (float(white @ LUM) / white) ** p.get("white", 0.75)
    # The lamp: what is brighter than its surroundings, within reach of the brightest place.
    x = (az - p["az"] + 540) % 360 - 180
    near = np.clip(1.25 - np.hypot(x * np.cos(np.radians(at[1])) / p["reach"][0], (el - at[1]) / p["reach"][1]), 0, 0.25) * 4
    Y = a @ LUM
    ring = (near <= 0) & (np.hypot(x * np.cos(np.radians(at[1])) / p["reach"][0], (el - at[1]) / p["reach"][1]) < 2.2)
    floor = np.percentile(Y[ring], 60)
    over = near * np.clip(1 - 1.5 * floor / np.maximum(Y, 1e-6), 0, 1)
    lamp = a * over[..., None]
    flux = (lamp * area[..., None]).sum((0, 1))
    if flux[0] * EMBER[1] > flux[1] * EMBER[0]:
        a = a - lamp + (lamp @ LUM)[..., None] * EMBER
        lamp = (lamp @ LUM)[..., None] * EMBER
    way = (d * (lamp @ LUM * area)[..., None]).sum((0, 1))
    way /= np.linalg.norm(way)
    E = (lamp * (area * np.maximum(d @ way, 0))[..., None]).sum((0, 1))
    rest = a - lamp
    if "lift" in p:  # the camera of the photograph stood at half the window's height; most of its light comes from the sky in its upper part
        side, up = way * [1, 0, 1] / np.hypot(way[0], way[2]), np.radians(np.degrees(np.arcsin(way[1])) + p["lift"])
        way = (side * np.cos(up) + np.float32([0, np.sin(up), 0])).astype(np.float32)
    # What a card facing between lamp and camera gets, all told: the camera is set for that.
    card = way * np.float32([1, 0.6, 1]) + np.float32([0, 0.1, 1.0])
    card = card / np.linalg.norm(card)
    if way[2] < 0:  # lit from behind: set for the side that is seen
        card = np.float32([0, 0.2, 1]) / np.linalg.norm([0, 0.2, 1])
    ref = float((rest @ LUM * area * np.maximum(d @ card, 0)).sum() + (E @ LUM) * max(float(way @ card), 0))
    a, rest, E = a * 3 / ref, rest * 3 / ref, E * 3 / ref
    TO.mkdir(parents=True, exist_ok=True)
    for tail, m, h in (("", rest, 128), ("_all", a, 256)):
        small(m, h, area)[::-1].astype(np.float16).tofile(TO / f"{name.lower()}{tail}.bin")  # row 0 at the bottom, as the pages paint it
    behind = disc(a * p["behind"], p["blur"])
    code = np.clip(behind / 4, 0, 1)
    code = np.where(code <= 0.0031308, code * 12.92, 1.055 * code ** (1 / 2.4) - 0.055)
    # A wall seen through a long lens is this picture enlarged ten times: there the squares of a jpg and the steps of eight bits show as patches. Only a phone gets that one.
    small(behind, 384, area)[::-1].astype(np.float16).tofile(TO / f"{name.lower()}_behind.bin")
    cv2.imwrite(str(TO / f"{name.lower()}.jpg"), (code[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 92])
    lum = float(E @ LUM)
    return {"about": p["about"], "key": {"az": round(float(np.degrees(np.arctan2(way[0], way[2]))), 1), "el": round(float(np.degrees(np.arcsin(way[1]))), 1), "colour": (E / lum).round(3).tolist(), "E": round(lum, 3), "wide": p["wide"]},
            "ref": 3.0, "file": name.lower(), "small": [256, 128], "all": [512, 256], "behind": [768, 384], "white": 4, "from": p["file"]}


def main() -> None:
    book = {}
    for name, p in PLACES.items():
        book[name] = make(name, p)
        k = book[name]["key"]
        print(f"[places] {name}: lamp {k['az']:.0f} deg round, {k['el']:.0f} up, {k['E']:.2f} of 3.00, colour {k['colour']}")
    (TO / "places.json").write_text(json.dumps(book, indent=1))


if __name__ == "__main__":
    main()
