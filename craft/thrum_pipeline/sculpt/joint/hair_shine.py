"""How deep the colour of somebody's hair is, how much it shines and how softly its shade falls, read from their portraits with the page itself.

    python -m thrum_pipeline.sculpt.joint.hair_shine <id> <portraits with hair> [--rounds 2] [--check] [--look <folder>]

Hair that gives back the same light everywhere looks dry and felted, however right its colour is on the average. What makes it lustrous is that the light runs along the strands in ribbons: bright
where a wave turns so that it mirrors the room, deep in colour between. So here not one colour is compared but how light lies on the hair: the colour of its lightest, its middle and its darkest
places, how much the ribbons stand out along the strands, how much one strand differs from the next, and the colour of the roots above the forehead. Seven numbers of the page are then turned until
ours has what the photographs have: the three of the pigment (`absorbs`), how much of the room and the lamp a hair mirrors (`silver`, `gloss`), how much of that stays white (`white`), how far light
gets into the mass (`tail`), and how much of what the skin throws back comes through the roots (`lets`).

They go into `scalp.absorbs` and `scalp.look` of the person's hair.json. Comes after the lamps (skin_light_page.py) and after the hair is laid (hair_lay.py); nothing here is set for one colour of hair.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.optimize import lsq_linear

from .settle_face import WEB, Face, replaced

HIGH = 1400
TIMES = 8  # pictures averaged into one (web/lab/lens.js): what a photograph shows is far finer than one drawing of it
BANDS = ((110, 55), (55, 0), (0, -60), (-60, -135))  # heights over the middle of the skull, millimetres
CLASSES = ((5, 20), (40, 60), (80, 95))  # of the lightness: its dark, middle and light places
ROOTS = (3, 14), 35  # millimetres above the hairline, and to either side of the middle of the forehead
LOOK = ("silver", "tail", "white", "lets")
START = {"silver": 0.2, "tail": 0.6, "white": 0.15, "lets": 0.3}
LOW = np.array([0.003, 0.006, 0.01, 0.02, 0.2, 0.04, 0.15])  # with less than .15 of the skin's light the hairs at the temples are a black comb on a lit forehead
MOST = np.array([0.6, 1.2, 2.5, 0.6, 0.95, 0.5, 0.6])
STEP = np.array([0.3, 0.3, 0.3, 0.45, 0.35, 0.45, 0.8])  # tried to either side, as a logarithm
SET = """o=>{const l=beside.stage.others.hair.long,u=l.uniforms;if(o.absorbs)l.dye(o.absorbs);for(const k in o.look??{})u[k].value=o.look[k]}"""


def said(x: np.ndarray) -> dict:
    """The numbers of the page for one set of the seven."""
    return {"absorbs": [round(float(v), 4) for v in x[:3]], "look": {"silver": round(float(x[3]), 4), "gloss": round(min(1.5, 2.2 * float(x[3])), 4), "tail": round(float(x[4]), 4), "white": round(float(x[5]), 4), "lets": round(float(x[6]), 4)}}


def ruler(who: str, name: str, high: int) -> tuple[float, float, float, float]:
    """Pixels a millimetre at the head, the row and the column (from the middle) of the picture at the middle of the skull, and how far the head is turned away, in degrees."""
    cam = json.loads((WEB / "actors" / who / "targets.json").read_text())[name]["camera"]
    middle = np.array(json.loads((WEB / "lab/hair" / who / "hair.json").read_text())["scalp"]["middle"])
    f, q = 0.5 * high / np.tan(np.radians(cam["fov_y_deg"]) / 2), middle - np.array(cam["position"])
    far = -(q @ np.array(cam["back"]))
    return f / far / 1e3, high / 2 - f * (q @ np.array(cam["up"])) / far, f * (q @ np.array(cam["right"])) / far, float(np.degrees(np.arctan2(cam["back"][0], cam["back"][2])))


def shown(who: str, name: str, shape: tuple[int, int]) -> np.ndarray:
    """What of a portrait is hair, as it was found when its strokes were read (hair_lines.py)."""
    lines = WEB / "lab/hair" / f"{who}-try"
    about, data = json.loads((lines / "lines.json").read_text()), (lines / "lines.bin").read_bytes()
    v = next(v for v in about["views"] if Path(v["file"]).stem == name)
    many = np.frombuffer(data, np.int8, 3 * v["wide"] * v["high"], v["at"]).reshape(v["high"], v["wide"], 3)[..., 2].astype(np.float32)
    scale = Image.open(WEB.parents[1] / v["file"]).size[1] / shape[0]
    x, y = np.meshgrid((np.arange(shape[1]) + 0.5) * scale, (np.arange(shape[0]) + 0.5) * scale)
    (cx, cy), px = v["at_middle"], v["pixels_a_mm"]
    at = lambda a, b: ((a - b) / v["cell"]).astype(np.float32)
    return cv2.remap(many, at((x - cx) / px, v["left"]), at(v["top"], (cy - y) / px), cv2.INTER_LINEAR) > 80


def flow(light: np.ndarray, px: float) -> tuple[np.ndarray, np.ndarray]:
    """The way strands run at every place, over two millimetres."""
    g = cv2.GaussianBlur(light, (0, 0), 0.25 * px)
    x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    a, b, c = (cv2.GaussianBlur(v, (0, 0), 2 * px) for v in (x * x, y * y, x * y))
    turn = 0.5 * np.arctan2(2 * c, a - b) + np.pi / 2
    return np.cos(turn).astype(np.float32), np.sin(turn).astype(np.float32)


def along(light: np.ndarray, on: np.ndarray, px: float, far: int = 3) -> np.ndarray:
    """The mean of the light along the strand through every place, so many millimetres to either side."""
    H, W = light.shape
    (dx, dy), w = flow(light, px), on.astype(np.float32)
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    total, count, much = light * w, w.copy(), light * w
    for sign in (1, -1):
        x, y, wx, wy = X, Y, dx * sign, dy * sign
        for _ in range(far):
            u, v = cv2.remap(dx, x, y, cv2.INTER_LINEAR), cv2.remap(dy, x, y, cv2.INTER_LINEAR)
            s = np.where(u * wx + v * wy < 0, -1, 1).astype(np.float32)
            wx, wy = u * s, v * s
            x, y = (x + wx * px).astype(np.float32), (y + wy * px).astype(np.float32)
            total, count = total + cv2.remap(much, x, y, cv2.INTER_LINEAR), count + cv2.remap(w, x, y, cv2.INTER_LINEAR)
    return total / np.maximum(count, 1e-3)


def roots(on: np.ndarray, px: float, middle: float, column: float) -> np.ndarray:
    """The hair just above the forehead, where the skin beneath still shows."""
    out, (low, high), wide = np.zeros_like(on), *ROOTS
    for x in range(max(0, round(column - wide * px)), min(on.shape[1], round(column + wide * px))):
        rows = np.flatnonzero(on[: round(middle), x])
        if not len(rows):
            continue
        gap = np.flatnonzero(np.diff(rows) > 3 * px)
        end = rows[gap[0]] if len(gap) else rows[-1]
        if end - rows[0] > 1.3 * high * px and not on[end + 1 : round(end + 15 * px), x].any():
            out[round(end - high * px) : round(end - low * px), x] = True
    return out


def measure(rgb: np.ndarray, on: np.ndarray, px: float, middle: float, root: np.ndarray | None = None) -> dict:
    """How light lies on hair: colours of its dark, middle and light places, and by height how much ribbons and single strands stand out, as shares of the light."""
    im = rgb.astype(np.float32)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 0.35 * px) / 255, cv2.COLOR_RGB2LAB)
    L, height = lab[..., 0], (middle - np.arange(len(im)))[:, None] / px * np.ones(im.shape[1])
    edges = np.percentile(L[on], [v for c in CLASSES for v in c]).reshape(-1, 2)
    colours = np.array([lab[on & (L >= a) & (L <= b)].mean(0) for a, b in edges])
    light, w = np.log(im @ np.float32([0.2126, 0.7152, 0.0722]) + 6), on.astype(np.float32)
    ribbon = along(light, on, px)
    around = cv2.GaussianBlur(light * w, (0, 0), 6 * px) / np.maximum(cv2.GaussianBlur(w, (0, 0), 6 * px), 1e-3)
    parts = [on & (height < a) & (height >= b) for a, b in BANDS]
    spread = lambda v: np.array([v[k].std() if k.sum() > 400 * px * px else np.nan for k in parts])
    return {"colours": colours, "ribbons": spread(ribbon - around), "strands": spread(light - ribbon), "roots": lab[root].mean(0) if root is not None and root.sum() > 100 * px * px else np.full(3, np.nan)}


def apart(hers: dict, ours: dict) -> np.ndarray:
    """How far ours is off, everything in about the steps an eye can tell. Ribbons and strands follow from how the hair is laid as well, so they count for less than the colours."""
    return np.nan_to_num(np.concatenate([((ours["colours"] - hers["colours"]) / [4, 3, 3]).ravel(), np.log(ours["ribbons"] / hers["ribbons"]) / 0.3, np.log(ours["strands"] / hers["strands"]) / 0.6, (ours["roots"] - hers["roots"]) / [4, 3, 3]]))


def view(job: tuple) -> dict:
    """One portrait on a page of its own: what it shows, and what ours shows for each set of the seven numbers."""
    who, name, tries, folder = job
    lamp = json.loads((WEB / "actors" / who / "targets.json").read_text())[name]["lamp"]
    page, pictures = Face(who, None, "targets", HIGH, name), []
    try:
        page.page.evaluate("n=>{beside.stage.lens.times=n}", TIMES)
        turn = lambda o: page.page.evaluate(SET, o)
        # Ours is hair wherever the picture changes with its colour.
        for i, deep in enumerate((0.004, 0.6)):
            turn({"absorbs": [deep] * 3, "look": {"silver": 0.02, "gloss": 0.05}})
            pictures.append(page.draw(name, lamp, 0.6 if not i else 0.25))
        photo, both = pictures[0][0], [cv2.cvtColor(p[1], cv2.COLOR_RGB2GRAY).astype(np.float32) for p in pictures]
        ours = []
        for x in tries:
            turn(said(x))
            ours.append(page.draw(name, lamp, 0.25)[1])
    finally:
        page.close()
    px, middle, column, turned = ruler(who, name, len(photo))
    hair, mine = shown(who, name, photo.shape[:2]), cv2.GaussianBlur(both[0] - both[1], (0, 0), 0.5 * px) > 25
    on, column = hair & mine, column + photo.shape[1] / 2
    root = [roots(m, px, middle, column) if abs(turned) < 15 else None for m in (hair, mine)]  # each by its own hairline: ours may lie a little higher
    # Hair in both, away from its rim: there ground and skin shine through.
    on = cv2.erode(cv2.morphologyEx(on.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=int(px)), np.ones((3, 3), np.uint8), iterations=int(3 * px)) > 0
    hers = measure(photo, on, px, middle, root[0])
    if folder:
        cut = photo.copy()
        cut[~on] = cut[~on] // 3 + 160
        Image.fromarray(np.concatenate([photo, ours[0], cut], 1)).save(Path(folder) / f"{name}.jpg", quality=92)
    return {"name": name, "hers": hers, "ours": [measure(o, on, px, middle, root[1]) for o in ours], "area_cm2": float(on.sum() / px**2 / 100)}


def draw(who: str, names: list[str], tries: list[np.ndarray], folder: str | None = None) -> list[dict]:
    with ProcessPoolExecutor(min(3, len(names))) as pool:
        return list(pool.map(view, [(who, n, tries, folder) for n in names]))


def better(x: np.ndarray, tried: list[np.ndarray], views: list[dict], hold: float = 0.5, far: float = 0.55) -> np.ndarray:
    """The set of seven at which ours is nearest to hers, by what each of them changed; `hold` keeps those that hardly matter where they are, and none goes further than `far` at once."""
    r = [np.concatenate([apart(v["hers"], v["ours"][i]) for v in views]) for i in range(len(tried))]
    J = np.array([(a - r[0]) / np.log(t[i] / x[i]) for i, (a, t) in enumerate(zip(r[1:], tried[1:]))]).T
    w = 1 / np.sqrt(np.maximum(1, np.abs(r[0]) / 2))  # one place that is far off for a reason of its own does not pull all the rest
    low, high = np.maximum(np.log(LOW / x), -far) - 1e-6, np.minimum(np.log(MOST / x), far) + 1e-6
    d = lsq_linear(np.vstack([J * w[:, None], hold * np.eye(len(x))]), np.r_[-w * r[0], np.zeros(len(x))], (low, high)).x
    return np.clip(x * np.exp(d), LOW, MOST)


def report(views: list[dict], i: int = 0) -> str:
    out = []
    for v in views:
        a, b = v["hers"], v["ours"][i]
        two = lambda k: f"{np.round(100 * a[k], 0).tolist()} / {np.round(100 * b[k], 0).tolist()}"
        out.append(f"   {v['name']:24s} dark, middle, light {np.rint(a['colours']).astype(int).tolist()} / {np.rint(b['colours']).astype(int).tolist()}; ribbons {two('ribbons')}; strands {two('strands')}" + (f"; roots {np.rint(a['roots']).astype(int).tolist()} / {np.rint(b['roots']).astype(int).tolist()}" if np.isfinite(a["roots"] + b["roots"]).all() else ""))
    return "\n".join(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("photos", nargs="+")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--check", action="store_true", help="only say how far off it is")
    p.add_argument("--look", help="keep photograph, ours and what was compared in this folder")
    a = p.parse_args()
    names, file = [Path(n).stem for n in a.photos], WEB / "lab/hair" / a.character / "hair.json"
    scalp = json.loads(file.read_text())["scalp"]
    look = {**START, **scalp.get("look", {})}
    x = np.clip(np.array([*scalp["absorbs"], *(look[k] for k in LOOK)], float), LOW, MOST)
    if a.look:
        Path(a.look).mkdir(parents=True, exist_ok=True)
    best = None
    for r in range(1 if a.check else a.rounds + 1):
        last = a.check or r == a.rounds
        tried = [x] if last else [x, *(np.where(np.arange(len(x)) == i, np.where(x * np.exp(STEP) < MOST, x * np.exp(STEP), x * np.exp(-STEP)), x) for i in range(len(x)))]
        views = draw(a.character, names, tried, a.look if last else None)
        off = float(np.sqrt(np.mean(np.concatenate([apart(v["hers"], v["ours"][0]) for v in views]) ** 2)))
        print(f"[hair_shine] round {r}: off by {off:.2f} steps an eye can tell; {json.dumps(said(x))}\n{report(views)}", flush=True)
        if best is None or off < best[0]:
            best = off, x
        if not last:
            x = better(x, tried, views)
    if not a.check:
        about = json.loads(file.read_text())
        new = said(best[1])
        about["scalp"]["absorbs"], about["scalp"]["look"] = new["absorbs"], {**about["scalp"].get("look", {}), **new["look"]}
        replaced(file, json.dumps(about, indent=1).encode())
        print("[hair_shine] kept:", json.dumps(new))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
