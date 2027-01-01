"""The colours of the picture somebody was cast with, for every sheet that was drawn from it.

    python -m thrum_pipeline.sculpt.joint.sheet_colour <casting picture> <sheet's folder>...

Each time somebody is drawn again from a picture the new one is tinted. On the sheets of the second Ciara skin and hair are two to three steps redder and one to three less yellow (Lab) than in her
casting picture, on the body as on the face, and the large heads that were drawn from the first sheet keep its tint. Skin made from them is too pink, the lamps of the page make up for it in yellow, and
in any other light she is somebody else. A sheet is off everywhere by the same share of red, green and blue light. So it is measured once, in its head from the front, at the same places of the face as in
the casting picture, and every picture of it is read with that share given back. How light a place is depends on how it was lit, and is left alone.

Dark colours shift by another share: on the hair sheet of the second Ciara the hair stayed 2.5 steps too red with the skin's share alone. Where both pictures show hair it is measured too, in its dark,
middle and light places, and each channel is turned by what was found for values like its own.

`measure` writes colour.json into the sheet's folder; `picture` opens any picture of a sheet, in the colours of the casting picture where there is such a file beside it. The pictures themselves stay as
they were drawn.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

NOTE = "colour.json"
# Open skin that faces the viewer and has no lash, brow or lip near it: forehead, cheeks, nose, above the lip, chin. Numbers of the face reader's 478 points.
PLACES = (151, 9, 108, 337, 50, 280, 101, 330, 36, 266, 205, 425, 5, 195, 164, 199, 175)
PATCH = 0.035  # of the distance between the eyes' outer corners: half the side of the square that is read
WHITE = 0.72, 0.94  # linear: from the first on a channel keeps more of what it had, from the second on all of it, or the white wall would be tinted
MOST = 0.15  # natural log of light: a sheet that is further off shows another person, or was lit by a coloured lamp
ALIKE = 0.06  # natural log: so much may the places differ among themselves (median of how far each is from the middle one)
LUMA = np.array([0.2126, 0.7152, 0.0722])
CROWN = 0.10, 0.24, 0.22  # of the face's height above the forehead, from and to, and to either side: what is there is hair, if there is any
THIRDS = ((8, 30), (40, 60), (70, 92))  # percentiles of how light hair is
LITTLE = 0.02  # of the picture at least has to be hair

Image.MAX_IMAGE_PIXELS = None


def light(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def shown(y: np.ndarray) -> np.ndarray:
    y = np.clip(y, 0, 1)
    return 255 * np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)


def places(im: Image.Image) -> np.ndarray | None:
    """The light of each of PLACES in a picture of somebody's face, red, green and blue; None where no face is found."""
    from ...playground.sheets.checks import face as points

    im = im.convert("RGB")
    got = points(np.asarray(im.resize((max(1, im.width * 1024 // im.height), 1024))))
    if got is None:
        return None
    q = np.asarray(got["points"])[:, :2] * im.height / 1024
    r = max(2, round(PATCH * float(np.linalg.norm(q[33] - q[263]))))
    a = np.asarray(im)
    return np.array([np.median(light(a[max(0, y - r) : y + r, max(0, x - r) : x + r].reshape(-1, 3)), 0) for x, y in np.rint(q[list(PLACES)]).astype(int)])


def hair(im: Image.Image) -> np.ndarray | None:
    """The light of the dark, middle and light places of somebody's hair, red, green and blue. None for a bald head, or where hair cannot be told from skin by its colour."""
    import cv2

    from ...playground.sheets.checks import face as points

    im = im.convert("RGB").resize((max(1, im.width * 1024 // im.height), 1024), Image.LANCZOS)
    got = points(np.asarray(im))
    if got is None:
        return None
    q = np.asarray(got["points"])[:, :2]
    a = cv2.GaussianBlur(np.asarray(im), (0, 0), 1.2)
    y = light(a)
    lab = cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB).astype(np.float64)
    wall = lab[..., 0] > 92
    tall, top, across = float(np.linalg.norm(q[10] - q[152])), q[10][1], q[10][0]
    X, Y = np.meshgrid(np.arange(a.shape[1]), np.arange(a.shape[0]))
    crown = (Y < top - CROWN[0] * tall) & (Y > top - CROWN[1] * tall) & (abs(X - across) < CROWN[2] * tall) & ~wall
    if crown.sum() < 400:
        return None
    f = np.dstack([lab[..., 0] / 3, np.log(np.maximum(y[..., 1:], 1e-4) / np.maximum(y[..., :1], 1e-4)) * 12])  # how light counts little: hair has shade and shine
    r = max(2, round(PATCH * float(np.linalg.norm(q[33] - q[263]))))
    skin = np.median([np.median(f[max(0, v - r) : v + r, max(0, u - r) : u + r].reshape(-1, 3), 0) for u, v in np.rint(q[list(PLACES)]).astype(int)], 0)
    its = np.median(f[crown], 0)
    if np.linalg.norm(its - skin) < 3:
        return None
    inside = cv2.fillConvexPoly(np.zeros(a.shape[:2], np.uint8), cv2.convexHull(np.rint(q).astype(np.int32)), 1) > 0
    on = (np.linalg.norm((f - its) * [0.35, 1, 1], axis=-1) < 0.6 * np.linalg.norm((f - skin) * [0.35, 1, 1], axis=-1)) & ~wall & ~inside
    on = cv2.erode(on.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # thin strands have the wall between them
    if on.mean() < LITTLE:
        return None
    L = lab[..., 0][on]
    return np.array([y[on][(L >= lo) & (L <= hi)].mean(0) for lo, hi in np.percentile(L, THIRDS)])


def dark(master: np.ndarray, sheet: np.ndarray) -> np.ndarray:
    """The same for hair, in each of its three places: what red, green and blue are to be multiplied by. Nothing is made lighter or darker by it."""
    d = np.log(np.maximum(master, 1e-4) / np.maximum(sheet, 1e-4))
    gain = np.exp(d - d[:, 1:2])
    return gain * (sheet @ LUMA)[:, None] / ((sheet * gain) @ LUMA)[:, None]


def share(master: np.ndarray, sheet: np.ndarray) -> tuple[np.ndarray, float]:
    """What the sheet's red, green and blue light is to be multiplied by, and how much the places disagree. Nothing is made lighter or darker by it."""
    d = np.log(np.maximum(master, 1e-4)) - np.log(np.maximum(sheet, 1e-4))
    hue = d - d[:, 1:2]  # against green: lamps differ from picture to picture, and with them how light each place is
    middle = np.median(hue, 0)
    apart = float(np.median(np.abs(hue - middle)[:, [0, 2]].max(1)))
    gain = np.exp(middle)
    skin = np.median(sheet, 0)
    return gain * (skin @ LUMA) / ((skin * gain) @ LUMA), apart


def front(run: Path) -> Image.Image | None:
    """The head from the front on a sheet, as it was drawn."""
    if (run / "head_front.png").is_file():  # drawn for itself
        return Image.open(run / "head_front.png").convert("RGB")
    for order in sorted(run.glob("order_*.json")):
        about, name = json.loads(order.read_text()), order.stem.removeprefix("order_")
        f = next((f for f in about.get("fields", []) if f["id"] in ("head_front", "hair_front")), None)
        if f and (run / f"{name}.png").is_file():
            im = Image.open(run / f"{name}.png").convert("RGB")
            k = im.width / about["width"]
            return im.crop([round(v * k) for v in (f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])])
    return None


def measure(run: Path, master: Path, log=print) -> np.ndarray | None:
    """Writes down how this sheet is tinted beside the casting picture. None, and nothing written, where one of the two shows no face from the front."""
    (run / NOTE).unlink(missing_ok=True)
    im = front(run)
    hers, its = places(Image.open(master)), None if im is None else places(im)
    if hers is None or its is None:
        log(f"[colour] {run.parent.name}: no face from the front to compare, its colours stay as they are")
        return None
    gain, apart = share(hers, its)
    off = float(np.abs(np.log(gain)).max())
    if off > MOST or apart > ALIKE:
        log(f"[colour] {run.parent.name}: NOT TAKEN: light x{np.round(gain, 3).tolist()}, places {apart:.3f} apart (at most {MOST} and {ALIKE}). Look at this sheet: it may show another person or another lamp")
        return None
    note = {"light": [round(float(v), 4) for v in gain], "skin": np.median(its, 0).round(4).tolist(), "apart": round(apart, 4), "from": master.name}
    locks = hair(Image.open(master)), hair(im)
    if all(v is not None for v in locks) and np.abs(np.log(turn := dark(*locks))).max() < 4 * MOST:  # dark hair sends back next to no blue, and little of it more or less is a large share
        note["hair"] = {"is": locks[1].round(4).tolist(), "light": turn.round(4).tolist()}
        log(f"[colour] {run.parent.name}: its hair, dark to light, x{turn.round(3).tolist()}")
    (run / NOTE).write_text(json.dumps(note, indent=1))
    log(f"[colour] {run.parent.name}: red, green, blue light x{np.round(gain, 3).tolist()} is the casting picture's; places {apart:.3f} apart")
    return gain


def table(note: dict) -> np.ndarray:
    """For each channel what each of its 256 values becomes."""
    y = light(np.arange(256))
    t = np.clip((y - WHITE[0]) / (WHITE[1] - WHITE[0]), 0, 1)
    keep = t * t * (3 - 2 * t)
    log, out = np.log(np.maximum(y, 1e-4)), []
    for c, g in enumerate(note["light"]):
        turn = np.full(256, np.log(g))
        if "hair" in note:
            at = [(row[c], k[c]) for row, k in zip(note["hair"]["is"], note["hair"]["light"])] + [(note["skin"][c], g)]
            x, v = np.log(np.maximum(np.array(sorted(at)), 1e-4)).T
            turn = np.interp(log, x, v)
        out.append(np.rint(shown(y * np.exp(turn * (1 - keep)))))
    return np.maximum.accumulate(np.stack(out, -1), 0).astype(np.uint8)


def picture(path: Path | str) -> Image.Image:
    """A picture of a sheet, in the colours of the casting picture if the sheet was measured."""
    path = Path(path)
    im, note = Image.open(path).convert("RGB"), path.parent / NOTE
    if not note.is_file():
        return im
    t = table(json.loads(note.read_text()))
    return im.point([int(v) for c in range(3) for v in t[:, c]])


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("master", type=Path)
    a.add_argument("sheets", nargs="+", type=Path)
    o = a.parse_args()
    return int(any(measure(run, o.master) is None for run in o.sheets))


if __name__ == "__main__":
    raise SystemExit(main())
