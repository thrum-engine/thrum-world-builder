"""The colours of the picture somebody was cast with, for every sheet that was drawn from it.

    python -m thrum_pipeline.sculpt.joint.sheet_colour <casting picture> <sheet's folder>...

Each time somebody is drawn again from a picture the new one is tinted. On the sheets of the second Ciara skin and hair are two to three steps redder and one to three less yellow (Lab) than in her
casting picture, on the body as on the face, and the large heads that were drawn from the first sheet keep its tint. Skin made from them is too pink, the lamps of the page make up for it in yellow, and
in any other light she is somebody else. A sheet is off everywhere by the same share of red, green and blue light. So it is measured once, in its head from the front, at the same places of the face as in
the casting picture, and every picture of it is read with that share given back. How light a place is depends on how it was lit, and is left alone.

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
    (run / NOTE).write_text(json.dumps({"light": [round(float(v), 4) for v in gain], "apart": round(apart, 4), "from": master.name}, indent=1))
    log(f"[colour] {run.parent.name}: red, green, blue light x{np.round(gain, 3).tolist()} is the casting picture's; places {apart:.3f} apart")
    return gain


def table(gain: np.ndarray) -> np.ndarray:
    """For each channel what each of its 256 values becomes."""
    y = light(np.arange(256))
    t = np.clip((y - WHITE[0]) / (WHITE[1] - WHITE[0]), 0, 1)
    keep = t * t * (3 - 2 * t)
    return np.stack([np.rint(shown(y * np.exp(np.log(g) * (1 - keep)))) for g in gain], -1).astype(np.uint8)


def picture(path: Path | str) -> Image.Image:
    """A picture of a sheet, in the colours of the casting picture if the sheet was measured."""
    path = Path(path)
    im, note = Image.open(path).convert("RGB"), path.parent / NOTE
    if not note.is_file():
        return im
    t = table(np.asarray(json.loads(note.read_text())["light"], float))
    return im.point([int(v) for c in range(3) for v in t[:, c]])


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("master", type=Path)
    a.add_argument("sheets", nargs="+", type=Path)
    o = a.parse_args()
    return int(any(measure(run, o.master) is None for run in o.sheets))


if __name__ == "__main__":
    raise SystemExit(main())
