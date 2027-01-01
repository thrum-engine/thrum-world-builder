"""Look at the drafts of the head views together, and put the chosen ones where the sculpt looks for them.

    pick_heads sheet <person>          every draft of every view, small, with its name: <person>/look/heads.jpg
    pick_heads keep <person> <view>=<draft suffix> ...      head/bald_<view>.png, its half, and head/index.json with the measured movement
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import PICTURES, copy, crops, people
from . import queue_ as q
from . import sharpen as s

VIEWS = ("front", "front_west", "front_east", "west", "east", "back_west", "back_east", "back", "above", "below")


def points(start: np.ndarray, made: np.ndarray, px: float) -> dict:
    """Distance between the face points found in both, in millimetres. The detector itself wanders by about half a millimetre."""
    a, b = (crops.face(np.asarray(Image.fromarray(im).resize((1400, 1400), Image.LANCZOS))) for im in (start, made))
    if a is None or b is None:
        return {}
    d = np.hypot(*((a - b)[:, :2].T)) * start.shape[0] / 1400 / px
    return {"face_points_mm": [round(float(np.percentile(d, p)), 2) for p in (50, 95)]}


def main() -> None:
    cmd, person, *rest = sys.argv[1:]
    J = {k: j for k, j in q.read(q.JOBS, {}).items() if j.get("study") == "head" and j["person"] == person and j["state"] == "made"}
    if cmd == "sheet":
        rows = [[j for j in J.values() if j["view"] == v] for v in VIEWS]
        W, n = 380, max(len(r) for r in rows)
        im = Image.new("RGB", (W * len(VIEWS), W * n), "grey")
        d = ImageDraw.Draw(im)
        for c, r in enumerate(rows):
            for i, j in enumerate(r):
                im.paste(Image.open(PICTURES / j["folder"] / f"{j['name']}_half.png").convert("RGB").resize((W - 4, W - 4), Image.LANCZOS), (c * W + 2, i * W + 2))
                d.text((c * W + 8, i * W + 6), j["name"].split("_head_head_")[1], fill="black")
        out = PICTURES / person / "look/heads.jpg"
        out.parent.mkdir(exist_ok=True)
        im.save(out, quality=92)
        print(out)
        return
    at = PICTURES / person / "head/index.json"
    ix = json.loads(at.read_text()) if at.is_file() else {"about": "The head alone from the turnaround's ten cameras, about 0.08 mm to a pixel. `box`: left, top and side in pixels of the view in `from`; the picture covers exactly that square. "
                                                                   "Moves are measured against the photograph, median and 95th percentile: the outline, the clearest inner forms, and the face points (whose detector alone wanders by about half a millimetre).", "bald": {}, "hair": {}, "only": {}}
    for r in rest:
        view, name = r.split("=")
        j = J.get(f"{person}_head_head_{view}_{name}") or J[name]
        a = np.asarray(Image.open(PICTURES / j["sources"][0]["file"]).convert("RGB"))
        src = PICTURES / j["folder"] / f"{j['name']}.png"
        b = np.asarray(Image.open(src).convert("RGB"))
        for tail in ("", "_half"):
            copy(src.with_name(src.stem + tail + ".png"), PICTURES / person / "head" / f"bald_{view}{tail}.png")
        ix["bald"][view] = {"file": f"{person}/head/bald_{view}.png", "from": f"workspace/joint/{people.workspace(person)}/views/{view}.png", "box": j["box"], "mm_per_px": round(j["box"][2] / b.shape[0] / j["px_per_mm"], 4), "made_as": j["name"], "seed": j["seed"], **s.moved(a, b, j["px_per_mm"]), **points(a, b, j["px_per_mm"]), "fine": s.sharpness(b, a)}
        print(view, {k: v for k, v in ix["bald"][view].items() if k in ("outline_mm", "inside_mm", "face_points_mm", "fine", "mm_per_px")}, flush=True)
        at.write_text(json.dumps(ix, indent=1))


if __name__ == "__main__":
    main()
