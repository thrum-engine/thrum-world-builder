"""A part of a person's picture drawn once more, close up: the crop is shown to the model, and the new picture is drawn from nothing at 16 megapixels. Shape, place and marks hold, only what is
finer than a quarter of a millimetre is new. Nothing moves, so what comes out can be laid straight onto the body that was made from the picture.

    second --person <name> <part> [...] [--seeds 0,1] [--priority 0] [--order 0] [--dry]      drafts go to <person>/master/second/drafts. Then `agrees` checks them and takes the best

Parts: face, face_front_west, face_front_east, face_west, face_east and neck, drawn over the sharp pictures with hair; the arms as upper_arm_left_front, forearm_right_back and so on. Whoever has a
full-length master may have others; they stand in their words.json, and their face and neck are drawn over their portrait (portrait.py).
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image

from . import PICTURES, ask, crops, people
from . import queue_ as q
from .ways import LONG, SHOWN, SQUARE, TALL, WIDE

SHAPES = {"tall": TALL, "square": SQUARE, "long": LONG, "wide": WIDE}


def box(cx: float, cy: float, h: float, size: list[int]) -> list[float]:
    """A crop with the shape of the picture to be made: middle and height in pixels of the picture it is cut from."""
    w = h * size[0] / size[1]
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def framed(person: str) -> dict:
    """Where face and neck lie in a person's front picture with hair, from the face itself: the same frame that was set by hand for the first two people."""
    f = PICTURES / person / "master/second/frame.json"
    hair = json.loads((PICTURES / person / "head/index.json").read_text())["hair"]["front"]
    if f.exists() and (e := json.loads(f.read_text()))["made_as"] == hair["made_as"]:
        return e
    im = Image.open(PICTURES / hair["file"]).convert("RGB")
    a = crops.face(np.asarray(im))[:, :2]
    top, chin, x = a[10], a[152], float((a[234] + a[454])[0] / 2)
    tall = float(np.linalg.norm(chin - top))
    up, down = float(chin[1] - .55 * tall), float(min(im.height, chin[1] + .75 * tall))
    e = {"made_as": hair["made_as"], "file": hair["file"], "px": 1 / hair["mm_per_px"], "face": [x, float(top[1] + .48 * tall), 1.6 * tall], "neck": [x, (up + down) / 2, down - up]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(e, indent=1))
    return e


def part_of(person: str, part: str) -> dict:
    """Words, frame and size of one part. The frame is measured in the pictures themselves, unless it was set by hand (`at` in words.json)."""
    all_ = people.Words("second")[person]
    p = {"who": all_["face"]["who"], **all_[part]}
    p["size"] = SHAPES[p.get("size", "tall" if part == "face" else "square")]
    if part.startswith("face_"):
        from . import sides
        src = sides.part_of(person, part[5:])
        w, h = Image.open(PICTURES / src["file"]).size
        x0, y0, x1, y1 = src["part"]
        p.update(file=src["file"], box=[x0 * w, y0 * h, x1 * w, y1 * h], px=1 / json.loads((PICTURES / person / "head/index.json").read_text())["hair"][part[5:]]["mm_per_px"])
    elif "at" in p:
        master = people.master(person) or {}
        p["file"], p["px"] = p.get("file") or master["file"], p.get("px") or master["px_per_mm"]
    elif part in ("face", "neck"):
        e = framed(person)
        p.update(file=e["file"], px=e["px"], at=e[part])
    elif "px" not in p:
        side = part.split("_")[-2]
        p["px"] = json.loads((PICTURES / person / "parts/parts.json").read_text())["parts"][f"{side}_{part.replace(f'_{side}_', '_')}"]["px_per_mm"]
    return p


def guided(person: str, part: str) -> dict:
    """Words and crop: `box` in pixels of the picture `file`, whose size is `whole`; `px` of them make a millimetre."""
    p = part_of(person, part)
    t = (f"<Picture 1> is a soft photograph, without fine detail, of <Subject 1>: {p['what'].format(who=p['who'])}.\n"
         f"The target image is the very same photograph in perfect focus and at very high resolution: a single sharp unretouched colour photograph at the same instant from the same camera, framed exactly as <Picture 1>. The outline, the pose, every proportion and feature, the light, the clothes, the hair and the position and size of the {p['thing']} in the frame are exactly those of <Picture 1>.\n"
         f"What the sharper lens reveals is {p['skin']}. {p['real']}.\n"
         f"Taken by an experienced photographer on a medium-format camera with a 120 mm macro lens at f/16, everything in sharp focus from edge to edge, straight from the camera and not retouched. Natural colour.")
    w, h = Image.open(PICTURES / p["file"]).size
    return dict(size=p["size"], box=p["box"] if "box" in p else box(*p["at"], p["size"]) if "at" in p else [0, 0, w, h], words=t, file=p["file"], whole=(w, h), px=p["px"], over=p.get("over"), over_px=p.get("over_px"))


def share(p: dict) -> list[float]:
    """The crop as shares of the picture it is cut from."""
    (w, h), (x0, y0, x1, y1) = p["whole"], p["box"]
    return [x0 / w, y0 / h, x1 / w, y1 / h]


def job(person: str, part: str, n: int) -> dict:
    p = guided(person, part)
    j = {"name": f"{person}_second_{part}_A" + (f"_s{n + 1}" if n else ""), "person": person, "folder": f"{person}/master/second/drafts", "study": "second pass", "answers": f"master/second/{part}", "prompt": p["words"], "size": p["size"],
         "seed": ask.seed(f"{person}_second_{part}_A", n), "base": None, "face": part == "face", "sources": [{"file": p["over"]} if p["over"] else {"file": p["file"], "part": share(p), "as_it_is": True}], "how": dict(SHOWN),
         "crop_box": [round(v, 1) for v in p["box"]], "px_per_mm": round(p["px"] * p["size"][1] / (p["box"][3] - p["box"][1]), 3)}
    if p["over_px"]:
        j["portrait_px_per_mm"] = p["over_px"]
    if part.startswith("face_"):
        from . import sides
        j["box"] = [round(v, 2) for v in sides.frame(person, part[5:])]  # where it lies in the turnaround's photograph
    return j


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a)) if a[i] in ("--seeds", "--priority", "--order", "--person")}
    want = [v for i, v in enumerate(a) if not v.startswith("--") and (i == 0 or a[i - 1] not in opt)]
    out = [{"priority": int(opt.get("--priority", 0)), "order": int(opt.get("--order", 0)) + i, **job(opt["--person"], part, int(n))} for i, part in enumerate(want) for n in opt.get("--seeds", "0").split(",")]
    if "--dry" in a:
        for j in out:
            print(j["name"], j["size"], j["crop_box"], "\n", j["prompt"])
        return
    print(q.add(out), "added:", " ".join(j["name"] for j in out))


if __name__ == "__main__":
    main()
