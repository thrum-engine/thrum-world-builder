"""The whole figure from the front, dressed: <person>/master/dressed_full.png, 2816 x 4224. person.py takes camera, light, hair and the skin of arms and legs from it, so this one comes early.

    whole <person> [--seeds 0,1,2,3]        the jobs. Who it is comes from the portrait; build, stance and camera come from the turnaround's front view
    whole <person> keep <draft>             the chosen one: <person>/master/dressed_full.png, and its head as <person>/master/head.png, 2048 x 2048
    whole <person> check [<draft> ...]      numbers only: how much of the trunk is covered, and how far the outline of arms and legs lies from the front view

Everybody wears the same grey cotton underwear (WEAR, the Playground's words). `run` saves no picture on which it is missing. The front view is only shown to the model.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import JOINT, PICTURES, ask, copy, crops, people
from . import queue_ as q
from .ways import SHOWN, SIDE

SIZE, HEAD = [round(SIDE * 22 / 32), round(SIDE * 33 / 32)], SIDE // 2
WEAR = {True: "a soft heather-grey cotton sports tank top, which covers the trunk from the shoulders down to the hips, and matching fitted cotton athletic briefs",
        False: "a soft heather-grey cotton sleeveless singlet, which covers the trunk from the shoulders down to the hips, and matching fitted cotton compression shorts"}


def words(person: str) -> str:
    w = people.Words("whole")[person]
    they, their = w["they"], w["their"].capitalize()
    return (f"<Picture 1> is <Subject 1>, {w['who']}{w['build']} standing in front of the camera. <Picture 2> is the head of <Subject 1>, with the face and the hair as they are. "
            f"The target image is a single sharp unretouched full-length colour photograph of <Subject 1>, dressed in plain grey sports underwear, framed exactly as <Picture 1>: the same camera straight in front, the same size and the same place in the picture, "
            f"the same build and the same upright stance, with head, shoulders, arms, hands, fingers, legs and feet exactly where they are in <Picture 1>. "
            f"{they} wears {WEAR[w['woman']]}, with natural woven fabric texture and subtle stitched seams; {w['their']} feet are bare. "
            f"{their} face is the face of <Picture 2>, with {w['eyes']} irises, the eyes open and looking straight into the lens, the lips closed, calm. {their} hair is the hair of <Picture 2>: {w['hair']}. "
            f"{their} skin is bare and without make-up, dry and matte, {w['skin']}, a little uneven in colour, with its natural fine texture everywhere. "
            "85 mm lens at f/11, everything in sharp focus from the hair to the toes. Soft, even, neutral daylight from all around. The wall and the floor are one empty, evenly lit, plain, very light grey surface, with a short, soft shadow under the feet.")


def shown(person: str) -> list[dict]:
    """The two pictures the model is shown: the turnaround's front view and the head of the portrait."""
    whole = PICTURES / person / "refs/front_whole.png"
    view = JOINT / people.workspace(person) / "views/front.png"
    w, h = Image.open(view).size
    if abs(w / h - SIZE[0] / SIZE[1]) > .004:
        raise SystemExit(f"{view} is {w} x {h}, not two to three")
    if not whole.exists():
        copy(view, whole)
    return [{"file": f"{person}/refs/{n}.png"} for n in ("front_whole", "portrait")]


def draw(person: str, seeds: list[int]) -> list[dict]:
    return [{"name": f"{person}_dressed_full_s{n + 1}", "person": person, "folder": f"{person}/master/drafts", "study": "whole", "answers": "master/dressed_full", "prompt": words(person), "size": SIZE, "seed": ask.seed(f"{person}_dressed_full", n), "base": None,
             "face": False, "priority": 0, "order": 3, "how": dict(SHOWN), "sources": shown(person)} for n in seeds]


def figure(rgb: np.ndarray, tall: int = 1056) -> tuple[np.ndarray, np.ndarray]:
    """The picture `tall` pixels high, and what of it is not the ground."""
    im = cv2.resize(rgb, (round(rgb.shape[1] * tall / rgb.shape[0]), tall), interpolation=cv2.INTER_AREA)
    edge = np.concatenate([im[:tall // 40].reshape(-1, 3), im[:tall // 2, :8].reshape(-1, 3), im[:tall // 2, -8:].reshape(-1, 3)])
    fg = np.abs(im.astype(np.int16) - np.median(edge, 0)).max(2) > 26
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8))
    return im, lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else fg


def covered(rgb: np.ndarray) -> float:
    """How much of the middle of the trunk, from the breastbone to the hips, is grey cloth and not skin. 1 is everything."""
    im, fg = figure(rgb)
    ys = np.flatnonzero(fg.sum(1) > 4)
    if not len(ys):
        return 0.0
    tall = ys[-1] - ys[0]
    x = np.nonzero(fg[ys[0]:ys[0] + tall // 12])[1].mean()
    part = im[ys[0] + round(.30 * tall):ys[0] + round(.48 * tall), round(x - .045 * tall):round(x + .045 * tall)]
    lab = cv2.cvtColor(part.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    return float((np.hypot(lab[..., 1], lab[..., 2]) < 8.5).mean())  # the darkest skin of eight people has 10, their cloth 2 to 4, and up to 7.5 where the light is a little warm


def keep(person: str, name: str) -> None:
    """The chosen draft under its final name, and its head in the same frame as refs/portrait.png."""
    home, j = PICTURES / person / "master", q.read(q.JOBS, {})[name]
    draft = PICTURES / j["folder"] / f"{name}.png"
    rgb = crops.load(draft)
    box = crops.face_box(rgb)
    head = crops.cut(rgb, box, HEAD)
    copy(draft, home / "dressed_full.png")
    Image.fromarray(head).save(home / ".head.new.png")
    (home / ".head.new.png").replace(home / "head.png")
    (home / "whole.json").write_text(json.dumps({"about": "dressed_full.png: the whole figure from the front. head.png: the square `box` (left, top, side) of it, enlarged.", "made_as": name, "seed": j["seed"], "size": list(rgb.shape[1::-1]), "box": box, "covered": round(covered(rgb), 3)}, indent=1))
    print(f"{home / 'dressed_full.png'}\n{home / 'head.png'}: {box[2]} pixels of it, enlarged to {HEAD}")


def check(person: str, names: list[str]) -> None:
    """The outline of a draft against the turnaround's front view: hands and feet have to be where the body model has them, or person.py finds the camera less well."""
    jobs = q.read(q.JOBS, {})
    names = names or [n for n, j in jobs.items() if j["person"] == person and j.get("study") == "whole" and j["state"] == "made"]
    _, want = figure(crops.load(JOINT / people.workspace(person) / "views/front.png"))
    for n in names:
        rgb = crops.load(PICTURES / jobs[n]["folder"] / f"{n}.png")
        _, got = figure(rgb)
        low = slice(round(.25 * len(got)), None)  # below the hair
        far = cv2.distanceTransform((~(want ^ cv2.erode(want.astype(np.uint8), np.ones((3, 3))).astype(bool))).astype(np.uint8), cv2.DIST_L2, 5)
        rim = got ^ cv2.erode(got.astype(np.uint8), np.ones((3, 3))).astype(bool)
        off = far[low][rim[low]] / len(got) * 100
        print(f"{n}: {100 * covered(rgb):.0f} % of the trunk covered; outline below the hair off by {np.median(off):.2f} % of the picture's height, one in twenty by {np.percentile(off, 95):.2f} %")


def main() -> None:
    a = sys.argv[1:]
    if a[1:2] == ["keep"]:
        keep(a[0], a[2])
    elif a[1:2] == ["check"]:
        check(a[0], a[2:])
    else:
        print(q.add(draw(a[0], [int(s) for s in a[a.index("--seeds") + 1].split(",")] if "--seeds" in a else [0, 1, 2, 3])), "new jobs")


if __name__ == "__main__":
    main()
