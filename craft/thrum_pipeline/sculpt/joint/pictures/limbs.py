"""Settle the sharpened limb pictures of a person: the good ones get a plain name (<person>/sharp/<part>_<view>.png) and stand in <person>/sharp/index.json, the others are named with the reason.

    limbs <person> --not-good [left_hand_front="why" ...]      first: which of them somebody who looked at every one found wrong. No name: all are good
    limbs <person>                                              then this

Everything that was drawn counts as good, except what was named. That stands in <person>/sharp/not_good.json, where two more things can be written by hand:

    {"not_good": {"left_hand_front": "why"},                                          not to be used
     "patch":    {"left_forearm_west": ["why", [[.33, .76, .11]]]},                   good but for these places, which are cut out of the mask: middle and radius in shares of the picture
     "good":     ["left_elbow_front_M1_s2"]}                                          further tries (sharpen --seed 1) that came out well

What goes wrong most often: raised veins or folds deeper than in the photograph, the point of the elbow on the inner side of the arm, the toes of a foot in the wrong order, one half of a shin dark.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import PICTURES, people
from . import queue_ as q


def judged(person: str) -> dict:
    """What somebody saw who looked at every limb beside its photograph: see the first lines of this file."""
    f = PICTURES / person / "sharp/not_good.json"
    return {"not_good": {}, "patch": {}, "good": [], **(json.loads(f.read_text()) if f.is_file() else {})}


def mask(patches: list | None, key: str, home: Path) -> str | None:
    """The start's mask without the patches."""
    f = home / "start" / f"{key}_mask.png"
    if not f.exists():
        return None
    m = Image.open(f).convert("L")
    if patches:
        a_ = np.asarray(m).astype(np.float32)
        h, w = a_.shape
        y, x = np.mgrid[:h, :w]
        for cx, cy, r in patches:
            a_ *= np.clip((np.hypot(x / w - cx, y / h - cy) / r - .85) / .3, 0, 1)
        m = Image.fromarray(a_.clip(0, 255).astype(np.uint8))
    m.save(home / f"{key}_mask.png")
    return str((home / f"{key}_mask.png").relative_to(PICTURES))


def main() -> None:
    person, *rest = sys.argv[1:]
    home, seen, ws = PICTURES / person / "sharp", judged(person), people.workspace(person)
    if rest[:1] == ["--not-good"]:
        seen["not_good"] |= dict(r.split("=", 1) for r in rest[1:])
        (home / "not_good.json").write_text(json.dumps(seen, indent=1, ensure_ascii=False))
        print(person, len(seen["not_good"]), "not good")
        return
    bad, patch, good_too = seen["not_good"], seen["patch"], {f"{person}_sharp_{k}" for k in seen["good"]}
    at = home / "index.json"
    ix = json.loads(at.read_text()) if at.is_file() else {"tried": {}}
    J = q.read(q.JOBS, {})
    good, waiting, moved = [], [], {}
    for name, j in sorted(J.items()):
        if j.get("study") != "sharp" or j["person"] != person or j.get("plan") != "M1" or j["part"].endswith("_ear") or j["part"] == "head":
            continue
        key = f"{j['part']}_{j['view']}"
        first = name == f"{person}_sharp_{key}_M1"
        if j["state"] == "made" and (name in good_too or first and key not in bad):
            draft, here = home / "drafts" / f"{name}.png", home / f"{key}.png"
            for tail in ("", "_half"):
                f = draft.with_name(f"{name}{tail}.png")
                if f.exists():
                    f.replace(home / f"{key}{tail}.png")
            moved[name] = f"{person}/sharp/{key}.png"
            t = ix["tried"].get(name, {})
            good.append({"part": j["part"], "view": j["view"], "file": f"{person}/sharp/{key}.png", "box": j["box"], "px_per_mm_of_photograph": j["px_per_mm"], "mm_per_px": round(j["box"][2] / j["px_per_mm"] / j["size"][0], 4),
                         "mask": mask(patch.get(key, [None, None])[1], key, home), **({"cut_out_of_the_mask": patch[key][0]} if key in patch else {}), "outline_mm": t.get("outline_mm"), "inside_mm": t.get("inside_mm"), "fine": t.get("fine"), "seed": j["seed"], "seconds": j.get("seconds"), "made_as": name})
        elif key in bad or j["state"] in ("new", "spare"):
            waiting.append(key)
    have = {f"{g['part']}_{g['view']}" for g in good}
    ix["about"] = (f"Close-ups of {person}'s limbs and neck, drawn from nothing with the crop of the turnaround photograph as guide (H3, Euler, 6 steps, 4096 square), for normals and depth. `box`: left, top, side in pixels of workspace/joint/{ws}/views/<view>.png; "
                   "the picture covers exactly that square. `mask`: white where the pixels are this part itself, away from the line where it was cut off its neighbour, and without patches that came out wrong (named in `cut_out_of_the_mask`); take nothing from outside it. outline_mm and inside_mm: median and 95th percentile of how far the outline and things inside moved. "
                   "The outline value also counts the cut line, so it is large for upper arms and for limbs cut near the body; inside_mm says little on smooth skin, where there is nothing to find again. Skin colour, freckles and marks are not meant to be right here. "
                   "`not_good`: do not use; each waits in the queue with better words and a new seed.")
    ix["pictures"], ix["not_good"] = good, {k: v for k, v in bad.items() if k not in have}
    ix["still_to_be_drawn"] = sorted(set(waiting) - have)
    at.write_text(json.dumps(ix, indent=1))
    with q.opened(q.JOBS, {}) as J2:
        for n, f in moved.items():
            J2[n]["kept_as"] = f
    with q.opened(q.INDEX, {}) as I:
        for e in I["pictures"]:
            if e["name"] in moved:
                e["file"], e["half"], e["verdict"] = moved[e["name"]], moved[e["name"]].replace(".png", "_half.png"), "good"
                e["checked"] = "Looked at beside its photograph: same shape, same place, sharper"
            elif e.get("study") == "sharp" and e["person"] == person and e["verdict"] == "not looked at yet":
                key = e["answers"].split("/")[-1]
                e["verdict"], e["checked"] = "rejected", bad.get(key, "trial of a method that was not chosen")
    print(person, len(good), "good,", len(ix["not_good"]), "not good,", len(ix["still_to_be_drawn"]), "still to be drawn")


if __name__ == "__main__":
    main()
