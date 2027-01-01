"""What a baked skin still lacks beside the person's own photographs, for the next bake. Any person, nothing set by hand.

    python -m thrum_pipeline.sculpt.joint.skin_settle workspace/joint/<ws> --tag <tag> --id <id> --pictures workspace/studies/pictures/<who> [--skin <a baked skin that is not live>] [--check]

A skin baked from pictures alone is never quite the person's: light was taken out of the pictures with a theory of skin, and the page draws hair, clothes and the light between them that no theory
had. So the page itself is asked. It shows the skin beside every portrait, in the light that portrait was taken in (skin_light_page.py has to have found it), and once from head to foot; the lips
once more without the mouth's own study, which fits its red to whatever it finds. Then

    skin_page_colour.py   reads what tint and how much pattern every place of the head lacks
    skin_tone.py          reads the tint of all parts of the body down their bones, the pattern of arms and legs, the freckles' strength and colour, and the red of the lips

Both files lie where skin_person.py looks for them: bake again with `skin_person ... --steps bake`. Each round takes most of what is left, two are enough. What was found before is kept as
<name>.before, because a round corrects the one before it and never starts from nothing. --check changes nothing and ends with 1 as long as something is left that one can see.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess as sp
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from . import finished
from .skin_person import NOTES, ROOT

CLOSE_BY = 0.12  # mm of skin to a pixel of a picture 1600 high: portraits taken from nearer show pores and faint freckles, and their pattern counts
PLAIN = "&only=motion,skin,eyes,hair,presence"  # lips without what the mouth's study lays on them
LEFT = 0.03  # log light: a part of the body whose tint is further off than this wants another round


def portraits(book: dict) -> tuple[list[str], list[str]]:
    """Which portraits have a camera and a light, and which of them are taken from close by."""
    names = [k for k, v in book.items() if isinstance(v, dict) and "camera" in v and "lamp" in v]
    mm = {k: 2e3 * book[k]["camera"]["metres_away"] * np.tan(np.radians(book[k]["camera"]["fov_y_deg"]) / 2) / 1600 for k in names}
    return names, [k for k in names if mm[k] < CLOSE_BY]


def left(parts: dict, before: dict | None) -> dict[str, float]:
    """By how much each part of the body has changed since the round before: what was still wrong with it, over the share of it that is taken at once."""
    was = (before or {}).get("parts", {})
    return {k: round(float(np.abs(np.subtract(v, was.get(k, [0, 0, 0]))).max()) / 0.85, 3) for k, v in parts["parts"].items()}


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("workspace", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True)
    a.add_argument("--pictures", type=Path, required=True)
    a.add_argument("--skin", help="a baked skin that is not live yet")
    a.add_argument("--whole", default="dressed_full", help="the picture from head to foot, as it is called in controls.json")
    a.add_argument("--check", action="store_true", help="only say what is left")
    o = a.parse_args()
    os.chdir(ROOT)
    who, skin, home = o.pictures.name, o.skin or o.id, Path("web/public/actors") / o.id
    book = json.loads((home / "targets.json").read_text())
    names, sharp = portraits(book)
    known = json.loads((home / "controls.json").read_text()) if (home / "controls.json").is_file() else {}
    folder, lips = o.workspace / o.tag / "settle", o.workspace / o.tag / "settle/lips"
    if unlit := [n for n in names if book[n]["lamp"].get("measured") != "on the page"]:
        print(f"[settle] the light of {', '.join(unlit)} is only a first guess: skin_light_page.py {o.id} --apply comes first")
    wear, faces = f"&skin={skin}", [n for n in finished.PORTRAITS if n in names]
    page = finished.shoot(o.id, faces, folder, wear)
    if o.whole in known:
        finished.shoot(o.id, [o.whole], folder, finished.WHOLE + wear, book="controls")
    finished.shoot(o.id, faces, lips, PLAIN + wear)
    if page["faults"]:
        print("[settle] the page complains:", page["faults"])

    parts, places = NOTES / f"parts_{who}_{o.tag}.json", NOTES / f"places_{who}_{o.tag}.npz"
    fresh = {f: folder / f.name for f in (parts, places)} if o.check else {f: f for f in (parts, places)}
    for f in (parts, places):
        if f.is_file() and not o.check:
            shutil.copy2(f, f.with_name(f.name + ".before"))
    was = json.loads(parts.read_text()) if parts.is_file() else None

    def run(module: str, *words) -> None:
        if code := sp.run([sys.executable, "-W", "ignore", "-m", f"thrum_pipeline.sculpt.joint.{module}", *map(str, words)]).returncode:
            raise SystemExit(code)

    run("skin_page_colour", o.id, "--names", ",".join(names), "--sharp", ",".join(sharp), "--skin", skin, *(["--before", places] if places.is_file() else []), "--out", str(fresh[places]) + ".new.npz")
    Path(str(fresh[places]) + ".new.npz").replace(fresh[places])
    if o.whole in known:
        second = o.pictures / "master/second"
        run("skin_tone", folder, o.whole, "--portraits", *sorted(faces, key=lambda n: n not in sharp), "--skin", skin, "--lips", lips, *(["--sharp", second] if second.is_dir() else []), "--out", fresh[parts])
        rest = left(json.loads(fresh[parts].read_text()), was)
        worst = max(rest, key=rest.get)
        print(f"[settle] still off in log light: {rest}; worst {worst}")
        if o.check:
            return int(rest[worst] > LEFT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
