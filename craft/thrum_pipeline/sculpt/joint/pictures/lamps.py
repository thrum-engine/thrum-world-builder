"""A set of one skin in different light (polar.py) under its final names. No step uses it any more, see polar.py.

    lamps put <person> [--part face] [--seed 0]          <person>/master/lamps/<part>/ with cross.png, parallel.png, day.png and index.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image

from . import PICTURES, copy, people, polar
from . import queue_ as q

FINAL = {"cross": "cross", "parallel": "parallel", "day": "day"}


def home(person: str, part: str) -> Path:
    return PICTURES / person / "master/lamps" / ("face" if part == "face" else f"face_{part}" if "west" in part or "east" in part else part)


def note(person: str, part: str, **more) -> None:
    f = home(person, part) / "index.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(f.read_text()) if f.exists() else {}
    old.update(more)
    f.write_text(json.dumps(old, indent=1))


def draft(person: str, part: str, way: str, n: int, half: bool = False) -> Path:
    return PICTURES / person / "master/second/drafts" / f"{polar.name(person, way, n, part)}{'_half' if half else ''}.png"


def entry(person: str, part: str) -> dict:
    return json.loads((PICTURES / person / "master/second/index.json").read_text())["parts"]["face" if part == "face" else f"face_{part}" if "west" in part or "east" in part else part]


def scale(person: str, part: str) -> float:
    """Pixels to a millimetre of the finished picture."""
    e, master = entry(person, part), people.master(person)
    if "px_per_mm" in e and (part != "face" or not master):
        return e["px_per_mm"]
    return Image.open(PICTURES / e["file"]).width / (e["box"][2] - e["box"][0]) * master["px_per_mm"]


def put(person: str, part: str, n: int) -> None:
    to, J, e, pics = home(person, part), q.read(q.JOBS, {}), entry(person, part), {}
    for way, name in FINAL.items():
        f = draft(person, part, way, n)
        if f.exists():
            to.mkdir(parents=True, exist_ok=True)
            copy(f, to / f"{name}.png")
            copy(draft(person, part, way, n, True), to / f"{name}_half.png")
            j = J[f.stem]
            pics[name] = {"file": str((to / f"{name}.png").relative_to(PICTURES)), "made_as": f.stem, "words": j["prompt"]}
            seed, src, size = j["seed"], j["sources"], j["size"]
    if not pics:
        raise SystemExit(f"nothing to put away: `polar draw {person} --parts {part}` makes the drafts, and they were not found")
    note(person, part, about="One skin in different light: same guide, same seed, only the words about the light differ. Treat the set as one piece; its pores are not those of the finished master. cross holds no shine, parallel holds the shine as well.",
         **{"from": e["from"]}, box=e["box"], px_per_mm=round(scale(person, part), 3), size=size, seed=seed, guide=src, pictures=pics)
    print(to, sorted(pics))


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    put(a[1], opt.get("--part", "face"), int(opt.get("--seed", 0)))


if __name__ == "__main__":
    main()
