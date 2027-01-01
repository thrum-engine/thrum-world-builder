"""A finished face, neck or side of a head as a skin scanner would take it: with crossed polarising filters (only the colour of the skin) and with parallel ones (the shine of the surface as well).
Same guide, same seed, only the words about the light differ; the difference of the two shows where the skin shines.

    polar draw <person> [--parts face,neck,front_west,front_east,west,east] [--ways cross,parallel] [--seeds 0] [--priority 0] [--order 5]      drafts go to <person>/master/second/drafts
    polar words <person> <way> [--part face]                                                                                                     only says what would be asked for

They are drawn over the finished picture of that part (second.py, agrees.py). No step asks for them any more: what they showed of pores and shine was too much, and nobody reads them. Single lamps from the side were tried too: every one of them invents its own relief and exaggerates the skin.
"""
from __future__ import annotations

import sys

from PIL import Image

from . import PICTURES, ask, people
from . import queue_ as q
from .sharpen import FROM
from .ways import SHOWN

SKIN = people.Words("polar")
WAYS = {
    "cross": ("cross-polarised", "the filter on the lens is crossed to them. So only light that has been inside the skin arrives: the skin is completely matte, like velvet paper, deep and true in colour, {colours} under the surface stronger than to the naked eye, and forehead, nose, lids and lips are as matte as the cheeks"),
    # it does not say where the skin is oily: that is the question
    "parallel": ("parallel-polarised", "the filter on the lens is turned the same way as theirs. So the reflection of the surface arrives twice as strong as usual: every ridge between the pores, every fine line and every hair of the down catches its own small, crisp point of white light, many where the skin is a little oily, few where it is dry, and the relief of the skin can be read like a map"),
}


def words(person: str, way: str, part: str = "face") -> str:
    w, parts, turned = SKIN[person], people.Words("second")[person], part in FROM
    plain = turned and not people.freckled(person)  # whatever is named gets drawn, and on the small part of a nose that a turned view shows, "fine broken veins" became a blotch with cracks
    who = parts["face"]["who"]
    if part == "face":
        what, thing = f"the face of {who}, seen straight from the front", "face"
    elif turned:
        s = "her" if people.she(person) else "his"
        what, thing = f"the face, ear and neck of {who}, seen {FROM[part].format(left=f'{s} left side', right=f'{s} right side')}", "face"
    else:
        what, thing = parts[part]["what"].format(who=who), parts[part]["thing"]
    flash = f" with {WAYS[way][0]} flash"
    light = f"a ring of flashes around the lens lights the whole {thing} evenly through polarising filters, and {WAYS[way][1].format(colours=w['colours_plain' if plain else 'colours'])}"
    every, beside = ("Every pore, line and fold lies", "the ear, the bare shoulders and") if plain else (w["every"], "the hair, the clothes and")
    return (f"<Picture 1> is a photograph of <Subject 1>: {what}, in soft, even light.\n"
            f"The target image is the very same {thing} at the same instant, photographed by the same camera from the same place{flash}, as for a skin scan: a single sharp unretouched colour photograph, framed exactly as <Picture 1>. The outline, the pose, {'the look into the lens, ' if part == 'face' else ''}every proportion and feature, "
            f"{beside} the position and size of the {thing} in the frame are exactly those of <Picture 1>. {every} exactly where <Picture 1> has it. Only the {'reflection of the surface' if part == 'face' else 'light'} is different.\n"
            f"The light: {light}.\n"
            f"{w['plain' if plain else 'skin']}.\n"
            f"Taken on a medium-format camera with a 120 mm macro lens at f/16, the whole {thing} in sharp focus, straight from the camera and not retouched. True colour.")


def name(person: str, way: str, n: int, part: str = "face") -> str:
    return f"{person}_polar_" + (f"{part}_" if part != "face" else "") + way + (f"_s{n + 1}" if n else "")


def guide(person: str, part: str) -> str:
    """The finished picture of a part."""
    return f"{person}/master/second/" + ("face" if part == "face" else f"face_{part}" if "west" in part or "east" in part else part) + ".png"


def draw(person: str, opt: dict) -> None:
    made = []
    for n in (int(s) for s in opt.get("--seeds", "0").split(",")):
        for part in opt.get("--parts", "face").split(","):
            f = guide(person, part)
            src, size = {"file": f, "as_it_is": True}, list(Image.open(PICTURES / f).size)
            for i, way in enumerate(opt.get("--ways", "cross,parallel").split(",")):
                made.append({"name": name(person, way, n, part), "person": person, "folder": f"{person}/master/second/drafts", "study": "polar", "answers": f"polar/{person}_{part}_{way}", "priority": int(opt.get("--priority", 0)), "order": int(opt.get("--order", 5)) + i,
                             "seed": ask.seed(f"{person}_polar" + (f"_{part}" if part != "face" else ""), n), "base": None, "face": part == "face", "prompt": words(person, way, part), "size": size, "sources": [src],
                             "how": dict(SHOWN), "use": f"{part} as if taken with {WAYS[way][0]} flash"})
    print(q.add(made), "added:", " ".join(m["name"] for m in made))


def main() -> None:
    a = sys.argv[1:]
    opt = {a[i]: a[i + 1] for i in range(len(a) - 1) if a[i].startswith("--")}
    if a[0] == "draw":
        draw(a[1], opt)
    else:
        print(words(a[1], a[2], opt.get("--part", "face")))


if __name__ == "__main__":
    main()
