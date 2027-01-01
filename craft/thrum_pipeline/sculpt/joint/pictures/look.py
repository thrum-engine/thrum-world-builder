"""Drawn pictures beside each other, to choose from: six to a sheet, each with its name and with what was measured of it.

    look <person> <beginning of a name> [...] [--beside] [--cell 620]          <person>/look/<first beginning>_1.jpg and so on

The person's name is left out: `look juna neutral_s` shows juna_neutral_s1, _s2 and _s3. --beside: under each one the picture that it was drawn from. Only for heads and hands: around a limb
that picture may show more of a body than anybody has to see, and what goes wrong with limbs shows without it.
"""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw

from . import PICTURES
from . import queue_ as q

ACROSS, SHEET, LINE = 3, 6, 34


def measured(e: dict, tried: dict) -> str:
    """`moved`: how many of 4096 pixels crown and ears lie from where they should. The others are millimetres, half of all places and one in twenty."""
    e = {**tried.get(e["name"], {}), **e}
    return "  ".join(f"{k} {e[k]}" for k in ("moved", "outline_mm", "inside_mm", "moved_mm", "moved_mm_worst_twentieth", "placed") if e.get(k) not in (None, "", {}))


def main() -> None:
    person, *rest = sys.argv[1:]
    cell = int(rest[rest.index("--cell") + 1]) if "--cell" in rest else 620
    names = tuple(f"{person}_{n}" for i, n in enumerate(rest) if not n.startswith("--") and (i == 0 or rest[i - 1] != "--cell"))
    jobs, tried = q.read(q.JOBS, {}), q.read(PICTURES / person / "sharp/index.json", {}).get("tried", {})
    made = sorted((e for e in q.read(q.INDEX, {"pictures": []})["pictures"] if e["person"] == person and e["name"].startswith(names) and e.get("kind") != "clip" and e.get("kept") != "nothing"), key=lambda e: (e["answers"], e["name"]))
    if not made:
        raise SystemExit(f"nothing has been drawn yet that is called {' or '.join(names)}…")
    (PICTURES / person / "look").mkdir(exist_ok=True)
    tall = cell * (2 if "--beside" in rest else 1) + LINE
    for n in range(0, len(made), SHEET):
        some = made[n:n + SHEET]
        sheet = Image.new("RGB", (ACROSS * cell, -(-len(some) // ACROSS) * tall), "white")
        write = ImageDraw.Draw(sheet)
        for i, e in enumerate(some):
            x, y = i % ACROSS * cell, i // ACROSS * tall
            write.text((x + 4, y + 3), f"{e['name']}\n{measured(e, tried)}", fill="black")
            before = next((s["file"] for s in jobs.get(e["name"], {}).get("sources", ()) if "file" in s), None) if "--beside" in rest else None
            for k, file in enumerate(f for f in (e.get("half") or e["file"], before) if f):
                im = Image.open(PICTURES / file).convert("RGB")
                im.thumbnail((cell - 4, cell - 4), Image.LANCZOS)
                sheet.paste(im, (x, y + LINE + k * cell))
        f = PICTURES / person / "look" / f"{names[0].removeprefix(f'{person}_').strip('_')}_{n // SHEET + 1}.jpg"
        sheet.save(f, quality=90)
        print(f)


if __name__ == "__main__":
    main()
