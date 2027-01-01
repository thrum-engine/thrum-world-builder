"""The lines a face has at rest, broader than pores: beside nose and mouth, under the eyes, over the lids, under the lip. One command for anybody:

    python -m thrum_pipeline.sculpt.joint.resting workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures workspace/studies/pictures/ciara

Reads the sharp portraits `master/second/face.png`, `face_front_west.png`, `face_front_east.png` (the sides may be missing), where every place of the head lies in them
(`<ws>/<tag>/wrap/places.npz`), and the finished page: the character needs its skin, its fine relief and the lamps of its portraits before this.

    normals.py   which way the skin points in each portrait (kept in `<ws>/<tag>/resting/`; the first time it needs a graphics card)
    studio.py    the page, and how its skin answers when it leans or loses light
    truth.py     what the page lacks beside each portrait
    lines.py     where there are lines
    solve.py     one surface that explains it

Writes `<ws>/<tag>/close/broad.npz`: `height` (mm, plus is out of the skin), `light` (what a fold loses, natural log) and `trust` (0 to 1), 2048 a side on the first quarter of the layout. Bake
the skin again after it. Then it looks once more and says for every line how far off it is; the exit code is 1 when one is (look.py). About five minutes, 6 GB."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..close import face, head
from ..close.portrait import SHOTS, VIEWS, seen_in
from . import lines, look, solve, truth
from .flat import Skin
from .studio import ROOT, SIDE, Studio, layer

HIGH = 2400  # points from top to bottom: a tenth of a millimetre each in the front view, twice that in the others
LEADS = 0.8  # how much less the sides count where the portrait from the front sees the skin squarely


def measure(studio: Studio, shot: str) -> dict[str, np.ndarray]:
    """All that truth.py asks of the page about one shot, without the lines it may have from an earlier run."""
    studio.look(shot)
    out = {"now": studio.tip(on=0)}
    for (a, b, by), way in zip(truth.TIPS, ("x", "y", "dim")):
        out |= {a: studio.tip(on=0, **{way: by}), b: studio.tip(on=0, **{way: -by})}
    studio.tip(on=0)
    out["layout"] = studio.layout()
    return out | {k: (studio.values(f"{e}*.5+.5") * 2 - 1).astype(np.float32) for k, e in (("normal", "normal"), ("across", "tbn[0]"), ("upward", "tbn[1]"))}


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("workspace", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True, help="the character's name on the page")
    a.add_argument("--pictures", type=Path, required=True)
    a.add_argument("--rounds", type=int, default=3, help="how often the page is looked at with the lines on it")
    a.add_argument("--out", type=Path, help="another file than <workspace>/<tag>/close/broad.npz, for a trial")
    a.add_argument("--show", type=Path, help="a folder for pictures: the portrait, the page without the lines and with them")
    a.add_argument("--also", default="", help="more of them: shot:Light,... such as head:Photograph,face:Window")
    a.add_argument("--skin", type=Path, help="a folder with a skin that is not on the page yet")
    a.add_argument("--code", type=Path, help="a folder with a shader.js, skin.js or lids.js that are not on the page yet")
    a = a.parse_args()
    t0 = time.monotonic()
    say = lambda s: print(f"[resting {time.monotonic() - t0:4.0f} s] {s}", flush=True)
    second, kept, out = a.pictures / "master/second", a.workspace / a.tag / "resting", a.out or a.workspace / a.tag / "close/broad.npz"
    kept.mkdir(parents=True, exist_ok=True)
    places, usual = np.load(a.workspace / a.tag / "wrap/places.npz"), head.usual(a.workspace, a.tag)
    skin, texels = Skin.of(usual["place"]), head.texels(usual, places)
    names = [n for n, p in VIEWS.items() if (second / f"{p}.png").is_file() and f"{p}_at" in places.files and (ROOT / "web/public/actors" / a.id / "targets" / f"{SHOTS[n]}.jpg").is_file()]
    if "front" not in names:
        raise SystemExit(f"{second}/face.png and its place on the head are needed")
    files, mm = {n: second / f"{VIEWS[n]}.png" for n in names}, {}
    for n in names:
        mm[n] = seen_in(places[f"{VIEWS[n]}_at"], places[f"{VIEWS[n]}_seen"], texels, cv2.imread(str(files[n]), cv2.IMREAD_GRAYSCALE).shape)[1]
    if old := [n for n in names if not (f := kept / f"{VIEWS[n]}.npz").is_file() or f.stat().st_mtime < files[n].stat().st_mtime]:
        from ..estimate import Sapiens
        from . import normals

        net = Sapiens("normal", "1b")
        for n in old:
            found = {f"view_{v}": normals.read(face.load(files[n]), mm[n], float(v), net).astype(np.float16) for v in (truth.NEAR, truth.FAR)}
            np.savez(kept / f"{VIEWS[n]}.npz", mm=2 * mm[n], **found)
            say(f"{n}: normals read")
        del net

    def portrait(n: str) -> truth.Portrait:
        pic, key = face.load(files[n]), VIEWS[n]
        return truth.lay(n, pic, dict(np.load(kept / f"{key}.npz")), places[f"{key}_at"], head.sights(places, usual, key, pic.shape[:2]), mm[n], skin.mm.shape[0])

    with ThreadPoolExecutor(1) as beside, Studio(a.id, skin=a.skin, lab=a.code, high=HIGH, first=SHOTS["front"], say=say) as studio:
        reading = beside.submit(lambda: {n: portrait(n) for n in names})  # while the page is drawn
        studio.shaved()
        pages = {}
        for n in names:
            pages[n] = truth.Page.of(measure(studio, SHOTS[n]), skin)
            say(f"{n}: the page is measured")
        portraits = reading.result()
        views, want = zip(*(truth.compare(portraits[n], pages[n], skin, say) for n in names))
        line, way = lines.find([(s, v.sure) for s, v in zip(want, views)], skin)
        say(f"lines on {float((line > 0.5).sum() * np.median(skin.mm) ** 2) / 100:.1f} cm2")
        lit = [v.lit for v in views]
        for v in views[1:]:  # two portraits never draw a line quite alike, and the mean of both is weaker than either
            v.sure, v.lit = v.sure * (1 - LEADS * views[0].sure), v.lit * (1 - LEADS * views[0].sure)
        sure, h, c, worn = np.max([v.sure for v in views], 0), None, None, None
        for r in range(a.rounds):
            if r:
                studio.wear(layer(Skin.of(usual["place"], SIDE).slopes(solve.finer(h, SIDE)), solve.finer(c, SIDE)))
                for i, n in enumerate(names):
                    studio.look(SHOTS[n])
                    views[i].light = solve.fine_part(portraits[n].light - truth.again(pages[n], studio.tip()), views[i].lit, skin)
                worn = h, c
            h, c = solve.heights(list(views), skin, line, way, say, worn=worn, rounds=3 if r else 4)
        height, light, trust = solve.handed_over(h, c, sure, skin, SIDE)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, height=height, light=light, trust=trust)
        np.savez_compressed(kept / "solved.npz", h=h, c=c, line=line, way=way, sure=sure)
        say(f"written: {out}")
        studio.wear(layer(Skin.of(usual["place"], SIDE).slopes(height * trust), light * trust))
        rows = {"before": [], "after": []}
        for w, n in zip(lit, names):
            studio.look(SHOTS[n])
            for k, now in (("before", pages[n].now), ("after", truth.again(pages[n], studio.tip()))):
                rows[k] += look.told(n, portraits[n].light[..., 1], now[..., 1], w, line, way, portraits[n].part, skin)
        print("without the lines:", look.table(rows["before"]), "with them:", look.table(rows["after"]), sep="\n", flush=True)
        (kept / "report.json").write_text(json.dumps(rows, indent=1))
        if a.show:
            a.show.mkdir(parents=True, exist_ok=True)
            studio.shaved(False)
            more = [m.split(":") for m in a.also.split(",") if m]
            for shot, lamp in [(SHOTS[n], "Photograph") for n in names] + more:
                studio.look(shot, lamp)
                name = shot if lamp == "Photograph" else f"{shot}_{lamp}"
                for k, on in (("before", 0), ("after", 1)):
                    Image.fromarray(studio.tip(on=on)).save(a.show / f"{name}_{k}.png")
                if lamp == "Photograph":
                    Image.fromarray(studio.take("photo")).save(a.show / f"{name}_photo.png")
                say(f"pictures: {name}")
    return int(not all(r["right"] for r in rows["after"]))


if __name__ == "__main__":
    sys.exit(main())
