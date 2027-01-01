"""Fine lines, pores, freckles and shine of a whole head from its sharp portraits, as strong on the page as in the pictures. One command for anybody:

    python -m thrum_pipeline.sculpt.joint.close workspace/joint/ciara2 --tag v8 --id ciara-v8 --pictures workspace/studies/pictures/ciara

Reads the sharp portraits `master/second/face.png`, `face_front_west.png`, `face_front_east.png` (the sides may be missing),
where every place of the head lies in them (`<ws>/<tag>/wrap/places.npz`, from wrap.py), and the finished page: the character needs its skin
and the lamps of its portraits (`targets.json`) before this.

    portrait.py   fine light and shade of each picture, told apart from brown and from hair
    answers.py    how the page's light answers when skin tips a little
    solve.py      the height that throws the same light, never rougher than skin is, and the light that is missing beyond that
    head.py       one head from all pictures, and a private skin that wears it
    gauge.py      what is still missing beside the portraits, for the next round

Writes `<ws>/<tag>/close/relief.npz` in the format of wrap.py's relief.npz, with more in it: `light` (mm, how deep a place counts for light; it belongs into the fourth colour of face.webp),
`spots` and `spots_more` (freckles as the sharp pictures have them; head.py: freckles), `fine_*` (eyes and mouth 2.5 times as fine) `carried` (where a lash or a brow lies over the skin: the lines of both sides are joined there, and nothing else is made up) and `pictures` (which files it was read from). And `close/report.json`: how much of the portraits' contrast the page has now. After it the skin is
baked once more. Three minutes for the heights, then a little over one for each round, on a rented machine that is not busy; pictures of the page need the server on port 5173, or PAGE_PORT."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import answers, face, gauge, head
from .portrait import SHOTS, VIEWS, Portrait, read
from .solve import light_of, solve
from .studio import ROOT, Studio


HIGH = 2400  # points from top to bottom: in smaller pictures the finest lines are weaker than they are


def shrunk(picture: np.ndarray, high: int) -> np.ndarray:
    return cv2.resize(picture, (round(picture.shape[1] * high / picture.shape[0]), high), interpolation=cv2.INTER_AREA)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("workspace", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--id", required=True, help="the character's name on the page")
    a.add_argument("--pictures", type=Path, required=True)
    a.add_argument("--rounds", type=int, default=6)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--out", type=Path, help="another folder than <workspace>/<tag>/close, for a trial")
    a.add_argument("--from", dest="start", type=Path, help="lacks.npz of an earlier run of the same pictures: go on where it stood")
    a.add_argument("--targets", type=Path, help="cameras and lights that are not in the person's own targets.json yet, for a trial")
    a.add_argument("--skin", type=Path, help="a skin of this character that is not on the page yet: its colours and freckles stay as they are")
    a.add_argument("--code", type=Path, help="a folder with a shader.js and a skin.js that are not on the page yet, for a trial")
    a = a.parse_args()
    cv2.setNumThreads(a.threads)
    t0 = time.monotonic()
    say = lambda s: print(f"[close {time.monotonic() - t0:4.0f} s] {s}", flush=True)
    out, second = a.out or a.workspace / a.tag / "close", a.pictures / "master/second"
    out.mkdir(parents=True, exist_ok=True)
    live, book = a.skin or ROOT / "web/public/lab/skin" / a.id, json.loads((a.targets or ROOT / "web/public/actors" / a.id / "targets.json").read_text())
    places, usual = np.load(a.workspace / a.tag / "wrap/places.npz"), head.usual(a.workspace, a.tag)
    before = a.workspace / a.tag / "close/relief.npz"  # the skin on the page may have been baked with it already
    # Then the freckles of these very pictures are settled, and others may have worked on them since: a second run leaves them alone.
    read_from = " ".join(f"{p}:{hashlib.sha1(f.read_bytes()).hexdigest()[:12]}" for p in VIEWS.values() if (f := second / f"{p}.png").is_file())
    old = np.load(before) if before.is_file() and json.loads((live / "skin.json").read_text()).get("face_light") else {}
    settled = {k: old[k] for k in ("spots", "spots_more")} if "pictures" in old and str(old["pictures"]) == read_from else {}

    hers = ("relief", "slopes", "plain") if settled or a.skin else tuple(gauge.SETTINGS)  # without "new", freckles are left alone

    portraits: dict[str, Portrait] = {}
    sight: dict[str, np.ndarray] = {}
    for name, picture in VIEWS.items():
        file = second / f"{picture}.png"
        if not file.is_file() or f"{picture}_at" not in places.files or SHOTS[name] not in book:
            say(f"{name}: no sharp picture, or the page has no camera for it: left out")
            continue
        sharp = face.load(file)
        sight[name] = head.sights(places, usual, picture, sharp.shape[:2], face.points(sharp) if name == "front" else None)
        del sharp
        where = {"at": places[f"{picture}_at"], "seen": places[f"{picture}_seen"], "sight": sight[name], "mm": head.texels(usual, places)}
        portraits[name] = read(name, file, where, say)
    if "front" not in portraits:
        raise SystemExit(f"{second}/face.png and its place on the head are needed")

    portrait = shrunk(face.load(second / "face.png"), HIGH)
    head.bare(live, out / "skin")
    with Studio(a.id, out / "skin", say=say, code=a.code, targets=a.targets) as studio:
        asked = {name: answers.ask(studio, p, say) for name, p in portraits.items()}
    solved = {name: solve(p, asked[name], say, threads=a.threads) for name, p in portraits.items()}
    del asked
    lacks, shine = gauge.kept(a.start) if a.start else ({}, None)
    front = gauge.strength(portraits["front"], face.load(second / "face.png"))
    milder = {name: head.across(front, portraits["front"], p, places) for name, p in portraits.items() if name != "front"}
    for r in range(1, a.rounds + 1):
        light = {name: light_of(p, solved[name], lacks[name].light if name in lacks else None) for name, p in portraits.items()}
        relief = head.join(portraits, solved, light, lacks, places, sight, usual, shine, say)
        relief |= settled
        head.dress(relief, live, out / "skin", usual, had=relief["spots_more"] if a.skin else settled.get("spots_more"))
        shots = {}
        with Studio(a.id, out / "skin", say=say, code=a.code, targets=a.targets, high=HIGH) as studio:
            for name in portraits:  # the finished skin is needed for its shine, and for its freckles where they are not settled
                shots[name] = {k: studio.picture(SHOTS[name], **d) for k, d in gauge.SETTINGS.items() if k in hers or name == "front"}
            cv2.imwrite(str(out / f"face_{r}.png"), shots["front"]["new"][..., ::-1])
        say(f"round {r} of {a.rounds}")
        if r < a.rounds:
            lacks = {name: gauge.lacks(p, face.load(second / f"{VIEWS[name]}.png"), {k: shots[name][k] for k in hers}, lacks.get(name), head.owned(relief["owner"], p, places), say, milder=milder.get(name)) for name, p in portraits.items()}
            shine = gauge.shine(portrait, shots["front"]["new"], shine, places["face_at"], places["face_seen"], float(places["mm"]), say)
            gauge.keep(lacks, shine, out / "lacks.npz")
    np.savez(out / "relief.npz", **relief, pictures=np.array(read_from))
    rows = face.table(portrait, {"page": out / f"face_{a.rounds}.png"})
    print(face.told(rows))
    (out / "report.json").write_text(json.dumps({"portrait_L": rows["photograph"], "share_on_page": rows["page"], "bands_mm": [*face.BANDS, 4.0], "wanted": gauge.GOALS, "seconds": round(time.monotonic() - t0)}, indent=1))
    say(f"written: {out / 'relief.npz'}. Bake the skin again")


if __name__ == "__main__":
    main()
