"""Everything between a finished sculpt with its photographs and that person's skin on the page, in one command.

    python -m thrum_pipeline.sculpt.joint.skin_person workspace/joint/ciara2 --tag v8 --as ciara-v8 --pictures workspace/studies/pictures/ciara

Steps, each a command of its own and each leaving a file for the next, so that `--steps bake` alone is enough when only the flat map of the head is new:

    list      which photographs count for what                                    <notes>/close_<person>.json
    freckles  the colour of their freckles                                        <notes>/freckles_<person>.json
    origin    the first photograph and its sharp parts, laid onto the body        <notes>/origin_<person>_<tag>.npz
    close     only for somebody without a flat map of the head: bald close-ups    <notes>/close_<person>_<tag>.npz
    truth     the face's colour as the photographs have it in known light         <notes>/truth_<id>.npz
              (needs an earlier bake and the light of the photographs, portrait.py: so the first time bake, portrait, then `--steps truth,bake`)
    bake      maps of melanin, blood, freckles, relief and shine                  web/public/lab/skin/<id>/

Reads what others made: `<ws>/match/master` (match.py), `<ws>/<tag>/wrap.npz` (wrap.py), `relief.npz` (pores in mm),
`marks.npz` (marks.py) and `folded.png` (folds.py) if they are there.

    --needs   prints every file that is read, for tools/away.py, and stops
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess as sp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOTES = Path("workspace/studies/skin")
STEPS = ("list", "freckles", "origin", "close", "truth", "bake")


def needs(a, who: str, wrap: Path) -> list[Path]:
    """Every file that any of the steps reads, as far as it exists."""
    W, book = a.workspace, a.pictures / "master/second/index.json"
    out = [W / a.tag / n for n in ("detail_rest.npy", "actor/albedo.png", "creases.npz")] + [W / t / n for t in (a.tag, a.also) if t for n in ("marks.npz", "folded.png", "close/relief.npz" if (ROOT / W / t / "close/relief.npz").exists() else "relief.npz")] + sorted((W / a.tag).glob("wrap_*.npz")) + [wrap, W / "match/master", book]
    if (ROOT / book).is_file():
        for e in json.loads((ROOT / book).read_text())["parts"].values():
            f = a.pictures.parent / e["file"]
            out += [f, f.with_name(f.stem + "_pigment.png"), f.with_name(f.stem + "_skin.png"), f.with_name(f.stem + "_half.png"), a.pictures.parent / e["from"]]
    out += [a.pictures / "master" / n for n in ("head.png", "origin_full.png", "dressed_full.png")]
    out += [NOTES / f"close_{who}.json", NOTES / f"freckles_{who}.json", NOTES / f"origin_{who}_{a.tag}.npz", a.truth or NOTES / f"truth_{a.name}.npz"]
    if (ROOT / out[-4]).is_file():
        for e in json.loads((ROOT / out[-4]).read_text()):
            out += [Path(p) for p in e.get("pictures", [e.get("picture")]) if p and ("shows" in e or "is" in e or not (ROOT / wrap).is_file())]
    out += [NOTES / f"parts_{who}_{a.tag}.json", NOTES / f"places_{who}_{a.tag}.npz"]
    return [f for f in dict.fromkeys(out) if (ROOT / f).exists()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--as", dest="name", required=True, help="the character's id in the viewer")
    ap.add_argument("--pictures", type=Path, required=True, help="workspace/studies/pictures/<person>")
    ap.add_argument("--also", help="an earlier tag of the same body, for marks.npz and folded.png while this one has none")
    ap.add_argument("--wrap", type=Path, help="another flat map of the head than the one beside the sculpt")
    ap.add_argument("--truth", type=Path, help="another file of the face's true colour than <notes>/truth_<id>.npz")
    ap.add_argument("--steps", default="list,freckles,origin,close,bake")
    ap.add_argument("--needs", action="store_true")
    a = ap.parse_args()
    os.chdir(ROOT)
    who, wrap = a.pictures.name, a.wrap or a.workspace / a.tag / "wrap.npz"
    if a.needs:
        print("\n".join(map(str, needs(a, who, wrap))))
        return 0
    steps, t0 = a.steps.split(","), time.monotonic()
    if unknown := set(steps) - set(STEPS):
        ap.error(f"no such step: {', '.join(unknown)}")
    book, close, freckles, origin = a.pictures / "master/second/index.json", NOTES / f"close_{who}.json", NOTES / f"freckles_{who}.json", NOTES / f"origin_{who}_{a.tag}.npz"
    NOTES.mkdir(parents=True, exist_ok=True)

    def run(step: str, *words) -> None:
        if step not in steps:
            return
        code = sp.run([sys.executable, "-W", "ignore", "-m", *map(str, words)], env=os.environ | {"PYTHONUNBUFFERED": "1"}).returncode
        print(f"-- {step}: {'done' if code == 0 else f'failed ({code})'} after {time.monotonic() - t0:.0f} s", flush=True)
        if code:
            raise SystemExit(code)

    here = "thrum_pipeline.sculpt.joint."
    run("list", here + "skin", "pictures", a.pictures, "--out", close)
    if book.is_file():
        run("freckles", here + "skin", "freckles", book, "--out", freckles)
    if (a.workspace / "match/master").is_dir():
        run("origin", here + "skin_origin", a.workspace, "--tag", a.tag, "--fit", "master", *(["--second", book] if book.is_file() else []), "--out", origin)
    if not wrap.is_file():
        run("close", here + "skin", "close", a.workspace, "--tag", a.tag, "--pictures", close)
    truth, lit = a.truth or NOTES / f"truth_{a.name}.npz", Path("web/public/actors") / a.name / "targets.json"
    if a.truth and not a.truth.is_file() and "truth" not in steps:  # without it lips and cheeks come out in the colour of the forehead, and nothing else says so
        raise SystemExit(f"[skin] {a.truth} is not there: send it along, or make it with --steps truth")
    if lit.is_file():
        run("truth", here + "skin_truth", a.workspace, "--tag", a.tag, "--targets", lit, "--skin", a.name, *(["--wrap", wrap] if wrap.is_file() else []), "--out", truth)
    parts = NOTES / f"parts_{who}_{a.tag}.json"  # from skin_tone.py, once the page has shown the person from head to foot
    places = NOTES / f"places_{who}_{a.tag}.npz"  # from skin_page_colour.py, once it has shown the head beside the portraits
    more = [w for flag, f in (("--origin", origin), ("--freckles", freckles), ("--wrap", wrap), ("--truth", truth), ("--parts", parts), ("--places", places)) if f.is_file() for w in (flag, f)]
    run("bake", here + "skin", "bake", a.workspace, "--tag", a.tag, "--as", a.name, "--close", close, *more, *(["--also", a.also] if a.also else []), *(["--second", book] if book.is_file() else []), "--limbs", *sorted((a.workspace / a.tag).glob("wrap_*.npz")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
