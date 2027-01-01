"""Films that show what soft flesh does: the same movement without it on the left and with it on the right, or with it in two sets of clothes, both halves at the same moment.

    python -m thrum_pipeline.sculpt.joint.softbody.film ciara-v8                      the sports set in Hop, Jacks, Jump and Jog, as far as there are such clips, and the dress in Hop
    … --films sport:Run,sport+dress:Hop     others: clothes and movement, two sets for two halves          … --out <folder>          … --keep     leave the pictures there        … --cut    only cut again
    … --before <folder>     on the left how it was: a copy of files from web/public/lab as they stood, such as softbody/<id>/flesh.json, flesh.bin and clothing/<id>/sport.json, sport.bin

Nothing is chosen by hand. The hardest landing is looked for in the clip, the camera is as far away as the body is tall. First four times slower, from chest to knee and then the whole figure,
after that the same at normal speed; in a film of its own from behind, in a lamp from the side. <id>_flesh.mp4 has all of them one after the other. A rented card draws if one is up, otherwise
this Mac, where the page has to be running (npm run dev).

While it draws it measures on the page itself, dressed and with every part on, how far the flesh goes up and down against the same body without soft flesh. It ends with 1 if a part of the page
was broken or if flesh stood still. The same without a browser, and why flesh stands still when it does: node web/lab/softbody/check.mjs <id>
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess as sp
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
SEEN = ("chest", "seat", "belly", "thigh back", "calf")  # what people see move
LEAST = 1 / 6  # of its depth is what a part goes up and down at least; people's go from a quarter to a half (workspace/studies/softbody/PLAN.md), a sixth is hard to see


def font(size: int):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def pages(wear: str, sets: dict[str, str], before: str = "") -> dict[str, dict]:
    """What runs beside each other for one film: its left and right half, and the body without soft flesh that both are measured against, which comes first."""
    one, *other = wear.split("+")
    still = dict(wear=one, live=0, chooses=1)
    if before:
        return dict(still=still | dict(draws=0), left=dict(wear=one, live=1, instead=before, words="before"), right=dict(wear=one, live=1, words="now"))
    if not other:
        return dict(left=still | dict(words="soft body off"), right=dict(wear=one, live=1, words="soft body on"))
    return dict(still=still | dict(draws=0), left=dict(wear=one, live=1, words=sets[one]), right=dict(wear=other[0], live=1, words=sets[other[0]]))


def draw(who: str, sides: dict[str, dict], clip: str, work: Path, job: dict, before: str = "") -> int:
    """All at once, each in a page of its own, so that clip, cloth and hair start alike."""
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    rel = work.relative_to(ROOT)
    one = lambda side: f"(OUT={rel} node web/lab/softbody/shoot.mjs {shlex.quote(json.dumps(job | sides[side] | dict(c=who, clip=clip, side=side)))} > {rel}/{side}.txt 2>&1; echo $? > {rel}/{side}.code) &"
    line = f"rm -rf {rel}; mkdir -p {rel}; {' '.join(one(s) for s in sides)} wait; tail -n 4 {rel}/*.txt; ! grep -qv '^0$' {rel}/*.code"
    tools, env = ROOT / "thrum_pipeline/sculpt/joint", {**os.environ, "THRUM_OFFLINE": "1"}
    code = sp.run([sys.executable, str(tools / "away.py"), "--page", who, *(["--with", before] if before else []), "--get", str(rel), "--", line], cwd=ROOT, env=env).returncode
    if code == 75:  # no machine is up
        code = sp.run([sys.executable, str(tools / "turn.py"), "--gb", "4", "--name", "softbody film", "--", "sh", "-c", line], cwd=ROOT, env=env).returncode
    return code


def cut(work: Path, clip: str, out: Path, sides: dict[str, dict]) -> list[Path]:
    """The films of one movement: the one from side and front, and the one from behind. Two halves, and words that say what they are."""
    facts, halves = json.loads((work / "right.json").read_text()), {s: sides[s]["words"] for s in ("left", "right")}
    slow, every = range(facts["slow"][0], facts["slow"][1] + 1), range(0, facts["moments"], facts["each"])
    ask = f"{round(1 / facts['step'] / 30)} times slower"
    films = {out: [("near", slow, 30, ask), ("whole", slow, 30, ask), ("near", every, 60, "normal speed"), ("whole", every, 60, "normal speed")], out.with_stem(out.stem + "_behind"): [("behind", slow, 30, ask)]}
    out.parent.mkdir(parents=True, exist_ok=True)
    for film, parts in films.items():
        with tempfile.TemporaryDirectory(dir=work) as t:
            t = Path(t)
            inputs, chain = [], []
            for n, (view, moments, rate, words) in enumerate(parts):
                for side in halves:
                    for i, k in enumerate(moments):
                        os.link(work / f"{side}_{view}_{k:04d}.jpg", t / f"{n}{side}_{i:04d}.jpg")
                    inputs += ["-framerate", str(rate), "-i", str(t / f"{n}{side}_%04d.jpg")]
                w, h = Image.open(t / f"{n}left_0000.jpg").size
                note, f = Image.new("RGBA", (2 * w, h)), font(h // 37)
                d = ImageDraw.Draw(note)
                for x, side in enumerate(halves.values()):
                    d.text((x * w + w // 40, h - h // 21), side, font=f, fill=(70, 70, 70, 255))
                d.text((2 * w - w // 40 - d.textlength(f"{clip}, {words}", f), h - h // 21), f"{clip}, {words}", font=f, fill=(70, 70, 70, 255))
                note.save(t / f"{n}.png")
                inputs += ["-i", str(t / f"{n}.png")]
                chain.append(f"[{3 * n}:v][{3 * n + 1}:v]hstack=inputs=2[b{n}];[b{n}][{3 * n + 2}:v]overlay=0:0,fps=60,format=yuv420p,setsar=1[p{n}]")
            whole = ";".join(chain) + ";" + "".join(f"[p{n}]" for n in range(len(parts))) + f"concat=n={len(parts)}:v=1[v]"
            sp.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", whole, "-map", "[v]", "-c:v", "libx264", "-crf", "19", "-movflags", "+faststart", str(film)], check=True)
    # The same landing as rows of pictures, for those who read and don't watch.
    ks = [max(slow[0], min(slow[-1], facts["hit"] + round(s / facts["step"]))) for s in (-0.1, 0.02, 0.08, 0.16, 0.3)]
    rows = [[Image.open(work / f"{side}_{view}_{k:04d}.jpg") for k in ks] for view in ("near", "behind") for side in halves]
    w, h = rows[0][0].size
    sheet = Image.new("RGB", (w // 2 * len(ks), h // 2 * len(rows)), "white")
    for y, row in enumerate(rows):
        for x, im in enumerate(row):
            sheet.paste(im.resize((w // 2, h // 2), Image.LANCZOS), (x * (w // 2), y * (h // 2)))
        ImageDraw.Draw(sheet).text((10, y * (h // 2) + 8), list(halves.values())[y % 2], font=font(18), fill=(70, 70, 70))
    sheet.save(out.with_suffix(".jpg"), quality=90)
    return list(films)


def apart(work: Path, sides: dict[str, dict]) -> float:
    """How far the halves are from showing the same moment: the height of the hips, in mm at most."""
    a, *others = (json.loads((work / f"{s}.json").read_text()) for s in sides)
    return max(1000 * abs(x - y) for b in others for k in ("hips", "again") for x, y in zip(a[k], b[k]))


def measure(work: Path, spots: dict, side: str, still: str) -> dict:
    """Up and down in mm, part by part (left and right taken together): how far it swung against the same body without soft flesh, and how deep it is there."""
    sides = [json.loads((work / f"{s}.json").read_text()) for s in (side, still)]
    found = {}
    for k in SEEN:
        far, deep = [], []
        for n, name in enumerate(spots):
            if name.startswith(k) and (k != "chest" or spots[name][2] > 0.3):  # no breast, no swing to ask for
                d = [1000 * (a[3 * n + 1] - b[3 * n + 1]) for a, b in zip(*(s["points"] for s in sides))]
                far.append(max(d) - min(d))
                deep.append(1000 * spots[name][1])
        if far:
            found[k] = [round(sum(far) / len(far), 1), round(sum(deep) / len(deep), 1)]
    return found


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id")
    a.add_argument("--films", help="clothes:movement, several with commas between them")
    a.add_argument("--out", type=Path)
    a.add_argument("--before", type=Path)
    a.add_argument("--keep", action="store_true")
    a.add_argument("--cut", action="store_true")
    o = a.parse_args()
    lab, out = ROOT / "web/public/lab", (o.out or ROOT / "workspace/filmed/flesh" / o.id).resolve()
    clips = {c["name"] for c in json.loads((lab / "motion" / o.id / "clips.json").read_text())}
    sets = {s["id"]: s["name"] for s in json.loads((lab / "clothing" / o.id / "wardrobe.json").read_text())["sets"]}
    films = [f.split(":") for f in o.films.split(",")] if o.films else [["sport", c] for c in ("Hop", "Jacks", "Jump", "Jog") if c in clips] + [["dress", "Hop"]] * ("dress" in sets)
    for wear, clip in films:
        if clip not in clips or not set(wear.split("+")) <= set(sets):
            raise SystemExit(f"{o.id} has no clip {clip} or no clothes {wear}. Clips: {', '.join(sorted(clips))}. Clothes: {', '.join(sorted(sets))}")
    spots = json.loads(sp.run(["node", "web/lab/softbody/swing.mjs", o.id, "--spots"], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    job = dict(spots=[s[0] for s in spots.values()], tall=json.loads((lab / "softbody" / o.id / "flesh.json").read_text())["size"]["tall"])
    before = str(o.before.resolve().relative_to(ROOT)) if o.before else ""
    work, sides = {(w, c): out / "pictures" / f"{w}_{c}".lower() for w, c in films}, {w: pages(w, sets, before) for w, _ in films}
    ends = dict.fromkeys(work, 0)
    if not o.cut:
        with ThreadPoolExecutor(3 if list((ROOT / "workspace/joint").glob("pod*.json")) else 1) as pool:
            ends = dict(zip(work, pool.map(lambda k: draw(o.id, sides[k[0]], k[1], work[k], job, before), work)))
    bad, numbers, done = [f"{w} {c}: see {work[w, c]}/*.txt" for (w, c), code in ends.items() if code], {}, []
    for (wear, clip), folder in work.items():
        if ends[wear, clip]:
            continue
        film = out / f"{o.id}_{wear}_{clip}.mp4".lower()
        done.append(cut(folder, clip, film, sides[wear]))
        blow, still = json.loads((folder / "right.json").read_text())["blow"], next(iter(sides[wear]))
        if (off := apart(folder, sides[wear])) > 3:
            bad.append(f"{wear} {clip}: the halves do not show the same moment, the hips are {off:.0f} mm apart")
        for side, half in sides[wear].items():
            if not half["live"]:
                continue
            was = f"{half['words']}, " if before else ""
            numbers[f"{was}{half['wear']} {clip}"] = swung = measure(folder, spots, side, still)
            print(f"{was}{half['wear']} {clip}: the landing stops the hips with {blow:.1f} g; up and down in mm, of a depth of: " + ", ".join(f"{k} {far:.0f} of {deep:.0f}" for k, (far, deep) in swung.items()))
            # In a walk nothing lands, and flesh only follows.
            if lame := [k for k, (far, deep) in swung.items() if far < LEAST * deep and clip != "Walk" and half["words"] != "before"]:
                bad.append(f"{half['wear']} {clip}: flesh stands still at {', '.join(lame)}" + (", because the clip has no landing" if blow < 0.8 else ""))
    if len(done) > 1:
        (out / "list.txt").write_text("".join(f"file '{f}'\n" for f in [*(d[0] for d in done), *(d[1] for d in done)]))
        sp.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(out / "list.txt"), "-c", "copy", "-movflags", "+faststart", str(out / f"{o.id}_flesh.mp4")], check=True)
        (out / "list.txt").unlink()
        done.insert(0, [out / f"{o.id}_flesh.mp4"])
    if numbers:
        (out / f"{o.id}_flesh.json").write_text(json.dumps(numbers, indent=1))
    if not o.keep and not bad and not o.cut:
        shutil.rmtree(out / "pictures")
    for f in (f for d in done for f in d):
        print(f"{f}  {f.stat().st_size / 1e6:.1f} MB")
    print("flesh gives and settles in every film" if not bad else "not right: " + "; ".join(bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
