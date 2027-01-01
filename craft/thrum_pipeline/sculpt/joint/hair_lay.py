"""The second half of the hair: every lock laid the way it lies in the pictures.

    python -m thrum_pipeline.sculpt.joint.hair_lay ciara-v9

`hair` finds where hair grows, which way it is combed and how much room it takes, and hangs it from guides. Where guides alone would let it hang is not yet where hers hangs: over an ear, before a
shoulder, in locks. Here the page lets it hang and says where every lock ended up, web/lab/hair/lay.mjs moves the locks until strokes, outline and length agree with every picture, and hair_rest.py
keeps the difference with the hair. Then the page hangs it once more, because a lock that grew hangs a little differently. How the hair curls is read from the pictures too (hair_waves.py). Works in
web/public/lab/hair/<id>-try and makes that the live one at the end, so nobody sees half of it. Needs the page (npm run dev), hair.bin of `hair`, and node. About two minutes."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from ...contract import ROOT
from . import hair_lines, hair_rest, hair_waves
from .page import opened

HAIR = ROOT / "web" / "public" / "lab" / "hair"
LAY = ROOT / "web" / "lab" / "hair" / "lay.mjs"
SETTLED = 150  # sixtieths of a second until hair hangs still


def hanging(character: str, to: Path, raw: bool) -> None:
    """Where the page has every lock once it hangs still: by its guides alone (`raw`), or as it was laid so far."""
    kept = []
    with opened(f"/lab/playground.html?c={character}&only=skin,eyes,hair&shot=Face&clip=Still&bare&keep&hairtry" + ("&hairraw" if raw else ""), "window.play?.stage?.others?.hair?.long&&document.getElementById('load').hidden") as page:
        page.route("http://127.0.0.1:6187/**", lambda r: (kept.append(r.request.post_data_buffer), r.fulfill(status=204)))
        page.evaluate(
            """async frames=>{const P=window.play;P.hold(true);window.study=P;window.H=P.stage.others.hair;for(let i=0;i<frames;i++){P.advance(1/60);if(H.long.busy)await H.long.busy}
            await (await import('/lab/hair/bench.js')).dump('hung')}""",
            SETTLED,
        )
        page.wait_for_timeout(300)
    if not kept or not kept[0]:
        raise RuntimeError(f"the page did not say how the hair of {character} hangs")
    to.write_bytes(kept[0])


def usual(own: dict) -> str:
    """The steps of lay.mjs, with this person's own options for some of them."""
    steps = json.loads(subprocess.run(["node", "--input-type=module", "-e", f"import {{usual}} from {json.dumps(LAY.as_uri())};console.log(JSON.stringify(usual))"], capture_output=True, text=True, check=True).stdout)
    for name, options in steps:
        options.update(own.get(name, {}))
    return json.dumps(steps)


def laid(hung: Path, folder: Path, rest: Path, how: str, hang) -> list[str]:
    """Every lock laid into `rest`, twice: `hang()` puts the first on the page and gives back where the page has the locks then."""
    p, said = subprocess.Popen(["node", str(LAY), str(hung), str(folder), str(rest), how, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=ROOT), []
    try:
        for line in p.stdout:
            if line.strip() == "LAID":
                more, wrong = p.communicate(str(hang()))
                said += more.splitlines()
                break
            said.append(line.rstrip())
        else:
            more, wrong = p.communicate()
    except BaseException:
        p.kill()
        raise
    if p.returncode or not rest.is_file():
        raise RuntimeError(f"the locks could not be laid: {wrong[-1500:]}")
    if any("NOT used" in s for s in said):
        raise RuntimeError("\n".join(said)[-400:])
    return said


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--work", type=Path, help="where the files in between go")
    p.add_argument("--trial", action="store_true", help="leave it in <id>-try, for ?hairtry")
    a = p.parse_args()
    live, trial = HAIR / a.character, HAIR / f"{a.character}-try"
    work = a.work or ROOT / "workspace" / "studies" / "hair" / a.character / "laid"
    work.mkdir(parents=True, exist_ok=True)
    trial.mkdir(exist_ok=True)
    for f in ("hair.bin", "hair.json", "face.bin", "face.json"):
        if (live / f).is_file():
            shutil.copy2(live / f, trial / f)
    about, data = hair_lines.of(a.character)
    (trial / "lines.json").write_text(json.dumps(about))
    (trial / "lines.bin").write_bytes(data)
    waves, own = hair_waves.table(a.character, trial)
    if waves:
        (trial / "lines.json").write_text(json.dumps({**about, "waves": waves}))
        print("[laid] height, degrees and half a wave:", waves, "each lock by itself:", own["curl"]["own"], flush=True)
    hung, again, rest = (work / f for f in ("hung.bin", "again.bin", "rest.bin"))
    hanging(a.character, hung, True)

    def hang() -> Path:
        print("[laid] first", json.dumps(hair_rest.keep(rest, trial)), flush=True)
        hanging(a.character, again, False)
        return again

    print("\n".join(laid(hung, trial, rest, usual(own), hang)))
    print("[laid] second", json.dumps(hair_rest.keep(rest, trial)), flush=True)
    groom = json.loads((trial / "hair.json").read_text())
    groom["scalp"]["curls"] = round(0.9 * own.get("curl", {}).get("own", 0), 2)  # the page lets single hairs of curly hair stray further
    (trial / "hair.json").write_text(json.dumps(groom, indent=1))
    if not a.trial:
        for f in ("hair.bin", "hair.json"):
            shutil.copy2(trial / f, live / f"{f}.new")
        for f in ("hair.bin", "hair.json"):
            (live / f"{f}.new").replace(live / f)
        print(f"[laid] live in {live.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
