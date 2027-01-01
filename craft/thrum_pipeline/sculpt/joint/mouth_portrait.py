"""What only the finished page can say about a person's closed lips, read from their portrait: how the line between them runs, and how dark it still has to be made.

    python -m thrum_pipeline.sculpt.joint.mouth_portrait ciara-v8 [--photo face] [--tint] [--colour]

The sculpt's lips meet nearly straight across. In a portrait the upper lip dips under the bow, and how much is as much a person's own as their nose. mouth_lips.py
has read that line, but to compare the two they have to be seen through the same lens. So the page (web/lab/beside.html, port 5173) shows the person through the
portrait's own camera, with the lips as they rest there, and the lips are moved, together with the skin beside them, until both lines have the same shape. Where
the mouth as a whole sits, and whether it hangs to one side, stays the sculpt's business. The line may go 2.5 mm; what it cannot reach is printed.

Then the line's darkness: at each place how dark, how wide, and how much of it each colour takes. Both pictures are read by the same eye, as light with the film's curve
taken off, and what ours lacks is laid on. Part of it our lips give by themselves, because they shade each other.

Then the corners. There the line runs out in a small brown hollow, which comes from how skin folds, and the sculpt folds in its own way. Cell by cell of a quarter of a
millimetre, what ours has too little or too much of light is written down (`hollow`, hundredths of a natural logarithm). An opening mouth takes it away.

--tint: how much more or less of red, green and blue each lip has to keep of what the skin's map says, so that on the whole it gives back the light that hers does in all
portraits together, shine taken out of both. Six numbers (`hue`). The skin's map should know the lips by itself, and since `ciara-v8-next11` it does within 2%, so this is
only for a skin that does not. The tint belongs to the skin it was measured on (`tint_of`): on another one the page leaves it off and says so.

--colour also tints the lips place by place until they have the portrait's lightness and hue in the portrait's light, shine taken out of both pictures. Only for
people whose skin map does not know their lips well: two studies correcting the same colour would do it twice.

Without --photo it takes the picture that mouth_lips.py read, if the page has it with its camera (targets.json), else "head".

Goes into web/public/lab/mouth/<id>/portrait.json. Run again, it starts from what is there. Needs a finished person and the portrait's camera from portrait.py;
runs after rest_pose.py. 40 s to 2 min, 3 GB.
"""

from __future__ import annotations

import argparse
import json
import signal
from pathlib import Path

from ...contract import ROOT

LAB = ROOT / "web/public/lab/mouth"
READ = ROOT / "workspace/studies/mouth/real"
PAGE = "http://127.0.0.1:5173/lab/beside.html"


def ask(who: str, photo: str, colour: bool, photos: list[str]) -> dict:
    """What web/lab/mouth/portrait.js finds."""
    from playwright.sync_api import sync_playwright

    exe = next(Path.home().glob("Library/Caches/ms-playwright/chromium-*/chrome-mac-arm64/*.app/Contents/MacOS/*"), None)

    def late(*_):
        raise TimeoutError("the page took too long")

    signal.signal(signal.SIGALRM, late)
    signal.alarm(420)
    with sync_playwright() as p:
        b = p.chromium.launch(headless=True, executable_path=str(exe) if exe else None, args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 1400, "height": 1000}, device_scale_factor=1)
        page.goto(f"{PAGE}?c={who}&photo={photo}&light=Photograph&high=1400&keep=1", wait_until="domcontentloaded")
        page.wait_for_function("document.title.endsWith('beside the photograph')&&window.beside?.stage?.others?.mouth?.lips&&window.beside.stage.others.expressions", timeout=200_000)
        got = page.evaluate(f"async()=>(await import('/lab/mouth/portrait.js?{who}')).read(beside,'{photo}',{{colour:{str(colour).lower()},photos:{json.dumps(photos)}}})")
        faults = page.evaluate("()=>beside.features.said")
        signal.alarm(20)
        b.close()
        signal.alarm(0)
    if faults:
        raise SystemExit(f"a shader failed, so the pictures are worth nothing: {faults[0][:300]}")
    return got


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("id", help="the published person")
    a.add_argument("--photo", help="which of the photographs in targets.json shows the closed mouth")
    a.add_argument("--tint", action="store_true", help="six numbers for the lips' colour, for a skin whose map does not know them")
    a.add_argument("--colour", action="store_true", help="tint the lips place by place")
    o = a.parse_args()
    photos = json.loads((ROOT / "web/public/actors" / o.id / "targets.json").read_text())
    read = Path(json.loads((READ / o.id / "lips.json").read_text()).get("portrait", "")).stem
    photo = o.photo or (read if read in photos else "head")
    got = ask(o.id, photo, o.colour, list(photos) if o.tint else [])
    if not got:
        raise SystemExit("lips.json of this person has no line. Run mouth_lips and mouth_data first.")
    file = LAB / o.id / "portrait.json"
    kept = json.loads(file.read_text()) if file.exists() else {}
    file.write_text(json.dumps(got | {k: kept[k] for k in ("lift", "shape", "red", "fade", *(() if o.tint else ("hue", "deepen", "tint_of"))) if k in kept}))  # what mouth_shape.py and mouth_edge.py found stays
    off = got["off"]
    print(o.id, "beside", photo, "- line between the lips: shape off by", off["line_mm"], "mm, moved by up to", round(1e3 * max(map(abs, got["level"])), 2), "mm")
    print("   the hollows of the corners off by", off["hollow"], "natural logarithms of light")
    print("   its darkness off by", off["crease"], "natural logarithms of light: first as it was, then round by round; red, green and blue take", got["seam_rgb"], "of it", *([f"\n   colour off by {off['colour']}"] if o.colour else []))
    if o.tint:
        print("   the lips' own colour off by (red, green, blue of the upper lip, then of the lower, natural logarithms of light)", *(f"\n     {q}" for q in off["hue"]), "\n   now", got["hue"])
        print("   left in each portrait:", "; ".join(f"{k} {v}" for k, v in off["each"].items()))


if __name__ == "__main__":
    main()
