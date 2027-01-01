"""Measure a character, cut and sew their underwear and clothes, try the clothes in long movements, and give everything to the page.

    python -m thrum_pipeline.sculpt.joint.clothing workspace/joint/ciara2 --tag v7 --publish ciara-v7

On a rented machine it sews into a folder and tries the clothes there; what passed is brought back and then given to the page here:

    … --only outfit --out workspace/studies/clothing/sewn/outfit --trial
    … --only outfit --take workspace/studies/clothing/sewn/outfit
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from ....contract import ROOT
from ..basewear import style_of
from . import dress, mesh, pack, pattern, sew, sport, trial, under
from .body import CACHE, Form
from .hold import flesh

# Inner garments first, and how many points each gets, 16 to 17 mm apart for the full outfit. Closer points do not fold better: at the same cost
# they need longer steps, and cloth resists only as much as its points' mass allows in one step. A phone gets the lighter one.
OUTFITS = {"outfit": (("shorts", 2100), ("tee", 3300)), "light": (("shorts", 1700), ("tee", 2400)), "dress": (("skirt", 3400),), "dress_light": (("skirt", 2200),),
           "portrait": (("shorts", 2100), ("tee", 3300)), "portrait_light": (("shorts", 1600), ("tee", 2400))}
FITTED = {"tee": "tshirt", "shorts": "chinos"}  # the woman's cut of each, for whoever wears a top and briefs below
SETS = {"outfit": ("outfit",), "light": ("light",), "dress": ("dress", "dress_light"), "portrait": ("portrait", "portrait_light")}  # which of these go to the page together
# The same shirt cut straight, as people wear it in their portraits: room in chest, waist and sleeves, its seams on the edge of the shoulder. How wide the neckband is, how
# deep and how wide the neck opens and the dye are measured from somebody's portraits, if there are any, by workspace/studies/clothing/tools/collar.py, and lie beside the
# body in SHIRT.
STRAIGHT = {"ease": 70, "shoulder": 46, "slope": 0.9, "scoop": 0.1, "ease_arm": 48, "ease_armhole": 30, "loose_waist": 0.7, "loose_belly": 0.6, "loose_back": 0.7, "loose_seat": 0.8, "sway": 6, "underarm": 86, "below": 75, "band": 0.99, "band_top": 0.86,
            "neckband": 14, "neck_deep": 12, "neck_wide": 0, "neck_flat": 0.64, "neck_in": 30, "neck_low": 3}
SHIRT = "portrait_shirt.json"
# What the page offers, once it has been made: loose clothes are simulated, tight ones lie on the skin. `under`: what is worn with it and lies on the skin, sewn
# underwear or the bodice of a dress. `looks`: which fabrics look different from what they are called, see web/lab/clothing/looks.js.
WARDROBE = ({"id": "casual", "name": "T-shirt and shorts", "kind": "loose", "file": "outfit", "light": "light", "under": "under", "looks": {"jersey": "cotton", "binding": "cotton_rib"}},
            {"id": "portrait", "name": "Grey T-shirt and shorts", "kind": "loose", "file": "portrait", "light": "portrait_light", "under": "under", "looks": {"jersey": "marl", "interlock": "marl", "binding": "marl_rib"}},
            {"id": "portrait", "name": "Grey T-shirt and shorts", "kind": "loose", "file": "outfit", "light": "light", "under": "under", "looks": {"jersey": "marl", "binding": "marl_rib", "rib": "marl_rib"}},
            {"id": "dress", "name": "Sun dress", "kind": "loose", "file": "dress", "light": "dress_light", "under": "bodice"},
            {"id": "sport", "name": "Sports set", "kind": "tight", "file": "sport"},
            {"id": "base", "name": "Base layer", "kind": "tight", "file": "base"})


def wardrobe(out: Path, dye: str | None = None) -> None:
    sets = {}
    for s in WARDROBE:  # of two with the same name the first that has been made
        if all((out / f"{s[k]}.json").is_file() for k in ("file", "light", "under") if k in s):
            sets.setdefault(s["id"], s)
    if dye and "portrait" in sets:
        sets["portrait"] = sets["portrait"] | {"looks": {k: {"as": v, "dye": dye} for k, v in sets["portrait"]["looks"].items()}}
    pack.written(out / "wardrobe.json", json.dumps({"sets": list(sets.values())}).encode())


def take(made: Path, out: Path, sculpt: str | None, dye: str | None) -> None:
    """Give the page what lies in `made`, the heads last. Clothes that were sewn for another sculpt stay where they are."""
    files = [f for f in made.iterdir() if f.name != "wardrobe.json"]
    for f in files:
        if f.suffix == ".json" and "sha256" in (head := json.loads(f.read_text())) and head["sha256"] != sculpt:
            raise SystemExit(f"{f} was sewn for another sculpt. Sew it once more.")
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(files, key=lambda f: f.suffix == ".json"):
        pack.written(out / f.name, f.read_bytes())
    wardrobe(out, dye)
    print(f"published to {out}: {' '.join(sorted(f.stem for f in files if f.suffix == '.bin'))}", flush=True)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("character", type=Path, help="a folder of the joint sculpt, such as workspace/joint/ciara2")
    a.add_argument("--tag", required=True, help="which version of it, such as v6")
    a.add_argument("--publish", required=True, metavar="ID", help="the name the page knows the character by")
    a.add_argument("--out", type=Path, help="write to this folder instead, without a trial")
    a.add_argument("--trial", action="store_true", help="with --out: try them all the same, and leave in that folder only what passed")
    a.add_argument("--take", type=Path, help="sew nothing, but give the page what an earlier run with --out and --trial left in this folder")
    a.add_argument("--only", choices=["outfit", "light", "under", "sport", "base", "dress", "bodice", "portrait"], help="only the shirt and shorts, only their light version for phones, only the underwear, the sports set, the dress, its bodice alone after new flesh (the skirt does not feel it), or the shirt of the portraits")
    o = a.parse_args()
    began, tried = time.time(), o.trial or not o.out
    out = ROOT / "web/public/lab/clothing" / o.publish
    about = json.loads((o.character / o.tag / "actor/actor.json").read_text())
    shirt = json.loads(f.read_text()) if (f := o.character / o.tag / SHIRT).is_file() else {}
    if o.take:
        return take(o.take, out, about.get("sha256"), shirt.get("dye"))
    if o.out:
        o.out.mkdir(parents=True, exist_ok=True)
    form = Form(o.character / o.tag / "actor/character.glb", CACHE)
    form.measure()
    swings = flesh(o.publish)
    dye, straight = shirt.get("dye"), STRAIGHT | {k: v for k, v in shirt.items() if k in STRAIGHT}
    for name, cut in (("under", lambda s: (under.underwear(s), under.built_in(form))),
                      ("sport", lambda s: sport.style(form, CACHE, s)),
                      ("base", lambda s: under.base(form, s))):
        if o.only in (None, name):
            try:
                style, worn = cut(style_of(o.character))
                if tried and not trial.covers(form, o.publish, style, worn):
                    raise SystemExit(f"{o.publish}: the {name} set was not published. The page keeps the one it has.")
                made = under.sew(form, style, worn, flesh=swings)
                under.write(form, style, made, o.out or out, o.publish, about.get("sha256"))
                wardrobe(o.out or out, dye)
                print(json.dumps({"file": name, "seconds": round(time.time() - began, 1), **made[2]}), flush=True)
            except under.Uncut as e:
                print(f"no {name}: {e}", flush=True)
            if o.only:
                return
    skin, cuts, bodice, fitted = sew.Skin(form), {}, None, style_of(o.character) == "top and briefs"
    if o.only in (None, "dress", "bodice"):
        try:
            style, worn = dress.bodice_of(form, CACHE, style_of(o.character))
            if tried and not trial.covers(form, o.publish, style, worn):
                raise SystemExit(f"{o.publish}: the dress was not published. The page keeps the one it has.")
            bodice = style, under.sew(form, style, worn, flesh=swings)
            if o.only == "bodice":
                under.write(form, *bodice, o.out or out, o.publish, about.get("sha256"))
                return print(json.dumps({"file": "bodice", "seconds": round(time.time() - began, 1)}), flush=True)
            cuts["skirt"] = dress.skirt(form, style)
        except under.Uncut as e:
            print(f"no dress: {e}", flush=True)
    for only, files in SETS.items():
        if o.only not in (None, only) or only == "dress" and not bodice or only == "portrait" and not fitted:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".sewing-", dir=out.parent) as new:
            to = o.out or Path(new)
            for file_name in files:
                worn = []
                for name, count in OUTFITS[file_name]:
                    own = straight if (only, name) == ("portrait", "tee") else {}
                    cut = cuts.get(name) or pattern.grade(FITTED.get(name, name) if fitted else name, form.m | form.rounds, **own)
                    if own:  # so that its drawing lies beside that of the other shirt
                        cut = replace(cut, name="tee")
                    worn.append(sew.together(form, skin, cut, mesh.spacing(cut, count), over=worn[-1] if worn else None))
                info = pack.pack(form, skin, sew.wear(form, skin, worn), to, o.publish, about.get("sha256"), file_name)
                size = (to / f"{file_name}.bin").stat().st_size
                print(json.dumps({"file": file_name, "seconds": round(time.time() - began, 1), "points": info["points"], "skin": info["skin"], "megabytes": round(size / 1e6, 2)}), flush=True)
            if only == "dress":
                under.write(form, *bodice, to, o.publish, about.get("sha256"))
            if not tried:
                continue
            # What the page has now stays there until these have walked, run, reached and raised their arms. The one for phones is made of fewer points and may fail alone;
            # only a dress needs both, for they hang on the same bodice.
            failed = [f for f in files if not trial.trial(form, o.publish, to / f"{f}.json")[0]]
            if failed and (only == "dress" or len(failed) == len(files)):
                raise SystemExit(f"{o.publish}: {' and '.join(failed)} failed the trial. Nothing was published, and the page keeps the clothes it has.")
            for f in failed:
                for end in (".json", ".bin"):
                    (to / (f + end)).unlink()
            if failed:
                print(f"{' and '.join(failed)} failed the trial. The page keeps the one it has.", flush=True)
            if not o.out:
                take(to, out, about.get("sha256"), dye)


if __name__ == "__main__":
    main()
