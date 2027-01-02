"""From the sheets accepted in the studio to a character on the page, in one go.

    python -m thrum_pipeline.sculpt.joint.from_studio ciara                    builds what is missing or whose sheets have changed since
    python -m thrum_pipeline.sculpt.joint.from_studio ciara --list             only says what that would be
    python -m thrum_pipeline.sculpt.joint.from_studio ciara --from skin        this step and all that follow
    python -m thrum_pipeline.sculpt.joint.from_studio ciara --to sculpt        her shape alone, while the other sheets are still being drawn

It reads workspace/playground/<who>/sheets and needs sheet 1 with its normals and depth, sheet 6 (the skin) and sheet 2 (the hair). Her shape needs sheet 1 alone. It writes
workspace/joint/<who>-new/, the pictures of the clothed or cropped views under workspace/studies/pictures/<who>-new/, and the finished character as <who>-new-v1.

The last steps look at the character on the page and so need it: npm --prefix world-builder/craft run dev -- --port 5173 --strictPort. The whole takes about an hour and a half on a Mac.

Everything is measured against one picture, the one she was cast with. The sheets were drawn from it, and each drawing moved something a little: so the sculpt they give is laid onto that picture first
(onto), and from then on face, eyes, skin and hair are read from it in its own camera, pixel by pixel, and every step says how far the page still is from it.

Bare pictures are only ever read by programs here. What is cut out for others to use comes from the dressed copy of sheet 1 (as long as there is none, from sheet 1 with flat grey clothing
over it), from heads, or from sheets on which she is clothed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess as sp
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = "thrum_pipeline.sculpt.joint."
PAGE = ROOT / "web/public"


@dataclass
class Person:
    who: str
    tag: str
    sheets: dict  # name of the sheet -> folder of its accepted run

    @property
    def new(self) -> str:
        return f"{self.who}-new"

    @property
    def id(self) -> str:
        return f"{self.new}-{self.tag}"

    @property
    def ws(self) -> Path:
        return ROOT / "workspace/joint" / self.new

    @property
    def pictures(self) -> Path:
        return ROOT / "workspace/studies/pictures" / self.new


def accepted(who: str) -> dict:
    top = ROOT / "workspace/playground" / who / "sheets"
    if not (top / "accepted.json").is_file():
        raise SystemExit(f"No sheet of {who} has been accepted yet. In the studio: Sheets, Make everything.")
    runs = json.loads((top / "accepted.json").read_text())
    if old := out_of_date(runs, {s: json.loads((top / s / run / "run.json").read_text()).get("made_from", {}) for s, run in runs.items()}, cast_as(who)):
        raise SystemExit(f"{', '.join(TITLES.get(s, s) for s in old)} of {who} {'was' if len(old) == 1 else 'were'} drawn from an earlier casting or an earlier sheet. In the studio: Sheets, Make everything.")
    return {s: top / s / run for s, run in runs.items()}


TITLES = {"body": "Sheet 1, body and head", "hair": "Sheet 2, hair", "skin": "Sheet 6, skin close up"}  # the three it builds from


def cast_as(who: str) -> str:
    """The picture that is locked in the studio now."""
    from ...playground.sheet_studio import master_picture
    from ...playground.storage import PlaygroundStore

    store = PlaygroundStore(ROOT / "workspace/playground")
    found = master_picture(store, store.load(who))
    return found[0].id if found else ""


def out_of_date(runs: dict, made_from: dict, master: str) -> list[str]:
    """Which of the sheets it builds from show somebody else than is cast now: the studio keeps an accepted sheet until a new one takes its place."""
    now = {**runs, "master": master}
    return [s for s in TITLES if s in runs and any(now.get(k, v) != v for k, v in made_from[s].items())]


def wanting(p: Person, upto: str = "") -> list[str]:
    """What is still to be made in the studio for the steps up to this one, in the words of its page. Her shape needs nothing but sheet 1."""
    body = p.sheets.get("body")
    if not body:
        return [TITLES["body"]]
    out = [] if (body / "maps/body/maps.json").is_file() else ["the normals and depth of sheet 1"]
    return out if upto in ("views", "sculpt") else out + [TITLES[s] for s in ("skin", "hair") if s not in p.sheets]


# ---- the steps

def cut(run: Path, name: str, field: str, out: Path) -> None:
    from .sheet_colour import picture

    order = json.loads((run / f"order_{name}.json").read_text())
    f = next(f for f in order["fields"] if f["id"] == field)
    im = picture(run / f"{name}.png")
    k = im.width / order["width"]
    im.crop([round(v * k) for v in (f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"])]).save(out)


def cast_with(run: Path, about: dict) -> str:
    """The words of the picture that a sheet was made from. What the character's own page says may be left over from an earlier casting."""
    made = json.loads((run / "run.json").read_text()).get("made_from") or {} if (run / "run.json").is_file() else {}
    return next((g.get("compiled_prompt") or "" for g in about.get("generations", []) if g.get("id") == made.get("master")), "")


def age_of(words: str) -> float | None:
    """How old someone is by their description: "in her early 30s", "a 34-year-old man", "aged 34"."""
    tens = re.search(r"\b(?:(early|mid|middle|late)[\s-]+)?([2-9])0s\b", words, re.I)
    if tens:
        return 10.0 * int(tens[2]) + {"early": 2, "late": 8}.get((tens[1] or "").lower(), 5)
    years = re.search(r"\b([1-9]\d)[\s-]*years?[\s-]*old\b|\baged?\s+(?:of\s+)?([1-9]\d)\b", words, re.I)
    return float(years[1] or years[2]) if years else None


COVER_MM = 15.0  # so much further than on the clay: a drawn figure lies some millimetres beside it


def covered(body: Path):
    """Sheet 1 with flat grey clothing where the clay wears it, for as long as the studio has no dressed copy of it. Only where her eyes, mouth and joints are is found in this picture; shape and skin never come from it."""
    from ...playground.sheets import grey

    return grey.marked(body / "body.png", grey.said_of(body, "body"), COVER_MM)


def lay_out(p: Person) -> None:
    """The workspace of the sculpt."""
    from .from_sheets import figures, heads

    body = p.sheets["body"]
    copies = [f for f in (body / "body_grey.png", p.sheets.get("dressed", body) / "body.png") if f.is_file() and f != body / "body.png"]
    show = copies[0] if copies else covered(body)
    p.ws.mkdir(parents=True, exist_ok=True)
    figures(body, show, p.ws)
    heads(body, show, p.ws)
    (p.ws / "snapshot.json").write_text(json.dumps({"source": str(body), "shown": str(copies[0]) if copies else "sheet 1 with flat clothing", "made_from": {k: str(v) for k, v in p.sheets.items()}}, indent=1))
    for old in ("landmarks.pt", "hand_marks.pt"):  # found in other pictures
        (p.ws / old).unlink(missing_ok=True)


def measured_in(p: Person) -> None:
    """The pictures that her eyes, face and hair are measured in."""
    import cv2
    from PIL import Image

    from .from_sheets import VIEWS
    from .onto_side import head_and_neck
    from .sheet_colour import measure, picture

    body = p.sheets["body"]
    (p.pictures / "head").mkdir(parents=True, exist_ok=True)
    if (master := p.sheets["hair"] / "her_head.png").is_file():  # every sheet is tinted beside the picture it was drawn from
        for run in dict.fromkeys((body, p.sheets["skin"], p.sheets["hair"])):
            measure(run, master, lambda s: print(s, flush=True))
    large = p.sheets["skin"] / "head_front.png"
    im = picture(large)  # her resting face at 20 pixels a millimetre: from 14 on every lash is followed by itself, and larger only shows the grain of the picture
    high = min(im.height, 6200)
    im.resize((round(im.width * high / im.height), high), Image.LANCZOS).save(p.pictures / f"{p.new}_neutral.png")
    eye(large, p.pictures / f"{p.new}_eye_macro_open.png")
    cast(p.sheets["hair"] / "her_head.png", p.pictures / f"{p.new}_cast.png")
    if (side := p.sheets["hair"] / "her_profile.png").is_file():
        cv2.imwrite(str(p.pictures / f"{p.new}_side.png"), head_and_neck(cv2.imread(str(side))))
    for f in json.loads((p.sheets["hair"] / "order_hair.json").read_text())["fields"]:
        cut(p.sheets["hair"], "hair", f["id"], p.pictures / "head" / f"hair_{VIEWS[f['id'].removeprefix('hair_')]}.png")
    cut(p.sheets["hair"], "hair", "hair_front", p.pictures / f"{p.new}_hair_front.png")
    about = ROOT / "workspace/playground" / p.who / "project.json"
    about = json.loads(about.read_text()) if about.is_file() else {}
    dna = about.get("dna", {})
    (p.pictures / "who.json").write_text(json.dumps({"age": age_of(cast_with(body, about)) or float(dna.get("age") or 30), "frame": dna.get("frame") or "female", "hair_colour": dna.get("hair_color") or "", "hair_style": dna.get("hair_style") or ""}))


def cast(head: Path, out: Path) -> None:
    """Her face in the picture she was cast with. Every time a head is drawn again its brows, lashes and irises come out a little different: these are hers. Without that picture the drawn ones have to do."""
    import numpy as np
    from PIL import Image

    from ...playground.sheets.checks import face as points

    out.unlink(missing_ok=True)
    if not head.is_file():
        return
    with Image.open(head) as im:
        im = im.convert("RGB")
        got = points(np.asarray(im.resize((im.width * 1024 // im.height, 1024))))
        if got is None:
            return
        q = np.asarray(got["points"])[:, :2] * im.height / 1024
        middle, r = (q[10] + q[152]) / 2, 0.95 * float(np.linalg.norm(q[10] - q[152]))  # forehead and chin
        im.crop([round(max(0, middle[0] - r)), round(max(0, middle[1] - r)), round(min(im.width, middle[0] + r)), round(min(im.height, middle[1] + r))]).save(out)


def eye(face: Path, out: Path) -> None:
    """Her left eye, cut out of the large picture of her face: the irises are read from it."""
    import numpy as np

    from ...playground.sheets.checks import face as points
    from .sheet_colour import picture

    im = picture(face)
    got = points(np.asarray(im.resize((im.width * 1024 // im.height, 1024))))
    if got is None:
        raise SystemExit(f"No face found in {face}")
    k, q = im.height / 1024, np.asarray(got["points"])[:, :2]
    middle, wide = q[473] * k, float(np.linalg.norm(q[468] - q[473])) * k
    r = 0.36 * wide  # the lids, from corner to corner, and a little more
    im.crop([round(v) for v in (middle[0] - r, middle[1] - r, middle[0] + r, middle[1] + r)]).save(out)


def heads_of(run: Path) -> list[Path]:
    """Her large heads. The studio keeps beside them the piece of sheet 1 each was drawn from, which shows the same with half the pixels and hardly a freckle: that is no picture more."""
    return sorted(f for f in run.glob("head_*.png") if re.fullmatch(r"head_(front|back|left|right|above|below)(_left|_right)?", f.stem))


def stamp(files: list[Path]) -> str:
    """Another one as soon as one of the files has changed. Hidden ones in a folder do not count: the studio keeps small copies there of what somebody looked at."""
    h = hashlib.sha256()
    for f in sorted(x for f in files for x in ([f] if f.is_file() else [x for x in f.rglob("*") if not any(part.startswith(".") for part in x.relative_to(f).parts)] if f.is_dir() else [])):
        if f.is_file():
            h.update(f"{f}:{f.stat().st_size}:{f.stat().st_mtime_ns}\n".encode())
    return h.hexdigest()[:16]


def steps(p: Person) -> list[tuple]:
    """Name, what it is for, what it reads, what it makes, the command or function, and the memory it takes in GB."""
    v, s, body = p.ws / p.tag, p.sheets, p.sheets.get("body", Path("/nowhere"))
    m = lambda module, *a: [sys.executable, "-W", "ignore", "-m", HERE + module, *map(str, a)]
    glb, groom, skin = PAGE / "actors" / p.id / "character.glb", PAGE / "lab/hair" / p.id, PAGE / "lab/skin" / p.id
    # Of the skin only the relief says whether it was baked anew: pigment and notes are changed by the steps that measure her on the page.
    colour, targets = skin / "relief.webp", PAGE / "actors" / p.id / "targets.json"
    close, laid = PAGE / "actors" / p.id / "close_ups.json", ROOT / "workspace/studies/hair" / p.id / "laid"
    heads = heads_of(s.get("skin", body))  # from 25 pixels a millimetre: whatever is judged or measured close up is measured in these
    names = ",".join(f.stem for f in heads)
    haired = [p.pictures / f"{p.new}_hair_front.png", p.pictures / "head/hair_front_west.png", p.pictures / "head/hair_front_east.png"]
    # The picture somebody was cast with is what the face is measured by, and the colours of skin, eyes and hair: each time a head was drawn again from it, it came out a little different.
    hers = [p.pictures / f"{p.new}_cast.png"] if (s.get("hair", body) / "her_head.png").is_file() or (p.pictures / f"{p.new}_cast.png").is_file() else []
    beside = [p.pictures / f"{p.new}_side.png"] if (s.get("hair", body) / "her_profile.png").is_file() else []
    photos = [p.pictures / f"{p.new}_neutral.png", *hers, *haired]
    light = m("portrait", p.ws, "--tag", p.tag, "--id", p.id, "--light", "Photograph", "--bald", photos[0].stem, *photos)
    made = [
        ("views", "cuts sheet 1 up for the sculpt", [body / "body.png", body / "order_body.json", body / "maps/body"], [p.ws / "cameras.json"], lay_out, 4),
        ("sculpt", "her shape, about 15 minutes", [p.ws / "cameras.json", p.ws / "maps", p.ws / "views"], [v / "detail_rest.npy", v / "surface.npz"], m("run", p.ws, "--tag", p.tag), 8),
        ("pictures", "cuts out the pictures that her face and hair are measured in", [s.get("skin", body) / "head_front.png", s.get("hair", body) / "hair.png", s.get("hair", body) / "her_head.png"], [p.pictures / "who.json"], measured_in, 4),
        ("form", "the form of her face as the portraits with hair show it", [v / "detail_rest.npy", *haired], [v / "form.json"], m("form", p.ws, "--tag", p.tag, "--sheet", body, *haired), 8),
        ("actor", "the sculpt with bones, eyes and teeth", [v / "detail_rest.npy", *([] if hers else [v / "form.json"]), v / "surface.npz"], [glb], m("actor", p.ws, "--tag", p.tag, "--publish", " ".join(w.capitalize() if i == 0 else w for i, w in enumerate(p.id.split("-")))), 5),
        ("skin", "her skin from the pictures, about 10 minutes", [v / "detail_rest.npy", body / "body.png", body / "colour.json", s.get("skin", body) / "colour.json", *sorted(s.get("skin", body).glob("*.png"))], [skin / "skin.json"],
         m("skin_sheets", p.ws, "--tag", p.tag, "--run", body, "--grown", s.get("skin", body), "--as", p.id), 14),
        ("eyes", "lids, irises, lashes and brows", [glb, p.pictures / f"{p.new}_neutral.png", p.pictures / f"{p.new}_cast.png", colour], [PAGE / "lab/eyes" / p.id / "lids.json", PAGE / "lab/hair" / p.id / "face.json"], m("eyes_make", p.id), 6),
        ("hair", "the hair of her head", [glb, p.pictures / "head"], [groom / "hair.json"], m("hair", p.id), 6),
        ("locks", "every lock laid as in the pictures", [groom / "hair.bin"], [groom / "hair.bin"], m("hair_lay", p.id), 5),
        ("loose", "single hairs that fly round the outline", [groom / "hair.bin", p.pictures / "head"], [groom.with_name(f"{p.id}-stray") / "stray.json"], m("hair_stray", p.id), 5),
        ("light", "camera and light of her pictures", [glb, colour, *photos], [targets], light, 6),
        ("onto", "her face laid onto the sheet she was cast with, from the front and from the side", [v / "detail_rest.npy", *hers, *beside], [v / "onto_cast.json", v / "form_rest.npy", glb, PAGE / "lab/eyes" / p.id / "lids.json", PAGE / "lab/hair" / p.id / "face.json"], m("onto_cast", p.id, "--settle"), 8),
        ("again", "camera and light of her pictures, now that her face lies where it belongs", [glb, colour, *photos], [targets], light, 6),
        ("waves", "the waves and folds of her hair, as the portraits show them", [glb, laid / "rest.bin", *haired], [groom / "hair.bin"], m("hair_form", p.id, *haired), 7),
        ("strands", "her own hair, grown from the roots, cut, curled and combed", [glb, groom / "hair.bin", laid / "rest.bin", *hers, *sorted((p.pictures / "head").glob("hair_*.png"))], [groom / "own.bin"], m("hair_groom", p.id), 9),
        ("lamps", "the light once more, found with the page itself", [glb, colour, groom / "hair.bin", *photos], [targets], m("skin_light_page", p.id, "--names", ",".join(f.stem for f in photos), "--apply"), 5),
        ("open", "her eyes as far open as in the picture she was cast with", [glb, colour, *photos], [v / "lids_open.json"], m("lids_open", p.id), 6),
        ("heads", "camera and light of the large pictures of her head", [glb, colour, *heads], [close],
         m("portrait", p.ws, "--tag", p.tag, "--id", p.id, "--light", "Photograph", "--book", "close_ups.json", "--height", 2200, "--sheet", body, "--bald", names, *heads), 6),
        ("tents", "their light once more, found with the page itself", [glb, colour, *heads], [close], m("skin_light_page", p.id, "--book", "close_ups", "--names", names, "--apply"), 5),
        ("white", "what all lamps have in common goes into her skin", [glb, colour, *photos, *heads], [skin / "skin.json"], m("white", p.id, "--noted"), 1),
        ("shine", "how strongly her skin shines, place by place", [glb, colour, *photos], [skin / "skin.json", skin / "face.webp"], m("skin_shine", p.id), 5),
        ("down", "the fine pale hair of her skin", [glb, *heads], [groom / "down.json"], m("down", p.ws, "--tag", p.tag, "--id", p.id, "--book", "close_ups", "--rounds", 2), 5),
        ("edge", "how much that hair lights up the edge of her cheeks in the picture she was cast with", [glb, colour, *hers], [skin / "skin.json"], m("skin_down", p.id), 6),
        ("tone", "her skin colour place by place, and how strongly pores show, measured on the page", [glb, colour, *photos, *heads], [skin / "skin.json", skin / "pigment.webp"], m("skin_meter", p.id), 6),
        ("mirror", "the lamp that her eyes mirror", [PAGE / "lab/eyes" / p.id / "lids.bin", *photos], [targets], m("eye_mirror", p.id, *photos), 2),
        ("colours", "eyes, brows, lids and hair as in the pictures", [colour, PAGE / "lab/eyes" / p.id / "lids.bin", groom / "hair.bin", *photos],
         [PAGE / "lab/eyes" / p.id / "iris.json"], m("settle_face", p.id, "--lids"), 5),
        ("lustre", "how her hair shines", [colour, groom / "hair.bin", *photos], [groom / "hair.json"], m("hair_shine", p.id, *haired, "--rounds", 3), 5),
        ("count", "as many loose hairs as in the pictures", [groom / "hair.bin", *photos], [groom.with_name(f"{p.id}-stray") / "stray.json"], m("hair_stray", p.id, "--beside"), 5),
        ("traced", "freckles, fine lines and brows where that picture has them", [glb, colour, *hers], [skin / "face.webp", PAGE / "lab/eyes" / p.id / "brows.png"], m("face_traced", p.id), 5),
        ("dyed", "the colour of every strand, in the light as it is now", [glb, groom / "hair.bin", laid / "rest.bin", *hers], [groom / "own.bin"], m("hair_groom", p.id, "--colour"), 9),
    ]
    # Hair that is her own needs no loose hairs made up for it, and no shine: both are in the picture. And the form of a face is the sculpt's and that of the sheet it was cast with, not of portraits that were
    # drawn again. Without that sheet there is nothing to lay a face onto.
    return [s for s in made if s[0] not in (("form", "loose", "lustre", "count") if hers else ("onto", "again", "strands", "edge", "traced", "dyed"))]


ON_THE_PAGE = ("locks", "light", "onto", "again", "waves", "strands", "lamps", "open", "heads", "tents", "white", "shine", "down", "edge", "tone", "mirror", "colours", "lustre", "count", "traced", "dyed")
ON_EACH_OTHER = ON_THE_PAGE[1:]  # each works on what the one before it left in the same files: when one is made, those after it are made too


def page_up() -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:5173/lab/playground.html", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("who", help="the character's folder under workspace/playground")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--from", dest="start", default="", help="run this step and all after it, also if nothing has changed")
    ap.add_argument("--to", dest="stop", default="")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--first", action="store_true", help="its steps go before whatever else waits for memory on this Mac (turn.py); nothing that runs is stopped")
    ap.add_argument("--done", default="", help="steps, joined by commas, whose results you made by hand from what is there now: they are not made again, not even after --from")
    ap.add_argument("--sheets", type=Path, help="a JSON file that names the run of every sheet, instead of the accepted ones: for tests")
    a = ap.parse_args()
    p = Person(a.who, a.tag, {k: (ROOT / v).resolve() for k, v in json.loads(a.sheets.read_text()).items()} if a.sheets else accepted(a.who))
    lacks = wanting(p, a.stop)
    if lacks:
        raise SystemExit("Still to be made and accepted in the studio: " + "; ".join(lacks) + ".")
    made, book = steps(p), p.ws / p.tag / "from_studio.json"
    names = [s[0] for s in made]
    by_hand = [n for n in a.done.split(",") if n]
    for asked in (a.start, a.stop, *by_hand):
        if asked and asked not in names:
            raise SystemExit(f"There is no step {asked}. There are: {', '.join(names)}.")
    if not a.list and a.stop not in names[: names.index(ON_THE_PAGE[0])] and not page_up():
        raise SystemExit("The last steps look at the character on the page, and it is not running. Start it first:\nnpm --prefix world-builder/craft run dev -- --port 5173 --strictPort")
    done, forced, wrong = json.loads(book.read_text()) if book.is_file() else {}, False, []
    (p.ws / p.tag).mkdir(parents=True, exist_ok=True)
    for name, what, reads, makes, run, gb in made:
        forced |= name == a.start
        now = stamp(reads)
        if name in by_hand and not a.list:
            done[name] = now
            book.write_text(json.dumps(done, indent=1))
        if (name in by_hand or not forced) and done.get(name) == now and all(f.exists() for f in makes):
            print(f"{name:8s} as it was", flush=True)
        elif a.list:
            print(f"{name:8s} to do: {what}", flush=True)
        else:
            t, log = time.monotonic(), p.ws / p.tag / f"{name}.log"
            before = {f: f.stat().st_mtime_ns if f.exists() else 0 for f in makes}
            # A browser can lose the graphics card when this Mac is short of memory. The steps on the page begin from files, so they can begin anew.
            for left in range(1 if name in ON_THE_PAGE else 0, -1, -1):
                code, broke = 0, False
                if callable(run):
                    run(p)
                else:
                    with log.open("w") as out:
                        code = sp.run([sys.executable, str(ROOT / "thrum_pipeline/sculpt/joint/turn.py"), "--gb", str(gb), "--name", f"{p.id} {name}", *(["--first"] if a.first else []), "--", *run], cwd=ROOT, stdout=out, stderr=sp.STDOUT, env={**os.environ, "THRUM_OFFLINE": "1", "THRUM_PATIENCE": "3"}).returncode
                    broke = code != 0 and "Traceback (most recent call last)" in log.read_text(errors="replace")  # one that only finds fault with its result ends with a code as well
                if not broke and all(f.exists() and f.stat().st_mtime_ns > before[f] for f in makes):
                    break
                if not left:
                    raise SystemExit(f"{name} did not come out, see {log}:\n" + "\n".join(log.read_text().splitlines()[-12:] if log.is_file() else []))
                print(f"{name:8s} broke off, once more: {(log.read_text().splitlines() or [''])[-1][:160] if log.is_file() else ''}", flush=True)
            if code:  # made, but it says itself that something is not good
                wrong.append(f"{name}: " + " ".join(log.read_text().splitlines()[-2:]))
            done[name] = stamp(reads)
            for earlier, _, read, *_ in made[: names.index(name)]:  # a file that was worked on further is no reason to make it from the start
                if earlier in done and set(read) & set(makes):
                    done[earlier] = stamp(read)
            if name in ON_EACH_OTHER:
                done = {k: v for k, v in done.items() if k not in ON_EACH_OTHER[ON_EACH_OTHER.index(name) + 1 :]}
            book.write_text(json.dumps(done, indent=1))
            print(f"{name:8s} made in {(time.monotonic() - t) / 60:.1f} min{', with a remark' if code else ''}", flush=True)
        if name == a.stop:
            break
    for w in wrong:
        print("remark:", w)
    if not a.list:
        print(f"http://127.0.0.1:5173/lab/playground.html?c={p.id}")


if __name__ == "__main__":
    main()
