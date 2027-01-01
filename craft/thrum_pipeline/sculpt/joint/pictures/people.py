"""The words that describe a person, in one file for all tools: <pictures>/<person>/words.json.

    people draft <person> <workspace> [--from cohort_<person>]     a first version from the Playground's description of them. <workspace>: the folder in workspace/joint that holds
                                                                   their ten views and their fitted body. Read it over before anything is paid for
    people show <person>                                           what the tools make of it
    people done <person>                                           all pictures are there: from now on `draft` ends with 1, so that a list of commands stops there and asks for nothing twice

What is named gets drawn. So: say only what can really be seen on that part of the body, say it once, and never mention what should not be there ("no freckles" makes freckles).
Words that were found for somebody by trying, picture by picture, stand under `own` in the same file, tool by tool. They go before those that follow from the description.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from collections.abc import Iterator, Mapping

from . import PICTURES, PLAYGROUND

KEEP_AWAY = re.compile(r"sanaa|lev$|holdout")  # kept back for the final test

ABOUT = {
    "ws": "folder in workspace/joint with this person's ten views and fitted body", "home": "folder in workspace/playground with the record these words come from", "who": "age, origin, woman or man. Goes into every picture, also of a hand: nothing about hair or build",
    "skin": "colour of the skin in a few words", "face": "form of the face, one line", "eyes": "colour of the irises", "brow": "brows, lashes and eyes in one line", "hair": "the hair as it is worn", "strands": "how the colour changes from strand to strand",
    "marks": "what lies on the skin of the FACE from the front, with its number and size, or empty. It is drawn as it is said", "freckled": "true: hundreds of freckles, treated one by one. false: only marks over 0.45 mm are carried from picture to picture",
    "arms": "what lies on the skin of the arms: marks and hair", "hairy": "true: so much hair on the arms that single hairs show in a close-up. They are taken out of the pictures, because the body grows its own",
    "surface": "what a close lens sees of a face of this age", "grain": "the same for arms and legs; name nothing of the face", "veins": "one sentence about the veins on hands and arms",
    "teeth": "one sentence about the teeth", "voice": "accent and voice, for the films", "build": "the build in a few words, only for pictures of a whole, clothed body",
}


def surface(age: int) -> str:
    if age < 30:
        return "Fine pores, larger on the nose and the inner cheeks, fine pale down, the fine criss-cross grain of young skin"
    if age < 45:
        return "Visible pores on the nose and the inner cheeks, fine down, the fine criss-cross grain of real skin, first fine lines beside the eyes"
    if age < 62:
        return "Large pores on the nose and the cheeks, the coarser criss-cross grain of skin that has seen fifty summers, fine lines beside the eyes and across the forehead"
    return "Fine, soft creases beside the eyes, around the mouth and across the forehead, visible pores on the nose, the thin, finely crumpled grain of old skin"


def grain(age: int) -> str:
    """The same for arms: nothing of the face may be named here, or it gets drawn on the arm."""
    if age < 30:
        return "Tiny pores, the finest skin lines, very fine, short, pale down"
    return "Visible pores, the criss-cross grain of real skin, fine hairs lying one way" if age < 62 else "Visible pores, the thin, finely crumpled grain of old skin, soft, loose folds at the elbow"


def veins(age: int, build: str) -> str:
    if re.search(r"heavy|massive|broad", build):
        return ". A broad, thick, fleshy hand and arm; the veins hardly show"
    return ". Smooth young skin: no raised veins, no standing cords" if age < 45 else ". Under the thin skin a few soft, flat veins show faintly, none of them standing out"


def teeth(age: int) -> str:
    if age < 40:
        return "Natural, unwhitened young adult teeth with small everyday irregularities"
    return "Natural, unwhitened middle-aged teeth with light wear on the biting edges" if age < 62 else "Natural, unwhitened old teeth, a little darker, with worn biting edges"


def draft(person: str, ws: str, home: str) -> None:
    if KEEP_AWAY.search(person) or KEEP_AWAY.search(home):
        raise SystemExit(f"{person} is kept back for the final test")
    f = PICTURES / person / "words.json"
    old = json.loads(f.read_text()) if f.exists() else {}
    if old.get("done") or (not old and (PICTURES / person / "head/index.json").exists()):
        raise SystemExit(f"{person} has pictures already: nothing of part B is needed")
    if old:  # the list is run again: go on if somebody has read the words over, else stop
        if not old.get("read_over"):
            raise SystemExit(f"read {f} over first, then set read_over to true in it")
        print(f"{person}: the words are there and have been read over")
        return
    d = json.loads((PLAYGROUND / home / "project.json").read_text())["dna"]
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"about": ABOUT, "read_over": False, "from": f"{home}: {d['gender_presentation']}; skin{d['ancestry_complexion'].partition(' skin')[2]}", "ws": ws, "home": home, **described(d)}, indent=1, ensure_ascii=False))
    print(f"{f}\nRead it over, above all `marks` and `arms` (only what is on that part of the body), then set read_over to true.")


ON_THE_FACE, ON_THE_ARMS = (re.compile(rf"\b({w})") for w in ("face|cheek|nose|brow|jaw|chin|lip|mouth|forehead|temple|eye|ear", "arm|forearm|elbow|wrist|hand|finger|shoulder"))
ELSEWHERE = re.compile(r"\b(neck|throat|collarbone|chest|torso|abdomen|belly|flank|waist|hip|thigh|knee|shin|calf|ankle|foot|feet|leg)")


def lies(marks: str, there: re.Pattern) -> str:
    """The marks, if they lie on that part of the body, or if nobody said where they lie."""
    return marks if there.search(marks) or not any(p.search(marks) for p in (ON_THE_FACE, ON_THE_ARMS, ELSEWHERE)) else ""


def described(d: dict) -> dict:
    """The Playground's description, sorted into the fields that the tools need."""
    woman, age = d["frame"] == "female", int(re.search(r"\d+", str(d["age"]))[0])
    origin = re.search(r"\d+-year-old ((?:[A-Z][\w-]+ ?)+)", d["gender_presentation"])
    origin = origin[1].strip() + " " if origin else ""
    skin = re.sub(r"\b(human|elderly|mature)\b ?", "", d["ancestry_complexion"].partition(" skin")[0]).strip() + " skin"
    eyes = re.search(r"((?:pale|dark|deep|light|clear|bright|warm) )*(steel-blue|blue|green|brown|hazel|grey|gray|amber|black)", d["eyes"])
    eyes = eyes[0] if eyes else d["eyes"]
    colour, marks, build = d.get("hair_color") or "", d.get("distinctive_marks") or "", d.get("build") or ""
    return {"woman": woman, "age": age, "who": f"a {age}-year-old {origin}{'woman' if woman else 'man'}", "skin": skin, "face": f"{d['face_structure']}, {d['nose_lips']}", "eyes": eyes, "brow": f"{colour} brows, short lashes and {eyes} eyes",
            "hair": ", ".join(t for t in (colour if "hair" in colour else f"{colour} hair", d.get("hair_style")) if t), "strands": "The colour changes a little from strand to strand, with a soft, broken shine", "marks": lies(marks, ON_THE_FACE),
            "freckled": bool(re.search(r"freckle", d["ancestry_complexion"] + marks)), "arms": lies(marks, ON_THE_ARMS), "hairy": not woman, "surface": surface(age), "grain": grain(age), "veins": veins(age, build), "teeth": teeth(age),
            "voice": f"{f'a light {origin}accent and ' if origin else ''}a calm, warm voice", "build": build}


# ---- what the tools ask for
def said(person: str) -> dict:
    f = PICTURES / person / "words.json"
    if not f.is_file():
        raise SystemExit(f"there are no words for {person} yet: people draft {person} <workspace> writes {f}")
    return json.loads(f.read_text())


def everybody() -> list[str]:
    return [f.parent.name for f in sorted(PICTURES.glob("*/words.json"))]


def workspace(person: str) -> str:
    """The folder in workspace/joint that holds a person's views and body."""
    return said(person)["ws"]


def she(person: str) -> bool:
    return bool(said(person)["woman"])


def freckled(person: str) -> bool:
    return bool(said(person).get("freckled"))


def master(person: str) -> dict | None:
    """A full-length picture that everything finer was drawn over, if there is one: `file`, `size` and `px_per_mm`. Without one the front picture with hair takes its place."""
    return said(person).get("master")


def own(person: str, tool: str) -> dict:
    return said(person).get("own", {}).get(tool, {})


class Words(Mapping):
    """What a tool says about each person. Read from their file every time, so that nobody has to be known beforehand."""

    def __init__(self, tool: str) -> None:
        self.tool = tool

    def __getitem__(self, person: str) -> dict:
        mine = own(person, self.tool)
        out = globals()[f"_{self.tool}"](person, said(person))
        for k, v in mine.items():
            out[k] = {**out.get(k, {}), **v} if isinstance(v, dict) else v
        return out

    def __iter__(self) -> Iterator[str]:
        return iter(everybody())

    def __len__(self) -> int:
        return len(everybody())


_her = lambda r: "her" if r["woman"] else "his"
_shaved = lambda r: "" if r["woman"] else "freshly shaved and smooth on the cheeks, the chin and the throat, "
_and = lambda t, before=", with ": f"{before}{t}" if t else ""
_low = lambda t: t[:1].lower() + t[1:]


def _sharpen(p: str, r: dict) -> dict:
    return dict(who=f"{r['who']}, {r['skin']}", skin=r["skin"], brow=r["brow"], s=_her(r), veins=r["veins"])


def _hair(p: str, r: dict) -> dict:
    return dict(who=f"{r['who']}, {r['skin']}", hair=r["hair"], strands=r["strands"])


def _ask(p: str, r: dict) -> dict:
    return dict(who=f"{r['who']} with {r['skin']}", they="She" if r["woman"] else "He", their=_her(r), iris=f"{r['eyes']} irises", marks=r["marks"] or "the fine lines of the face", hands=f"the hands of {r['who']}", brow=r["brow"].split(" brows")[0], hair=r["hair"],
                teeth=r.get("teeth") or teeth(r["age"]), voice=f"{r['who']} with {r.get('voice') or 'a calm, warm voice'}", build=r.get("build", ""), cheek=r["marks"] or "softly darker and lighter patches", changes={})


def _flat(p: str, r: dict) -> dict:
    return dict(who=f"{r['who']} with {r['skin']}", marks=r["marks"] or "small, flat and soft-edged", kind="freckle" if r.get("freckled") else "mark", skin=f"The skin is dry and matte, {r['skin']}. {r['surface']}")


def _polar(p: str, r: dict) -> dict:
    """`skin`: the face from the front. `plain`: for the turned views, without any marks, because those are carried over from the front. `colours`: what the crossed filters bring out."""
    bare, named = f"{_her(r).capitalize()} skin is bare and without make-up, {_shaved(r)}{r['skin']}", "the freckles" if r.get("freckled") else "the marks"
    return dict(skin=f"{bare}{_and(r['marks'])}. {r['surface']}, single hairs in the brows, short lashes, single strands of hair",
                plain=f"{bare}, plain and even, dry and matte. Seen this close it has {_low(r['surface'])}, single hairs in the brows, short lashes; the scalp is shaved quite smooth, as bare as the forehead",
                colours=f"{named} and the colours", colours_plain="the colours", every="Every mark, pore and line lies")


def _second(p: str, r: dict) -> dict:
    """The words for the second pass. They say how fine the skin is seen, and that every mark is the one of <Picture 1>; no mark is described, because what is described gets drawn, whether the picture
    has it or not. Words like "flecked", "specks" and "criss-cross grain" gave Ciara's cheeks hundreds of freckles that no portrait of hers shows."""
    from .sharpen import FROM
    who, kind = f"{r['who'].partition('-year-old')[0]}-year-old {'woman' if r['woman'] else 'man'}", "freckles" if r.get("freckled") else "marks and lines"
    skin = (f"{r['skin']}, matte, bare and without make-up, with {'fine natural' if r['age'] < 40 else 'natural'} pores. Exactly the {{kind}} of <Picture 1> are there, each in its place, as large, as soft and as pale as in <Picture 1>, "
            "and between them the skin is as clear and as even in colour as in <Picture 1>")
    face = dict(who=who, skin=skin.format(kind=kind), size="tall", real=f"Single hairs in the brows and the lashes, the fibres of the {r['eyes'].split(' ')[-1]} irises, the moist edge of the lids, fine lines in the lips, single strands of hair")
    out = {"face": dict(face, thing="face", what="the face of {who}, seen straight from the front"),
           "neck": dict(who=who, skin=face["skin"], size="square", thing="neck", what="the neck of {who}, down to the round neckline of a plain grey cotton top", real="Fine lines across the neck, the hollow between the collarbones, the knit and the seam of the cotton, single strands of hair")}
    for view in ("front_west", "front_east", "west", "east"):
        out[f"face_{view}"] = dict(face, thing="head", what=f"the face, ear and neck of {{who}}, seen {FROM[view].format(left=f'{_her(r)} left side', right=f'{_her(r)} right side')}")
    cloth = ". Everything beside the arm is one plain, smooth, heather-grey cotton cloth, exactly where <Picture 1> is grey"
    for part in ("upper_arm", "forearm"):
        for side in ("left", "right"):
            for view, seen in (("front", "seen from the front"), ("back", "seen from behind")):
                out[f"{part}_{side}_{view}"] = dict(file=f"{p}/sharp/start/{side}_{part}_{view}.png", thing=part.replace("_", " "), who=who, skin=skin.format(kind=kind.replace("lines", "hairs")), size="square",
                                                    what=f"the bare {side} {part.replace('_', ' ')} of {{who}}, {seen}, cut out in front of a plain white background{cloth if part == 'upper_arm' else ''}", real="The soft folds of the skin, the fine hairs against the light background")
    return out


def _whole(p: str, r: dict) -> dict:
    """The whole figure, dressed."""
    return dict(woman=bool(r["woman"]), who=r["who"], they="She" if r["woman"] else "He", their=_her(r), build=_and(r.get("build"), ", ") + ("," if r.get("build") else ""), eyes=r["eyes"], hair=r["hair"], skin=f"{r['skin']}{_and(r['marks'])}")


def _inner(p: str, r: dict) -> dict:
    """The inner sides of the lower legs, which nobody has photographed: skin like that of the arms."""
    return dict(who=f"{r['who']} with {r['skin']}", skin=f"The skin is dry and matte, {r['skin']}, a little uneven in colour{_and('{more}' if r['arms'] else '')}. {r.get('grain') or grain(r['age'])}", more=r["arms"])


def main() -> None:
    a = sys.argv[1:]
    if a[0] == "draft":
        draft(a[1], a[2], a[a.index("--from") + 1] if "--from" in a else f"cohort_{a[1]}")
    elif a[0] == "done":
        f = PICTURES / a[1] / "words.json"
        f.write_text(json.dumps({**said(a[1]), "done": True}, indent=1, ensure_ascii=False))
        shutil.rmtree(f.parent / "look", ignore_errors=True)  # the sheets to choose from
        print(f"{a[1]}: done")
    else:
        for tool in ("sharpen", "hair", "ask", "flat", "polar", "second", "inner"):
            print(f"== {tool}\n{json.dumps(Words(tool)[a[1]], indent=1, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
