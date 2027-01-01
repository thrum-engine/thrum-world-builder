"""Hair for a published character: brows, lashes, down and scalp hair, measured from the portrait it was designed from.

    python -m thrum_pipeline.sculpt.joint.hair ciara-v7

It finds the person's pictures under workspace/studies/pictures/<person>/ (see `pictures_of`), or takes others: --portrait, --also.
One portrait from the front is enough. With the ten views of a turnaround (head/hair_<view>.png) the volume of the hair and the run of its locks
are measured from every side instead of guessed. Portraits are head and shoulders, clothed. Reads
web/public/actors/<id>/character.glb, writes web/public/lab/hair/<id>/. Needs no graphics card and about two minutes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import zlib
from pathlib import Path

import numpy as np

from ...contract import ROOT
from . import hair_face, hair_optics, hair_round, hair_scalp
from .hair_head import Head, Portrait

OUT = ROOT / "web" / "public" / "lab" / "hair"
PICTURES = ROOT / "workspace" / "studies" / "pictures"
FORM = 3  # count up when the arrays change, here and in web/lab/hair.js, which refuses files of any other form


class Pack:
    """Named arrays in one zipped file, with a JSON index. web/lab/hair/unpack.js opens it.

    `step` stores a number as so many whole steps, which is where most of the saving comes from: name the smallest difference anyone could see.
    Each column is written by itself, as differences from the row before where that is smaller, low bytes first and then high ones."""

    def __init__(self) -> None:
        self.parts, self.index, self.size = [], {}, 0

    def add(self, name: str, a: np.ndarray, kind: str, step: float = 0) -> None:
        a = np.asarray(a)
        shape = list(a.shape)
        if step:
            q = np.rint(a / step).astype(np.int64)
        elif kind[0] == "f":  # the bits as they are
            q = a.astype("<" + kind).view("<u" + kind[1]).astype(np.int64)
        else:
            q = a.astype(np.int64)
        q = q.reshape(-1, shape[-1] if len(shape) > 1 else 1).T
        tries = []
        for delta in (False, True):
            z = np.diff(q, axis=1, prepend=0) if delta else q
            signed = bool(z.min(initial=0) < 0)
            z = np.where(z < 0, -2 * z - 1, 2 * z) if signed else z
            planes = max(1, (int(z.max(initial=0)).bit_length() + 7) // 8)
            raw = b"".join((z >> 8 * k & 255).astype(np.uint8).tobytes() for k in range(planes))
            tries.append((len(zlib.compress(raw, 6)), delta, signed, planes, raw))
        _, delta, signed, planes, raw = min(tries, key=lambda t: t[0])
        self.index[name] = {"at": self.size, "type": kind, "shape": shape, "planes": planes} | ({"step": step} if step else {}) | ({"delta": 1} if delta else {}) | ({"signed": 1} if signed else {})
        self.parts.append(raw)
        self.size += len(raw)

    def write(self, folder: Path, about: dict, stem: str = "hair") -> int:
        folder.mkdir(parents=True, exist_ok=True)
        data = gzip.compress(b"".join(self.parts), 9, mtime=0)
        index = json.dumps({**about, "version": FORM, "bytes": len(data), "arrays": self.index}, indent=1, default=float).encode()
        # Whole under other names first, so that a page that opens now never reads half a file.
        for name, content in ((f"{stem}.bin", data), (f"{stem}.json", index)):
            (folder / f"{name}.new").write_bytes(content)
        for name in (f"{stem}.bin", f"{stem}.json"):
            os.replace(folder / f"{name}.new", folder / name)
        return len(data)


def person_of(character: str) -> str:
    """A later sculpt of the same person is published as `ciara-v7`."""
    return re.sub(r"-v\d+$", "", character)


def pictures_of(character: str) -> dict:
    """The person's pictures with hair: the portrait, others of the front half that show more of it, and the folder with views from all round."""
    person = person_of(character)
    home = PICTURES / person
    first = lambda *names: next((home / n for n in names if (home / n).is_file()), None)
    portrait = first("master/head.png", f"{person}_hair_front_s1.png", f"{person}_hair_front.png")
    if not portrait:
        raise FileNotFoundError(f"No portrait of {person} with hair in {home}: master/head.png or {person}_hair_front_s1.png")
    round_ = hair_round.views_of(home, person)
    round_ = round_ if len([n for n in round_ if n != "front"]) >= hair_round.ENOUGH else {}
    also = [first("master/dressed_full.png")] if first("master/dressed_full.png") else [] if round_ else [first(f"{person}_hair_left45.png"), first(f"{person}_hair_right45.png")]
    return {"portrait": portrait, "also": [p for p in also if p], "round_": round_, "close": [p for p in [first("master/second/face.png")] if p]}


def who_is(character: str) -> dict:
    """Age and frame from the character's own design sheet, or from who.json beside the pictures if they were cut from the studio's sheets."""
    person = person_of(character)
    if (PICTURES / person / "who.json").is_file():
        return {"age": 35.0, "frame": "female", "hair_colour": "", "hair_style": "", **json.loads((PICTURES / person / "who.json").read_text())}
    for name in (f"cohort_{person}", person):
        path = ROOT / "workspace" / "playground" / name / "project.json"
        if path.is_file():
            dna = json.loads(path.read_text())["dna"]
            return {"age": float(dna.get("age") or 35), "frame": dna.get("frame") or "female", "hair_colour": dna.get("hair_color", ""), "hair_style": dna.get("hair_style", "")}
    raise FileNotFoundError(f"No design sheet for {character}")


def add_short(pack: Pack, head: Head, batches: list[hair_face.Short]) -> list[dict]:
    """Roots as one corner of a triangle and how far off the other two are; the frame the same, seen from the root. Of down only the root and
    the way it lies are kept: length, rise and width are chance, and the page can draw those itself."""
    listing, at = [], 0
    corners = lambda t: np.c_[t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]].astype(np.int64)
    for s in batches:
        listing.append({"kind": s.kind, "first": at, "count": len(s)})
        at += len(s)
        c = head.glb_of[s.corner].astype(np.int64)
        k = np.lexsort((s.corner[:, 1], c[:, 0]))
        pack.add(f"{s.kind}.corner", corners(c[k]), "i4")
        pack.add(f"{s.kind}.bary", s.bary[k, 1:], "f4", 1 / 255)
        if s.kind == "down":
            pack.add("down.way", np.arctan2(s.tip[k, 1], s.tip[k, 0]) % (2 * np.pi), "f4", 2 * np.pi / 256)
            listing[-1]["absorbs"] = s.absorbs[0].tolist()
            continue
        pack.add(f"{s.kind}.frame", head.glb_of[s.frame][k].astype(np.int64) - c[k], "i4")
        for n in ("mid", "tip", "tuft"):  # millimetres
            pack.add(f"{s.kind}.{n}", 1e3 * getattr(s, n)[k], "f2", 0.01)
        pack.add(f"{s.kind}.look", np.c_[1e3 * s.radius, s.absorbs][k], "f2", 0.0005)
    return listing


def strands(character: str, batches: list[hair_face.Short]) -> int:
    """Brows, lashes or a beard made by somebody else: workspace/studies/hair/STRANDS.md. The page draws them instead of the ones made here."""
    glb = ROOT / "web" / "public" / "actors" / character / "character.glb"
    pack = Pack()
    listing = add_short(pack, Head(glb), batches)
    return pack.write(OUT / character, {"character": character, "glb_sha256": hashlib.sha256(glb.read_bytes()).hexdigest(), "short": listing}, "face")


def painted_brows(character: str, roots: np.ndarray) -> np.ndarray:
    """Where the brows of the photographs are still painted on the skin the page shows. The skin study's own maps, once a person has some, are free
    of them."""
    return roots[:0] if any((ROOT / "web/public/lab/skin").glob(f"{person_of(character)}*/skin.json")) else roots


def build(character: str, portrait: Path | None = None, also: list[Path] = (), seed: int = 7, round_: dict = {}, folder: str = "") -> dict:
    close = []
    if not portrait:
        portrait, also, round_, close = pictures_of(character).values()
    glb = ROOT / "web" / "public" / "actors" / character / "character.glb"
    cache = ROOT / "workspace" / "studies" / "hair" / person_of(character)  # where faces are in the pictures; the same for every sculpt of a person
    head, who, rng = Head(glb), who_is(character), np.random.default_rng(seed)
    shot = Portrait.of(head, portrait, cache / f"landmarks_{portrait.stem}.npz")
    others = [Portrait.of(head, p, cache / f"landmarks_{p.stem}.npz", turned=True) for p in also]
    near = [hair_scalp.find_hair(head, Portrait.of(head, p, cache / f"landmarks_{p.stem}.npz")) for p in close]  # the face alone, where the hairline is sharpest
    pack, about = Pack(), {"character": character, "glb_sha256": hashlib.sha256(glb.read_bytes()).hexdigest(), "portrait": shot.fit, "also": [o.fit for o in others], "skin": head.bare_skin().round(4).tolist(),
                         "pictures": [os.path.relpath(p, ROOT) for p in (portrait, *also, *round_.values(), *close)]}
    seen = hair_scalp.find_hair(head, shot)
    seen.name = "portrait"
    # The portrait is the front view, and what the character is judged by.
    all_round = hair_round.look_round(head, round_, cache, hair_scalp.find_hair, front=seen) if round_ else {}
    about["round"] = {n: v.shot.fit for n, v in all_round.items()}
    brow, about["brows"] = hair_face.brows(head, shot, who, rng)
    lash, about["lashes"] = hair_face.lashes(head, shot, who, brow.absorbs.mean(0), rng)
    fuzz = hair_face.down(head, who, rng)
    about["short"] = add_short(pack, head, [brow, lash, fuzz])
    arrays, about["scalp"] = hair_scalp.grow(head, seen, others, painted_brows(character, np.einsum("nk,nkc->nc", brow.bary, head.x[brow.corner])), rng, round_=all_round, close=near)
    for name, a in arrays.items():
        pack.add(name, *a)
    about["bytes"] = pack.write(OUT / (folder or character), about)
    return about


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("character")
    p.add_argument("--portrait", type=Path, help="head and shoulders from the front, instead of the pictures found for this person")
    p.add_argument("--also", type=Path, nargs="*", default=[], help="the same person with the face turned to either side")
    p.add_argument("--folder", default="", help="where to put it instead of the character's own folder; web/lab/hair.js reads <character>-try with ?hairtry")
    a = p.parse_args()
    if not (OUT / "optics.bin").is_file():
        hair_optics.write(OUT / "optics.bin")
    about = build(a.character, a.portrait, a.also, folder=a.folder)
    print(json.dumps({k: v for k, v in about.items() if k != "arrays"}, indent=1, default=float))


if __name__ == "__main__":
    main()
