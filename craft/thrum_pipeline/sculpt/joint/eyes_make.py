"""Everything one character's eyes need, in one go: lids, irises, lashes, brows, and the photographs the page shows beside them.

    python -m thrum_pipeline.sculpt.joint.eyes_make ciara-v7

It reads the body published under web/public/actors, finds the build that body came from, and takes the person's pictures from
workspace/studies/pictures/<person>: the resting head from the front (master/second/face.png, or else <person>_neutral.png) and a close-up of
one open eye (<person>_eye_macro_open.png). The person is the name without a version at its end. Run it again whenever the body is published anew; the page
refuses lids that were made for another shape.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from . import brow_skin
from .brow_hairs import make_brows
from .eyelids import IRIS, LIMBUS, ROOT, Portrait, build as build_lids, faults, read_body
from .form import shown
from .hair import strands
from .hair_head import Head
from .irises import HOME, as_cast, build as build_iris, circles
from .lashes import VERSION as LASHES, make_lashes
from .model import Skin

JOINT, PICTURES = ROOT / "workspace/joint", ROOT / "workspace/studies/pictures"
# What the page shows of the head pictures: name there, name of the picture. Same middle and same width as its view of both eyes.
HEADS = {"both": "neutral", "down": "eyes_look_down", "up": "eyes_look_up", "left": "eyes_look_left", "shut": "eyes_closed"}
EYES, ONE = ((0, 2, 10), 112, 58), ((0.6, 1.0, 12), 42, 42)  # middle from between the eyes or from the eyeball, width and height, mm; as VIEWS in web/lab/eyes/page.js


SHARP = 6.0  # pixels to a millimetre from which on the picture she was cast from shows single hairs


def person(name: str) -> str:
    return re.sub(r"-v\d+$", "", name)


def locked(build: Path) -> dict | None:
    """The camera in which the face of this build lies on the picture she was cast with (onto_cast.py), if it was laid there."""
    note = build / "onto_cast.json"
    return json.loads(note.read_text()).get("camera") if note.is_file() else None


def fitted_origin(joint: Path, actor: Path, sha: str) -> tuple[Path, str] | None:
    """Find an export by its exact bytes. A refit changes points at rest."""
    meta = actor / "actor.json"
    if not meta.is_file():
        return None
    active = json.loads(meta.read_text())
    if not active.get("rig", {}).get("thrumJointFit"):
        return None
    if active.get("sha256") != sha:
        raise ValueError(f"{actor.name}: the published rig changed after export")
    matches = []
    for path in joint.glob("*/*/actor/actor.json"):
        here = path.parents[1]
        if not (here / "detail_rest.npy").is_file():
            continue
        model = path.with_name("character.glb")
        try:
            digest = json.loads(path.read_text()).get("sha256")
        except (FileNotFoundError, json.JSONDecodeError):
            # A different build may still be writing its manifest.
            continue
        if not model.is_file() or digest != sha:
            continue
        with model.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == sha:
                matches.append((here.parent, here.name))
    if len(matches) != 1:
        raise ValueError(f"Expected one matching fitted rig for {actor.name}, found {len(matches)}")
    return matches[0]


def origin(name: str) -> tuple[Path, str]:
    """The build whose surface the published body is, recognised by its points. Two builds of one person often differ in the face alone, so of those that look alike the one counts that shares most of them;
    taken for another, a step writes its result into somebody else's folder."""
    actor = ROOT / "web/public/actors" / name
    body = read_body(actor / "character.glb")
    if found := fitted_origin(JOINT, actor, body["sha256"]):
        return found
    p = body["p"].astype(np.float64)
    some, many = p[np.linspace(0, len(p) - 1, 60).astype(int)], p[np.linspace(0, len(p) - 1, 6000).astype(int)]
    alike = []
    for f in JOINT.glob("*/*/detail_rest.npy"):
        rest, out = np.load(shown(f.parent)), f.parent
        if np.median([np.abs(rest - q).max(1).min() for q in some[:12]]) < 1e-5 and np.median([np.abs(rest - q).max(1).min() for q in some]) < 1e-5:  # packing moved a few points beside the lids
            share = float((cKDTree(rest).query(many, distance_upper_bound=1e-4)[0] < 1e-5).mean())
            alike.append((round(share, 2), out.parent.name.startswith(person(name)), name.endswith(f"-{out.name}"), f.stat().st_mtime, out))
    if not alike:
        raise SystemExit(f"none of the builds under {JOINT} is the body published as {name}")
    out = max(alike)[-1]
    return out.parent, out.name


def resting(pictures: Path, who: str) -> Path:
    """The picture to measure lids, lashes and brows in: the sharpest there is of the resting head from the front, looking at the camera."""
    known = pictures / "master/second/face.png", pictures / f"{who}_neutral.png"
    for f in known:
        if f.is_file():
            return f
    raise SystemExit(f"the lids need a picture of the resting head from the front, looking at the camera: {known[-1]}")


def photographs(name: str, rest: np.ndarray, pictures: Path, log=print) -> None:
    skin, about, out, who = Skin(), json.loads((HOME / name / "lids.json").read_text()), HOME / name, person(name)
    centres = np.array([e["centre"] for e in about["eyes"]])

    def cut(image, middle, per_mm, wide, tall, to):
        size = (round(wide * 1120 / 112), round(tall * 1120 / 112)) if wide > 60 else (900, 900)
        M = np.array([[size[0] / wide / per_mm, 0, size[0] / 2 - middle[0] * size[0] / wide / per_mm], [0, size[1] / tall / per_mm, size[1] / 2 - middle[1] * size[1] / tall / per_mm]])
        soft = cv2.GaussianBlur(image, (0, 0), max(0.01, 0.35 * wide * per_mm / size[0]))
        cv2.imwrite(str(out / f"photo-{to}.jpg"), cv2.warpAffine(soft, M, size, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])

    for to, what in HEADS.items():
        f = resting(pictures, who) if what == "neutral" else pictures / f"{who}_{what}.png"
        if f.is_file():
            lens = Portrait(skin, f, rest[: len(skin.index)], log)
            cut(lens.image, lens(centres.mean(0) + np.array(EYES[0]) / 1000) + lens.shift, lens.per_mm, *EYES[1:], to)
    f = pictures / f"{who}_eye_macro_open.png"
    if f.is_file():
        image, e = cv2.imread(str(f), cv2.IMREAD_COLOR)[..., ::-1], about["eyes"][0]
        x, y, r = circles(image)[1]
        per_mm = r / (IRIS * e["size"])
        cut(image, (x + (ONE[0][0] - LIMBUS * e["size"] * e["gaze"][0]) * per_mm, y - (ONE[0][1] - LIMBUS * e["size"] * e["gaze"][1]) * per_mm), per_mm, *ONE[1:], "open")
    f = pictures / f"{who}_eye_macro_profile.png"
    if f.is_file():  # nothing in it to measure its scale by, so it is shown whole
        cv2.imwrite(str(out / "photo-side.jpg"), cv2.resize(cv2.imread(str(f), cv2.IMREAD_COLOR), (900, 900), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])


class Smaller:
    """The same portrait with fewer pixels to a millimetre. Every lash is followed where it is sharp; what is one hair of a brow and what are three that lie together was learnt at 13."""

    def __init__(self, lens: Portrait, per_mm: float):
        self.lens, self.k = lens, min(1.0, per_mm / lens.per_mm)
        self.image = lens.image if self.k == 1 else cv2.resize(lens.image, None, fx=self.k, fy=self.k, interpolation=cv2.INTER_AREA)
        self.per_mm, self.shift, self.eye = lens.per_mm * self.k, lens.shift * self.k, lens.eye

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.lens(x) * self.k


def hairs(name: str, lens, eyes, close: Path, log=print) -> None:
    """Lashes and brows as strands for the hair study's page, and beside the lids the place on them where each lash stands."""
    head = Head(ROOT / f"web/public/actors/{name}/character.glb")
    lash, places, seen = make_lashes(name, lens, eyes, head, close, log=log)
    brow, brows, (stain, box) = make_brows(Smaller(lens, 13.3), eyes, head, log=log)
    brows["lie"] = brow_skin.outlines(stain, box)
    size = strands(name, [brow, lash])
    cv2.imwrite(str(HOME / name / "brows.png"), np.rint(255 * np.sqrt(np.clip(stain, 0, 1))).astype(np.uint8)[..., ::-1])
    (HOME / name / "lashes.json").write_text(json.dumps({"version": LASHES, "count": len(places), "places": places, "measured": seen, "brows": brows, "stain": [round(v, 6) for v in box], "picture": hashlib.sha256((HOME / name / "brows.png").read_bytes()).hexdigest()[:12]} | ({"stain_depth": [2.0, 2.0, 2.0]} if brows.get("own_strokes") else {}), separators=(",", ":")))
    log(f"[eyes] {len(lash)} lashes and {len(brow)} hairs of the brows, {size / 1024:.0f} kB")
    brow_skin.cleaned(name, log)


def make(name: str, pictures: Path | None = None, photos: bool = False, log=print) -> list[str]:
    """Writes everything and returns what is wrong with it: nothing, if all is well."""
    who = person(name)
    pictures = pictures or PICTURES / who
    ws, tag = origin(name)
    log(f"[eyes] {name} was published from {ws.name}/{tag}")
    portrait, close = resting(pictures, who), pictures / f"{who}_eye_macro_open.png"
    log(f"[eyes] measured in {portrait}")
    # A shaved head that is drawn again, larger, is not quite her any more: her eyes came out 0.7 mm less open, her brows narrower and more orange, her lashes fewer and paler. As she was
    # cast she has her own.
    cast = pictures / f"{who}_cast.png"
    own = Portrait(Skin(), cast, np.load(shown(ws / tag)).astype(np.float64)[: len(Skin().index)], log) if cast.is_file() else None
    if own and own.per_mm < SHARP:
        log(f"[eyes] {cast.name} has {own.per_mm:.1f} pixels to a millimetre, too few for single hairs: lids, brows and lashes are read off {portrait.name}")
        own = None
    camera = locked(ws / tag) if own else None
    if camera:  # the face itself lies on that picture: then so do the corners of her eyes, her lids and their folds
        own = None
        log(f"[eyes] the face was laid onto {cast.name}, so everything is read there")
        lens, eyes = build_lids(ws, tag, name, cast, log, pictures / f"{who}_eyes_closed.png", camera=camera)
    else:
        lens, eyes = build_lids(ws, tag, name, portrait, log, pictures / f"{who}_eyes_closed.png", own)
    if close.is_file():
        build_iris(name, close, lens, [eye for eye, _ in eyes], log=log)
    elif not (HOME / name / "iris.json").is_file():
        raise SystemExit(f"the irises need a close-up of one open eye: {close}")
    if cast.is_file():
        as_cast(name, cast, log, getattr(own or lens, "pupil", None) if own or camera else None)
    hairs(name, own or lens, eyes, close, log)
    if photos or not (HOME / name / "photo-both.jpg").is_file():
        photographs(name, np.load(shown(ws / tag)).astype(np.float64), pictures, log)
    return [f"{name}, {e['side']} eye: {f}" for e in json.loads((HOME / name / "lids.json").read_text())["eyes"] for f in faults(e["report"])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", help="folder of the published character under web/public/actors")
    ap.add_argument("--pictures", type=Path, help="folder with this person's pictures, if not workspace/studies/pictures/<person>")
    ap.add_argument("--photographs", action="store_true", help="cut the pictures beside the page's views anew, also if they are there already")
    a = ap.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    wrong = make(a.name, a.pictures, a.photographs)
    if wrong:
        raise SystemExit("The lids were written, but they are not good enough:\n  " + "\n  ".join(wrong))
