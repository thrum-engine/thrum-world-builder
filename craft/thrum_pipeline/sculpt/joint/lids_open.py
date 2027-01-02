"""How far somebody's eyes stand open on the page, beside the picture they were cast with.

    python -m thrum_pipeline.sculpt.joint.lids_open <id> [--check]

The lids are laid along the lines one sees in her pictures. On the page the same lines look more shut: the rim has a thickness, and the roots of the lashes cover some of what is open. 0.3 mm of 9 are
enough to make somebody look tired. So both pictures are read the same way, by the same finder, and what each lid stands too low or too high in the middle is written into `lids_short.json` of the
sculpt, in millimetres, upward positive, and the eyes are made once more: eyes_make.py lays it on. What came out of it goes into `lids_open.json`.

Every iris is 11.7 mm wide, so it is the ruler, and its middle is where both lids are measured from.

Where the head was laid onto that picture (onto_cast.py) both are seen through one camera, and the lids are read at their own edge, pixel by pixel, with the finder that placed them. The points of a face know a
lid to about a millimetre: they drew somebody's upper lids 0.8 mm down over eyes that had stood right, and she looked sleepy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

IRIS = 11.7  # mm
EYES = (  # of the 478 points of a face: the middle of the iris, its two sides, three places of the upper and of the lower lid around the middle
    (468, (469, 471), (158, 159, 160), (144, 145, 153)),
    (473, (474, 476), (385, 386, 387), (373, 374, 380)),
)
NOTE, SEEN = "lids_short.json", "lids_open.json"
ENOUGH = 0.2  # mm: what one cannot see, and a little more than two readings of one picture differ
MOST = 0.8  # mm: more than this is no lash in front of a lid but a mistake


def heights(p: np.ndarray) -> tuple[float, float]:
    """How many millimetres the upper lids stand above the middle of the iris, and the lower ones (below: negative). p: the points of a face, in pixels, downward."""
    out = []
    for middle, sides, upper, lower in EYES:
        mm = IRIS / np.linalg.norm(p[sides[0], :2] - p[sides[1], :2])
        out.append([(p[middle, 1] - p[list(ids), 1].mean()) * mm for ids in (upper, lower)])
    return tuple(float(v) for v in np.mean(out, 0))


def short(photo, page, was: dict | None = None) -> tuple[dict, float]:
    """What the lids have to be moved by, with what they were moved by already, and how far the worse of them is off now. photo, page: the points of a face, or how high both lids stand."""
    off = np.subtract(*(heights(v) if np.ndim(v) == 2 else v for v in (photo, page)))
    now = {k: round(float(np.clip((was or {}).get(k, 0.0) + d, -MOST, MOST)), 2) for k, d in zip(("upper", "lower"), off)}
    return now, float(np.abs(off).max())


def lines(form: dict, camera: dict, size: tuple[int, int]) -> dict:
    """One eye of lids.json in a picture of that size: the two edges of its lids, from pixel to pixel, which way the opening lies, and the circle of the iris."""
    from .eyelids import BALL, IRIS as HALF, LID, LIMBUS, Socket
    from .onto_cast import project

    eye = object.__new__(Socket)
    eye.R, eye.size = BALL * form["size"], form["size"]
    for k in ("A", "F", "U", "ends", "nook", "gaze"):
        setattr(eye, k, np.array(form[k], np.float64))
    centre = np.array(form["centre"], float)
    seen = lambda q: project(q / 1000 + centre, camera, size[0])[0]
    t, out = np.linspace(0.05, 0.95, 91), {}
    for name, thick in (("upper", LID), ("lower", 0.2)):
        d = eye.from_polar(eye.lam(t), np.interp(t, np.linspace(0, 1, len(form[name])), form[name]))
        out[name] = seen(d * (eye.R + eye.height(d) + thick)[:, None])
    iris = seen((eye.gaze * LIMBUS * eye.size)[None])[0]
    per_mm = float(np.linalg.norm(seen(np.array([[-5.0, 0, 0]])) - seen(np.array([[5.0, 0, 0]])))) / 10
    return out | {"iris": np.r_[iris, HALF * eye.size * per_mm], "per_mm": per_mm, "nose": 1 if form["side"] == "right" else -1}


def at_the_edge(photo: np.ndarray, page: np.ndarray, forms: list, camera: dict) -> tuple[list, list]:
    """How far above the lines they were built to the upper and the lower lids stand, mm, in her picture and on the page: read beside the iris, both eyes together."""
    from .eyelids import lid_edge

    out = []
    for im in (photo, page):
        one = {"upper": [], "lower": []}
        for form in forms:
            f = lines(form, camera, im.shape[:2])
            for name in one:
                p = f[name]
                step = np.gradient(p, axis=0)
                into = np.stack([-step[:, 1], step[:, 0]], 1)
                into /= np.linalg.norm(into, axis=1)[:, None]
                into *= np.sign(((f["iris"][:2] - p) * into).sum())
                found, ok = lid_edge(im, p, into, f["per_mm"], f["iris"], np.zeros(len(p)), f["nose"], name == "upper", reach=(-2.4, 2.4))
                near = ok & (np.abs(p[:, 0] - f["iris"][0]) < 0.75 * f["iris"][2])
                one[name].append(found[near] * (-1 if name == "upper" else 1))
        out.append([float(np.median(np.concatenate(one[name]))) for name in ("upper", "lower")])
    return out[0], out[1]


def measured(who: str, name: str, lamp: dict, camera: dict | None = None) -> list:
    """Her picture and the page: the points of the face in each or, seen through one camera, how the lids stand in each."""
    from ...playground.sheets.checks import face
    from .settle_face import WEB, Face

    page = Face(who, None, "targets", 2431 if camera else 2200, name)
    try:
        pair = page.draw(name, lamp, 0.5)
    finally:
        page.close()
    if camera:
        forms = json.loads((WEB / "lab" / "eyes" / who / "lids.json").read_text())["eyes"]
        return list(at_the_edge(*pair, forms, camera))
    seen = [face(im) for im in pair]
    if any(p is None for p in seen):
        raise SystemExit("[lids] no face was found in one of the two pictures")
    return [np.asarray(p["points"]) for p in seen]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character")
    ap.add_argument("--check", action="store_true", help="measure only")
    a = ap.parse_args()
    from .eyes_make import locked, make, origin
    from .settle_face import WEB

    who = a.character
    book = json.loads((WEB / "actors" / who / "targets.json").read_text())
    name = next((k for k in book if k.endswith("_cast")), None)
    ws, tag = origin(who)
    file, said = ws / tag / NOTE, ws / tag / SEEN
    if not name:
        print("[lids] no picture of this person as cast: the lids stay as they were read")
        if not a.check:
            said.write_text("{}")
        return 0
    camera = book[name]["camera"] if locked(ws / tag) else None
    if not camera:
        how = "open {:.1f} mm in the picture, {:.1f} on the page"
    else:
        how = "beside the lines they were built to the lids gape {:+.1f} mm in the picture, {:+.1f} on the page"
    for again in (True, False):
        was = json.loads(file.read_text()) if file.is_file() else {}
        seen = measured(who, name, book[name]["lamp"], camera)
        now, off = short(*seen, was)
        (up, low), (up_, low_) = (heights(p) if np.ndim(p) == 2 else p for p in seen)
        print(f"[lids] {how.format(up - low, up_ - low_)}; upper lid {up - up_:+.2f} mm, lower lid {low - low_:+.2f} mm to go", flush=True)
        if a.check or off <= ENOUGH or not again:
            break
        file.write_text(json.dumps(now, indent=1))
        print(f"[lids] {file.name}: {now}. The eyes are made once more", flush=True)
        for fault in make(who):
            print("[lids] REMARK:", fault, flush=True)
    if not a.check:
        said.write_text(json.dumps({"picture": [round(up, 2), round(low, 2)], "page": [round(up_, 2), round(low_, 2)], "moved": was}, indent=1))
    print("GOOD" if off <= ENOUGH else f"still {off:.2f} mm off, allowed {ENOUGH}")
    return int(off > ENOUGH)


if __name__ == "__main__":
    raise SystemExit(main())
