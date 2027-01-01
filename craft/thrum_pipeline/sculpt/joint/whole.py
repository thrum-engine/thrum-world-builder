"""Whole portraits beside the page, as one looks at a person, and which part gives the page away.

    python -m thrum_pipeline.sculpt.joint.whole <id> <photograph> ... [--light Photograph] [--out folder] [--parts eyes,brows,nose,mouth,skin,face,hair]

Every area can be close to its picture (close_ups.py) and the head still look made, because one part that is a little off is what one sees first. So this draws the page through the camera of each
photograph of targets.json and writes

    <photograph>.png          the photograph and the page, side by side, 1600 pixels high
    whole.jpg                 all of them small, at the size one sees a person across a table
    swapped_<photograph>.jpg  a row for every part: the photograph, the photograph with that part of ours, ours with that part of the photograph, ours

and prints how light and how coloured every place of the face is against the photograph. The part to mend is the one that makes the photograph look made, and ours look real once it is hers.
A picture that shows a shaved head tells nothing about brows, lashes and irises: they come out a little different each time a head is drawn again.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import finished
from .page import opened

OUT = Path(__file__).resolve().parents[3] / "workspace/studies/whole"
WEB = Path(__file__).resolve().parents[3] / "web/public"
HIGH = 1600
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
PART = {  # points of the face mesh round each piece of a part, and how much of its own size it takes along to every side
    "eyes": ([[33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7], [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]], 0.42),
    "brows": ([[70, 63, 105, 66, 107, 55, 65, 52, 53, 46], [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]], 0.12),
    "nose": ([[6, 122, 196, 236, 198, 209, 49, 48, 64, 98, 2, 327, 294, 278, 279, 429, 420, 456, 419, 351]], 0.06),
    "mouth": ([[61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]], 0.10),
}
PLACES = {"forehead": [9, 151, 10], "bridge": [197, 195, 5], "nose side R": [198, 236, 131], "nose side L": [420, 456, 360], "nose wing R": [219, 48, 115], "nose wing L": [439, 278, 344], "lid R": [27, 28, 29], "lid L": [257, 258, 259],
          "inner eye R": [193, 122, 245], "inner eye L": [417, 351, 465], "cheek R": [50, 205, 101, 36], "cheek L": [280, 425, 330, 266], "upper lip": [37, 0, 267, 39, 269], "lower lip": [17, 84, 314, 181, 405], "chin": [199, 175, 200]}


def mask(points: np.ndarray, part: str, size: tuple[int, int]) -> np.ndarray:
    """Where a part of the face is, 0 to 1 with a soft edge. `skin` is the face without eyes, brows, nose and mouth, `hair` all that is no face."""
    out = np.zeros(size, np.float32)
    if part in PART:
        rings, more = PART[part]
        for ring in rings:
            q = points[ring]
            middle = q.mean(0)
            wide = np.ptp(q, axis=0).max()
            hull = cv2.convexHull((q + (q - middle) / np.maximum(np.linalg.norm(q - middle, axis=1, keepdims=True), 1e-6) * more * wide).astype(np.float32))
            cv2.fillConvexPoly(out, np.rint(hull).astype(np.int32), 1.0)
    else:
        cv2.fillPoly(out, [np.rint(points[OVAL]).astype(np.int32)], 1.0)
        if part == "skin":
            for other in PART:
                out = np.minimum(out, 1 - (mask(points, other, size) > 0.5))
        if part == "hair":
            out = 1 - out
    soft = max(1.0, 0.012 * np.linalg.norm(points[10] - points[152]))
    return cv2.GaussianBlur(out, (0, 0), soft)


def moved(source: np.ndarray, at: np.ndarray, to: np.ndarray, part: str) -> np.ndarray:
    """`source` laid so that its part lies where the other picture has it, turned and scaled but not bent."""
    ids = sorted({i for ring in PART[part][0] for i in ring}) if part in PART else OVAL
    M = cv2.estimateAffinePartial2D(at[ids].astype(np.float32), to[ids].astype(np.float32), method=cv2.LMEDS)[0]
    return source if M is None else cv2.warpAffine(source, M, source.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def swapped(into: np.ndarray, at: np.ndarray, source: np.ndarray, where: np.ndarray, part: str) -> np.ndarray:
    """A picture with one part from another. Both points are [478, 2] pixels."""
    w = mask(at, part, into.shape[:2])
    if part in ("face", "skin", "hair"):  # the two were drawn through one camera: only what both have there can change places
        w = np.minimum(w, mask(where, part, into.shape[:2]))
        lay = source
    else:
        lay = moved(source, where, at, part)
    return np.clip(np.rint(into * (1 - w[..., None]) + lay * w[..., None]), 0, 255).astype(np.uint8)


def tones(rgb: np.ndarray, at: np.ndarray) -> dict[str, np.ndarray]:
    """L a b of places of the face, each the middle value of a small square."""
    d = np.linalg.norm(at[10] - at[152]) / 1.6
    lab, r = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), max(0.5, 0.008 * d)).astype(np.float32) / 255, cv2.COLOR_RGB2LAB), max(2, int(0.018 * d))
    square = lambda x, y: np.median(lab[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1].reshape(-1, 3), 0)
    return {n: np.mean([square(int(at[i][0]), int(at[i][1])) for i in ids], 0) for n, ids in PLACES.items()}


def portraits(who: str, names: list[str], light: str = "Photograph", more: str = "", high: int = HIGH) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The photograph and the page through its camera."""
    get = """high=>{const q=beside.pair(high);return [q.photo,q.ours].map(s=>{const c=document.createElement('canvas');c.width=q.w;c.height=q.high;c.getContext('2d').drawImage(s,0,0);return c.toDataURL('image/png').split(',')[1]})}"""
    there = "window.beside&&[...beside.features.list.values()].every(f=>f.state!=='loading')&&!!beside.stage.others?.hair"
    out = {}
    with opened(f"/lab/beside.html?c={who}&photo={names[0]}&light={light}&only=skin,eyes,hair,clothing&high=1400&times=8&keep=1{more}", there, (1500, 1000), 300) as page:
        page.wait_for_timeout(2500)
        page.evaluate("()=>{beside.hold(true);const e=beside.stage.others?.eyes;if(e)e.still=true}")
        for name in names:
            page.evaluate("async ([n,light])=>{await beside.show(n,{light});await beside.stage.light.ready;for(let i=0;i<20;i++)beside.tick(1/60)}", [name, light])
            out[name] = tuple(np.asarray(Image.open(io.BytesIO(base64.b64decode(v))).convert("RGB")) for v in page.evaluate(get, high))
    return out


def beside(pictures: list[np.ndarray], wide: int, down: float = 0.72) -> Image.Image:
    small = [Image.fromarray(p[: int(down * len(p))]) for p in pictures]
    small = [p.resize((wide, round(wide * p.height / p.width)), Image.LANCZOS) for p in small]
    out = Image.new("RGB", (wide * len(small), small[0].height), "white")
    for i, p in enumerate(small):
        out.paste(p, (i * wide, 0))
    return out


def below(rows: list[Image.Image]) -> Image.Image:
    out, y = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white"), 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("who")
    ap.add_argument("photographs", nargs="*", help="names in targets.json; without any, all that show hair")
    ap.add_argument("--light", default="Photograph")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--parts", default="eyes,brows,nose,mouth,skin,hair")
    ap.add_argument("--more", default="", help="added to the page's address, for example &hairtry")
    a = ap.parse_args()
    names = a.photographs or [n for n in json.loads((WEB / "actors" / a.who / "targets.json").read_text()) if "hair" in n]
    out = a.out or OUT / a.who
    out.mkdir(parents=True, exist_ok=True)
    from .skin import _faces

    find, rows = _faces()[1], []
    for name, (photo, ours) in portraits(a.who, names, a.light, a.more).items():
        Image.fromarray(np.hstack([photo, ours])).save(out / f"{name}.png", compress_level=3)
        rows.append(beside([photo, ours], 700))
        p, q = finished.points(photo, find), finished.points(ours, find)
        if p is None or q is None:
            print(f"{name}: no face was found in {'the photograph' if p is None else 'ours'}, so nothing is compared")
            continue
        p, q = p[:, :2], q[:, :2]
        A, B = tones(photo, p), tones(ours, q)
        print(f"{name}, ours against the photograph, L a b: " + "; ".join(f"{n} {' '.join(f'{v:+.1f}' for v in B[n] - A[n])}" for n in PLACES), flush=True)
        below([beside([photo, swapped(photo, p, ours, q, part), swapped(ours, q, photo, p, part), ours], 480) for part in a.parts.split(",") if part]).save(out / f"swapped_{name}.jpg", quality=90)
    below(rows).save(out / "whole.jpg", quality=91)
    print(out)


if __name__ == "__main__":
    main()
