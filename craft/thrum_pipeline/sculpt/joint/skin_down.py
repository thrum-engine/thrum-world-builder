"""How much fine down lights up the edge of somebody's cheeks, read from the picture they were cast with.

    python -m thrum_pipeline.sculpt.joint.skin_down <id> [--check]

Skin turned away from the eye is seen through a layer of down: hairs a few hundredths of a millimetre thick that are finer than any picture. They scatter light toward the eye, whitish, and the more of it the
more the skin turns away. So the edge of a real cheek is hardly darker than its middle. Without that layer the page was a third too dark over the last three millimetres, and too red, and the whole face looked
as if its outline had been drawn. Nor must it be made up for with pigment (skin_meter.py): a lighter skin there is a pale stripe from any other side.

The page has the layer in its skin shader, beside the hairs that are drawn one by one (down.js). Here its strength is found: the light of picture and page is compared millimetre by millimetre in from the
outline of cheeks and jaw, both sides, and what makes the two run alike goes into skin.json as `down`. The head has to lie on that picture (onto_cast.py), else there is no such outline, and nothing is done.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np

LIGHT = np.float32([0.2126, 0.7152, 0.0722])
IN = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])  # mm in from the outline: nearer than that a pixel shows what lies behind as well
WITHIN = (7.0, 7.5, 8.0)  # mm: here down shows hardly any more, and what is different here is another matter
TRIES = (0.0, 1.0, 2.0, 3.0, 4.5)
ALIKE = 0.008  # so much worse nobody sees, and the less of it the better: every layer before the skin takes something of its look
MOST, ENOUGH = 4.5, 0.06  # natural logarithm of light, in the middle over the places asked


def profile(log: np.ndarray, at: np.ndarray, way: np.ndarray, beyond: np.ndarray, mm: float) -> np.ndarray:
    """The light that many millimetres in from an outline, in the middle over its points, beside the light further in. way: outward, in pixels of length 1; beyond: how far out of `at` this picture has it."""
    s = np.r_[IN, WITHIN]
    q = (at + way * (beyond / mm)[:, None])[:, None] - way[:, None] * (s / mm)[None, :, None] - 0.5
    see = cv2.remap(log.astype(np.float32), q[..., 0].astype(np.float32), q[..., 1].astype(np.float32), cv2.INTER_LINEAR)
    middle = np.median(see, 0)
    return middle[: len(IN)] - middle[len(IN) :].mean(0)


def best(hers: np.ndarray, pages: np.ndarray, tries=TRIES) -> tuple[float, float]:
    """With how much down, the least that does, the page's light runs like hers, and how far the two are off then, in the middle. hers: sides x places; pages: tries x sides x places."""
    fine = np.linspace(tries[0], tries[-1], 141)
    off = np.array([[np.interp(w, tries, pages[:, i, j]) - hers[i, j] for i, j in np.ndindex(hers.shape)] for w in fine])
    mean = np.abs(off).mean(1)
    k = int(np.argmax(mean < mean.min() + ALIKE))
    return float(fine[k]), float(np.median(np.abs(off[k])))


def measured(who: str, tries=TRIES) -> tuple[float, float, np.ndarray, np.ndarray] | None:
    """The strength that fits, how far off the page is with it, and the two curves of light: hers, and the page's for every try."""
    from ..sparse_multires import compute_vertex_normals
    from .eyes_make import locked, origin
    from .face_traced import Front, undone
    from .form import shown
    from .model import Skin
    from .onto_cast import HIGH, JAW, ends, points, rim
    from .settle_face import WEB

    ws, tag = origin(who)
    book = json.loads((WEB / "actors" / who / "targets.json").read_text())
    name = next((k for k in book if k.endswith("_cast")), None)
    if not name or not locked(ws / tag):
        return None
    cam, skin = book[name]["camera"], Skin()
    x = np.load(shown(ws / tag))[: len(skin.index)].astype(np.float64)
    mm = 2000 * cam["metres_away"] * np.tan(np.radians(cam["fov_y_deg"]) / 2) / HIGH
    light = lambda im: np.log(np.maximum(undone(np.rint(im).astype(np.uint8)).astype(np.float32), 2e-3)) @ LIGHT
    page, pages, hers, sides = Front(who, None, "targets", HIGH, name), [], None, []
    try:
        for w in tries:
            page.page.evaluate("w=>{const s=beside.stage.others.skin.uniforms.skinMore.value;s.down=w;s.w=w}", float(w))
            photo, ours = page.draw(name, book[name]["lamp"], 0.8)
            if hers is None:
                photo = np.rint(photo).astype(np.uint8)
                pair, at, way = rim(x, compute_vertex_normals(x, skin.tris), skin.quads, cam, HIGH, points(photo)[list(JAW)], mm)
                beyond, clear = ends(photo, at, way, mm)
                sides = [m for m in ((clear > 0.5) & (way[:, 0] < -0.3), (clear > 0.5) & (way[:, 0] > 0.3)) if m.sum() >= 12]
                if not sides:
                    return None
                hers = np.array([profile(light(photo), at[m], way[m], beyond[m], mm) for m in sides])
            pages.append([profile(light(ours), at[m], way[m], 0 * beyond[m], mm) for m in sides])
    finally:
        page.close()
    pages = np.array(pages)
    return (*best(hers, pages, tries), hers, pages)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("character")
    ap.add_argument("--check", action="store_true", help="measure only")
    a = ap.parse_args()
    from .settle_face import WEB, replaced

    file = WEB / "lab" / "skin" / a.character / "skin.json"
    about = json.loads(file.read_text())
    got = measured(a.character)
    if got is None:
        print("[down] no outline of cheek or jaw shows clearly in the picture this person was cast with: the layer of down stays as it is")
        return 0
    much, off, hers, pages = got
    now = float(about.get("down", 0.0))
    here = np.array([[np.interp(now, TRIES, pages[:, i, j]) for j in range(len(IN))] for i in range(len(hers))]) - hers
    print(f"[down] light toward the outline, page beside picture, {IN[0]} to {IN[-1]} mm in, natural logarithm: {[v.round(2).tolist() for v in here]} with {now:.2f} of the layer")
    print(f"[down] {much:.2f} of it makes the two run alike, {off:.3f} off in the middle (allowed {ENOUGH})")
    if not a.check:
        about["down"] = round(much, 3)
        replaced(file, json.dumps(about).encode())
    return int(off > ENOUGH or much >= MOST)


if __name__ == "__main__":
    raise SystemExit(main())
