"""The neck picture also shows the lower face. It was drawn on its own and has its own moles there, so everything from the chin up is taken from the finished face, which was cut from the same photograph.

    neck <person> <draft>        writes the draft <draft>_joined. `agrees <person> take neck` does it by itself
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, crops, graft, second
from . import queue_ as q

SOFT_MM = 9.0  # width of the seam


def join(person: str, draft: str) -> str:
    J = q.read(q.JOBS, {})
    j = J[draft]
    face = json.loads((PICTURES / person / "master/second/index.json").read_text())["parts"]["face"]
    p = second.guided(person, "neck")
    x0, y0, x1, y1 = p["box"]
    f = PICTURES / j["folder"] / f"{draft}.png"
    neck = np.asarray(Image.open(f).convert("RGB"))
    h, w = neck.shape[:2]
    k = w / (x1 - x0)  # pixels of the neck picture to a pixel of the photograph
    px = p["px"] * k
    im = Image.open(PICTURES / face["file"]).convert("RGB")
    l, t, r, b = face["box"]
    s = (r - l) / im.width * k
    M = np.float32([[s, 0, (l - x0) * k + (s - 1) / 2], [0, s, (t - y0) * k + (s - 1) / 2]])
    laid = cv2.warpAffine(np.asarray(im), M, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    pts = crops.face(np.asarray(im.resize((im.width // 2, im.height // 2), Image.LANCZOS))) * 2
    jaw = pts[[234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454]] @ M[:, :2].T + M[:, 2]
    # the area of the face: inside the line of the jaw, from the ears up everything
    area = np.zeros((h, w), np.uint8)
    cv2.fillPoly(area, [np.round(np.concatenate([[[jaw[0][0], -10]], jaw, [[jaw[-1][0], -10]]])).astype(np.int32)], 255)
    e = round(SOFT_MM / 2 * px)
    z = cv2.GaussianBlur(cv2.erode(area, np.ones((e | 1, e | 1), np.uint8)).astype(np.float32) / 255, (0, 0), SOFT_MM / 4 * px)
    a, c = graft.light(neck), graft.light(laid)
    g = 8
    small = lambda v: cv2.resize(v, (w // g, h // g), interpolation=cv2.INTER_AREA)
    band = ((small(z) > .02) & (small(z) < .98)).astype(np.float32)
    G = lambda v: cv2.GaussianBlur(v, (0, 0), 14 * px / g)
    off = G((small(a) - small(c)) * band[..., None]) / np.maximum(G(band), 1e-4)[..., None]  # the face takes the light and colour that the neck has at the seam, and keeps its own further in
    fade = np.clip(G(band) / max(float(G(band).max()), 1e-6) * 1.6, 0, 1)[..., None]
    c += cv2.resize((off * fade).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = graft.picture(a * (1 - z[..., None]) + c * z[..., None])
    name = f"{draft}_joined"
    to = f.with_name(f"{name}.png")
    Image.fromarray(out).save(to, compress_level=4)
    Image.fromarray(out).resize((w // 2, h // 2), Image.LANCZOS).save(to.with_name(f"{name}_half.png"), compress_level=4)
    with q.opened(q.JOBS, {}) as J:
        J[name] = {**{n: v for n, v in j.items() if n in ("person", "folder", "study", "answers", "size", "seed", "part", "crop_box", "prompt", "px_per_mm", "portrait_px_per_mm", "drawn_over", "toned", "sources")}, "name": name, "state": "made", "how": {"composed": f"from the chin up {face['made_as']}, below it {draft}"}}
    print("step at the seam before it was evened, in log units of light:", np.round(np.abs(off[band > .5]).mean(0), 3))
    return name


def main() -> None:
    cv2.setNumThreads(2)
    print(join(*sys.argv[1:3]))


if __name__ == "__main__":
    main()
