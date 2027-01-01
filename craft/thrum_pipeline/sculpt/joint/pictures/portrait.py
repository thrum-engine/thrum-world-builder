"""A sharp portrait laid into the frame of the full-length picture of the same moment, so that face and neck can be drawn over it. The full-length picture shows a face with two or three pixels
to a millimetre: whatever is drawn over that has to be invented. The portrait shows two to three times as much.

    portrait <person>        writes <person>/master/second/start/face.png and neck.png, and says how well the two pictures lie on each other

Only for somebody with a full-length master (`master` in words.json) and a sharper master/head.png. Everybody else's face is drawn over the picture with hair, which is as sharp as a portrait.
Which file a part is drawn over stands as `over` in their words, `over_px` are its own pixels to a millimetre.
"""
from __future__ import annotations

import sys

import cv2
import numpy as np
from PIL import Image

from . import PICTURES, crops, graft, people, second
from .pigment import skin

SEAM = 45  # pixels of the master over which the neck goes from the portrait to the full-length picture


def laid(person: str) -> tuple[np.ndarray, float]:
    """The step from the master to the portrait, three by three, and how alike the two are then (1 is the same picture)."""
    master, face = people.master(person), second.part_of(person, "face")
    whole, head = (cv2.cvtColor(crops.load(PICTURES / f), cv2.COLOR_RGB2GRAY).astype(np.float32) for f in (master["file"], f"{person}/master/head.png"))
    x0, y0, x1, y1 = (int(v) for v in second.box(*face["at"], face["size"]))
    x0, y0, k = x0 - 20, y0 - 20, 2
    part = cv2.warpAffine(whole, np.float32([[k, 0, -x0 * k + (k - 1) / 2], [0, k, -y0 * k + (k - 1) / 2]]), ((x1 + 20 - x0) * k, (y1 + 20 - y0) * k), flags=cv2.INTER_CUBIC)
    a, b = (crops.face(cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB))[:, :2] for im in (part, head))
    first = cv2.estimateAffinePartial2D(a[graft.STEADY].astype(np.float32), b[graft.STEADY].astype(np.float32), method=cv2.LMEDS)[0].astype(np.float32)
    s = float(np.hypot(*first[0, :2]))
    on = cv2.fillConvexPoly(np.zeros(head.shape, np.uint8), cv2.convexHull(b.astype(np.int32)), 255)
    like, W = cv2.findTransformECC(cv2.GaussianBlur(part, (0, 0), 1.5), cv2.GaussianBlur(head, (0, 0), 1.5 * s), first, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-7), on, 5)
    return np.vstack([W, [0, 0, 1]]) @ np.array([[k, 0, -x0 * k], [0, k, -y0 * k], [0, 0, 1.]]), float(like)


def main() -> None:
    person = sys.argv[1]
    master, (T, like) = people.master(person), laid(person)
    print(f"alike {like:.3f}; the portrait has {np.sqrt(abs(np.linalg.det(T[:2, :2]))):.2f} times the pixels")
    whole, head = crops.load(PICTURES / master["file"]), crops.load(PICTURES / person / "master/head.png")
    out = PICTURES / person / "master/second/start"
    out.mkdir(parents=True, exist_ok=True)
    chin = float((np.linalg.inv(T) @ [*crops.face(head)[152, :2], 1])[1])  # in the master
    for part in ("face", "neck"):
        p = second.part_of(person, part)
        x0, y0, x1, y1 = second.box(*p["at"], p["size"])
        w, h = 2048, round(2048 * p["size"][1] / p["size"][0])
        k = (x1 - x0) / w
        frame = np.array([[k, 0, x0 + (k - 1) / 2], [0, k, y0 + (k - 1) / 2], [0, 0, 1.]])  # from the new picture to the master
        see = lambda im, M: cv2.warpAffine(im, M[:2], (w, h), flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        new = see(head, T @ frame)
        if part == "neck":  # below the throat only the full-length picture shows anything. It takes the tone that the portrait has where both show the neck
            old, y, px = see(whole, frame), (np.arange(h) * k + y0)[:, None], master["px_per_mm"] / k
            line = chin + 40 * master["px_per_mm"]
            z = np.clip((line - y) / SEAM, 0, 1) * np.ones((1, w))
            z = (z * z * (3 - 2 * z)).astype(np.float32)[..., None]
            both = ((skin(new, px) > .7) & (skin(old, px) > .7) & (y > chin) & (y < line)).astype(np.float32)[..., None]
            a, b = graft.light(new), graft.light(old)
            g = lambda v: cv2.GaussianBlur(v, (0, 0), 60).reshape(h, w, -1)
            near, mean = np.clip(g(both) * 3, 0, 1), np.median((a - b)[both[..., 0] > 0], 0)
            tone = g((a - b) * both) / np.maximum(g(both), 1e-3) * near + mean * (1 - near)
            new = graft.picture(a * z + (b + tone) * (1 - z))
        Image.fromarray(new).save(out / f"{part}.png")
        print(out / f"{part}.png")


if __name__ == "__main__":
    main()
