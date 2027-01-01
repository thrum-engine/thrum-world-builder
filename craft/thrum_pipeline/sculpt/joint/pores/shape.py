"""Which way the skin of a face points in its front picture, and which part of the face each place is, from the person's own sculpt.

    .venv/bin/python workspace/studies/relief/trial/shape.py <pictures> <sculpt>        e.g. workspace/studies/pictures/ciara workspace/joint/ciara2/v8

Writes <pictures>/master/second/face_shape.npz at every fourth pixel of face.png:

    normal   right, up, towards the camera
    seen     how squarely the camera sees it, 0 to 1
    face     1 where the skin of the face shows bare, well off brows, lashes, lips, nostrils and hair: here light may be read
    lay      1 on all skin of the face, also between and under hairs, without lips, lids and nostrils: here relief belongs
    at_*     the middle of forehead, nose, chin, cheeks and jaw (left and right as seen in the picture), in pixels of face.png
    mm       millimetres a pixel of face.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


STEP = 4
CLOSE_MM = 1.5  # gaps up to twice as wide are bridged
SKIN = ("forehead_region", "middle_brow_region", "nose_region", "upper_lip_region", "lower_lip_region", "chin_region") + tuple(
    f"{s}_{k}_region" for s in ("left", "right") for k in ("temple", "zygomatic", "infraorbital", "cheek", "parotid", "brow")
)
LIDS = ("left_orbital_region", "right_orbital_region")
NOT_SKIN = ("upper_lip", "lower_lip", "ears")


def seen_by(tris: np.ndarray, stood, match: Path, finer: int = 3) -> np.ndarray:
    """How squarely the portrait's camera sees each point of the sculpt, 0 where something is in front of it.

    As skin_origin.stand does it, but with a finer depth picture: at 0.74 pixels a millimetre the sides of a nose fall so fast that they count as a step."""
    from thrum_pipeline.sculpt.joint.detail import _sample
    from thrum_pipeline.sculpt.joint.model import raster

    c = json.loads((match / "camera.json").read_text())
    r, u, t = (np.array(c[k], float) for k in ("right", "up", "toward"))
    ppm, (cx, cy), (w, h) = c["pixels_per_metre"], c["centre"], c["size"]
    facing = stood.n @ t
    cam, (_, z) = raster(stood.y, tris, r, u, t, ppm * finer, cx * finer, cy * finer, w * finer, h * finer)
    px, zc = cam.project(stood.y)
    ok = zc < _sample(cv2.erode(z, np.ones((3, 3), np.uint8)), px)[:, 0] + 0.003 + 0.004 * np.sqrt(1 - np.clip(facing, 0, 1) ** 2)
    five = np.ones((5, 5), np.uint8)
    step = _sample(cv2.GaussianBlur((cv2.dilate(z, five) - cv2.erode(z, five) > 0.014).astype(np.float32), (0, 0), 1.5), px)[:, 0]
    return np.clip((facing - 0.12) / 0.6, 0, 1) * ok * (step < 0.5)


def in_one(mask: np.ndarray, mm: float, least: float = 200.0) -> np.ndarray:
    """Without islands of less than so many mm2, such as a bit of throat below the chin."""
    _, which, box, _ = cv2.connectedComponentsWithStats((mask > 0.02).astype(np.uint8), connectivity=4)
    big = box[:, cv2.CC_STAT_AREA] * mm**2 > least
    big[0] = False
    return mask * big[which]


def shape(pictures: Path, sculpt: Path, size: int = 2048) -> dict[str, np.ndarray]:
    from thrum_pipeline.sculpt.joint import wrap
    from thrum_pipeline.sculpt.joint.detail import Fine
    from thrum_pipeline.sculpt.joint.model import Skin
    from thrum_pipeline.sculpt.joint.skin_origin import stand

    skin = Skin()
    file = next(f for f in ("detail_rest.npy", "ears_rest.npy", "refined_rest.npy") if (sculpt / f).is_file())  # the one that wrap.py takes
    fine, x = Fine(skin), np.load(sculpt / file).astype(np.float64)
    e = next(e for e in wrap.sources(pictures) if e["name"] == "face")
    # As wrap.Places does it for the portrait, without loading the ten views, which would take 2.5 GB.
    match, (l, t, r, b) = sculpt.parent / "match" / Path(e["from"]).parent.name, e["box"]
    stood = stand(skin, fine, x, match)
    at = (stood.spot * Image.open(e["file"].parents[3] / e["from"]).size[1] - [l, t]) / [r - l, b - t]
    seen = seen_by(fine.tris, stood, match)
    W, H = Image.open(e["file"]).size
    flat = wrap.Flat(skin, fine, x, size)
    # A pixel's size, from neighbours on the sculpt that the camera sees squarely.
    a, b = fine.tris[:, 0], fine.tris[:, 1]
    ok = (seen[a] > 0.8) & (seen[b] > 0.8)
    mm = float(np.median(np.linalg.norm(x[a[ok]] - x[b[ok]], axis=1) * 1000 / np.maximum(np.linalg.norm((at[a[ok]] - at[b[ok]]) * [W, H], axis=1), 1e-6)))
    flat.normal = flat.lerp(stood.normal)  # as the camera sees them already
    e |= {"at": flat.lerp(at), "seen": flat.lerp(seen), "turn": np.eye(3), "mm": mm, "rgb": np.broadcast_to(np.uint8(0), (H, W, 3))}
    out = wrap.broad_shape(flat, e, STEP)

    # The names of the parts, laid into the picture the same way.
    h, w = H // STEP, W // STEP
    on = e["seen"] > 0.01
    q = np.floor(e["at"][on] * [w, h]).astype(int)
    inside = ((q >= 0) & (q < [w, h])).all(1)
    cell = q[inside, 1] * w + q[inside, 0]
    soft = lambda v: cv2.GaussianBlur(np.bincount(cell, v, h * w).reshape(h, w).astype(np.float32), (0, 0), 1.5)
    many = np.maximum(soft(np.ones(inside.sum())), 1e-3)
    part = lambda names: soft(flat.lerp(np.clip(fine.P @ np.clip(sum(np.asarray(skin.groups[k], float) for k in names), 0, 1), 0, 1))[on][inside]) / many
    hole = soft(flat.lerp(np.clip(fine.P @ np.asarray(skin.cavity, float), 0, 1))[on][inside]) / many
    known = cv2.resize(np.asarray(Image.open(e["file"].with_name("face_skin.png"))).astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_LINEAR)
    out["parts"] = np.dstack([part(SKIN), part(LIDS), part(NOT_SKIN), hole, known]).astype(np.float16)
    yes = lambda a: np.clip(a * 2, 0, 1)
    off = (1 - yes(part(NOT_SKIN))) * (1 - yes(hole)) * (out["seen"] > 0.02)
    out["face"] = (yes(part(SKIN + LIDS)) * off * known).astype(np.float16)
    r = max(1, round(CLOSE_MM / mm / STEP))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    closed = lambda a: cv2.erode(cv2.dilate(cv2.copyMakeBorder(a.astype(np.float32), 2 * r, 2 * r, 2 * r, 2 * r, cv2.BORDER_CONSTANT), disk), disk)[2 * r : -2 * r, 2 * r : -2 * r]
    # Nostrils are dark, whatever the sculpt says; its own openings are not where the picture has them to the millimetre. A mole is dark too, but small.
    light = cv2.resize(cv2.imread(str(e["file"]), cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    dark = cv2.GaussianBlur(in_one((light < 0.45 * np.median(light[out["face"] > 0.9])).astype(np.float32), mm * STEP, 8.0), (0, 0), 0.4 / mm / STEP)
    out["lay"] = in_one((closed(np.maximum(yes(part(SKIN)) * off, out["face"])) * (1 - yes(part(NOT_SKIN))) * (1 - yes(dark))), mm * STEP).astype(np.float16)
    out["face"] = in_one(out["face"] * (out["lay"] > 0), mm * STEP).astype(np.float16)
    # The middle of some parts in pixels of face.png, for whoever wants to look at them.
    for name, k in {"cheek_left": "right_infraorbital_region", "cheek_right": "left_infraorbital_region", "nose": "nose_region", "forehead": "forehead_region", "jaw_left": "right_cheek_region", "jaw_right": "left_cheek_region", "chin": "chin_region"}.items():
        g = np.clip(fine.P @ np.asarray(skin.groups[k], float), 0, 1) * np.clip(seen, 0, 1) ** 2  # left and right as seen in the picture
        out[f"at_{name}"] = ((at * [W, H] * g[:, None]).sum(0) / max(g.sum(), 1e-6)).astype(np.float32)
    out["mm"] = np.float32(mm)
    return out


if __name__ == "__main__":
    pictures, sculpt = Path(sys.argv[1]), Path(sys.argv[2])
    out = shape(pictures, sculpt)
    to = pictures / "master/second/face_shape.npz"
    np.savez_compressed(to, **out)
    print(f"[shape] {to}: {float(out['mm']):.4f} mm a pixel, {float((out['lay'] > 0.5).sum()) * (STEP * float(out['mm'])) ** 2 / 100:.0f} cm2 of skin, {float((out['face'] > 0.5).sum()) * (STEP * float(out['mm'])) ** 2 / 100:.0f} of it bare")
