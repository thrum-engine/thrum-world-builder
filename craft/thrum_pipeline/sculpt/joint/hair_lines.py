"""Which way the hair runs in every picture of a head, for the page to lay its own hair along.

Each picture gives one map in the plane of its camera, two millimetres a cell: the direction of the strokes there, how sure it is, and how much of the cell is hair. With it go
the camera's axes, so that the page can look at its hair from the same place. Nothing here is set for one person.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .hair_head import Head, Portrait

CELL = 2.0  # millimetres


def map_of(seen, name: str) -> tuple[dict, np.ndarray]:
    """The camera of one picture and its map: cosine and sine of twice the angle (right and up), weighted by how sure it is, and the share of hair."""
    shot = seen.shot
    q, scale = shot.q, float(np.exp(shot.q[3]) / 1e3)  # picture pixels a millimetre
    mm = scale * seen.f  # work pixels a millimetre
    hair = seen.hair.astype(np.float32)
    # Along the rim of shirt and ear the strongest line is the rim itself.
    inside = cv2.distanceTransform(np.pad(seen.hair, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1] / mm
    beside = cv2.dilate(((seen.skin | seen.ears | seen.skull) & ~seen.hair).astype(np.uint8), np.ones((3, 3), np.uint8))
    rim = cv2.distanceTransform(1 - beside, cv2.DIST_L2, 5) / mm
    sure = seen.sure * ((rim - 1) / 4).clip(0, 1) * (inside / 1.0).clip(0, 1)
    H, W = hair.shape
    shape = int(H / mm / CELL), int(W / mm / CELL)
    # Where the middle of each cell lies in the work picture.
    X, Y = np.meshgrid((np.arange(shape[1]) + 0.5) * CELL * mm - 0.5, (np.arange(shape[0]) + 0.5) * CELL * mm - 0.5)
    soft = lambda a: cv2.remap(cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.45 * CELL * mm), X.astype(np.float32), Y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    out = np.stack([soft(np.cos(2 * seen.turn) * sure), soft(-np.sin(2 * seen.turn) * sure), soft(hair)], -1)  # up instead of down turns the angle round
    # Millimetres in the picture's plane, from where the camera's centre lies in it.
    left = ((0.5 * CELL * mm - 0.5 + 0.5) / seen.f - 0.5 + seen.box[0] - q[4]) / scale
    top = -((0.5 * CELL * mm - 0.5 + 0.5) / seen.f - 0.5 + seen.box[1] - q[5]) / scale
    turn = shot.turn
    about = {"name": name, "right": turn[0].round(6).tolist(), "up": turn[1].round(6).tolist(), "toward": turn[2].round(6).tolist(), "near": round(float(q[6]), 6), "centre": np.round(shot.centre, 6).tolist(),
             "left": round(float(left), 3), "top": round(float(top), 3), "cell": CELL, "wide": shape[1], "high": shape[0], "at_middle": [round(float(q[4]), 2), round(float(q[5]), 2)], "pixels_a_mm": round(scale, 5)}
    return about, out


def ears(head: Head, views: list) -> tuple[dict, np.ndarray]:
    """Seen from her left and from her right: how far each place is from the part of the ear that the pictures show bare, millimetres, negative on it. Hair keeps clear of that."""
    from .hair_scalp import ears_in_sight

    bare, _ = ears_in_sight(head, views)
    ear = head.x[head.groups["ears"] > 0.5]
    corner, out = np.r_[ear[:, 2].mean() - 0.064, ear[:, 1].mean() - 0.064], []
    for side in (1, -1):
        k = bare[head.quads].all(1) & (head.x[head.quads][..., 0].mean(1) * side > 0)
        m = np.zeros((128, 128), np.uint8)
        for q in (head.x[head.quads[k]][..., [2, 1]] - corner) * 1e3:
            cv2.fillConvexPoly(m, np.rint(q * 16).astype(np.int32), 1, cv2.LINE_8, 4)
        away = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) - cv2.distanceTransform(m, cv2.DIST_L2, 5) if m.any() else np.full(m.shape, 60.0)
        out.append(away[::2, ::2])
    return {"corner": corner.round(6).tolist(), "cell": 0.002, "count": [64, 64]}, np.rint(np.array(out).clip(-60, 60)).astype(np.int8)


def of(character: str) -> tuple[dict, bytes]:
    from . import hair, hair_round, hair_scalp

    head = Head(hair.ROOT / "web/public/actors" / character / "character.glb")
    d = hair.pictures_of(character)
    cache = hair.ROOT / "workspace/studies/hair" / hair.person_of(character)
    seen = hair_scalp.find_hair(head, Portrait.of(head, d["portrait"], cache / f"landmarks_{d['portrait'].stem}.npz"))
    views = {"head": seen, **{("hair_" + n): v for n, v in hair_round.look_round(head, d["round_"], cache, hair_scalp.find_hair, front=None).items()}}
    files = {"head": d["portrait"], **{"hair_" + n: p for n, p in d["round_"].items()}}
    abouts, data, at = [], [], 0
    for name, v in views.items():
        about, m = map_of(v, name)
        about["file"] = str(files[name].relative_to(hair.ROOT))
        a = np.dstack([np.rint(m[..., :2] * 127).clip(-127, 127), np.rint(m[..., 2:] * 127).clip(0, 127)]).astype(np.int8)
        about["at"] = at
        at += a.size
        abouts.append(about)
        data.append(a.tobytes())
    about_ears, a = ears(head, list(views.values()))
    about_ears["at"] = at
    data.append(a.tobytes())
    return {"views": abouts, "ears": about_ears}, b"".join(data)


if __name__ == "__main__":
    who, out = sys.argv[1], Path(sys.argv[2])
    about, data = of(who)
    out.mkdir(parents=True, exist_ok=True)
    old = json.loads((out / "lines.json").read_text()) if (out / "lines.json").is_file() else {}
    (out / "lines.json").write_text(json.dumps({**{k: v for k, v in old.items() if k == "room"}, **about}))
    (out / "lines.bin").write_bytes(data)
    for a in about["views"]:
        print(a["name"], a["wide"], a["high"], "toward", np.round(a["toward"], 2).tolist(), "left", a["left"], "top", a["top"])
    print(len(data) // 1024, "KB")
