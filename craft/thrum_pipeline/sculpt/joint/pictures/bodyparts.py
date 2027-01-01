"""Where every part of the body lies in every photograph of a turnaround, read off the body that was fitted to it.

    bodyparts <joint workspace> <fit tag> <person>      writes <person>/parts/parts.json and one small mask per part and view

For each part and view: a square box in the view's pixels, pixels per millimetre there, how much of the part can be seen, and which pixels are its own. Nobody has to look at a whole figure.
Also where the left eye lies in the head seen from the side: no face finder works on a profile.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np
import torch
from PIL import Image

from ..fit import State, _freeze, camera, seen
from ..model import VIEW_ORDER, Skin, load_views, raster
from . import PICTURES, found, named


def regions(skin: Skin, rest: np.ndarray, joints: np.ndarray) -> dict[str, np.ndarray]:
    """For each part, which skin points are in it, 0 or 1. Metres, y up in the rest pose; left is the person's own left."""
    j = {n: joints[skin.joint[n]] for n in skin.names}
    share = lambda *names: (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[n] for n in names])).sum(1)
    near = lambda p, r: np.linalg.norm(rest - p, axis=1) < r
    g, out = skin.groups, {}
    out["head"] = share("head") > .5
    up = j["head"] - j["neck"]
    up = up / np.linalg.norm(up)
    height = (rest - j["neck"]) @ up
    out["neck"] = (share("neck", "head", "spine_3", "left_shoulder", "right_shoulder") > .6) & (height > -.075) & (height < .10) & (np.linalg.norm(rest - j["neck"], axis=1) < .17)
    for s in ("left", "right"):
        hand = [n for n in skin.names if n.startswith(f"{s}_hand")]
        out[f"{s}_ear"] = (g["ears"] > .5) & (g[s] > .5)
        a, e, w = j[f"{s}_arm"], j[f"{s}_elbow"], j[f"{s}_hand"]
        k, f, l = j[f"{s}_knee"], j[f"{s}_foot"], j[f"{s}_leg"]
        out[f"{s}_upper_arm"] = share(f"{s}_arm") > .5
        out[f"{s}_elbow"] = (share(f"{s}_arm", f"{s}_elbow") > .5) & near(e, .075)
        out[f"{s}_forearm"] = (share(f"{s}_elbow") > .5) | ((share(*hand) > .5) & near(w, .03))
        out[f"{s}_hand"] = share(*hand) > .25
        out[f"{s}_knee"] = (share(f"{s}_leg", f"{s}_knee") > .5) & near(k, .10)
        out[f"{s}_shin"] = (share(f"{s}_knee") > .5) & (np.linalg.norm(rest - k, axis=1) > .05)
        out[f"{s}_foot"] = share(f"{s}_foot", f"{s}_toe_base") > .25
    return out


# Around each part, so much room (share of its longest side), and which neighbours may show in the crop.
ROUND_EYE = 50.0  # millimetres: the square round an eye seen from the side
ROOM = {"head": 1.32, "ear": 1.55, "neck": 1.25, "upper_arm": 1.25, "elbow": 1.3, "forearm": 1.25, "hand": 1.25, "knee": 1.25, "shin": 1.15, "foot": 1.25}


def eye_from_the_side(person: str, eye: np.ndarray, px: float) -> list[float] | None:
    """The square round the left eye, brow to cheekbone, in shares of the head picture from the west. `eye`: middle of the lids in pixels of that view."""
    f = PICTURES / person / "refs/refs.json"
    if not f.is_file():
        return None
    x, y, side = json.loads(f.read_text())["west"]["box"]
    c, half = [(eye[0] - x) / side, (eye[1] - y) / side], ROUND_EYE / 2 * px / side
    return [round(float(v), 3) for v in (c[0] - half, c[1] - half, c[0] + half, c[1] + half)]


def main() -> None:
    torch.set_num_threads(2)
    ws, tag, person = found(sys.argv[1]), sys.argv[2], sys.argv[3]
    out = PICTURES / person / "parts"
    out.mkdir(parents=True, exist_ok=True)
    skin, st, views = Skin(), State.load(ws / tag / "surface.npz"), load_views(ws, Image.open(ws / "views/front.png").height)
    rest, joints = skin.rest(st.beta)
    parts = regions(skin, rest.numpy(), joints.numpy())
    rec, collar, profile = {}, {}, None
    for k, view in enumerate(VIEW_ORDER):
        vw = views[k]
        v, _, _ = seen(skin, st, vw, k, rest + st.offset, joints)
        r, u, t, ppm, cx, cy = _freeze(camera(st, vw, k))
        cam, (tid, _) = raster(v.numpy().astype(np.float64), skin.tris, r, u, t, ppm, cx, cy, vw.width, vw.height)
        uv, _ = cam.project(v.numpy().astype(np.float64))
        # height of the collarbones: the skin nearest to the inner ends of the two shoulder bones
        inner = np.unique([int(np.argmin(np.linalg.norm(rest.numpy() - joints[skin.joint[f"{s}_shoulder"]].numpy(), axis=1))) for s in ("left", "right")])
        collar[view] = int(round(float(uv[inner, 1].mean())))
        if view == "west":
            lids = np.linalg.norm(rest.numpy() - joints[skin.joint["left_eye"]].numpy(), axis=1) < .022
            profile = eye_from_the_side(person, uv[lids].mean(0), float(ppm) / 1000)
        hit = tid >= 0
        # Which bone each pixel of the figure belongs to, for leaving out whatever is not wanted in a crop: 1 + the index in `bones`, 0 off the figure.
        w = skin.lbs_w.numpy()
        main_bone = skin.lbs_idx.numpy()[np.arange(len(w)), w.argmax(1)]
        lab = np.zeros(hit.shape, np.uint8)
        lab[hit] = 1 + main_bone[skin.tris[tid[hit], 0]]
        far, near_ = cv2.distanceTransformWithLabels((lab == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        of = np.zeros(near_.max() + 1, np.uint8)
        of[near_[lab > 0]] = lab[lab > 0]
        cv2.imwrite(str(out / f"_{view}_bones.png"), np.where(vw.mask, of[near_], 0))
        for name, inside in parts.items():
            corner = inside[skin.tris].mean(1)
            on = np.zeros(hit.shape, np.uint8)
            on[hit] = corner[tid[hit]] > .5
            # how much of the part faces this camera: pixels it covers against the pixels it would cover if nothing stood in front
            p = uv[inside]
            x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
            hull = cv2.fillConvexPoly(np.zeros(hit.shape, np.uint8), cv2.convexHull(np.round(p).astype(np.int32)), 1).sum()
            kind = name.split("_", 1)[1] if name.split("_")[0] in ("left", "right") else name
            side = ROOM[kind] * max(x1 - x0, y1 - y0)
            box = [round((x0 + x1) / 2 - side / 2), round((y0 + y1) / 2 - side / 2), round(side)]
            seen_share = float(on.sum() / max(hull, 1))
            rec[f"{name}_{view}"] = {"part": name, "view": view, "box": box, "px_per_mm": round(float(ppm) / 1000, 4), "seen": round(seen_share, 3), "pixels": int(on.sum())}
            if on.sum() > 60:
                x, y, n = box
                cut = np.pad(on, n)[max(0, y + n): y + 2 * n, max(0, x + n): x + 2 * n]
                cv2.imwrite(str(out / f"{name}_{view}.png"), cut * 255)
        print(view, "px/mm", round(float(ppm) / 1000, 3), {n: rec[f"{n}_{view}"]["seen"] for n in parts if rec[f"{n}_{view}"]["pixels"] > 60}, flush=True)
    (out / "parts.json").write_text(json.dumps({"from": named(ws / tag), "views": named(ws / "views"), "left_eye_in_profile": profile, "bones": list(skin.names), "collarbones": collar, "parts": rec}, indent=1))
    print(len(rec), "parts in", out)


if __name__ == "__main__":
    main()
