"""What colour each part of a face has, worked out from every photograph of it: what the photograph shows, less what is mirrored there, over the light that falls there.

    python -m thrum_pipeline.sculpt.joint.skin_truth workspace/joint/ciara2 --tag v8 --targets web/public/actors/ciara-v8/targets.json --skin ciara-v8 --out truth.npz

A flat map made free of light by a network, and a bake made from it, can both be wrong in the same place: the network takes a red cheek for warm light, and a
dark lip for shade. Several photographs in known light settle it. The light of each picture was found from plain skin only (skin_light.py), so lips, lids, nose
and cheeks are judged by light they had no say in. Says for each part what the photographs make of it, how far they agree, and what map and bake have there.
And it leaves the colour of every point of the face for the next bake (skin.py --truth), which takes its broad colour from here and only its detail from the map.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import film
from .portrait import BOUNCE, TO_Y, Head, scene, ways
from .skin_light import F0, lobes


def falls_on(lamp: dict, head: Head, p: np.ndarray, n: np.ndarray, v: np.ndarray, shine: np.ndarray, pale: float) -> tuple[np.ndarray, np.ndarray]:
    """Light on each point (what a white, dull surface there would send back) and light it mirrors to the camera: red, green and blue, for a lamp and dome of portrait.py."""
    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth

    D, d, k, gain = ways(600), lamp["dome"], lamp["key"], lamp.get("gain") or [1, 1]
    one, (w, h) = 4 * np.pi / len(D), (d["width"], d["height"])
    dome = np.frombuffer(base64.b64decode(d["half"]), np.float16).reshape(h, w, 3).astype(np.float32)
    az, el = np.degrees(np.arctan2(D[:, 0], D[:, 2])), np.degrees(np.arcsin(D[:, 1]))
    at = ((az + 180) / 360 * w + 0.5).astype(np.float32)[None], np.clip((el + 90) / 180 * h - 0.5, 0, h - 1).astype(np.float32)[None]
    Y = cv2.remap(cv2.copyMakeBorder(dome, 0, 0, 1, 1, cv2.BORDER_WRAP), *at, cv2.INTER_LINEAR)[0] * gain[1]
    a, e = np.radians(k["az"]), np.radians(k["el"])
    aim = np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])
    side = np.cross(aim, [0, 1, 0])
    side /= np.linalg.norm(side)
    turn, out = np.arange(24) * 2.39996, np.sin(np.radians(min(0.35 * k["wide"] ** 2, 20.5))) * np.sqrt((np.arange(24) + 0.5) / 24)
    disc = aim + out[:, None] * (np.cos(turn)[:, None] * side + np.sin(turn)[:, None] * np.cross(side, aim))
    disc /= np.linalg.norm(disc, axis=1, keepdims=True)
    small = head.trunk[: len(head.base)][head.base_tris].all(1)

    def clear(q: np.ndarray) -> np.ndarray:
        x = np.cross([0, 1, 0], q)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-3 else np.array([1.0, 0, 0])
        c = CameraModel(cam_pos=head.middle + q, right=x, up=np.cross(q, x), fwd=-q, width=300, height=300, camera_mode="ortho", cx=150, cy=150, ortho_scale_m=0.5)
        _, z = rasterize_triangle_id_and_depth(head.base, head.base_tris[small], c)
        s, far = c.project(p + 0.004 * n)
        i, j = np.clip(np.rint(s[:, 1]).astype(int), 0, 299), np.clip(np.rint(s[:, 0]).astype(int), 0, 299)
        z = np.where(np.isfinite(z) & (z > 0), z, 9.0)
        return far < z[i, j] + 0.004

    A, B = np.maximum(n @ D.T, 0) * one / np.pi, lobes(n, v, D, shine[:, 0], shine[:, 1], np.sqrt(1 / len(D)))[1] * one
    whole = A.sum(1)
    for j, q in enumerate(D):
        c = clear(q)
        A[:, j] *= c
        B[:, j] *= c
    L = k["E"] * gain[0] * np.array(k["colour"])
    seen = [clear(q) for q in disc]
    lit = np.mean([c * np.maximum(n @ q, 0) for c, q in zip(seen, disc)], 0)
    glint = np.mean([c[:, None] * lobes(n, v, q[None], shine[:, 0], shine[:, 1], 0.05)[0] for c, q in zip(seen, disc)], 0)
    back = (whole - A.sum(1))[:, None] * BOUNCE * pale * (A.mean(0) @ Y + lit.mean() * L / np.pi)
    return A @ Y + lit[:, None] * L / np.pi + back, B @ Y + glint * L


FRONT = 20.0  # degrees to the side from which a portrait still shows both halves of a mouth


def mouth_of(book: dict, folder: Path, head: Head, body, shine: np.ndarray, pale: float, only: list[str] | None = None) -> dict | None:
    """Lips and the skin around them, in the head's part of the layout at an eighth of a millimetre: their colour in log light, how far each texel is lip, how far to
    believe it, and which part of the layout this is. The points of the mesh are too coarse for the edge of a lip, and in the head's flat map it may lie a
    millimetre or two beside its place. The sharpest portrait says where the red ends; all that see the mouth from the front say what colour it has."""
    from ..sparse_multires import CameraModel
    from .skin import HEAD, layout_scale, parted

    size, k, N = 2048, 4, len(body.x)
    P, lip = head.x[:N], np.asarray(body.lip)
    first = body.paint(np.column_stack([lip * 1.0, P[:, 2]]), size)[: size // 2, : size // 2]
    front = (first[..., 0] > 0.5) & (first[..., 1] > np.quantile(P[lip, 2], 0.1))
    n, which, facts, _ = cv2.connectedComponentsWithStats(cv2.dilate(front.astype(np.uint8), np.ones((9, 9), np.uint8)))
    if n < 2:
        return None
    r, c = np.nonzero(front & (which == 1 + facts[1:, cv2.CC_STAT_AREA].argmax()))
    mm = HEAD * float(np.median(layout_scale(body, P)[body.face["cheek"]])) / (size // 2)
    room = round(11 / mm)
    r0, r1, c0, c1 = max(r.min() - room, 0), min(r.max() + room, size // 2), max(c.min() - room, 0), min(c.max() + room, size // 2)
    big = lambda im: cv2.resize(im[r0:r1, c0:c1].astype(np.float32), ((c1 - c0) * k, (r1 - r0) * k), interpolation=cv2.INTER_CUBIC)
    middle = P[lip].mean(0)
    here = np.flatnonzero((np.linalg.norm(P - middle, axis=1) < 0.06) & ~np.asarray(body.hidden, bool))
    known = np.zeros(N)
    known[here] = 1
    place = body.paint(np.column_stack([P * 1000, known]), size)[: size // 2, : size // 2]
    at, on = np.dstack([big(place[..., i]) for i in range(3)]), big(place[..., 3])
    lips0, got, best = big(first[..., 0]), [], None
    for name, e in book.items():
        cam = e["camera"]
        right, up, back, eye = (np.array(cam[q]) for q in ("right", "up", "back", "position"))
        to = eye - middle
        if abs(np.degrees(np.arctan2(to[0], to[2]))) > FRONT or (only and name not in only):
            continue
        im = np.asarray(Image.open(folder / e["picture"]).convert("RGB"))
        H, W = im.shape[:2]
        view = CameraModel(cam_pos=eye, right=right, up=up, fwd=-back, width=W, height=H, camera_mode="pinhole", fx=H / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), cx=W / 2, cy=H / 2)
        px = np.linalg.norm(to) * 2 * np.tan(np.radians(cam["fov_y_deg"] / 2)) / H * 1000
        v = (eye - P[here]) / np.linalg.norm(eye - P[here], axis=1, keepdims=True)
        come, sent = falls_on(e["lamp"], head, P[here], head.n[here], v, shine[here], pale)
        light = np.zeros((N, 7))
        light[here] = np.column_stack([come, sent, np.einsum("nc,nc->n", head.n[here], v)])
        light = body.paint(body.spread(light, known + 1e-9, 1), size)[: size // 2, : size // 2]
        light = np.dstack([big(light[..., i]) for i in range(7)])
        q = view.project(at.reshape(-1, 3) / 1000)[0].reshape(*on.shape, 2).astype(np.float32)
        lin = cv2.remap(scene(im).astype(np.float32), q[..., 0], q[..., 1], cv2.INTER_LINEAR)
        own = np.log(np.maximum((lin - light[..., 3:6]) / np.maximum(light[..., :3], 0.02), 0.006) + F0).astype(np.float32)
        lit = light[..., :3] @ TO_Y
        lit = lit / np.median(lit[on > 0.9])
        sure = (np.clip((light[..., 6] - 0.3) / 0.3, 0, 1) * np.clip(on * 2 - 1, 0, 1) * np.clip((lit - 0.35) / 0.35, 0, 1)).astype(np.float32)  # what lies in deep shade says little about its colour
        red, lips, skin = parted(own, lips0, sure, mm / k)
        got.append((lips, skin, float(1 / px)))
        if best is None or px < best[0]:
            best = (px, name, red, sure)
    if not got:
        return None
    w = np.array([g[2] for g in got])
    lips, skin = (np.tensordot(w / w.sum(), np.stack([g[i] for g in got]), 1) for i in (0, 1))
    far = cv2.distanceTransform((best[2] < 0.5).astype(np.uint8), cv2.DIST_L2, 5) * mm / k
    trust = np.clip((8.5 - far) / 4, 0, 1) * np.clip(on * 2 - 1, 0, 1)
    print(f"[truth] the mouth from {len(got)} portraits, its edge from {best[1]} ({best[0]:.2f} mm a pixel); lips {np.round(np.exp(np.median(lips[best[2] > 0.95], 0)), 3).tolist()}, apart {np.round(np.std([np.median(g[0][best[2] > 0.95], 0) for g in got], 0), 3).tolist()}")
    return {"mouth": lips.astype(np.float32), "mouth_beside": skin.astype(np.float32), "mouth_red": best[2].astype(np.float32), "mouth_sure": trust.astype(np.float32), "mouth_at": np.array([c0, r0, c1, r1], np.float64) / size}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--targets", type=Path, required=True)
    a.add_argument("--skin", required=True, help="the finished skin the light was read with")
    a.add_argument("--wrap", type=Path, help="the head's flat map, to be judged as well")
    a.add_argument("--only")
    a.add_argument("--mouth", action="store_true", help="only read the mouth once more, into the file that is there")
    a.add_argument("--out", type=Path, required=True)
    o = a.parse_args()
    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth
    from .detail import Fine
    from .model import Skin
    from .skin import HEAD, Body, lab_of_rgb
    from .texture import fine_uv

    skin, body = Skin(), Body()
    fine, head = Fine(skin), Head(o.ws, o.tag, skin, o.skin)
    shine = np.asarray(fine.P @ body.shine)
    shine[:, 0] /= 0.25
    if o.mouth:
        pale = float((np.nanmedian(head.colour[head.plain], 0) - F0) @ TO_Y)
        np.savez(o.out, **dict(np.load(o.out)) | (mouth_of(json.loads(o.targets.read_text()), o.targets.parent, head, body, shine[: len(head.base)], pale) or {}))
        return
    soft = lambda m: np.asarray(fine.P @ np.asarray(m, np.float64))
    of = {k: soft(body.face[k]) for k in ("forehead", "cheek", "nose", "chin", "eyelid", "beard", "moustache", "brow")}
    lip, y, x = soft(body.lip), head.x[:, 1], head.x[:, 0]
    middle = np.average(y, weights=lip + 1e-9)
    parts = {k: v > 0.9 for k, v in of.items() if k != "brow"} | {"upper lip": (lip > 0.95) & (y > middle + 0.002), "lower lip": (lip > 0.95) & (y < middle - 0.002), "nose tip": (of["nose"] > 0.9) & (head.x[:, 2] > np.quantile(head.x[of["nose"] > 0.9, 2], 0.85))}
    parts["forehead"] &= of["brow"] < 0.02
    parts |= {f"cheek {s}": (of["cheek"] > 0.9) & (d * x > 0.02) for s, d in (("left", 1), ("right", -1))}
    # The apple of the cheek: where blood shows first.
    parts |= {f"blush {s}": np.linalg.norm(head.x - head.x[np.flatnonzero(parts[f"cheek {s}"])[np.argsort(head.x[parts[f"cheek {s}"], 2])[-1]]], axis=1) < 0.018 for s in ("left", "right")}
    uv = np.zeros((len(head.x), 2))
    uv[fine.quads] = fine_uv(skin, fine)
    flat = None
    if o.wrap:
        w = np.load(o.wrap)
        N = w["colour"].shape[0]
        c, ok = np.exp(np.nan_to_num(w["colour"].astype(np.float32))), np.nan_to_num(w["trust"].astype(np.float32)) > 0.8
        i, j = np.clip(((1 - uv[:, 1]) / HEAD * N).astype(int), 0, N - 1), np.clip((uv[:, 0] / HEAD * N).astype(int), 0, N - 1)
        flat = np.where(ok[i, j][:, None], cv2.GaussianBlur(c, (0, 0), 4)[i, j], np.nan)
    book, got = json.loads(o.targets.read_text()), {k: {} for k in parts}
    # The points of the sculpt's own mesh that belong to the face, for the bake.
    N, P = len(head.base), head.x[: len(head.base)]
    face = np.max([of[k][:N] for k in of] + [lip[:N]], 0)
    some = np.flatnonzero((face > 0.3) & ~np.asarray(body.hidden, bool)[:N] & (np.asarray(skin.cavity)[:N] < 0.05))
    total, weight, square = np.zeros((N, 3)), np.zeros(N), np.zeros((N, 3))
    sharpest, bright = np.inf, np.full((N, 3), np.nan)  # how bright the sharpest portrait shows each point: how strong a mark comes out in it depends on that (film.slope)
    for name, e in book.items():
        if o.only and name not in o.only.split(","):
            continue
        rgb, cam = np.asarray(Image.open(o.targets.parent / e["picture"]).convert("RGB")), e["camera"]
        H = 1400
        im = cv2.resize(rgb, (round(H * rgb.shape[1] / rgb.shape[0]), H), interpolation=cv2.INTER_AREA)
        W = im.shape[1]
        right, up, back, eye = (np.array(cam[k]) for k in ("right", "up", "back", "position"))
        view = CameraModel(cam_pos=eye, right=right, up=up, fwd=-back, width=W, height=H, camera_mode="pinhole", fx=H / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), cx=W / 2, cy=H / 2)
        tris = head.tris[head.near[head.tris].all(1)]
        tid, _ = rasterize_triangle_id_and_depth(head.x, tris, view)
        on = cv2.erode((tid >= 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        lin = scene(cv2.GaussianBlur(im, (0, 0), 1.5))
        # Between the freckles, which the bake has elsewhere: the middle colour within a millimetre and a half.
        px = float(np.linalg.norm(eye - P[some].mean(0))) * 2 * np.tan(np.radians(cam["fov_y_deg"] / 2)) / H * 1000
        plain = scene(cv2.medianBlur(im, 2 * max(1, round(1.5 / px)) + 1))
        ids, where = np.unique(tid[on], return_index=True)  # a point of the skin for each triangle that shows
        ys, xs = (q[where] for q in np.nonzero(on))
        keep = np.random.default_rng(0).permutation(len(ids))[:9000]
        ids, ys, xs = ids[keep], ys[keep], xs[keep]
        t = tris[ids]
        p, n = head.x[t].mean(1), head.n[t].mean(1)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        v = (eye - p) / np.linalg.norm(eye - p, axis=1, keepdims=True)
        pale = float((np.nanmedian(head.colour[head.plain], 0) - F0) @ TO_Y)
        q, far = view.project(P[some])
        ix, iy = np.rint(q[:, 0]).astype(int), np.rint(q[:, 1]).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
        _, z = rasterize_triangle_id_and_depth(head.x, tris, view)
        shows = np.zeros(len(some), bool)
        shows[inside] = on[iy[inside], ix[inside]] & (far[inside] < z[iy[inside], ix[inside]] + 0.002)
        vn = head.n[some]
        vv = (eye - P[some]) / np.linalg.norm(eye - P[some], axis=1, keepdims=True)
        shows &= np.einsum("nc,nc->n", vn, vv) > 0.35
        here, iy, ix = some[shows], iy[shows], ix[shows]
        if px < sharpest:
            sharpest, bright = px, np.full((N, 3), np.nan)
            bright[here] = film.shown(plain[iy, ix])
        come, sent = falls_on(e["lamp"], head, P[here], vn[shows], vv[shows], shine[here], pale)
        own = np.maximum((plain[iy, ix] - sent) / np.maximum(come, 1e-6), 0.004) + F0
        w = np.einsum("nc,nc->n", vn[shows], vv[shows]) * np.minimum(come @ TO_Y / np.median(come @ TO_Y), 1.5) ** 2  # what lies in shade says little about its colour
        total[here] += np.log(own) * w[:, None]
        square[here] += np.log(own) ** 2 * w[:, None]
        weight[here] += w
        light, mirrored = falls_on(e["lamp"], head, p, n, v, shine[t].mean(1), pale)
        own = (lin[ys, xs] - mirrored) / np.maximum(light, 1e-6) + F0
        facing = np.einsum("nc,nc->n", n, v) > 0.45
        for k, m in parts.items():
            q = m[t].all(1) & facing & (own > 0).all(1)
            if q.sum() > 25:
                got[k][name] = [np.median(own[q], 0).round(4).tolist(), int(q.sum())]
    rows = {}
    for k, m in parts.items():
        if not got[k]:
            continue
        c, w = np.array([v[0] for v in got[k].values()]), np.array([v[1] for v in got[k].values()], float)
        mean = np.exp((np.log(c) * w[:, None]).sum(0) / w.sum())
        spread = np.sqrt(((np.log(c) - np.log(mean)) ** 2 * w[:, None]).sum(0) / w.sum())
        rows[k] = {"photographs": mean.round(4).tolist(), "apart": spread.round(3).tolist(), "bake": np.median(head.colour[m], 0).round(4).tolist(), "each": got[k]}
        if flat is not None and np.isfinite(flat[m]).all(1).sum() > 20:
            rows[k]["map"] = np.nanmedian(flat[m], 0).round(4).tolist()
    f = lambda c: " ".join(f"{q:5.1f}" for q in lab_of_rgb(np.array(c)))
    print(f"{'':14s}{'photographs L a b':>20s}{'apart':>18s}{'flat map':>20s}{'bake':>20s}   map and bake over the photographs, red green blue")
    for k, r in rows.items():
        over = lambda c: " ".join(f"{q:4.2f}" for q in np.array(c) / np.array(r["photographs"]))
        print(f"{k:14s}{f(r['photographs']):>20s}{' '.join(f'{q:.2f}' for q in r['apart']):>18s}{f(r['map']) if 'map' in r else '-':>20s}{f(r['bake']):>20s}   {over(r['map']) if 'map' in r else '-':>16s}   {over(r['bake'])}   ({len(r['each'])})")
    mean = total / np.maximum(weight, 1e-6)[:, None]
    apart = np.sqrt(np.maximum(square / np.maximum(weight, 1e-6)[:, None] - mean**2, 0)).mean(1)
    pale = float((np.nanmedian(head.colour[head.plain], 0) - F0) @ TO_Y)
    np.savez(o.out, log=mean.astype(np.float32), weight=weight.astype(np.float32), apart=apart.astype(np.float32), shown=bright.astype(np.float32), parts=json.dumps(rows), **(mouth_of(book, o.targets.parent, head, body, shine[:N], pale) or {}))
    known = weight > 0.3
    print(f"[truth] {known.sum()} points of the face; the photographs differ by {np.median(apart[known]):.1%} there")


if __name__ == "__main__":
    main()
