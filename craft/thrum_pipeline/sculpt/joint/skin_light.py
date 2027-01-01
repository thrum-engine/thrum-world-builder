"""The light somebody was photographed in, read from what their skin throws back and from what it mirrors.

    python -m thrum_pipeline.sculpt.joint.skin_light workspace/joint/ciara2 --tag v8 --targets web/public/actors/ciara-v8/targets.json --skin ciara-v8 --out light.json

`portrait.light_of` asks only how bright each place is. Skin smears light over half the sphere, so a lamp comes out of that as a wide glow, and the sheen it
leaves on forehead, nose and cheekbones is put down as unexplained. In a glow without a lamp skin shines a little everywhere and nowhere in particular: it
looks chalky. But that sheen is itself a small picture of the lamp. Its whiteness tells it from the light that comes out of the skin, which has the skin's
own colour. So here both are asked for at once, with the shine measured on 149 faces (skin.SHINE) and the same two lobes the page draws (shader.js).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

from .portrait import BOUNCE, TO_Y, Head, backdrop_of, room_behind, scene, ways

F0 = 0.028
FROM_FLOOR = 0.65  # so much of the light that falls from above comes back from below in a white room: found on a whole figure (light_on_figure), 0.62
SHINE = ((0.28, 0.08), (0.11, 0.06))  # how much of a lamp the tight and the broad lobe of the skin's shine give back, and how much of the room: SHINE in web/lab/skin/shader.js
CLOTH = 0.25  # how much a white or grey shirt has to say about the light, against all the skin together
SLOPE = 0.02  # how firmly the light that comes from the side away from the lamp is held to the colour of all the rest


def lobes(n: np.ndarray, v: np.ndarray, D: np.ndarray, gloss: np.ndarray, rough: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """What each point mirrors towards the camera of light from each direction, for light of 1 from a patch of 1 steradian: shader.js, `skinDirect`.
    cell: half the angle such a patch is wide; it widens the lobes, as a wide lamp does. Once as if the light came from a lamp, once as if from the room."""
    h = D[None] + v[:, None]
    h /= np.linalg.norm(h, axis=2, keepdims=True)
    nl, nv, nh, hv = np.clip(n @ D.T, 0, 1), np.clip(np.einsum("ni,ni->n", n, v), 1e-3, 1)[:, None], np.clip(np.einsum("ni,nji->nj", n, h), 0, 1), np.clip(np.einsum("ni,nji->nj", v, h), 0, 1)
    both, fresnel = [np.zeros_like(nl), np.zeros_like(nl)], nl * (F0 + (1 - F0) * (1 - hv) ** 5) * gloss[:, None]
    for i, wide in enumerate((0.6, 1.2)):
        a2 = ((wide * rough) ** 2 + (0.6 * cell) ** 2)[:, None]
        d = a2 / (np.pi * (nh * nh * (a2 - 1) + 1) ** 2)
        one = d * 0.5 / np.maximum(nl * np.sqrt(a2 + (1 - a2) * nv**2) + nv * np.sqrt(a2 + (1 - a2) * nl**2), 1e-4) * fresnel
        for k in (0, 1):
            both[k] += SHINE[k][i] * one
    return both[0], both[1]


def cloth_in(im: np.ndarray, view, head: Head) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Points on the chest where the picture shows white or grey cloth: where they lie, which way they face, and how they look. Skin has a colour of its own, so it cannot say what
    colour the light has, nor from the side how much of it comes from the front; a grey shirt is a grey card, and it hangs under every face."""
    from ..sparse_multires import rasterize_triangle_id_and_depth

    m = len(head.base)
    high = head.middle[1]
    chest = (head.base[:, 1] < high - 0.17) & (head.base[:, 1] > high - 0.45) & (np.abs(head.base[:, 0]) < 0.16)
    tris = head.base_tris[(head.base[head.base_tris][:, :, 1] > high - 0.6).all(1)]
    tid, _ = rasterize_triangle_id_and_depth(head.base, tris, view)
    soft = cv2.GaussianBlur(im, (0, 0), 6)
    lab = cv2.cvtColor(soft.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    grey = (np.hypot(lab[..., 1], lab[..., 2]) < 7) & (lab[..., 0] > 30) & (lab[..., 0] < 93)
    grey = cv2.erode(grey.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0
    ok = (tid >= 0) & grey
    ok[ok] = chest[tris[tid[ok]]].all(1)
    ys, xs = np.nonzero(ok)
    if len(ys) < 4000:
        return None
    pick = np.random.default_rng(1).choice(len(ys), 600, replace=False)
    ys, xs = ys[pick], xs[pick]
    n = head.n[:m].copy()  # cloth spans what is hollow: the way it faces is that of the body within some centimetres
    near = [np.bincount(head.base_tris.ravel(), np.repeat(n[head.base_tris].sum(1)[:, c], 3), m) for c in range(3)]
    for _ in range(40):
        n = np.stack(near, 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        near = [np.bincount(head.base_tris.ravel(), np.repeat(n[head.base_tris].sum(1)[:, c], 3), m) for c in range(3)]
    t = tris[tid[ys, xs]]
    way = n[t].mean(1)
    return head.base[t].mean(1) + 0.008 * way, way / np.linalg.norm(way, axis=1, keepdims=True), scene(cv2.GaussianBlur(im, (0, 0), 10))[ys, xs]


def light_of(rgb: np.ndarray, cam: dict, head: Head, *, count: int = 4000, ways_: int = 400, smooth: float = 0.03, cloth: float | None = None, say=print) -> dict:
    """The same answer as `portrait.light_of`: a lamp, and a sphere of light round the person. head.shine: strength and roughness of the shine at every point.
    cloth: how much light the grey shirt throws back that somebody wears in their portraits; with it the shirt has a say in the light. Without it the answer says, under `cloth`, how
    much that would be if the skin alone were right: the middle over all portraits is then the shirt's own."""
    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth

    H = 1400
    im = cv2.resize(rgb, (round(H * rgb.shape[1] / rgb.shape[0]), H), interpolation=cv2.INTER_AREA)
    W = im.shape[1]
    right, up, back, eye = (np.array(cam[k]) for k in ("right", "up", "back", "position"))
    view = CameraModel(cam_pos=eye, right=right, up=up, fwd=-back, width=W, height=H, camera_mode="pinhole", fx=H / 2 / np.tan(np.radians(cam["fov_y_deg"] / 2)), cx=W / 2, cy=H / 2)
    tris = head.tris[head.near[head.tris].all(1)]
    tid, _ = rasterize_triangle_id_and_depth(head.x, tris, view)
    ok = tid >= 0
    ok[ok] = head.plain[tris[tid[ok]]].all(1)
    lab = cv2.cvtColor(cv2.GaussianBlur(im, (0, 0), 2.0).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)  # only what looks like skin; a sheen is pale but not another hue
    hue, chroma = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])), np.hypot(lab[..., 1], lab[..., 2])
    h0, c0 = np.median(hue[ok]), np.median(chroma[ok])
    ok &= (np.abs(hue - h0) < 25) & (chroma < 1.7 * c0) & (chroma > 0.25 * c0)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(ok)
    pick = np.random.default_rng(0).choice(len(ys), min(count, len(ys)), replace=False)
    ys, xs = ys[pick], xs[pick]
    t = tris[tid[ys, xs]]
    p, n, colour, shine = head.x[t].mean(1), head.n[t].mean(1), head.colour[t].mean(1) - F0, head.shine[t].mean(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    v = (eye - p) / np.linalg.norm(eye - p, axis=1, keepdims=True)
    seen = scene(cv2.GaussianBlur(im, (0, 0), 1.5))[ys, xs]
    small = head.trunk[: len(head.base)][head.base_tris].all(1)
    shirt = cloth_in(im, view, head)
    if shirt is None:
        return as_lamp(solve(p, n, v, seen, colour, shine, head.base, head.base_tris[small], head.middle, 0.5, ways_=ways_, smooth=smooth), say)
    q, m, grey = shirt
    share = np.r_[np.ones(len(p)), np.full(len(q), (CLOTH if cloth else 1e-6) * len(p) / len(q))]
    toward = (eye - q) / np.linalg.norm(eye - q, axis=1, keepdims=True)
    got = solve(np.r_[p, q], np.r_[n, m], np.r_[v, toward], np.r_[seen, grey], np.r_[colour, np.full((len(q), 3), cloth or 0.4)], np.r_[shine, np.tile([0.0, 0.5], (len(q), 1))],
                head.base, head.base_tris[small], head.middle - [0, 0.12, 0], 0.8, ways_=ways_, smooth=smooth, share=share)
    k = len(p)
    ratio = float(np.median((grey @ TO_Y) / np.maximum(got.model[k:] @ TO_Y, 1e-6)))
    tint = np.median(got.model[k:] / np.maximum(got.model[k:] @ TO_Y, 1e-6)[:, None] * (grey @ TO_Y)[:, None] / np.maximum(grey, 1e-6), 0)
    say(f"[light] the shirt: ours {1 / ratio:.2f} times as light as the photograph, its red, green and blue {np.round(tint, 3).tolist()} times")
    keep = SimpleNamespace(**{a: (b[:k] if a in ("A", "B", "seen", "model", "off", "share") else b) for a, b in vars(got).items()})
    return as_lamp(keep, say) | {"cloth": round((cloth or 0.4) * ratio, 4)}


def solve(p: np.ndarray, n: np.ndarray, v: np.ndarray, seen: np.ndarray, colour: np.ndarray, shine: np.ndarray, base: np.ndarray, base_tris: np.ndarray, middle: np.ndarray, wide: float, *,
          ways_: int = 400, smooth: float = 0.03, rounds: int = 7, share: np.ndarray | None = None) -> SimpleNamespace:
    """Light from every direction that makes these points look as they are `seen`. base, base_tris: what stands in the light, seen from each direction in a square `wide` metres
    across, round `middle`. share: how much each point counts."""
    from scipy.optimize import lsq_linear
    from scipy.spatial import cKDTree

    from ..sparse_multires import CameraModel, rasterize_triangle_id_and_depth

    D = ways(ways_)
    one, cell = 4 * np.pi / len(D), float(np.sqrt(4 / len(D)))  # steradians to a direction, and half the angle it is wide
    A, (B, B_room) = np.maximum(n @ D.T, 0) * one / np.pi, (q * one for q in lobes(n, v, D, shine[:, 0] * 1.0, shine[:, 1], cell / 2))
    skin = shine[:, 0] > 0
    all_round, px, slack = A.sum(1), 300 if wide < 0.6 else 480, 0.004 * max(1, wide)
    for j, d in enumerate(D):  # a depth picture from each direction says who stands in the light
        side = np.cross([0, 1, 0], d)
        side = side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-3 else np.array([1.0, 0, 0])
        c = CameraModel(cam_pos=middle + max(1.0, wide) * d, right=side, up=np.cross(d, side), fwd=-d, width=px, height=px, camera_mode="ortho", cx=px / 2, cy=px / 2, ortho_scale_m=wide)
        _, z = rasterize_triangle_id_and_depth(base, base_tris, c)
        q, far = c.project(p + slack * n)
        a, b = np.clip(np.rint(q[:, 0]).astype(int), 0, px - 1), np.clip(np.rint(q[:, 1]).astype(int), 0, px - 1)
        z = np.where(np.isfinite(z) & (z > 0), z, 9.0)
        clear = far < z[b, a] + slack
        A[:, j] *= clear
        B[:, j] *= clear
        B_room[:, j] *= clear
    back = (all_round - A.sum(1))[:, None] * BOUNCE * A[skin].mean(0)  # skin in the way throws light back, in its own colour, see portrait.light_of
    per = [A + back * colour[skin, c].mean() for c in range(3)]
    A += back * float((colour[skin] @ TO_Y).mean())
    of_lamp = B.copy()
    near = cKDTree(D).query(D, k=7)[1][:, 1:]
    rows = np.repeat(np.arange(len(D)), 6)
    S = np.zeros((len(rows), len(D)))
    S[np.arange(len(rows)), rows], S[np.arange(len(rows)), near.ravel()] = 1, -1
    shy = 0.01 + 0.12 * np.clip(-D[:, 1] + 0.1, 0, 1)
    share = np.ones(len(p)) if share is None else share / share.mean()
    level, tint, w = seen.mean(0), np.ones((len(D), 3)), share.copy()
    # A face sees nothing of what comes from above and behind, so the answer had next to no light there and a dark crown under it. But a floor only throws back what falls on it:
    # if more comes from below than FROM_FLOOR allows, there is light from above that this skin does not see, and that is where it is put.
    floor, held, Y = np.maximum(-D[:, 1], 0) - FROM_FLOOR * np.maximum(D[:, 1], 0), False, None
    for _ in range(rounds):
        M = np.concatenate([(per[c] * colour[:, c : c + 1] + B) * tint[:, c] / level[c] for c in range(3)])
        k = np.sqrt((M**2).sum(0).mean())
        held = held or (Y is not None and floor @ Y > 0)
        more = [0.15 * np.sqrt(M.shape[0]) * floor[None] / max(np.abs(D[:, 1]) @ Y, 1e-9)] if held else []
        Y = lsq_linear(np.vstack([M * np.tile(w, 3)[:, None], smooth * k * S, np.diag(shy * k), *more]), np.concatenate([(seen / level).T.ravel() * np.tile(w, 3), np.zeros(len(S) + len(D) + len(more))]), bounds=(0, np.inf), max_iter=60).x
        # The colour of the light: one for the lamp, one for all the rest, and one that this goes over into on the side away from the lamp, where hair, clothes and walls send
        # warm light into the shade. All held near white, because skin lit by skin is warm by itself. (Free to change toward the lamp as well, it turned cold there: the
        # white of the shine is taken for the colour of light.)
        heat = np.array([Y[(D @ d) > np.cos(np.radians(22))].sum() for d in D])
        lamp_side = (D @ D[heat.argmax()]) > np.cos(np.radians(40))
        B = np.where(lamp_side, of_lamp, B_room)  # what is bright and small is mirrored more than what is bright all round
        flat = D[heat.argmax()] * [1, 0, 1]
        away = np.clip(-(D @ flat) / max(np.linalg.norm(flat), 1e-6), 0, 1)
        for c in range(3):
            rest = Y * ~lamp_side
            G = (per[c] * colour[:, c : c + 1] + B) @ np.column_stack([Y * lamp_side, rest, rest * away]) / level[c]
            hold = np.array([0.15 * (G[:, 0] ** 2).sum(), 0.15 * (G[:, 1] ** 2).sum(), SLOPE * (G[:, 1] ** 2).sum()]) + 1e-9
            a, b, g = np.linalg.solve((G * w[:, None]).T @ G + np.diag(hold), (G * w[:, None]).T @ (seen[:, c] / level[c]) + hold * [1, 1, 0])
            tint[:, c] = np.where(lamp_side, np.clip(a, 0.5, 1.8), np.clip(b + away * g, 0.4, 2.2))
        tint /= (tint @ TO_Y)[:, None]
        model = np.column_stack([(per[c] * colour[:, c : c + 1] + B) @ (Y * tint[:, c]) for c in range(3)])
        off = np.sqrt((((model - seen) / level) ** 2).mean(1))
        w = share / (1 + (off / 0.10) ** 2)
    return SimpleNamespace(D=D, Y=Y, tint=tint, one=one, A=A, B=B, seen=seen, model=model, off=off, lamp_side=lamp_side, share=share)


def as_lamp(s: SimpleNamespace, say=print) -> dict:
    """What `solve` found, as the page wants it: a lamp, and a sphere of light round the person."""
    D, Y, tint, one, A, B, seen, model, off, lamp_side = s.D, s.Y, s.tint, s.one, s.A, s.B, s.seen, s.model, s.off, s.lamp_side
    bright = seen @ TO_Y
    mirrored = B @ Y / np.maximum(model @ TO_Y, 1e-6)
    top = bright > np.quantile(bright, 0.95)
    dim = bright < np.quantile(bright, 0.25)
    say(f"[light] in the darkest quarter red, green and blue of the model are {np.exp(np.median(np.log(np.maximum(model[dim], 1e-4) / np.maximum(seen[dim], 1e-4)), 0)).round(3)} of the photograph's")
    say(f"[light] off by {np.median(off):.1%}, in the brightest twentieth {np.median(off[top]):.1%}; mirrored {np.median(mirrored):.1%} of the light, there {np.median(mirrored[top]):.1%}; lamp {tint[lamp_side][0].round(3)}, light from the " + ", ".join(f"{k} {np.average(tint, axis=0, weights=(~lamp_side) * (D @ np.array(d) > 0.6) + 1e-9).round(2)}" for k, d in {"left": (-1.0, 0, 0), "right": (1.0, 0, 0), "front": (0, 0, 1.0), "above": (0, 1.0, 0), "below": (0, -1.0, 0)}.items()) + f"; brightest direction {Y.max() / Y.mean():.1f} times the average")
    # The brightest patch becomes a lamp, because only a lamp throws a clear shadow; what is left surrounds the person.
    heat = np.array([Y[(D @ d) > np.cos(np.radians(22))].sum() for d in D])
    peak = D[np.where(D[:, 1] > 0.05, heat, 0).argmax()]
    patch = (D @ peak) > np.cos(np.radians(24))
    floor = np.median(Y[~patch])
    more = np.where(patch, np.maximum(Y - floor, 0), 0)
    if (A @ more).sum() < 0.06 * (A @ Y).sum():
        more = more * 0
    lum = float(more.sum() * one)
    aim = (D * (more if lum else Y)[:, None]).sum(0)
    aim /= max(np.linalg.norm(aim), 1e-9)
    off_axis = np.degrees(np.arccos(np.clip(D @ aim, -1, 1)))
    half = 2**0.5 * float(np.sqrt((more * off_axis**2).sum() / more.sum())) if lum else 9.0
    sky = np.where(patch, np.minimum(Y, floor), Y) if lum else Y
    v_, u = np.meshgrid((np.arange(24) + 0.5) / 24 * np.pi - np.pi / 2, (np.arange(48) + 0.5) / 48 * 2 * np.pi - np.pi, indexing="ij")
    G = np.stack([np.cos(v_) * np.sin(u), np.sin(v_), np.cos(v_) * np.cos(u)], -1).reshape(-1, 3)
    share = np.exp((G @ D.T - 1) * len(D) / 4)
    dome = (share @ (sky[:, None] * tint)) / share.sum(1, keepdims=True)
    return {"key": {"az": float(np.degrees(np.arctan2(aim[0], aim[2]))), "el": float(np.degrees(np.arcsin(aim[1]))), "colour": tint[int((D @ aim).argmax())].round(3).tolist(), "E": round(lum, 3), "wide": round(float(np.clip((half / 0.35) ** 0.5, 1, 9)), 1)},
            "dome": {"width": 48, "height": 24, "half": base64.b64encode(dome.astype(np.float16).tobytes()).decode()}, "left_over": round(float(np.median(off)), 3)}


# How many points of each part say what light falls on a whole figure: the face knows most about the lamp, the feet about the ceiling.
OF_EACH = {"face": 2600, "neck": 500, "chest": 600, "upper arm": 400, "forearm": 400, "hand": 200, "thigh": 600, "shin": 600, "foot": 400}
FLOOR, TOP = 0.10, 0.88  # between these shares of a person's height the page lets light fall off (web/lab/stage.js, lens.js)


def light_on_figure(ws: Path, tag: str, baked: str, cam: dict, *, match: str = "master", smooth: float = 0.03, say=print) -> dict:
    """The light of a photograph from head to foot, from all the skin it shows. A face alone cannot tell light from the ceiling from light that comes back from the floor, and nothing
    about how much less of it reaches the feet: this looks for `fall`, the share of the light that is left on the floor, as well. The sculpt stands as `match.py` found it in the
    photograph; the answer is turned into the page's room, where `cam` is the camera."""
    from . import basewear
    from .detail import Fine
    from .model import Skin
    from .skin import Body, shown
    from .skin_origin import joint_shares, stand
    from .texture import beside_eyes, fine_uv

    skin, body = Skin(), Body()
    fine, x = Fine(skin), np.load(ws / tag / "detail_rest.npy")
    s, m0 = stand(skin, fine, x, ws / "match" / match), len(skin.index)
    rgb = np.asarray(Image.open(s.picture).convert("RGB"))
    im = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), max(0.8, 2.0 / (s.mm / rgb.shape[0])))
    spot = np.clip(np.rint(s.spot * rgb.shape[0] - 0.5).astype(int), 0, [rgb.shape[1] - 1, rgb.shape[0] - 1])
    seen, plain = scene(im)[spot[:, 1], spot[:, 0]], cv2.cvtColor(np.clip(im[spot[:, 1], spot[:, 0]], 0, 255)[None] / 255, cv2.COLOR_RGB2LAB)[0]
    uv = np.zeros((len(x), 2))
    uv[fine.quads] = fine_uv(skin, fine)
    of = fine.P @ joint_shares(skin)
    ok = (s.trust > 0.35) & (basewear.pattern(basewear.style_of(ws))[2] < -0.012) & (beside_eyes(skin, x) > 0.5) & (fine.P @ (np.asarray(body.lip) | np.asarray(body.face["brow"])).astype(np.float64) < 0.05)
    hue, chroma = np.degrees(np.arctan2(plain[:, 2], plain[:, 1])), np.hypot(plain[:, 1], plain[:, 2])
    h0, c0 = np.median(hue[ok]), np.median(chroma[ok])
    ok &= (np.abs(hue - h0) < 30) & (chroma < 2.0 * c0) & (chroma > 0.3 * c0)
    draw, pick, share = np.random.default_rng(0), [], []
    for i, count in enumerate(OF_EACH.values()):
        there = np.flatnonzero(ok & (of[:, i] > 0.6))
        if len(there):
            got = draw.choice(there, min(count, len(there)), replace=False)
            pick.append(got)
            share.append(np.full(len(got), count / len(got)))
    pick, share = np.concatenate(pick), np.concatenate(share)
    c = json.loads((ws / "match" / match / "camera.json").read_text())
    here = np.stack([np.array(c[k], float) for k in ("right", "up", "toward")])
    toward = np.broadcast_to(here[2], (len(pick), 3))
    n = s.n[pick] / np.linalg.norm(s.n[pick], axis=1, keepdims=True)
    colour, shine = shown(baked, uv[pick]) - F0, np.asarray(fine.P[pick] @ body.shine) / [0.25, 1]
    base, middle = s.y[:m0], (s.y[:m0].min(0) + s.y[:m0].max(0)) / 2
    low, high = s.y[:m0, 1].min(), s.y[:m0, 1].max()
    up = np.clip(((s.y[pick, 1] - low) / (high - low) - FLOOR) / (TOP - FLOOR), 0, 1)
    up = up * up * (3 - 2 * up)
    run = lambda fall, k, **more: solve(s.y[pick[k]], n[k], toward[k], seen[pick[k]] / (fall + (1 - fall) * up[k])[:, None], colour[k], shine[k], base, skin.tris, middle, 2.1, smooth=smooth, share=share[k], **more)
    few, tried = np.sort(draw.choice(len(pick), min(1500, len(pick)), replace=False)), {}
    for fall in (1.0, 0.85, 0.7, 0.55, 0.4):
        r = run(fall, few, ways_=160, rounds=4)
        tried[fall] = float((r.share * np.minimum(r.off, 0.4)).sum() / r.share.sum())
    keys, left = np.array(sorted(tried)), np.array([tried[k] for k in sorted(tried)])
    i = int(np.clip(left.argmin(), 1, len(keys) - 2))
    a, b, _ = np.polyfit(keys[i - 1 : i + 2], left[i - 1 : i + 2], 2)
    fall = float(np.clip(-b / (2 * a) if a > 0 else keys[left.argmin()], keys[0], 1))
    say(f"[light] on the floor {fall:.2f} of the light is left that falls on the head; unexplained with " + ", ".join(f"{k}: {v:.1%}" for k, v in sorted(tried.items())))
    found = run(fall, np.arange(len(pick)))
    # From the photograph's room into the page's: the same directions, seen from the camera.
    found.D = found.D @ here.T @ np.stack([np.array(cam[k], float) for k in ("right", "up", "back")])
    lamp = as_lamp(found, say)
    for i, part in enumerate(OF_EACH):
        k = of[pick, i] > 0.6
        if k.sum() > 20:
            say(f"[light]   {part}: ours {np.exp(np.median(np.log(np.maximum(found.model[k] @ TO_Y, 1e-4) / np.maximum(found.seen[k] @ TO_Y, 1e-4)))):.2f} times as light as the photograph")
    return lamp | {"fall": round(fall, 3)}


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("ws", type=Path)
    a.add_argument("--tag", required=True)
    a.add_argument("--targets", type=Path, required=True, help="targets.json of portrait.py: pictures and cameras")
    a.add_argument("--skin", required=True, help="the finished skin to read the light with")
    a.add_argument("--only", help="names of pictures, joined by commas")
    a.add_argument("--whole", help="the picture from head to foot that `match.py` has read; for controls.json")
    a.add_argument("--smooth", type=float, default=0.03)
    a.add_argument("--out", type=Path, required=True)
    o = a.parse_args()
    from .detail import Fine
    from .model import Skin
    from .skin import Body

    skin, body = Skin(), Body()
    head = Head(o.ws, o.tag, skin, o.skin)
    head.shine = np.asarray(Fine(skin).P @ body.shine)
    head.shine[:, 0] /= 0.25  # the page's 1 (write_shared)
    book, found = json.loads(o.targets.read_text()), {}
    for name, e in book.items():
        if o.only and name not in o.only.split(","):
            continue
        rgb = np.asarray(Image.open(o.targets.parent / e["picture"]).convert("RGB"))
        if name == o.whole:
            lamp = light_on_figure(o.ws, o.tag, o.skin, e["camera"], smooth=o.smooth)
        else:
            lamp = light_of(rgb, e["camera"], head, smooth=o.smooth)
        found[name] = room_behind(lamp, e["camera"], backdrop_of(rgb))
        print(f"[light] {name}: lamp from {lamp['key']['az']:.0f} deg round and {lamp['key']['el']:.0f} up, E {lamp['key']['E']}, wide {lamp['key']['wide']}", flush=True)
    o.out.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
