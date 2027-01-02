"""Give the face the form it has in the portraits with hair.

    python -m thrum_pipeline.sculpt.joint.form workspace/joint/ciara-new --tag v1 --sheet <run of sheet 1> [--look folder] <portraits with hair ...>

A sculpt follows the heads of sheet 1, and those are shaved. MiniMax draws a shaved head rounder than the same person with their hair: eyes, nose, mouth and
outline stay where they were, but the hollow under the cheekbone fills up. Then every part of the finished face looks right and the whole looks like a doll.

How a face bends is read by one network in both pictures, the portrait with hair and the shaved head seen from the same side. Whatever the network reads wrongly
it reads wrongly in both, so only the difference is used, and only what is wider than about a centimetre. From it comes how far the skin has to go in or out.
Eyes, brows, lips, nostrils and ears stay where they are: lids, lashes and teeth are fitted to them.

It has to pass a test: each portrait must ask for what the others ask for, wherever both see the skin. The sculpt itself (detail_rest.npy) stays as
it was, for the skin is taken from the shaved heads and has to be laid onto the head they show. What is published is form_rest.npy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

# Our own head, photographed by the page with and without its hair, has one and the same form. Read by this step it would go out .6 mm at the angle of the jaw, where hair lay over it, and .2 mm
# or less in the hollow of the cheeks, for which the portraits of the first person asked 1.8 mm inward.
ALIKE = 0.5  # so much every portrait has to say the same as the others: the correlation of what they ask for
SAME_SIDE = {"hair_front": "head_front", "hair_front_west": "head_front_left", "hair_front_east": "head_front_right"}  # a portrait's name ends so; the shaved head that looks the same way
WINDOW = 300.0  # mm: how high the piece of a picture is that the network sees
SOFT = 1.5  # mm by which its answer is blurred before it is read at a point of the skin
EDGE = 0.35  # skin that turns away further than this (the cosine) says nothing: near an outline a shift of half a millimetre looks like a bend
BROAD = 2.5  # mm: a wave of the skin that is 2 pi times as long comes out at half its height, longer ones nearly whole
ROUNDS = 3  # keeping to what is broad also makes it shallower: what is left over is asked for again
MOST = 4.0  # mm that the skin goes in or out at most
LOOKS = (0, 0, 1.0), (7, -5, 0.92), (-6, 6, 1.08)  # the network's answer trembles with the cut: the mean of three, shifted by so many mm and of so many times the size


def shown(folder: Path) -> Path:
    """The file with the head as everybody sees it: in the form of the portraits with hair where that has been read, else as sculpted."""
    return next(f for f in (folder / "form_rest.npy", folder / "detail_rest.npy", folder / "refined_rest.npy") if f.is_file())


def turned(a: np.ndarray, b: np.ndarray, w: np.ndarray, rounds: int = 8, near: float = np.radians(4)) -> np.ndarray:
    """The turn that brings the directions a onto b, told by the many that then agree and not by the few that do not."""
    R, v = np.eye(3), w
    for _ in range(rounds):
        u, _, t = np.linalg.svd((a * v[:, None]).T @ b)
        R = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ t))]) @ t
        off = np.linalg.norm(a @ R - b, axis=1)
        v = w / (1 + (off / near) ** 2)
    return R


def heights(x: np.ndarray, edges: np.ndarray, change: np.ndarray, sure: np.ndarray, may: np.ndarray, broad: float = BROAD) -> np.ndarray:
    """How far each point goes out along its normal, in the unit of x, so that the normals change by `change` where they are sure.

    A skin that rises toward one side leans to the other: the way up between two points is minus the change of the normal along the way. may: 0 where nothing moves."""
    n, (i, j) = len(x), edges.T
    e = x[j] - x[i]
    far = np.linalg.norm(e, axis=1)
    G = sp.csr_matrix((np.r_[-1 / far, 1 / far], (np.r_[np.arange(len(e)), np.arange(len(e))], np.r_[i, j])), (len(e), n))
    want = -(0.5 * (change[i] + change[j]) * e).sum(1) / far
    w = np.minimum(sure[i], sure[j])
    step = np.median(far)
    ring = sp.csr_matrix((np.ones(2 * len(e)), (np.r_[i, j], np.r_[j, i])), (n, n))
    bend = (sp.diags(1 / np.maximum(np.asarray(ring.sum(1)).ravel(), 1)) @ ring - sp.identity(n)) * (4 / step**2)
    hold = ((1 - may) / np.maximum(may, 0.02) / (4 * step)) ** 2
    A = G.T @ sp.diags(w + 0.02) @ G + (broad**2) * (bend.T @ bend) * max(w.mean(), 0.05) + sp.diags(hold + 1e-3 / (30 * step) ** 2)
    return spsolve(A.tocsc(), G.T @ (w * want))


def leaning(x: np.ndarray, normals: np.ndarray, edges: np.ndarray, d: np.ndarray) -> np.ndarray:
    """How the normals change when every point goes out by d: minus the slope of d over the skin, by least squares over the edges at each point."""
    i, j = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    e, up = x[j] - x[i], d[j] - d[i]
    e = e - (e * normals[i]).sum(1, keepdims=True) * normals[i]
    H, g = np.zeros((len(x), 3, 3)), np.zeros((len(x), 3))
    np.add.at(H, i, e[:, :, None] * e[:, None, :]), np.add.at(g, i, e * up[:, None])
    H += normals[:, :, None] * normals[:, None, :] * np.trace(H, axis1=1, axis2=2)[:, None, None] + 1e-18 * np.eye(3)
    return -np.linalg.solve(H, g[..., None])[..., 0]


class Reader:
    """Which way everything in a picture faces, and which of it is bare skin of the face."""

    def __init__(self) -> None:
        import torch
        import transformers
        from huggingface_hub import snapshot_download

        from .estimate import Sapiens
        from .filmed import SEG_HERE

        self.net, self.torch = Sapiens("normal", "1b"), torch
        path = snapshot_download(SEG_HERE[0], revision=SEG_HERE[1], local_files_only=True, allow_patterns=["*.json", "model*.safetensors*"])
        self.parts = transformers.Sapiens2ForSemanticSegmentation.from_pretrained(path, dtype=torch.float16, local_files_only=True).to(self.net.device).eval()

    def __call__(self, rgb: np.ndarray, middle: np.ndarray, mm: float) -> tuple[np.ndarray, np.ndarray]:
        """Normals in the camera's own frame (x right, y up, z toward it), and 1 where skin of face or neck is. mm: how large a pixel is there."""
        from .estimate import MEAN, NET_H, NET_W, STD

        size, rgb = rgb.shape[1::-1], rgb.astype(np.float32)
        out = np.zeros((*rgb.shape[:2], 3), np.float32)
        for right, down, big in LOOKS:
            high = WINDOW * big / mm
            n, M = self.net.crop(rgb, middle[0] + right / mm - 0.375 * high, middle[1] + down / mm - high / 2, high)
            out += cv2.warpAffine(n, M, size, flags=cv2.INTER_LINEAR)
        high = WINDOW / mm
        s = high / NET_H
        M = np.array([[s, 0, middle[0] - 0.375 * high + 0.5 * s - 0.5], [0, s, middle[1] - high / 2 + 0.5 * s - 0.5]], np.float32)
        cut = cv2.warpAffine(cv2.GaussianBlur(rgb, (0, 0), 0.45 * s) if s > 1.2 else rgb, M, (NET_W, NET_H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        x = self.torch.from_numpy(((cut / 255 - MEAN) / STD).transpose(2, 0, 1)[None]).to(self.net.device, self.torch.float16)
        with self.torch.inference_mode():
            y = self.parts(pixel_values=x).logits.float()
            y = self.torch.nn.functional.interpolate(y, size=(NET_H, NET_W), mode="bilinear", align_corners=False)[0].argmax(0).cpu().numpy()
        r = round(25 / WINDOW * NET_H)  # its classes have no names; that of the skin is what most of the middle of a face is
        skin = np.bincount(y[NET_H // 2 - r : NET_H // 2 + r, NET_W // 2 - r : NET_W // 2 + r].ravel()).argmax()
        skin = cv2.warpAffine((y == skin).astype(np.float32), M, size, flags=cv2.INTER_LINEAR)
        return out / np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6), skin

    def close(self) -> None:
        del self.parts
        self.net.close()


def at_points(im: np.ndarray, uv: np.ndarray) -> np.ndarray:
    return cv2.remap(im, (uv[None, :, 0] - 0.5).astype(np.float32), (uv[None, :, 1] - 0.5).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[0]


def seen(read: Reader, rgb: np.ndarray, cam: dict, x: np.ndarray, n: np.ndarray, tris: np.ndarray, middle: np.ndarray, bare: bool) -> dict:
    """What one picture says at every point of the head: `take(shift)` gives the normals there in the body's own frame, `w` how well each point is seen."""
    from .down import camera_of, in_sight, through, unit

    c, size = camera_of({"camera": cam}), rgb.shape[1::-1]
    uv, z = through(c, x, size)
    mm = 1000 * 2 * float(z[np.linalg.norm(x - middle, axis=1).argmin()]) * np.tan(np.radians(c[4] / 2)) / size[1]
    (at,), _ = through(c, middle[None], size)
    N, skin = read(rgb, at, mm)
    N = cv2.GaussianBlur(N, (0, 0), SOFT / mm)
    R = np.stack(c[1:4])
    w = np.clip((in_sight(x, n, tris, uv, z, unit(c[0] - x), size) - EDGE) / 0.4, 0, 1)
    if not bare:  # hair lies over the face: skin is only what the picture shows as skin, some millimetres in from the hair
        r = max(1, round(3.0 / mm))
        w = w * np.clip(at_points(cv2.erode(skin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))), uv), 0, 1)

    def take(shift=(0.0, 0.0)) -> np.ndarray:
        v = at_points(N, uv + np.array(shift) / mm)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6) @ R

    return {"take": take, "w": w, "mm": mm}


def said(hair: dict, bald: dict, ruler: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """How the normals of the portrait with hair differ from those of the shaved head, and how sure that is.

    A camera is found from points of the face and may be half a millimetre off, and on a nose that alone turns a normal by degrees. So the picture is moved until the parts
    with the most relief (`ruler`) fit best, and turned until most of the face looks the same way."""
    b, w = bald["take"](), np.sqrt(hair["w"] * bald["w"])
    use = (ruler > 0.5) & (w > 0.2)

    def off(shift) -> float:
        a = hair["take"](shift)
        v = a[use] @ turned(a[use], b[use], w[use]) - b[use]
        return float(np.average(np.minimum(np.linalg.norm(v, axis=1), 0.35), weights=w[use]))

    best = np.zeros(2)
    for step, k in ((0.6, 3), (0.2, 3)):
        grid = [best + step * np.array([i, j]) for i in range(-k, k + 1) for j in range(-k, k + 1)]
        best = min(grid, key=off)
    a, on = hair["take"](best), w > 0.05
    R = turned(a[on], b[on], w[on])
    return (a @ R - b), w, {"moved_mm": np.round(best, 2).tolist(), "turned_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2), "ruler": [round(off((0, 0)), 3), round(off(best), 3)]}


def where(skin, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the face may move, from 0 to 1, and which parts say how two pictures lie on one another: nose, lips and the rims of the eyes."""
    g = lambda *names: np.max([np.asarray(skin.groups[k], float) for k in names], 0) > 0.5
    both = lambda k: ("left_" + k, "right_" + k)
    eyes, brows, lips, ears = g(*both("orbital_region")), g(*both("brow_region")), g("upper_lip", "lower_lip"), g("ears")
    pits = np.asarray(skin.cavity) & g("nose_region") | np.asarray(skin.cavity) & (np.abs(x[:, 0]) < 0.02) & (x[:, 2] > x[lips][:, 2].min())
    far = lambda m, a, b: np.clip((cKDTree(x[m]).query(x)[0] * 1000 - a) / (b - a), 0, 1) if m.any() else np.ones(len(x))
    lids = eyes & (cKDTree(x[np.asarray(skin.groups["eyes"], float) > 0.5]).query(x)[0] < 0.006)
    lids = lids if lids.any() else eyes
    face = g("hockey_mask", "chin_region", *both("parotid_region"), *both("temple_region"))
    eye = x[lids].mean(0)
    may = (1 - np.clip(cKDTree(x[face]).query(x)[0] * 1000 / 22, 0, 1)) * far(lids, 7, 18) * far(brows, 3, 12) * far(lips, 2, 9) * far(ears, 3, 14) * far(pits, 3, 10)
    # Not the forehead: hair beside it makes the network see it .3 mm further out, which is all that the portraits ask for there.
    may = may * np.clip((eye[1] + 0.012 - x[:, 1]) / 0.02, 0, 1) * (x[:, 1] > eye[1] - 0.16) * ~np.asarray(skin.cavity)
    return may, (g("nose_region") | lips | lids) & ~np.asarray(skin.cavity)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ws", type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sheet", type=Path, required=True, help="the run of sheet 1 whose heads the sculpt was made from")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--look", type=Path, help="a folder for a picture of what changes")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("portraits", nargs="+", type=Path)
    o = ap.parse_args()
    from ..sparse_multires import compute_vertex_normals
    from .detail import Fine
    from .model import Skin
    from .portrait import face_points, of_the_sheet, solve

    skin, out = Skin(), o.ws / o.tag
    fine, full = Fine(skin), np.load(out / "detail_rest.npy")
    x = full[: len(skin.index)].astype(np.float64)
    n = compute_vertex_normals(x, skin.tris)
    may, ruler = where(skin, x)
    eye = x[np.asarray(skin.groups["left_orbital_region"], float) > 0.5].mean(0)
    head = x[:, 1] > eye[1] - 0.26
    middle = np.array([0.0, eye[1] - 0.035, eye[2] - 0.005])
    e = np.vstack([skin.quads[:, [i, (i + 1) % 4]] for i in range(4)])
    e = np.unique(np.sort(e, 1), axis=0)
    e = e[head[e].all(1)]
    cams = of_the_sheet(o.ws, o.tag, o.sheet, skin, x)
    read, told = Reader(), {}
    for f in o.portraits:
        key = next((k for k in sorted(SAME_SIDE, key=len, reverse=True) if f.stem.endswith(k)), None)
        if key is None or SAME_SIDE[key] not in cams:
            print(f"[form] {f.name}: no shaved head looks the same way, left out")
            continue
        rgb, bald = np.asarray(Image.open(f).convert("RGB")), np.asarray(Image.open(o.sheet / "maps/body" / f"{SAME_SIDE[key]}_picture.png").convert("RGB"))
        i, uv, sigma = face_points(rgb, skin)
        i, uv, sigma = (v[ruler[i]] for v in (i, uv, sigma))
        cam = solve(x[i], uv, sigma, rgb.shape[1::-1])
        a, b = seen(read, rgb, cam, x, n, skin.tris, middle, False), seen(read, bald, cams[SAME_SIDE[key]], x, n, skin.tris, middle, True)
        change, sure, how = said(a, b, ruler)
        told[key] = change, sure * head * (may > 0), how
        print(f"[form] {f.name} beside {SAME_SIDE[key]}: camera {cam['face_mm'][0]} mm off, moved {how['moved_mm']} mm and turned {how['turned_deg']} deg, "
              f"nose and lips {np.degrees(how['ruler'][0]):.1f} > {np.degrees(how['ruler'][1]):.1f} deg apart", flush=True)
    read.close()
    if not o.dry and (out / "form_rest.npy").is_file():  # of an older sculpt, or laid onto the casting picture since (onto_cast.py), which has to be done again after this
        (out / "form_rest.npy").replace(out / "form_rest_before.npy")
    if len(told) < 2:
        (out / "form.json").write_text(json.dumps({"portraits": {k: v[2] for k, v in told.items()}, "agree": False}, indent=1))
        raise SystemExit("[form] at least two portraits with hair have to say the same; the face stays as the shaved heads show it")

    def together(names) -> np.ndarray:
        w = np.sum([told[k][1] for k in names], 0)
        change = np.sum([told[k][0] * told[k][1][:, None] for k in names], 0) / np.maximum(w, 1e-6)[:, None]
        d = np.zeros(len(x))
        on = np.flatnonzero(head)
        new = np.full(len(x), -1)
        new[on] = np.arange(len(on))
        X, E, left = x[on] * 1000, new[e], change[on]
        for _ in range(ROUNDS):
            d[on] += heights(X, E, left, np.clip(w[on], 0, 1), may[on])
            left = change[on] - leaning(X, n[on], E, d[on])
        return np.clip(d, -MOST, MOST)

    report, good = {}, []
    for k, (change, sure, how) in told.items():
        rest = [m for m in told if m != k]
        mine, others = together([k]), together(rest)
        w = sure * np.clip(np.sum([told[m][1] for m in rest], 0), 0, 1) * may  # only where both see the skin
        miss = lambda v: float(np.sqrt(np.average(v**2, weights=w)))
        c = np.cov(mine, others, aweights=w)
        report[k] = {"asks_mm": round(miss(mine), 2), "others_miss_it_by_mm": round(miss(mine - others), 2), "alike": round(float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])), 2), **how}
        good.append(report[k]["alike"] >= ALIKE)
        print(f"[form] {k}: asks for {report[k]['asks_mm']} mm, the others come within {report[k]['others_miss_it_by_mm']} of that where they see it too; alike {report[k]['alike']}", flush=True)
    d = o.strength * together(told)
    g = lambda *names: np.max([np.asarray(skin.groups[m], float) for m in names], 0) > 0.5
    areas = {m: round(float(np.median(d[g("left_" + m, "right_" + m)])), 2) for m in ("zygomatic_region", "cheek_region", "infraorbital_region", "parotid_region", "temple_region")} | {"chin_region": round(float(np.median(d[g("chin_region")])), 2)}
    print(f"[form] the skin goes in by up to {-d.min():.1f} mm and out by up to {d.max():.1f}; middle of each area {areas}")
    (out / "form.json").write_text(json.dumps({"portraits": report, "in_mm": round(float(-d.min()), 2), "out_mm": round(float(d.max()), 2), "areas_mm": areas, "strength": o.strength, "agree": all(good)}, indent=1))
    move = fine.P @ (d[:, None] * n / 1000)
    if o.look:
        o.look.mkdir(parents=True, exist_ok=True)
        np.savez(o.look / "form.npz", d=d, may=may, x=x, n=n, **{f"{k}_{m}": told[k][j] for k in told for j, m in ((0, "change"), (1, "sure"))})
    if o.dry:
        return
    if not all(good):
        raise SystemExit("[form] the portraits do not agree about this face; it stays as the shaved heads show it")
    np.save(out / "form_rest.npy", (full + move).astype(full.dtype))


if __name__ == "__main__":
    main()
