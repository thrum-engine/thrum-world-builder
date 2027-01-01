"""Read faces, hands and feet from close-ups instead of from the few hundred pixels a full-length photograph gives them.

A close-up is made from one photograph of the turnaround, so it shows the same part from the same camera, about nine
times larger. Its normals replace that photograph's over the part, after the small shift between the two pictures has
been measured and undone. Where the two disagree about the broad shape, the turnaround wins, because the body was solved
from it.

    python -m thrum_pipeline.sculpt.joint.closeup workspace/joint/ciara2 workspace/studies/pictures/ciara [--list]

`--list` only lists the sharp pictures for `refine`, which reads normals from them itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.linalg import spsolve

from ..normal_depth import decode_normal_map, encode_normal_map
from .estimate import Sapiens, add_crop
from .maps import _unit, extract_mask

SIZE = 2048  # a part is kept at this many pixels a side: about 0.15 mm each


def predict(net: Sapiens, rgb: np.ndarray, mask: np.ndarray, tile: float = 0.5) -> np.ndarray:
    """Normals of a square picture: all of it at once for the shape, then overlapping tiles for creases and nails.

    `tile` is a tile's height as a share of the picture's. The network must see what it looks at: on a head of known shape an ear came out
    4 degrees off with 200 to 260 mm in view, 6 with 140 and 11 with 90.
    """
    h = len(mask)
    ys, xs = np.nonzero(mask)
    whole = [(0.0, -h / 6, h / 0.75, False), (0.0, -h / 6, h / 0.75, True)]
    c = tile * h
    x0, x1, y0, y1 = xs.min() - 0.03 * h, xs.max() + 0.03 * h, ys.min() - 0.03 * h, ys.max() + 0.03 * h
    spots = lambda a, b, n: np.linspace(a, max(a, b - n), max(1, int(np.ceil((b - a - n) / (0.72 * n))) + 1)) if b - a > n else [(a + b - n) / 2]
    tiles = []
    for y in spots(y0, y1, c):
        for x in spots(x0, x1, 0.75 * c):
            box = mask[max(0, int(y)) : int(y + c), max(0, int(x)) : int(x + 0.75 * c)]
            if box.mean() > 0.12:
                tiles.append((float(x), float(y), float(c), False))
    layers = []
    for crops in (whole, tiles):
        acc, wsum = np.zeros((h, h, 3), np.float32), np.zeros((h, h), np.float32)
        for x, y, size, mirror in crops:
            if mirror:
                p, M = net.crop(rgb[:, ::-1].copy(), h - x - 0.75 * size, y, size)
                p, M = p[:, ::-1] * np.array([-1, 1, 1], np.float32), M.copy()
                M[0, 2] = x + 0.5 * M[0, 0] - 0.5
            else:
                p, M = net.crop(rgb, x, y, size)
            add_crop(acc, wsum, p, M)
        layers.append((acc / np.maximum(wsum, 1e-3)[..., None], np.clip(wsum, 0, 1)[..., None]))
    broad, (fine, got) = _unit(layers[0][0]), layers[1]
    q = h // 8
    on = cv2.resize(mask.astype(np.float32), (q, q), interpolation=cv2.INTER_AREA)[..., None]
    low = lambda n: cv2.resize(cv2.GaussianBlur(cv2.resize(n, (q, q), interpolation=cv2.INTER_AREA) * on, (0, 0), 0.02 * q) / np.maximum(1e-3, cv2.GaussianBlur(on[..., 0], (0, 0), 0.02 * q))[..., None], (h, h))
    fine = np.where(got > 0, fine, broad)
    n = _unit(broad + got * (fine - low(fine) - broad + low(broad)))
    n[..., 2] = np.maximum(n[..., 2], 0.02)
    return _unit(n)


def align(far: np.ndarray, near: np.ndarray, size: int = 320) -> tuple[np.ndarray, dict]:
    """Where each point of the photograph's part lies in the close-up, as a smooth shift in fractions of the frame.

    Both are normal maps with zeros off the figure. Small windows are matched, and each counts only in the directions
    its own creases and edges can fix. Between them the shift is as even as it can be.
    """
    a = cv2.GaussianBlur(cv2.resize(far, (size, size), interpolation=cv2.INTER_CUBIC), (0, 0), 1.0)
    b = cv2.GaussianBlur(cv2.resize(near, (size, size), interpolation=cv2.INTER_AREA), (0, 0), 1.6)
    step, half, reach = 16, 20, 8
    pad = half + reach + 1
    A, B = (np.pad(m, ((pad, pad), (pad, pad), (0, 0))) for m in (a, b))
    k = size // step
    n = k * k
    H, g = np.zeros((n, 2, 2)), np.zeros((n, 2))
    before = []
    for r in range(k):
        for c in range(k):
            y, x = pad + step // 2 + r * step, pad + step // 2 + c * step
            t = A[y - half : y + half + 1, x - half : x + half + 1]
            if (np.abs(t).sum(2) > 0.1).mean() < 0.35:
                continue
            d = cv2.matchTemplate(B[y - half - reach : y + half + reach + 1, x - half - reach : x + half + reach + 1], t, cv2.TM_SQDIFF)
            j, i = np.unravel_index(int(d.argmin()), d.shape)
            before.append(float(d[reach, reach] / t.shape[0] ** 2))
            j, i = np.clip(j, 2, 2 * reach - 2), np.clip(i, 2, 2 * reach - 2)
            v = d[j - 2 : j + 3, i - 2 : i + 3].ravel()
            gy, gx = (m.ravel() - 2.0 for m in np.mgrid[0:5, 0:5])
            q = np.linalg.lstsq(np.column_stack([gx * gx, gx * gy, gy * gy, gx, gy, np.ones(25)]), v, rcond=None)[0]
            h2 = np.array([[2 * q[0], q[1]], [q[1], 2 * q[2]]])
            w, U = np.linalg.eigh(h2)
            h2 = U @ np.diag(np.maximum(w, 0)) @ U.T
            peak = np.array([i, j], float) - reach + np.clip(-np.linalg.pinv(h2 + 1e-6 * np.eye(2)) @ q[3:5], -1.5, 1.5)
            noise = d.min() / 40 + 0.05
            H[r * k + c] = h2 / noise
            g[r * k + c] = H[r * k + c] @ peak
    # Neighbouring windows shift together, and a window that knows nothing follows them.
    e = np.array([(r * k + c, r * k + c + s) for r in range(k) for c in range(k) for s, ok in ((1, c + 1 < k), (k, r + 1 < k)) if ok])
    G = sparse.csr_matrix((np.concatenate([-np.ones(len(e)), np.ones(len(e))]), (np.tile(np.arange(len(e)), 2), np.r_[e[:, 0], e[:, 1]])), (len(e), n))
    typical = np.median([np.trace(m) for m in H if np.trace(m) > 0] or [1.0])
    K = sparse.kron(G.T @ G * typical * 1.5 + sparse.eye(n) * typical * 0.003, sparse.eye(2)) + sparse.block_diag(list(H))
    f = spsolve(K.tocsc(), g.ravel()).reshape(k, k, 2)
    flow = cv2.resize(f.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    gx, gy = np.meshgrid(np.arange(size, dtype=np.float32), np.arange(size, dtype=np.float32))
    warped = cv2.remap(b, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR)
    on = (np.abs(a).sum(2) > 0.5) & (np.abs(b).sum(2) > 0.5) & (np.abs(warped).sum(2) > 0.5)
    ones = lambda m: m[on] / np.maximum(1e-6, np.linalg.norm(m[on], axis=1, keepdims=True))
    turn = lambda m: float(np.degrees(np.median(np.arccos(np.clip((ones(a) * ones(m)).sum(1), -1, 1)))))
    far_off = np.linalg.norm(flow, axis=2)[on] / size
    return flow / size, {"shift": [round(float(np.percentile(far_off, p)), 4) for p in (50, 95)], "apart_deg": [round(turn(b), 1), round(turn(warped), 1)]}


def build(ws: Path, net: Sapiens, part: str, view: str, picture: Path, box: list[int], log=print) -> dict:
    """Write one close-up's normals on a finer grid of its own photograph. `box` is its x, y and side there."""
    rgb = np.asarray(Image.open(picture).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS))
    mask = extract_mask(rgb)
    n = predict(net, rgb, mask, 0.68 if part == "head" else 0.5)
    raw = np.asarray(Image.open(ws / "maps" / f"{view}_normal.png").convert("RGB"))
    x, y, side = box
    pad = np.pad(raw, ((side, side), (side, side), (0, 0)))[y + side : y + 2 * side, x + side : x + 2 * side]
    on = (pad.max(2) > 0)[..., None]
    flow, rec = align((decode_normal_map(pad, blur_sigma=0.0) * on).astype(np.float32), n * mask[..., None])
    flow = cv2.resize(flow, (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) * SIZE
    gx, gy = np.meshgrid(np.arange(SIZE, dtype=np.float32), np.arange(SIZE, dtype=np.float32))
    n = _unit(cv2.remap(n, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    m = cv2.remap(mask.astype(np.float32), gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR) > 0.5
    out = ws / "maps" / "closeup"
    out.mkdir(exist_ok=True)
    Image.fromarray(encode_normal_map(n, mask=m)).save(out / f"{part}_{view}.png")
    log(f"[closeup {part:10s} {view:10s}] shifted {rec['shift'][0] * side:.1f} px of the photograph (p95 {rec['shift'][1] * side:.1f}), normals apart by {rec['apart_deg'][0]} deg before and {rec['apart_deg'][1]} after")
    return {"part": part, "view": view, "box": box, "from": str(picture), **rec}


def build_all(ws: Path, folder: Path, *, redo: bool = False, log=print) -> None:
    """Every finished close-up of one character."""
    listed = json.loads((folder.parent / "index.json").read_text())["pictures"]
    where = ws / "maps" / "closeup.json"
    have = json.loads(where.read_text()) if where.is_file() else {}
    todo = []
    for e in listed:
        name = Path(e.get("file", "")).stem
        if e.get("person") == folder.name and e.get("study") == "closeup" and "/closeup/" in e.get("file", "") and "box" in e and (redo or name not in have):
            part = next(p for p in ("head", *SHOTS) if name.startswith(p + "_"))
            todo.append((name, part, name[len(part) + 1 :], folder.parent / e.get("half", e["file"]), e["box"]))
    # Heads drawn from all ten sides come before the older close-ups of the same views.
    heads = folder / "head" / "index.json"
    if heads.is_file():
        for view, e in json.loads(heads.read_text())["bald"].items():
            full = folder.parent / e["file"]
            half = full.with_name(f"{full.stem}_half.png")
            picture = half if half.is_file() else full
            todo = [t for t in todo if t[0] != f"head_{view}"]
            if redo or have.get(f"head_{view}", {}).get("from") != str(picture):
                todo.append((f"head_{view}", "head", view, picture, e["box"]))
    if not todo:
        return
    net = Sapiens("normal", "1b")
    for name, part, view, picture, box in todo:
        have[name] = build(ws, net, part, view, picture, box, log)
        where.write_text(json.dumps(have, indent=1))
    net.close()


def enlist(ws: Path, folder: Path) -> dict:
    """List one character's sharp pictures for `refine`: the bald head from all sides, then neck and limbs. Writes `maps/sharp.json`.

    `folder` holds `head/index.json` and `sharp/index.json`; the files they name are relative to its parent.
    """
    out = {}
    for name, sub in (("head", "bald"), ("sharp", "pictures")):
        where = folder / name / "index.json"
        if not where.is_file():
            continue
        found = json.loads(where.read_text())[sub]
        for e in [v | {"part": "head", "view": k} for k, v in found.items()] if name == "head" else found:
            full = folder.parent / e["file"]
            half = full.with_name(f"{full.stem}_half.png")
            out[f"{e['part']}_{e['view']}"] = {"part": e["part"], "view": e["view"], "box": e["box"], "from": str(half if half.is_file() else full)} | ({"mask": str(folder.parent / e["mask"])} if e.get("mask") else {})
    (ws / "maps" / "sharp.json").write_text(json.dumps(out, indent=1))
    return out


def bones(skin, part: str) -> np.ndarray:
    """0 to 1 for each skin point: how far it moves with the head, a hand or a foot."""
    if part == "head":
        near = ["head"]
    else:
        side, kind = part.split("_")
        near = [b for b in skin.names if b.startswith(f"{side}_hand")] if kind == "hand" else [f"{side}_foot", f"{side}_toe_base"]
    return (skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), [skin.joint[b] for b in near])).sum(1)


# Which photographs show each part well. A close-up is made from each.
SHOTS = {"left_hand": ("front", "back"), "right_hand": ("front", "back"), "left_foot": ("front", "above", "west"), "right_foot": ("front", "above", "east")}


def cut_references(ws: Path, tag: str, out: Path, *, size: int = 1536, log=print) -> dict:
    """Crops of the hands and feet for making close-ups: that part alone on white, with the box that puts it back.

    The fitted body says which pixels belong to the part, so nothing else of the figure is copied.
    """
    from .fit import State, _freeze, camera, seen
    from .model import VIEW_ORDER, Skin, load_views, raster

    skin, st, views = Skin(), State.load(ws / tag / "surface.npz"), load_views(ws, 2496)
    rest, joints = skin.rest(st.beta)
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for part, shots in SHOTS.items():
        side, kind = part.split("_")
        near = [i for i, b in enumerate(skin.names) if b.startswith(f"{side}_hand") or (kind == "foot" and b in (f"{side}_foot", f"{side}_toe_base"))]
        if kind == "foot":
            near = [skin.joint[f"{side}_foot"], skin.joint[f"{side}_toe_base"]]
        share, limb = ((skin.lbs_w.numpy() * np.isin(skin.lbs_idx.numpy(), b)).sum(1) for b in (near, near + [skin.joint[f"{side}_elbow" if kind == "hand" else f"{side}_knee"]]))
        for view in shots:
            k = VIEW_ORDER.index(view)
            vw = views[k]
            v, _, _ = seen(skin, st, vw, k, rest + st.offset, joints)
            r, u, t, ppm, cx, cy = _freeze(camera(st, vw, k))
            _, (tid, _) = raster(v.numpy().astype(np.float64), skin.tris, r, u, t, ppm, cx, cy, vw.width, vw.height)
            mine, own = np.zeros(vw.mask.shape, np.uint8), np.zeros(vw.mask.shape, np.uint8)
            hit = tid >= 0
            mine[hit] = (share[skin.tris[tid[hit]]].mean(1) > 0.25).astype(np.uint8)
            own[hit] = (limb[skin.tris[tid[hit]]].mean(1) > 0.5).astype(np.uint8)
            if mine.sum() < 400:
                log(f"[closeup {part}/{view}] hidden, skipped")
                continue
            # The limb runs on out of the frame, so the part is not mistaken for a severed one. Nothing else comes along.
            box = lambda n: np.ones((n, n), np.uint8)
            others = cv2.morphologyEx((hit & (own == 0)).astype(np.uint8), cv2.MORPH_OPEN, box(3))
            keep = (cv2.dilate(own, box(23)) > 0) & vw.mask & ~((cv2.dilate(others, box(13)) > 0) & (own == 0))
            count, label, stats, _ = cv2.connectedComponentsWithStats(keep.astype(np.uint8), connectivity=4)
            keep = label == 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
            ys, xs = np.nonzero(mine)
            edge = int(1.25 * max(np.ptp(xs), np.ptp(ys))) // 2 * 2
            x0, y0 = int((xs.min() + xs.max()) / 2 - edge / 2), int((ys.min() + ys.max()) / 2 - edge / 2)
            rgb = np.asarray(Image.open(ws / "views" / f"{view}.png").convert("RGB")).astype(np.float32)
            pad = np.pad(rgb, ((edge, edge), (edge, edge), (0, 0)), constant_values=255)[y0 + edge : y0 + 2 * edge, x0 + edge : x0 + 2 * edge]
            k2 = np.pad(keep, edge)[y0 + edge : y0 + 2 * edge, x0 + edge : x0 + 2 * edge]
            soft = cv2.GaussianBlur(k2.astype(np.float32), (0, 0), 1.0)[..., None]
            img = cv2.resize(pad * soft + 250.0 * (1 - soft), (size, size), interpolation=cv2.INTER_LANCZOS4)
            Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(out / f"{part}_{view}.png")
            rec[f"{part}_{view}"] = {"part": part, "view": view, "from": str(ws / "views" / f"{view}.png"), "box": [x0, y0, edge]}
    (out / "parts.json").write_text(json.dumps(rec, indent=1))
    log(f"[closeup] {len(rec)} references in {out}")
    return rec


if __name__ == "__main__":
    if "--list" in sys.argv:
        print(f"{len(enlist(Path(sys.argv[1]), Path(sys.argv[2])))} sharp pictures listed")
    else:
        build_all(Path(sys.argv[1]), Path(sys.argv[2]), redo="--redo" in sys.argv)
