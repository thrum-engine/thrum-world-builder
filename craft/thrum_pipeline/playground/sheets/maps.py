"""Normals and depth of a finished sheet, field by field, with checks that a bad map does not pass.

    python -m thrum_pipeline.playground.sheets.maps <order.json> <picture.png> <out> [--sizes 1b,5b] [--quick] [--only front,left]

In <out>: `<field>_{picture,mask,fabric,normal,depth}.png` and `<field>_depth.npy` (millimetres, nearer is larger, 0 at the field's median), `normal.png`
and `depth.png` laid out like the sheet, to look at, and `maps.json`, the report. Normals are in the camera's frame: x right, y up, z to the viewer.
The 1b model runs on this Mac and on a rented card. Averaged with the 5b model (21 GB more, twice the time) a sheet of 48 MP came out 1.1 to 1.3 degrees apart, with no
more detail, so the studio does without it.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...sculpt.normal_depth import decode_normal_map, encode_normal_map
from .parts import FABRIC, Parts

LIMITS = {"figure": 0.02, "outline": 0.93, "mirror": 7.0, "depth": 16.0, "clay": 16.0, "fine_least": 0.004, "fine_most": 0.16}
LOOK = 2600  # the longer side of the pictures that are only looked at


def unit(n: np.ndarray) -> np.ndarray:
    return n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))


def apart(a: np.ndarray, b: np.ndarray, on: np.ndarray) -> float:
    """Median angle between two normal maps, in degrees."""
    if on.sum() < 50:
        return 180.0
    return float(np.degrees(np.median(np.arccos(np.clip((a[on] * b[on]).sum(1), -1, 1)))))


def is_body(f: dict) -> bool:
    return f["h"] > 1.6 * f["w"]


def figure(rgb: np.ndarray, f: dict) -> np.ndarray:
    from ...sculpt.joint.maps import extract_mask, extract_part

    m = extract_mask(rgb) if is_body(f) else extract_part(rgb)
    # A neighbour's hand or hair may reach into the field: keep what belongs to the middle.
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n > 2:
        h, w = m.shape
        middle = np.bincount(lab[h // 8 : -h // 8, w // 4 : -w // 4].ravel(), minlength=n)
        middle[0] = 0
        m = np.isin(lab, np.flatnonzero(middle > 0.02 * middle.max()))
    return m


def skin(rgb: np.ndarray, stands_out: np.ndarray) -> np.ndarray:
    """What has the colour of skin, with everything it encloses: nails, teeth, eyes. For a part alone, which the network for parts of a body doesn't know: it takes half
    of a sole for background. A shadow is grey and stays out."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    core = cv2.erode(stands_out.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    colour = np.hypot(lab[..., 1], lab[..., 2])
    m = stands_out & (lab[..., 1] > 0) & (colour > 0.35 * np.median(colour[core if core.any() else stands_out])) if stands_out.any() else stands_out.copy()
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab_, _, _ = cv2.connectedComponentsWithStats(1 - m)
    rim = np.unique(np.concatenate([lab_[0], lab_[-1], lab_[:, 0], lab_[:, -1]]))
    return (m > 0) | ~np.isin(lab_, np.append(rim, 0))


def outline(stands_out: np.ndarray, person: np.ndarray) -> tuple[np.ndarray, float]:
    """The figure: what stands out from the background and is a person. And how well the two agree, as a share of both together."""
    r = max(2, round(max(person.shape) / 250))
    near = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    both, either = (stands_out & person).sum(), (stands_out | person).sum()
    return stands_out & near, float(both / max(1, either))


def square(rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    h, w = mask.shape
    s = max(h, w)
    y, x = (s - h) // 2, (s - w) // 2
    ground = np.median(rgb[~mask], 0) if (~mask).any() else (255, 255, 255)
    big = np.empty((s, s, 3), np.uint8)
    big[:] = ground.astype(np.uint8) if hasattr(ground, "astype") else ground
    big[y : y + h, x : x + w] = rgb
    on = np.zeros((s, s), bool)
    on[y : y + h, x : x + w] = mask
    return big, on, (y, x)


def with_lines(shape: np.ndarray, fine: np.ndarray, on: np.ndarray, mm: float, upto: float = 8.0) -> np.ndarray:
    """Everything broader than `upto` millimetres from `shape`, lines and folds from `fine`."""
    s = upto / 5.3 / mm
    k = max(1, int(s // 4))
    w = cv2.resize(on.astype(np.float32), None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)

    def low(n: np.ndarray) -> np.ndarray:
        a = cv2.resize(n * on[..., None], (w.shape[1], w.shape[0]), interpolation=cv2.INTER_AREA)
        a = cv2.GaussianBlur(a, (0, 0), s / k) / np.maximum(1e-3, cv2.GaussianBlur(w, (0, 0), s / k))[..., None]
        return cv2.resize(a, (n.shape[1], n.shape[0]), interpolation=cv2.INTER_LINEAR)

    n = unit(fine + low(shape) - low(fine))
    n[..., 2] = np.maximum(n[..., 2], 0.02)
    return unit(n)


def normals(net, rgb: np.ndarray, mask: np.ndarray, f: dict, quick: bool, closer=None) -> tuple[np.ndarray, float]:
    """The field's normals, and how far the network's answers for the picture and for its mirror image lie apart. `closer`: the same network with twice the input, for lines."""
    from ...sculpt.joint.closeup import predict
    from ...sculpt.joint.maps import predict_normal

    h, w = mask.shape
    if is_body(f) and not quick:
        a, b = (predict_normal(net, rgb, mask, mirror=m) for m in (False, True))
        return unit(a + b), apart(a, b, mask)
    big, on, (y, x) = square(rgb, mask)
    s = len(big)
    # The network looks at 3 : 4 pictures, so a square one is given with room above and below.
    top, tall = -s / 6, s / 0.75
    p, M = net.crop(big, 0.0, top, tall)
    q, _ = net.crop(big[:, ::-1].copy(), 0.0, top, tall)
    q = q[:, ::-1] * np.array([-1, 1, 1], np.float32)
    back = lambda n: unit(cv2.warpAffine(n.astype(np.float32), M, (s, s), flags=cv2.INTER_CUBIC))
    a, b = back(p), back(q)
    n = unit(a + b) if quick else predict(net, big, on, 0.6)
    if closer is not None and not quick:
        n = with_lines(n, predict(closer, big, on, 0.6), on, f["mm_per_px"])
    cut = np.s_[y : y + h, x : x + w]
    return n[cut], apart(a, b, on)


def depth(net, rgb: np.ndarray, mask: np.ndarray, mm: float) -> np.ndarray:
    """Millimetres toward the viewer. The network's own unit is turned into millimetres by the width it gives what the sheet's scale already tells."""
    from ...sculpt.joint.estimate import to_image

    h, w = mask.shape
    tall = max(h, w / 0.75)
    p, _ = to_image(*net.crop(rgb, (w - 0.75 * tall) / 2, (h - tall) / 2, tall), mask.shape)
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    core = core if core.sum() > 500 else mask
    yy, xx = np.nonzero(core)
    along = lambda got, at: abs(np.polyfit(at, got[core], 1)[0])
    unit_mm = 2 * mm / max(1e-9, along(p[..., 0], xx) + along(p[..., 1], yy))
    z = cv2.GaussianBlur(p[..., 2], (0, 0), max(0.6, 0.4 * tall / 1024)) * unit_mm
    return np.where(mask, z - np.median(z[mask]), np.nan).astype(np.float32)


def slope_normals(z: np.ndarray, mask: np.ndarray, mm: float, over: float) -> tuple[np.ndarray, np.ndarray]:
    """Normals from the depth's own slope, smoothed over `over` pixels, and where they can be trusted."""
    inside = cv2.erode(mask.astype(np.uint8), np.ones((2 * int(2 * over) + 1,) * 2, np.uint8)) > 0
    d = cv2.GaussianBlur(np.where(mask, np.nan_to_num(z), 0).astype(np.float32), (0, 0), over) / np.maximum(1e-3, cv2.GaussianBlur(mask.astype(np.float32), (0, 0), over))
    gy, gx = np.gradient(d)
    n = unit(np.dstack([-gx / mm, gy / mm, np.ones_like(d)]))
    return n, inside & (n[..., 2] > 0.35)


def onto(clay: np.ndarray, clay_on: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The clay's map moved and stretched so that its outline's box is the drawn figure's."""
    box = lambda m: (lambda y, x: (x.min(), y.min(), x.max() + 1, y.max() + 1))(*np.nonzero(m))
    (a0, b0, a1, b1), (c0, d0, c1, d1) = box(clay_on), box(mask)
    kx, ky = (c1 - c0) / (a1 - a0), (d1 - d0) / (b1 - b0)
    M = np.array([[kx, 0, c0 - kx * a0], [0, ky, d0 - ky * b0]], np.float32)
    size = mask.shape[::-1]
    return unit(cv2.warpAffine(clay.astype(np.float32), M, size)), cv2.warpAffine(clay_on.astype(np.uint8), M, size) > 0


def check(f: dict, n: np.ndarray, z: np.ndarray, mask: np.ndarray, mirror: float, agree: float = 1.0, clay: np.ndarray | None = None, clay_on: np.ndarray | None = None) -> list[dict]:
    mm, out = f["mm_per_px"], []

    def say(id_, title, value, limit, ok, meaning):
        out.append({"id": id_, "title": title, "field": f["id"], "value": round(float(value), 3), "limit": limit, "ok": bool(ok), "meaning": meaning})

    share = float(mask.mean())
    say("figure", "Something to read", share, LIMITS["figure"], share > LIMITS["figure"], "The field holds a figure that stands out from the background.")
    if share <= LIMITS["figure"]:
        return out
    say("outline", "Clean outline", agree, LIMITS["outline"], agree > LIMITS["outline"], "What stands out from the background is the person and nothing else. Shadows, neighbours or a patterned background lower this.")
    say("mirror", "Sure of the shape", mirror, LIMITS["mirror"], mirror < LIMITS["mirror"], "Asked about the mirrored picture, the model gives the same shape. A large angle means it is guessing.")
    over = max(1.5, (6.0 if is_body(f) else 2.5) / mm)
    d, on = slope_normals(z, mask, mm, over)
    soft = unit(cv2.GaussianBlur(np.where(mask[..., None], n, 0).astype(np.float32), (0, 0), over))
    gap = apart(d, soft, on)
    say("depth", "Normals and depth agree", gap, LIMITS["depth"], gap < LIMITS["depth"], "The slope of the depth map is the slope the normals say. A large angle means one of the two is wrong.")
    if clay is not None and clay_on is not None and clay_on.any():
        c, there = onto(clay, clay_on, mask)
        far = apart(c, soft, there & mask & (c[..., 2] > 0.35))
        say("clay", "Right part, right way round", far, LIMITS["clay"], far < LIMITS["clay"], "The shape faces the way the mannequin does in this field. Mirrored, tilted or mixed-up maps don't.")
    core = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    fine = n - cv2.GaussianBlur(n.astype(np.float32), (0, 0), max(1.0, 1.5 / mm))
    core &= n[..., 2] > 0.5
    rough = float(np.sqrt((fine[core] ** 2).sum(1).mean())) if core.sum() > 50 else 0.0
    say("fine", "Fine relief, not noise", rough, [LIMITS["fine_least"], LIMITS["fine_most"]], LIMITS["fine_least"] < rough < LIMITS["fine_most"], "Creases and pores are in the map. Near zero it is blank or blurred, far above it is noise.")
    return out


def show_depth(z: np.ndarray) -> np.ndarray:
    on = np.isfinite(z)
    lo, hi = np.percentile(z[on], [0.5, 99.5]) if on.any() else (0, 1)
    g = np.where(on, 40 + 215 * np.clip((z - lo) / max(1e-3, hi - lo), 0, 1), 0)
    return np.repeat(g[..., None], 3, 2).astype(np.uint8)


def clay_maps(order: dict, folder: Path) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    p, z = folder / f"{order['name']}_normal.png", folder / f"{order['name']}_depth.npy"
    if not p.is_file() or not z.is_file():
        return None, None
    return decode_normal_map(np.asarray(Image.open(p).convert("RGB")), blur_sigma=0.0).astype(np.float32), np.isfinite(np.load(z))


def build(order_path: Path, picture: Path, out: Path, *, sizes=("1b",), quick: bool = False, only=None, log=print) -> dict:
    from ...sculpt.joint.estimate import Sapiens

    t0 = time.monotonic()
    order = json.loads(Path(order_path).read_text())
    sheet = np.asarray(Image.open(picture).convert("RGB"))
    H, W = sheet.shape[:2]
    scale = W / order["width"]
    out.mkdir(parents=True, exist_ok=True)
    fields = [f for f in order["fields"] if not only or f["id"] in only]
    clay, clay_on = clay_maps(order, Path(order_path).parent)
    got: dict[str, dict] = {}
    seg = Parts()
    for f in fields:
        x, y, w, h = (round(f[k] * scale) for k in ("x", "y", "w", "h"))
        rgb = sheet[max(0, y) : y + h, max(0, x) : x + w].copy()
        what = seg.read(rgb, fine=not quick)
        stands_out = figure(rgb, {**f, "w": w, "h": h})
        mask, agree = outline(stands_out, what > 0 if f["group"] in ("body", "head") else skin(rgb, stands_out))
        fabric = np.isin(what, FABRIC) & mask
        got[f["id"]] = {"at": (x, y), "rgb": rgb, "mask": mask, "fabric": fabric, "agree": agree, "f": {**f, "w": w, "h": h, "mm_per_px": f["mm_per_px"] / scale}}
    seg.close()
    log(f"[maps] {len(fields)} views cut out")
    for size in sizes:
        net, closer = Sapiens("normal", size), None if quick else Sapiens("normal", size, times=2)
        for i, g in enumerate(got.values()):
            if g["mask"].mean() > LIMITS["figure"]:
                n, m = normals(net, g["rgb"], g["mask"], g["f"], quick, closer)
                g["n"], g["mirror"] = g.get("n", 0) + n, max(m, g.get("mirror", 0))
            log(f"[maps] normals, view {i + 1 + len(got) * sizes.index(size)} of {len(got) * len(sizes)}")
        net.close()
        if closer is not None:
            closer.close()
    net = Sapiens("points", "1b")  # the large one is 21 GB more to fetch, and depth is only the broad shape
    for g in got.values():
        if "n" in g:
            g["n"] = unit(g["n"])
            g["n"][..., 2] = np.maximum(g["n"][..., 2], 0.02)
            g["n"] = unit(g["n"])
            g["z"] = depth(net, g["rgb"], g["mask"], g["f"]["mm_per_px"])
    net.close()
    log("[maps] depth is read, writing the pictures")
    k = min(1.0, LOOK / max(H, W))
    boards = {q: np.full((round(H * k), round(W * k), 3), 0, np.uint8) for q in ("normal", "depth")}
    checks = []
    for id_, g in got.items():
        f, (x, y) = g["f"], g["at"]
        save = lambda name, a: Image.fromarray(a).save(out / f"{id_}_{name}.png")
        save("picture", g["rgb"]), save("mask", g["mask"].astype(np.uint8) * 255), save("fabric", g["fabric"].astype(np.uint8) * 255)
        if "n" not in g:
            checks += check(f, None, None, g["mask"], 0, g["agree"])
            continue
        coded, seen = encode_normal_map(g["n"], mask=g["mask"]), show_depth(g["z"])
        save("normal", coded), save("depth", seen)
        np.save(out / f"{id_}_depth.npy", g["z"])
        for q, a in (("normal", coded), ("depth", seen)):
            a = cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
            to = boards[q][round(y * k) :, round(x * k) :][: a.shape[0], : a.shape[1]]
            to[:] = np.maximum(to, a[: to.shape[0], : to.shape[1]])
        part = (None, None)
        if clay is not None:
            c = clay.shape[1] / order["width"]
            a, b, w, h = (round(f0 * c) for f0 in next((q["x"], q["y"], q["w"], q["h"]) for q in order["fields"] if q["id"] == id_))
            size = (f["w"], f["h"])
            part = cv2.resize(clay[b : b + h, a : a + w], size), cv2.resize(clay_on[b : b + h, a : a + w].astype(np.uint8), size) > 0
        checks += check(f, g["n"], g["z"], g["mask"], g["mirror"], g["agree"], *part)
    for q, a in boards.items():
        Image.fromarray(a).save(out / f"{q}.png")
    report = {"ok": all(c["ok"] for c in checks), "checks": checks, "fields": list(got), "models": list(sizes), "quick": quick,
              "fabric_share": {i: round(float(g["fabric"].sum() / max(1, g["mask"].sum())), 4) for i, g in got.items()}, "seconds": round(time.monotonic() - t0)}
    (out / "maps.json").write_text(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("order", type=Path)
    ap.add_argument("picture", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--sizes", default="1b", help="models whose normals are averaged: 1b, or 1b,5b on a machine with 24 GB or more")
    ap.add_argument("--quick", action="store_true", help="whole fields only, for a draft")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    r = build(a.order, a.picture, a.out, sizes=tuple(a.sizes.split(",")), quick=a.quick, only=set(filter(None, a.only.split(","))) or None, log=lambda s: print(s, flush=True))
    bad = [c for c in r["checks"] if not c["ok"]]
    print(f"{'GOOD' if r['ok'] else 'NOT GOOD'}: {len(r['checks']) - len(bad)} of {len(r['checks'])} checks pass, {r['seconds']} s")
    for c in bad:
        print(f"  {c['field']}: {c['title']}, {c['value']} (limit {c['limit']})")
    sys.exit(0)
