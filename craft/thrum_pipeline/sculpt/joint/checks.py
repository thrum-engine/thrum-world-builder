"""One check per layer, so a fault stops where it can be fixed instead of being carved into the sculpt.

    python -m thrum_pipeline.sculpt.joint.checks workspace/joint/ciara [references|masks|normals|depth|entry ...]

Each layer is judged on evidence it did not produce: references by the turnaround gate on the same pixels, masks by the
mirrored opposite view, normals by the outline (a surface must turn edge-on there) and by their own integrability,
depth by the slopes of the normals. Limits were set on rendered bodies of known shape, see docs/ledger-joint-sculpt.md.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ...playground.turnaround_check import HARD_THRESHOLDS, check_mirror_pairs_from_masks
from ..normal_depth import decode_normal_map
from .model import VIEW_ORDER, contour_points

LEVEL = tuple(v for v in VIEW_ORDER if v not in ("above", "below"))
LIMITS = {
    "mask_height_spread_pct": 2.5,
    "mask_backdrop_step": 6.0,
    "rim_deg_p50": 9.0,
    "rim_facing_p50": 0.38,
    "curl_ratio": 0.035,
    "depth_slope_deg_p50": 9.0,
    "entry_iou": 0.90,
    "entry_tilt_deg": 6.0,
    "entry_normal_deg_p50": 12.0,
}


def read(ws: Path, view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(Image.open(ws / "views" / f"{view}.png").convert("RGB"))
    mask = np.asarray(Image.open(ws / "maps" / f"{view}_mask.png").convert("L")) > 127
    normal = decode_normal_map(np.asarray(Image.open(ws / "maps" / f"{view}_normal.png").convert("RGB")), blur_sigma=0.0)
    return rgb, mask, normal


def references(ws: Path) -> dict:
    """The turnaround gate must have passed on exactly the images this workspace holds."""
    rep, snap = ws / "turnaround_check.json", ws / "snapshot.json"
    if not rep.is_file():
        return {"passed": False, "why": ["no turnaround_check.json"]}
    why = []
    d = json.loads(rep.read_text())
    if not d.get("passed"):
        why += ["turnaround gate: " + r for r in d.get("blocking_reasons") or d.get("pose", {}).get("blocking_reasons", []) or ["not passed"]]
    if snap.is_file():
        hashes = {k: v.get("sha256") for k, v in json.loads(snap.read_text()).get("views", {}).items()}
        for v in VIEW_ORDER:
            got = hashlib.sha256((ws / "views" / f"{v}.png").read_bytes()).hexdigest()
            if hashes.get(v) and hashes[v] != got:
                why.append(f"{v}: image changed since it was checked")
    return {"passed": not why, "why": why}


def masks(ws: Path) -> dict:
    out, why, m = {}, [], {}
    for v in VIEW_ORDER:
        rgb, m[v], _ = read(ws, v)
        ys, xs = np.nonzero(m[v])
        n = cv2.connectedComponents(m[v].astype(np.uint8))[0] - 1
        # The outline must sit on a real edge in the photograph, not somewhere inside a shadow or vignette.
        p, nm = contour_points(m[v])
        lum = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.0)
        at = lambda d: cv2.remap(lum, (p[:, 0] + d * nm[:, 0]).astype(np.float32), (p[:, 1] + d * nm[:, 1]).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
        step = np.linalg.norm(at(5.0) - at(-5.0), axis=1)
        out[v] = {"height_px": int(np.ptp(ys) + 1), "pieces": n, "edge_step_p5": round(float(np.percentile(step, 5)), 1)}
        if n != 1:
            why.append(f"{v}: figure is in {n} pieces")
        if ys.min() < 3 or ys.max() > m[v].shape[0] - 4 or xs.min() < 3 or xs.max() > m[v].shape[1] - 4:
            why.append(f"{v}: figure touches the frame")
        if out[v]["edge_step_p5"] < LIMITS["mask_backdrop_step"]:
            why.append(f"{v}: part of the outline has no edge under it (step {out[v]['edge_step_p5']})")
    h = np.array([out[v]["height_px"] for v in LEVEL])
    spread = 100 * float(np.ptp(h) / np.median(h))
    if spread > LIMITS["mask_height_spread_pct"]:
        why.append(f"level views differ in height by {spread:.1f}%")
    # The turnaround gate already judged the pose. Here the question is whether these masks added error to what it measured,
    # so each pair may differ from its recorded figure by one millimetre, the step it measures in.
    f = ws / "turnaround_check.json"
    gate = json.loads(f.read_text())["pose"]["mirror"]["pairs"] if f.is_file() else {}
    for name, pr in check_mirror_pairs_from_masks(m)["pairs"].items():
        out[name] = pr
        lim = [gate[name][k] + 1.0 if name in gate else HARD_THRESHOLDS[k2] for k, k2 in (("median_mm", "mirror_median_mm"), ("p90_mm", "mirror_p90_mm"))]
        if pr["median_mm"] > lim[0] or pr["p90_mm"] > lim[1]:
            why.append(f"{name}: outlines mirror to {pr['median_mm']}/{pr['p90_mm']} mm, allowed {lim[0]}/{lim[1]}")
    return {"passed": not why, "why": why, "height_spread_pct": round(spread, 2), "views": out}


def normal_stats(mask: np.ndarray, n: np.ndarray) -> dict:
    """Tests a normal map can fail without knowing the true shape."""
    k = 1248 / mask.shape[0]
    size = (int(mask.shape[1] * k), 1248)
    m = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_AREA) > 0
    q = cv2.resize(n, size, interpolation=cv2.INTER_AREA)
    q /= np.maximum(1e-6, np.linalg.norm(q, axis=2, keepdims=True))
    p, nm = contour_points(m)
    ix = np.clip(np.rint(p - 2.0 * nm).astype(int), 0, [size[0] - 1, size[1] - 1])
    r = q[ix[:, 1], ix[:, 0]]
    ang = np.degrees(np.arccos(np.clip((r[:, 0] * nm[:, 0] - r[:, 1] * nm[:, 1]) / np.maximum(1e-3, np.hypot(r[:, 0], r[:, 1])), -1, 1)))
    # A tilt of the whole map passes both tests. The body fit catches that one, because side outlines fix the lean.
    # Slopes of a real surface have no curl. Measured where the surface is not steep, so noise at the rim does not decide it.
    inner = (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > 8) & (q[..., 2] > 0.5)
    inner = cv2.erode(inner.astype(np.uint8), np.ones((5, 5))) > 0
    z = np.maximum(0.3, q[..., 2])
    px, py = (cv2.GaussianBlur(-q[..., i] / z, (0, 0), 2.0) for i in (0, 1))
    curl = np.gradient(px, axis=0) * -1 - np.gradient(py, axis=1)  # image y runs down
    size_ = np.abs(np.gradient(px, axis=1)) + np.abs(np.gradient(py, axis=0)) + 0.004
    return {"rim_deg_p50": round(float(np.median(ang)), 2), "rim_facing_p50": round(float(np.median(r[:, 2])), 3),
            "curl_ratio": round(float(np.median(np.abs(curl[inner])) / np.median(size_[inner])), 4)}


def normals(ws: Path) -> dict:
    out, why = {}, []
    for v in VIEW_ORDER:
        _, m, n = read(ws, v)
        s = out[v] = normal_stats(m, n)
        for key, name in (("rim_deg_p50", "rim direction off by"), ("rim_facing_p50", "rim does not turn edge-on:"), ("curl_ratio", "slopes do not describe a surface, curl")):
            if s[key] > LIMITS[key]:
                why.append(f"{v}: {name} {s[key]}")
    return {"passed": not why, "why": why, "views": out}


def depth_stats(mask: np.ndarray, n: np.ndarray, z: np.ndarray) -> dict:
    """Angle between the normals and the slopes of the depth map, after one free scale. Depth is nearer = larger."""
    h, w = z.shape
    m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    m &= np.isfinite(z)
    q = cv2.resize(n, (w, h), interpolation=cv2.INTER_AREA)
    soft = lambda a: cv2.GaussianBlur(np.where(m, a, 0).astype(np.float32), (0, 0), 6.0) / np.maximum(1e-3, cv2.GaussianBlur(m.astype(np.float32), (0, 0), 6.0))
    d = soft(np.where(m, z, 0))
    gx, gy = np.gradient(d, axis=1), -np.gradient(d, axis=0)
    q = np.stack([soft(q[..., i]) for i in range(3)], -1)
    q /= np.maximum(1e-6, np.linalg.norm(q, axis=2, keepdims=True))
    inner = (cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5) > 14) & (q[..., 2] > 0.5)
    a, b = np.stack([gx, gy], -1)[inner], (-q[..., :2] / q[..., 2:])[inner]
    s, r = 1.0 / max(1e-9, float(np.median(np.abs(a)))), None
    for _ in range(20):  # robust scale; a limb in front of the body is a real step the normals cannot show
        r = ((s * a - b) ** 2).sum(1)
        k = 1 / (1 + r / 0.05) ** 2
        s = float((k[:, None] * a * b).sum() / max(1e-12, (k[:, None] * a * a).sum()))
    e = np.concatenate([-s * a, np.ones((len(a), 1))], 1)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return {"depth_slope_deg_p50": round(float(np.median(np.degrees(np.arccos(np.clip((e * q[inner]).sum(1), -1, 1))))), 2), "nearer_is_larger": s > 0}


def depth(ws: Path) -> dict:
    out, why = {}, []
    for v in VIEW_ORDER:
        f = ws / "maps" / f"{v}_depth.npy"
        if not f.is_file():
            why.append(f"{v}: no depth map")
            continue
        _, m, n = read(ws, v)
        s = out[v] = depth_stats(m, n, np.load(f))
        if not s["nearer_is_larger"]:
            why.append(f"{v}: depth runs the wrong way")
        elif s["depth_slope_deg_p50"] > LIMITS["depth_slope_deg_p50"]:
            why.append(f"{v}: depth and normals disagree by {s['depth_slope_deg_p50']} deg")
    return {"passed": not why, "why": why, "views": out}


def entry(ws: Path, tag: str | None = None) -> dict:
    """The fitted body against the maps, before any surface is carved. This is where a tilted normal map or a view of a different pose shows."""
    from .fit import State, _freeze, correspond, seen
    from .model import Skin, load_views, vertex_normals

    fits = [ws / tag / "body.npz"] if tag else sorted(ws.glob("*/body.npz"), key=lambda f: f.stat().st_mtime)
    if not fits or not fits[-1].is_file():
        return {"passed": False, "why": ["no fitted body yet"]}
    tag = fits[-1].parent.name
    skin, st = Skin(), State.load(ws / tag / "body.npz")
    rest, j = skin.rest(st.beta)
    out, why = {}, []
    for k, vw in enumerate(load_views(ws, 624)):
        v, true, cam = seen(skin, st, vw, k, rest + st.offset, j)
        c = correspond(skin, v.numpy().astype(np.float64), vertex_normals(true, skin.tris_t).numpy(), _freeze(cam), vw, 20.0, 20000, np.random.default_rng(0), True)
        out[vw.name] = s = {"iou": round(float(c["iou"]), 3), "normal_deg_p50": round(float(c["deg"]), 1), "tilt_deg": round(float(np.degrees(np.linalg.norm(vw.tilt[:, 2]))), 1)}
        if s["iou"] < LIMITS["entry_iou"]:
            why.append(f"{vw.name}: body covers the figure poorly (IoU {s['iou']})")
        if s["tilt_deg"] > LIMITS["entry_tilt_deg"]:
            why.append(f"{vw.name}: normal map leans {s['tilt_deg']} deg against the outlines of the other views")
        if s["normal_deg_p50"] > LIMITS["entry_normal_deg_p50"]:
            why.append(f"{vw.name}: normals differ from the body by {s['normal_deg_p50']} deg")
    return {"passed": not why, "why": why, "tag": tag, "views": out}


LAYERS = {"references": references, "masks": masks, "normals": normals, "depth": depth, "entry": entry}
BEFORE_FIT = ("references", "masks", "normals", "depth")


def run(ws: Path, layers=BEFORE_FIT) -> dict:
    old = json.loads((ws / "checks.json").read_text()) if (ws / "checks.json").is_file() else {}
    rep = {k: LAYERS[k](ws) for k in layers}
    (ws / "checks.json").write_text(json.dumps({**old, **rep}, indent=1))
    return rep


if __name__ == "__main__":
    rep = run(Path(sys.argv[1]), tuple(sys.argv[2:]) or BEFORE_FIT)
    for k, r in rep.items():
        print(f"{k}: {'pass' if r['passed'] else 'FAIL'}")
        for w in r["why"]:
            print("   ", w)
    sys.exit(0 if all(r["passed"] for r in rep.values()) else 1)
