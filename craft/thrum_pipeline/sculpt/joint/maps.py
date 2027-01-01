"""Snapshot a finished turnaround, then predict its masks, normals and depth locally with Sapiens2.

    python -m thrum_pipeline.sculpt.joint.maps workspace/joint/ciara [--from workspace/playground/cohort_ciara]

Sapiens2 replaced Lotus on 29 December 2026 after both were scored on rendered bodies of known shape
(`scripts/render_map_benchmark.py`, results in docs/ledger-joint-sculpt.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..normal_depth import encode_normal_map
from .estimate import Sapiens, add_crop, tiles, to_image
from .model import VIEW_ORDER as VIEWS


def _backdrop(rgb: np.ndarray, order: int = 5) -> np.ndarray:
    """Studio backdrop as a smooth polynomial, so a vignette is not mistaken for the figure."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (w // 8, h // 8), interpolation=cv2.INTER_AREA).astype(np.float64)
    sh, sw = small.shape[:2]

    def basis(hh: int, ww: int) -> np.ndarray:
        y, x = np.meshgrid(np.linspace(-1, 1, hh), np.linspace(-1, 1, ww), indexing="ij")
        return np.stack([x**i * y**j for i in range(order + 1) for j in range(order + 1 - i)], -1)

    B = basis(sh, sw)
    use = np.zeros((sh, sw), bool)
    use[: sh // 40], use[-(sh // 60) :], use[:, : sw // 14], use[:, -(sw // 14) :] = True, True, True, True
    seed = use.copy()
    fit = np.broadcast_to(np.median(small[use], 0), small.shape)
    for k in range(12):
        # Grow from the border into pixels the current surface already explains.
        near = np.linalg.norm(small - fit, axis=2) < (26.0 if k < 4 else 9.0)
        near |= seed & (np.linalg.norm(small - fit, axis=2) < 40)
        n, lab = cv2.connectedComponents(near.astype(np.uint8), connectivity=4)
        use = near & np.isin(lab, np.unique(lab[seed & near]))
        low = B[use][:, : (6 if k < 2 else None)] if k < 2 else B[use]
        coef = np.linalg.lstsq(low, small[use], rcond=None)[0]
        fit = (B[..., : low.shape[1]] @ coef)
    return cv2.resize(fit.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def _half_covered(mask: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Move the edge to where a pixel is half figure, half backdrop. The seed threshold alone sits about a pixel outside."""
    core = cv2.erode(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
    inner = cv2.GaussianBlur(d * core, (0, 0), 3.0) / np.maximum(1e-3, cv2.GaussianBlur(core, (0, 0), 3.0))
    known = cv2.GaussianBlur(core, (0, 0), 3.0) > 0.02  # a sliver too thin to have a core keeps its seed edge
    return mask & (~known | (core > 0) | (d > 0.5 * inner))


def extract_mask(rgb: np.ndarray, threshold: float = 13.0) -> np.ndarray:
    bg = _backdrop(rgb)
    d = np.linalg.norm(rgb.astype(np.float32) - bg, axis=2)
    sharp, d = d, cv2.GaussianBlur(d, (0, 0), 0.8)
    fg = (d > threshold).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    mask = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    # A floor shadow darkens every channel alike; skin does not. Only the feet can touch one.
    ys = np.flatnonzero(mask.any(1))
    top = int(ys[0] + 0.90 * (ys[-1] - ys[0]))
    ratio = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), 1.5) / np.maximum(bg, 1.0)
    shadow = (np.ptp(ratio, axis=2) < 0.075) & (ratio.min(2) > 0.35)
    shadow[:top] = False
    mask &= ~shadow
    mask = _half_covered(mask, sharp)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask = lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    n, lab, st, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 2500:
            continue
        hole = lab == i
        if i not in edge and st[i, cv2.CC_STAT_AREA] < 2500 and np.median(d[hole]) > 6.0:
            mask |= hole  # catchlights and pale skin, not the gap between arm and body
    return mask


def extract_part(rgb: np.ndarray, threshold: float = 13.0) -> np.ndarray:
    """The figure in a close-up on a light, even backdrop, when the figure may run out of the frame on any side."""
    a = rgb.astype(np.float32)
    h, w = a.shape[:2]
    low, wide = a.min(2), np.ptp(a, axis=2)
    pale = (wide < 12) & (low > 200)
    top = np.percentile(low[pale], 90) if pale.mean() > 0.002 else 250.0
    pale &= low > top - 14
    # The backdrop's own slow change across the picture, fitted to what is surely backdrop.
    pale = cv2.erode(pale.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    X = lambda k: np.stack([np.ones(int(k.sum())), xx[k] / w - 0.5, yy[k] / h - 0.5, (xx[k] / w - 0.5) ** 2, (yy[k] / h - 0.5) ** 2], 1)
    if pale.sum() > 2000:
        some = np.zeros_like(pale)
        some[::7, ::7] = pale[::7, ::7]
        fit = np.linalg.lstsq(X(some), a[some], rcond=None)[0]
        bg = np.minimum(X(np.ones_like(pale)).astype(np.float32) @ fit.astype(np.float32), 255).reshape(h, w, 3)
    else:
        bg = np.full_like(a, top)
    sharp = np.linalg.norm(a - bg, axis=2)
    mask = _half_covered(cv2.GaussianBlur(sharp, (0, 0), 0.8) > threshold, sharp)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    mask = np.isin(lab, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] > 0.004 * h * w))
    n, lab, st, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    small = np.flatnonzero(st[:, cv2.CC_STAT_AREA] < 0.002 * h * w)
    for i in small[small > 0]:
        x0, y0, wd, hg = st[i, :4]
        spot = np.s_[y0 : y0 + hg, x0 : x0 + wd]
        hole = lab[spot] == i
        if np.median(sharp[spot][hole]) > 5.0 or st[i, cv2.CC_STAT_AREA] < 60:
            mask[spot] |= hole  # shine on pale skin, not the gap between two fingers
    return mask


def snapshot(project: Path, ws: Path) -> None:
    """Copy a project's current ten views, so regenerating one later cannot change what was sculpted."""
    d = json.loads((project / "project.json").read_text())
    gens = {g["id"]: g for g in d["generations"]}
    (ws / "views").mkdir(parents=True, exist_ok=True)
    rec = {}
    for v in VIEWS:
        src = project / gens[d["turnaround_slots"][v]]["image_relpath"]
        Image.open(src).convert("RGB").save(ws / "views" / f"{v}.png")
        rec[v] = {"gen": d["turnaround_slots"][v], "sha256": hashlib.sha256((ws / "views" / f"{v}.png").read_bytes()).hexdigest(), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    shutil.copy(project / "turnaround_check.json", ws / "turnaround_check.json")
    (ws / "snapshot.json").write_text(json.dumps({"source": str(project), "taken": time.strftime("%Y-%m-%d %H:%M:%S"), "views": rec}, indent=1))


def _unit(n: np.ndarray) -> np.ndarray:
    return n / np.maximum(1e-6, np.linalg.norm(n, axis=2, keepdims=True))


def _low(n: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Average over the figure only. Done at a quarter size, where a wide blur costs almost nothing."""
    h, w = mask.shape
    size, k = (w // 4, h // 4), mask.astype(np.float32)
    a, b = (cv2.GaussianBlur(cv2.resize(q, size, interpolation=cv2.INTER_AREA), (0, 0), sigma / 4) for q in (n * k[..., None], k))
    return cv2.resize(a / np.maximum(1e-3, b)[..., None], (w, h), interpolation=cv2.INTER_LINEAR)


def _tier(net: Sapiens, rgb: np.ndarray, crops, shape, mirror: bool, under: np.ndarray | None) -> np.ndarray:
    acc, wsum = np.zeros((*shape, 3), np.float32), np.zeros(shape, np.float32)
    flipped = rgb[:, ::-1].copy() if mirror else rgb
    for x0, y0, ch in crops:
        if mirror:
            p, M = net.crop(flipped, rgb.shape[1] - x0 - 0.75 * ch, y0, ch)
            p, M = p[:, ::-1] * np.array([-1, 1, 1], np.float32), M.copy()
            M[0, 2] = x0 + 0.5 * M[0, 0] - 0.5
        else:
            p, M = net.crop(rgb, x0, y0, ch)
        add_crop(acc, wsum, p, M)
    out = acc / np.maximum(wsum, 1e-3)[..., None]
    return _unit(out if under is None else np.where(wsum[..., None] > 1e-3, out, under))


def predict_normal(net: Sapiens, rgb: np.ndarray, mask: np.ndarray, *, mirror: bool) -> np.ndarray:
    """Broad shape from the whole frame, forms from half-height crops, relief from quarter-height crops."""
    shape, plan = mask.shape, tiles(mask)
    whole = _tier(net, rgb, plan["whole"], shape, mirror, None)
    body = _tier(net, rgb, plan["body"], shape, mirror, whole)
    fine = _tier(net, rgb, plan["fine"], shape, mirror, body)
    k = shape[0] / 2496
    n = _unit(body - _low(body, mask, 40 * k) + _low(whole, mask, 40 * k))
    return _unit(fine - _low(fine, mask, 12 * k) + _low(n, mask, 12 * k))


def build(ws: Path, views=VIEWS, *, force: bool = False, depth: bool = True, sizes=("1b", "5b")) -> None:
    out = ws / "maps"
    out.mkdir(parents=True, exist_ok=True)
    stamp = out / "source.json"
    known = json.loads(stamp.read_text()) if stamp.is_file() else {}
    todo = []
    for v in views:
        sha = hashlib.sha256((ws / "views" / f"{v}.png").read_bytes()).hexdigest()
        if force or known.get(v) != sha or not all((out / f"{v}_{k}").is_file() for k in ("mask.png", "normal.png", "depth.npy")[: 3 if depth else 2]):
            todo.append((v, sha))
    if not todo:
        return
    rgbs = {v: np.asarray(Image.open(ws / "views" / f"{v}.png").convert("RGB")) for v, _ in todo}
    masks = {v: extract_mask(rgbs[v]) for v, _ in todo}
    total: dict[str, np.ndarray] = {}
    for size in sizes:
        net = Sapiens("normal", size)
        for v, _ in todo:
            t0 = time.monotonic()
            for mirror in (False, True):
                total[v] = total.get(v, 0) + predict_normal(net, rgbs[v], masks[v], mirror=mirror)
            print(f"[normal {size} {ws.name}/{v}] {time.monotonic() - t0:.1f}s", flush=True)
        net.close()
    for v, _ in todo:
        n = _unit(total[v])
        n[..., 2] = np.maximum(n[..., 2], 0.02)
        Image.fromarray(masks[v].astype(np.uint8) * 255).save(out / f"{v}_mask.png")
        Image.fromarray(encode_normal_map(n, mask=masks[v])).save(out / f"{v}_normal.png")
    if depth:
        net = Sapiens("points", sizes[-1])
        for v, _ in todo:
            p, _ = to_image(*net.crop(rgbs[v], *tiles(masks[v])["whole"][0]), masks[v].shape)
            np.save(out / f"{v}_depth.npy", np.where(masks[v], cv2.GaussianBlur(p[..., 2], (0, 0), 1.0), np.nan)[::2, ::2].astype(np.float32))
            print(f"[depth {ws.name}/{v}]", flush=True)
        net.close()
    known.update(dict(todo), models=list(sizes))
    stamp.write_text(json.dumps(known, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--from", dest="project", type=Path)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sizes", default="1b,5b", help="Models averaged for the normals; 5b needs a rented GPU (pod.py)")
    a = ap.parse_args()
    if a.project:
        snapshot(a.project, a.workspace)
    build(a.workspace, force=a.force, sizes=tuple(a.sizes.split(",")))
