"""Are these the person's teeth? Width, height, taper, gum line and bite of the front teeth, in the person's pictures and in the mesh that the page draws.

    python -m thrum_pipeline.sculpt.joint.mouth_teeth_check <name> [--without a,b] [--looks folder]

Each tooth is cut out of the picture by the picture alone: a flood starts in the middle of every tooth, on the gum and in the dark, and they meet where the picture has a border
(watershed). The crowns only say where to start and how the tooth is turned, so an outline that was laid wrongly shows as a difference. The mesh is seen through the same
camera and measured the same way. Pictures that the fit has not used (--without there, --held here) get only a camera and count for themselves.

Ends with 1 when a tooth is off by more than the limits below, or when the page's file is not this mesh.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .mouth_anatomy import ALL
from .mouth_teeth import Fit, Mouthful, Picture, Teeth, paint, pictures

FRONT = [13, 12, 11, 21, 22, 23, 43, 42, 41, 31, 32, 33]
SHARE, GUM, BITE = 0.05, 0.5, 0.5  # width, height and taper as a share; gum line and overlap in millimetres


def floods(s: Picture, lab: np.ndarray, mm: float) -> np.ndarray:
    """The person's own teeth in this picture as numbers; 0 for gum, lips and the dark. lab: where the crowns stand, 0 for gum, -1 for nothing."""
    H, W = lab.shape
    seen = s.clear > 0.1 * mm
    seeds = np.zeros((H, W), np.int32)
    seeds[~seen] = 1
    for k in np.unique(lab[lab > 0]):
        m = ((lab == k) & seen).astype(np.uint8)
        far = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if far.max() < 0.7 * mm:
            continue
        seeds[far > max(0.45 * far.max(), far.max() - 1.6 * mm)] = int(k) + 1
    any_ = (lab > 0).astype(np.uint8)
    away = cv2.distanceTransform(1 - any_, cv2.DIST_L2, 5)
    seeds[(away > 0.9 * mm) & seen & (seeds == 0)] = 1  # gum and the dark, where no crown is near
    soft = cv2.bilateralFilter(s.img, 5, 18, 0.12 * mm + 0.6)
    out = cv2.watershed(np.ascontiguousarray(soft[..., ::-1]), seeds.copy())
    # The flood leaves a line one pixel wide between two lakes: it goes to the nearer one.
    line = out < 1
    if line.any():
        _, near = cv2.distanceTransformWithLabels(line.astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        of = np.zeros(near.max() + 1, np.int32)
        of[near[~line]] = out[~line]
        out = np.where(line, of[near], out)
    return np.maximum(out - 1, 0)


def frame(teeth: Teeth, V: np.ndarray, s: Picture, k: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Where the middle of a tooth's biting edge stands in the picture; which way and how far a millimetre goes there, along the row and to the root; how much the tooth faces us."""
    c, v = teeth.crowns[k], V[ALL.index(k)]
    q = s.placed(c.place(v, np.vstack([np.zeros(3), np.eye(3)])), np.full(4, k > 30))  # the crown's own axes: along the row, to the lip, to the root
    uv, _ = s.see(q)
    return uv[0], np.stack([uv[1] - uv[0], uv[3] - uv[0]], 1), float(-(s.camera()[0] @ (q[2] - q[0]))[2])


def measure(m: np.ndarray, mid: np.ndarray, ways: np.ndarray) -> dict | None:
    """One tooth's outline as a dentist reads it, in millimetres of the tooth's own plane: a row is what lies at one height over the biting edge."""
    y, x = np.nonzero(m)
    if len(x) < 40:
        return None
    G = np.linalg.inv(ways)
    c = (np.stack([x, y], 1) - mid) @ G.T
    r = 0.5 * abs(G).sum(1)  # half a pixel
    step = max(0.12, 1.6 * r[1])
    n = np.round(c[:, 1] / step).astype(int)
    order = np.argsort(n)
    cut = np.split(c[order, 0], np.flatnonzero(np.diff(n[order])) + 1)
    h = np.unique(n) * step
    ends = np.array([(v.min() - r[0], v.max() + r[0]) if len(v) * r[0] > 0.3 else (np.nan, np.nan) for v in cut])
    ok = np.isfinite(ends[:, 0])
    if ok.sum() < 8:
        return None
    h, ends = h[ok], ends[ok]
    w = ends[:, 1] - ends[:, 0]
    full = float(np.percentile(w, 95))
    centre = float(np.median(ends[w > 0.93 * full].mean(1)))
    top, low = [], []
    for t in COLUMNS:
        v = c[abs(c[:, 0] - centre - t * full) < 0.14, 1]
        top.append(v.max() + r[1] if len(v) else np.nan), low.append(v.min() - r[1] if len(v) else np.nan)
    top, low = np.array(top), np.array(low)
    bite, root = np.nanmedian(low[3:-3]), np.nanmax(top)
    at = lambda share: float(np.interp(bite + share * (root - bite), h, w))
    return {"wide": full, "tall": float(root - bite), "taper": at(0.78) / full, "corner": at(0.07) / full, "top": top, "low": low, "centre": centre}


COLUMNS = np.linspace(-0.36, 0.36, 9)  # places along a tooth's width, as shares of it


def look(teeth: Teeth, one: Mouthful, V: np.ndarray, s: Picture) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Every front tooth that this picture shows from the front, hers and ours."""
    H, W = s.img.shape[:2]
    p = s.placed(one.p * 1e3, one.lower)
    uv, z = s.see(p)
    ids = paint(uv, z, one.quads, H, W)
    ours = np.r_[one.number, [-1]][ids]
    mm = s.camera()[2] / z[one.crown == 11].mean()
    hers, seen, out = floods(s, ours, mm), s.clear > 0.1 * mm, []
    crowns = cv2.distanceTransform(1 - (ours > 0).astype(np.uint8), cv2.DIST_L2, 5)
    for k in FRONT:
        mid, ways, facing = frame(teeth, V, s, k)
        whole = (ours == k).sum()
        if facing < 0.80 or not whole or ((ours == k) & seen).sum() < 0.97 * whole:
            continue
        a, b = (measure((q == k) & seen, mid, ways) for q in (hers, ours))
        if a is None or b is None:
            continue
        way = lambda c, t: np.rint(mid + ways @ np.array([c, t])).astype(int)
        inside = lambda q: 0 <= q[0] < W and 0 <= q[1] < H
        over = [way(b["centre"] + t * b["wide"], v + 0.6) for t, v in zip(COLUMNS, b["top"])]
        gum = np.array([inside(q) and s.clear[q[1], q[0]] > 0.15 * mm for q in over])  # the gum is seen past its line, so it is no lip that ends the tooth
        under = [way(b["centre"] + t * b["wide"], v - 0.35) for t, v in zip(COLUMNS, b["low"])]
        free = k < 30 or np.mean([inside(q) and (ours[q[1], q[0]] <= 0) for q in under]) > 0.6  # no upper tooth hides the biting edge
        out.append({"picture": s.name, "tooth": k, "facing": facing, "gum": gum, "free": free, "hers": a, "ours": b})
    return out, hers, ours


def table(rows: list[dict], log=print) -> tuple[dict, list[str]]:
    """What differs, tooth by tooth: the middle one of all pictures that show it."""
    out, bad = {}, []
    log(f"{'tooth':>5} {'width hers':>10} {'ours':>6} {'off':>6} | {'height':>6} {'ours':>6} {'off':>6} | {'taper':>5} {'ours':>5} {'off':>6} | {'gum line':>8} {'worst':>6} | pictures, and how much hers differ among themselves")
    for k in FRONT:
        r = [q for q in rows if q["tooth"] == k]
        if not r:
            bad.append(f"{k}: no picture shows it")
            continue
        got = {}
        for key, use in (("wide", r), ("tall", [q for q in r if q["free"] and q["gum"][2:-2].all()]), ("taper", [q for q in r if q["free"] and q["gum"].all()])):
            pair = np.array([[q["hers"][key], q["ours"][key]] for q in use]).reshape(-1, 2)
            share = np.log(pair[:, 1] / pair[:, 0]) if len(pair) else np.array([])
            got[key] = (float(np.median(pair[:, 0])), float(np.median(pair[:, 1])), float(np.median(share)), len(pair), float(np.std(share)) if len(pair) > 1 else np.nan) if len(pair) else (np.nan,) * 3 + (0, np.nan)
        line = [np.where(q["gum"], q["ours"]["top"] - q["hers"]["top"], np.nan) for q in r if q["gum"].sum() > 4]
        gum = float(np.median([np.nanmean(abs(v)) for v in line])) if line else np.nan
        worst = float(np.nanpercentile(abs(np.concatenate(line)), 95)) if line else np.nan
        w, t, p = got["wide"], got["tall"], got["taper"]
        log(f"{k:>5} {w[0]:10.2f} {w[1]:6.2f} {w[2]:+6.1%} | {t[0]:6.2f} {t[1]:6.2f} {t[2]:+6.1%} | {p[0]:5.2f} {p[1]:5.2f} {p[2]:+6.1%} | {gum:8.2f} {worst:6.2f} | {w[3]} {t[3]} {p[3]}, {w[4]:.1%} {t[4]:.1%} {p[4]:.1%}")
        out[k] = {"wide": w[2], "tall": t[2], "taper": p[2], "gum": gum}
        for name, v in (("width", w[2]), ("height", t[2]), ("taper", p[2])):
            if np.isnan(v) or abs(v) > SHARE:
                bad.append(f"{k}: {name} " + ("not to be seen in any picture" if np.isnan(v) else f"{v:+.1%}"))
        if np.isnan(gum) or gum > GUM:
            bad.append(f"{k}: gum line " + ("not to be seen" if np.isnan(gum) else f"{gum:.2f} mm off"))
    return out, bad


def bite(rows: list[dict], together: set[str]) -> tuple[float, int]:
    """How much more the upper teeth cover the lower ones than hers do, in millimetres: what a lower incisor shows with the mouth open, less what it shows with teeth together."""
    out = []
    for k in (42, 41, 31, 32):
        r = [q for q in rows if q["tooth"] == k and q["gum"][2:-2].all()]
        full = [q["ours"]["tall"] - q["hers"]["tall"] for q in r if q["free"] and q["picture"] not in together]
        part = [q["ours"]["tall"] - q["hers"]["tall"] for q in r if q["picture"] in together]
        if full and part:
            out.append(np.median(full) - np.median(part))
    return (float(np.median(out)), len(out)) if out else (np.nan, 0)


def same(one: Mouthful, page: Path) -> float:
    """How far the page's file is from this mesh, in millimetres. Its lower row stands a little open, and where cusps met they are worn: nine points in ten decide."""
    from scipy.spatial import cKDTree

    about, raw = json.loads(page.read_text()), page.with_suffix(".bin").read_bytes()
    far = 0.0
    for row, low in (("upper", False), ("lower", True)):
        q = about["arrays"][f"{row}_position"]
        x = np.frombuffer(raw, np.float32, int(np.prod(q["shape"])), q["at"]).reshape(-1, 3).astype(float)
        p, tree = one.p[(one.lower == low) & (one.crown > 0) & ~one.under], cKDTree(x)
        for _ in range(30 if low else 1):
            d, i = tree.query(p)
            keep = d <= np.percentile(d, 80)
            a, b = p[keep].mean(0), x[i[keep]].mean(0)
            U, _, Vt = np.linalg.svd((p[keep] - a).T @ (x[i[keep]] - b))
            R = Vt.T @ np.diag([1, 1, np.linalg.det(Vt.T @ U.T)]) @ U.T
            p = (p - a) @ R.T + b if low else p
        far = max(far, float(np.percentile(tree.query(p)[0], 90)) * 1e3)
    return far


def main(args=None) -> int:
    from ...contract import ROOT

    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("name")
    a.add_argument("--read", type=Path, help="folder with the pictures' cameras, as for mouth_teeth")
    a.add_argument("--crowns", type=Path)
    a.add_argument("--page", type=Path, help="the page's file; the live one if left out")
    a.add_argument("--held", default="", help="only these pictures, by the beginning of their names: they get a camera and nothing else")
    a.add_argument("--looks", type=Path, help="folder for pictures with both outlines: hers green, ours red")
    o = a.parse_args(args)
    home = ROOT / "workspace/studies/mouth/real" / o.name
    read, crowns = o.read or home / "seen", json.loads((o.crowns or home / "crowns.json").read_text())
    V, teeth, z = np.array(crowns["teeth"]), Teeth(), np.load((o.read or home / "seen") / "base_mesh.npz")
    one = Mouthful.of(V, z["teeth"], z["quads"], z["enamel"], z["lower"])
    seen = pictures(read, ROOT)
    held = [k for k in o.held.split(",") if k]
    if held:
        seen = [s for s in seen if any(s.name.startswith(k) for k in held)]
        fit = Fit(teeth, seen, V, None)
        for reach in (1.8, 1.6, 1.4, 1.1, 0.9, 0.7, 0.5):
            fit.round_(reach, within=6, hold=True)
    else:
        seen, middle = [s for s in seen if s.name in crowns["cameras"]], teeth.points(V)[teeth.lower].mean(0)
        for s in seen:
            c = crowns["cameras"][s.name]
            s.move, s.jaw, s.pivot = np.array(c["move"]), np.array(c["jaw"]), np.array(c.get("pivot", middle))
    rows = []
    for s in seen:
        got, hers, ours = look(teeth, one, V, s)
        rows += got
        if o.looks:
            o.looks.mkdir(parents=True, exist_ok=True)
            big = s.img.copy()
            for lab, colour in ((ours, (255, 60, 40)), (hers, (30, 230, 60))):
                lab = np.where(lab > 0, lab, 0)
                e = np.pad(lab[1:] != lab[:-1], ((0, 1), (0, 0))) | np.pad(lab[:, 1:] != lab[:, :-1], ((0, 0), (0, 1)))
                big[e] = colour
            cv2.imwrite(str(o.looks / f"{s.name}.jpg"), big[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"{o.name}: {len(seen)} pictures, {len(rows)} sights of a front tooth" + (", none of them used by the fit" if held else ""))
    _, bad = table(rows)
    over, n = bite(rows, {s.name for s in seen if s.together})
    print(f"overlap: ours covers {over:+.2f} mm more of the lower incisors than hers ({n} teeth)")
    if n and abs(over) > BITE:
        bad.append(f"overlap {over:+.2f} mm")
    page = o.page or ROOT / f"web/public/lab/mouth/{o.name}/fitted.json"
    off = same(one, page)
    print(f"the page's file {page.relative_to(ROOT) if page.is_relative_to(ROOT) else page} lies {off:.3f} mm from this mesh")
    if off > 0.05:
        bad.append("the page shows another mesh")
    print("\n".join(["not hers yet:", *(f"  {b}" for b in bad)]) if bad else "these are the person's teeth")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
