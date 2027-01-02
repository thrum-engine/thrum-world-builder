"""A person's own teeth, read from pictures of them baring their teeth and opening their mouth.

    python -m thrum_pipeline.sculpt.joint.mouth_fit <name>=<workspace>/<tag> ... [--pictures DIR] [--out DIR]

Pictures are DIR/<person>/<person>_<shot>_half.png, where a later body of the same person, such as ciara-v7, uses ciara's. Those named in USED decide the teeth; those in KEPT are only looked at afterwards, to see
whether the same teeth lie on pictures the fit never saw. Any may be missing except the first. Which try at the front picture the others
were made from is read from DIR/picks.json.

Writes DIR/<name>/joint.npz for `mouth_data`, report.json with the errors, views.json for the page's side-by-side view, and one overlay
for each picture. `teeth.py` holds the method; the numbers behind it are in workspace/studies/mouth/PLAN.md.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ...contract import ROOT
from .model import Skin
from .mouth import Arches, Dental, landmarks, spin, turned
from .mouth_data import Character
from .mouth_foreground import foreground
from .teeth import SEEN, Fit, Moves, Shot, View, outline

USED = (("bared_front", True), ("bared_left45", True), ("bared_right45", True), ("bared_below", True), ("open_front", False))  # shot, teeth together
KEPT = ("smile_front_s1", "smile_front_s2", "smile_right45", "smile_teeth", "parted_front", "open_right45", "open_below", "ee")
LENS = 105 / 36  # focal length the pictures were asked for, in picture widths; the fit may move it
FAILED = 1.5  # a picture that supports the teeth less than this shows other teeth, or was not matched

# What living people measure, one standard deviation either way, in Lab. Enamel of the upper middle incisors of 120 adults (PMC9381640).
# For gums I found no such table, so that range is set by hand.
ENAMEL = ((65.9, 81.1), (0.4, 4.0), (7.9, 15.9))
GUM = ((44.0, 57.0), (18.0, 30.0), (10.0, 20.0))
XYZ = np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
WHITE = np.array([0.9505, 1.0, 1.089])


def folder(p: Path) -> Path:
    """Where the people's pictures are, also when somebody names the folder of one person."""
    p = p.resolve()
    return p if (p / "picks.json").is_file() or not (p.parent / "picks.json").is_file() else p.parent


def linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb: np.ndarray) -> np.ndarray:
    X = np.asarray(rgb) @ XYZ / WHITE
    f = np.where(X > 0.008856, np.cbrt(X), 7.787 * X + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def rgb(c: np.ndarray) -> np.ndarray:
    y = (c[0] + 16) / 116
    f = np.array([y + c[1] / 500, y, y - c[2] / 200])
    return np.clip(np.where(f > 6 / 29, f**3, (f - 16 / 116) / 7.787) * WHITE @ np.linalg.inv(XYZ), 0, 1)


def natural(c: np.ndarray, limits) -> np.ndarray:
    """The nearest colour a living person has. A generator paints bleached teeth, so what it says beyond this is not news about the person."""
    return np.array([np.clip(v, *m) for v, m in zip(lab(c), limits)])


def picture(fit: Fit, path: Path, together: bool, margin: float = 0.35) -> Shot:
    """A picture as the fit wants it, with the mouth found by the detector's lip points."""
    img = np.asarray(Image.open(path).convert("RGB"))
    s = Shot(path.stem.replace("_half", ""), img, img[:8, :8], 1.0, (0.0, 0.0), LENS * img.shape[1], together).read()
    p = s.uv[fit.slot][fit.is_lip]
    a, b = p.min(0), p.max(0)
    m = margin * (b[0] - a[0])
    x0, y0 = np.maximum(0, np.floor(a - m)).astype(int)
    x1, y1 = np.ceil(b + m).astype(int)
    s.corner, s.crop = (float(x0), float(y0)), s.whole[y0:y1, x0:x1].copy()
    if not s.together:
        s.occluded = foreground(s.crop, fit.opening(s))
    return s


def placed(fit: Fit) -> np.ndarray:
    """Both rows on the finer surface, teeth together."""
    y = fit.fine0 + fit.arches.basis @ fit.tau
    return np.where(fit.arches.lower[:, None], turned(y, fit.bite, fit.cl), turned(y, fit.up, fit.cu))


def opened(low: np.ndarray, bite: np.ndarray) -> float:
    """Degrees the lower row has turned from the bite, chin down."""
    return float(np.rad2deg(Rotation.from_matrix(spin(np.deg2rad(low[3:])) @ spin(np.deg2rad(bite[3:])).T).as_rotvec()[0]))


def miss(fit: Fit, s: Shot, v: View) -> dict:
    """How far the teeth's outlines lie from the picture's, and on how much of what should be visible an edge was found at all."""
    o = fit.outlines(v, s, 0.8)
    if o is None or not np.sum(o["w"]) > 0:
        return {"mm": None, "found": 0, "of": 0}
    return {"mm": round(float(np.average(abs(o["off"]) / o["mm"], weights=o["w"])), 3), "found": len(o["off"]), "of": int(o["asked"].sum())}


def overlay(fit: Fit, s: Shot, v: View, path: Path, zoom: int = 2) -> None:
    """The picture with every tooth's outline and, where enough of it shows, its number. A number on the wrong tooth is the fault that a
    small error hides: 1 middle incisor, 2, 3 canine, 4 and 5 premolars, 6 first molar; 10 and 20 above, 40 and 30 below."""
    big = cv2.resize(s.crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    fine = fit.rows(v)
    visible = outline(fit, v, s, fine).copy()
    if s.occluded is not None:
        visible[s.occluded] = 0
    e = cv2.resize(visible.astype(np.uint8), None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST) > 0
    big[e] = (20, 80, 255)
    number = np.r_[fit.arches.number, np.full(len(fit.lip_q), -2), [-1]][fit.paint(v, s, fine)[0]]
    number[fit.opening(s, teeth=True) <= 0] = -1  # behind lips or tongue
    for t in np.unique(number[number > 0]):
        y, x = np.nonzero(number == t)
        if len(y) > 150:
            cv2.putText(big, str(t), (int(x.mean() * zoom) - 11, int(y.mean() * zoom) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 30, 30), 2, cv2.LINE_AA)
    Image.fromarray(big).save(path)


def illuminate(fit: Fit, s: Shot, v: View) -> tuple[np.ndarray, np.ndarray]:
    """Tooth numbers and angle of incidence from the registered cast."""
    fine = fit.rows(v)
    ids, _ = fit.paint(v, s, fine)
    a = fit.arches
    number = np.r_[a.number, np.full(len(fit.lip_q), -2), [-1]][ids]
    n = np.cross(fine[a.quads[:, 2]] - fine[a.quads[:, 0]], fine[a.quads[:, 3]] - fine[a.quads[:, 1]])
    n /= np.maximum(1e-12, np.linalg.norm(n, axis=1, keepdims=True))
    square = np.r_[-(n @ v.R.T)[:, 2], np.zeros(len(fit.lip_q) + 1)][ids]
    return number, square


def crowns(fit: Fit, shots: list[Shot], views: list[View], light: np.ndarray) -> list[dict[int, np.ndarray]]:
    """Broad, face-on enamel, clear of interproximal shadows, gingiva and cutting edges."""
    from . import film

    result = []
    for s, v in zip(shots, views, strict=True):
        if not s.together:
            continue
        number, square = illuminate(fit, s, v)
        number[fit.opening(s) <= 0] = -1
        panel = {}
        for tooth in np.unique(number[number > 0]):
            mask = number == tooth
            # A border proportional to the projected tooth width keeps
            # the same part of a crown at every sensor resolution.
            side = int(round(np.sqrt(mask.sum())))
            if side < 10:
                continue
            r = max(1, side // 12)
            core = cv2.erode(mask.astype(np.uint8), np.ones((2*r + 1,)*2, np.uint8)) > 0
            if core.sum() < 16:
                continue
            body = core & (square >= max(.5, np.median(square[core])))
            if body.sum() < 8:
                continue
            channel = np.median(film.scene(linear(s.crop[body] / 255.)), 0) / light
            if np.isfinite(channel).all() and channel.min() > 0:
                panel[int(tooth)] = channel
        result.append(panel)
    return result


def chart(panels: list[dict[int, np.ndarray]], enamel: np.ndarray) -> np.ndarray:
    """One reflectance per FDI number with the same exposure for all teeth.

    A side tooth can be dark from the front and bright in profile. Use
    its best illuminated view for chromaticity and the central incisors
    for the common reflectance. The moving lips supply the shading.
    """
    y = XYZ[:, 1]
    result = np.broadcast_to(enamel, (49,3)).copy()
    for tooth in range(11, 49):
        samples = [v[tooth] for v in panels if tooth in v
                   and np.isfinite(v[tooth]).all() and v[tooth].min() > 0]
        if not samples:
            continue
        seen = max(samples, key=lambda x: x @ y)
        scale = (enamel @ y) / (seen @ y)
        result[tooth] = rgb(natural(scale * seen, ENAMEL))
    return result


def colours(fit: Fit, ch: Character, shots: list[Shot], views: list[View]) -> dict:
    """Recover surface colour in scene light against the person's own cheeks."""
    from . import film

    s, v = shots[0], views[0]
    number, square = illuminate(fit, s, v)
    img = film.scene(linear(s.crop / 255.))
    core = lambda m, r: cv2.erode(m.astype(np.uint8), np.ones((r, r), np.uint8)) > 0
    central = np.isin(number, (11, 21)) & (fit.opening(s) > 0)
    r = max(1, int(np.sqrt(central.sum()) // 12))
    samples = img[core(central, r) & (square > .8)]
    if not len(samples):
        raise ValueError("No face-on central incisor in the front dental picture")
    enamel = np.median(samples, 0)
    gum = core(number == 0, 5) & (fit.opening(s) > 5) & (img[..., 0] / (img[..., 1] + 1e-3) > 1.25)
    pink = np.median(img[gum], 0) if gum.sum() > 50 else None
    # The same skin in the picture and in the character's own colour map tells the light and the camera of this picture.
    ad = fit.dental.adapter
    uv = np.zeros((ad.num_vertices, 2))
    uv[ad.quads.ravel()] = np.asarray(ad.quad_uvs_raw).reshape(-1, 2)
    own = np.asarray(Image.open(ch.home / "actor/albedo.png").convert("RGB"))
    cheeks = np.flatnonzero((np.asarray(ad.vertex_groups["left_cheek_region"]) > 0.5) | (np.asarray(ad.vertex_groups["right_cheek_region"]) > 0.5))
    c = (ch.v[cheeks] + np.tensordot(v.z, fit.moves.basis[:, cheeks], axes=(0, 0))) @ v.R.T + v.t
    h, w = s.whole.shape[:2]
    px = np.rint(np.stack([v.f * c[:, 0] / c[:, 2] + w / 2, v.f * c[:, 1] / c[:, 2] + h / 2], 1)).astype(int)
    h0, w0 = own.shape[:2]
    base = np.median(film.linear(own[np.clip(((1-uv[cheeks, 1])*h0).astype(int), 0, h0-1),
                                      np.clip((uv[cheeks, 0]*w0).astype(int), 0, w0-1)]), 0)
    inside = (px[:,0]>=0) & (px[:,1]>=0) & (px[:,0]<w) & (px[:,1]<h)
    if not inside.any() or not np.isfinite(base).all() or base.min()<=0:
        raise ValueError("No illuminated cheek next to the dental picture")
    light = np.median(film.scene(film.linear(s.whole[px[inside,1],px[inside,0]])), 0) / base
    if not np.isfinite(light).all() or light.min()<=0:
        raise ValueError("Cannot measure dental exposure")
    seen = {"enamel": enamel / light, "gum": pink / light if pink is not None else rgb(np.array([50.0, 25.0, 14.0]))}
    used = {k: natural(seen[k], m) for k, m in (("enamel", ENAMEL), ("gum", GUM))}
    table = chart(crowns(fit, shots, views, light), rgb(used["enamel"]))
    return {"cheek": base, "enamel_chart": table, **{k: rgb(c) for k, c in used.items()}, **{k + "_seen": lab(c) for k, c in seen.items()}, **{k + "_lab": c for k, c in used.items()}}


def fit_person(skin: Skin, dental: Dental, arches: Arches, moves: Moves, ch: Character, pictures: Path, out: Path, log=print) -> dict:
    who = ch.name if (pictures / ch.name).is_dir() else re.sub(r"-v\d+$", "", ch.name)
    home = pictures / who
    out.mkdir(parents=True, exist_ok=True)
    front = Path(json.loads((pictures / "picks.json").read_text())[f"{who}_bared_front"]).stem
    file = lambda stem: home / f"{stem}_half.png"
    stems = [(front if k == "bared_front" else f"{who}_{k}", t) for k, t in USED]
    fit = Fit(skin, dental, arches, ch.v, moves)
    shots = [picture(fit, file(n), t) for n, t in stems if file(n).exists()]
    start = time.monotonic()
    views = fit.search(shots, lens_sd=60.0, up_sd=(2.5, 2.5), log=lambda n, score, each: log(f"   {n}: {score:.3f}", each))
    from .mouth_seat import register
    offset = register(fit, views, placed(fit))
    log(f"   Registered anterior support {offset:.2f} mm")
    total, support = fit.support(shots, views)
    report = {"character": ch.name, "seat_z_mm": round(offset, 3), "seconds": round(time.monotonic() - start), "support": round(total, 2), "bite": fit.met, "shape_sd": round(float(np.sqrt((fit.tau**2).mean())), 2), "upper_row_moved": np.round(fit.up, 2).tolist(), "used": {}, "unseen": {}}
    rows, crops = [], []

    def note(s: Shot, v: View, where: str, sure: float) -> None:
        e = miss(fit, s, v)
        report[where][s.name] = e | {"support": sure, "failed": sure > FAILED, "lower_obscured": s.occluded is not None}
        overlay(fit, s, v, out / f"{s.name}.png")
        crops.append(s.crop)
        rows.append({
            "name": s.name, "picture": str(file(s.name).relative_to(ROOT)), "psi": np.round(v.z @ moves.psi, 5).tolist(), "R": v.R.tolist(), "t": v.t.tolist(), "f": float(v.f), "size": list(s.whole.shape[1::-1]),
            "corner": list(s.corner), "crop": list(s.crop.shape[1::-1]), "used": where == "used", "together": s.together, "angle": 0.0 if s.together else round(opened(v.low, fit.bite), 2), "miss_mm": e["mm"], "support": sure,
        })  # fmt: skip
        log(f"   {where:6s} {s.name}: {e['mm']} mm on {e['found']} of {e['of']} places, support {sure}{'  FAILED' if sure > FAILED else ''}")

    for s, v in zip(shots, views):
        note(s, v, "used", support.get(s.name, 9.0))
    tint = colours(fit, ch, shots, views)
    report["colour"] = {k: np.round(c, 1).tolist() for k, c in tint.items() if k.endswith(("_seen", "_lab"))}
    each = lambda k: [getattr(v, k) for v in views]
    np.savez(out / "joint.npz", tau=fit.tau, up=fit.up, bite=fit.bite, H=fit.H, teeth=placed(fit), names=[s.name for s in shots], R=each("R"), t=each("t"), f=each("f"), z=each("z"), low=each("low"), corner=[s.corner for s in shots], **tint)
    for k in KEPT:
        if not file(f"{who}_{k}").exists():
            continue
        s = picture(fit, file(f"{who}_{k}"), False)
        v = fit.run([s], plan=((None, 6),), teeth_sd=(1.5, 1.5), frozen=True, lens_sd=60.0)[0]
        v = fit.run([s], plan=((0.8, 3), (0.6, 2)), views=[fit.place_jaw(s, v)], frozen=True, lens_sd=60.0)[0]
        note(s, v, "unseen", fit.support([s], [v])[1].get(s.name, 9.0))
    (out / "views.json").write_text(json.dumps(rows))
    if out.resolve() == (ROOT / "workspace/studies/mouth/real" / ch.name).resolve():
        from .mouth_reference import publish
        publish(ch.name, rows, crops)
    (out / "report.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def main() -> None:
    import torch

    torch.set_num_threads(2)
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("people", nargs="+")
    ask.add_argument("--pictures", type=Path, default=ROOT / "workspace/studies/pictures")
    ask.add_argument("--out", type=Path, default=ROOT / "workspace/studies/mouth/real")
    a = ask.parse_args()
    skin = Skin()
    dental = Dental(skin.adapter)
    arches = Arches(dental).allow_single(SEEN).allow_arch()
    moves = Moves(skin.adapter, landmarks(skin.adapter)[1])
    for p in a.people:
        name, home = p.split("=")
        print(name, flush=True)
        r = fit_person(skin, dental, arches, moves, Character.load(skin, dental, name, ROOT / "workspace/joint" / home.removeprefix("workspace/joint/")), folder(a.pictures), a.out.resolve() / name, log=lambda *t: print(*t, flush=True))
        print("  ", {k: v for k, v in r.items() if k not in ("used", "unseen")}, flush=True)


if __name__ == "__main__":
    main()
